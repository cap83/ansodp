import duckdb
import pytest

from ansodp.executor import Executor, WorkInfeasibleError
from ansodp.planner import PlannerError, SqlPlanner, UnsupportedQueryError
from ansodp.subset import StepKind


@pytest.fixture()
def setup(tmp_path):
    executor = Executor(tmp_path, nodes=("n0", "n1", "n2"))
    con = duckdb.connect()
    con.execute("CREATE TABLE ref_a AS SELECT range AS i, range % 50 AS k FROM range(1000)")
    con.execute("CREATE TABLE ref_b AS SELECT range AS k, range % 7 AS v FROM range(50)")

    a0 = executor.node_dir("n0") / "a0.parquet"
    a1 = executor.node_dir("n1") / "a1.parquet"
    b0 = executor.node_dir("n2") / "b0.parquet"
    con.execute(
        f"COPY (SELECT range AS i, range % 50 AS k FROM range(1000) WHERE range % 2 = 0) "
        f"TO '{a0.as_posix()}' (FORMAT PARQUET)"
    )
    con.execute(
        f"COPY (SELECT range AS i, range % 50 AS k FROM range(1000) WHERE range % 2 = 1) "
        f"TO '{a1.as_posix()}' (FORMAT PARQUET)"
    )
    con.execute(
        f"COPY (SELECT range AS k, range % 7 AS v FROM range(50)) TO '{b0.as_posix()}' (FORMAT PARQUET)"
    )
    sa0 = executor.register("a", "n0", [a0], subset_id="a0")
    sa1 = executor.register("a", "n1", [a1], subset_id="a1")
    sb = executor.register("b", "n2", [b0], subset_id="b0")
    planner = SqlPlanner(executor, {"a": [sa0.id, sa1.id], "b": [sb.id]}, broadcast_max_rows=100_000)
    yield executor, planner, con
    executor.close()
    con.close()


def _rows(path):
    con = duckdb.connect()
    try:
        return con.execute(f"SELECT count(*) FROM read_parquet('{path.as_posix()}')").fetchone()[0]
    finally:
        con.close()


def test_broadcast_join_matches_reference(setup):
    executor, planner, con = setup
    result = planner.run("SELECT a.i, a.k, b.v FROM a JOIN b ON a.k = b.k")
    expected = con.execute(
        "SELECT count(*) FROM ref_a a JOIN ref_b b ON a.k = b.k"
    ).fetchone()[0]
    assert result.rows == expected == 1000
    assert any(task.kind == StepKind.REPLICATE for task in result.tasks)
    assert any(task.kind == StepKind.JOIN for task in result.tasks)
    assert result.path.exists()


def test_shuffle_join_matches_reference(setup):
    executor, _, con = setup
    planner = SqlPlanner(executor, {"a": ["a0", "a1"], "b": ["b0"]}, broadcast_max_rows=0, partitions=3)
    result = planner.run("SELECT a.i, b.v FROM a INNER JOIN b ON a.k = b.k")
    expected = con.execute("SELECT count(*) FROM ref_a a JOIN ref_b b ON a.k = b.k").fetchone()[0]
    assert result.rows == expected
    kinds = {task.kind for task in result.tasks}
    assert StepKind.SHUFFLE in kinds
    assert StepKind.REPLICATE not in kinds
    columns = con.execute(f"SELECT * FROM read_parquet('{result.path.as_posix()}')").description
    assert [column[0] for column in columns] == ["i", "v"]


def test_where_pushdown_and_aliases(setup):
    executor, planner, con = setup
    result = planner.run(
        "SELECT x.i AS id, y.v FROM a AS x JOIN b AS y ON x.k = y.k WHERE y.v = 1"
    )
    expected = con.execute(
        "SELECT count(*) FROM ref_a a JOIN ref_b b ON a.k = b.k WHERE b.v = 1"
    ).fetchone()[0]
    assert result.rows == expected
    assert any(task.kind == StepKind.FILTER for task in result.tasks)
    columns = con.execute(f"SELECT * FROM read_parquet('{result.path.as_posix()}')").description
    assert [column[0] for column in columns] == ["id", "v"]


def test_single_table_filter_project_gather(setup):
    executor, planner, con = setup
    result = planner.run("SELECT k AS kk FROM a WHERE a.k < 5")
    assert result.rows == 100
    assert any(task.kind == StepKind.FILTER for task in result.tasks)
    assert any(task.kind == StepKind.PROJECT for task in result.tasks)
    assert any(task.kind == StepKind.GATHER for task in result.tasks)
    columns = con.execute(f"SELECT * FROM read_parquet('{result.path.as_posix()}')").description
    assert [column[0] for column in columns] == ["kk"]


def test_unsupported_sql_is_rejected(setup):
    executor, planner, _ = setup
    with pytest.raises(UnsupportedQueryError):
        planner.run("SELECT a.i FROM a LEFT JOIN b ON a.k = b.k")
    with pytest.raises(UnsupportedQueryError):
        planner.run("SELECT DISTINCT a.i FROM a")
    with pytest.raises(UnsupportedQueryError):
        planner.run("SELECT a.i FROM a JOIN b ON a.k < b.k")
    with pytest.raises(PlannerError):
        planner.run("SELECT a.i FROM zzz")
    with pytest.raises(UnsupportedQueryError):
        planner.run("SELECT a.i FROM a JOIN a AS x ON a.k = x.k")
    with pytest.raises(UnsupportedQueryError):
        planner.run("SELECT a.k, count(*) FROM a JOIN b ON a.k = b.k GROUP BY a.k HAVING count(*) > 1")


def test_order_by_and_limit_on_join(setup):
    executor, planner, con = setup
    result = planner.run(
        "SELECT a.i AS id, b.v FROM a JOIN b ON a.k = b.k ORDER BY id DESC LIMIT 5"
    )
    assert result.rows == 5
    expected = con.execute(
        "SELECT a.i AS id, b.v FROM ref_a a JOIN ref_b b ON a.k = b.k ORDER BY id DESC LIMIT 5"
    ).fetchall()
    actual = con.execute(f"SELECT * FROM read_parquet('{result.path.as_posix()}')").fetchall()
    assert actual == expected
    assert any(task.kind == StepKind.SORT for task in result.tasks)
    assert any(task.kind == StepKind.LIMIT for task in result.tasks)


def test_single_table_group_by_and_order(setup):
    executor, planner, con = setup
    result = planner.run("SELECT k, count(*) AS cnt FROM a WHERE a.k < 5 GROUP BY k ORDER BY k")
    assert result.rows == 5
    actual = con.execute(f"SELECT * FROM read_parquet('{result.path.as_posix()}') ORDER BY k").fetchall()
    assert actual == [(kc, 20) for kc in range(5)]
    assert any(task.kind == StepKind.AGGREGATE for task in result.tasks)


def test_aggregate_without_group_by(setup):
    executor, planner, con = setup
    result = planner.run("SELECT count(*) AS cnt, sum(i) AS total FROM a")
    assert result.rows == 1
    actual = con.execute(f"SELECT * FROM read_parquet('{result.path.as_posix()}')").fetchall()
    assert actual == [(1000, 1000 * 999 // 2)]


def test_group_by_over_join(setup):
    executor, planner, con = setup
    result = planner.run(
        "SELECT b.v, count(*) AS cnt FROM a JOIN b ON a.k = b.k GROUP BY b.v ORDER BY b.v"
    )
    expected = con.execute(
        "SELECT b.v, count(*) AS cnt FROM ref_a a JOIN ref_b b ON a.k = b.k GROUP BY b.v ORDER BY b.v"
    ).fetchall()
    actual = con.execute(f"SELECT * FROM read_parquet('{result.path.as_posix()}') ORDER BY v").fetchall()
    assert actual == expected


def test_multiple_joins(setup):
    executor, planner, con = setup
    con.execute("CREATE TABLE ref_c AS SELECT range AS k, range % 3 AS w FROM range(50)")
    c_path = executor.node_dir("n0") / "c0.parquet"
    con.execute(
        f"COPY (SELECT range AS k, range % 3 AS w FROM range(50)) TO '{c_path.as_posix()}' (FORMAT PARQUET)"
    )
    executor.register("c", "n0", [c_path], subset_id="c0")
    planner2 = SqlPlanner(executor, {"a": ["a0", "a1"], "b": ["b0"], "c": ["c0"]}, broadcast_max_rows=100_000)
    result = planner2.run(
        "SELECT a.i, b.v, c.w FROM a JOIN b ON a.k = b.k JOIN c ON b.k = c.k ORDER BY a.i LIMIT 5"
    )
    expected = con.execute(
        "SELECT a.i, b.v, c.w FROM ref_a a JOIN ref_b b ON a.k = b.k "
        "JOIN ref_c c ON b.k = c.k ORDER BY a.i LIMIT 5"
    ).fetchall()
    actual = con.execute(f"SELECT * FROM read_parquet('{result.path.as_posix()}')").fetchall()
    assert actual == expected
    assert result.rows == 5


def test_select_star_join_renames_conflicts(setup):
    executor, planner, con = setup
    result = planner.run("SELECT * FROM a JOIN b ON a.k = b.k ORDER BY a.i LIMIT 3")
    columns = [
        row[0]
        for row in con.execute(f"DESCRIBE SELECT * FROM read_parquet('{result.path.as_posix()}')").fetchall()
    ]
    assert columns == ["i", "k", "b__k", "v"]
    assert result.rows == 3


def test_multi_table_where_after_join(setup):
    executor, planner, con = setup
    result = planner.run(
        "SELECT a.i, b.v FROM a JOIN b ON a.k = b.k WHERE a.k + b.v < 3 ORDER BY a.i"
    )
    expected = con.execute(
        "SELECT a.i, b.v FROM ref_a a JOIN ref_b b ON a.k = b.k WHERE a.k + b.v < 3 ORDER BY a.i"
    ).fetchall()
    actual = con.execute(f"SELECT * FROM read_parquet('{result.path.as_posix()}')").fetchall()
    assert actual == expected


def test_where_conjuncts_are_pushed_to_their_tables(setup):
    executor, planner, con = setup
    result = planner.run(
        "SELECT a.i, b.v FROM a JOIN b ON a.k = b.k WHERE a.k < 2 AND b.v = 1 ORDER BY a.i"
    )
    expected = con.execute(
        "SELECT a.i, b.v FROM ref_a a JOIN ref_b b ON a.k = b.k WHERE a.k < 2 AND b.v = 1 ORDER BY a.i"
    ).fetchall()
    assert result.rows == len(expected) == 20
    assert sum(1 for task in result.tasks if task.kind == StepKind.FILTER) >= 2


def test_salted_join_for_skewed_key(tmp_path):
    executor = Executor(tmp_path, nodes=("n0", "n1", "n2"))
    con = duckdb.connect()
    con.execute(
        "CREATE TABLE facts AS SELECT range AS i, "
        "CASE WHEN range < 5000 THEN 0 ELSE 1 + range % 49 END AS k FROM range(10000)"
    )
    con.execute("CREATE TABLE dim AS SELECT range AS k, range % 7 AS v FROM range(50)")
    f0 = executor.node_dir("n0") / "f0.parquet"
    f1 = executor.node_dir("n1") / "f1.parquet"
    d0 = executor.node_dir("n2") / "d0.parquet"
    con.execute(f"COPY (SELECT * FROM facts WHERE i < 9000) TO '{f0.as_posix()}' (FORMAT PARQUET)")
    con.execute(f"COPY (SELECT * FROM facts WHERE i >= 9000) TO '{f1.as_posix()}' (FORMAT PARQUET)")
    con.execute(f"COPY (SELECT * FROM dim) TO '{d0.as_posix()}' (FORMAT PARQUET)")
    executor.register("facts", "n0", [f0], subset_id="f0")
    executor.register("facts", "n1", [f1], subset_id="f1")
    executor.register("dim", "n2", [d0], subset_id="d0")

    planner = SqlPlanner(
        executor,
        {"facts": ["f0", "f1"], "dim": ["d0"]},
        broadcast_max_rows=100_000,
        salt_factor=4,
        measure_skew=True,
    )
    result = planner.run("SELECT f.i, d.v FROM facts f JOIN dim d ON f.k = d.k")
    expected = con.execute("SELECT count(*) FROM facts f JOIN dim d ON f.k = d.k").fetchone()[0]
    assert result.rows == expected == 10_000
    kinds = {task.kind for task in result.tasks}
    assert StepKind.MEASURE_STATS in kinds
    assert StepKind.MAP in kinds
    assert StepKind.SHUFFLE in kinds
    executor.close()
    con.close()


def test_salt_declined_when_nodes_are_balanced(tmp_path):
    executor = Executor(tmp_path, nodes=("n0", "n1", "n2"))
    con = duckdb.connect()
    con.execute(
        "CREATE TABLE facts AS SELECT range AS i, "
        "CASE WHEN range < 5000 THEN 0 ELSE 1 + range % 49 END AS k FROM range(10000)"
    )
    con.execute("CREATE TABLE dim AS SELECT range AS k, range % 7 AS v FROM range(50)")
    f0 = executor.node_dir("n0") / "f0.parquet"
    f1 = executor.node_dir("n1") / "f1.parquet"
    d0 = executor.node_dir("n2") / "d0.parquet"
    con.execute(f"COPY (SELECT * FROM facts WHERE i % 2 = 0) TO '{f0.as_posix()}' (FORMAT PARQUET)")
    con.execute(f"COPY (SELECT * FROM facts WHERE i % 2 = 1) TO '{f1.as_posix()}' (FORMAT PARQUET)")
    con.execute(f"COPY (SELECT * FROM dim) TO '{d0.as_posix()}' (FORMAT PARQUET)")
    executor.register("facts", "n0", [f0], subset_id="f0")
    executor.register("facts", "n1", [f1], subset_id="f1")
    executor.register("dim", "n2", [d0], subset_id="d0")
    planner = SqlPlanner(
        executor,
        {"facts": ["f0", "f1"], "dim": ["d0"]},
        broadcast_max_rows=100_000,
        salt_factor=4,
        measure_skew=True,
    )
    result = planner.run("SELECT f.i, d.v FROM facts f JOIN dim d ON f.k = d.k")
    assert result.rows == 10_000
    kinds = {task.kind for task in result.tasks}
    assert StepKind.MEASURE_STATS in kinds
    assert StepKind.MAP not in kinds
    executor.close()
    con.close()


def test_planner_recovers_from_dead_home_node_with_replica(tmp_path):
    executor = Executor(tmp_path, nodes=("n0", "n1", "n2"))
    con = duckdb.connect()
    con.execute("CREATE TABLE facts AS SELECT range AS i, range % 50 AS k FROM range(1000)")
    con.execute("CREATE TABLE dim AS SELECT range AS k, range % 7 AS v FROM range(50)")
    f0 = executor.node_dir("n0") / "f0.parquet"
    d0 = executor.node_dir("n1") / "d0.parquet"
    con.execute(f"COPY (SELECT * FROM facts) TO '{f0.as_posix()}' (FORMAT PARQUET)")
    con.execute(f"COPY (SELECT * FROM dim) TO '{d0.as_posix()}' (FORMAT PARQUET)")
    executor.register("facts", "n0", [f0], subset_id="f0")
    executor.register("dim", "n1", [d0], subset_id="d0")
    executor.replicate("f0", "n2")
    executor.fail_node("n0")

    planner = SqlPlanner(executor, {"facts": ["f0"], "dim": ["d0"]}, broadcast_max_rows=100_000)
    result = planner.run("SELECT f.i, d.v FROM facts f JOIN dim d ON f.k = d.k")
    assert result.rows == 1000
    assert executor.subset("f0").node == "n2"
    executor.close()
    con.close()


def test_planner_returns_error_when_no_live_copy_exists(tmp_path):
    executor = Executor(tmp_path, nodes=("n0", "n1"))
    con = duckdb.connect()
    con.execute("CREATE TABLE facts AS SELECT range AS i, range % 10 AS k FROM range(100)")
    f0 = executor.node_dir("n0") / "f0.parquet"
    con.execute(f"COPY (SELECT * FROM facts) TO '{f0.as_posix()}' (FORMAT PARQUET)")
    executor.register("facts", "n0", [f0], subset_id="f0")
    executor.fail_node("n0")
    planner = SqlPlanner(executor, {"facts": ["f0"]}, broadcast_max_rows=100_000)
    with pytest.raises(WorkInfeasibleError):
        planner.run("SELECT f.i FROM facts f")
    executor.close()
    con.close()


def test_explain_reports_tables(setup):
    _, planner, _ = setup
    info = planner.explain("SELECT a.i FROM a JOIN b ON a.k = b.k")
    assert info["tables"] == ["a", "b"]
    assert info["join_count"] == 1


class _FixedCost:
    """Fake C2 model returning a fixed latency per step kind (ms)."""

    def __init__(self, costs):
        self.costs = costs

    def predict_task(self, kind, rows_in, bytes_in, *, parallel=False, nodes=1, n_inputs=1):
        return float(self.costs.get(kind, 0.0))


def test_cost_model_chooses_broadcast_when_shuffle_is_expensive(setup):
    executor, _, con = setup
    planner = SqlPlanner(
        executor,
        {"a": ["a0", "a1"], "b": ["b0"]},
        broadcast_max_rows=100_000,
        partitions=3,
        cost_model=_FixedCost({"shuffle": 100.0, "replicate": 1.0, "join": 1.0}),
    )
    result = planner.run("SELECT a.i, b.v FROM a JOIN b ON a.k = b.k")
    assert result.rows == 1000
    assert planner.decisions[-1]["source"] == "cost_model"
    assert planner.decisions[-1]["chosen"].startswith("broadcast")
    kinds = {task.kind for task in result.tasks}
    assert StepKind.REPLICATE in kinds and StepKind.SHUFFLE not in kinds


def test_cost_model_can_choose_shuffle_even_when_broadcast_fits(setup):
    executor, _, con = setup
    planner = SqlPlanner(
        executor,
        {"a": ["a0", "a1"], "b": ["b0"]},
        broadcast_max_rows=100_000,
        partitions=3,
        cost_model=_FixedCost({"shuffle": 0.01, "replicate": 100.0, "join": 1.0}),
    )
    result = planner.run("SELECT a.i, b.v FROM a JOIN b ON a.k = b.k")
    assert result.rows == 1000
    assert planner.decisions[-1]["chosen"] == "shuffle"
    kinds = {task.kind for task in result.tasks}
    assert StepKind.SHUFFLE in kinds and StepKind.REPLICATE not in kinds


class _BrokenCost:
    def predict_task(self, *args, **kwargs):
        raise RuntimeError("model is broken")


def test_cost_model_failure_falls_back_to_rule(setup):
    executor, _, con = setup
    planner = SqlPlanner(
        executor,
        {"a": ["a0", "a1"], "b": ["b0"]},
        broadcast_max_rows=100_000,
        cost_model=_BrokenCost(),
    )
    result = planner.run("SELECT a.i, b.v FROM a JOIN b ON a.k = b.k")
    assert result.rows == 1000
    assert planner.decisions[-1]["source"] == "rule_fallback"
    assert planner.decisions[-1]["chosen"].startswith("broadcast")


class _KindCost:
    def predict_task(self, kind, rows_in, bytes_in, *, parallel=False, nodes=1, n_inputs=1):
        return {"join": 1.0, "replicate": 0.0, "shuffle": 10.0}.get(kind, 0.0)


class _SlowSourceNetwork:
    def transfer_ms(self, nbytes, src="", dst=""):
        return 1000.0 if src == "n9" and src != dst else 0.0


def test_network_model_can_flip_join_choice(tmp_path):
    nodes = tuple(f"n{i}" for i in range(10))
    executor = Executor(tmp_path, nodes=nodes)
    con = duckdb.connect()
    a_ids = []
    for index in range(8):
        path = executor.node_dir(nodes[index]) / f"a{index}.parquet"
        con.execute(
            f"COPY (SELECT range AS i, range % 4 AS k FROM range(800) WHERE range % 8 = {index}) "
            f"TO '{path.as_posix()}' (FORMAT PARQUET)"
        )
        a_ids.append(executor.register("a", nodes[index], [path], subset_id=f"a{index}").id)
    b_path = executor.node_dir("n9") / "b0.parquet"
    con.execute(
        f"COPY (SELECT range AS k, range % 3 AS v FROM range(50)) TO '{b_path.as_posix()}' (FORMAT PARQUET)"
    )
    b_id = executor.register("b", "n9", [b_path], subset_id="b0").id
    tables = {"a": a_ids, "b": [b_id]}
    left_rows = sum(executor.subset(item).rows for item in a_ids)

    without = SqlPlanner(
        executor, tables, broadcast_max_rows=100, partitions=3, cost_model=_KindCost()
    )
    assert without._choose_join_strategy(a_ids, [b_id], left_rows, 50) == "broadcast_right"

    with_network = SqlPlanner(
        executor,
        tables,
        broadcast_max_rows=100,
        partitions=3,
        cost_model=_KindCost(),
        network_model=_SlowSourceNetwork(),
    )
    assert with_network._choose_join_strategy(a_ids, [b_id], left_rows, 50) == "shuffle"
    decision = with_network.decisions[-1]
    assert decision["used_network"] is True
    assert decision["predicted_network_ms"]["broadcast_right"] > decision["predicted_network_ms"]["shuffle"]
    executor.close()
    con.close()


def test_salted_join_uses_preloaded_sidecar_stats(tmp_path):
    from ansodp.world import ColumnStats

    executor = Executor(tmp_path, nodes=("n0", "n1", "n2"))
    con = duckdb.connect()
    con.execute(
        "CREATE TABLE facts AS SELECT range AS i, "
        "CASE WHEN range < 5000 THEN 0 ELSE 1 + range % 49 END AS k FROM range(10000)"
    )
    con.execute("CREATE TABLE dim AS SELECT range AS k, range % 7 AS v FROM range(50)")
    f0 = executor.node_dir("n0") / "f0.parquet"
    f1 = executor.node_dir("n1") / "f1.parquet"
    d0 = executor.node_dir("n2") / "d0.parquet"
    con.execute(f"COPY (SELECT * FROM facts WHERE i < 9000) TO '{f0.as_posix()}' (FORMAT PARQUET)")
    con.execute(f"COPY (SELECT * FROM facts WHERE i >= 9000) TO '{f1.as_posix()}' (FORMAT PARQUET)")
    con.execute(f"COPY (SELECT * FROM dim) TO '{d0.as_posix()}' (FORMAT PARQUET)")
    executor.register("facts", "n0", [f0], subset_id="f0")
    executor.register("facts", "n1", [f1], subset_id="f1")
    executor.register("dim", "n2", [d0], subset_id="d0")
    executor.set_columns("f0", [ColumnStats(name="k", ndv=50, top_values=(("0", 5000),))])
    planner = SqlPlanner(
        executor,
        {"facts": ["f0", "f1"], "dim": ["d0"]},
        broadcast_max_rows=100_000,
        partitions=3,
        salt_factor=4,
        measure_skew=False,
        salt_min_gain=0.0,
    )
    result = planner.run("SELECT f.i, d.v FROM facts f JOIN dim d ON f.k = d.k")
    assert result.rows == 10_000
    assert planner.salt_decisions[-1]["skewed"] is True
    assert planner.salt_decisions[-1]["salted"] is True
    kinds = {task.kind for task in result.tasks}
    assert StepKind.SHUFFLE in kinds and StepKind.MAP in kinds
    executor.close()
    con.close()


def test_bloom_stats_prune_disjoint_broadcast_target(tmp_path):
    from ansodp.sketches import BloomFilter
    from ansodp.world import ColumnStats

    executor = Executor(tmp_path, nodes=("n0", "n1"))
    con = duckdb.connect()
    con.execute(
        "CREATE TABLE f0 AS SELECT range AS i, CASE WHEN range < 2 THEN 1 ELSE 2 END AS k FROM range(4)"
    )
    con.execute(
        "CREATE TABLE f1 AS SELECT 4 + range AS i, 10 + range AS k FROM range(4)"
    )
    con.execute("CREATE TABLE d0 AS SELECT range + 1 AS k, (range + 1) * 100 AS v FROM range(2)")
    f0 = executor.node_dir("n0") / "f0.parquet"
    f1 = executor.node_dir("n1") / "f1.parquet"
    d0 = executor.node_dir("n0") / "d0.parquet"
    con.execute(f"COPY f0 TO '{f0.as_posix()}' (FORMAT PARQUET)")
    con.execute(f"COPY f1 TO '{f1.as_posix()}' (FORMAT PARQUET)")
    con.execute(f"COPY d0 TO '{d0.as_posix()}' (FORMAT PARQUET)")
    executor.register("facts", "n0", [f0], subset_id="f0")
    executor.register("facts", "n1", [f1], subset_id="f1")
    executor.register("dim", "n0", [d0], subset_id="d0")
    executor.set_columns(
        "f0", [ColumnStats(name="k", ndv=2, bloom=BloomFilter.from_values([1, 2], min_bits=4096).to_base64())]
    )
    executor.set_columns(
        "f1", [ColumnStats(name="k", ndv=2, bloom=BloomFilter.from_values([10, 11], min_bits=4096).to_base64())]
    )
    executor.set_columns(
        "d0", [ColumnStats(name="k", ndv=2, bloom=BloomFilter.from_values([1, 2], min_bits=4096).to_base64())]
    )
    planner = SqlPlanner(
        executor,
        {"facts": ["f0", "f1"], "dim": ["d0"]},
        coordinator="n0",
        broadcast_max_rows=100_000,
    )
    result = planner.run("SELECT count(*) AS n FROM facts f JOIN dim d ON f.k = d.k")
    con2 = duckdb.connect()
    try:
        value = con2.execute(
            f"SELECT * FROM read_parquet('{result.path.as_posix()}')"
        ).fetchone()[0]
    finally:
        con2.close()
    assert value == 4
    join_nodes = {task.node for task in result.tasks if task.kind == StepKind.JOIN}
    assert "n1" not in join_nodes
    executor.close()
    con.close()


def test_salt_detection_uses_hll_when_top_values_absent(tmp_path):
    from ansodp.sketches import HyperLogLog
    from ansodp.world import ColumnStats

    executor = Executor(tmp_path, nodes=("n0", "n1"))
    con = duckdb.connect()
    con.execute("CREATE TABLE f0 AS SELECT range AS i, 0 AS k FROM range(8)")
    con.execute("CREATE TABLE f1 AS SELECT 8 + range AS i, 0 AS k FROM range(2)")
    con.execute("CREATE TABLE d AS SELECT 0 AS k, 7 AS v")
    f0 = executor.node_dir("n0") / "f0.parquet"
    f1 = executor.node_dir("n1") / "f1.parquet"
    d0 = executor.node_dir("n0") / "d.parquet"
    con.execute(f"COPY f0 TO '{f0.as_posix()}' (FORMAT PARQUET)")
    con.execute(f"COPY f1 TO '{f1.as_posix()}' (FORMAT PARQUET)")
    con.execute(f"COPY d TO '{d0.as_posix()}' (FORMAT PARQUET)")
    executor.register("facts", "n0", [f0], subset_id="f0")
    executor.register("facts", "n1", [f1], subset_id="f1")
    executor.register("dim", "n0", [d0], subset_id="d0")
    executor.set_columns(
        "f0",
        [
            ColumnStats(
                name="k",
                ndv=None,
                null_count=0,
                hll=HyperLogLog.from_values(["0"], precision=12).to_base64(),
            )
        ],
    )
    planner = SqlPlanner(
        executor,
        {"facts": ["f0", "f1"], "dim": ["d0"]},
        coordinator="n0",
        partitions=2,
        salt_factor=4,
        measure_skew=False,
        salt_min_gain=0.0,
    )
    result = planner.run("SELECT f.i, d.v FROM facts f JOIN dim d ON f.k = d.k")
    assert result.rows == 10
    assert planner.salt_decisions[-1]["skewed"] is True
    assert planner.salt_decisions[-1]["salted"] is True
    executor.close()
    con.close()


def test_null_key_stats_prune_disjoint_broadcast_target(tmp_path):
    from ansodp.world import ColumnStats

    executor = Executor(tmp_path, nodes=("n0", "n1"))
    con = duckdb.connect()
    con.execute("CREATE TABLE f0 AS SELECT range AS i, range % 2 + 1 AS k FROM range(4)")
    con.execute("CREATE TABLE f1 AS SELECT 4 + range AS i, NULL::BIGINT AS k FROM range(4)")
    con.execute("CREATE TABLE d0 AS SELECT range + 1 AS k, (range + 1) * 10 AS v FROM range(2)")
    f0 = executor.node_dir("n0") / "f0.parquet"
    f1 = executor.node_dir("n1") / "f1.parquet"
    d0 = executor.node_dir("n0") / "d0.parquet"
    con.execute(f"COPY f0 TO '{f0.as_posix()}' (FORMAT PARQUET)")
    con.execute(f"COPY f1 TO '{f1.as_posix()}' (FORMAT PARQUET)")
    con.execute(f"COPY d0 TO '{d0.as_posix()}' (FORMAT PARQUET)")
    executor.register("facts", "n0", [f0], subset_id="f0")
    executor.register("facts", "n1", [f1], subset_id="f1")
    executor.register("dim", "n0", [d0], subset_id="d0")
    executor.set_columns("f1", [ColumnStats(name="k", null_count=4)])
    planner = SqlPlanner(
        executor,
        {"facts": ["f0", "f1"], "dim": ["d0"]},
        coordinator="n0",
        broadcast_max_rows=100_000,
    )
    result = planner.run("SELECT count(*) AS n FROM facts f JOIN dim d ON f.k = d.k")
    con2 = duckdb.connect()
    try:
        value = con2.execute(
            f"SELECT * FROM read_parquet('{result.path.as_posix()}')"
        ).fetchone()[0]
    finally:
        con2.close()
    assert value == 4
    join_nodes = {task.node for task in result.tasks if task.kind == StepKind.JOIN}
    assert "n1" not in join_nodes
    executor.close()
    con.close()
