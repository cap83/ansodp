import duckdb
import pytest

from ansodp.executor import Executor, ExecutorError, NodeUnavailableError, WorkInfeasibleError
from ansodp.subset import StepKind, TaskState


@pytest.fixture()
def executor(tmp_path):
    executor = Executor(tmp_path, nodes=("n0", "n1", "n2"))
    yield executor
    executor.close()


def _write(con, query, path):
    con.execute(f"COPY ({query}) TO '{path.as_posix()}' (FORMAT PARQUET)")


def _source_tables(executor):
    con = duckdb.connect()
    a_path = executor.node_dir("n0") / "a.parquet"
    b_path = executor.node_dir("n1") / "b.parquet"
    _write(con, "SELECT range AS i, range % 50 AS k FROM range(1000)", a_path)
    _write(con, "SELECT range AS k, range % 7 AS v FROM range(50)", b_path)
    a = executor.register("a", "n0", [a_path], subset_id="a")
    b = executor.register("b", "n1", [b_path], subset_id="b")
    return con, a, b


def test_register_measures_rows_and_bytes(executor):
    con, a, b = _source_tables(executor)
    assert a.rows == 1000 and a.bytes > 0
    assert b.rows == 50
    assert executor.subset("a") == a


def test_filter_materializes_and_records_a_task(executor):
    con, a, _ = _source_tables(executor)
    task = executor.filter("a", "k = 1")
    assert task.kind == StepKind.FILTER
    assert task.state == TaskState.DONE
    assert task.rows_out == 20  # 1000 rows, k = i % 50
    output = executor.subset(task.outputs[0])
    assert output.rows == 20
    assert output.node == "n0"
    assert executor.files(output.id)


def test_project_keeps_requested_columns(executor):
    _, a, _ = _source_tables(executor)
    task = executor.project("a", ["k"])
    path = executor.files(task.outputs[0])[0]
    columns = duckdb.connect().execute(f"SELECT * FROM read_parquet('{path.as_posix()}')").description
    assert [column[0] for column in columns] == ["k"]


def test_shuffle_splits_into_partitions_and_preserves_rows(executor):
    _, a, _ = _source_tables(executor)
    tasks = executor.shuffle("a", ["k"], partitions=4)
    assert len(tasks) == 4
    assert all(task.kind == StepKind.SHUFFLE and task.state == TaskState.DONE for task in tasks)
    assert sum(task.rows_out for task in tasks) == 1000
    nodes = {executor.subset(task.outputs[0]).node for task in tasks}
    assert len(nodes) > 1  # partitions are spread across virtual nodes


def test_replicate_copies_and_updates_locations(executor):
    _, b, _ = _source_tables(executor)
    task = executor.replicate("b", "n2")
    assert task.kind == StepKind.REPLICATE
    updated = executor.subset("b")
    assert updated.replicas == ("n2",)
    assert updated.is_available_on("n2")
    assert executor.files("b", "n2")[0].exists()
    with pytest.raises(ExecutorError):
        executor.replicate("b", "n2")
    with pytest.raises(ExecutorError):
        executor.replicate("b", "n1")  # the home node is not a replica target


def test_join_requires_local_availability(executor):
    _, a, b = _source_tables(executor)
    partitions = executor.shuffle("a", ["k"], partitions=2)
    first = executor.subset(partitions[0].outputs[0])
    # b lives on n1 only; joining on a node without b must be refused
    with pytest.raises(ExecutorError):
        executor.join([partitions[0].outputs[0]], ["b"], "l.k = r.k", first.node)
    executor.replicate("b", first.node)
    task = executor.join(
        [partitions[0].outputs[0]], ["b"], "l.k = r.k", first.node, projection="l.i, l.k, r.v"
    )
    assert task.kind == StepKind.JOIN
    assert task.rows_out is not None and task.rows_out > 0


def test_shuffle_join_gather_matches_reference(executor):
    con, a, b = _source_tables(executor)
    partitions = executor.shuffle("a", ["k"], partitions=4)
    for node in executor.nodes:
        if not executor.subset("b").is_available_on(node):
            executor.replicate("b", node)
    joined: list[str] = []
    for task in partitions:
        node = executor.subset(task.outputs[0]).node
        result = executor.join([task.outputs[0]], ["b"], "l.k = r.k", node, projection="l.i, l.k, r.v")
        joined.append(result.outputs[0])
    gathered = executor.gather(joined, "n2")
    output = executor.subset(gathered.outputs[0])
    path = executor.files(output.id)[0]

    reference = con.execute(
        "SELECT count(*), sum(v) FROM (SELECT range AS i, range % 50 AS k FROM range(1000)) a "
        "JOIN (SELECT range AS k, range % 7 AS v FROM range(50)) b USING (k)"
    ).fetchone()
    actual = con.execute(
        f"SELECT count(*), sum(v) FROM read_parquet('{path.as_posix()}')"
    ).fetchone()
    assert actual == reference
    assert output.rows == reference[0]


def test_aggregate_groups_rows(executor):
    _, a, _ = _source_tables(executor)
    task = executor.aggregate("a", ["k"], [("count(*)", "cnt"), ('sum("i")', "total")])
    assert task.kind == StepKind.AGGREGATE
    assert task.rows_out == 50
    path = executor.files(task.outputs[0])[0]
    con = duckdb.connect()
    count_rows, total_rows, total_sum = con.execute(
        f"SELECT count(*), sum(cnt), sum(total) FROM read_parquet('{path.as_posix()}')"
    ).fetchone()
    assert count_rows == 50
    assert total_rows == 1000
    assert total_sum == 1000 * 999 // 2


def test_sort_and_limit(executor):
    _, a, _ = _source_tables(executor)
    sorted_task = executor.sort("a", [("i", True)])
    assert sorted_task.kind == StepKind.SORT
    limited = executor.limit(sorted_task.outputs[0], 5)
    assert limited.kind == StepKind.LIMIT
    assert limited.rows_out == 5
    path = executor.files(limited.outputs[0])[0]
    con = duckdb.connect()
    values = [row[0] for row in con.execute(f"SELECT i FROM read_parquet('{path.as_posix()}')").fetchall()]
    assert values == [999, 998, 997, 996, 995]


def test_derive_adds_computed_column(executor):
    _, a, _ = _source_tables(executor)
    task = executor.derive("a", ["*", 'CAST("i" % 3 AS INTEGER) AS "bucket"'])
    assert task.kind == StepKind.MAP
    path = executor.files(task.outputs[0])[0]
    con = duckdb.connect()
    columns = [row[0] for row in con.execute(f"DESCRIBE SELECT * FROM read_parquet('{path.as_posix()}')").fetchall()]
    assert columns == ["i", "k", "bucket"]
    assert con.execute(f"SELECT count(*) FROM read_parquet('{path.as_posix()}')").fetchone()[0] == 1000


def test_measure_stats_updates_subset_columns(executor):
    _, a, _ = _source_tables(executor)
    measured = executor.measure_stats("a", ["k"], top_k=2)
    assert measured["k"]["ndv"] is not None and 45 <= measured["k"]["ndv"] <= 55
    assert len(measured["k"]["top_values"]) == 2
    assert executor.subset("a").column("k").ndv == measured["k"]["ndv"]


def test_ensure_live_promotes_a_replica(executor):
    _, _, b = _source_tables(executor)
    executor.replicate("b", "n2")
    executor.fail_node("n1")
    promoted = executor.ensure_live("b")
    assert promoted.node == "n2"
    assert executor.ensure_live("b").node == "n2"


def test_failed_node_records_a_failed_task(executor):
    _, _, b = _source_tables(executor)
    executor.fail_node("n2")
    with pytest.raises(NodeUnavailableError):
        executor.replicate("b", "n2")
    failed = executor.tasks[-1]
    assert failed.state == TaskState.FAILED
    assert failed.kind == StepKind.REPLICATE
    assert failed.error and "NodeUnavailableError" in failed.error
    # the failure is in the trace, and no output subset was registered
    line = executor.trace_path.read_text(encoding="utf-8").strip().splitlines()[-1]
    assert '"state": "failed"' in line and "error" in line
    assert len(executor.subsets) == 2


def test_feasibility_uses_replicas_and_reports_missing(executor):
    _, _, b = _source_tables(executor)
    executor.replicate("b", "n2")
    executor.fail_node("n1")
    feasible = executor.assess_feasibility(["b"])
    assert feasible.feasible is True
    assert feasible.missing == ()
    assert ("b", "n2") in feasible.available

    executor.fail_node("n2")
    infeasible = executor.assess_feasibility(["b"])
    assert infeasible.feasible is False
    assert infeasible.missing == ("b",)
    with pytest.raises(WorkInfeasibleError):
        infeasible.require()

    executor.restore_node("n1")
    assert executor.assess_feasibility(["b"]).feasible is True


def test_work_continues_from_a_replica_after_node_loss(executor):
    _, a, b = _source_tables(executor)
    partitions = executor.shuffle("a", ["k"], partitions=2)
    first_id = partitions[0].outputs[0]
    # make a replica of the partition (home n0) and of b on n2, then lose n0
    executor.replicate(first_id, "n2")
    executor.replicate("b", "n2")
    executor.fail_node("n0")
    assert executor.assess_feasibility([first_id, "b"]).feasible is True
    task = executor.join([first_id], ["b"], "l.k = r.k", "n2", projection="l.i, l.k, r.v")
    assert task.state == TaskState.DONE
    assert task.rows_out and task.rows_out > 0


def test_unrecoverable_input_returns_explicit_error(executor):
    _, a, b = _source_tables(executor)
    executor.fail_node("n1")  # b lives only on n1
    assessment = executor.assess_feasibility(["b"])
    assert assessment.feasible is False
    with pytest.raises(WorkInfeasibleError) as error:
        assessment.require()
    assert "b" in str(error.value)


def test_trace_written_for_every_task(executor):
    import json

    _, a, b = _source_tables(executor)
    executor.filter("a", "k < 10")
    executor.measure_stats("a", ["k"])
    lines = executor.trace_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == len(executor.tasks)
    payload = json.loads(lines[0])
    assert payload["kind"] == "filter"
    assert payload["state"] == "done"
    assert payload["latency_ms"] >= 0


def test_value_shuffle_spreads_small_integer_salt_values(tmp_path):
    executor = Executor(tmp_path, nodes=("n0", "n1"))
    con = duckdb.connect()
    path = executor.node_dir("n0") / "salt.parquet"
    con.execute(
        f"COPY (SELECT range AS i, CAST(range % 4 AS INTEGER) AS salt FROM range(4000)) "
        f"TO '{path.as_posix()}' (FORMAT PARQUET)"
    )
    executor.register("s", "n0", [path], subset_id="s")
    tasks = executor.shuffle("s", ["salt"], partitions=2, by_hash=False)
    assert all(task.rows_out and task.rows_out > 0 for task in tasks)
    assert sum(task.rows_out for task in tasks) == 4000
    executor.close()
    con.close()


def test_duckdb_threads_can_be_forced_to_one(tmp_path):
    executor = Executor(tmp_path, nodes=("n0",), duckdb_threads=1)
    try:
        row = executor._con().execute("SELECT current_setting('threads')").fetchone()
        assert row == (1,)
    finally:
        executor.close()


def test_duckdb_memory_limit_can_be_set(tmp_path):
    executor = Executor(tmp_path, nodes=("n0",), duckdb_memory_limit_mb=256)
    try:
        value = str(
            executor._con().execute("SELECT current_setting('memory_limit')").fetchone()[0]
        )
        amount = float(value.split()[0])
        assert "MiB" in value and 0 < amount <= 256
    finally:
        executor.close()
