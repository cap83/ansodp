import duckdb

from ansodp.executor import Executor
from ansodp.planner import SqlPlanner
from ansodp.subset import StepKind


def _prepare(tmp_path, *, max_workers=4):
    executor = Executor(tmp_path, nodes=("n0",), max_workers=max_workers, duckdb_threads=1)
    con = duckdb.connect()
    con.execute("CREATE TABLE ref_facts AS SELECT range AS i, range % 50 AS k FROM range(4000)")
    con.execute("CREATE TABLE ref_dim AS SELECT range AS k, range % 7 AS v FROM range(50)")
    facts_ids = []
    for block in range(4):
        path = executor.node_dir("n0") / f"facts-{block}.parquet"
        con.execute(
            f"COPY (SELECT range AS i, range % 50 AS k FROM range(4000) "
            f"WHERE range % 4 = {block}) TO '{path.as_posix()}' (FORMAT PARQUET)"
        )
        facts_ids.append(executor.register("facts", "n0", [path], subset_id=f"f{block}").id)
    dim_path = executor.node_dir("n0") / "dim.parquet"
    con.execute(f"COPY ref_dim TO '{dim_path.as_posix()}' (FORMAT PARQUET)")
    dim_id = executor.register("dim", "n0", [dim_path], subset_id="d").id
    return executor, con, facts_ids, dim_id


def _read_scalar(path):
    con = duckdb.connect()
    try:
        return con.execute(f"SELECT * FROM read_parquet('{path.as_posix()}')").fetchone()[0]
    finally:
        con.close()


def test_pipeline_block_aggregate_matches_direct(tmp_path):
    executor, con, facts_ids, dim_id = _prepare(tmp_path)
    planner = SqlPlanner(
        executor,
        {"facts": facts_ids, "dim": [dim_id]},
        coordinator="n0",
        broadcast_max_rows=100_000,
        pipeline=True,
    )
    result = planner.run("SELECT count(*) AS n FROM facts f JOIN dim d ON f.k = d.k")
    expected = con.execute(
        "SELECT count(*) FROM ref_facts f JOIN ref_dim d ON f.k = d.k"
    ).fetchone()[0]
    assert _read_scalar(result.path) == expected == 4000
    pipeline_tasks = [task for task in result.tasks if task.kind == StepKind.PIPELINE]
    assert pipeline_tasks
    modes = {task.details.get("mode") for task in pipeline_tasks}
    assert "block" in modes and "combine" in modes
    executor.close()
    con.close()


def test_pipeline_combines_multiple_global_aggregates(tmp_path):
    executor, con, facts_ids, dim_id = _prepare(tmp_path)
    planner = SqlPlanner(
        executor,
        {"facts": facts_ids, "dim": [dim_id]},
        coordinator="n0",
        broadcast_max_rows=100_000,
        pipeline=True,
    )
    result = planner.run(
        "SELECT count(*) AS n, sum(f.i) AS s, min(f.i) AS lo, max(f.i) AS hi "
        "FROM facts f JOIN dim d ON f.k = d.k"
    )
    expected = con.execute(
        "SELECT count(*), sum(f.i), min(f.i), max(f.i) "
        "FROM ref_facts f JOIN ref_dim d ON f.k = d.k"
    ).fetchone()
    actual = con.execute(
        f"SELECT * FROM read_parquet('{result.path.as_posix()}')"
    ).fetchone()
    assert actual == expected
    executor.close()
    con.close()


def test_pipeline_count_distinct_falls_back_to_fused(tmp_path):
    executor, con, facts_ids, dim_id = _prepare(tmp_path)
    planner = SqlPlanner(
        executor,
        {"facts": facts_ids, "dim": [dim_id]},
        coordinator="n0",
        broadcast_max_rows=100_000,
        pipeline=True,
    )
    result = planner.run(
        "SELECT count(DISTINCT f.k) AS n FROM facts f JOIN dim d ON f.k = d.k"
    )
    assert _read_scalar(result.path) == 50
    pipeline_tasks = [task for task in result.tasks if task.kind == StepKind.PIPELINE]
    assert {task.details.get("mode") for task in pipeline_tasks} == {"fused"}
    executor.close()
    con.close()


def test_pipeline_fused_query_with_order_limit(tmp_path):
    executor, con, facts_ids, dim_id = _prepare(tmp_path, max_workers=1)
    planner = SqlPlanner(
        executor,
        {"facts": facts_ids, "dim": [dim_id]},
        coordinator="n0",
        broadcast_max_rows=100_000,
        pipeline=True,
    )
    result = planner.run(
        "SELECT f.i, d.v FROM facts f JOIN dim d ON f.k = d.k ORDER BY f.i LIMIT 5"
    )
    assert result.rows == 5
    first = con.execute(
        "SELECT f.i, d.v FROM ref_facts f JOIN ref_dim d ON f.k = d.k ORDER BY f.i LIMIT 5"
    ).fetchall()
    actual = con.execute(
        f"SELECT * FROM read_parquet('{result.path.as_posix()}')"
    ).fetchall()
    assert actual == first
    assert result.tasks[-1].kind == StepKind.PIPELINE
    assert result.tasks[-1].details.get("mode") == "fused"
    executor.close()
    con.close()
