import duckdb

from ansodp.executor import Executor
from ansodp.stats_catalog import (
    StatsCatalog,
    attach_to_executor,
    measure_distributions,
)


def test_measure_distributions_and_catalog(tmp_path):
    con = duckdb.connect()
    try:
        con.execute(
            "CREATE TABLE t AS SELECT range AS k, "
            "CASE WHEN range % 5 = 0 THEN NULL ELSE CAST(range % 7 AS VARCHAR) END AS v "
            "FROM range(100)"
        )
        records = measure_distributions(
            con, "t", table="t", subset="t", node="n0", columns=["k", "v"], top_k=3
        )
    finally:
        con.close()
    by_column = {record.column: record for record in records}
    assert by_column["k"].rows == 100
    assert by_column["k"].null_count == 0
    assert by_column["k"].min_value == "0"
    assert by_column["k"].max_value == "99"
    assert by_column["v"].null_count == 20
    assert by_column["v"].ndv == 7
    assert by_column["v"].top_values[0][1] > 0

    path = tmp_path / "stats.jsonl"
    catalog = StatsCatalog(records)
    assert catalog.write_jsonl(path) == 2
    loaded = StatsCatalog.from_jsonl(path)
    assert loaded.get("t", "v").ndv == 7
    assert len(loaded.to_column_stats("t")) == 2


def test_attach_stats_to_executor(tmp_path):
    executor = Executor(tmp_path / "exec", nodes=("n0",))
    con = duckdb.connect()
    con.execute("CREATE TABLE t AS SELECT range AS k FROM range(10)")
    path = executor.node_dir("n0") / "t.parquet"
    con.execute(f"COPY t TO '{path.as_posix()}' (FORMAT PARQUET)")
    con.close()
    executor.register("t", "n0", [path], subset_id="s")
    con = duckdb.connect()
    try:
        records = measure_distributions(
            con,
            f"read_parquet('{path.as_posix()}')",
            table="t",
            subset="s",
            node="n0",
            columns=["k"],
        )
    finally:
        con.close()
    attached = attach_to_executor(executor, StatsCatalog(records))
    assert attached == 1
    assert executor.subset("s").columns[0].ndv is not None
    executor.close()
