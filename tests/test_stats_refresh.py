import pytest

duckdb = pytest.importorskip("duckdb")

from ansodp.stats_refresh import measure_table_stats, refresh_snapshot_stats  # noqa: E402
from ansodp.world import collect_snapshot, single_node_topology  # noqa: E402


def _connection():
    con = duckdb.connect()
    con.execute("CREATE TABLE t AS SELECT range AS i, range % 10 AS k FROM range(1000)")
    return con


def test_full_scan_measures_rows_ndv_and_top_values():
    stats = measure_table_stats(_connection(), "t", top_k=3)
    assert stats.rows == 1000
    assert stats.sample_fraction is None
    column = next(column for column in stats.columns if column.name == "k")
    assert column.ndv is not None and 8 <= column.ndv <= 12
    assert column.top_values and column.top_values[0][1] == 100


def test_refresh_updates_rows_and_only_requested_columns():
    con = _connection()
    snapshot = collect_snapshot(con, topology=single_node_topology())
    old = snapshot.table("t")
    con.execute("INSERT INTO t VALUES (1000, 5), (1001, 5)")

    refreshed = refresh_snapshot_stats(con, snapshot, "t", columns=["k"])

    assert refreshed.snapshot_id != snapshot.snapshot_id
    table = refreshed.table("t")
    assert table.rows == 1002
    assert table.column("k").top_values[0][1] == 102  # 100 old + 2 new
    assert table.column("i") == old.column("i")  # untouched column carried over
    assert refreshed.topology == snapshot.topology


def test_sample_fraction_is_recorded_and_scaled_back():
    stats = measure_table_stats(_connection(), "t", sample_fraction=0.1)
    assert stats.sample_fraction == 0.1
    assert 800 <= stats.rows <= 1200
    with pytest.raises(ValueError):
        measure_table_stats(_connection(), "t", sample_fraction=0.0)
    with pytest.raises(ValueError):
        measure_table_stats(_connection(), "t", sample_fraction=1.5)


def test_unknown_table_or_column_raises():
    con = _connection()
    snapshot = collect_snapshot(con, topology=single_node_topology())
    with pytest.raises(KeyError):
        refresh_snapshot_stats(con, snapshot, "nope")
    with pytest.raises(KeyError):
        refresh_snapshot_stats(con, snapshot, "t", columns=["nope"])
