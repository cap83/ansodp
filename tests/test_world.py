import pytest

from ansodp.world import (
    ColumnStats,
    NodeCapacity,
    NodeLoad,
    ShardStats,
    TableStats,
    Topology,
    WorldLog,
    WorldSnapshot,
    collect_snapshot,
    collect_table_stats,
    virtual_topology,
)


def test_topology_validation():
    assert Topology(()).validate()
    bad = Topology((NodeCapacity("a", disk_total_bytes=100, disk_free_bytes=200),))
    assert any("free" in problem for problem in bad.validate())


def test_virtual_topology_counts_and_names():
    topology = virtual_topology(3)
    assert topology.names() == ["n0", "n1", "n2"]
    assert topology.validate() == []
    assert topology.node("n1").cores is not None


def test_node_load_validation():
    with pytest.raises(ValueError):
        NodeLoad("n0", cpu_util=1.5)
    with pytest.raises(ValueError):
        NodeLoad("n0", disk_util=-0.1)
    with pytest.raises(ValueError):
        NodeLoad("n0", age_seconds=-1)
    with pytest.raises(ValueError):
        NodeLoad("n0", net_util=2.0)
    assert NodeLoad("n0", cpu_util=0.5, alive=True).cpu_util == 0.5


def test_snapshot_with_loads_roundtrip(tmp_path):
    snapshot = WorldSnapshot(
        snapshot_id="s1",
        taken_at="t",
        topology=Topology((NodeCapacity("n0"), NodeCapacity("n1"))),
        loads=(
            NodeLoad("n0", age_seconds=2.0, cpu_util=0.25, disk_util=0.6, net_util=0.1, running_tasks=3),
            NodeLoad("n1", cpu_util=None, alive=False),
        ),
    )
    log = WorldLog(tmp_path / "world.jsonl")
    log.write(snapshot, mode="w")
    assert log.latest() == snapshot
    assert snapshot.validate() == []


def test_unknown_node_load_is_reported():
    snapshot = WorldSnapshot(
        snapshot_id="s1",
        taken_at="t",
        topology=Topology((NodeCapacity("n0"),)),
        loads=(NodeLoad("ghost", cpu_util=0.5),),
    )
    assert any("ghost" in problem for problem in snapshot.validate())


def test_snapshot_roundtrip(tmp_path):
    snapshot = WorldSnapshot(
        snapshot_id="s1",
        taken_at="2026-01-01T00:00:00+00:00",
        topology=Topology((NodeCapacity("n0", cores=4, disk_total_bytes=1000, disk_free_bytes=600),)),
        tables=(
            TableStats(
                name="t",
                rows=10,
                columns=(ColumnStats("k", ndv=3, top_values=(("a", 6), ("b", 4))),),
                shards=(ShardStats("main", "n0", 10, None),),
            ),
        ),
    )
    log = WorldLog(tmp_path / "world.jsonl")
    log.write(snapshot, mode="w")
    assert log.latest() == snapshot


duckdb = pytest.importorskip("duckdb")


def test_collect_table_stats_has_rows_ndv_and_heavy_hitters():
    con = duckdb.connect()
    con.execute("CREATE TABLE t(k VARCHAR, v INT)")
    con.execute("INSERT INTO t VALUES ('a', 1), ('a', 2), ('b', 3)")
    con.execute("CREATE SCHEMA demo")
    con.execute("CREATE TABLE demo.u AS SELECT 1 AS x")
    stats = {table.name: table for table in collect_table_stats(con)}
    assert stats["t"].rows == 3
    column = stats["t"].column("k")
    assert column.ndv is not None and column.ndv >= 2
    assert column.top_values[0][0] == "a"
    assert column.top_values[0][1] == 2
    assert "demo.u" in stats


def test_collect_snapshot_places_shards_on_declared_node():
    con = duckdb.connect()
    con.execute("CREATE TABLE t AS SELECT range AS i FROM range(100)")
    snapshot = collect_snapshot(con, topology=virtual_topology(3))
    assert snapshot.topology.names() == ["n0", "n1", "n2"]
    assert snapshot.table("t").shards[0].node == "n0"
    assert snapshot.table("t").rows == 100
