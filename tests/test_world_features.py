from ansodp.world import ColumnStats, NodeCapacity, NodeLoad, ShardStats, TableStats, Topology, WorldSnapshot
from ansodp.world_features import subtree_tables, world_features


def _snapshot():
    return WorldSnapshot(
        snapshot_id="s1",
        taken_at="2026-01-01T00:00:00+00:00",
        topology=Topology(
            (NodeCapacity("n0", cores=8, disk_total_bytes=1000, disk_free_bytes=400),)
        ),
        tables=(
            TableStats(
                name="orders",
                rows=1_000_000,
                columns=(
                    ColumnStats("o_id", ndv=1_000_000),
                    ColumnStats("o_customer", ndv=150_000),
                    ColumnStats("o_status", ndv=2, top_values=(("F", 600_000), ("O", 400_000))),
                ),
                shards=(ShardStats("main", "n0", 1_000_000, None),),
            ),
            TableStats(
                name="lineitem",
                rows=6_000_000,
                columns=(ColumnStats("l_order", ndv=1_500_000),),
                shards=(ShardStats("main", "n0", 6_000_000, None),),
            ),
        ),
    )


def _join_plan():
    return {
        "name": "HASH_JOIN",
        "extra_info": {"Conditions": "o_customer = l_orderkey"},
        "children": [
            {"name": "SEQ_SCAN", "extra_info": {"Table": "memory.main.orders"}, "children": []},
            {
                "name": "PROJECTION",
                "extra_info": {},
                "children": [
                    {"name": "SEQ_SCAN", "extra_info": {"Table": "memory.main.lineitem"}, "children": []},
                ],
            },
        ],
    }


def test_subtree_tables_resolve_main_and_schema_names():
    snapshot = _snapshot()
    assert subtree_tables(_join_plan(), snapshot) == ["orders", "lineitem"]

    demo = WorldSnapshot(
        snapshot_id="s2",
        taken_at="t",
        topology=Topology(()),
        tables=(TableStats(name="demo.users", rows=10),),
    )
    node = {"name": "SEQ_SCAN", "extra_info": {"Table": "memory.demo.users"}, "children": []}
    assert subtree_tables(node, demo) == ["demo.users"]


def test_world_features_include_sizes_skew_and_join_keys():
    features = world_features(_snapshot(), _join_plan(), "n0")
    assert features["cluster_nodes"] == 1.0
    assert features["node_cores"] == 8.0
    assert features["node_disk_free_fraction"] == 0.4
    assert features["table_count"] == 2.0
    assert features["table_rows_max"] == 6_000_000.0
    assert features["table_rows_sum"] == 7_000_000.0
    assert features["skew_top1_max"] == 0.6
    # o_customer (150k) is a column of the join condition, l_orderkey is not
    assert features["join_key_ndv_max"] == 150_000.0


def test_load_metrics_become_features():
    from dataclasses import replace

    snapshot = _snapshot()
    snapshot = replace(
        snapshot,
        loads=(
            NodeLoad("n0", age_seconds=5.0, cpu_util=0.25, disk_util=0.6, net_util=0.1, running_tasks=2, alive=True),
        ),
    )
    features = world_features(snapshot, _join_plan(), "n0")
    assert features["node_cpu_util"] == 0.25
    assert features["node_disk_util"] == 0.6
    assert features["node_net_util"] == 0.1
    assert features["node_running_tasks"] == 2.0
    assert features["node_load_age_s"] == 5.0
    assert features["node_alive"] == 1.0
    assert features["cluster_cpu_max"] == 0.25
    assert features["cluster_dead_nodes"] == 0.0


def test_missing_metric_is_absent_not_zero():
    from dataclasses import replace

    snapshot = replace(_snapshot(), loads=(NodeLoad("n0", alive=True),))
    features = world_features(snapshot, _join_plan(), "n0")
    assert "node_cpu_util" not in features
    assert "node_disk_util" not in features
    assert "node_net_util" not in features
    assert features["node_alive"] == 1.0
    # no reported values at all: cluster aggregates are absent too
    assert "cluster_cpu_max" not in features


def test_missing_conditions_and_unknown_cluster_degrade_gracefully():
    snapshot = _snapshot()
    features = world_features(snapshot, {"name": "SEQ_SCAN", "extra_info": {"Table": "memory.main.orders"}}, "ghost")
    assert features["table_count"] == 1.0
    assert "join_key_ndv_max" not in features
    # unknown node falls back to the first one instead of raising
    assert features["node_cores"] == 8.0
