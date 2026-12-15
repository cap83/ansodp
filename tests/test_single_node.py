from ansodp.single_node import benchmark


def test_single_node_benchmark_matches_direct(tmp_path):
    summary = benchmark(
        tmp_path / "single", facts_rows=2_000, dim_rows=500, hot_fraction=0.9, repeats=1
    )
    assert summary["all_values_match"]
    direct = summary["variants"][0]
    planner = summary["variants"][2]
    assert direct["value"] == planner["value"] == 2_000
    assert planner["threads"] == 1
    assert planner["tasks"] > 0
