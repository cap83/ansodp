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


def test_single_node_benchmark_with_pipeline_workers(tmp_path):
    summary = benchmark(
        tmp_path / "single_pipeline",
        facts_rows=2_000,
        dim_rows=500,
        hot_fraction=0.9,
        facts_parts=4,
        repeats=1,
        pipeline_workers=2,
    )
    assert summary["all_values_match"]
    pipeline_variant = summary["variants"][-1]
    assert pipeline_variant["pipeline"] is True
    assert pipeline_variant["workers"] == 2
    assert pipeline_variant["value"] == 2_000


def test_single_node_benchmark_supports_multiple_facts_blocks(tmp_path):
    summary = benchmark(
        tmp_path / "single_blocks",
        facts_rows=2_000,
        dim_rows=500,
        hot_fraction=0.9,
        facts_parts=4,
        repeats=1,
    )
    assert summary["all_values_match"]
    assert summary["facts_parts"] == 4
    assert summary["variants"][0]["value"] == summary["variants"][2]["value"] == 2_000
