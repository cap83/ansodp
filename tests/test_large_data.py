import duckdb

from ansodp.large_data import (
    benchmark_pipeline,
    benchmark_planner,
    benchmark_stats,
    generate_large_data,
    write_data_manifests,
)
from ansodp.manifest import ManifestStore


def test_large_data_generator_and_stats_benchmark(tmp_path):
    data = generate_large_data(
        tmp_path / "large",
        facts_rows=2_000,
        dim_rows=500,
        blocks=4,
        hot_fraction=0.9,
    )
    assert data["blocks"] == 4
    assert len(data["facts_paths"]) == 4
    assert data["dim"].exists()
    con = duckdb.connect()
    try:
        rows = sum(
            con.execute(
                f"SELECT count(*) FROM read_parquet('{path.as_posix()}')"
            ).fetchone()[0]
            for path in data["facts_paths"]
        )
    finally:
        con.close()
    assert rows == 2_000

    summary = benchmark_stats(
        data,
        out=tmp_path / "stats.jsonl",
        columns=["i", "k", "v"],
        sketch_distinct_limit=5_000,
    )
    assert summary["base_ms"] > 0
    assert summary["sketch_ms"] >= 0
    assert summary["sketch_records"] > 0
    assert summary["stats_bytes"] > 0


def test_large_data_snapshots_and_planner_benchmark(tmp_path):
    data = generate_large_data(
        tmp_path / "large",
        facts_rows=2_000,
        dim_rows=500,
        blocks=4,
        hot_fraction=0.9,
    )
    manifest_dir = tmp_path / "manifest"
    snapshots = write_data_manifests(data, manifest_dir)
    store = ManifestStore(manifest_dir)
    facts = store.current("facts")
    dim = store.current("dim")
    assert facts is not None and dim is not None
    assert facts.total_rows == 2_000
    assert dim.total_rows == 500
    assert snapshots["facts"] == facts.snapshot_id

    summary = benchmark_planner(data, tmp_path / "work", repeats=1)
    assert summary["values_match"]
    assert summary["direct"]["value"] == 2_000
    assert summary["planner"]["value"] == 2_000
    assert summary["planner"]["tasks"] > 0

    pipelined = benchmark_pipeline(data, tmp_path / "work_pipe", workers=2, repeats=1)
    assert pipelined["pipeline"] is True
    assert pipelined["workers"] == 2
    assert pipelined["value"] == 2_000
