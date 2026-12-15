import duckdb

from ansodp.large_data import benchmark_stats, generate_large_data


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
