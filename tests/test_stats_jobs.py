import json

from ansodp.large_data import generate_large_data, write_data_manifests
from ansodp.manifest import ManifestStore
from ansodp.stats_jobs import jobs_from_snapshot, run_stats_jobs


def test_jobs_from_snapshot_prioritize_and_respect_budget(tmp_path):
    data = generate_large_data(
        tmp_path / "data", facts_rows=1_000, dim_rows=200, blocks=2, hot_fraction=0.9
    )
    manifest_dir = tmp_path / "manifest"
    write_data_manifests(data, manifest_dir)
    store = ManifestStore(manifest_dir)
    snapshot = store.current("facts")
    assert snapshot is not None
    jobs = jobs_from_snapshot(
        snapshot,
        ["k", "i", "v"],
        priority_columns=["k"],
        with_hll=True,
        with_bloom=False,
        hll_sample_fraction=0.5,
    )
    assert len(jobs) == 6
    assert jobs[0].column == "k"
    summary = run_stats_jobs(jobs, max_jobs=1, out=tmp_path / "stats.jsonl")
    assert summary["jobs_total"] == 6
    assert summary["jobs_run"] == 1
    assert summary["jobs_skipped"] == 5
    assert summary["budget_exhausted"] is True
    assert summary["stop_reason"] == "max_jobs"
    records = [
        json.loads(line)
        for line in (tmp_path / "stats.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert len(records) == 1
    assert records[0]["snapshot_id"] == snapshot.snapshot_id
    assert records[0]["column"] == "k"


def test_run_stats_jobs_collects_all_without_budget(tmp_path):
    data = generate_large_data(
        tmp_path / "data", facts_rows=500, dim_rows=100, blocks=2, hot_fraction=0.9
    )
    manifest_dir = tmp_path / "manifest"
    write_data_manifests(data, manifest_dir)
    snapshot = ManifestStore(manifest_dir).current("facts")
    assert snapshot is not None
    jobs = jobs_from_snapshot(snapshot, ["k", "v"], with_hll=True, with_bloom=False)
    summary = run_stats_jobs(jobs, out=tmp_path / "stats.jsonl")
    assert summary["jobs_run"] == 4
    assert summary["jobs_skipped"] == 0
    assert summary["records"] == 4
    assert summary["stats_bytes"] > 0
