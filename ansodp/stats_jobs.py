"""Budgeted, prioritised sidecar-statistics jobs.

This is the smallest background loop prototype: jobs are derived from an
immutable snapshot, ordered by priority, and stopped when a time/job budget is
exhausted.  A later manager can run the same jobs in a worker process or
thread while queries keep reading the current snapshot.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

from .manifest import ManifestStore, Snapshot
from .stats_catalog import StatsCatalog, measure_distributions


@dataclass(frozen=True, slots=True)
class StatsJob:
    job_id: str
    table: str
    subset: str
    node: str
    source: str
    column: str
    priority: int = 0
    with_hll: bool = True
    with_bloom: bool = True
    hll_sample_fraction: float | None = None
    snapshot_id: str | None = None


def jobs_from_snapshot(
    snapshot: Snapshot,
    columns: Sequence[str],
    *,
    priority_columns: Sequence[str] = (),
    with_hll: bool = True,
    with_bloom: bool = True,
    hll_sample_fraction: float | None = None,
) -> list[StatsJob]:
    ordered = list(dict.fromkeys([*priority_columns, *columns]))
    priorities = {column: len(ordered) - index for index, column in enumerate(ordered)}
    jobs: list[StatsJob] = []
    for block in snapshot.blocks:
        source = f"read_parquet('{Path(block.path).as_posix()}')"
        for column in columns:
            jobs.append(
                StatsJob(
                    job_id=f"{snapshot.table}:{block.block_id}:{column}",
                    table=snapshot.table,
                    subset=block.block_id,
                    node=block.node,
                    source=source,
                    column=column,
                    priority=priorities.get(column, 0),
                    with_hll=with_hll,
                    with_bloom=with_bloom,
                    hll_sample_fraction=hll_sample_fraction,
                    snapshot_id=snapshot.snapshot_id,
                )
            )
    return jobs


def run_stats_jobs(
    jobs: Iterable[StatsJob],
    *,
    out: str | Path | None = None,
    max_seconds: float | None = None,
    max_jobs: int | None = None,
    sketch_distinct_limit: int = 100_000,
    sketch_precision: int = 12,
) -> dict[str, Any]:
    """Run jobs in priority order until the time or job budget is exhausted."""
    import duckdb

    ordered = sorted(jobs, key=lambda job: (-job.priority, job.job_id))
    started = time.perf_counter()
    catalog = StatsCatalog()
    ran: list[str] = []
    skipped: list[str] = []
    errors: list[dict[str, str]] = []
    stop_reason: str | None = None
    con = duckdb.connect()
    try:
        for job in ordered:
            elapsed = time.perf_counter() - started
            if stop_reason is None:
                if max_jobs is not None and len(ran) >= max_jobs:
                    stop_reason = "max_jobs"
                elif max_seconds is not None and elapsed >= max_seconds:
                    stop_reason = "max_seconds"
            if stop_reason is not None:
                skipped.append(job.job_id)
                continue
            try:
                records = measure_distributions(
                    con,
                    job.source,
                    table=job.table,
                    subset=job.subset,
                    node=job.node,
                    columns=[job.column],
                    with_sketches=False,
                    with_hll=job.with_hll,
                    with_bloom=job.with_bloom,
                    hll_sample_fraction=job.hll_sample_fraction,
                    sketch_distinct_limit=sketch_distinct_limit,
                    sketch_precision=sketch_precision,
                    snapshot_id=job.snapshot_id,
                )
                for record in records:
                    catalog.add(record)
                ran.append(job.job_id)
            except Exception as exc:  # keep partial progress visible
                errors.append({"job_id": job.job_id, "error": f"{type(exc).__name__}: {exc}"})
    finally:
        con.close()

    stats_path = Path(out) if out is not None else None
    if stats_path is not None:
        catalog.write_jsonl(stats_path)
    return {
        "jobs_total": len(ordered),
        "jobs_run": len(ran),
        "jobs_skipped": len(skipped),
        "budget_exhausted": bool(skipped),
        "stop_reason": stop_reason,
        "elapsed_ms": (time.perf_counter() - started) * 1000.0,
        "records": len(catalog),
        "errors": errors,
        "ran": ran,
        "skipped": skipped,
        "stats": stats_path.as_posix() if stats_path is not None else None,
        "stats_bytes": stats_path.stat().st_size if stats_path is not None and stats_path.exists() else None,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run budgeted sidecar-statistics jobs")
    parser.add_argument("--manifest-root", required=True)
    parser.add_argument("--table", default="facts")
    parser.add_argument("--columns", default="k,i,v")
    parser.add_argument("--priority-columns", default="k")
    parser.add_argument("--mode", choices=("both", "hll", "bloom", "none"), default="hll")
    parser.add_argument("--hll-sample", type=float, default=None)
    parser.add_argument("--sketch-limit", type=int, default=100_000)
    parser.add_argument("--budget-s", type=float, default=None)
    parser.add_argument("--max-jobs", type=int, default=None)
    parser.add_argument("--out", default=None)
    parser.add_argument("--snapshot-id", default=None)
    args = parser.parse_args(argv)
    store = ManifestStore(args.manifest_root)
    snapshot = (
        store.read(args.table, args.snapshot_id)
        if args.snapshot_id
        else store.current(args.table)
    )
    if snapshot is None:
        raise SystemExit(f"no snapshot for table '{args.table}'")
    jobs = jobs_from_snapshot(
        snapshot,
        [column.strip() for column in args.columns.split(",") if column.strip()],
        priority_columns=[column.strip() for column in args.priority_columns.split(",") if column.strip()],
        with_hll=args.mode in ("both", "hll"),
        with_bloom=args.mode in ("both", "bloom"),
        hll_sample_fraction=args.hll_sample,
    )
    summary = run_stats_jobs(
        jobs,
        out=args.out,
        max_seconds=args.budget_s,
        max_jobs=args.max_jobs,
        sketch_distinct_limit=args.sketch_limit,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
