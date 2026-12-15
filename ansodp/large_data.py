"""Generate larger synthetic single-node parquet datasets and measure stats cost.

The tiny single-node datasets are useful for correctness but not for learning the
cost of statistics: on small inputs metadata overhead dominates.  This module
writes configurable, block-sized facts files plus one dimension file and can
measure the incremental cost of Bloom/HLL sidecar collection.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import time
from pathlib import Path
from typing import Any, Sequence

from .manifest import BlockRef, ManifestStore, Snapshot, make_snapshot
from .stats_catalog import StatsCatalog, measure_distributions


def generate_large_data(
    root: str | Path,
    *,
    facts_rows: int = 5_000_000,
    dim_rows: int = 500_000,
    blocks: int = 8,
    hot_fraction: float = 0.9,
) -> dict[str, Any]:
    """Write facts as ``blocks`` parquet files and a dim parquet on one node."""
    if facts_rows < 1 or dim_rows < 1 or blocks < 1:
        raise ValueError("facts_rows, dim_rows and blocks must be >= 1")
    if not 0 <= hot_fraction <= 1:
        raise ValueError("hot_fraction must be in [0, 1]")
    import duckdb

    root = Path(root)
    if root.exists():
        shutil.rmtree(root)
    node = root / "nodes" / "n0"
    node.mkdir(parents=True, exist_ok=True)
    block_rows = max(1, math.ceil(facts_rows / blocks))
    hot_rows = int(facts_rows * hot_fraction)
    con = duckdb.connect()
    facts_block_rows: list[int] = []
    try:
        facts_paths: list[Path] = []
        for block in range(blocks):
            start = block * block_rows
            end = min(facts_rows, start + block_rows)
            if start >= end:
                break
            path = node / f"facts-{block}.parquet"
            query = (
                "SELECT range AS i, "
                f"CASE WHEN range < {hot_rows} THEN 0 ELSE range % {dim_rows} END AS k, "
                "range % 7 AS v "
                f"FROM range({start}, {end})"
            )
            con.execute(f"COPY ({query}) TO '{path.as_posix()}' (FORMAT PARQUET)")
            facts_paths.append(path)
            facts_block_rows.append(end - start)
        dim_path = node / "dim.parquet"
        con.execute(
            f"COPY (SELECT range AS k, range % 7 AS v FROM range({dim_rows})) "
            f"TO '{dim_path.as_posix()}' (FORMAT PARQUET)"
        )
    finally:
        con.close()
    return {
        "facts_paths": facts_paths,
        "dim": dim_path,
        "facts_rows": facts_rows,
        "dim_rows": dim_rows,
        "blocks": len(facts_paths),
        "facts_block_rows": facts_block_rows,
        "hot_fraction": hot_fraction,
        "node_root": node,
    }


def snapshot_for_data(
    data: dict[str, Any],
    *,
    table: str = "facts",
    snapshot_id: str | None = None,
    parent_id: str | None = None,
) -> Snapshot:
    """Build an immutable snapshot from the files returned by generate_large_data."""
    if table == "facts":
        rows_values = data.get("facts_block_rows") or [None] * len(data["facts_paths"])
        blocks = [
            BlockRef(
                block_id=f"facts-{index}",
                table="facts",
                path=Path(path).as_posix(),
                rows=(
                    int(rows_values[index]) if index < len(rows_values) and rows_values[index] is not None else None
                ),
                bytes=Path(path).stat().st_size,
                node="n0",
            )
            for index, path in enumerate(data["facts_paths"])
        ]
    elif table == "dim":
        path = Path(data["dim"])
        blocks = [
            BlockRef(
                block_id="dim-0",
                table="dim",
                path=path.as_posix(),
                rows=int(data["dim_rows"]),
                bytes=path.stat().st_size,
                node="n0",
            )
        ]
    else:
        raise ValueError(f"unsupported table '{table}'")
    return make_snapshot(
        table,
        blocks,
        snapshot_id=snapshot_id,
        parent_id=parent_id,
        metadata={"generator": "large_data"},
    )


def write_data_manifests(
    data: dict[str, Any],
    manifest_dir: str | Path,
    *,
    snapshot_ids: dict[str, str] | None = None,
) -> dict[str, str]:
    """Write facts and dim snapshots into a ManifestStore; return ids by table."""
    store = ManifestStore(manifest_dir)
    written: dict[str, str] = {}
    for table in ("facts", "dim"):
        snapshot = snapshot_for_data(
            data,
            table=table,
            snapshot_id=(snapshot_ids or {}).get(table),
        )
        store.write(snapshot)
        written[table] = snapshot.snapshot_id
    return written


def benchmark_stats(
    data: dict[str, Any],
    *,
    out: str | Path | None = None,
    columns: Sequence[str] = ("i", "k", "v"),
    sketch_distinct_limit: int = 100_000,
    with_sketches: bool = True,
    with_hll: bool | None = None,
    with_bloom: bool | None = None,
    hll_sample_fraction: float | None = None,
) -> dict[str, Any]:
    """Measure base vs sketch-inclusive stats collection over facts blocks."""
    import duckdb

    if with_hll is None and with_bloom is None:
        with_hll = with_sketches
        with_bloom = with_sketches
    elif with_hll is None:
        with_hll = False
    elif with_bloom is None:
        with_bloom = False
    con = duckdb.connect()
    base_catalog = StatsCatalog()
    sketch_catalog = StatsCatalog()
    base_ms = 0.0
    sketch_ms = 0.0
    bloom_records = 0
    hll_records = 0
    try:
        for index, path in enumerate(data["facts_paths"]):
            source = f"read_parquet('{path.as_posix()}')"
            started = time.perf_counter()
            base_records = measure_distributions(
                con,
                source,
                table="facts",
                subset=f"facts-{index}",
                node="n0",
                columns=columns,
                with_sketches=False,
            )
            base_ms += (time.perf_counter() - started) * 1000.0
            for record in base_records:
                base_catalog.add(record)
            if with_hll or with_bloom:
                started = time.perf_counter()
                records = measure_distributions(
                    con,
                    source,
                    table="facts",
                    subset=f"facts-{index}",
                    node="n0",
                    columns=columns,
                    with_sketches=False,
                    with_hll=with_hll,
                    with_bloom=with_bloom,
                    hll_sample_fraction=hll_sample_fraction,
                    sketch_distinct_limit=sketch_distinct_limit,
                )
                sketch_ms += (time.perf_counter() - started) * 1000.0
                for record in records:
                    sketch_catalog.add(record)
                    if record.bloom is not None:
                        bloom_records += 1
                    if record.hll is not None:
                        hll_records += 1
    finally:
        con.close()

    out_path = Path(out) if out is not None else None
    stats_bytes = None
    if out_path is not None:
        active = sketch_catalog if (with_hll or with_bloom) else base_catalog
        active.write_jsonl(out_path)
        stats_bytes = out_path.stat().st_size
    return {
        "facts_rows": data["facts_rows"],
        "dim_rows": data["dim_rows"],
        "blocks": data["blocks"],
        "columns": list(columns),
        "base_ms": base_ms,
        "sketch_ms": sketch_ms,
        "extra_ms": sketch_ms - base_ms if (with_hll or with_bloom) else None,
        "bloom_records": bloom_records,
        "hll_records": hll_records,
        "sketch_records": bloom_records + hll_records,
        "stats": (out_path.as_posix() if out_path is not None else None),
        "stats_bytes": stats_bytes,
        "with_sketches": with_hll or with_bloom,
        "with_hll": with_hll,
        "with_bloom": with_bloom,
        "hll_sample_fraction": hll_sample_fraction,
    }


def benchmark_planner(
    data: dict[str, Any],
    work: str | Path,
    *,
    threads: int = 1,
    memory_mb: int | None = None,
    repeats: int = 1,
) -> dict[str, Any]:
    """Measure direct DuckDB vs the current Executor/planner on generated data."""
    from .single_node import direct_duckdb, planner_once

    direct = direct_duckdb(
        data["facts_paths"], data["dim"], threads=threads, repeats=repeats
    )
    planner = planner_once(
        data,
        Path(work) / "planner",
        repeats=repeats,
        threads=threads,
        memory_mb=memory_mb,
    )
    return {
        "direct": direct,
        "planner": planner,
        "values_match": direct["value"] == planner["value"],
    }


def benchmark_pipeline(
    data: dict[str, Any],
    work: str | Path,
    *,
    workers: int = 4,
    threads: int = 1,
    repeats: int = 1,
) -> dict[str, Any]:
    from .single_node import planner_once

    return planner_once(
        data,
        Path(work) / f"pipeline-w{workers}",
        repeats=repeats,
        threads=threads,
        pipeline=True,
        max_workers=workers,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Large synthetic single-node dataset")
    parser.add_argument("--work", default="data/large_single_node")
    parser.add_argument("--facts-rows", type=int, default=5_000_000)
    parser.add_argument("--dim-rows", type=int, default=500_000)
    parser.add_argument("--blocks", type=int, default=8)
    parser.add_argument("--hot-fraction", type=float, default=0.9)
    parser.add_argument("--sketch-limit", type=int, default=100_000)
    parser.add_argument("--sketch-mode", choices=("both", "hll", "bloom", "none"), default="both")
    parser.add_argument("--hll-sample", type=float, default=None)
    parser.add_argument("--stats-out", default=None)
    parser.add_argument("--manifest-dir", default=None)
    parser.add_argument("--generate-only", action="store_true")
    parser.add_argument("--planner-benchmark", action="store_true")
    parser.add_argument("--pipeline-workers", type=int, default=None)
    parser.add_argument("--planner-repeats", type=int, default=1)
    parser.add_argument("--no-sketches", action="store_true", help="alias for --sketch-mode none")
    args = parser.parse_args(argv)

    data = generate_large_data(
        args.work,
        facts_rows=args.facts_rows,
        dim_rows=args.dim_rows,
        blocks=args.blocks,
        hot_fraction=args.hot_fraction,
    )
    summary: dict[str, Any] = {
        "work": str(args.work),
        "facts": [path.as_posix() for path in data["facts_paths"]],
        "dim": data["dim"].as_posix(),
        "facts_rows": data["facts_rows"],
        "dim_rows": data["dim_rows"],
        "blocks": data["blocks"],
    }
    if args.manifest_dir:
        summary["manifest"] = {
            "dir": args.manifest_dir,
            "snapshots": write_data_manifests(data, args.manifest_dir),
        }
    if not args.generate_only:
        mode = "none" if args.no_sketches else args.sketch_mode
        stats_out = args.stats_out or str(Path(args.work) / "stats.jsonl")
        summary["stats_benchmark"] = benchmark_stats(
            data,
            out=stats_out,
            sketch_distinct_limit=args.sketch_limit,
            with_hll=mode in ("both", "hll"),
            with_bloom=mode in ("both", "bloom"),
            hll_sample_fraction=args.hll_sample,
        )
    if args.planner_benchmark:
        summary["planner_benchmark"] = benchmark_planner(
            data,
            args.work,
            threads=1,
            repeats=args.planner_repeats,
        )
    if args.pipeline_workers is not None:
        summary["pipeline_benchmark"] = benchmark_pipeline(
            data,
            args.work,
            workers=args.pipeline_workers,
            repeats=args.planner_repeats,
        )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
