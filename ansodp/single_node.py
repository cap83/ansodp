"""Controlled single-node benchmark: direct DuckDB vs the ANSODP planner.

All execution uses real parquet files and real DuckDB.  The planner path forces
DuckDB to one thread per task (``duckdb_threads=1``), so parallelism is under
our scheduler's control; the direct path is measured both single-threaded and
with DuckDB's default thread count.
"""

from __future__ import annotations

import argparse
import json
import shutil
import statistics
import time
from pathlib import Path
from typing import Any, Sequence

from .executor import Executor
from .planner import SqlPlanner
from .stats_catalog import StatsCatalog, attach_to_executor, measure_distributions

QUERY = "SELECT count(*) AS n FROM facts f JOIN dim d ON f.k = d.k"


def _write(con: Any, query: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    con.execute(f"COPY ({query}) TO '{path.as_posix()}' (FORMAT PARQUET)")


def _parquet_source(paths: Sequence[Path]) -> str:
    items = [Path(path).as_posix() for path in paths]
    if len(items) == 1:
        return f"read_parquet('{items[0]}')"
    return "read_parquet([" + ", ".join(f"'{item}'" for item in items) + "])"


def generate_data(
    root: str | Path,
    *,
    facts_rows: int = 500_000,
    dim_rows: int = 200_000,
    hot_fraction: float = 0.9,
    facts_parts: int = 1,
) -> dict[str, Any]:
    """Create facts parquet block(s) and one dim parquet on one virtual node."""
    if facts_parts < 1:
        raise ValueError("facts_parts must be >= 1")
    root = Path(root)
    if root.exists():
        shutil.rmtree(root)
    executor = Executor(root, nodes=("n0",), max_workers=1)
    import duckdb

    con = duckdb.connect()
    try:
        hot_rows = int(facts_rows * hot_fraction)
        facts_paths: list[Path] = []
        for part in range(facts_parts):
            facts_path = executor.node_dir("n0") / f"facts-{part}.parquet"
            query = (
                "SELECT range AS i, "
                f"CASE WHEN range < {hot_rows} THEN 0 ELSE range % {dim_rows} END AS k "
                f"FROM range({facts_rows})"
            )
            if facts_parts > 1:
                query += f" WHERE range % {facts_parts} = {part}"
            _write(con, query, facts_path)
            facts_paths.append(facts_path)
        dim_path = executor.node_dir("n0") / "dim.parquet"
        _write(con, f"SELECT range AS k, range % 7 AS v FROM range({dim_rows})", dim_path)
    finally:
        con.close()
        executor.close()
    return {
        "facts_paths": facts_paths,
        "dim": dim_path,
        "facts_rows": facts_rows,
        "dim_rows": dim_rows,
        "facts_parts": facts_parts,
    }


def collect_stats(data: dict[str, Any]) -> StatsCatalog:
    """Measure sidecar distributions for the generated single-node tables."""
    import duckdb

    con = duckdb.connect()
    try:
        records = []
        for index, path in enumerate(data["facts_paths"]):
            records.extend(
                measure_distributions(
                    con,
                    _parquet_source([path]),
                    table="facts",
                    subset=f"facts-{index}",
                    node="n0",
                    columns=["i", "k"],
                    with_sketches=True,
                )
            )
        records.extend(
            measure_distributions(
                con,
                _parquet_source([data["dim"]]),
                table="dim",
                subset="dim-0",
                node="n0",
                columns=["k", "v"],
                with_sketches=True,
            )
        )
    finally:
        con.close()
    return StatsCatalog(records)


def direct_duckdb(
    facts: Path | Sequence[Path],
    dim: Path,
    *,
    threads: int | None = 1,
    repeats: int = 1,
) -> dict[str, Any]:
    """Run the same logical query straight against the parquet files."""
    import duckdb

    fact_paths = [facts] if isinstance(facts, Path) else list(facts)
    sql = (
        f"SELECT count(*) AS n FROM {_parquet_source(fact_paths)} AS f "
        f"JOIN {_parquet_source([dim])} AS d ON f.k = d.k"
    )
    runs: list[float] = []
    value = None
    effective_threads = None
    for _ in range(repeats):
        con = duckdb.connect()
        try:
            if threads is not None:
                con.execute(f"SET threads = {int(threads)}")
            effective_threads = int(con.execute("SELECT current_setting('threads')").fetchone()[0])
            started = time.perf_counter()
            result = con.execute(sql).fetchall()
            runs.append((time.perf_counter() - started) * 1000.0)
            value = int(result[0][0])
        finally:
            con.close()
    return {
        "variant": f"duckdb_{effective_threads}t",
        "value": value,
        "rows": 1,
        "threads": effective_threads,
        "runs_ms": runs,
        "median_ms": statistics.median(runs),
    }


def planner_once(
    data: dict[str, Any],
    work: str | Path,
    *,
    repeats: int = 1,
    catalog: StatsCatalog | None = None,
    threads: int = 1,
    memory_mb: int | None = None,
    pipeline: bool = False,
    max_workers: int = 1,
) -> dict[str, Any]:
    """Run the same query through Executor + SqlPlanner on a single node."""
    import duckdb

    runs: list[float] = []
    tasks_count = 0
    rows = None
    value = None
    decisions: list[dict[str, Any]] = []
    work = Path(work)
    for run_index in range(repeats):
        run_root = work / f"run-{run_index}"
        executor = Executor(
            run_root,
            nodes=("n0",),
            max_workers=max_workers,
            duckdb_threads=threads,
            duckdb_memory_limit_mb=memory_mb,
        )
        try:
            facts_ids = [
                executor.register(
                    "facts", "n0", [path], subset_id=f"facts-{index}"
                ).id
                for index, path in enumerate(data["facts_paths"])
            ]
            dim_id = executor.register("dim", "n0", [data["dim"]], subset_id="dim-0").id
            if catalog is not None:
                attach_to_executor(executor, catalog)
            planner = SqlPlanner(
                executor,
                {"facts": facts_ids, "dim": [dim_id]},
                coordinator="n0",
                partitions=1,
                broadcast_max_rows=10_000_000,
                pipeline=pipeline,
            )
            started = time.perf_counter()
            result = planner.run(QUERY)
            runs.append((time.perf_counter() - started) * 1000.0)
            rows = result.rows
            tasks_count = len(result.tasks)
            decisions = planner.decisions
            con = duckdb.connect()
            try:
                value = int(
                    con.execute(
                        f"SELECT * FROM read_parquet('{result.path.as_posix()}')"
                    ).fetchone()[0]
                )
            finally:
                con.close()
        finally:
            executor.close()
    variant = (
        f"ansodp_pipeline_{max_workers}w_{threads}t"
        if pipeline
        else f"ansodp_{threads}t"
    )
    return {
        "variant": variant,
        "value": value,
        "rows": rows,
        "threads": threads,
        "workers": max_workers,
        "pipeline": pipeline,
        "runs_ms": runs,
        "median_ms": statistics.median(runs),
        "tasks": tasks_count,
        "decisions": decisions,
    }


def benchmark(
    work: str | Path,
    *,
    facts_rows: int = 500_000,
    dim_rows: int = 200_000,
    hot_fraction: float = 0.9,
    repeats: int = 1,
    facts_parts: int = 1,
    pipeline_workers: int | None = None,
) -> dict[str, Any]:
    work = Path(work)
    data = generate_data(
        work / "data",
        facts_rows=facts_rows,
        dim_rows=dim_rows,
        hot_fraction=hot_fraction,
        facts_parts=facts_parts,
    )
    direct_one = direct_duckdb(
        data["facts_paths"], data["dim"], threads=1, repeats=repeats
    )
    direct_default = direct_duckdb(
        data["facts_paths"], data["dim"], threads=None, repeats=repeats
    )
    catalog = collect_stats(data)
    stats_path = work / "stats.jsonl"
    stats_records = catalog.write_jsonl(stats_path)
    planner = planner_once(data, work, repeats=repeats, catalog=catalog)
    variants = [direct_one, direct_default, planner]
    if pipeline_workers is not None:
        variants.append(
            planner_once(
                data,
                work / f"pipeline-w{pipeline_workers}",
                repeats=repeats,
                catalog=catalog,
                pipeline=True,
                max_workers=pipeline_workers,
            )
        )
    return {
        "facts_rows": facts_rows,
        "dim_rows": dim_rows,
        "facts_parts": facts_parts,
        "data": {
            "facts": [path.as_posix() for path in data["facts_paths"]],
            "dim": data["dim"].as_posix(),
        },
        "stats": {"path": stats_path.as_posix(), "records": stats_records},
        "variants": variants,
        "all_values_match": len({variant["value"] for variant in variants}) == 1,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Single-node DuckDB vs ANSODP benchmark")
    parser.add_argument("--work", default="data/single_node")
    parser.add_argument("--facts-rows", type=int, default=500_000)
    parser.add_argument("--dim-rows", type=int, default=200_000)
    parser.add_argument("--hot-fraction", type=float, default=0.9)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--facts-parts", type=int, default=1)
    parser.add_argument("--pipeline-workers", type=int, default=None)
    args = parser.parse_args(argv)
    summary = benchmark(
        args.work,
        facts_rows=args.facts_rows,
        dim_rows=args.dim_rows,
        hot_fraction=args.hot_fraction,
        repeats=args.repeats,
        facts_parts=args.facts_parts,
        pipeline_workers=args.pipeline_workers,
    )
    print(json.dumps(summary, ensure_ascii=False, default=str, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
