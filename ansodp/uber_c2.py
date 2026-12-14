"""C2 dataset on real Uber FHV queries: task traces for the cost model.

Runs several planner-supported query templates over the FHV monthly files with
virtual nodes, two exchange policies, sequential/parallel execution and repeats;
records every task trace line with its configuration so ``train_cost.py`` can
train and hold out whole scenarios.
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path
from typing import Any, Sequence

from .executor import Executor
from .planner import SqlPlanner
from .uber_scenario import _month_bounds, build_dimensions, queries as uber_queries

QUERY_TEMPLATES = ("single", "two", "single_region", "two_filter")


def build_queries(start: str, end: str, limit: int = 10) -> dict[str, str]:
    base = uber_queries(start, end, limit)
    where = (
        f"WHERE f.pickup_datetime >= TIMESTAMP '{start}' "
        f"AND f.pickup_datetime < TIMESTAMP '{end}'"
    )
    return {
        "single": base["single"],
        "two": base["two"],
        "single_region": (
            "SELECT f.dispatching_base_num AS base, b.region, count(*) AS trips "
            "FROM fhv f JOIN bases b ON f.dispatching_base_num = b.base "
            "WHERE b.region = 'REG-2' "
            f"GROUP BY f.dispatching_base_num, b.region ORDER BY trips DESC, base, region LIMIT {limit}"
        ),
        "two_filter": (
            "SELECT f.dispatching_base_num AS base, b.region, l.borough, count(*) AS trips "
            "FROM fhv f JOIN bases b ON f.dispatching_base_num = b.base "
            "JOIN locations l ON f.PUlocationID = l.location_id "
            f"{where} AND f.PUlocationID IS NOT NULL "
            "GROUP BY f.dispatching_base_num, b.region, l.borough "
            f"ORDER BY trips DESC, base, region, borough LIMIT {limit}"
        ),
    }


def _run_one(
    root: Path,
    files: Sequence[Path],
    bases_path: Path,
    locations_path: Path,
    sql: str,
    strategy: str,
    parallel: bool,
    nodes: tuple[str, ...],
) -> tuple[list[dict[str, Any]], float]:
    if root.exists():
        shutil.rmtree(root)
    executor = Executor(root, nodes=nodes, max_workers=len(nodes) if parallel else 1)
    try:
        tables: dict[str, list[str]] = {"fhv": [], "bases": [], "locations": []}
        for index, path in enumerate(files):
            subset = executor.register("fhv", nodes[index % len(nodes)], [path], subset_id=f"fhv-{index}")
            tables["fhv"].append(subset.id)
        tables["bases"].append(executor.register("bases", nodes[-1], [bases_path], subset_id="bases-0").id)
        tables["locations"].append(
            executor.register("locations", nodes[-1], [locations_path], subset_id="locations-0").id
        )
        planner = SqlPlanner(
            executor,
            tables,
            broadcast_max_rows=10_000_000 if strategy == "rule" else 0,
            partitions=len(nodes),
        )
        started = time.perf_counter()
        planner.run(sql)
        wall_ms = (time.perf_counter() - started) * 1000.0
        tasks: list[dict[str, Any]] = []
        with executor.trace_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if line:
                    tasks.append(json.loads(line))
        return tasks, wall_ms
    finally:
        executor.close()


def collect_uber_dataset(
    out: str | Path,
    *,
    files: Sequence[Path],
    months: Sequence[str],
    work: str | Path = "data/uber_c2",
    query_kinds: Sequence[str] = QUERY_TEMPLATES,
    strategies: Sequence[str] = ("rule", "shuffle"),
    parallel_modes: Sequence[bool] = (False, True),
    repeats: int = 2,
    nodes: tuple[str, ...] = ("n0", "n1", "n2"),
    limit: int = 10,
) -> dict[str, Any]:
    import duckdb

    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    try:
        bases_path, locations_path = build_dimensions(con, files, work / "dims")
        total_rows = con.execute(
            "SELECT count(*) FROM read_parquet([" + ", ".join(f"'{p.as_posix()}'" for p in files) + "])"
        ).fetchone()[0]
    finally:
        con.close()
    start, end = _month_bounds(months)
    sqls = build_queries(start, end, limit)
    missing = [kind for kind in query_kinds if kind not in sqls]
    if missing:
        raise ValueError(f"unknown query kinds: {missing}")

    out_path = Path(out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    runs = 0
    written = 0
    with out_path.open("w", encoding="utf-8", newline="\n") as handle:
        for kind in query_kinds:
            sql = sqls[kind]
            for strategy in strategies:
                for parallel in parallel_modes:
                    for repeat in range(repeats):
                        config_id = f"uber_{kind}_par{int(parallel)}_r{repeat}"
                        tasks, wall_ms = _run_one(
                            work / "run", files, bases_path, locations_path, sql, strategy, parallel, nodes
                        )
                        runs += 1
                        for task in tasks:
                            record = {
                                "config_id": config_id,
                                "rows": total_rows,
                                "parts": len(files),
                                "hot_fraction": 0.0,
                                "concentrated": False,
                                "strategy": strategy,
                                "parallel": parallel,
                                "nodes": len(nodes),
                                "repeat": repeat,
                                "run_wall_ms": wall_ms,
                                "task": task,
                            }
                            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                            written += 1
    return {"out": str(out_path), "runs": runs, "tasks": written, "rows": total_rows}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Collect task traces on real Uber queries")
    parser.add_argument("--data-dir", default="/srv/data/fhv")
    parser.add_argument("--months", default="2019-02,2019-03,2019-04")
    parser.add_argument("--out", default="data/uber_tasks.jsonl")
    parser.add_argument("--work", default="data/uber_c2")
    parser.add_argument("--queries", default=",".join(QUERY_TEMPLATES))
    parser.add_argument("--strategies", default="rule,shuffle")
    parser.add_argument("--parallel-modes", default="serial,parallel")
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--nodes", type=int, default=3)
    parser.add_argument("--limit", type=int, default=10)
    args = parser.parse_args(argv)
    months = [month.strip() for month in args.months.split(",") if month.strip()]
    files = [Path(args.data_dir) / f"fhv_tripdata_{month}.parquet" for month in months]
    missing = [str(p) for p in files if not p.exists()]
    if missing:
        parser.error(f"missing files: {', '.join(missing)}")
    query_kinds = [q.strip() for q in args.queries.split(",") if q.strip()]
    strategies = [s.strip() for s in args.strategies.split(",") if s.strip()]
    modes = [m.strip() for m in args.parallel_modes.split(",") if m.strip()]
    parallel_modes = [m == "parallel" for m in modes]
    summary = collect_uber_dataset(
        args.out,
        files=files,
        months=months,
        work=args.work,
        query_kinds=query_kinds,
        strategies=strategies,
        parallel_modes=parallel_modes,
        repeats=args.repeats,
        nodes=tuple(f"n{i}" for i in range(args.nodes)),
        limit=args.limit,
    )
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
