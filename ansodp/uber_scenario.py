"""Real-data experiment on TLC FHV parquet files.

Takes monthly FHV parquet files (for example 2019-02..2019-04), generates two
small dimension tables from real values found in the data — ``bases`` from
``dispatching_base_num`` and ``locations`` from ``PUlocationID`` — registers the
monthly files as subsets on virtual nodes, and runs aggregate join queries under
two exchange policies (broadcast dimensions vs forced shuffle). Results are
checked against a direct DuckDB query.
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path
from typing import Any, Sequence

from .executor import Executor
from .planner import SqlPlanner
from .subset import StepKind

EXCHANGE_KINDS = {StepKind.REPLICATE, StepKind.SHUFFLE, StepKind.GATHER}


@dataclass(frozen=True, slots=True)
class UberRun:
    query: str
    strategy: str
    rows: int
    matches_reference: bool
    wall_ms: float
    tasks: int
    exchange_tasks: int
    exchange_bytes: int


def _paths_sql(paths: Sequence[str | Path]) -> str:
    return "[" + ", ".join("'" + str(path).replace("'", "''") + "'" for path in paths) + "]"


def _month_bounds(months: Sequence[str]) -> tuple[str, str]:
    parsed = sorted(months)
    first = parsed[0].split("-")
    last = parsed[-1].split("-")
    start = date(int(first[0]), int(first[1]), 1)
    end_year, end_month = int(last[0]), int(last[1])
    end = date(end_year + (end_month == 12), 1 if end_month == 12 else end_month + 1, 1)
    return start.isoformat(), end.isoformat()


def build_dimensions(con: Any, files: Sequence[str | Path], out_dir: Path) -> tuple[Path, Path]:
    """Generate ``bases`` and ``locations`` parquet files from values present in the data."""
    out_dir.mkdir(parents=True, exist_ok=True)
    files_sql = _paths_sql(files)
    bases_path = out_dir / "bases.parquet"
    locations_path = out_dir / "locations.parquet"
    con.execute(
        f"""
        COPY (
            SELECT dispatching_base_num AS base,
                   'REG-' || CAST(hash(dispatching_base_num) % 8 AS VARCHAR) AS region,
                   CASE WHEN hash(dispatching_base_num) % 3 = 0 THEN 'large' ELSE 'small' END AS tier
            FROM (
                SELECT DISTINCT dispatching_base_num
                FROM read_parquet({files_sql})
                WHERE dispatching_base_num IS NOT NULL
            )
        ) TO '{bases_path.as_posix()}' (FORMAT PARQUET)
        """
    )
    con.execute(
        f"""
        COPY (
            SELECT PUlocationID AS location_id,
                   'BORO-' || CAST(hash(CAST(PUlocationID AS VARCHAR)) % 5 AS VARCHAR) AS borough
            FROM (
                SELECT DISTINCT PUlocationID
                FROM read_parquet({files_sql})
                WHERE PUlocationID IS NOT NULL
            )
        ) TO '{locations_path.as_posix()}' (FORMAT PARQUET)
        """
    )
    return bases_path, locations_path


def queries(start: str, end: str, limit: int = 10) -> dict[str, str]:
    where = (
        f"WHERE f.pickup_datetime >= TIMESTAMP '{start}' "
        f"AND f.pickup_datetime < TIMESTAMP '{end}'"
    )
    return {
        "single": (
            "SELECT f.dispatching_base_num AS base, b.region, count(*) AS trips "
            "FROM fhv f JOIN bases b ON f.dispatching_base_num = b.base "
            f"{where} GROUP BY f.dispatching_base_num, b.region "
            f"ORDER BY trips DESC, base, region LIMIT {limit}"
        ),
        "two": (
            "SELECT f.dispatching_base_num AS base, b.region, l.borough, count(*) AS trips "
            "FROM fhv f JOIN bases b ON f.dispatching_base_num = b.base "
            "JOIN locations l ON f.PUlocationID = l.location_id "
            f"{where} GROUP BY f.dispatching_base_num, b.region, l.borough "
            f"ORDER BY trips DESC, base, region, borough LIMIT {limit}"
        ),
    }


def reference_rows(
    con: Any,
    query: str,
    files: Sequence[str | Path],
    bases_path: Path,
    locations_path: Path,
) -> list[tuple[Any, ...]]:
    rewritten = query.replace("FROM fhv f", f"FROM read_parquet({_paths_sql(files)}) f")
    rewritten = rewritten.replace("bases b", f"read_parquet('{bases_path.as_posix()}') b")
    rewritten = rewritten.replace("locations l", f"read_parquet('{locations_path.as_posix()}') l")
    return con.execute(rewritten).fetchall()


def run_uber(
    work: str | Path,
    files: Sequence[str | Path],
    months: Sequence[str],
    *,
    strategy: str = "rule",
    nodes: tuple[str, ...] = ("n0", "n1", "n2"),
    query_kind: str = "single",
    limit: int = 10,
) -> UberRun:
    """Run one join query over registered FHV monthly files."""
    work = Path(work)
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    import duckdb

    con = duckdb.connect()
    executor = Executor(work / "cluster", nodes=nodes)
    try:
        bases_path, locations_path = build_dimensions(con, files, work / "dims")
        tables: dict[str, list[str]] = {"fhv": [], "bases": [], "locations": []}
        for index, path in enumerate(files):
            subset = executor.register("fhv", nodes[index % len(nodes)], [path], subset_id=f"fhv-{index}")
            tables["fhv"].append(subset.id)
        tables["bases"].append(
            executor.register("bases", nodes[-1], [bases_path], subset_id="bases-0").id
        )
        tables["locations"].append(
            executor.register("locations", nodes[-1], [locations_path], subset_id="locations-0").id
        )
        start, end = _month_bounds(months)
        query = queries(start, end, limit)[query_kind]
        expected = reference_rows(con, query, files, bases_path, locations_path)

        planner = SqlPlanner(
            executor,
            tables,
            broadcast_max_rows=10_000_000 if strategy == "rule" else 0,
            partitions=len(nodes),
        )
        started = time.perf_counter()
        result = planner.run(query)
        wall_ms = (time.perf_counter() - started) * 1000.0

        exchange_tasks = [task for task in result.tasks if task.kind in EXCHANGE_KINDS]
        rows = con.execute(f"SELECT * FROM read_parquet('{result.path.as_posix()}')").fetchall()
        return UberRun(
            query=query_kind,
            strategy=strategy,
            rows=result.rows,
            matches_reference=sorted(rows) == sorted(expected),
            wall_ms=wall_ms,
            tasks=len(result.tasks),
            exchange_tasks=len(exchange_tasks),
            exchange_bytes=sum(task.bytes_out or 0 for task in exchange_tasks),
        )
    finally:
        executor.close()
        con.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Uber FHV joins via the ansodp planner")
    parser.add_argument("--data-dir", default="/srv/data/fhv")
    parser.add_argument("--months", default="2019-02,2019-03,2019-04")
    parser.add_argument("--work", default="data/uber")
    parser.add_argument("--strategies", default="rule,shuffle")
    parser.add_argument("--queries", default="single,two")
    parser.add_argument("--nodes", type=int, default=3)
    parser.add_argument("--limit", type=int, default=10)
    args = parser.parse_args(argv)

    months = [month.strip() for month in args.months.split(",") if month.strip()]
    files = [Path(args.data_dir) / f"fhv_tripdata_{month}.parquet" for month in months]
    missing = [str(path) for path in files if not path.exists()]
    if missing:
        parser.error(f"missing files: {', '.join(missing)}")
    nodes = tuple(f"n{i}" for i in range(args.nodes))

    results: list[UberRun] = []
    for strategy in [s.strip() for s in args.strategies.split(",") if s.strip()]:
        for kind in [q.strip() for q in args.queries.split(",") if q.strip()]:
            run = run_uber(
                Path(args.work) / f"{strategy}-{kind}",
                files,
                months,
                strategy=strategy,
                nodes=nodes,
                query_kind=kind,
                limit=args.limit,
            )
            results.append(run)
            print(json.dumps(asdict(run), ensure_ascii=False))
    return 0 if all(run.matches_reference for run in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
