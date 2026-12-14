"""Large skewed mdtpdb dataset and strategy comparison.

Generates ``skew_facts`` on each mdtpdb node from the existing ``fhv`` table:
rows are multiplied, 90% of them get the hot key ``B00256``, and the per-node
multipliers deliberately make one node hold most of the data. Then the planner
runs the same join+aggregate query under broadcast, adaptive, salted and
shuffle policies and reports wall time, tasks, salt decisions and shuffle-bucket
sizes. This is the stress test for "skew kills parallelism".
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

from .executor import ExecutorError
from .mdtp_executor import MdtpExecutor
from .mdtpdb_client import MdtpdbClient
from .mdtp_plan import parse_nodes
from .planner import SqlPlanner
from .subset import StepKind

MODES = ("broadcast", "adaptive", "salted", "shuffle")
HOT_KEY = "B00256"

SKEW_QUERY = (
    "SELECT f.base AS base, b.region AS region, count(*) AS trips "
    "FROM skew_facts f JOIN bases b ON f.base = b.base "
    "GROUP BY f.base, b.region ORDER BY trips DESC, base, region LIMIT 10"
)


def generate_sql(scale: int, *, hot_percent: int = 90, hot_key: str = HOT_KEY) -> str:
    if scale < 1:
        raise ValueError("scale must be >= 1")
    if not 0 <= hot_percent <= 100:
        raise ValueError("hot_percent must be in [0, 100]")
    key_literal = hot_key.replace("'", "''")
    return (
        "SELECT CASE WHEN (hash(dispatching_base_num, pickup_datetime, PUlocationID) % 100) "
        f"< {hot_percent} THEN '{key_literal}' ELSE dispatching_base_num END AS base "
        f"FROM fhv, range({scale})"
    )


def generate_facts(
    nodes: dict[str, str],
    scales: dict[str, int],
    *,
    database: str = "uber",
    schema: str = "public",
    user: str = "admin",
    password: str = "",
    hot_percent: int = 90,
    hot_key: str = HOT_KEY,
) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for node, uri in nodes.items():
        scale = scales[node]
        client = MdtpdbClient(uri)
        try:
            client.login(user, password, database=database)
            response = client.materialize(
                database,
                schema,
                "skew_facts",
                generate_sql(scale, hot_percent=hot_percent, hot_key=hot_key),
                mode="overwrite",
            )
            summary[node] = {
                "scale": scale,
                "rows": response.get("rows"),
                "bytes": response.get("bytes"),
                "files": response.get("files"),
            }
            print(f"{node}: generated skew_facts x{scale}: {summary[node]}", flush=True)
        finally:
            client.close()
    return summary


def _planner(
    executor: MdtpExecutor,
    tables: dict[str, list[str]],
    mode: str,
    *,
    salt_factor: int,
    salt_min_gain: float,
    skew_threshold: float,
) -> SqlPlanner:
    common = {
        "coordinator": executor.nodes[0],
        "partitions": len(executor.nodes),
        "skew_threshold": skew_threshold,
        "salt_min_gain": salt_min_gain,
    }
    if mode == "broadcast":
        return SqlPlanner(
            executor, tables, broadcast_max_rows=10_000_000, **common
        )
    if mode == "shuffle":
        return SqlPlanner(executor, tables, broadcast_max_rows=0, **common)
    if mode in ("adaptive", "salted"):
        return SqlPlanner(
            executor,
            tables,
            broadcast_max_rows=10_000_000,
            salt_factor=salt_factor,
            measure_skew=True,
            salt_min_gain=(0.0 if mode == "salted" else salt_min_gain),
            **common,
        )
    raise ValueError(f"unknown mode {mode}")


def run_mode(
    nodes: dict[str, str],
    mode: str,
    work: str | Path,
    *,
    database: str = "uber",
    schema: str = "public",
    user: str = "admin",
    password: str = "",
    salt_factor: int = 4,
    salt_min_gain: float = 0.1,
    skew_threshold: float = 0.4,
    query: str = SKEW_QUERY,
) -> dict[str, Any]:
    executor = MdtpExecutor(
        nodes,
        database=database,
        schema=schema,
        user=user,
        password=password,
        work=Path(work) / mode,
    )
    try:
        tables: dict[str, list[str]] = {"skew_facts": [], "bases": []}
        for node in executor.nodes:
            try:
                subset = executor.register_existing(
                    f"skew_facts-{node}", "skew_facts", node, "skew_facts"
                )
                tables["skew_facts"].append(subset.id)
            except ExecutorError as exc:
                print(f"{node}: skew_facts not registered: {exc}", flush=True)
        present = [node for node in executor.nodes if executor._table_info(node, "bases") is not None]
        if present:
            subset = executor.register_existing(
                "bases", "bases", present[0], "bases", replicas=present[1:]
            )
            tables["bases"].append(subset.id)
        if not tables["skew_facts"] or not tables["bases"]:
            raise ExecutorError("skew_facts and/or bases are missing on the nodes")

        planner = _planner(
            executor,
            tables,
            mode,
            salt_factor=salt_factor,
            salt_min_gain=salt_min_gain,
            skew_threshold=skew_threshold,
        )
        started = time.perf_counter()
        result = planner.run(query)
        wall_ms = (time.perf_counter() - started) * 1000.0
        import duckdb

        con = duckdb.connect()
        try:
            rows = sorted(
                tuple(row)
                for row in con.execute(
                    f"SELECT * FROM read_parquet('{result.path.as_posix()}')"
                ).fetchall()
            )
        finally:
            con.close()
        shuffle_tasks = [
            {
                "bucket": task.details.get("bucket"),
                "node": task.node,
                "rows_out": task.rows_out,
            }
            for task in result.tasks
            if task.kind == StepKind.SHUFFLE
        ]
        return {
            "mode": mode,
            "wall_ms": wall_ms,
            "rows": result.rows,
            "result": rows,
            "tasks": len(result.tasks),
            "task_kinds": sorted({task.kind.value for task in result.tasks if task.kind}),
            "join_decisions": planner.decisions,
            "salt_decisions": planner.salt_decisions,
            "shuffle_tasks": shuffle_tasks,
        }
    finally:
        executor.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Large skewed mdtpdb dataset stress test")
    parser.add_argument(
        "--nodes", default="n0=grpc://node-a:58815,n1=grpc://node-b:58815"
    )
    parser.add_argument("--scales", default=None, help="comma-separated multipliers per node, e.g. 10,2")
    parser.add_argument("--modes", default="broadcast,adaptive,salted,shuffle")
    parser.add_argument("--work", default="/srv/ansodp-work/mdtp_skew")
    parser.add_argument("--database", default="uber")
    parser.add_argument("--schema", default="public")
    parser.add_argument("--user", default="admin")
    parser.add_argument("--password", default="")
    parser.add_argument("--salt-factor", type=int, default=4)
    parser.add_argument("--salt-min-gain", type=float, default=0.1)
    parser.add_argument("--skew-threshold", type=float, default=0.4)
    args = parser.parse_args(argv)
    nodes = parse_nodes(args.nodes)
    if args.scales is not None:
        values = [int(value) for value in args.scales.split(",")]
        if len(values) != len(nodes):
            parser.error("--scales must have one value per node")
        generate_facts(
            nodes,
            dict(zip(nodes, values)),
            database=args.database,
            schema=args.schema,
            user=args.user,
            password=args.password,
        )
    modes = [mode.strip() for mode in args.modes.split(",") if mode.strip()]
    summaries: list[dict[str, Any]] = []
    baseline: list[tuple[Any, ...]] | None = None
    for mode in modes:
        summary = run_mode(
            nodes,
            mode,
            args.work,
            database=args.database,
            schema=args.schema,
            user=args.user,
            password=args.password,
            salt_factor=args.salt_factor,
            salt_min_gain=args.salt_min_gain,
            skew_threshold=args.skew_threshold,
        )
        if baseline is None:
            baseline = summary["result"]
        summary["matches_baseline"] = summary["result"] == baseline
        summaries.append(summary)
        compact = {key: value for key, value in summary.items() if key != "result"}
        print(json.dumps(compact, ensure_ascii=False, default=str), flush=True)
    return 0 if all(item["matches_baseline"] for item in summaries) else 1


if __name__ == "__main__":
    raise SystemExit(main())
