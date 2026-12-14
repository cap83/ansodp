"""Run a planner query on real mdtpdb nodes via the Flight executor.

Example (from node-a):

    python -m ansodp.mdtp_plan \
        --nodes n0=grpc://node-a:58815,n1=grpc://node-b:58815 \
        --work /srv/ansodp-work/mdtp_plan --query two
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

from .cost_model import TaskCostModel
from .executor import ExecutorError
from .mdtp_executor import MdtpExecutor
from .netmodel import Link, NetworkModel
from .planner import SqlPlanner
from .uber_scenario import _month_bounds, build_dimensions, queries, reference_rows


def parse_nodes(spec: str) -> dict[str, str]:
    nodes: dict[str, str] = {}
    for part in spec.split(","):
        if "=" not in part:
            raise ValueError(f"node must be name=uri, got {part!r}")
        name, uri = part.split("=", 1)
        nodes[name.strip()] = uri.strip()
    return nodes


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run planner SQL on mdtpdb Flight nodes")
    parser.add_argument(
        "--nodes", default="n0=grpc://node-a:58815,n1=grpc://node-b:58815"
    )
    parser.add_argument("--database", default="uber")
    parser.add_argument("--schema", default="public")
    parser.add_argument("--user", default=os.environ.get("MDTPDB_USER", "admin"))
    parser.add_argument("--password", default=os.environ.get("MDTPDB_PASSWORD", ""))
    parser.add_argument("--data-dir", default="/srv/data/fhv")
    parser.add_argument("--months", default="2019-02,2019-03,2019-04")
    parser.add_argument("--work", default="/srv/ansodp-work/mdtp_plan")
    parser.add_argument("--query", default="two", choices=("single", "two"))
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--broadcast-max-rows", type=int, default=10_000_000)
    parser.add_argument("--salt-factor", type=int, default=1)
    parser.add_argument("--measure-skew", action="store_true")
    parser.add_argument("--skew-threshold", type=float, default=0.4)
    parser.add_argument("--salt-min-gain", type=float, default=0.1)
    parser.add_argument("--model", default=None, help="optional C2 model path (with .meta.json)")
    parser.add_argument(
        "--link-bandwidth-gbps", type=float, default=None,
        help="optional uniform link bandwidth for NetworkModel (requires --model)",
    )
    parser.add_argument(
        "--link-rtt-ms", type=float, default=None,
        help="optional uniform link RTT for NetworkModel (requires --model)",
    )
    parser.add_argument("--verify", action="store_true", help="compare with a local DuckDB reference")
    args = parser.parse_args(argv)

    nodes = parse_nodes(args.nodes)
    network_model = None
    if args.link_bandwidth_gbps is not None or args.link_rtt_ms is not None:
        network_model = NetworkModel(
            default=Link(
                bandwidth_gbps=args.link_bandwidth_gbps if args.link_bandwidth_gbps is not None else 10.0,
                rtt_ms=args.link_rtt_ms if args.link_rtt_ms is not None else 0.2,
            )
        )
    work = Path(args.work)
    executor = MdtpExecutor(
        nodes,
        database=args.database,
        schema=args.schema,
        user=args.user,
        password=args.password,
        work=work,
    )
    try:
        tables: dict[str, list[str]] = {"fhv": [], "bases": [], "locations": []}
        for node in executor.nodes:
            try:
                subset = executor.register_existing(f"fhv-{node}", "fhv", node, "fhv")
                tables["fhv"].append(subset.id)
            except ExecutorError as exc:
                print(f"{node}: fhv not registered: {exc}")
        for name in ("bases", "locations"):
            present = [node for node in executor.nodes if executor._table_info(node, name) is not None]
            if present:
                subset = executor.register_existing(name, name, present[0], name, replicas=present[1:])
                tables[name].append(subset.id)
        if not tables["fhv"]:
            print("no fhv tables found on the nodes")
            return 1

        months = [month.strip() for month in args.months.split(",") if month.strip()]
        start, end = _month_bounds(months)
        sql = queries(start, end, args.limit)[args.query]
        cost_model = TaskCostModel.load(args.model) if args.model else None
        planner = SqlPlanner(
            executor,
            tables,
            coordinator=executor.nodes[0],
            partitions=len(executor.nodes),
            broadcast_max_rows=args.broadcast_max_rows,
            salt_factor=args.salt_factor,
            skew_threshold=args.skew_threshold,
            measure_skew=args.measure_skew,
            salt_min_gain=args.salt_min_gain,
            cost_model=cost_model,
            network_model=network_model,
        )
        started = time.perf_counter()
        result = planner.run(sql)
        wall_ms = (time.perf_counter() - started) * 1000.0
        summary = {
            "query": args.query,
            "sql": sql,
            "rows": result.rows,
            "wall_ms": wall_ms,
            "tasks": len(result.tasks),
            "task_kinds": sorted({task.kind.value if task.kind else "?" for task in result.tasks}),
            "decisions": planner.decisions,
            "salt_decisions": planner.salt_decisions,
            "model": args.model,
        }
        if args.verify:
            import duckdb

            files = [Path(args.data_dir) / f"fhv_tripdata_{month}.parquet" for month in months]
            con = duckdb.connect()
            bases, locations = build_dimensions(con, files, work / "dims")
            expected = reference_rows(con, sql, files, bases, locations)
            actual = con.execute(
                f"SELECT * FROM read_parquet('{result.path.as_posix()}')"
            ).fetchall()
            con.close()
            summary["matches_reference"] = sorted(actual) == sorted(expected)
        print(json.dumps(summary, ensure_ascii=False, default=str))
        return 0
    finally:
        executor.close()


if __name__ == "__main__":
    raise SystemExit(main())
