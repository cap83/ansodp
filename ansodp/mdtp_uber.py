"""Load Uber FHV months into mdtpdb nodes over Arrow Flight and query them.

Each node receives its share of monthly files (``--node host=YYYY-MM,...``) and
the two generated dimension tables. Loading uses Flight ``do_put`` (overwrite
for the first file, append afterwards); queries use Flight SQL
(``get_flight_info`` + ``do_get``).  Aggregate join results are compared with a
direct DuckDB reference computed on the same files and generated dimensions.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from pathlib import Path
from typing import Any, Sequence

from .mdtpdb_client import MdtpdbClient, flight_uri, pg_dsn
from .uber_scenario import _month_bounds, build_dimensions, queries, reference_rows


def parse_nodes(specs: Sequence[str]) -> list[tuple[str, list[str]]]:
    nodes: list[tuple[str, list[str]]] = []
    for spec in specs:
        if "=" not in spec:
            raise ValueError(f"node spec must be host=YYYY-MM,... got {spec!r}")
        host, months = spec.split("=", 1)
        month_list = [month.strip() for month in months.split(",") if month.strip()]
        if not host.strip() or not month_list:
            raise ValueError(f"bad node spec {spec!r}")
        nodes.append((host.strip(), month_list))
    return nodes


def ensure_database(host: str, port: int, *, user: str, password: str, database: str) -> None:
    try:
        import psycopg
    except ImportError:  # pragma: no cover - optional dependency
        print("psycopg not installed; assuming database exists")
        return
    dsn = pg_dsn(host, port, "main", user, password)
    with psycopg.connect(dsn, autocommit=True, connect_timeout=8) as connection:
        try:
            connection.execute(f"CREATE DATABASE {database}")
            print(f"{host}: created database {database}")
        except Exception as exc:
            if "already exists" not in str(exc).lower():
                raise


def _node_reference(
    con: Any,
    query: str,
    files: Sequence[Path],
    bases_path: Path,
    locations_path: Path,
) -> list[tuple[Any, ...]]:
    return reference_rows(con, query, files, bases_path, locations_path)


def run_loader(
    nodes: Sequence[tuple[str, list[str]]],
    *,
    data_dir: str | Path = "/srv/data/fhv",
    work: str | Path = "data/mdtp_uber",
    user: str = "admin",
    password: str = "",
    database: str = "uber",
    flight_port: int = 58815,
    pg_port: int = 55432,
    query_kinds: Sequence[str] = ("single", "two"),
    limit: int = 10,
) -> list[dict[str, Any]]:
    import duckdb
    import pyarrow.parquet as pq

    work = Path(work)
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    data_dir = Path(data_dir)

    all_files = [
        data_dir / f"fhv_tripdata_{month}.parquet"
        for _, months in nodes
        for month in months
    ]
    missing = [str(path) for path in all_files if not path.exists()]
    if missing:
        raise FileNotFoundError(f"missing files: {', '.join(missing)}")

    con = duckdb.connect()
    try:
        bases_path, locations_path = build_dimensions(con, all_files, work / "dims")
        bases_table = pq.read_table(bases_path)
        locations_table = pq.read_table(locations_path)

        summaries: list[dict[str, Any]] = []
        all_months = [month for _, months in nodes for month in months]
        start, end = _month_bounds(all_months)
        query_sql = queries(start, end, limit)

        for host, months in nodes:
            files = [data_dir / f"fhv_tripdata_{month}.parquet" for month in months]
            ensure_database(host, pg_port, user=user, password=password, database=database)
            client = MdtpdbClient(flight_uri(host, flight_port))
            try:
                client.login(user, password, database=database)
                for index, path in enumerate(files):
                    arrow_table = pq.read_table(path)
                    response = client.put(
                        arrow_table,
                        "fhv",
                        database=database,
                        mode="overwrite" if index == 0 else "append",
                    )
                    print(
                        f"{host}: put {path.name}: rows={response.get('rows')} "
                        f"file={response.get('file')} mode={response.get('mode')}"
                    )
                for name, dimension in (("bases", bases_table), ("locations", locations_table)):
                    print(f"{host}: put {name}: {client.put(dimension, name, database=database, mode='overwrite')}")

                count_rows = client.query("SELECT count(*) AS n FROM fhv").to_pylist()[0]["n"]
                node_summary: dict[str, Any] = {
                    "host": host,
                    "months": months,
                    "rows": count_rows,
                    "queries": [],
                }
                for kind in query_kinds:
                    sql = query_sql[kind]
                    expected = _node_reference(con, sql, files, bases_path, locations_path)
                    started = time.perf_counter()
                    result_table = client.query(sql)
                    wall_ms = (time.perf_counter() - started) * 1000.0
                    rows = [tuple(row[name] for name in result_table.column_names) for row in result_table.to_pylist()]
                    node_summary["queries"].append(
                        {
                            "query": kind,
                            "matches_reference": sorted(rows) == sorted(expected),
                            "wall_ms": wall_ms,
                            "rows": len(rows),
                        }
                    )
                summaries.append(node_summary)
            finally:
                client.close()
        return summaries
    finally:
        con.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Load Uber FHV into mdtpdb nodes via Flight")
    parser.add_argument("--data-dir", default="/srv/data/fhv")
    parser.add_argument("--work", default="data/mdtp_uber")
    parser.add_argument("--user", default=os.environ.get("MDTPDB_USER", "admin"))
    parser.add_argument("--password", default=os.environ.get("MDTPDB_PASSWORD", ""))
    parser.add_argument("--database", default="uber")
    parser.add_argument("--flight-port", type=int, default=58815)
    parser.add_argument("--pg-port", type=int, default=55432)
    parser.add_argument("--queries", default="single,two")
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument(
        "--node",
        action="append",
        default=None,
        help="host=YYYY-MM,... (repeatable); defaults to node-a=2019-02,03 and node-b=2019-04",
    )
    args = parser.parse_args(argv)
    specs = args.node or ["node-a=2019-02,2019-03", "node-b=2019-04"]
    nodes = parse_nodes(specs)
    query_kinds = [kind.strip() for kind in args.queries.split(",") if kind.strip()]
    summaries = run_loader(
        nodes,
        data_dir=args.data_dir,
        work=args.work,
        user=args.user,
        password=args.password,
        database=args.database,
        flight_port=args.flight_port,
        pg_port=args.pg_port,
        query_kinds=query_kinds,
        limit=args.limit,
    )
    for summary in summaries:
        print(json.dumps(summary, ensure_ascii=False, default=str))
    return 0 if all(q["matches_reference"] for s in summaries for q in s["queries"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
