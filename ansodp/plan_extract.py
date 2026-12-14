"""Extract ``(estimate, actual)`` pairs from DuckDB plans.

DuckDB 1.5 exposes both halves of the dataset and this module is the glue:

- ``EXPLAIN (FORMAT JSON)`` carries ``extra_info["Estimated Cardinality"]`` per
  operator — the classical estimate, i.e. the baseline;
- ``PRAGMA enable_profiling='json'`` writes a tree with ``operator_cardinality``
  and ``operator_timing`` — the facts.

The two trees are matched positionally (pre-order). Where the shapes diverge the
pair is reported as *unmatched* instead of being silently dropped: the share of
unmatched operators is the first sign that plan parsing needs work.

Usage::

    python -m ansodp.plan_extract --demo --out data/demo.jsonl
    python -m ansodp.plan_extract --tpc-h 1 --out data/tpch-sf1.jsonl
    python -m ansodp.plan_extract --sql-file my_queries.sql --out data/my.jsonl
"""

from __future__ import annotations

import argparse
import json
import tempfile
import uuid
from pathlib import Path
from typing import Any, Iterator

from .telemetry import FragmentRecord, TelemetryLog

_JOIN_OPS = {"HASH_JOIN", "NESTED_LOOP_JOIN", "PIECEWISE_MERGE_JOIN", "BLOCKWISE_NL_JOIN", "IE_JOIN", "ASOF_JOIN"}
_AGG_OPS = {"UNGROUPED_AGGREGATE", "PERFECT_HASH_GROUP_BY", "HASH_GROUP_BY", "STREAMING_AGGREGATE"}


# --------------------------------------------------------------------------- #
# DuckDB access
# --------------------------------------------------------------------------- #


def connect(db: str | None = None) -> Any:
    try:
        import duckdb  # imported lazily: the rest of the package has no dependencies
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise RuntimeError("plan_extract needs duckdb: pip install duckdb") from exc
    return duckdb.connect(db) if db else duckdb.connect()


def explain_tree(con: Any, sql: str) -> dict[str, Any]:
    rows = con.execute(f"EXPLAIN (FORMAT JSON) {sql}").fetchall()
    payload = json.loads(rows[0][1])
    return payload[0] if isinstance(payload, list) else payload


def profile_tree(con: Any, sql: str) -> dict[str, Any]:
    """Run ``sql`` with JSON profiling on and return the profile tree.

    DuckDB 1.5 returns the tree directly (``operator_name``/``children``).
    DuckDB 2.0 returns a report object with an ``operator`` list of nodes using
    ``name``/``intermediate_rows``/``timing``; the query root is
    ``RESULT_COLLECTOR`` and is stripped later by :func:`strip_wrappers`.
    """
    target = Path(tempfile.mkdtemp(prefix="ansodp-prof-")) / "profile.json"
    con.execute("PRAGMA enable_profiling='json'")
    con.execute(f"PRAGMA profiling_output='{target.as_posix()}'")
    try:
        con.execute(sql).fetchall()
    finally:
        con.execute("PRAGMA disable_profiling")
    payload = json.loads(target.read_text(encoding="utf-8"))
    if isinstance(payload, dict) and "operator" in payload:
        operator = payload["operator"]
        if isinstance(operator, list):
            if not operator:
                raise ValueError("profile report has an empty operator list")
            return operator[0]
        return operator
    return payload


# --------------------------------------------------------------------------- #
# Tree helpers
# --------------------------------------------------------------------------- #


def _node_name(node: dict[str, Any]) -> str | None:
    return node.get("name") or node.get("operator_name")


def strip_wrappers(node: dict[str, Any]) -> dict[str, Any]:
    """Drop root wrappers (unnamed nodes, RESULT_COLLECTOR) that EXPLAIN does not have."""
    while _node_name(node) in (None, "", "RESULT_COLLECTOR", "QUERY"):
        children = node.get("children") or []
        if len(children) != 1:
            raise ValueError(f"wrapper plan node with {len(children)} children; cannot align trees")
        node = children[0]
    return node


def walk(node: dict[str, Any], path: tuple[int, ...] = ()) -> Iterator[tuple[tuple[int, ...], str, dict[str, Any]]]:
    name = _node_name(node) or "?"
    yield path, name, node
    for index, child in enumerate(node.get("children") or []):
        yield from walk(child, path + (index,))


def _estimated_rows(node: dict[str, Any]) -> float | None:
    raw = (node.get("extra_info") or {}).get("Estimated Cardinality")
    if raw is None:
        return None
    try:
        return float(raw)
    except (TypeError, ValueError):
        return None


def _actual_rows(node: dict[str, Any]) -> float | None:
    raw = node.get("intermediate_rows")
    if raw is None:
        raw = node.get("operator_cardinality")
    if raw is None:
        return None
    try:
        return float(raw)
    except (TypeError, ValueError):
        return None


def _operator_seconds(node: dict[str, Any]) -> float | None:
    raw = node.get("timing")
    if raw is None:
        raw = node.get("operator_timing")
    try:
        return float(raw) if raw is not None else None
    except (TypeError, ValueError):
        return None


# --------------------------------------------------------------------------- #
# Extraction
# --------------------------------------------------------------------------- #


def pair_operators(
    estimated: list[tuple[tuple[int, ...], str, dict[str, Any]]],
    actual: list[tuple[tuple[int, ...], str, dict[str, Any]]],
) -> tuple[list[tuple[dict[str, Any], dict[str, Any]]], int]:
    """Zip two pre-order walks; stop at the first structural divergence.

    Returns the matched node pairs and the number of operators left unmatched.
    """
    pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for est, act in zip(estimated, actual):
        if est[1] != act[1]:
            break
        pairs.append((est[2], act[2]))
    unmatched = max(len(estimated), len(actual)) - len(pairs)
    return pairs, unmatched


def _features(
    est_node: dict[str, Any],
    est_rows: float | None,
    child_estimates: list[float | None],
    depth: int,
    name: str,
    join_type: str | None,
) -> dict[str, float]:
    children = [c for c in child_estimates if c is not None]
    child_sum = float(sum(children)) if children else 0.0
    child_max = float(max(children)) if children else 0.0
    features: dict[str, float] = {
        "est_rows": float(est_rows) if est_rows is not None else -1.0,
        "est_child_sum": child_sum,
        "est_child_max": child_max,
        "rows_ratio_child": (est_rows / child_sum) if (est_rows is not None and child_sum > 0) else -1.0,
        "depth": float(depth),
        "n_children": float(len(est_node.get("children") or [])),
        "is_scan": float(name.endswith("SCAN") or name in ("READ_PARQUET", "COLUMN_DATA_SCAN")),
        "is_filter": float(name == "FILTER"),
        "is_join": float(name in _JOIN_OPS),
        "is_aggregate": float(name in _AGG_OPS),
        "is_projection": float("PROJECTION" in name),
        "join_is_equi": float(bool(join_type) and "=" in str(join_type)),
    }
    return features


def extract_query(
    con: Any,
    sql: str,
    *,
    run_id: str | None = None,
    query_id: str | None = None,
    template_id: str = "adhoc",
    node: str = "local",
    snapshot: "Any | None" = None,
) -> tuple[list[FragmentRecord], int]:
    """Run one query and return per-operator records plus the unmatched count."""
    run_id = run_id or uuid.uuid4().hex[:12]
    query_id = query_id or uuid.uuid4().hex[:12]
    if snapshot is not None and node == "local" and snapshot.topology.nodes:
        node = snapshot.topology.nodes[0].name

    est_root = strip_wrappers(explain_tree(con, sql))
    act_root = strip_wrappers(profile_tree(con, sql))

    estimated = list(walk(est_root))
    actual = list(walk(act_root))
    pairs, unmatched = pair_operators(estimated, actual)

    records: list[FragmentRecord] = []
    for index, (est_node, act_node) in enumerate(pairs):
        path = estimated[index][0]
        name = estimated[index][1]
        child_estimates = [_estimated_rows(c) for _, _, c in list(walk(est_node))[1:]]
        join_type = (est_node.get("extra_info") or {}).get("Join Type")
        est_rows = _estimated_rows(est_node)
        seconds = _operator_seconds(act_node)
        features = _features(est_node, est_rows, child_estimates, len(path), name, join_type)
        snapshot_id = None
        if snapshot is not None:
            from .world_features import world_features

            snapshot_id = snapshot.snapshot_id
            features.update(world_features(snapshot, est_node, node))
        records.append(
            FragmentRecord(
                run_id=run_id,
                query_id=query_id,
                template_id=template_id,
                operator_path="/".join(str(p) for p in path) or "root",
                operator=name,
                est_rows=est_rows,
                act_rows=_actual_rows(act_node),
                latency_ms=seconds * 1000.0 if seconds is not None else None,
                features=features,
                node=node,
                snapshot_id=snapshot_id,
            )
        )
    return records, unmatched


def extract_queries(
    con: Any,
    queries: list[tuple[str, str]],
    *,
    repeat: int = 1,
    node: str = "local",
    snapshot: "Any | None" = None,
) -> tuple[list[FragmentRecord], int]:
    """``queries`` is a list of ``(template_id, sql)``."""
    run_id = uuid.uuid4().hex[:12]
    all_records: list[FragmentRecord] = []
    unmatched_total = 0
    for repeat_index in range(repeat):
        for template_id, sql in queries:
            query_id = f"{template_id}-{repeat_index}"
            records, unmatched = extract_query(
                con,
                sql,
                run_id=run_id,
                query_id=query_id,
                template_id=template_id,
                node=node,
                snapshot=snapshot,
            )
            all_records.extend(records)
            unmatched_total += unmatched
    return all_records, unmatched_total


# --------------------------------------------------------------------------- #
# Workloads
# --------------------------------------------------------------------------- #


def split_statements(text: str) -> list[str]:
    """Split SQL text on ``;`` while respecting quotes and ``--`` comments."""
    statements: list[str] = []
    buffer: list[str] = []
    quote: str | None = None
    index = 0
    length = len(text)
    while index < length:
        char = text[index]
        if quote:
            buffer.append(char)
            if char == quote:
                quote = None
            index += 1
            continue
        if char in ("'", '"'):
            quote = char
            buffer.append(char)
            index += 1
            continue
        if char == "-" and index + 1 < length and text[index + 1] == "-":
            while index < length and text[index] != "\n":
                index += 1
            continue
        if char == ";":
            statement = "".join(buffer).strip()
            if statement:
                statements.append(statement)
            buffer = []
            index += 1
            continue
        buffer.append(char)
        index += 1
    tail = "".join(buffer).strip()
    if tail:
        statements.append(tail)
    return statements


def load_tpch(con: Any, scale: float) -> list[tuple[str, str]]:
    try:
        con.execute("INSTALL tpch; LOAD tpch;")
    except Exception as exc:  # pragma: no cover - needs network on first run
        raise RuntimeError(f"cannot load the tpch extension ({exc}); use --sql-file instead") from exc
    con.execute(f"CALL dbgen(sf={scale})")
    rows = con.execute("SELECT query_nr, query FROM tpch_queries() ORDER BY query_nr").fetchall()
    return [(f"tpch-q{nr:02d}", query) for nr, query in rows]


def demo_workload(con: Any) -> list[tuple[str, str]]:
    """A tiny self-contained workload: works offline, proves the extractor runs."""
    con.execute("CREATE SCHEMA IF NOT EXISTS demo")
    con.execute("CREATE OR REPLACE TABLE demo.users AS SELECT range AS user_id, range % 97 AS region FROM range(200000)")
    con.execute(
        "CREATE OR REPLACE TABLE demo.events AS "
        "SELECT range AS event_id, range % 200000 AS user_id, range % 500 AS kind, CAST(range AS DOUBLE) AS amount "
        "FROM range(2000000)"
    )
    return [
        ("demo-groups", "SELECT region, count(*) FROM demo.users GROUP BY region"),
        ("demo-join", "SELECT u.region, sum(e.amount) FROM demo.events e JOIN demo.users u USING(user_id) WHERE u.region < 5 GROUP BY u.region"),
        ("demo-filter", "SELECT count(*) FROM demo.events WHERE kind < 3 AND amount > 100"),
        ("demo-subquery", "SELECT count(*) FROM (SELECT user_id, count(*) c FROM demo.events GROUP BY user_id) WHERE c > 5"),
    ]


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Extract estimate/actual pairs from DuckDB plans")
    parser.add_argument("--out", required=True, help="JSONL telemetry output path")
    parser.add_argument("--db", default=None, help="DuckDB database file (default: in-memory)")
    parser.add_argument("--tpc-h", type=float, default=None, metavar="SF", help="generate and run TPC-H at scale SF")
    parser.add_argument("--sql-file", default=None, help="SQL file; statements separated by ';'")
    parser.add_argument("--demo", action="store_true", help="run the built-in offline demo workload")
    parser.add_argument("--repeat", type=int, default=1, help="repetitions per query (cold/warm)")
    parser.add_argument("--limit", type=int, default=None, help="run only the first N queries")
    parser.add_argument("--world", default=None, help="write a world snapshot (topology + stats) to this JSONL")
    parser.add_argument("--cluster-nodes", type=int, default=1, help="declared virtual cluster size for the snapshot")
    args = parser.parse_args(argv)

    con = connect(args.db)
    if args.tpc_h is not None:
        queries = load_tpch(con, args.tpc_h)
    elif args.sql_file:
        text = Path(args.sql_file).read_text(encoding="utf-8")
        queries = [(f"stmt-{i:02d}", sql) for i, sql in enumerate(split_statements(text), start=1)]
    elif args.demo:
        queries = demo_workload(con)
    else:
        parser.error("choose one of --demo, --tpc-h SF, --sql-file")
        return 2

    if args.limit:
        queries = queries[: args.limit]

    snapshot = None
    if args.world:
        from .world import WorldLog, collect_snapshot, single_node_topology, summarize, virtual_topology

        topology = single_node_topology() if args.cluster_nodes <= 1 else virtual_topology(args.cluster_nodes)
        snapshot = collect_snapshot(con, topology=topology)
        WorldLog(args.world).write(snapshot, mode="w")
        print(summarize(snapshot))
        print(f"world snapshot -> {args.world}")

    records, unmatched = extract_queries(con, queries, repeat=args.repeat, snapshot=snapshot)
    written = TelemetryLog(args.out).write(records, mode="w")

    usable = sum(1 for r in records if r.is_usable)
    print(f"queries:           {len(queries)} x {args.repeat}")
    print(f"records written:   {written} -> {args.out}")
    print(f"usable pairs:      {usable}")
    print(f"unmatched operators: {unmatched}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
