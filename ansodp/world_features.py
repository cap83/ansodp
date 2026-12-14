"""World-derived features attached to plan operators (ADR-016).

The cardinality corrector in P1 saw only plan shape numbers and its own estimate.
This module adds what the world snapshot knows: table sizes, column NDV, heavy
hitters (skew), join-key statistics and node capacity. The join is done during
plan extraction, so every operator record carries the snapshot's facts as
numeric features.

Feature source for tables: the ``Table`` entry in DuckDB's JSON plan extra_info
(``memory.main.lineitem`` / ``memory.demo.users``), resolved against snapshot
table names. Join keys come from the ``Conditions`` text of join nodes.
"""

from __future__ import annotations

import re
from typing import Any

from .world import WorldSnapshot

_IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_SQL_KEYWORDS = {
    "and", "or", "not", "case", "when", "then", "else", "end", "cast", "as",
    "true", "false", "null", "is", "in", "like", "between", "distinct",
}


def _walk(node: dict[str, Any]):
    yield node
    for child in node.get("children") or []:
        yield from _walk(child)


def _resolve_table(raw: str | None, known: set[str]) -> str | None:
    """Map ``memory.main.t`` / ``memory.demo.u`` to a snapshot table name."""
    if not raw:
        return None
    parts = raw.split(".")
    candidates: list[str] = []
    if len(parts) >= 2:
        candidates.append(".".join(parts[1:]))
    candidates.append(parts[-1])
    candidates.append(raw)
    for candidate in candidates:
        if candidate in known:
            return candidate
    return None


def subtree_tables(est_node: dict[str, Any], snapshot: WorldSnapshot) -> list[str]:
    known = {table.name for table in snapshot.tables}
    found: list[str] = []
    for node in _walk(est_node):
        table = (node.get("extra_info") or {}).get("Table")
        name = _resolve_table(table, known)
        if name and name not in found:
            found.append(name)
    return found


def _condition_columns(est_node: dict[str, Any]) -> list[str]:
    columns: list[str] = []
    for node in _walk(est_node):
        extra = node.get("extra_info") or {}
        conditions = extra.get("Conditions")
        if not conditions:
            continue
        for token in _IDENT.findall(str(conditions)):
            if token.lower() in _SQL_KEYWORDS:
                continue
            if token not in columns:
                columns.append(token)
    return columns


def world_features(
    snapshot: WorldSnapshot,
    est_node: dict[str, Any],
    node_name: str | None = None,
) -> dict[str, float]:
    """Numeric features from the world snapshot for one operator subtree."""
    features: dict[str, float] = {}
    topology = snapshot.topology
    if topology.nodes:
        features["cluster_nodes"] = float(len(topology.nodes))
    node = None
    if node_name:
        try:
            node = topology.node(node_name)
        except KeyError:
            node = topology.nodes[0]
    elif topology.nodes:
        node = topology.nodes[0]
    if node is not None:
        if node.cores:
            features["node_cores"] = float(node.cores)
        if node.disk_free_bytes is not None:
            features["node_disk_free_bytes"] = float(node.disk_free_bytes)
            if node.disk_total_bytes:
                features["node_disk_free_fraction"] = node.disk_free_bytes / node.disk_total_bytes
        load = snapshot.load(node.name)
        if load is not None:
            # Missing metrics are simply absent: the loader's sentinel (-1) keeps
            # them distinct from a genuinely idle (0.0) node (ADR-017).
            features["node_alive"] = 1.0 if load.alive else 0.0
            for key, attribute in (
                ("node_cpu_util", "cpu_util"),
                ("node_memory_util", "memory_util"),
                ("node_disk_util", "disk_util"),
                ("node_net_util", "net_util"),
            ):
                value = getattr(load, attribute)
                if value is not None:
                    features[key] = float(value)
            if load.running_tasks is not None:
                features["node_running_tasks"] = float(load.running_tasks)
            if load.age_seconds is not None:
                features["node_load_age_s"] = float(load.age_seconds)

    if snapshot.loads:
        for prefix, attribute in (("cpu", "cpu_util"), ("disk", "disk_util"), ("net", "net_util")):
            values = [getattr(load, attribute) for load in snapshot.loads if getattr(load, attribute) is not None]
            if values:
                features[f"cluster_{prefix}_max"] = float(max(values))
        features["cluster_dead_nodes"] = float(sum(1 for load in snapshot.loads if not load.alive))

    tables = subtree_tables(est_node, snapshot)
    if not tables:
        return features
    stats = [snapshot.table(name) for name in tables]
    features["table_count"] = float(len(stats))
    features["table_rows_max"] = float(max(table.rows for table in stats))
    features["table_rows_sum"] = float(sum(table.rows for table in stats))

    skews: list[float] = []
    column_index: dict[str, list[tuple[Any, Any]]] = {}
    for table in stats:
        for column in table.columns:
            column_index.setdefault(column.name, []).append((table, column))
            if column.top_values and table.rows > 0:
                skews.append(column.top_values[0][1] / table.rows)
    if skews:
        features["skew_top1_max"] = float(max(skews))

    ndvs: list[float] = []
    selectivities: list[float] = []
    for token in _condition_columns(est_node):
        for table, column in column_index.get(token, []):
            if column.ndv is not None:
                ndvs.append(float(column.ndv))
                if table.rows > 0:
                    selectivities.append(float(column.ndv) / table.rows)
    if ndvs:
        features["join_key_ndv_max"] = float(max(ndvs))
        features["join_key_ndv_sum"] = float(sum(ndvs))
        if selectivities:
            features["join_key_selectivity_max"] = float(max(selectivities))
    return features
