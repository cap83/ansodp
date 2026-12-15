"""World snapshot: everything the planner knows besides the query itself.

A snapshot is what the step-by-step planner sees at the moment it decides:
topology, node capacity and free space, and table/column statistics, including
shard placement. It is captured once per decision (ADR-016), so a decision can
always be replayed against the exact inputs it was made with.

Nodes of mdtpdb will eventually push statistics during execution and topology
will come from ZooKeeper. This module deliberately defines provider-free plain
data: a provider fills it in, the log stores it. Nothing here talks to ZK.
"""

from __future__ import annotations

import json
import os
import shutil
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator


@dataclass(frozen=True, slots=True)
class NodeCapacity:
    name: str
    rack: str = "default"
    cores: int | None = None
    memory_bytes: int | None = None
    disk_total_bytes: int | None = None
    disk_free_bytes: int | None = None


@dataclass(frozen=True, slots=True)
class NodeLoad:
    """Recent viability metrics of one node (ADR-017).

    Utilisations are fractions in [0, 1]; throughput is bytes per second.
    ``None`` means "not reported" and must not be read as idle — the provider
    may be behind or the metric may be unavailable. ``age_seconds`` is how old
    the sample is at the moment of the snapshot.
    """

    node: str
    age_seconds: float | None = None
    cpu_util: float | None = None
    memory_util: float | None = None
    disk_util: float | None = None
    disk_read_bps: float | None = None
    disk_write_bps: float | None = None
    net_util: float | None = None
    net_rx_bps: float | None = None
    net_tx_bps: float | None = None
    running_tasks: int | None = None
    alive: bool = True

    def __post_init__(self) -> None:
        for name in ("cpu_util", "memory_util", "disk_util", "net_util"):
            value = getattr(self, name)
            if value is not None and not (0.0 <= value <= 1.0):
                raise ValueError(f"{name} must be in [0, 1], got {value}")
        for name in ("age_seconds", "disk_read_bps", "disk_write_bps", "net_rx_bps", "net_tx_bps"):
            value = getattr(self, name)
            if value is not None and value < 0:
                raise ValueError(f"{name} must be >= 0, got {value}")
        if self.running_tasks is not None and self.running_tasks < 0:
            raise ValueError("running_tasks must be >= 0")


@dataclass(frozen=True, slots=True)
class Topology:
    nodes: tuple[NodeCapacity, ...] = ()

    def names(self) -> list[str]:
        return [node.name for node in self.nodes]

    def node(self, name: str) -> NodeCapacity:
        for node in self.nodes:
            if node.name == name:
                return node
        raise KeyError(name)

    def validate(self) -> list[str]:
        problems: list[str] = []
        names = self.names()
        if not names:
            problems.append("topology has no nodes")
        if len(set(names)) != len(names):
            problems.append("duplicate node name")
        for node in self.nodes:
            if node.disk_free_bytes is not None and node.disk_total_bytes is not None:
                if node.disk_free_bytes > node.disk_total_bytes:
                    problems.append(f"{node.name}: free space exceeds total")
        return problems


@dataclass(frozen=True, slots=True)
class ShardStats:
    shard: str
    node: str
    rows: int | None = None
    bytes: int | None = None


@dataclass(frozen=True, slots=True)
class ColumnStats:
    name: str
    ndv: int | None = None
    top_values: tuple[tuple[str, int], ...] = field(default_factory=tuple)
    bloom: str | None = None
    hll: str | None = None
    null_count: int | None = None
    hll_sample_fraction: float | None = None
    snapshot_id: str | None = None


@dataclass(frozen=True, slots=True)
class TableStats:
    name: str
    rows: int
    bytes: int | None = None
    columns: tuple[ColumnStats, ...] = field(default_factory=tuple)
    shards: tuple[ShardStats, ...] = field(default_factory=tuple)
    #: None means a full scan; a fraction marks statistics measured by sampling (ADR-018).
    sample_fraction: float | None = None

    def column(self, name: str) -> ColumnStats:
        for column in self.columns:
            if column.name == name:
                return column
        raise KeyError(name)


@dataclass(frozen=True, slots=True)
class WorldSnapshot:
    snapshot_id: str
    taken_at: str
    topology: Topology
    tables: tuple[TableStats, ...] = ()
    loads: tuple[NodeLoad, ...] = ()

    def table(self, name: str) -> TableStats:
        for table in self.tables:
            if table.name == name:
                return table
        raise KeyError(name)

    def load(self, name: str) -> NodeLoad | None:
        for load in self.loads:
            if load.node == name:
                return load
        return None

    def validate(self) -> list[str]:
        problems = list(self.topology.validate())
        if self.loads:
            nodes = set(self.topology.names())
            seen: set[str] = set()
            for load in self.loads:
                if load.node not in nodes:
                    problems.append(f"load refers to unknown node '{load.node}'")
                if load.node in seen:
                    problems.append(f"duplicate load for node '{load.node}'")
                seen.add(load.node)
        return problems

    @property
    def total_rows(self) -> int:
        return sum(table.rows for table in self.tables)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "WorldSnapshot":
        topology = Topology(tuple(NodeCapacity(**node) for node in payload.get("topology", {}).get("nodes", [])))
        tables = []
        for raw in payload.get("tables", []):
            columns = tuple(
                ColumnStats(
                    name=column["name"],
                    ndv=column.get("ndv"),
                    top_values=tuple((str(value), int(count)) for value, count in column.get("top_values", [])),
                )
                for column in raw.get("columns", [])
            )
            shards = tuple(ShardStats(**shard) for shard in raw.get("shards", []))
            tables.append(
                TableStats(
                    name=raw["name"],
                    rows=raw["rows"],
                    bytes=raw.get("bytes"),
                    columns=columns,
                    shards=shards,
                    sample_fraction=raw.get("sample_fraction"),
                )
            )
        return cls(
            snapshot_id=payload["snapshot_id"],
            taken_at=payload["taken_at"],
            topology=topology,
            tables=tuple(tables),
            loads=tuple(NodeLoad(**load) for load in payload.get("loads", [])),
        )


class WorldLog:
    """Append-only JSONL of snapshots, one snapshot per decision point."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def write(self, snapshot: WorldSnapshot, *, mode: str = "a") -> WorldSnapshot:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open(mode, encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps(snapshot.to_dict(), ensure_ascii=False) + "\n")
        return snapshot

    def read(self) -> Iterator[WorldSnapshot]:
        if not self.path.exists():
            return
        with self.path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if line:
                    yield WorldSnapshot.from_dict(json.loads(line))

    def latest(self) -> WorldSnapshot | None:
        return next(iter(reversed(list(self.read()))), None)


# --------------------------------------------------------------------------- #
# Providers (plain, no external services yet)
# --------------------------------------------------------------------------- #


def local_node(name: str = "local", *, rack: str = "local") -> NodeCapacity:
    """Free space is real: it is what the local filesystem reports right now."""
    usage = shutil.disk_usage(Path.cwd())
    return NodeCapacity(
        name=name,
        rack=rack,
        cores=os.cpu_count(),
        memory_bytes=None,
        disk_total_bytes=getattr(usage, "total", None),
        disk_free_bytes=getattr(usage, "free", None),
    )


def single_node_topology() -> Topology:
    return Topology((local_node(),))


def virtual_topology(nodes: int, *, nodes_prefix: str = "n", rack: str = "rack-0") -> Topology:
    """Declared virtual cluster: every node gets the local host's capacity.

    This is a *declaration* for the mock cluster (ADR-006). Real capacity and
    topology will be supplied by the provider (ZooKeeper later).
    """
    if nodes < 1:
        raise ValueError("nodes must be >= 1")
    local = local_node("probe", rack=rack)
    return Topology(
        tuple(
            NodeCapacity(
                name=f"{nodes_prefix}{index}",
                rack=rack,
                cores=local.cores,
                memory_bytes=local.memory_bytes,
                disk_total_bytes=local.disk_total_bytes,
                disk_free_bytes=local.disk_free_bytes,
            )
            for index in range(nodes)
        )
    )


# --------------------------------------------------------------------------- #
# DuckDB statistics collection
# --------------------------------------------------------------------------- #


def quote_identifier(identifier: str) -> str:
    return '"' + identifier.replace('"', '""') + '"'


_quote = quote_identifier


SYSTEM_SCHEMAS = ("information_schema", "pg_catalog")


def collect_table_stats(
    con: Any,
    *,
    schema: str | None = None,
    top_k: int = 3,
    heavy_hitter_ndv_limit: int = 1000,
) -> list[TableStats]:
    """Rows, approximate NDV and top-k values for user tables.

    NDV uses ``approx_count_distinct`` (cheap, hyperloglog). Heavy hitters are
    collected only for low-cardinality columns, where they describe skew and
    are cheap to compute. ``schema=None`` scans every non-system schema;
    table names outside ``main`` are qualified as ``schema.table``.
    """
    rows = con.execute(
        "SELECT schema_name, table_name FROM duckdb_tables() "
        "WHERE schema_name NOT IN ('information_schema', 'pg_catalog') "
        "ORDER BY schema_name, table_name"
    ).fetchall()
    if schema is not None:
        rows = [row for row in rows if row[0] == schema]

    result: list[TableStats] = []
    for schema_name, table_name in rows:
        qualified = f"{_quote(schema_name)}.{_quote(table_name)}"
        display = table_name if schema_name == "main" else f"{schema_name}.{table_name}"
        try:
            count = con.execute(f"SELECT count(*) FROM {qualified}").fetchone()[0]
        except Exception:
            continue
        column_rows = con.execute(
            "SELECT column_name FROM information_schema.columns "
            "WHERE table_schema = ? AND table_name = ? ORDER BY ordinal_position",
            [schema_name, table_name],
        ).fetchall()
        columns: list[ColumnStats] = []
        for (column_name,) in column_rows:
            column_quoted = _quote(column_name)
            try:
                ndv = con.execute(f"SELECT approx_count_distinct({column_quoted}) FROM {qualified}").fetchone()[0]
            except Exception:
                ndv = None
            top_values: list[tuple[str, int]] = []
            if top_k > 0 and ndv is not None and 0 < ndv <= heavy_hitter_ndv_limit:
                value_rows = con.execute(
                    f"SELECT {column_quoted}, count(*) c FROM {qualified} "
                    f"GROUP BY {column_quoted} ORDER BY c DESC LIMIT {int(top_k)}"
                ).fetchall()
                top_values = [(str(value), int(frequency)) for value, frequency in value_rows if value is not None]
            columns.append(
                ColumnStats(
                    name=column_name,
                    ndv=int(ndv) if ndv is not None else None,
                    top_values=tuple(top_values),
                )
            )
        result.append(TableStats(name=display, rows=int(count), bytes=None, columns=tuple(columns)))
    return result


def collect_snapshot(
    con: Any,
    *,
    topology: Topology | None = None,
    placement_node: str | None = None,
    top_k: int = 3,
    snapshot_id: str | None = None,
    taken_at: str | None = None,
    loads: tuple[NodeLoad, ...] = (),
) -> WorldSnapshot:
    topology = topology or single_node_topology()
    problems = topology.validate()
    if problems:
        raise ValueError("; ".join(problems))
    placement_node = placement_node or topology.names()[0]
    topology.node(placement_node)  # raises if the node is unknown
    known_nodes = set(topology.names())
    for load in loads:
        if load.node not in known_nodes:
            raise ValueError(f"load refers to unknown node '{load.node}'")

    tables = collect_table_stats(con, top_k=top_k)
    # Single-node placement for now; sharded placement comes with the virtual cluster.
    placed = [
        TableStats(
            name=table.name,
            rows=table.rows,
            bytes=table.bytes,
            columns=table.columns,
            shards=(ShardStats(shard="main", node=placement_node, rows=table.rows, bytes=table.bytes),),
        )
        for table in tables
    ]
    return WorldSnapshot(
        snapshot_id=snapshot_id or uuid.uuid4().hex[:12],
        taken_at=taken_at or datetime.now(timezone.utc).isoformat(),
        topology=topology,
        tables=tuple(placed),
        loads=loads,
    )


def summarize(snapshot: WorldSnapshot) -> str:
    lines = [
        f"snapshot {snapshot.snapshot_id} at {snapshot.taken_at}",
        f"nodes: {len(snapshot.topology.nodes)}  tables: {len(snapshot.tables)}  rows: {snapshot.total_rows}",
    ]
    for node in snapshot.topology.nodes:
        free = "?" if node.disk_free_bytes is None else f"{node.disk_free_bytes / 2**30:.1f} GiB"
        line = f"  {node.name}: free {free}"
        load = snapshot.load(node.name)
        if load is not None:
            parts = []
            if load.cpu_util is not None:
                parts.append(f"cpu {load.cpu_util:.0%}")
            if load.disk_util is not None:
                parts.append(f"disk {load.disk_util:.0%}")
            if load.net_util is not None:
                parts.append(f"net {load.net_util:.0%}")
            if load.age_seconds is not None:
                parts.append(f"age {load.age_seconds:.0f}s")
            if load.alive is False:
                parts.append("DEAD")
            if parts:
                line += "  " + " ".join(parts)
        lines.append(line)
    return "\n".join(lines)


__all__ = [
    "ColumnStats",
    "NodeCapacity",
    "NodeLoad",
    "ShardStats",
    "TableStats",
    "Topology",
    "WorldLog",
    "WorldSnapshot",
    "collect_snapshot",
    "collect_table_stats",
    "local_node",
    "single_node_topology",
    "summarize",
    "virtual_topology",
]
