"""Subset / Task / Step: the unit of data and the units of work (ADR-019).

A *subset* is a logical set of rows of a table or intermediate result. Its
boundary may be volume-based (rows/bytes) or logical (hash bucket, key range,
predicate). A subset lives on one node; a *replica* is a copy on another node.
How subsets map to parquet files is many-to-many and is not modeled here.

A *step* is a logical operation over subsets. A *task* is the execution of a
step over one or several subsets on one node, and it is the unit of accounting,
observation and re-planning.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from .world import ColumnStats, Topology


class StepKind(str, Enum):
    FILTER = "filter"
    PROJECT = "project"
    MAP = "map"
    JOIN = "join"
    PIPELINE = "pipeline"
    AGGREGATE = "aggregate"
    SORT = "sort"
    LIMIT = "limit"
    SHUFFLE = "shuffle"
    BROADCAST = "broadcast"
    REPLICATE = "replicate"
    GATHER = "gather"
    MEASURE_STATS = "measure_stats"


class TaskState(str, Enum):
    PLANNED = "planned"
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"
    CANCELLED = "cancelled"


@dataclass(frozen=True, slots=True)
class Subset:
    """A logical piece of a table that lives entirely on one node."""

    id: str
    table: str
    node: str
    definition: str | None = None
    rows: int | None = None
    bytes: int | None = None
    columns: tuple[ColumnStats, ...] = ()
    replicas: tuple[str, ...] = ()

    def locations(self) -> tuple[str, ...]:
        """The home node followed by every node that holds a replica."""
        return (self.node, *self.replicas)

    def is_available_on(self, node: str) -> bool:
        return node == self.node or node in self.replicas

    def column(self, name: str) -> ColumnStats:
        for column in self.columns:
            if column.name == name:
                return column
        raise KeyError(name)

    def validate(self, topology: Topology | None = None) -> list[str]:
        problems: list[str] = []
        if not self.id:
            problems.append("subset id is empty")
        if not self.table:
            problems.append(f"subset {self.id}: table is empty")
        if not self.node:
            problems.append(f"subset {self.id}: node is empty")
        if self.rows is not None and self.rows < 0:
            problems.append(f"subset {self.id}: rows must be >= 0")
        if self.bytes is not None and self.bytes < 0:
            problems.append(f"subset {self.id}: bytes must be >= 0")
        if self.node in self.replicas:
            problems.append(f"subset {self.id}: replica listed on the home node")
        if len(set(self.replicas)) != len(self.replicas):
            problems.append(f"subset {self.id}: duplicate replica node")
        if topology is not None:
            known = set(topology.names())
            if self.node not in known:
                problems.append(f"subset {self.id}: unknown home node '{self.node}'")
            for replica in self.replicas:
                if replica not in known:
                    problems.append(f"subset {self.id}: unknown replica node '{replica}'")
        return problems


@dataclass(frozen=True, slots=True)
class Step:
    """A logical operation over subsets, possibly executed by many tasks."""

    id: str
    kind: StepKind
    inputs: tuple[str, ...] = ()
    node: str | None = None
    params: tuple[tuple[str, str], ...] = ()

    def param(self, name: str, default: str | None = None) -> str | None:
        for key, value in self.params:
            if key == name:
                return value
        return default

    def validate(self, known_subsets: set[str] | None = None) -> list[str]:
        problems: list[str] = []
        if not self.id:
            problems.append("step id is empty")
        if not self.inputs:
            problems.append(f"step {self.id}: inputs are empty")
        if known_subsets is not None:
            for input_subset in self.inputs:
                if input_subset not in known_subsets:
                    problems.append(f"step {self.id}: unknown input subset '{input_subset}'")
        return problems


@dataclass(frozen=True, slots=True)
class Task:
    """Execution of one step over a subset (or a few) on one node."""

    id: str
    step_id: str
    node: str
    inputs: tuple[str, ...] = ()
    outputs: tuple[str, ...] = ()
    state: TaskState = TaskState.PLANNED
    rows_in: int | None = None
    rows_out: int | None = None
    bytes_in: int | None = None
    bytes_out: int | None = None
    latency_ms: float | None = None
    kind: StepKind | None = None
    details: dict[str, Any] = field(default_factory=dict)
    error: str | None = None

    @property
    def is_finished(self) -> bool:
        return self.state in (TaskState.DONE, TaskState.FAILED, TaskState.CANCELLED)
