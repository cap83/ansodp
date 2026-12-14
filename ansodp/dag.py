"""Distributed plan as a DAG of fragments connected by exchanges (ADR-012, ADR-014).

A fragment is local work that one node executes (an opaque DuckDB operator tree).
An exchange is an edge that moves data between fragments.

This is the *executed* plan: because planning is step-by-step (ADR-014), the DAG
is a record of decisions already taken, not a plan fixed in advance. The
validator still states the invariants every next step must satisfy before it is
scored and executed.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class ExchangeKind(str, Enum):
    LOCAL = "local"                      # colocated: data is already where it is needed
    BROADCAST = "broadcast"              # replicate the whole input to every consumer
    HASH_SHUFFLE = "hash_shuffle"        # partition by hash(key) into P partitions
    SALTED_HASH = "salted_hash"          # partition by hash(key, salt), breaks skew
    GATHER = "gather"                    # bring everything to one place
    REPLICATE_FOR_SALT = "replicate_for_salt"  # join companion to SALTED_HASH (ADR-013)


_PARTITIONING_KINDS = {"single", "hash", "salted_hash", "replicated", "none"}


@dataclass(frozen=True, slots=True)
class Partitioning:
    """How a fragment's output is laid out."""

    kind: str = "single"
    keys: tuple[str, ...] = ()
    partitions: int = 1
    salt: int = 1

    def __post_init__(self) -> None:
        if self.kind not in _PARTITIONING_KINDS:
            raise ValueError(f"unknown partitioning kind: {self.kind}")
        if self.partitions < 1:
            raise ValueError("partitions must be >= 1")
        if self.kind in ("hash", "salted_hash") and not self.keys:
            raise ValueError(f"{self.kind} needs key columns")
        if self.kind == "salted_hash" and self.salt < 2:
            raise ValueError("salted_hash needs salt >= 2")


@dataclass(frozen=True, slots=True)
class Fragment:
    id: str
    node: str
    operators: tuple[str, ...] = ()
    partitioning: Partitioning = Partitioning()
    est_rows: float | None = None


@dataclass(frozen=True, slots=True)
class Exchange:
    source: str
    target: str
    kind: ExchangeKind
    keys: tuple[str, ...] = ()
    partitions: int = 1
    salt: int = 1

    def __post_init__(self) -> None:
        if self.partitions < 1:
            raise ValueError("partitions must be >= 1")
        if self.kind == ExchangeKind.HASH_SHUFFLE and not self.keys:
            raise ValueError("hash_shuffle needs key columns")
        if self.kind == ExchangeKind.SALTED_HASH:
            if not self.keys:
                raise ValueError("salted_hash needs key columns")
            if self.salt < 2:
                raise ValueError("salted_hash needs salt >= 2")
        if self.kind == ExchangeKind.REPLICATE_FOR_SALT and self.salt < 2:
            raise ValueError("replicate_for_salt needs salt >= 2")
        if self.kind == ExchangeKind.GATHER and self.partitions != 1:
            raise ValueError("gather always produces a single partition")


@dataclass(frozen=True, slots=True)
class PlanDAG:
    fragments: tuple[Fragment, ...]
    exchanges: tuple[Exchange, ...]

    # -- lookups --------------------------------------------------------- #

    def fragment(self, fragment_id: str) -> Fragment:
        for fragment in self.fragments:
            if fragment.id == fragment_id:
                return fragment
        raise KeyError(fragment_id)

    def incoming(self, fragment_id: str) -> tuple[Exchange, ...]:
        return tuple(exchange for exchange in self.exchanges if exchange.target == fragment_id)

    def outgoing(self, fragment_id: str) -> tuple[Exchange, ...]:
        return tuple(exchange for exchange in self.exchanges if exchange.source == fragment_id)

    def sources(self) -> list[str]:
        targets = {exchange.target for exchange in self.exchanges}
        return [fragment.id for fragment in self.fragments if fragment.id not in targets]

    def sinks(self) -> list[str]:
        sources = {exchange.source for exchange in self.exchanges}
        return [fragment.id for fragment in self.fragments if fragment.id not in sources]

    # -- validation ------------------------------------------------------ #

    def validate(self) -> list[str]:
        problems: list[str] = []
        ids = [fragment.id for fragment in self.fragments]
        if not ids:
            problems.append("plan has no fragments")
        if len(set(ids)) != len(ids):
            problems.append("duplicate fragment id")
        known = set(ids)
        for element in self.exchanges:
            if element.source not in known:
                problems.append(f"exchange source '{element.source}' does not exist")
            if element.target not in known:
                problems.append(f"exchange target '{element.target}' does not exist")
            if element.source == element.target:
                problems.append(f"fragment '{element.source}' exchanges data with itself")
        if self._has_cycle():
            problems.append("plan DAG contains a cycle")
        sinks = self.sinks()
        if len(sinks) != 1:
            problems.append(f"expected exactly one sink fragment, got {len(sinks)}: {sinks}")
        if not self.sources():
            problems.append("plan DAG has no source fragment")
        return problems

    def _has_cycle(self) -> bool:
        try:
            self.topological_order()
        except ValueError:
            return True
        return False

    def topological_order(self) -> list[str]:
        ids = {fragment.id for fragment in self.fragments}
        indegree = {fragment.id: 0 for fragment in self.fragments}
        adjacency: dict[str, list[str]] = {fragment.id: [] for fragment in self.fragments}
        for element in self.exchanges:
            # Unknown endpoints are reported by validate(); they must not crash the sort.
            if element.source in ids and element.target in ids and element.source != element.target:
                adjacency[element.source].append(element.target)
                indegree[element.target] += 1
        queue = [fragment_id for fragment_id, degree in indegree.items() if degree == 0]
        order: list[str] = []
        while queue:
            node = queue.pop(0)
            order.append(node)
            for target in adjacency[node]:
                indegree[target] -= 1
                if indegree[target] == 0:
                    queue.append(target)
        if len(order) != len(self.fragments):
            raise ValueError("plan DAG contains a cycle")
        return order
