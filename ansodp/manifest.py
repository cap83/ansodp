"""Versioned block manifests and immutable table snapshots.

A snapshot describes the blocks a query may read.  Background maintenance writes
new parquet files and a new snapshot atomically; readers keep the old snapshot
alive until their tasks finish.  The manifest is independent of the execution
engine and can later be backed by mdtpdb's catalog.
"""

from __future__ import annotations

import json
import os
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def new_snapshot_id() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + "-" + uuid.uuid4().hex[:8]


@dataclass(frozen=True, slots=True)
class BlockRef:
    block_id: str
    table: str
    path: str
    rows: int | None = None
    bytes: int | None = None
    node: str = "n0"
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "BlockRef":
        return cls(
            block_id=str(payload["block_id"]),
            table=str(payload["table"]),
            path=str(payload["path"]),
            rows=payload.get("rows"),
            bytes=payload.get("bytes"),
            node=str(payload.get("node", "n0")),
            metadata=dict(payload.get("metadata") or {}),
        )


@dataclass(frozen=True, slots=True)
class Snapshot:
    snapshot_id: str
    table: str
    blocks: tuple[BlockRef, ...]
    created_at: str
    parent_id: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def total_rows(self) -> int | None:
        values = [block.rows for block in self.blocks]
        if any(value is None for value in values):
            return None
        return sum(int(value) for value in values)

    def block_ids(self) -> tuple[str, ...]:
        return tuple(block.block_id for block in self.blocks)

    def to_dict(self) -> dict[str, Any]:
        return {
            "snapshot_id": self.snapshot_id,
            "table": self.table,
            "blocks": [block.to_dict() for block in self.blocks],
            "created_at": self.created_at,
            "parent_id": self.parent_id,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "Snapshot":
        return cls(
            snapshot_id=str(payload["snapshot_id"]),
            table=str(payload["table"]),
            blocks=tuple(BlockRef.from_dict(block) for block in payload.get("blocks", [])),
            created_at=str(payload.get("created_at", "")),
            parent_id=payload.get("parent_id"),
            metadata=dict(payload.get("metadata") or {}),
        )


class ManifestStore:
    """JSON manifest store with atomic snapshot publication."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)

    def _table_dir(self, table: str) -> Path:
        if not table or table in (".", "..") or "/" in table or "\\" in table:
            raise ValueError(f"invalid table name '{table}'")
        return self.root / table

    def snapshot_path(self, table: str, snapshot_id: str) -> Path:
        return self._table_dir(table) / f"{snapshot_id}.json"

    def current_path(self, table: str) -> Path:
        return self._table_dir(table) / "current.json"

    @staticmethod
    def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
        try:
            with temp.open("w", encoding="utf-8", newline="\n") as handle:
                json.dump(payload, handle, ensure_ascii=False, indent=2)
                handle.write("\n")
            os.replace(temp, path)
        finally:
            if temp.exists():
                temp.unlink()

    def write(self, snapshot: Snapshot, *, publish: bool = True) -> Path:
        path = self.snapshot_path(snapshot.table, snapshot.snapshot_id)
        self._atomic_write_json(path, snapshot.to_dict())
        if publish:
            self.publish(snapshot)
        return path

    def publish(self, snapshot: Snapshot) -> Path:
        path = self.snapshot_path(snapshot.table, snapshot.snapshot_id)
        if not path.exists():
            self.write(snapshot, publish=False)
        pointer = self.current_path(snapshot.table)
        self._atomic_write_json(
            pointer,
            {"snapshot_id": snapshot.snapshot_id, "path": path.as_posix()},
        )
        return pointer

    def read(self, table: str, snapshot_id: str) -> Snapshot:
        path = self.snapshot_path(table, snapshot_id)
        with path.open("r", encoding="utf-8") as handle:
            return Snapshot.from_dict(json.load(handle))

    def current(self, table: str) -> Snapshot | None:
        pointer = self.current_path(table)
        if not pointer.exists():
            return None
        with pointer.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        return self.read(table, str(payload["snapshot_id"]))

    def list_ids(self, table: str) -> tuple[str, ...]:
        directory = self._table_dir(table)
        if not directory.exists():
            return ()
        return tuple(sorted(path.stem for path in directory.glob("*.json") if path.name != "current.json"))


def make_snapshot(
    table: str,
    blocks: Iterable[BlockRef],
    *,
    snapshot_id: str | None = None,
    parent_id: str | None = None,
    metadata: dict[str, Any] | None = None,
) -> Snapshot:
    return Snapshot(
        snapshot_id=snapshot_id or new_snapshot_id(),
        table=table,
        blocks=tuple(blocks),
        created_at=utc_now(),
        parent_id=parent_id,
        metadata=dict(metadata or {}),
    )
