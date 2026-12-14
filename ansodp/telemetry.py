"""Execution telemetry: one JSONL record per plan operator per query run.

The log is the dataset. Everything downstream — cardinality correction, strategy
ranking, placement — is trained and evaluated from it, so the schema is treated
as a contract: it carries a version and older rows stay readable.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Iterator

LOG_SCHEMA_VERSION = 2


@dataclass(frozen=True, slots=True)
class FragmentRecord:
    """One operator of one execution.

    ``est_rows`` is the classical estimate and therefore the baseline itself:
    a corrector that predicts a factor of 1.0 reproduces it exactly.
    """

    run_id: str
    query_id: str
    template_id: str
    operator_path: str
    operator: str
    est_rows: float | None = None
    act_rows: float | None = None
    latency_ms: float | None = None
    bytes_read: int | None = None
    bytes_moved: int | None = None
    strategy: str = "local"
    probe_used: bool = False
    probe_kind: str | None = None
    probe_ms: float | None = None
    node: str = "local"
    features: dict[str, float] = field(default_factory=dict)
    # World/step context (schema v2). Optional so v1 logs stay readable.
    snapshot_id: str | None = None
    step_id: str | None = None
    partition_count: int | None = None
    salt: int = 1
    skew_ratio: float | None = None

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["schema_version"] = LOG_SCHEMA_VERSION
        return payload

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "FragmentRecord":
        version = payload.pop("schema_version", 0)
        if version > LOG_SCHEMA_VERSION:
            raise ValueError(f"record from newer schema {version} > {LOG_SCHEMA_VERSION}")
        known = set(cls.__dataclass_fields__)  # type: ignore[attr-defined]
        return cls(**{k: v for k, v in payload.items() if k in known})

    @property
    def ratio(self) -> float | None:
        """``actual / estimate`` — the value the corrector learns to predict."""
        if self.est_rows and self.act_rows is not None:
            return self.act_rows / self.est_rows
        return None

    @property
    def is_usable(self) -> bool:
        """A record trains only if both sides exist and the estimate is positive."""
        return bool(self.est_rows) and self.act_rows is not None and self.est_rows > 0


class TelemetryLog:
    """Append-only JSONL writer/reader."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def write(self, records: list[FragmentRecord], *, mode: str = "a") -> int:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open(mode, encoding="utf-8", newline="\n") as handle:
            for record in records:
                handle.write(json.dumps(record.to_dict(), ensure_ascii=False) + "\n")
        return len(records)

    def read(self) -> Iterator[FragmentRecord]:
        if not self.path.exists():
            return
        with self.path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if line:
                    yield FragmentRecord.from_dict(json.loads(line))

    def count(self) -> int:
        return sum(1 for _ in self.read())

    def training_pairs(self) -> list[tuple[float, float]]:
        """``(estimate, actual)`` for records that can be used at all."""
        return [(r.est_rows, r.act_rows) for r in self.read() if r.is_usable]  # type: ignore[misc]
