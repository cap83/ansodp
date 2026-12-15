"""Sidecar column-distribution statistics for blocks/subsets.

The catalog lives outside parquet (JSONL here, the same records can be written
into the mdtpdb catalog later).  Each record stores rows, null count, approximate
NDV, top-k values and min/max for one column of one subset/block.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

from .sketches import BloomFilter, HyperLogLog
from .world import ColumnStats, quote_identifier

_HEAVY_HITTER_NDV_LIMIT = 1000


@dataclass(frozen=True, slots=True)
class ColumnDistribution:
    table: str
    subset: str
    node: str
    column: str
    rows: int
    null_count: int
    ndv: int | None
    top_values: tuple[tuple[str, int], ...] = ()
    min_value: str | None = None
    max_value: str | None = None
    sample_fraction: float | None = None
    hll: str | None = None
    bloom: str | None = None
    hll_sample_fraction: float | None = None
    snapshot_id: str | None = None


def measure_distributions(
    con: Any,
    source: str,
    *,
    table: str,
    subset: str,
    node: str,
    columns: Sequence[str] | None = None,
    top_k: int = 3,
    sample_fraction: float | None = None,
    with_sketches: bool = False,
    with_hll: bool | None = None,
    with_bloom: bool | None = None,
    hll_sample_fraction: float | None = None,
    sketch_distinct_limit: int = 100_000,
    sketch_precision: int = 12,
    snapshot_id: str | None = None,
) -> tuple[ColumnDistribution, ...]:
    """Measure per-column distributions over a DuckDB table expression.

    ``with_sketches=True`` keeps the old both-sketch behaviour.  Use
    ``with_hll`` / ``with_bloom`` to request them independently.  Bloom filters
    always cover the full column (they are used for correctness-sensitive
    pruning); HLL can optionally be built from a row sample and records
    ``hll_sample_fraction``.
    """
    if sample_fraction is not None and not (0 < sample_fraction <= 1):
        raise ValueError(f"sample_fraction must be in (0, 1], got {sample_fraction}")
    if hll_sample_fraction is not None and not (0 < hll_sample_fraction <= 1):
        raise ValueError(
            f"hll_sample_fraction must be in (0, 1], got {hll_sample_fraction}"
        )
    if with_hll is None:
        with_hll = with_sketches
    if with_bloom is None:
        with_bloom = with_sketches
    sampled = sample_fraction is not None and sample_fraction < 1
    hll_sampled = hll_sample_fraction is not None and hll_sample_fraction < 1
    hll_source = (
        f"(SELECT * FROM {source} USING SAMPLE reservoir("
        f"{hll_sample_fraction * 100:.6g}%)) AS _hll_sample"
        if hll_sampled
        else source
    )
    sampled_source = (
        f"(SELECT * FROM {source} USING SAMPLE reservoir({sample_fraction * 100:.6g}%)) AS _sample"
        if sampled
        else source
    )
    scale = (1.0 / sample_fraction) if sampled else 1.0  # type: ignore[operator]
    observed = int(con.execute(f"SELECT count(*) FROM {sampled_source}").fetchone()[0])
    rows = int(round(observed * scale))
    if columns is None:
        columns = [
            row[0]
            for row in con.execute(f"DESCRIBE SELECT * FROM {source}").fetchall()
        ]
    records: list[ColumnDistribution] = []
    for column in columns:
        quoted = quote_identifier(column)
        observed_rows, non_null, ndv, min_value, max_value = con.execute(
            f"SELECT count(*), count({quoted}), approx_count_distinct({quoted}), "
            f"min({quoted}), max({quoted}) FROM {sampled_source}"
        ).fetchone()
        top_values: list[tuple[str, int]] = []
        if top_k > 0 and ndv is not None and 0 < int(ndv) <= _HEAVY_HITTER_NDV_LIMIT:
            value_rows = con.execute(
                f"SELECT {quoted}, count(*) c FROM {sampled_source} "
                f"GROUP BY {quoted} ORDER BY c DESC LIMIT {int(top_k)}"
            ).fetchall()
            top_values = [
                (str(value), int(round(count * scale)))
                for value, count in value_rows
                if value is not None
            ]
        hll = None
        bloom = None
        if (with_hll or with_bloom) and not sampled:
            can_full = ndv is not None and 0 < int(ndv) <= sketch_distinct_limit
            full_distinct: list[str] | None = None
            if with_bloom and can_full:
                full_distinct = [
                    str(row[0])
                    for row in con.execute(
                        f"SELECT DISTINCT {quoted} FROM {source} WHERE {quoted} IS NOT NULL"
                    ).fetchall()
                ]
                bloom = BloomFilter.from_values(full_distinct).to_base64()
            if with_hll:
                if hll_sampled:
                    if ndv is None or int(ndv) > 0:
                        sampled_values = [
                            str(row[0])
                            for row in con.execute(
                                f"SELECT DISTINCT {quoted} FROM {hll_source} "
                                f"WHERE {quoted} IS NOT NULL"
                            ).fetchall()
                        ]
                        hll = HyperLogLog.from_values(
                            sampled_values, precision=sketch_precision
                        ).to_base64()
                elif can_full:
                    if full_distinct is None:
                        full_distinct = [
                            str(row[0])
                            for row in con.execute(
                                f"SELECT DISTINCT {quoted} FROM {source} "
                                f"WHERE {quoted} IS NOT NULL"
                            ).fetchall()
                        ]
                    hll = HyperLogLog.from_values(
                        full_distinct, precision=sketch_precision
                    ).to_base64()
        records.append(
            ColumnDistribution(
                table=table,
                subset=subset,
                node=node,
                column=column,
                rows=rows,
                null_count=max(0, rows - int(round(int(non_null) * scale))),
                ndv=int(ndv) if ndv is not None else None,
                top_values=tuple(top_values),
                min_value=str(min_value) if min_value is not None else None,
                max_value=str(max_value) if max_value is not None else None,
                sample_fraction=sample_fraction,
                hll=hll,
                bloom=bloom,
                hll_sample_fraction=(hll_sample_fraction if hll is not None else None),
                snapshot_id=snapshot_id,
            )
        )
    return tuple(records)


class StatsCatalog:
    """In-memory map of (subset, column) -> ColumnDistribution with JSONL I/O."""

    def __init__(self, records: Iterable[ColumnDistribution] = ()) -> None:
        self._records: dict[tuple[str, str], ColumnDistribution] = {}
        for record in records:
            self.add(record)

    def __len__(self) -> int:
        return len(self._records)

    def add(self, record: ColumnDistribution) -> None:
        self._records[(record.subset, record.column)] = record

    def get(self, subset: str, column: str) -> ColumnDistribution | None:
        return self._records.get((subset, column))

    def for_subset(self, subset: str) -> tuple[ColumnDistribution, ...]:
        return tuple(
            record for (subset_id, _), record in self._records.items() if subset_id == subset
        )

    def to_column_stats(self, subset: str) -> tuple[ColumnStats, ...]:
        return tuple(
            ColumnStats(
                name=record.column,
                ndv=record.ndv,
                top_values=record.top_values,
                bloom=record.bloom,
                hll=record.hll,
                null_count=record.null_count,
                hll_sample_fraction=record.hll_sample_fraction,
                snapshot_id=record.snapshot_id,
            )
            for record in self.for_subset(subset)
        )

    def write_jsonl(self, path: str | Path) -> int:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("w", encoding="utf-8", newline="\n") as handle:
            for record in self._records.values():
                handle.write(json.dumps(asdict(record), ensure_ascii=False) + "\n")
        return len(self._records)

    @classmethod
    def from_jsonl(cls, path: str | Path) -> "StatsCatalog":
        records: list[ColumnDistribution] = []
        with Path(path).open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                payload = json.loads(line)
                payload["top_values"] = tuple(
                    (str(value), int(count)) for value, count in payload.get("top_values", [])
                )
                records.append(ColumnDistribution(**payload))
        return cls(records)


def attach_to_executor(executor: Any, catalog: StatsCatalog) -> int:
    """Attach sidecar statistics to already-registered subsets."""
    attached = 0
    for subset_id in executor.subsets:
        columns = catalog.to_column_stats(subset_id)
        if columns:
            executor.set_columns(subset_id, columns)
            attached += 1
    return attached
