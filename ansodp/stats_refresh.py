"""On-demand statistics refresh, a.k.a. "re-measure fields" (ADR-018).

Cardinality of a local operator depends on column statistics. When they are
stale or missing, the planner can spend a step to re-measure them — by sampling
or by a full scan — and get a new snapshot. This module implements the
measurement; whether it is worth spending the step is the planner's decision
(value of information, ADR-005).

A full scan is exact for rows and approximate for NDV (HyperLogLog). Sampling
scales observed counts back to table scale and records the fraction so the
provenance travels with the numbers.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any, Iterable

from .world import ColumnStats, TableStats, WorldSnapshot, quote_identifier


def _split_name(table_name: str) -> tuple[str, str]:
    schema, dot, table = table_name.rpartition(".")
    if dot:
        return schema, table
    return "main", table


def measure_table_stats(
    con: Any,
    table_name: str,
    *,
    columns: Iterable[str] | None = None,
    sample_fraction: float | None = None,
    top_k: int = 3,
    heavy_hitter_ndv_limit: int = 1000,
) -> TableStats:
    """Measure rows, NDV and heavy hitters for one table (or selected columns).

    ``sample_fraction``: ``None`` or ``1.0`` means a full scan; a value in
    ``(0, 1)`` samples. Sampled frequencies are scaled back to table scale.
    """
    if sample_fraction is not None and not (0.0 < sample_fraction <= 1.0):
        raise ValueError(f"sample_fraction must be in (0, 1], got {sample_fraction}")
    schema, table = _split_name(table_name)
    qualified = f"{quote_identifier(schema)}.{quote_identifier(table)}"
    sampled = sample_fraction is not None and sample_fraction < 1.0
    # Reservoir sampling rather than system sampling: the latter works in whole
    # blocks and silently returns 0 rows on small tables. Wrapped in a subquery
    # so the sample clause does not clash with GROUP BY below.
    source = (
        f"(SELECT * FROM {qualified} USING SAMPLE reservoir({sample_fraction * 100:.6g}%)) AS _sample"
        if sampled
        else qualified
    )
    scale = (1.0 / sample_fraction) if sampled else 1.0  # type: ignore[operator]

    observed_rows = con.execute(f"SELECT count(*) FROM {source}").fetchone()[0]
    rows = int(round(observed_rows * scale))

    if columns is None:
        column_rows = con.execute(
            "SELECT column_name FROM information_schema.columns "
            "WHERE table_schema = ? AND table_name = ? ORDER BY ordinal_position",
            [schema, table],
        ).fetchall()
        columns = [row[0] for row in column_rows]

    stats: list[ColumnStats] = []
    for column in columns:
        quoted_column = quote_identifier(column)
        ndv = con.execute(f"SELECT approx_count_distinct({quoted_column}) FROM {source}").fetchone()[0]
        top_values: list[tuple[str, int]] = []
        if top_k > 0 and ndv is not None and 0 < ndv <= heavy_hitter_ndv_limit:
            value_rows = con.execute(
                f"SELECT {quoted_column}, count(*) c FROM {source} "
                f"GROUP BY {quoted_column} ORDER BY c DESC LIMIT {int(top_k)}"
            ).fetchall()
            top_values = [
                (str(value), int(round(frequency * scale))) for value, frequency in value_rows if value is not None
            ]
        stats.append(
            ColumnStats(
                name=column,
                ndv=int(ndv) if ndv is not None else None,
                top_values=tuple(top_values),
            )
        )
    return TableStats(
        name=table_name,
        rows=rows,
        columns=tuple(stats),
        sample_fraction=sample_fraction if sampled else None,
    )


def refresh_snapshot_stats(
    con: Any,
    snapshot: WorldSnapshot,
    table_name: str,
    *,
    columns: Iterable[str] | None = None,
    sample_fraction: float | None = None,
    top_k: int = 3,
    heavy_hitter_ndv_limit: int = 1000,
) -> WorldSnapshot:
    """Return a new snapshot with refreshed statistics for ``table_name``.

    Only the requested columns are re-measured (all of them when ``columns`` is
    None); the other columns, tables, topology and loads are carried over.
    """
    table = snapshot.table(table_name)
    requested = list(columns) if columns is not None else None
    if requested is not None:
        known = {column.name for column in table.columns}
        missing = [name for name in requested if name not in known]
        if missing:
            raise KeyError(f"unknown columns in {table_name}: {missing}")
    fresh = measure_table_stats(
        con,
        table_name,
        columns=requested,
        sample_fraction=sample_fraction,
        top_k=top_k,
        heavy_hitter_ndv_limit=heavy_hitter_ndv_limit,
    )
    if requested is None:
        merged_columns = fresh.columns
    else:
        refreshed = {column.name: column for column in fresh.columns}
        merged_columns = tuple(refreshed.get(column.name, column) for column in table.columns)
    merged = TableStats(
        name=table.name,
        rows=fresh.rows,
        bytes=table.bytes,
        columns=merged_columns,
        shards=table.shards,
        sample_fraction=fresh.sample_fraction,
    )
    tables = tuple(merged if item.name == table_name else item for item in snapshot.tables)
    return WorldSnapshot(
        snapshot_id=uuid.uuid4().hex[:12],
        taken_at=datetime.now(timezone.utc).isoformat(),
        topology=snapshot.topology,
        tables=tables,
        loads=snapshot.loads,
    )
