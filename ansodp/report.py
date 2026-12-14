"""Baseline q-error report over a telemetry log.

This is the number a learned corrector has to beat (ADR-002, ADR-010): the
classical estimate as it is. Run it before training anything, so "did learning
help?" compares against a recorded figure rather than a memory.

Usage::

    python -m ansodp.report --log data/demo.jsonl
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

from .metrics import q_error_summary, summarize
from .telemetry import FragmentRecord, TelemetryLog


def per_template(records: list[FragmentRecord]) -> dict[str, list[tuple[float, float]]]:
    grouped: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for record in records:
        if record.is_usable:
            grouped[record.template_id].append((record.est_rows, record.act_rows))  # type: ignore[arg-type]
    return dict(grouped)


def format_report(records: list[FragmentRecord], *, top: int | None = None) -> str:
    grouped = per_template(records)
    if not grouped:
        return "no usable (estimate, actual) pairs in the log"

    lines: list[str] = []
    lines.append(f"{'template':<20}{'n':>7}{'median':>10}{'p90':>10}{'p99':>10}")
    lines.append("-" * 57)

    rows = sorted(grouped.items(), key=lambda item: -q_error_summary(item[1]).get("p90", 0.0))
    if top:
        rows = rows[:top]
    for name, pairs in rows:
        summary = q_error_summary(pairs)
        lines.append(
            f"{name:<20}{int(summary['n']):>7}{summary['median']:>10.2f}{summary['p90']:>10.2f}{summary['p99']:>10.2f}"
        )

    all_pairs = [pair for pairs in grouped.values() for pair in pairs]
    overall = q_error_summary(all_pairs)
    lines.append("-" * 57)
    lines.append(
        f"{'ALL':<20}{int(overall['n']):>7}{overall['median']:>10.2f}{overall['p90']:>10.2f}{overall['p99']:>10.2f}"
    )

    latencies = [r.latency_ms for r in records if r.latency_ms is not None]
    if latencies:
        latency_summary = summarize(latencies)
        lines.append(
            f"\noperator latency, ms: median {latency_summary['median']:.2f}  p90 {latency_summary['p90']:.2f}"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Baseline q-error report")
    parser.add_argument("--log", required=True, help="telemetry JSONL path")
    parser.add_argument("--top", type=int, default=None, help="show only the N worst templates")
    args = parser.parse_args(argv)

    path = Path(args.log)
    if not path.exists():
        parser.error(f"no such log: {path}")
    print(format_report(list(TelemetryLog(path).read()), top=args.top))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
