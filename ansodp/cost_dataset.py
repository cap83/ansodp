"""Collect task-level traces from scenario runs for the learned cost model (C2).

Each line of the output JSONL is one task with its scenario configuration and
the measured run wall time. Configuration parameters are included so evaluation
can hold out whole configurations, not just random rows.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Iterable

from .scenario import run_scenario

STRATEGIES = ("rule", "shuffle", "salted", "adaptive")


def _parse_csv(text: str, cast: Any) -> tuple[Any, ...]:
    return tuple(cast(part.strip()) for part in text.split(",") if part.strip())


def collect_dataset(
    out: str | Path,
    *,
    root: str | Path = "data/cost_runs",
    rows_values: Iterable[int] = (20_000, 40_000),
    parts_values: Iterable[int] = (3, 4),
    hot_values: Iterable[float] = (0.3, 0.6),
    concentrated_values: Iterable[bool] = (False, True),
    strategies: Iterable[str] = STRATEGIES,
    repeats: int = 2,
    nodes: tuple[str, ...] = ("n0", "n1", "n2"),
    parallel: bool = True,
) -> dict[str, Any]:
    out_path = Path(out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    base = Path(root)
    tasks_written = 0
    runs = 0
    with out_path.open("w", encoding="utf-8", newline="\n") as handle:
        for rows in rows_values:
            for parts in parts_values:
                for hot in hot_values:
                    for concentrated in concentrated_values:
                        for repeat in range(repeats):
                            config_id = f"rows{rows}_p{parts}_hot{hot:g}_c{int(concentrated)}_r{repeat}"
                            for strategy in strategies:
                                trace_path = base / "traces" / f"{config_id}_{strategy}.jsonl"
                                result = run_scenario(
                                    base / "run",
                                    rows=rows,
                                    parts=parts,
                                    strategy=strategy,
                                    hot_fraction=hot,
                                    concentrated=concentrated,
                                    parallel=parallel,
                                    nodes=nodes,
                                    trace_out=trace_path,
                                )
                                runs += 1
                                with trace_path.open("r", encoding="utf-8") as trace:
                                    for line in trace:
                                        line = line.strip()
                                        if not line:
                                            continue
                                        task = json.loads(line)
                                        record = {
                                            "config_id": config_id,
                                            "rows": rows,
                                            "parts": parts,
                                            "hot_fraction": hot,
                                            "concentrated": concentrated,
                                            "strategy": strategy,
                                            "parallel": parallel,
                                            "nodes": len(nodes),
                                            "repeat": repeat,
                                            "run_wall_ms": result.wall_ms,
                                            "task": task,
                                        }
                                        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                                        tasks_written += 1
    return {"out": str(out_path), "runs": runs, "tasks": tasks_written}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Collect task traces for the cost model")
    parser.add_argument("--out", default="data/cost_tasks.jsonl")
    parser.add_argument("--root", default="data/cost_runs")
    parser.add_argument("--rows", default="20000,40000")
    parser.add_argument("--parts", default="3,4")
    parser.add_argument("--hot", default="0.3,0.6")
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--serial", action="store_true", help="disable the worker pool")
    args = parser.parse_args(argv)

    summary = collect_dataset(
        args.out,
        root=args.root,
        rows_values=_parse_csv(args.rows, int),
        parts_values=_parse_csv(args.parts, int),
        hot_values=_parse_csv(args.hot, float),
        repeats=args.repeats,
        parallel=not args.serial,
    )
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
