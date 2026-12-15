"""Collect single-node planner traces for a single-node C2 cost model.

Configurations vary data size, hot-key fraction and DuckDB thread count on one
virtual node. Each task trace becomes a JSONL record compatible with
``ansodp.train_cost``; the record also carries ``threads`` and ``workers`` so
the model can learn their effect (``nodes`` is always 1, no network).
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Sequence

from .executor import Executor
from .planner import SqlPlanner
from .single_node import QUERY, generate_data


def _task_dict(task: Any) -> dict[str, Any]:
    payload = asdict(task)
    payload["state"] = task.state.value
    payload["kind"] = task.kind.value if task.kind else None
    return payload


def collect_single_node_dataset(
    out: str | Path,
    *,
    work: str | Path = "data/single_node_dataset",
    facts_rows_values: Sequence[int] = (20_000, 100_000, 300_000),
    dim_rows_values: Sequence[int] = (5_000, 50_000),
    hot_values: Sequence[float] = (0.3, 0.9),
    threads_values: Sequence[int] = (1, 2),
    memory_values: Sequence[int | None] = (256, 1024),
    parts_values: Sequence[int] = (1, 4),
    repeats: int = 2,
    workers: int = 1,
) -> dict[str, Any]:
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    out_path = Path(out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    scenarios = 0
    runs = 0
    with out_path.open("w", encoding="utf-8", newline="\n") as handle:
        for scenario_index, (facts_rows, dim_rows, hot, threads, memory, parts) in enumerate(
            (f, d, h, t, m, p)
            for f in facts_rows_values
            for d in dim_rows_values
            for h in hot_values
            for t in threads_values
            for m in memory_values
            for p in parts_values
        ):
            data = generate_data(
                work / f"data-{scenario_index}",
                facts_rows=facts_rows,
                dim_rows=dim_rows,
                hot_fraction=hot,
                facts_parts=parts,
            )
            scenarios += 1
            for repeat in range(repeats):
                run_root = work / f"run-{scenario_index}-{repeat}"
                executor = Executor(
                    run_root,
                    nodes=("n0",),
                    max_workers=workers,
                    duckdb_threads=threads,
                    duckdb_memory_limit_mb=memory,
                )
                try:
                    facts_ids = [
                        executor.register(
                            "facts", "n0", [path], subset_id=f"facts-{index}"
                        ).id
                        for index, path in enumerate(data["facts_paths"])
                    ]
                    dim_id = executor.register("dim", "n0", [data["dim"]], subset_id="dim-0").id
                    planner = SqlPlanner(
                        executor,
                        {"facts": facts_ids, "dim": [dim_id]},
                        coordinator="n0",
                        partitions=1,
                        broadcast_max_rows=10_000_000,
                    )
                    started = time.perf_counter()
                    result = planner.run(QUERY)
                    wall_ms = (time.perf_counter() - started) * 1000.0
                    memory_label = str(memory) if memory is not None else "none"
                    config_id = (
                        f"single_f{facts_rows}_d{dim_rows}_h{hot}_t{threads}"
                        f"_m{memory_label}_b{parts}_r{repeat}"
                    )
                    for task in result.tasks:
                        blocks = sum(
                            executor.block_count(input_id) for input_id in task.inputs
                        ) or 1
                        record = {
                            "config_id": config_id,
                            "rows": facts_rows,
                            "parts": parts,
                            "hot_fraction": hot,
                            "concentrated": False,
                            "strategy": "single",
                            "parallel": workers > 1,
                            "nodes": 1,
                            "threads": threads,
                            "workers": workers,
                            "memory_mb": memory,
                            "blocks": blocks,
                            "repeat": repeat,
                            "run_wall_ms": wall_ms,
                            "task": _task_dict(task),
                        }
                        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                        written += 1
                finally:
                    executor.close()
                runs += 1
    return {
        "out": str(out_path),
        "scenarios": scenarios,
        "runs": runs,
        "tasks": written,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Collect single-node planner task traces")
    parser.add_argument("--out", default="data/single_node_tasks.jsonl")
    parser.add_argument("--work", default="data/single_node_dataset")
    parser.add_argument("--facts-rows", default="20000,100000,300000")
    parser.add_argument("--dim-rows", default="5000,50000")
    parser.add_argument("--hot", default="0.3,0.9")
    parser.add_argument("--threads", default="1,2")
    parser.add_argument("--memory", default="256,1024")
    parser.add_argument("--parts", default="1,4")
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args(argv)
    summary = collect_single_node_dataset(
        args.out,
        work=args.work,
        facts_rows_values=[int(value) for value in args.facts_rows.split(",")],
        dim_rows_values=[int(value) for value in args.dim_rows.split(",")],
        hot_values=[float(value) for value in args.hot.split(",")],
        threads_values=[int(value) for value in args.threads.split(",")],
        memory_values=[int(value) for value in args.memory.split(",")],
        parts_values=[int(value) for value in args.parts.split(",")],
        repeats=args.repeats,
        workers=args.workers,
    )
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
