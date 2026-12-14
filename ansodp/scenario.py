"""Skewed join scenario: deterministic broadcast rule versus forced shuffle.

Builds a small cluster of virtual nodes over a skewed facts table and a tiny
dimension table, runs the same query under two exchange policies, and reports
what the run actually cost (wall time, exchange bytes, tasks). This is the
first baseline comparison for the adaptivity work; the numbers are measured on
one machine, so only relative differences are meaningful.
"""

from __future__ import annotations

import argparse
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from statistics import median
from typing import Any

from .executor import Executor
from .planner import SqlPlanner
from .subset import StepKind

EXCHANGE_KINDS = {StepKind.REPLICATE, StepKind.SHUFFLE, StepKind.GATHER}


@dataclass(frozen=True, slots=True)
class ScenarioResult:
    strategy: str
    rows: int
    wall_ms: float
    tasks: int
    exchange_tasks: int
    bytes_moved: int


def _connect() -> Any:
    import duckdb

    return duckdb.connect()


def _write(con: Any, query: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    con.execute(f"COPY ({query}) TO '{path.as_posix()}' (FORMAT PARQUET)")


def run_scenario(
    root: str | Path,
    *,
    rows: int = 100_000,
    parts: int = 4,
    strategy: str = "rule",
    nodes: tuple[str, ...] = ("n0", "n1", "n2"),
    hot_fraction: float = 0.5,
    concentrated: bool = False,
    parallel: bool = False,
    trace_out: str | Path | None = None,
) -> ScenarioResult:
    """Run the skewed join once: ``rule``, ``shuffle``, ``salted`` or ``adaptive``."""
    if strategy not in ("rule", "shuffle", "salted", "adaptive"):
        raise ValueError("strategy must be 'rule', 'shuffle', 'salted' or 'adaptive'")
    if rows < 2 or parts < 1:
        raise ValueError("rows must be >= 2 and parts >= 1")
    root = Path(root)
    if root.exists():
        shutil.rmtree(root)
    con = _connect()
    try:
        executor = Executor(root, nodes=nodes, max_workers=len(nodes) if parallel else 1)
        try:
            tables: dict[str, list[str]] = {"facts": [], "dim": []}
            hot_rows = int(rows * hot_fraction)
            for part in range(parts):
                node = nodes[part % len(nodes)]
                path = executor.node_dir(node) / f"facts-{part}.parquet"
                if concentrated and parts > 1:
                    if part == 0:
                        query = f"SELECT range AS i, 0 AS k FROM range({hot_rows})"
                    else:
                        cold_parts = parts - 1
                        query = (
                            f"SELECT range AS i, 1 + range % 49 AS k FROM range({hot_rows}, {rows}) "
                            f"WHERE (range - {hot_rows}) % {cold_parts} = {part - 1}"
                        )
                else:
                    query = (
                        "SELECT range AS i, "
                        f"CASE WHEN range < {hot_rows} THEN 0 ELSE 1 + range % 49 END AS k "
                        f"FROM range({rows}) WHERE range % {parts} = {part}"
                    )
                _write(con, query, path)
                subset = executor.register("facts", node, [path], subset_id=f"facts-{part}")
                tables["facts"].append(subset.id)

            dim_path = executor.node_dir(nodes[-1]) / "dim.parquet"
            _write(con, "SELECT range AS k, range % 7 AS v FROM range(50)", dim_path)
            dim = executor.register("dim", nodes[-1], [dim_path], subset_id="dim")
            tables["dim"].append(dim.id)

            if strategy == "rule":
                planner = SqlPlanner(executor, tables, broadcast_max_rows=10_000_000, partitions=len(nodes))
            elif strategy == "shuffle":
                planner = SqlPlanner(executor, tables, broadcast_max_rows=0, partitions=len(nodes))
            elif strategy == "salted":
                planner = SqlPlanner(
                    executor,
                    tables,
                    broadcast_max_rows=10_000_000,
                    partitions=len(nodes),
                    salt_factor=4,
                    measure_skew=True,
                    salt_min_gain=0.0,
                )
            else:
                planner = SqlPlanner(
                    executor,
                    tables,
                    broadcast_max_rows=10_000_000,
                    partitions=len(nodes),
                    salt_factor=4,
                    measure_skew=True,
                )
            started = time.perf_counter()
            result = planner.run("SELECT f.i, d.v FROM facts f JOIN dim d ON f.k = d.k")
            wall_ms = (time.perf_counter() - started) * 1000.0

            exchange_tasks = [task for task in result.tasks if task.kind in EXCHANGE_KINDS]
            if trace_out is not None:
                target = Path(trace_out)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(executor.trace_path, target)
            return ScenarioResult(
                strategy=strategy,
                rows=result.rows,
                wall_ms=wall_ms,
                tasks=len(result.tasks),
                exchange_tasks=len(exchange_tasks),
                bytes_moved=sum(task.bytes_out or 0 for task in exchange_tasks),
            )
        finally:
            executor.close()
    finally:
        con.close()


def benchmark(
    root: str | Path,
    *,
    rows: int = 100_000,
    parts: int = 4,
    strategy: str = "rule",
    runs: int = 3,
    warmup: int = 1,
    concentrated: bool = False,
    hot_fraction: float = 0.5,
    parallel: bool = False,
) -> ScenarioResult:
    """Warm up, then report the median wall time of ``runs`` executions."""
    if runs < 1:
        raise ValueError("runs must be >= 1")
    if warmup < 0:
        raise ValueError("warmup must be >= 0")
    samples: list[ScenarioResult] = []
    for index in range(warmup + runs):
        result = run_scenario(
            root,
            rows=rows,
            parts=parts,
            strategy=strategy,
            concentrated=concentrated,
            hot_fraction=hot_fraction,
            parallel=parallel,
        )
        if index >= warmup:
            samples.append(result)
    last = samples[-1]
    return ScenarioResult(
        strategy=last.strategy,
        rows=last.rows,
        wall_ms=median(sample.wall_ms for sample in samples),
        tasks=last.tasks,
        exchange_tasks=last.exchange_tasks,
        bytes_moved=last.bytes_moved,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Skewed join: rule / shuffle / salted / adaptive")
    parser.add_argument("--root", default="data/scenario", help="working directory for all runs")
    parser.add_argument("--rows", type=int, default=100_000)
    parser.add_argument("--parts", type=int, default=4)
    parser.add_argument("--runs", type=int, default=3, help="measured runs per strategy")
    parser.add_argument("--warmup", type=int, default=1, help="discarded warmup runs per strategy")
    parser.add_argument("--concentrated", action="store_true", help="put all hot rows on one node")
    parser.add_argument("--hot-fraction", type=float, default=0.5)
    parser.add_argument("--parallel", action="store_true", help="execute independent tasks in threads")
    args = parser.parse_args(argv)

    base = Path(args.root)
    results = [
        benchmark(
            base / strategy,
            rows=args.rows,
            parts=args.parts,
            strategy=strategy,
            runs=args.runs,
            warmup=args.warmup,
            concentrated=args.concentrated,
            hot_fraction=args.hot_fraction,
            parallel=args.parallel,
        )
        for strategy in ("rule", "shuffle", "salted", "adaptive")
    ]
    print(f"{'strategy':<10}{'rows':>8}{'wall_ms':>10}{'tasks':>7}{'exch':>6}{'bytes_moved':>14}")
    for result in results:
        print(
            f"{result.strategy:<10}{result.rows:>8}{result.wall_ms:>10.1f}{result.tasks:>7}"
            f"{result.exchange_tasks:>6}{result.bytes_moved:>14}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
