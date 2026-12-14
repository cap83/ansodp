"""10-node virtual cluster with heterogeneous emulated network links.

Execution is real: local DuckDB reads/writes real parquet files for every task.
Only the network is a parameter (ADR-007): for each exchange task the actual
bytes and source/target nodes are fed to :mod:`ansodp.netmodel`.  The result is
reported as ``real wall + estimated network time`` for several link profiles,
including a deliberately heterogeneous 10-node cluster.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

from .executor import Executor
from .netmodel import Link, NetworkModel
from .planner import SqlPlanner
from .subset import StepKind

PROFILE_GROUPS: tuple[tuple[str, float, float, float, float, float, float], ...] = (
    # label, bandwidth_gbps, rtt_ms, compute_speed, cpu_util, disk_util, net_util
    ("fast", 10.0, 0.2, 1.0, 0.10, 0.10, 0.05),
    ("medium", 1.0, 1.0, 0.8, 0.35, 0.25, 0.20),
    ("slow", 0.1, 10.0, 0.5, 0.65, 0.55, 0.50),
    ("very_slow", 0.01, 50.0, 0.3, 0.85, 0.75, 0.70),
)


@dataclass(frozen=True, slots=True)
class NodeProfile:
    name: str
    group: str
    bandwidth_gbps: float
    rtt_ms: float
    compute_speed: float
    cpu_util: float
    disk_util: float
    net_util: float


def node_profiles(nodes: Sequence[str]) -> list[NodeProfile]:
    """Assign 10 nodes to fast/medium/slow/very-slow groups (4/4/1/1)."""
    profiles: list[NodeProfile] = []
    for index, node in enumerate(nodes):
        if index < 4:
            group = PROFILE_GROUPS[0]
        elif index < 8:
            group = PROFILE_GROUPS[1]
        elif index < 9:
            group = PROFILE_GROUPS[2]
        else:
            group = PROFILE_GROUPS[3]
        label, bw, rtt, speed, cpu, disk, net = group
        profiles.append(NodeProfile(node, label, bw, rtt, speed, cpu, disk, net))
    return profiles


def link_for(a: NodeProfile, b: NodeProfile) -> Link:
    return Link(min(a.bandwidth_gbps, b.bandwidth_gbps), max(a.rtt_ms, b.rtt_ms))


def build_network(nodes: Sequence[str], profile: str = "mixed") -> NetworkModel:
    """Build a NetworkModel for a named emulated profile.

    ``mixed`` uses per-node groups from :func:`node_profiles`; ``fast`` gives
    every link 10 Gbps; ``wan`` gives every link 100 Mbps / 10 ms.
    """
    profiles = node_profiles(nodes)
    by_name = {item.name: item for item in profiles}
    if profile == "fast":
        return NetworkModel(default=Link(10.0, 0.2))
    if profile == "wan":
        return NetworkModel(default=Link(0.1, 10.0))
    if profile != "mixed":
        raise ValueError(f"unknown network profile {profile!r}")
    model = NetworkModel(default=Link(10.0, 0.2))
    for a in profiles:
        for b in profiles:
            if a.name == b.name:
                continue
            if a.group != "fast" or b.group != "fast":
                model.set_link(a.name, b.name, link_for(a, b))
    return model


def _write(con: Any, query: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    con.execute(f"COPY ({query}) TO '{path.as_posix()}' (FORMAT PARQUET)")


def generate_data(
    root: Path,
    nodes: Sequence[str],
    *,
    facts_rows: int = 100_000,
    dim_rows: int = 50_000,
    hot_fraction: float = 0.9,
) -> dict[str, Any]:
    """Create facts (one parquet per node) and a larger dim table."""
    import duckdb

    root.mkdir(parents=True, exist_ok=True)
    executor = Executor(root, nodes=nodes, max_workers=1)
    try:
        con = duckdb.connect()
        hot_rows = int(facts_rows * hot_fraction)
        facts_paths: dict[str, Path] = {}
        try:
            for index, node in enumerate(nodes):
                path = executor.node_dir(node) / f"facts-{index}.parquet"
                query = (
                    "SELECT range AS i, "
                    f"CASE WHEN range < {hot_rows} THEN 0 ELSE range % {dim_rows} END AS k "
                    f"FROM range({facts_rows}) WHERE range % {len(nodes)} = {index}"
                )
                _write(con, query, path)
                executor.register("facts", node, [path], subset_id=f"facts-{index}")
                facts_paths[node] = path
            dim_path = executor.node_dir(nodes[0]) / "dim.parquet"
            _write(con, f"SELECT range AS k, range % 7 AS v FROM range({dim_rows})", dim_path)
        finally:
            con.close()
        return {"root": root, "facts_paths": facts_paths, "dim_path": dim_path}
    finally:
        executor.close()


def _network_estimate(executor: Executor, tasks: Iterable[Any], network: NetworkModel) -> dict[str, Any]:
    total_ms = 0.0
    by_kind: dict[str, float] = {}
    moved_bytes = 0
    for task in tasks:
        kind = task.kind
        if kind == StepKind.REPLICATE:
            subset = executor.subset(task.inputs[0])
            source, target = subset.node, task.node
            nbytes = int(task.bytes_out or subset.bytes or 0)
            if source == target:
                continue
            ms = network.transfer_ms(nbytes, source, target)
        elif kind == StepKind.SHUFFLE:
            subset = executor.subset(task.inputs[0])
            source, target = subset.node, task.node
            nbytes = int(task.bytes_out or 0)
            if source == target:
                continue
            ms = network.transfer_ms(nbytes, source, target)
        elif kind == StepKind.GATHER:
            target = task.node
            ms = 0.0
            nbytes = 0
            for subset_id in task.inputs:
                subset = executor.subset(subset_id)
                if subset.node == target:
                    continue
                size = int(subset.bytes or 0)
                nbytes += size
                ms += network.transfer_ms(size, subset.node, target)
            if nbytes == 0:
                continue
        else:
            continue
        total_ms += ms
        moved_bytes += nbytes
        by_kind[str(kind.value)] = by_kind.get(str(kind.value), 0.0) + ms
    return {"network_ms": total_ms, "network_bytes": moved_bytes, "network_by_kind": by_kind}


def run_strategy(
    data: dict[str, Any],
    nodes: Sequence[str],
    *,
    strategy: str = "broadcast",
    facts_rows: int | None = None,
    dim_rows: int | None = None,
    work: Path | None = None,
    profiles: Sequence[str] = ("fast", "mixed", "wan"),
) -> dict[str, Any]:
    """Execute one real plan and estimate its network cost for each link profile."""
    provided_root = Path(data["root"])
    work = work or provided_root / "runs"
    run_root = work / strategy
    executor = Executor(run_root, nodes=nodes, max_workers=len(nodes))
    try:
        facts_paths: dict[str, Path] = data["facts_paths"]
        facts_ids = []
        for index, node in enumerate(nodes):
            subset = executor.register(
                "facts", node, [facts_paths[node]], subset_id=f"facts-{index}"
            )
            facts_ids.append(subset.id)
        dim_id = executor.register(
            "dim", nodes[0], [data["dim_path"]], subset_id="dim-0"
        ).id
        tables = {"facts": facts_ids, "dim": [dim_id]}
        if strategy == "broadcast":
            planner = SqlPlanner(
                executor, tables, coordinator=nodes[0], partitions=len(nodes),
                broadcast_max_rows=10_000_000,
            )
        elif strategy == "shuffle":
            planner = SqlPlanner(
                executor, tables, coordinator=nodes[0], partitions=len(nodes),
                broadcast_max_rows=0,
            )
        else:
            raise ValueError(f"unknown strategy {strategy!r}")
        query = "SELECT count(*) AS n FROM facts f JOIN dim d ON f.k = d.k"
        started = time.perf_counter()
        result = planner.run(query)
        wall_ms = (time.perf_counter() - started) * 1000.0
        network: dict[str, Any] = {}
        for profile in profiles:
            model = build_network(nodes, profile)
            network[profile] = _network_estimate(executor, result.tasks, model)
        return {
            "strategy": strategy,
            "wall_ms": wall_ms,
            "rows": result.rows,
            "tasks": len(result.tasks),
            "task_kinds": sorted({task.kind.value for task in result.tasks if task.kind}),
            "network": network,
            "node_profiles": [asdict(item) for item in node_profiles(nodes)],
        }
    finally:
        executor.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="10-node heterogeneous-network emulation")
    parser.add_argument("--nodes", type=int, default=10)
    parser.add_argument("--facts-rows", type=int, default=100_000)
    parser.add_argument("--dim-rows", type=int, default=50_000)
    parser.add_argument("--hot-fraction", type=float, default=0.9)
    parser.add_argument("--strategies", default="broadcast,shuffle")
    parser.add_argument("--work", default="data/net_experiment")
    parser.add_argument("--profiles", default="fast,mixed,wan")
    args = parser.parse_args(argv)
    nodes = tuple(f"n{i}" for i in range(args.nodes))
    work = Path(args.work)
    data = generate_data(
        work / "data", nodes, facts_rows=args.facts_rows, dim_rows=args.dim_rows,
        hot_fraction=args.hot_fraction,
    )
    profiles = [item.strip() for item in args.profiles.split(",") if item.strip()]
    results = []
    for strategy in [item.strip() for item in args.strategies.split(",") if item.strip()]:
        result = run_strategy(
            data, nodes, strategy=strategy, work=work / "runs", profiles=profiles
        )
        results.append(result)
        print(json.dumps(result, ensure_ascii=False, default=str), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
