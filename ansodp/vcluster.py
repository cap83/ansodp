"""Virtual cluster: N mdtpdb processes on one machine, one directory each.

The point (ADR-006): the cluster topology is emulated, execution is not. Every
node runs a real server on real parquet files, and inter-node traffic is a real
Arrow Flight call over loopback. Only the *link* between nodes is a parameter —
see :mod:`ansodp.netmodel`.

A node directory is self-contained::

    <root>/nodes/n0/
        config/server.yaml          # generated, ports and paths rewritten
        config/catalog_template.duckdb
        data/                       # catalog + parquet folders
        data/sessions/
"""

from __future__ import annotations

import argparse
import os
import shutil
import socket
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

DEFAULT_PYTHON = r"C:\code\mdtpdb\.venv\Scripts\python.exe"
DEFAULT_MDTPDB_DIR = r"C:\code\mdtpdb"

#: Ports inside a node must not collide; bases are spaced far apart on purpose.
PG_BASE = 55432
FLIGHT_BASE = 58815
METRICS_BASE = 19090


@dataclass(frozen=True)
class NodeSpec:
    name: str
    index: int
    root: Path
    pg_port: int
    flight_port: int
    metrics_port: int

    @property
    def config_path(self) -> Path:
        return self.root / "config" / "server.yaml"

    @property
    def data_dir(self) -> Path:
        return self.root / "data"

    @property
    def pg_dsn(self) -> str:
        return f"postgresql://127.0.0.1:{self.pg_port}/main"

    @property
    def flight_uri(self) -> str:
        return f"grpc://127.0.0.1:{self.flight_port}"


def port_is_free(port: int, host: str = "127.0.0.1") -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind((host, port))
        except OSError:
            return False
    return True


def set_yaml_scalars(text: str, updates: dict[tuple[str, ...], object]) -> str:
    """Rewrite scalar values in a YAML file by dotted key path, keeping comments.

    Works on the flat two-level subset mdtpdb's config uses. Raises if a key is
    missing, because a silently ignored override is worse than a loud failure.
    """
    lines = text.splitlines(keepends=True)
    stack: list[tuple[int, str]] = []
    found: set[tuple[str, ...]] = set()

    for index, line in enumerate(lines):
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or ":" not in stripped:
            continue
        indent = len(line) - len(line.lstrip(" "))
        key = stripped.split(":", 1)[0].strip()
        while stack and stack[-1][0] >= indent:
            stack.pop()
        full = tuple(name for _, name in stack) + (key,)
        if full in updates:
            lines[index] = f"{line[:indent]}{key}: {updates[full]}\n"
            found.add(full)
        rest = stripped.split(":", 1)[1].strip()
        if rest == "":
            stack.append((indent, key))

    missing = set(updates) - found
    if missing:
        raise KeyError(f"config keys not found in template: {sorted('.'.join(k) for k in missing)}")
    return "".join(lines)


class VirtualCluster:
    """Owns the node directories and the processes that run in them."""

    def __init__(
        self,
        root: str | Path,
        *,
        nodes: int = 5,
        mdtpdb_dir: str | Path = DEFAULT_MDTPDB_DIR,
        python_exe: str | Path = DEFAULT_PYTHON,
        host: str = "127.0.0.1",
        memory_per_session_mb: int = 1024,
        threads_per_session: int = 2,
        compaction: bool = False,
    ) -> None:
        if nodes < 1:
            raise ValueError("nodes must be >= 1")
        self.root = Path(root)
        self.nodes_count = nodes
        self.mdtpdb_dir = Path(mdtpdb_dir)
        self.python_exe = Path(python_exe)
        self.host = host
        self.memory_per_session_mb = memory_per_session_mb
        self.threads_per_session = threads_per_session
        self.compaction = compaction

    # -- layout ---------------------------------------------------------- #

    def specs(self) -> list[NodeSpec]:
        specs = []
        for index in range(self.nodes_count):
            specs.append(
                NodeSpec(
                    name=f"n{index}",
                    index=index,
                    root=self.root / "nodes" / f"n{index}",
                    pg_port=PG_BASE + index,
                    flight_port=FLIGHT_BASE + index,
                    metrics_port=METRICS_BASE + index,
                )
            )
        return specs

    def check_ports(self) -> list[str]:
        """Return a list of busy ports, empty when the cluster can start."""
        busy = []
        for spec in self.specs():
            for port in (spec.pg_port, spec.flight_port, spec.metrics_port):
                if not port_is_free(port, self.host):
                    busy.append(f"{spec.name}:{port}")
        return busy

    # -- materialisation -------------------------------------------------- #

    def materialize(self, *, force: bool = False) -> list[NodeSpec]:
        template_config = self.mdtpdb_dir / "config" / "server.yaml"
        template_catalog = self.mdtpdb_dir / "config" / "catalog_template.duckdb"
        if not template_config.exists():
            raise FileNotFoundError(f"mdtpdb config template not found: {template_config}")
        base_text = template_config.read_text(encoding="utf-8")

        for spec in self.specs():
            (spec.root / "config").mkdir(parents=True, exist_ok=True)
            (spec.data_dir / "sessions").mkdir(parents=True, exist_ok=True)

            if template_catalog.exists():
                shutil.copy2(template_catalog, spec.root / "config" / "catalog_template.duckdb")

            config = set_yaml_scalars(
                base_text,
                {
                    ("metadata_db",): "data/system.db",
                    ("metadata_template",): "config/catalog_template.duckdb",
                    ("default_db_path",): "data/main",
                    ("sessions", "storage_dir"): "data/sessions",
                    ("sessions", "memory_per_session_mb"): self.memory_per_session_mb,
                    ("sessions", "threads_per_session"): self.threads_per_session,
                    ("compaction", "enabled"): "true" if self.compaction else "false",
                    ("metrics", "enabled"): "true",
                    ("metrics", "host"): self.host,
                    ("metrics", "port"): spec.metrics_port,
                    ("host",): self.host,
                    ("pg_port",): spec.pg_port,
                    ("flight_port",): spec.flight_port,
                },
            )
            if force or not spec.config_path.exists():
                spec.config_path.write_text(f"# generated by ansodp.vcluster for {spec.name}\n{config}", encoding="utf-8")
        return self.specs()

    # -- processes -------------------------------------------------------- #

    def start(self, extra_args: Iterable[str] = ()) -> list[subprocess.Popen]:
        env = os.environ.copy()
        src = self.mdtpdb_dir / "src"
        if src.exists():
            env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(src), env.get("PYTHONPATH")]))

        creationflags = 0
        if sys.platform == "win32":
            creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0) | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)

        processes = []
        for spec in self.specs():
            if not spec.config_path.exists():
                raise FileNotFoundError(f"{spec.name}: run materialize() first ({spec.config_path})")
            processes.append(
                subprocess.Popen(
                    [str(self.python_exe), "-m", "mdtpdb.server", "--config", str(spec.config_path), *extra_args],
                    cwd=str(spec.root),
                    env=env,
                    creationflags=creationflags,
                )
            )
        return processes

    @staticmethod
    def stop(processes: Iterable[subprocess.Popen], timeout: float = 15.0) -> None:
        for process in processes:
            if process.poll() is None:
                process.terminate()
        for process in processes:
            try:
                process.wait(timeout=timeout)
            except subprocess.TimeoutExpired:  # pragma: no cover - depends on the server
                process.kill()

    # -- reporting -------------------------------------------------------- #

    def describe(self) -> str:
        header = f"{'node':<5}{'pg':<8}{'flight':<9}{'metrics':<9}root"
        rows = [header, "-" * len(header)]
        for spec in self.specs():
            rows.append(f"{spec.name:<5}{spec.pg_port:<8}{spec.flight_port:<9}{spec.metrics_port:<9}{spec.root}")
        return "\n".join(rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Manage a virtual mdtpdb cluster")
    parser.add_argument("--root", default=str(Path.cwd()), help="project root (nodes/ is created inside)")
    parser.add_argument("--nodes", type=int, default=5)
    parser.add_argument("--mdtpdb-dir", default=DEFAULT_MDTPDB_DIR)
    parser.add_argument("--python", default=DEFAULT_PYTHON)
    parser.add_argument("--materialize", action="store_true", help="create node directories and configs")
    parser.add_argument("--force", action="store_true", help="rewrite existing configs")
    parser.add_argument("--start", action="store_true", help="start all nodes (blocking until Ctrl+C)")
    args = parser.parse_args(argv)

    cluster = VirtualCluster(args.root, nodes=args.nodes, mdtpdb_dir=args.mdtpdb_dir, python_exe=args.python)
    if args.materialize:
        cluster.materialize(force=args.force)
    print(cluster.describe())

    busy = cluster.check_ports()
    if busy:
        print(f"\nbusy ports: {', '.join(busy)}")

    if args.start:
        processes = cluster.start()
        print(f"\nstarted {len(processes)} nodes; Ctrl+C to stop")
        try:
            for process in processes:
                process.wait()
        except KeyboardInterrupt:
            pass
        finally:
            cluster.stop(processes)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
