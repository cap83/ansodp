"""Step-by-step executor over subsets on virtual nodes (ADR-014, ADR-019).

Each node is a directory; a subset's data lives in parquet files on its home
node, and replicas are copies on other nodes. Steps operate on subsets and
materialize their results as new subsets (ADR-015). Every task appends a record
to the trace — the observation the planner (and later the learned models) reads.

The module is deliberately small: it is the first executable skeleton, not a
production scheduler. DuckDB is the local execution engine; a real mdtpdb node
implements the same step contract later.
"""

from __future__ import annotations

import json
import shutil
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence, TypeVar

from .subset import Step, StepKind, Subset, Task, TaskState
from .world import ColumnStats, quote_identifier

_TOP_K = 3
_HEAVY_HITTER_NDV_LIMIT = 1000


class ExecutorError(RuntimeError):
    """A step cannot be executed in the current state."""


class NodeUnavailableError(ExecutorError):
    """The node is down or otherwise cannot accept/read work."""


class WorkInfeasibleError(ExecutorError):
    """No way to finish the query: some required data is lost on all live nodes."""


@dataclass(frozen=True, slots=True)
class Feasibility:
    """Can the remaining work be finished with the nodes that are still alive?"""

    feasible: bool
    missing: tuple[str, ...] = ()
    available: tuple[tuple[str, str], ...] = ()
    dead_nodes: tuple[str, ...] = ()
    reason: str | None = None

    def require(self) -> None:
        if not self.feasible:
            raise WorkInfeasibleError(self.reason or f"work is infeasible: missing {self.missing}")


def _sql_str(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def _paths_sql(paths: Iterable[Path]) -> str:
    return "[" + ", ".join(_sql_str(Path(path).as_posix()) for path in paths) + "]"


def _jsonable(value: Any) -> Any:
    if hasattr(value, "value"):
        return value.value
    if isinstance(value, dict):
        return {key: _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value


class Executor:
    """Owns the node directories, the subset registry and the task trace."""

    def __init__(
        self,
        root: str | Path,
        *,
        nodes: Sequence[str] = ("n0", "n1", "n2"),
        max_workers: int = 1,
        duckdb_threads: int | None = None,
        duckdb_memory_limit_mb: int | None = None,
    ) -> None:
        if not nodes:
            raise ValueError("need at least one node")
        if max_workers < 1:
            raise ValueError("max_workers must be >= 1")
        if duckdb_threads is not None and duckdb_threads < 1:
            raise ValueError("duckdb_threads must be >= 1")
        if duckdb_memory_limit_mb is not None and duckdb_memory_limit_mb < 1:
            raise ValueError("duckdb_memory_limit_mb must be >= 1")
        self.root = Path(root)
        self.nodes = tuple(nodes)
        self.max_workers = max_workers
        self.duckdb_threads = duckdb_threads
        self.duckdb_memory_limit_mb = duckdb_memory_limit_mb
        self._node_dirs = {name: self.root / "nodes" / name for name in self.nodes}
        for directory in self._node_dirs.values():
            directory.mkdir(parents=True, exist_ok=True)
        self._subsets: dict[str, Subset] = {}
        self._files: dict[tuple[str, str], tuple[Path, ...]] = {}
        self.tasks: list[Task] = []
        self.trace_path = self.root / "trace.jsonl"
        self._counter = 0
        self._dead: set[str] = set()
        self._lock = threading.RLock()
        self._local = threading.local()
        self._connections: list[Any] = []
        self._pool: ThreadPoolExecutor | None = None

    # -- infrastructure --------------------------------------------------- #

    def fail_node(self, node: str) -> None:
        """Mark a node as failed; later work that needs it records a failed task."""
        if node not in self._node_dirs:
            raise ExecutorError(f"unknown node '{node}'")
        with self._lock:
            self._dead.add(node)

    def restore_node(self, node: str) -> None:
        if node not in self._node_dirs:
            raise ExecutorError(f"unknown node '{node}'")
        with self._lock:
            self._dead.discard(node)

    def is_node_alive(self, node: str) -> bool:
        if node not in self._node_dirs:
            raise ExecutorError(f"unknown node '{node}'")
        with self._lock:
            return node not in self._dead

    def ensure_live(self, subset_id: str) -> Subset:
        """Return the subset, promoting a live replica if its home node is down.

        Promotion moves the home marker to a live replica; files already exist
        there, so subsequent steps can read the subset without copying data.
        Raises :class:`WorkInfeasibleError` when no live copy remains.
        """
        with self._lock:
            subset = self._get(subset_id)
            if subset.node not in self._dead:
                return subset
            live = [
                node
                for node in subset.replicas
                if node not in self._dead and (subset_id, node) in self._files
            ]
            if not live:
                raise WorkInfeasibleError(
                    f"subset '{subset_id}' has no live copy; dead nodes: "
                    f"{', '.join(sorted(self._dead)) or 'none'}"
                )
            new_node = live[0]
            remaining = tuple(node for node in subset.replicas if node != new_node)
            promoted = replace(subset, node=new_node, replicas=remaining)
            self._subsets[subset_id] = promoted
            return promoted

    @property
    def alive_nodes(self) -> tuple[str, ...]:
        return tuple(node for node in self.nodes if node not in self._dead)

    def node_dir(self, node: str) -> Path:
        if node not in self._node_dirs:
            raise ExecutorError(f"unknown node '{node}'")
        if node in self._dead:
            raise NodeUnavailableError(f"node '{node}' is down")
        return self._node_dirs[node]

    def _con(self) -> Any:
        connection = getattr(self._local, "connection", None)
        if connection is None:
            try:
                import duckdb
            except ImportError as exc:  # pragma: no cover - environment dependent
                raise RuntimeError("executor needs duckdb: pip install duckdb") from exc
            connection = duckdb.connect()
            if self.duckdb_threads is not None:
                connection.execute(f"SET threads = {int(self.duckdb_threads)}")
            if self.duckdb_memory_limit_mb is not None:
                connection.execute(
                    f"SET memory_limit = '{int(self.duckdb_memory_limit_mb)}MB'"
                )
            self._local.connection = connection
            with self._lock:
                self._connections.append(connection)
        return connection

    def close(self) -> None:
        with self._lock:
            pool = self._pool
            self._pool = None
            connections = list(self._connections)
            self._connections.clear()
        if pool is not None:
            pool.shutdown(wait=True)
        for connection in connections:
            connection.close()
        if hasattr(self._local, "connection"):
            del self._local.connection

    def _ensure_pool(self) -> ThreadPoolExecutor:
        with self._lock:
            if self._pool is None:
                self._pool = ThreadPoolExecutor(
                    max_workers=self.max_workers, thread_name_prefix="ansodp-task"
                )
            return self._pool

    def parallel_map(
        self,
        function: Callable[[Any], Any],
        items: Iterable[Any],
        workers: int | None = None,
    ) -> list[Any]:
        """Run independent tasks concurrently when ``max_workers > 1``.

        Uses a persistent worker pool so each worker reuses its DuckDB
        connection. Nested calls from inside a worker run sequentially, which
        avoids pool deadlocks. Results keep the order of ``items``.
        """
        values = list(items)
        if not values:
            return []
        limit = self.max_workers if workers is None else min(workers, self.max_workers)
        if limit <= 1 or len(values) == 1 or getattr(self._local, "in_pool", False):
            return [function(value) for value in values]
        pool = self._ensure_pool()

        def wrapped(value: Any) -> Any:
            self._local.in_pool = True
            try:
                return function(value)
            finally:
                self._local.in_pool = False

        return list(pool.map(wrapped, values))

    def _next_id(self, prefix: str) -> str:
        with self._lock:
            self._counter += 1
            counter = self._counter
        return f"{prefix}-{counter:04d}"

    def _get(self, subset_id: str) -> Subset:
        with self._lock:
            subset = self._subsets.get(subset_id)
        if subset is None:
            raise ExecutorError(f"unknown subset '{subset_id}'")
        return subset

    def _files_for(self, subset_id: str, node: str) -> tuple[Path, ...]:
        if node in self._dead:
            raise NodeUnavailableError(f"node '{node}' is down")
        with self._lock:
            files = self._files.get((subset_id, node))
        if files is None:
            raise ExecutorError(f"subset '{subset_id}' has no files on node '{node}'")
        return files

    def subset(self, subset_id: str) -> Subset:
        return self._get(subset_id)

    def block_count(self, subset_id: str, node: str | None = None) -> int:
        """Number of physical parquet blocks/files backing a subset on a node."""
        subset = self.ensure_live(subset_id)
        return len(self._files_for(subset_id, node or subset.node))

    def set_columns(self, subset_id: str, columns: Sequence[ColumnStats]) -> None:
        """Attach externally measured/loaded column statistics to a subset."""
        with self._lock:
            subset = self._get(subset_id)
            self._subsets[subset_id] = replace(subset, columns=tuple(columns))

    @property
    def subsets(self) -> dict[str, Subset]:
        return dict(self._subsets)

    def files(self, subset_id: str, node: str | None = None) -> tuple[Path, ...]:
        subset = self.ensure_live(subset_id)
        return self._files_for(subset_id, node or subset.node)

    def columns(self, subset_id: str) -> tuple[str, ...]:
        subset = self.ensure_live(subset_id)
        files = self._files_for(subset_id, subset.node)
        rows = self._con().execute(
            f"DESCRIBE SELECT * FROM read_parquet({_paths_sql(files)})"
        ).fetchall()
        return tuple(row[0] for row in rows)

    # -- registry --------------------------------------------------------- #

    def register(
        self,
        table: str,
        node: str,
        paths: Sequence[str | Path],
        *,
        subset_id: str | None = None,
        definition: str | None = None,
    ) -> Subset:
        """Register existing parquet files as a subset located on ``node``."""
        self.node_dir(node)
        files = tuple(Path(path) for path in paths)
        if not files:
            raise ValueError("a subset needs at least one file")
        for path in files:
            if not path.exists():
                raise FileNotFoundError(path)
        rows = int(self._con().execute(f"SELECT count(*) FROM read_parquet({_paths_sql(files)})").fetchone()[0])
        size = sum(path.stat().st_size for path in files)
        subset = Subset(
            id=subset_id or self._next_id(f"{table}-{node}"),
            table=table,
            node=node,
            definition=definition,
            rows=rows,
            bytes=size,
        )
        with self._lock:
            if subset.id in self._subsets:
                raise ExecutorError(f"subset '{subset.id}' already exists")
            self._subsets[subset.id] = subset
            self._files[(subset.id, node)] = files
        return subset

    # -- trace ------------------------------------------------------------ #

    def _record(self, task: Task) -> Task:
        payload = {key: _jsonable(value) for key, value in asdict(task).items()}
        with self._lock:
            self.tasks.append(task)
            self.trace_path.parent.mkdir(parents=True, exist_ok=True)
            with self.trace_path.open("a", encoding="utf-8", newline="\n") as handle:
                handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
        return task

    def _register_output(
        self,
        subset: Subset,
        path: Path,
        rows: int,
        size: int,
    ) -> Subset:
        stored = replace(subset, rows=rows, bytes=size)
        with self._lock:
            self._subsets[stored.id] = stored
            self._files[(stored.id, stored.node)] = (path,)
        return stored

    def _write(self, sql: str, path: Path) -> tuple[int, int]:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._con().execute(f"COPY ({sql}) TO {_sql_str(path.as_posix())} (FORMAT PARQUET)")
        rows = int(self._con().execute(f"SELECT count(*) FROM read_parquet({_sql_str(path.as_posix())})").fetchone()[0])
        return rows, path.stat().st_size

    def _make_task(
        self,
        step: Step,
        node: str,
        inputs: tuple[str, ...],
        outputs: tuple[str, ...],
        *,
        rows_in: int | None,
        rows_out: int | None,
        bytes_in: int | None,
        bytes_out: int | None,
        started: float,
        details: dict[str, Any] | None = None,
        state: TaskState = TaskState.DONE,
        error: str | None = None,
    ) -> Task:
        task = Task(
            id=self._next_id("task"),
            step_id=step.id,
            node=node,
            inputs=tuple(inputs),
            outputs=tuple(outputs),
            state=state,
            rows_in=rows_in,
            rows_out=rows_out,
            bytes_in=bytes_in,
            bytes_out=bytes_out,
            latency_ms=(time.perf_counter() - started) * 1000.0,
            kind=step.kind,
            details=details or {},
            error=error,
        )
        return self._record(task)

    @contextmanager
    def _fail_guard(
        self,
        step: Step,
        node: str,
        inputs: tuple[str, ...],
        *,
        rows_in: int | None = None,
        bytes_in: int | None = None,
    ):
        """Record a FAILED task when the work inside raises, then re-raise.

        The exception is what the caller reacts to: it may re-plan (another
        node, another replica) or call ``assess_feasibility`` and fail the query.
        """
        started = time.perf_counter()
        try:
            yield started
        except Exception as exc:  # noqa: BLE001 - every failure is recorded the same way
            self._make_task(
                step,
                node,
                inputs,
                (),
                rows_in=rows_in,
                rows_out=None,
                bytes_in=bytes_in,
                bytes_out=None,
                started=started,
                state=TaskState.FAILED,
                error=f"{type(exc).__name__}: {exc}",
            )
            raise

    def assess_feasibility(self, required_subset_ids: Iterable[str]) -> Feasibility:
        """Can every required subset still be read from at least one live node?"""
        available: list[tuple[str, str]] = []
        missing: list[str] = []
        for subset_id in required_subset_ids:
            subset = self._get(subset_id)
            live = [
                node
                for node in subset.locations()
                if node not in self._dead and (subset_id, node) in self._files
            ]
            if live:
                available.extend((subset_id, node) for node in live)
            else:
                missing.append(subset_id)
        reason = None
        if missing:
            reason = (
                f"no live copy of subset(s) {', '.join(missing)}; "
                f"dead nodes: {', '.join(sorted(self._dead)) or 'none'}"
            )
        return Feasibility(
            feasible=not missing,
            missing=tuple(missing),
            available=tuple(available),
            dead_nodes=tuple(sorted(self._dead)),
            reason=reason,
        )

    # -- steps ------------------------------------------------------------ #

    def filter(self, subset_id: str, predicate: str, *, output_id: str | None = None) -> Task:
        subset = self.ensure_live(subset_id)
        output = output_id or self._next_id(f"{subset.table}-filter")
        step = Step(self._next_id("step"), StepKind.FILTER, inputs=(subset_id,), node=subset.node, params=(("predicate", predicate),))
        with self._fail_guard(step, subset.node, (subset_id,), rows_in=subset.rows, bytes_in=subset.bytes) as started:
            files = self._files_for(subset_id, subset.node)
            path = self.node_dir(subset.node) / f"{output}.parquet"
            rows, size = self._write(f"SELECT * FROM read_parquet({_paths_sql(files)}) WHERE ({predicate})", path)
            definition = f"({subset.definition}) AND ({predicate})" if subset.definition else predicate
            self._register_output(
                Subset(id=output, table=subset.table, node=subset.node, definition=definition),
                path,
                rows,
                size,
            )
        return self._make_task(
            step,
            subset.node,
            (subset_id,),
            (output,),
            rows_in=subset.rows,
            rows_out=rows,
            bytes_in=subset.bytes,
            bytes_out=size,
            started=started,
        )

    def project(
        self,
        subset_id: str,
        columns: Sequence[str],
        *,
        aliases: Mapping[str, str] | None = None,
        output_id: str | None = None,
    ) -> Task:
        if not columns:
            raise ValueError("project needs at least one column")
        subset = self.ensure_live(subset_id)
        output = output_id or self._next_id(f"{subset.table}-project")
        aliases = aliases or {}
        parts: list[str] = []
        for column in columns:
            expression = quote_identifier(column)
            if aliases.get(column) is not None and aliases[column] != column:
                expression += f" AS {quote_identifier(aliases[column])}"
            parts.append(expression)
        column_sql = ", ".join(parts)
        step = Step(self._next_id("step"), StepKind.PROJECT, inputs=(subset_id,), node=subset.node, params=(("columns", ",".join(columns)),))
        with self._fail_guard(step, subset.node, (subset_id,), rows_in=subset.rows, bytes_in=subset.bytes) as started:
            files = self._files_for(subset_id, subset.node)
            path = self.node_dir(subset.node) / f"{output}.parquet"
            rows, size = self._write(f"SELECT {column_sql} FROM read_parquet({_paths_sql(files)})", path)
            self._register_output(
                Subset(id=output, table=subset.table, node=subset.node, definition=subset.definition),
                path,
                rows,
                size,
            )
        return self._make_task(
            step,
            subset.node,
            (subset_id,),
            (output,),
            rows_in=subset.rows,
            rows_out=rows,
            bytes_in=subset.bytes,
            bytes_out=size,
            started=started,
        )

    def aggregate(
        self,
        subset_id: str,
        group_by: Sequence[str] = (),
        select: Sequence[tuple[str, str]] = (),
        *,
        output_id: str | None = None,
    ) -> Task:
        """Aggregate over one subset; ``select`` is ``(sql_expression, output_name)`` pairs."""
        if not select:
            raise ValueError("aggregate needs at least one select expression")
        subset = self.ensure_live(subset_id)
        output = output_id or self._next_id(f"{subset.table}-agg")
        step = Step(
            self._next_id("step"),
            StepKind.AGGREGATE,
            inputs=(subset_id,),
            node=subset.node,
            params=(
                ("group_by", ",".join(group_by)),
                ("select", ";".join(f"{expression} AS {name}" for expression, name in select)),
            ),
        )
        with self._fail_guard(step, subset.node, (subset_id,), rows_in=subset.rows, bytes_in=subset.bytes) as started:
            files = self._files_for(subset_id, subset.node)
            select_sql = ", ".join(
                f"{expression} AS {quote_identifier(name)}" for expression, name in select
            )
            sql = f"SELECT {select_sql} FROM read_parquet({_paths_sql(files)})"
            if group_by:
                sql += " GROUP BY " + ", ".join(quote_identifier(column) for column in group_by)
            path = self.node_dir(subset.node) / f"{output}.parquet"
            rows, size = self._write(sql, path)
            definition = f"aggregate({subset_id}; group_by={','.join(group_by)})"
            self._register_output(
                Subset(id=output, table=subset.table, node=subset.node, definition=definition),
                path,
                rows,
                size,
            )
        return self._make_task(
            step,
            subset.node,
            (subset_id,),
            (output,),
            rows_in=subset.rows,
            rows_out=rows,
            bytes_in=subset.bytes,
            bytes_out=size,
            started=started,
        )

    def sort(
        self,
        subset_id: str,
        order_by: Sequence[tuple[str, bool]],
        *,
        output_id: str | None = None,
    ) -> Task:
        if not order_by:
            raise ValueError("sort needs at least one key")
        subset = self.ensure_live(subset_id)
        output = output_id or self._next_id(f"{subset.table}-sort")
        step = Step(
            self._next_id("step"),
            StepKind.SORT,
            inputs=(subset_id,),
            node=subset.node,
            params=(("order_by", ",".join(f"{name}:{'desc' if desc else 'asc'}" for name, desc in order_by)),),
        )
        with self._fail_guard(step, subset.node, (subset_id,), rows_in=subset.rows, bytes_in=subset.bytes) as started:
            files = self._files_for(subset_id, subset.node)
            order_sql = ", ".join(
                f"{quote_identifier(name)} {'DESC' if desc else 'ASC'}" for name, desc in order_by
            )
            path = self.node_dir(subset.node) / f"{output}.parquet"
            rows, size = self._write(
                f"SELECT * FROM read_parquet({_paths_sql(files)}) ORDER BY {order_sql}", path
            )
            self._register_output(
                Subset(id=output, table=subset.table, node=subset.node, definition=subset.definition),
                path,
                rows,
                size,
            )
        return self._make_task(
            step,
            subset.node,
            (subset_id,),
            (output,),
            rows_in=subset.rows,
            rows_out=rows,
            bytes_in=subset.bytes,
            bytes_out=size,
            started=started,
        )

    def limit(self, subset_id: str, n: int, *, output_id: str | None = None) -> Task:
        if n < 0:
            raise ValueError("limit must be >= 0")
        subset = self.ensure_live(subset_id)
        output = output_id or self._next_id(f"{subset.table}-limit")
        step = Step(
            self._next_id("step"),
            StepKind.LIMIT,
            inputs=(subset_id,),
            node=subset.node,
            params=(("limit", str(int(n))),),
        )
        with self._fail_guard(step, subset.node, (subset_id,), rows_in=subset.rows, bytes_in=subset.bytes) as started:
            files = self._files_for(subset_id, subset.node)
            path = self.node_dir(subset.node) / f"{output}.parquet"
            rows, size = self._write(
                f"SELECT * FROM read_parquet({_paths_sql(files)}) LIMIT {int(n)}", path
            )
            self._register_output(
                Subset(id=output, table=subset.table, node=subset.node, definition=subset.definition),
                path,
                rows,
                size,
            )
        return self._make_task(
            step,
            subset.node,
            (subset_id,),
            (output,),
            rows_in=subset.rows,
            rows_out=rows,
            bytes_in=subset.bytes,
            bytes_out=size,
            started=started,
        )

    def derive(
        self,
        subset_id: str,
        select: Sequence[str],
        *,
        output_id: str | None = None,
    ) -> Task:
        """Materialize arbitrary SQL select expressions over a subset.

        Used for computed columns such as a salt; expressions are trusted planner SQL.
        """
        if not select:
            raise ValueError("derive needs at least one select expression")
        subset = self.ensure_live(subset_id)
        output = output_id or self._next_id(f"{subset.table}-derive")
        step = Step(
            self._next_id("step"),
            StepKind.MAP,
            inputs=(subset_id,),
            node=subset.node,
            params=(("select", ";".join(select)),),
        )
        with self._fail_guard(step, subset.node, (subset_id,), rows_in=subset.rows, bytes_in=subset.bytes) as started:
            files = self._files_for(subset_id, subset.node)
            path = self.node_dir(subset.node) / f"{output}.parquet"
            rows, size = self._write(
                f"SELECT {', '.join(select)} FROM read_parquet({_paths_sql(files)})", path
            )
            self._register_output(
                Subset(id=output, table=subset.table, node=subset.node, definition=f"derive({subset_id})"),
                path,
                rows,
                size,
            )
        return self._make_task(
            step,
            subset.node,
            (subset_id,),
            (output,),
            rows_in=subset.rows,
            rows_out=rows,
            bytes_in=subset.bytes,
            bytes_out=size,
            started=started,
        )

    def shuffle(
        self,
        subset_id: str,
        keys: Sequence[str],
        partitions: int,
        *,
        nodes: Sequence[str] | None = None,
        prefix: str | None = None,
        by_hash: bool = True,
    ) -> list[Task]:
        if partitions < 1:
            raise ValueError("partitions must be >= 1")
        if not keys:
            raise ValueError("shuffle needs at least one key")
        if not by_hash and len(keys) != 1:
            raise ValueError("value shuffle needs exactly one integer key")
        subset = self.ensure_live(subset_id)
        target_nodes = tuple(nodes) if nodes else self.nodes
        if by_hash:
            key_parts = [f"CAST({quote_identifier(key)} AS VARCHAR)" for key in keys]
            hash_input = key_parts[0] if len(key_parts) == 1 else f"concat_ws('|', {', '.join(key_parts)})"
            hash_sql = f"hash({hash_input})"
        else:
            hash_sql = f"CAST({quote_identifier(keys[0])} AS BIGINT)"
        key_sql = ", ".join(quote_identifier(key) for key in keys)
        step = Step(
            self._next_id("step"),
            StepKind.SHUFFLE,
            inputs=(subset_id,),
            params=(("keys", ",".join(keys)), ("partitions", str(partitions))),
        )
        base = prefix or f"{subset.id}-shuffle"
        outputs = [self._next_id(base) for _ in range(partitions)]
        files = self._files_for(subset_id, subset.node)

        def run_bucket(bucket: int) -> Task:
            node = target_nodes[bucket % len(target_nodes)]
            output = outputs[bucket]
            with self._fail_guard(step, node, (subset_id,), rows_in=subset.rows, bytes_in=subset.bytes) as started:
                path = self.node_dir(node) / f"{output}.parquet"
                rows, size = self._write(
                    f"SELECT * FROM read_parquet({_paths_sql(files)}) WHERE ({hash_sql}) % {partitions} = {bucket}",
                    path,
                )
                definition = (
                    f"hash({','.join(keys)}) % {partitions} = {bucket}"
                    if by_hash
                    else f"{keys[0]} % {partitions} = {bucket}"
                )
                self._register_output(
                    Subset(id=output, table=subset.table, node=node, definition=definition),
                    path,
                    rows,
                    size,
                )
            return self._make_task(
                step,
                node,
                (subset_id,),
                (output,),
                rows_in=subset.rows,
                rows_out=rows,
                bytes_in=subset.bytes,
                bytes_out=size,
                started=started,
                details={"bucket": bucket, "partitions": partitions},
            )

        return self.parallel_map(run_bucket, range(partitions))

    def replicate(self, subset_id: str, target_node: str) -> Task:
        subset = self.ensure_live(subset_id)
        step = Step(self._next_id("step"), StepKind.REPLICATE, inputs=(subset_id,), node=target_node)
        with self._fail_guard(step, target_node, (subset_id,), rows_in=subset.rows, bytes_in=subset.bytes) as started:
            self.node_dir(target_node)
            with self._lock:
                current = self._get(subset_id)
                if target_node == current.node or target_node in current.replicas:
                    raise ExecutorError(f"subset '{subset_id}' is already available on '{target_node}'")
                source_files = self._files_for(subset_id, current.node)
                target_dir = self.node_dir(target_node)
                copies: list[Path] = []
                for source in source_files:
                    destination = target_dir / source.name
                    shutil.copy2(source, destination)
                    copies.append(destination)
                size = sum(path.stat().st_size for path in copies)
                self._files[(subset_id, target_node)] = tuple(copies)
                self._subsets[subset_id] = replace(current, replicas=current.replicas + (target_node,))
        return self._make_task(
            step,
            target_node,
            (subset_id,),
            (subset_id,),
            rows_in=subset.rows,
            rows_out=subset.rows,
            bytes_in=subset.bytes,
            bytes_out=size,
            started=started,
        )

    def gather(self, subset_ids: Sequence[str], node: str, *, output_id: str | None = None) -> Task:
        if not subset_ids:
            raise ValueError("gather needs at least one subset")
        output = output_id or self._next_id("gather")
        step = Step(self._next_id("step"), StepKind.GATHER, inputs=tuple(subset_ids), node=node)
        with self._fail_guard(step, node, tuple(subset_ids)) as started:
            self.node_dir(node)
            subsets = [self.ensure_live(subset_id) for subset_id in subset_ids]
            files: list[Path] = []
            for item in subsets:
                files.extend(self._files_for(item.id, item.node))
            path = self.node_dir(node) / f"{output}.parquet"
            rows, size = self._write(f"SELECT * FROM read_parquet({_paths_sql(files)})", path)
            definition = "gather(" + ",".join(subset_ids) + ")"
            self._register_output(
                Subset(id=output, table=subsets[0].table, node=node, definition=definition),
                path,
                rows,
                size,
            )
        return self._make_task(
            step,
            node,
            tuple(subset_ids),
            (output,),
            rows_in=sum(item.rows or 0 for item in subsets) or None,
            rows_out=rows,
            bytes_in=sum(item.bytes or 0 for item in subsets) or None,
            bytes_out=size,
            started=started,
        )

    def join(
        self,
        left_ids: Sequence[str],
        right_ids: Sequence[str],
        on: str,
        node: str,
        *,
        projection: str = "*",
        output_id: str | None = None,
    ) -> Task:
        """Local join on ``node``; every input subset must be available there."""
        if not left_ids or not right_ids:
            raise ValueError("join needs subsets on both sides")
        output = output_id or self._next_id("join")
        step = Step(
            self._next_id("step"),
            StepKind.JOIN,
            inputs=(*left_ids, *right_ids),
            node=node,
            params=(("on", on), ("projection", projection)),
        )
        with self._fail_guard(step, node, (*left_ids, *right_ids)) as started:
            self.node_dir(node)
            left = [self.ensure_live(subset_id) for subset_id in left_ids]
            right = [self.ensure_live(subset_id) for subset_id in right_ids]
            for item in (*left, *right):
                if not item.is_available_on(node):
                    raise ExecutorError(f"subset '{item.id}' is not available on node '{node}'")
            left_files = [path for item in left for path in self._files_for(item.id, node)]
            right_files = [path for item in right for path in self._files_for(item.id, node)]
            path = self.node_dir(node) / f"{output}.parquet"
            sql = (
                f"SELECT {projection} FROM read_parquet({_paths_sql(left_files)}) AS l "
                f"JOIN read_parquet({_paths_sql(right_files)}) AS r ON ({on})"
            )
            rows, size = self._write(sql, path)
            definition = f"join({','.join(left_ids)} | {','.join(right_ids)} | {on})"
            self._register_output(
                Subset(id=output, table=f"{left[0].table}_x_{right[0].table}", node=node, definition=definition),
                path,
                rows,
                size,
            )
        return self._make_task(
            step,
            node,
            (*left_ids, *right_ids),
            (output,),
            rows_in=sum(item.rows or 0 for item in (*left, *right)) or None,
            rows_out=rows,
            bytes_in=sum(item.bytes or 0 for item in (*left, *right)) or None,
            bytes_out=size,
            started=started,
        )

    def measure_stats(
        self,
        subset_id: str,
        columns: Sequence[str] | None = None,
        *,
        sample_fraction: float | None = None,
        top_k: int = _TOP_K,
    ) -> dict[str, dict[str, Any]]:
        """Measure rows, NDV and heavy hitters of a subset; update its stats."""
        if sample_fraction is not None and not (0 < sample_fraction <= 1):
            raise ValueError(f"sample_fraction must be in (0, 1], got {sample_fraction}")
        subset = self.ensure_live(subset_id)
        step = Step(
            self._next_id("step"),
            StepKind.MEASURE_STATS,
            inputs=(subset_id,),
            node=subset.node,
            params=(("columns", ",".join(columns) if columns else ""), ("sample_fraction", str(sample_fraction))),
        )
        with self._fail_guard(step, subset.node, (subset_id,), rows_in=subset.rows, bytes_in=subset.bytes) as started:
            files = self._files_for(subset_id, subset.node)
            source = f"read_parquet({_paths_sql(files)})"
            sampled = sample_fraction is not None and sample_fraction < 1
            if sampled:
                source = f"(SELECT * FROM {source} USING SAMPLE reservoir({sample_fraction * 100:.6g}%)) AS _sample"
            if columns is None:
                columns = [
                    row[0]
                    for row in self._con().execute(f"DESCRIBE SELECT * FROM read_parquet({_paths_sql(files)})").fetchall()
                ]
            scale = (1.0 / sample_fraction) if sampled else 1.0  # type: ignore[operator]
            measured: dict[str, dict[str, Any]] = {}
            for column in columns:
                quoted = quote_identifier(column)
                ndv = self._con().execute(f"SELECT approx_count_distinct({quoted}) FROM {source}").fetchone()[0]
                top_values: list[list[Any]] = []
                if top_k > 0 and ndv is not None and 0 < ndv <= _HEAVY_HITTER_NDV_LIMIT:
                    rows = self._con().execute(
                        f"SELECT {quoted}, count(*) c FROM {source} GROUP BY {quoted} ORDER BY c DESC LIMIT {int(top_k)}"
                    ).fetchall()
                    top_values = [[str(value), int(round(count * scale))] for value, count in rows if value is not None]
                measured[column] = {
                    "ndv": int(ndv) if ndv is not None else None,
                    "top_values": top_values,
                }
            by_name = {column.name: column for column in subset.columns}
            for column, stats in measured.items():
                by_name[column] = ColumnStats(
                    name=column,
                    ndv=stats["ndv"],
                    top_values=tuple((value, count) for value, count in stats["top_values"]),
                )
            with self._lock:
                self._subsets[subset_id] = replace(subset, columns=tuple(by_name.values()))
        self._make_task(
            step,
            subset.node,
            (subset_id,),
            (),
            rows_in=subset.rows,
            rows_out=None,
            bytes_in=subset.bytes,
            bytes_out=None,
            started=started,
            details={"measured": measured, "sample_fraction": sample_fraction},
        )
        return measured

    def pipeline_query(
        self,
        table_subsets: Mapping[str, Sequence[str]],
        sql: str,
        node: str,
        *,
        output_id: str | None = None,
    ) -> str:
        """Execute a single query as a fused pipeline over files on one node.

        When the query is a global aggregate with count/sum/min/max and the
        largest table has multiple files, blocks are executed in parallel by our
        own pool (one DuckDB thread per task) and partial aggregates are merged.
        Other queries are fused into one DuckDB query, avoiding per-step
        materialization.  The method is opt-in and intended for single-node
        execution paths.
        """
        import sqlglot
        from sqlglot import exp

        table_subsets = {str(name).lower(): tuple(ids) for name, ids in table_subsets.items()}
        table_files: dict[str, list[Path]] = {}
        all_input_ids: list[str] = []
        for name, ids in table_subsets.items():
            paths: list[Path] = []
            for subset_id in ids:
                subset = self.subset(subset_id)
                if not subset.is_available_on(node):
                    raise ExecutorError(
                        f"subset '{subset_id}' is not available on node '{node}'"
                    )
                paths.extend(self.files(subset_id, node))
                all_input_ids.append(subset_id)
            if not paths:
                raise ExecutorError(f"table '{name}' has no files on node '{node}'")
            table_files[name] = paths

        sql = sql.strip().rstrip(";")
        tree = sqlglot.parse_one(sql)
        referenced: list[str] = []
        for table in tree.find_all(exp.Table):
            name = str(table.name).lower()
            if name not in table_files:
                raise ExecutorError(f"pipeline references unknown table '{table.name}'")
            if name not in referenced:
                referenced.append(name)
        if not referenced:
            raise ExecutorError("pipeline query has no tables")

        def parquet_files(paths: Sequence[Path]) -> str:
            return f"read_parquet({_paths_sql(paths)})"

        def create_views(connection: Any, files_by_table: Mapping[str, Sequence[Path]]) -> None:
            for name, paths in files_by_table.items():
                connection.execute(
                    f"CREATE OR REPLACE TEMP VIEW {quote_identifier(name)} AS "
                    f"SELECT * FROM {parquet_files(paths)}"
                )

        def aggregate_kinds() -> list[str] | None:
            if tree.find(exp.With) is not None:
                return None
            if any(tree.args.get(key) for key in ("group", "having", "order", "limit", "distinct")):
                return None
            kinds: list[str] = []
            for item in tree.expressions:
                expression = item.this if isinstance(item, exp.Alias) else item
                while isinstance(expression, exp.Paren):
                    expression = expression.this
                if expression.find(exp.Distinct) is not None:
                    return None
                if isinstance(expression, exp.Count):
                    kinds.append("count")
                elif isinstance(expression, exp.Sum):
                    kinds.append("sum")
                elif isinstance(expression, exp.Min):
                    kinds.append("min")
                elif isinstance(expression, exp.Max):
                    kinds.append("max")
                else:
                    return None
            return kinds or None

        kinds = aggregate_kinds()
        block_table: str | None = None
        if (
            kinds
            and len(referenced) == len(set(referenced))
            and self.max_workers > 1
        ):
            candidates = [name for name in referenced if len(table_files[name]) > 1]
            if candidates:
                block_table = max(
                    candidates,
                    key=lambda name: sum(path.stat().st_size for path in table_files[name]),
                )

        input_ids = tuple(all_input_ids)
        input_rows = [
            self.subset(subset_id).rows for subset_id in input_ids
        ]
        rows_in = None if any(value is None for value in input_rows) else sum(int(value) for value in input_rows)
        input_bytes = [
            self.subset(subset_id).bytes for subset_id in input_ids
        ]
        bytes_in = None if any(value is None for value in input_bytes) else sum(int(value) for value in input_bytes)

        output_id = output_id or self._next_id("pipe")
        output_path = self.root / "pipeline" / f"{output_id}.parquet"
        output_path.parent.mkdir(parents=True, exist_ok=True)
        step = Step(
            id=self._next_id("step"),
            kind=StepKind.PIPELINE,
            inputs=input_ids,
            node=node,
            params=(("mode", "blocks" if block_table else "fused"),),
        )

        if block_table is None:
            started = time.perf_counter()
            connection = self._con()
            create_views(connection, {name: table_files[name] for name in referenced})
            rows, size = self._write(sql, output_path)
            columns = tuple(
                ColumnStats(name=row[0])
                for row in connection.execute(
                    f"DESCRIBE SELECT * FROM read_parquet({_paths_sql([output_path])})"
                ).fetchall()
            )
            subset = Subset(
                id=output_id,
                table="pipeline",
                node=node,
                definition="pipeline",
                columns=columns,
            )
            self._register_output(subset, output_path, rows, size)
            self._make_task(
                step,
                node,
                input_ids,
                (output_id,),
                rows_in=rows_in,
                rows_out=rows,
                bytes_in=bytes_in,
                bytes_out=size,
                started=started,
                details={"mode": "fused", "tables": referenced},
            )
            return output_id

        block_files = table_files[block_table]
        partial_dir = self.root / "pipeline" / f"{output_id}-partials"
        if partial_dir.exists():
            shutil.rmtree(partial_dir)
        partial_dir.mkdir(parents=True, exist_ok=True)

        def run_block(index: int) -> Path:
            started = time.perf_counter()
            connection = self._con()
            files_by_table = {
                name: ([block_files[index]] if name == block_table else table_files[name])
                for name in referenced
            }
            create_views(connection, files_by_table)
            partial_path = partial_dir / f"part-{index}.parquet"
            rows, size = self._write(sql, partial_path)
            self._make_task(
                step,
                node,
                input_ids,
                (),
                rows_in=rows_in,
                rows_out=rows,
                bytes_in=bytes_in,
                bytes_out=size,
                started=started,
                details={
                    "mode": "block",
                    "block_index": index,
                    "block_table": block_table,
                    "block_file": block_files[index].as_posix(),
                },
            )
            return partial_path

        partials = self.parallel_map(run_block, list(range(len(block_files))))
        connection = self._con()
        described = connection.execute(
            f"DESCRIBE SELECT * FROM read_parquet({_paths_sql(partials)})"
        ).fetchall()
        output_columns = [row[0] for row in described]
        if len(output_columns) != len(kinds):
            raise ExecutorError(
                f"pipeline aggregate has {len(kinds)} expressions but {len(output_columns)} columns"
            )
        combine_functions = {"count": "sum", "sum": "sum", "min": "min", "max": "max"}
        combines = [
            f"{combine_functions[kind]}({quote_identifier(column)}) AS {quote_identifier(column)}"
            for kind, column in zip(kinds, output_columns)
        ]
        final_sql = (
            f"SELECT {', '.join(combines)} "
            f"FROM read_parquet({_paths_sql(partials)})"
        )
        started = time.perf_counter()
        rows, size = self._write(final_sql, output_path)
        subset = Subset(
            id=output_id,
            table="pipeline",
            node=node,
            definition="pipeline",
            columns=tuple(ColumnStats(name=column) for column in output_columns),
        )
        self._register_output(subset, output_path, rows, size)
        self._make_task(
            step,
            node,
            input_ids,
            (output_id,),
            rows_in=rows_in,
            rows_out=rows,
            bytes_in=bytes_in,
            bytes_out=size,
            started=started,
            details={
                "mode": "combine",
                "blocks": len(partials),
                "block_table": block_table,
            },
        )
        return output_id
