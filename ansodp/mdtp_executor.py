"""Executor whose nodes are real mdtpdb instances reached over Arrow Flight.

A subset is a table inside a node's database (schema ``public`` by default).
Steps are materialized server-side via the ``materialize`` action; moving a
whole subset uses ``copy_table``; catalog/statistics use ``list_tables`` /
``table_stats``. Only whole-table copies are implemented (``copy_table``), so
this executor fits the available mdtpdb API, not the future ``copy_part`` one.
"""

from __future__ import annotations

import json
import re
import threading
import time
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

from .executor import ExecutorError, NodeUnavailableError, WorkInfeasibleError
from .mdtpdb_client import MdtpdbClient
from .subset import Step, StepKind, Subset, Task, TaskState
from .world import ColumnStats, quote_identifier


class MdtpExecutor:
    """Subset/task executor backed by mdtpdb Flight nodes."""

    def __init__(
        self,
        nodes: Mapping[str, str] | Sequence[tuple[str, str]],
        *,
        database: str = "uber",
        schema: str = "public",
        user: str = "admin",
        password: str = "",
        max_workers: int = 1,
        work: str | Path = "data/mdtp_executor",
    ) -> None:
        if not nodes:
            raise ValueError("need at least one node")
        if max_workers < 1:
            raise ValueError("max_workers must be >= 1")
        self._uris = dict(nodes)
        self.nodes = tuple(self._uris)
        self.database = database
        self.schema = schema
        self.user = user
        self.password = password
        self.max_workers = max_workers
        self.work = Path(work)
        self.results_dir = self.work / "results"
        self.results_dir.mkdir(parents=True, exist_ok=True)
        self.trace_path = self.work / "trace.jsonl"
        self.tasks: list[Task] = []
        self._clients: dict[str, MdtpdbClient] = {}
        self._subsets: dict[str, Subset] = {}
        self._tables: dict[tuple[str, str], str] = {}
        self._dead: set[str] = set()
        self._counter = 0
        self._lock = threading.RLock()

    # -- infrastructure --------------------------------------------------- #

    def _client(self, node: str) -> MdtpdbClient:
        if node not in self._uris:
            raise ExecutorError(f"unknown node '{node}'")
        if node in self._dead:
            raise NodeUnavailableError(f"node '{node}' is down")
        with self._lock:
            client = self._clients.get(node)
            if client is None:
                client = MdtpdbClient(self._uris[node])
                client.login(self.user, self.password, database=self.database)
                self._clients[node] = client
            return client

    def close(self) -> None:
        for client in self._clients.values():
            try:
                client.close()
            except Exception:
                pass
        self._clients.clear()

    def fail_node(self, node: str) -> None:
        if node not in self._uris:
            raise ExecutorError(f"unknown node '{node}'")
        with self._lock:
            self._dead.add(node)

    def restore_node(self, node: str) -> None:
        if node not in self._uris:
            raise ExecutorError(f"unknown node '{node}'")
        with self._lock:
            self._dead.discard(node)

    def is_node_alive(self, node: str) -> bool:
        if node not in self._uris:
            raise ExecutorError(f"unknown node '{node}'")
        with self._lock:
            return node not in self._dead

    @property
    def alive_nodes(self) -> tuple[str, ...]:
        with self._lock:
            return tuple(node for node in self.nodes if node not in self._dead)

    def ensure_live(self, subset_id: str) -> Subset:
        with self._lock:
            subset = self._get(subset_id)
            if subset.node not in self._dead:
                return subset
            live = [
                node
                for node in subset.replicas
                if node not in self._dead and (subset_id, node) in self._tables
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

    def _get(self, subset_id: str) -> Subset:
        with self._lock:
            subset = self._subsets.get(subset_id)
        if subset is None:
            raise ExecutorError(f"unknown subset '{subset_id}'")
        return subset

    def subset(self, subset_id: str) -> Subset:
        return self._get(subset_id)

    def block_count(self, subset_id: str, node: str | None = None) -> int:
        # Table parts are not tracked in the subset metadata yet; one logical
        # mdtpdb table is treated as one block until table_parts is wired in.
        self.ensure_live(subset_id)
        return 1

    @property
    def subsets(self) -> dict[str, Subset]:
        return dict(self._subsets)

    def _next_id(self, prefix: str) -> str:
        with self._lock:
            self._counter += 1
            counter = self._counter
        return f"{prefix}-{counter:05d}"

    def _next_table(self) -> str:
        with self._lock:
            self._counter += 1
            counter = self._counter
        return f"ansodp_t{counter:05d}"

    def _physical(self, subset_id: str, node: str) -> str:
        with self._lock:
            table = self._tables.get((subset_id, node))
        if table is None:
            raise ExecutorError(f"subset '{subset_id}' is not available on node '{node}'")
        return table

    def parallel_map(
        self,
        function: Callable[[Any], Any],
        items: Iterable[Any],
        workers: int | None = None,
    ) -> list[Any]:
        # Flight sessions are stateful; keep task execution sequential for now.
        return [function(value) for value in items]

    # -- metadata helpers -------------------------------------------------- #

    def _table_info(self, node: str, table: str) -> dict[str, Any] | None:
        response = self._client(node).list_tables(database=self.database, schema=self.schema)
        for item in response.get("tables", []):
            if item.get("table") == table:
                return item
        return None

    def _schema(self, node: str, table: str) -> tuple[ColumnStats, ...]:
        result = self._client(node).query(
            f"SELECT * FROM {quote_identifier(table)} LIMIT 0"
        )
        return tuple(ColumnStats(name=name) for name in result.column_names)

    def columns(self, subset_id: str) -> tuple[str, ...]:
        subset = self.ensure_live(subset_id)
        if subset.columns:
            return tuple(column.name for column in subset.columns)
        columns = self._schema(subset.node, self._physical(subset_id, subset.node))
        with self._lock:
            self._subsets[subset_id] = replace(subset, columns=columns)
        return tuple(column.name for column in columns)

    def register_existing(
        self,
        subset_id: str,
        table: str,
        node: str,
        physical_table: str | None = None,
        *,
        replicas: Sequence[str] = (),
        definition: str | None = None,
    ) -> Subset:
        """Register a table that already exists in the node catalog."""
        physical = physical_table or table
        info = self._table_info(node, physical)
        if info is None:
            raise ExecutorError(f"table '{physical}' not found on node '{node}'")
        for replica in replicas:
            if self._table_info(replica, physical) is None:
                raise ExecutorError(f"table '{physical}' not found on replica node '{replica}'")
        columns = tuple(ColumnStats(name=item["name"]) for item in info.get("columns", []))
        subset = Subset(
            id=subset_id,
            table=table,
            node=node,
            definition=definition,
            rows=int(info.get("rows") or 0),
            bytes=int(info.get("bytes") or 0),
            columns=columns,
            replicas=tuple(replicas),
        )
        with self._lock:
            if subset_id in self._subsets:
                raise ExecutorError(f"subset '{subset_id}' already registered")
            self._subsets[subset_id] = subset
            for location in (node, *replicas):
                self._tables[(subset_id, location)] = physical
        return subset

    def files(self, subset_id: str, node: str | None = None) -> tuple[Path, ...]:
        """Download the subset table to a local parquet file (for result checks)."""
        import pyarrow.parquet as pq

        subset = self.ensure_live(subset_id)
        target = node or subset.node
        physical = self._physical(subset_id, target)
        table = self._client(target).query(f"SELECT * FROM {quote_identifier(physical)}")
        name = re.sub(r"[^0-9A-Za-z_.-]", "_", subset_id)
        path = self.results_dir / f"{name}.parquet"
        pq.write_table(table, path)
        return (path,)

    # -- task bookkeeping -------------------------------------------------- #

    def _task(
        self,
        kind: StepKind,
        node: str,
        inputs: Sequence[str],
        outputs: Sequence[str],
        *,
        rows_in: int | None = None,
        rows_out: int | None = None,
        bytes_in: int | None = None,
        bytes_out: int | None = None,
        started: float | None = None,
        details: Mapping[str, Any] | None = None,
    ) -> Task:
        step = Step(self._next_id("step"), kind, inputs=tuple(inputs), node=node)
        task = Task(
            id=self._next_id("task"),
            step_id=step.id,
            node=node,
            inputs=tuple(inputs),
            outputs=tuple(outputs),
            state=TaskState.DONE,
            rows_in=rows_in,
            rows_out=rows_out,
            bytes_in=bytes_in,
            bytes_out=bytes_out,
            latency_ms=(time.perf_counter() - started) * 1000.0 if started is not None else None,
            kind=kind,
            details=dict(details or {}),
        )
        with self._lock:
            self.tasks.append(task)
        payload = asdict(task)
        payload["state"] = task.state.value
        payload["kind"] = task.kind.value if task.kind else None
        with self.trace_path.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps(payload, default=str, ensure_ascii=False) + "\n")
        return task

    def _register_output(
        self,
        subset_id: str,
        table: str,
        node: str,
        definition: str | None,
        physical: str,
        rows: int,
        size: int,
        columns: tuple[ColumnStats, ...],
    ) -> Subset:
        subset = Subset(
            id=subset_id,
            table=table,
            node=node,
            definition=definition,
            rows=rows,
            bytes=size,
            columns=columns,
        )
        with self._lock:
            self._subsets[subset_id] = subset
            self._tables[(subset_id, node)] = physical
        return subset

    def _materialize_on(self, node: str, sql: str) -> tuple[str, int, int]:
        physical = self._next_table()
        response = self._client(node).materialize(
            self.database, self.schema, physical, sql, mode="overwrite"
        )
        rows = int(response.get("rows") or 0)
        size = int(response.get("bytes") or 0)
        return physical, rows, size

    def _run_single(
        self,
        subset_id: str,
        sql: str,
        *,
        kind: StepKind,
        output_prefix: str,
        definition: str,
        output_id: str | None = None,
        table_name: str | None = None,
    ) -> Task:
        subset = self.ensure_live(subset_id)
        node = subset.node
        output = output_id or self._next_id(output_prefix)
        started = time.perf_counter()
        physical, rows, size = self._materialize_on(node, sql)
        columns = self._schema(node, physical)
        self._register_output(
            output, table_name or subset.table, node, definition, physical, rows, size, columns
        )
        return self._task(
            kind,
            node,
            (subset_id,),
            (output,),
            rows_in=subset.rows,
            rows_out=rows,
            bytes_in=subset.bytes,
            bytes_out=size,
            started=started,
        )

    def _relation_expr(self, subset_ids: Sequence[str], node: str) -> str:
        physical = [self._physical(subset_id, node) for subset_id in subset_ids]
        selects = [f"SELECT * FROM {quote_identifier(table)}" for table in physical]
        return "(" + " UNION ALL ".join(selects) + ")"

    def _copy_table(
        self,
        source_node: str,
        source_table: str,
        target_node: str,
        target_table: str,
    ) -> dict[str, Any]:
        return self._client(target_node).copy_table(
            {
                "source_uri": self._uris[source_node],
                "source_user": self.user,
                "source_password": self.password,
                "source_database": self.database,
                "source_schema": self.schema,
                "source_table": source_table,
                "target_database": self.database,
                "target_schema": self.schema,
                "target_table": target_table,
                "mode": "overwrite",
            }
        )

    # -- steps ------------------------------------------------------------- #

    def filter(self, subset_id: str, predicate: str, *, output_id: str | None = None) -> Task:
        subset = self.ensure_live(subset_id)
        physical = self._physical(subset_id, subset.node)
        sql = f"SELECT * FROM {quote_identifier(physical)} WHERE ({predicate})"
        definition = f"({subset.definition}) AND ({predicate})" if subset.definition else predicate
        return self._run_single(
            subset_id,
            sql,
            kind=StepKind.FILTER,
            output_prefix=f"{subset.table}-filter",
            definition=definition,
            output_id=output_id,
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
        aliases = aliases or {}
        parts: list[str] = []
        for column in columns:
            expression = quote_identifier(column)
            if aliases.get(column) is not None and aliases[column] != column:
                expression += f" AS {quote_identifier(aliases[column])}"
            parts.append(expression)
        physical = self._physical(subset_id, subset.node)
        sql = f"SELECT {', '.join(parts)} FROM {quote_identifier(physical)}"
        return self._run_single(
            subset_id,
            sql,
            kind=StepKind.PROJECT,
            output_prefix=f"{subset.table}-project",
            definition=subset.definition or "",
            output_id=output_id,
        )

    def aggregate(
        self,
        subset_id: str,
        group_by: Sequence[str] = (),
        select: Sequence[tuple[str, str]] = (),
        *,
        output_id: str | None = None,
    ) -> Task:
        if not select:
            raise ValueError("aggregate needs at least one select expression")
        subset = self.ensure_live(subset_id)
        physical = self._physical(subset_id, subset.node)
        select_sql = ", ".join(
            f"{expression} AS {quote_identifier(name)}" for expression, name in select
        )
        sql = f"SELECT {select_sql} FROM {quote_identifier(physical)}"
        if group_by:
            sql += " GROUP BY " + ", ".join(quote_identifier(column) for column in group_by)
        definition = f"aggregate({subset_id}; group_by={','.join(group_by)})"
        return self._run_single(
            subset_id,
            sql,
            kind=StepKind.AGGREGATE,
            output_prefix=f"{subset.table}-agg",
            definition=definition,
            output_id=output_id,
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
        physical = self._physical(subset_id, subset.node)
        order_sql = ", ".join(
            f"{quote_identifier(name)} {'DESC' if desc else 'ASC'}" for name, desc in order_by
        )
        sql = f"SELECT * FROM {quote_identifier(physical)} ORDER BY {order_sql}"
        return self._run_single(
            subset_id,
            sql,
            kind=StepKind.SORT,
            output_prefix=f"{subset.table}-sort",
            definition=subset.definition or "",
            output_id=output_id,
        )

    def limit(self, subset_id: str, n: int, *, output_id: str | None = None) -> Task:
        if n < 0:
            raise ValueError("limit must be >= 0")
        subset = self.ensure_live(subset_id)
        physical = self._physical(subset_id, subset.node)
        sql = f"SELECT * FROM {quote_identifier(physical)} LIMIT {int(n)}"
        return self._run_single(
            subset_id,
            sql,
            kind=StepKind.LIMIT,
            output_prefix=f"{subset.table}-limit",
            definition=subset.definition or "",
            output_id=output_id,
        )

    def derive(
        self,
        subset_id: str,
        select: Sequence[str],
        *,
        output_id: str | None = None,
    ) -> Task:
        if not select:
            raise ValueError("derive needs at least one select expression")
        subset = self.ensure_live(subset_id)
        physical = self._physical(subset_id, subset.node)
        sql = f"SELECT {', '.join(select)} FROM {quote_identifier(physical)}"
        return self._run_single(
            subset_id,
            sql,
            kind=StepKind.MAP,
            output_prefix=f"{subset.table}-derive",
            definition=f"derive({subset_id})",
            output_id=output_id,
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
        home = subset.node
        home_physical = self._physical(subset_id, home)
        target_nodes = tuple(nodes) if nodes else self.nodes
        if by_hash:
            key_parts = [f"CAST({quote_identifier(key)} AS VARCHAR)" for key in keys]
            hash_input = key_parts[0] if len(key_parts) == 1 else f"concat_ws('|', {', '.join(key_parts)})"
            hash_sql = f"hash({hash_input})"
        else:
            hash_sql = f"CAST({quote_identifier(keys[0])} AS BIGINT)"
        base = prefix or f"{subset.id}-shuffle"
        outputs = [self._next_id(base) for _ in range(partitions)]
        tasks: list[Task] = []
        for bucket in range(partitions):
            target = target_nodes[bucket % len(target_nodes)]
            started = time.perf_counter()
            source_sql = (
                f"SELECT * FROM {quote_identifier(home_physical)} "
                f"WHERE ({hash_sql}) % {partitions} = {bucket}"
            )
            physical, rows, size = self._materialize_on(home, source_sql)
            output_node = target
            if target != home and rows > 0:
                self._copy_table(home, physical, target, physical)
            elif target != home:
                # copy_table of an empty table creates no target table; keep it home
                output_node = home
            columns = self._schema(output_node, physical)
            definition = (
                f"hash({','.join(keys)}) % {partitions} = {bucket}"
                if by_hash
                else f"{keys[0]} % {partitions} = {bucket}"
            )
            self._register_output(
                outputs[bucket], subset.table, output_node, definition, physical, rows, size, columns
            )
            tasks.append(
                self._task(
                    StepKind.SHUFFLE,
                    output_node,
                    (subset_id,),
                    (outputs[bucket],),
                    rows_in=subset.rows,
                    rows_out=rows,
                    bytes_in=subset.bytes,
                    bytes_out=size,
                    started=started,
                    details={
                        "bucket": bucket,
                        "partitions": partitions,
                        "source_node": home,
                        "target_node": target,
                    },
                )
            )
        return tasks

    def replicate(self, subset_id: str, target_node: str) -> Task:
        subset = self.ensure_live(subset_id)
        if subset.is_available_on(target_node):
            raise ExecutorError(f"subset '{subset_id}' is already available on '{target_node}'")
        started = time.perf_counter()
        source_physical = self._physical(subset_id, subset.node)
        target_physical = self._next_table()
        response = self._copy_table(subset.node, source_physical, target_node, target_physical)
        rows = int(response.get("rows") or subset.rows or 0)
        size = int(response.get("bytes") or subset.bytes or 0)
        with self._lock:
            self._tables[(subset_id, target_node)] = target_physical
            self._subsets[subset_id] = replace(
                subset, replicas=subset.replicas + (target_node,)
            )
        return self._task(
            StepKind.REPLICATE,
            target_node,
            (subset_id,),
            (subset_id,),
            rows_in=subset.rows,
            rows_out=rows,
            bytes_in=subset.bytes,
            bytes_out=size,
            started=started,
            details={"source_node": subset.node},
        )

    def gather(
        self,
        subset_ids: Sequence[str],
        node: str,
        *,
        output_id: str | None = None,
    ) -> Task:
        if not subset_ids:
            raise ValueError("gather needs at least one subset")
        output = output_id or self._next_id("gather")
        subsets = [self.ensure_live(subset_id) for subset_id in subset_ids]
        started = time.perf_counter()
        target_tables: list[str] = []
        for item in subsets:
            with self._lock:
                available = self._tables.get((item.id, node))
            if available is not None:
                target_tables.append(available)
                continue
            source_physical = self._physical(item.id, item.node)
            target_physical = self._next_table()
            self._copy_table(item.node, source_physical, node, target_physical)
            target_tables.append(target_physical)
        sql = " UNION ALL ".join(
            f"SELECT * FROM {quote_identifier(table)}" for table in target_tables
        )
        physical, rows, size = self._materialize_on(node, sql)
        columns = self._schema(node, physical)
        definition = "gather(" + ",".join(subset_ids) + ")"
        self._register_output(
            output, subsets[0].table, node, definition, physical, rows, size, columns
        )
        return self._task(
            StepKind.GATHER,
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
        if not left_ids or not right_ids:
            raise ValueError("join needs subsets on both sides")
        output = output_id or self._next_id("join")
        left = [self.ensure_live(subset_id) for subset_id in left_ids]
        right = [self.ensure_live(subset_id) for subset_id in right_ids]
        for item in (*left, *right):
            if not item.is_available_on(node):
                raise ExecutorError(f"subset '{item.id}' is not available on node '{node}'")
        started = time.perf_counter()
        left_expr = self._relation_expr(left_ids, node)
        right_expr = self._relation_expr(right_ids, node)
        sql = (
            f"SELECT {projection} FROM {left_expr} AS l "
            f"JOIN {right_expr} AS r ON ({on})"
        )
        physical, rows, size = self._materialize_on(node, sql)
        columns = self._schema(node, physical)
        definition = f"join({','.join(left_ids)} | {','.join(right_ids)} | {on})"
        self._register_output(
            output,
            f"{left[0].table}_x_{right[0].table}",
            node,
            definition,
            physical,
            rows,
            size,
            columns,
        )
        return self._task(
            StepKind.JOIN,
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
        top_k: int = 3,
    ) -> dict[str, dict[str, Any]]:
        if sample_fraction is not None and not (0 < sample_fraction <= 1):
            raise ValueError(f"sample_fraction must be in (0, 1], got {sample_fraction}")
        subset = self.ensure_live(subset_id)
        physical = self._physical(subset_id, subset.node)
        rows = subset.rows or 0
        sample_rows = max(1, int(rows * sample_fraction)) if sample_fraction is not None else 200_000
        response = self._client(subset.node).table_stats(
            self.database, self.schema, physical, columns=list(columns) if columns else None, sample_rows=sample_rows
        )
        sampled_rows = int(response.get("sampled_rows") or response.get("sample_rows") or rows or 0)
        # table_stats returns top-k counts for the sample, not for the whole
        # table. Scale them so skew ratios can be compared with subset.rows.
        scale = (rows / sampled_rows) if sampled_rows and rows and sampled_rows < rows else 1.0
        measured: dict[str, dict[str, Any]] = {}
        for item in response.get("columns", []):
            measured[item["name"]] = {
                "ndv": int(item["ndv_approx"]) if item.get("ndv_approx") is not None else None,
                "top_values": [
                    [str(value["value"]), int(round(value["count"] * scale))]
                    for value in (item.get("top_k") or [])[:top_k]
                ],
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
        self._task(
            StepKind.MEASURE_STATS,
            subset.node,
            (subset_id,),
            (),
            rows_in=subset.rows,
            bytes_in=subset.bytes,
            started=time.perf_counter(),
            details={"measured": measured, "sample_fraction": sample_fraction},
        )
        return measured
