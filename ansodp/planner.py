"""Minimal SQL front-end that compiles a simple query into executor steps.

Supported subset of SQL (v1, inner-join focused):

- ``SELECT`` plain columns (optionally qualified, optionally aliased) or ``*``
- ``FROM`` one table, optionally ``[INNER] JOIN`` a second table ``ON``
  equality of columns (possibly several, combined with ``AND``)
- ``WHERE`` referencing exactly one table (pushed down as a filter step)

Anything else — GROUP BY, ORDER BY, LIMIT, DISTINCT, outer joins, non-equality
join conditions, self-joins, expressions in the select list — is rejected with
:class:`UnsupportedQueryError` rather than silently planned incorrectly.

Execution strategy v1 is a deterministic rule: if the smaller side fits under
``broadcast_max_rows`` it is replicated to the nodes holding the other side;
otherwise both sides are hash-shuffled by the join keys into the same number of
partitions. Results are gathered to the coordinator. Replication of small sides
is a step the planner chooses (ADR-019). An optional ``cost_model`` (C2) can
replace the rule: candidate broadcast-left, broadcast-right and shuffle task
descriptors are scored with predicted task latencies and the cheapest strategy
is executed; the rule remains the fallback (and is what runs without a model).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from .executor import Executor
from .netmodel import NetworkModel
from .sketches import BloomFilter, HyperLogLog
from .subset import StepKind, Task
from .world import quote_identifier


class PlannerError(RuntimeError):
    """The query cannot be planned or refers to unknown objects."""


class UnsupportedQueryError(PlannerError):
    """The query uses SQL that this planner version does not handle."""


@dataclass(frozen=True, slots=True)
class QueryResult:
    subset_id: str
    path: Path
    rows: int
    tasks: tuple[Task, ...]


def _table_key(table_name: str) -> str:
    return table_name.lower()


class SqlPlanner:
    """Compiles simple SQL into executor steps and runs them."""

    def __init__(
        self,
        executor: Executor,
        tables: Mapping[str, Sequence[str]],
        *,
        coordinator: str | None = None,
        partitions: int | None = None,
        broadcast_max_rows: int | None = 100_000,
        salt_factor: int = 1,
        skew_threshold: float = 0.4,
        measure_skew: bool = False,
        salt_min_gain: float = 0.1,
        dialect: str = "duckdb",
        cost_model: Any | None = None,
        network_model: NetworkModel | None = None,
        pipeline: bool = False,
    ) -> None:
        if salt_factor < 1:
            raise ValueError("salt_factor must be >= 1")
        if not 0 < skew_threshold <= 1:
            raise ValueError("skew_threshold must be in (0, 1]")
        if salt_min_gain < 0:
            raise ValueError("salt_min_gain must be >= 0")
        self.executor = executor
        self.tables = {_table_key(name): tuple(ids) for name, ids in tables.items()}
        self.coordinator = coordinator or executor.nodes[0]
        self.partitions = partitions or len(executor.nodes)
        self.broadcast_max_rows = broadcast_max_rows
        self.salt_factor = salt_factor
        self.skew_threshold = skew_threshold
        self.salt_min_gain = salt_min_gain
        self.measure_skew = measure_skew
        self.dialect = dialect
        self.cost_model = cost_model
        self.network_model = network_model
        self.pipeline = pipeline
        self.decisions: list[dict[str, Any]] = []
        self.salt_decisions: list[dict[str, Any]] = []

    # -- helpers ----------------------------------------------------------- #

    def _rows(self, subset_ids: Sequence[str]) -> int | None:
        wanted = [self.executor.subset(subset_id).rows for subset_id in subset_ids]
        if any(rows is None for rows in wanted):
            return None
        return sum(wanted)  # type: ignore[arg-type]

    def _live_coordinator(self) -> str:
        """Coordinator if it is alive, otherwise the first live node."""
        if self.executor.is_node_alive(self.coordinator):
            return self.coordinator
        alive = self.executor.alive_nodes
        return alive[0] if alive else self.coordinator

    def _skewed(self, subset_ids: Sequence[str], keys: Sequence[str]) -> bool:
        """True if measured column stats show a heavy hitter above the threshold."""
        for subset_id in subset_ids:
            subset = self.executor.subset(subset_id)
            if not subset.rows:
                continue
            for key in dict.fromkeys(keys):
                try:
                    column = subset.column(key)
                except KeyError:
                    continue
                if column.top_values and column.top_values[0][1] / subset.rows >= self.skew_threshold:
                    return True
                if not column.top_values:
                    ndv = column.ndv
                    if column.hll and (
                        column.hll_sample_fraction is None
                        or column.hll_sample_fraction >= 1.0
                    ):
                        try:
                            ndv = int(round(HyperLogLog.from_base64(column.hll).count()))
                        except Exception:
                            ndv = column.ndv
                    if ndv == 1 and column.null_count is not None:
                        non_null = subset.rows - column.null_count
                        if subset.rows > 0 and non_null / subset.rows >= self.skew_threshold:
                            return True
        return False

    def _imbalance_gain(self, subset_ids: Sequence[str]) -> float:
        """How much node imbalance salting could remove, per unit of extra rewrite.

        This is a deliberately simple proxy: saved_rows = hottest node rows minus
        the even share; extra rewrite is estimated as 2 * total_rows (derive
        writes the salted copy, shuffle writes the partitioned copy). A real
        cost model replaces this later; the rule below only keeps salt from
        firing when nodes are already balanced.
        """
        by_node: dict[str, int] = {}
        total = 0
        for subset_id in subset_ids:
            subset = self.executor.subset(subset_id)
            if subset.rows is None:
                return 0.0
            by_node[subset.node] = by_node.get(subset.node, 0) + subset.rows
            total += subset.rows
        if total <= 0 or not by_node:
            return 0.0
        ideal = total / max(1, len(self.executor.nodes))
        saved = max(by_node.values()) - ideal
        if saved <= 0:
            return 0.0
        return saved / (2.0 * total)

    def _columns(self, table_key: str) -> set[str]:
        columns: set[str] = set()
        for subset_id in self.tables.get(table_key, ()):
            columns.update(self.executor.columns(subset_id))
        return columns

    def _parse(self, sql: str) -> Any:
        try:
            import sqlglot
            from sqlglot import exp
        except ImportError as exc:  # pragma: no cover - environment dependent
            raise RuntimeError("planner needs sqlglot: pip install sqlglot") from exc
        try:
            tree = sqlglot.parse_one(sql, read=self.dialect)
        except Exception as exc:
            raise PlannerError(f"cannot parse SQL: {exc}") from exc
        if not isinstance(tree, exp.Select):
            raise UnsupportedQueryError("only SELECT statements are supported")
        for clause in ("having", "distinct", "qualify", "with", "union"):
            if tree.args.get(clause) not in (None, [], ()):
                raise UnsupportedQueryError(f"{clause.upper()} is not supported yet")
        if tree.args.get("offset"):
            raise UnsupportedQueryError("OFFSET is not supported yet")
        return tree

    @staticmethod
    def _unwrapped(expression: Any) -> Any:
        from sqlglot import exp

        while isinstance(expression, exp.Paren):
            expression = expression.this
        return expression

    def _table_columns_ordered(self, table_key: str) -> list[str]:
        ordered: list[str] = []
        for subset_id in self.tables.get(table_key, ()):
            for column in self.executor.columns(subset_id):
                if column not in ordered:
                    ordered.append(column)
        return ordered

    def _order_items(self, tree: Any) -> list[tuple[Any, bool]]:
        from sqlglot import exp

        order = tree.args.get("order")
        if not order:
            return []
        items: list[tuple[Any, bool]] = []
        for ordered in order.expressions:
            if not isinstance(ordered, exp.Ordered):
                raise UnsupportedQueryError("unsupported ORDER BY entry")
            items.append((ordered.this, bool(ordered.args.get("desc"))))
        return items

    def _limit_value(self, tree: Any) -> int | None:
        from sqlglot import exp

        limit = tree.args.get("limit")
        if not limit:
            return None
        expression = limit.expression
        if not isinstance(expression, exp.Literal) or not expression.is_int:
            raise UnsupportedQueryError("LIMIT must be an integer literal")
        value = int(expression.this)
        if value < 0:
            raise UnsupportedQueryError("LIMIT must be >= 0")
        return value

    def _has_aggregate(self, tree: Any) -> bool:
        from sqlglot import exp

        for expression in tree.expressions:
            current = self._unwrapped(expression)
            if isinstance(current, exp.Alias):
                current = self._unwrapped(current.this)
            if isinstance(current, exp.AggFunc):
                return True
        return False

    def _postprocess(self, subset_id: str, order_by: list[tuple[str, bool]], limit: int | None) -> str:
        if order_by:
            subset_id = self.executor.sort(subset_id, order_by).outputs[0]
        if limit is not None:
            subset_id = self.executor.limit(subset_id, limit).outputs[0]
        return subset_id

    def _resolve_order(
        self,
        items: list[tuple[Any, bool]],
        alias_map: dict[str, str],
        columns_of: dict[str, set[str]],
        output_names: list[str],
        output_map: dict[tuple[str, str], str],
    ) -> list[tuple[str, bool]]:
        from sqlglot import exp

        resolved: list[tuple[str, bool]] = []
        for expression, desc in items:
            expression = self._unwrapped(expression)
            if not isinstance(expression, exp.Column):
                raise UnsupportedQueryError("ORDER BY supports plain columns only")
            if expression.table:
                key, column = self._resolve_column(expression, alias_map, columns_of)
                name = output_map.get((key, column))
                if name is None:
                    raise UnsupportedQueryError(f"ORDER BY {expression.sql()} is not an output column")
            else:
                name = expression.name if expression.name in output_names else None
                if name is None:
                    raise UnsupportedQueryError(f"ORDER BY '{expression.name}' is not an output column")
            resolved.append((name, desc))
        return resolved

    def _resolve_column(self, column: Any, alias_map: dict[str, str], columns_of: dict[str, set[str]]) -> tuple[str, str]:
        from sqlglot import exp

        if not isinstance(column, exp.Column):
            raise UnsupportedQueryError(f"expected a column, got: {column.sql()}")
        qualifier = column.table or ""
        name = column.name
        if qualifier:
            key = alias_map.get(qualifier.lower())
            if key is None:
                raise PlannerError(f"unknown table alias '{qualifier}'")
            if name not in columns_of.get(key, set()):
                raise PlannerError(f"column '{name}' does not exist in table '{key}'")
            return key, name
        candidates = [key for key, columns in columns_of.items() if name in columns]
        if not candidates:
            raise PlannerError(f"unknown column '{name}'")
        if len(candidates) > 1:
            raise PlannerError(f"ambiguous column '{name}' in {candidates}; qualify it with a table alias")
        return candidates[0], name

    def _equi_pairs(self, condition: Any) -> list[tuple[Any, Any]]:
        from sqlglot import exp

        condition = self._unwrapped(condition)
        if isinstance(condition, exp.And):
            return self._equi_pairs(condition.this) + self._equi_pairs(condition.expression)
        if isinstance(condition, exp.EQ):
            left = self._unwrapped(condition.this)
            right = self._unwrapped(condition.expression)
            if isinstance(left, exp.Column) and isinstance(right, exp.Column):
                return [(left, right)]
        raise UnsupportedQueryError(f"only equality join conditions are supported, got: {condition.sql()}")

    def _projection(
        self,
        tree: Any,
        alias_map: dict[str, str],
        columns_of: dict[str, set[str]],
        left_key: str,
        right_key: str,
    ) -> tuple[str, dict[tuple[str, str], str], list[str]]:
        from sqlglot import exp

        side = {left_key: "l", right_key: "r"}
        output_map: dict[tuple[str, str], str] = {}
        output_names: list[str] = []
        parts: list[str] = []

        def register(key: str, column: str, name: str) -> None:
            output_map.setdefault((key, column), name)
            if name in output_names:
                raise UnsupportedQueryError("duplicate output column names; add aliases")
            output_names.append(name)

        for expression in tree.expressions:
            expression = self._unwrapped(expression)
            if isinstance(expression, exp.Star):
                if len(tree.expressions) != 1:
                    raise UnsupportedQueryError("SELECT * together with other columns is not supported")
                if columns_of.get(left_key, set()) & columns_of.get(right_key, set()):
                    raise UnsupportedQueryError(
                        "SELECT * with overlapping column names is not supported; list columns explicitly"
                    )
                for key in (left_key, right_key):
                    for column in self._table_columns_ordered(key):
                        register(key, column, column)
                        parts.append(f'{side[key]}.{quote_identifier(column)} AS {quote_identifier(column)}')
                continue
            if isinstance(expression, exp.Alias) and isinstance(expression.this, exp.Column):
                key, column = self._resolve_column(expression.this, alias_map, columns_of)
                register(key, column, expression.alias)
                parts.append(f'{side[key]}.{quote_identifier(column)} AS {quote_identifier(expression.alias)}')
                continue
            if isinstance(expression, exp.Column):
                key, column = self._resolve_column(expression, alias_map, columns_of)
                register(key, column, column)
                parts.append(f'{side[key]}.{quote_identifier(column)} AS {quote_identifier(column)}')
                continue
            raise UnsupportedQueryError(f"unsupported select expression: {expression.sql()}")
        if not output_names:
            raise UnsupportedQueryError("empty select list")
        return ", ".join(parts), output_map, output_names

    def _select_columns(
        self, tree: Any, alias_map: dict[str, str], columns_of: dict[str, set[str]]
    ) -> list[tuple[str, str]] | None:
        """For single-table queries: ``(column, output_name)`` pairs, or None for '*'."""
        from sqlglot import exp

        result: list[tuple[str, str]] = []
        for expression in tree.expressions:
            expression = self._unwrapped(expression)
            if isinstance(expression, exp.Star):
                if len(tree.expressions) != 1:
                    raise UnsupportedQueryError("SELECT * together with other columns is not supported")
                return None
            if isinstance(expression, exp.Alias) and isinstance(expression.this, exp.Column):
                _, column = self._resolve_column(expression.this, alias_map, columns_of)
                result.append((column, expression.alias))
                continue
            if isinstance(expression, exp.Column):
                _, column = self._resolve_column(expression, alias_map, columns_of)
                result.append((column, column))
                continue
            raise UnsupportedQueryError(f"unsupported select expression without join: {expression.sql()}")
        names = [name for _, name in result]
        if len(set(names)) != len(names):
            raise UnsupportedQueryError("duplicate output column names; add aliases")
        source_columns = [column for column, _ in result]
        if len(set(source_columns)) != len(source_columns):
            raise UnsupportedQueryError("selecting the same column twice is not supported yet")
        return result

    # -- query ------------------------------------------------------------- #

    def explain(self, sql: str) -> dict[str, Any]:
        """Return the parsed shape without executing (handy for tests and debugging)."""
        from sqlglot import exp

        tree = self._parse(sql)
        from_ = tree.args.get("from_")
        if from_ is None or not isinstance(from_.this, exp.Table):
            raise UnsupportedQueryError("FROM <table> is required")
        joins = tree.args.get("joins") or []
        return {
            "tables": [from_.this.name, *(join.this.name for join in joins)],
            "join_count": len(joins),
            "has_where": tree.args.get("where") is not None,
        }

    def _try_pipeline(self, sql: str, tree: Any, start: int) -> QueryResult | None:
        """Execute a fully colocated query through the fused/block executor."""
        from sqlglot import exp

        referenced: list[str] = []
        for table in tree.find_all(exp.Table):
            name = _table_key(table.name)
            if name not in self.tables:
                return None
            if name not in referenced:
                referenced.append(name)
        if not referenced:
            return None
        candidates = [self._live_coordinator(), *self.executor.nodes]
        seen: set[str] = set()
        for node in candidates:
            if node in seen:
                continue
            seen.add(node)
            if not self.executor.is_node_alive(node):
                continue
            if not all(
                self.executor.subset(subset_id).is_available_on(node)
                for name in referenced
                for subset_id in self.tables[name]
            ):
                continue
            output_id = self.executor.pipeline_query(
                {name: self.tables[name] for name in referenced}, sql, node
            )
            output = self.executor.subset(output_id)
            return QueryResult(
                subset_id=output_id,
                path=self.executor.files(output_id)[0],
                rows=int(output.rows or 0),
                tasks=tuple(self.executor.tasks[start:]),
            )
        return None

    def run(self, sql: str) -> QueryResult:
        from sqlglot import exp

        tree = self._parse(sql)
        start = len(self.executor.tasks)
        if self.pipeline:
            pipelined = self._try_pipeline(sql, tree, start)
            if pipelined is not None:
                return pipelined

        from_ = tree.args.get("from_")
        if from_ is None or not isinstance(from_.this, exp.Table):
            raise UnsupportedQueryError("FROM <table> is required")
        from_table = from_.this
        if from_table.args.get("db") or from_table.args.get("catalog"):
            raise UnsupportedQueryError("qualified table names are not supported")

        base_key = _table_key(from_table.name)
        if base_key not in self.tables:
            raise PlannerError(f"unknown table '{from_table.name}'")
        alias_map: dict[str, str] = {base_key: base_key, from_table.alias_or_name.lower(): base_key}
        joins = tree.args.get("joins") or []
        if joins:
            return self._run_joins(tree, from_table, joins, base_key, alias_map, start)
        return self._run_single(tree, base_key, alias_map, start)

    def _run_single(self, tree: Any, table_key: str, alias_map: dict[str, str], start: int) -> QueryResult:
        subset_ids = list(self.tables[table_key])
        columns_of = {table_key: self._columns(table_key)}
        where = tree.args.get("where")
        if where is not None:
            subset_ids = self._push_filter(subset_ids, where.this, alias_map, columns_of)
        order_items = self._order_items(tree)
        limit = self._limit_value(tree)
        if tree.args.get("group") is not None or self._has_aggregate(tree):
            return self._run_single_aggregate(
                tree, table_key, alias_map, columns_of, subset_ids, order_items, limit, start
            )
        selected = self._select_columns(tree, alias_map, columns_of)
        output_map: dict[tuple[str, str], str] = {}
        if selected is None:
            output_names = self._table_columns_ordered(table_key)
            for column in output_names:
                output_map[(table_key, column)] = column
        else:
            columns = [column for column, _ in selected]
            aliases = {column: alias for column, alias in selected}
            output_names = [alias for _, alias in selected]
            for column, alias in selected:
                output_map.setdefault((table_key, column), alias)
            subset_ids = self.executor.parallel_map(
                lambda subset_id: self.executor.project(subset_id, columns, aliases=aliases).outputs[0],
                subset_ids,
            )
        gather = self.executor.gather(subset_ids, self._live_coordinator())
        output_id = gather.outputs[0]
        order_by = self._resolve_order(order_items, alias_map, columns_of, output_names, output_map)
        output_id = self._postprocess(output_id, order_by, limit)
        output = self.executor.subset(output_id)
        return QueryResult(
            subset_id=output_id,
            path=self.executor.files(output_id)[0],
            rows=int(output.rows or 0),
            tasks=tuple(self.executor.tasks[start:]),
        )

    def _run_single_aggregate(
        self,
        tree: Any,
        table_key: str,
        alias_map: dict[str, str],
        columns_of: dict[str, set[str]],
        subset_ids: list[str],
        order_items: list[tuple[Any, bool]],
        limit: int | None,
        start: int,
    ) -> QueryResult:
        from sqlglot import exp

        group = tree.args.get("group")
        group_columns: list[str] = []
        if group is not None:
            for expression in group.expressions:
                expression = self._unwrapped(expression)
                if not isinstance(expression, exp.Column):
                    raise UnsupportedQueryError("GROUP BY supports plain columns only")
                key, column = self._resolve_column(expression, alias_map, columns_of)
                if key != table_key:
                    raise UnsupportedQueryError("GROUP BY must reference the query table")
                if column not in group_columns:
                    group_columns.append(column)

        select_items: list[tuple[str, str]] = []
        output_names: list[str] = []
        output_map: dict[tuple[str, str], str] = {}
        has_aggregate = False
        for expression in tree.expressions:
            current = self._unwrapped(expression)
            alias: str | None = None
            if isinstance(current, exp.Alias):
                alias = current.alias
                current = self._unwrapped(current.this)
            if isinstance(current, exp.Column):
                key, column = self._resolve_column(current, alias_map, columns_of)
                if key != table_key or column not in group_columns:
                    raise UnsupportedQueryError("every plain select column must appear in GROUP BY")
                name = alias or column
                select_items.append((quote_identifier(column), name))
                output_map.setdefault((key, column), name)
            elif isinstance(current, exp.AggFunc):
                has_aggregate = True
                rewritten = current.copy()
                for column in rewritten.find_all(exp.Column):
                    key, _ = self._resolve_column(column, alias_map, columns_of)
                    if key != table_key:
                        raise UnsupportedQueryError("aggregate must reference the query table")
                    column.set("table", None)
                    column.set("db", None)
                    column.set("catalog", None)
                expression_sql = rewritten.sql(dialect=self.dialect)
                name = alias or expression_sql
                select_items.append((expression_sql, name))
            else:
                raise UnsupportedQueryError(f"unsupported select expression: {current.sql()}")
            if name in output_names:
                raise UnsupportedQueryError("duplicate output column names; add aliases")
            output_names.append(name)
        if not has_aggregate:
            raise UnsupportedQueryError("GROUP BY without aggregates is not supported yet")

        gathered = self.executor.gather(subset_ids, self._live_coordinator()).outputs[0]
        aggregate = self.executor.aggregate(gathered, group_columns, select_items)
        output_id = aggregate.outputs[0]
        order_by = self._resolve_order(order_items, alias_map, columns_of, output_names, output_map)
        output_id = self._postprocess(output_id, order_by, limit)
        output = self.executor.subset(output_id)
        return QueryResult(
            subset_id=output_id,
            path=self.executor.files(output_id)[0],
            rows=int(output.rows or 0),
            tasks=tuple(self.executor.tasks[start:]),
        )

    def _push_filter(self, subset_ids: Sequence[str], predicate: Any, alias_map: dict[str, str], columns_of: dict[str, set[str]]) -> list[str]:
        from sqlglot import exp

        keys: set[str] = set()
        for column in predicate.find_all(exp.Column):
            key, _ = self._resolve_column(column, alias_map, columns_of)
            keys.add(key)
        if len(keys) != 1:
            raise UnsupportedQueryError("WHERE must reference exactly one table")
        rewritten = predicate.copy()
        for column in rewritten.find_all(exp.Column):
            column.set("table", None)
            column.set("db", None)
            column.set("catalog", None)
        predicate_sql = rewritten.sql(dialect=self.dialect)
        outputs = self.executor.parallel_map(
            lambda subset_id: self.executor.filter(subset_id, predicate_sql).outputs[0],
            subset_ids,
        )
        return outputs

    def _conjuncts(self, expression: Any) -> list[Any]:
        from sqlglot import exp

        expression = self._unwrapped(expression)
        if isinstance(expression, exp.And):
            return self._conjuncts(expression.this) + self._conjuncts(expression.expression)
        return [expression]

    def _referenced_tables(self, expression: Any, alias_map: dict[str, str], columns_of: dict[str, set[str]]) -> set[str]:
        from sqlglot import exp

        keys: set[str] = set()
        for column in expression.find_all(exp.Column):
            key, _ = self._resolve_column(column, alias_map, columns_of)
            keys.add(key)
        return keys

    def _unqualified_sql(self, expression: Any) -> str:
        from sqlglot import exp

        copy = expression.copy()
        for column in copy.find_all(exp.Column):
            column.set("table", None)
            column.set("db", None)
            column.set("catalog", None)
        return copy.sql(dialect=self.dialect)

    def _relation_sql(
        self,
        expression: Any,
        alias_map: dict[str, str],
        columns_of: dict[str, set[str]],
        col_map: dict[tuple[str, str], str],
    ) -> str:
        from sqlglot import exp

        copy = expression.copy()
        for column in copy.find_all(exp.Column):
            key, name = self._resolve_column(column, alias_map, columns_of)
            relation_name = col_map[(key, name)]
            column.set("this", exp.to_identifier(relation_name, quoted=True))
            column.set("table", None)
            column.set("db", None)
            column.set("catalog", None)
        return copy.sql(dialect=self.dialect)

    def _rule_join_strategy(self, left_rows: int | None, right_rows: int | None) -> str:
        threshold = self.broadcast_max_rows
        if (
            threshold is not None
            and left_rows is not None
            and right_rows is not None
            and min(left_rows, right_rows) <= threshold
        ):
            return "broadcast_left" if left_rows <= right_rows else "broadcast_right"
        return "shuffle"

    def _bloom_disjoint(
        self,
        small_id: str,
        big_id: str,
        small_keys: Sequence[str],
        big_keys: Sequence[str],
    ) -> bool:
        """True when Bloom filters prove the two subsets cannot join.

        Only pairs where both sides actually carry a Bloom sketch are inspected;
        missing/incompatible sketches conservatively mean "may match".
        """
        small_subset = self.executor.subset(small_id)
        big_subset = self.executor.subset(big_id)
        for small_key, big_key in zip(small_keys, big_keys):
            try:
                small_column = small_subset.column(small_key)
            except KeyError:
                small_column = None
            try:
                big_column = big_subset.column(big_key)
            except KeyError:
                big_column = None
            for subset, column in ((small_subset, small_column), (big_subset, big_column)):
                if (
                    column is not None
                    and column.null_count is not None
                    and subset.rows is not None
                    and column.null_count >= subset.rows
                ):
                    return True
            if small_column is None or big_column is None:
                continue
            if not small_column.bloom or not big_column.bloom:
                continue
            try:
                small_bloom = BloomFilter.from_base64(small_column.bloom)
                big_bloom = BloomFilter.from_base64(big_column.bloom)
                if (small_bloom.bits, small_bloom.hashes) != (
                    big_bloom.bits,
                    big_bloom.hashes,
                ):
                    continue
                if not small_bloom.overlaps(big_bloom):
                    return True
            except Exception:
                continue
        return False

    def _network_cost_ms(self, tasks: Sequence[dict[str, Any]]) -> float:
        """Network transfer estimate for candidate exchange tasks (ADR-007)."""
        if self.network_model is None:
            return 0.0
        total_ms = 0.0
        for task in tasks:
            source = task.get("source")
            target = task.get("target")
            nbytes = task.get("bytes_in")
            if not source or not target or source == target or nbytes is None:
                continue
            total_ms += float(self.network_model.transfer_ms(nbytes, source, target))
        return total_ms

    def _blocks(self, subset_ids: Sequence[str], node: str | None = None) -> int:
        total = 0
        for subset_id in subset_ids:
            counter = getattr(self.executor, "block_count", None)
            total += int(counter(subset_id, node)) if counter is not None else 1
        return total

    def _task_descriptors(
        self,
        left_ids: Sequence[str],
        right_ids: Sequence[str],
        left_rows: int | None,
        right_rows: int | None,
    ) -> dict[str, list[dict[str, Any]]]:
        """Candidate join strategies with the tasks each would create.

        Descriptors only use subset metadata known before execution (rows,
        bytes, locations, node count), so they match the cost model features.
        """
        candidates: dict[str, list[dict[str, Any]]] = {}
        threshold = self.broadcast_max_rows
        for side, ids, big_ids, side_rows in (
            ("left", left_ids, right_ids, left_rows),
            ("right", right_ids, left_ids, right_rows),
        ):
            if threshold is None or side_rows is None or side_rows > threshold:
                continue
            small = [self.executor.subset(subset_id) for subset_id in ids]
            target_nodes = sorted({self.executor.subset(subset_id).node for subset_id in big_ids})
            tasks: list[dict[str, Any]] = []
            for item in small:
                for node in target_nodes:
                    if not item.is_available_on(node):
                        tasks.append(
                            {
                                "kind": "replicate",
                                "rows_in": item.rows,
                                "bytes_in": item.bytes,
                                "n_inputs": 1,
                                "blocks": self._blocks([item.id]),
                                "source": item.node,
                                "target": node,
                            }
                        )
            by_node: dict[str, list[str]] = {}
            for subset_id in big_ids:
                by_node.setdefault(self.executor.subset(subset_id).node, []).append(subset_id)
            small_rows = sum((item.rows or 0) for item in small)
            small_bytes = sum((item.bytes or 0) for item in small)
            for node, big_node_ids in by_node.items():
                big = [self.executor.subset(subset_id) for subset_id in big_node_ids]
                tasks.append(
                    {
                        "kind": "join",
                        "rows_in": small_rows + sum((item.rows or 0) for item in big),
                        "bytes_in": small_bytes + sum((item.bytes or 0) for item in big),
                        "n_inputs": len(ids) + len(big_node_ids),
                        "blocks": self._blocks(ids) + self._blocks(big_node_ids, node),
                        "node": node,
                    }
                )
            candidates[f"broadcast_{side}"] = tasks

        tasks = []
        all_subsets = [self.executor.subset(subset_id) for subset_id in (*left_ids, *right_ids)]
        target_nodes = self.executor.nodes
        for item in all_subsets:
            for bucket in range(self.partitions):
                target = target_nodes[bucket % len(target_nodes)]
                tasks.append(
                    {
                        "kind": "shuffle",
                        "rows_in": (item.rows / self.partitions) if item.rows is not None else None,
                        "bytes_in": (item.bytes / self.partitions) if item.bytes is not None else None,
                        "n_inputs": 1,
                        "blocks": self._blocks([item.id]),
                        "source": item.node,
                        "target": target,
                    }
                )
        total_rows = sum((item.rows or 0) for item in all_subsets)
        total_bytes = sum((item.bytes or 0) for item in all_subsets)
        for bucket in range(self.partitions):
            node = target_nodes[bucket % len(target_nodes)]
            tasks.append(
                {
                    "kind": "join",
                    "rows_in": total_rows / self.partitions,
                    "bytes_in": total_bytes / self.partitions,
                    "n_inputs": len(left_ids) + len(right_ids),
                    "blocks": self._blocks(left_ids) + self._blocks(right_ids),
                    "node": node,
                }
            )
        candidates["shuffle"] = tasks
        return candidates

    def _choose_join_strategy(
        self,
        left_ids: Sequence[str],
        right_ids: Sequence[str],
        left_rows: int | None,
        right_rows: int | None,
    ) -> str:
        rule_choice = self._rule_join_strategy(left_rows, right_rows)
        decision: dict[str, Any] = {
            "left_rows": left_rows,
            "right_rows": right_rows,
            "rule": rule_choice,
        }
        if self.cost_model is None:
            decision.update({"chosen": rule_choice, "source": "rule"})
            self.decisions.append(decision)
            return rule_choice

        try:
            candidates = self._task_descriptors(left_ids, right_ids, left_rows, right_rows)
            parallel = self.executor.max_workers > 1
            nodes = len(self.executor.nodes)
            predicted_compute: dict[str, float] = {}
            predicted_network: dict[str, float] = {}
            def predict_task(task: Mapping[str, Any]) -> float:
                kwargs: dict[str, Any] = {
                    "parallel": parallel,
                    "nodes": nodes,
                    "n_inputs": int(task.get("n_inputs", 1)),
                }
                if getattr(self.cost_model, "supports_runtime_features", False):
                    kwargs["threads"] = getattr(self.executor, "duckdb_threads", None)
                    kwargs["workers"] = getattr(self.executor, "max_workers", None)
                    kwargs["memory_mb"] = getattr(
                        self.executor, "duckdb_memory_limit_mb", None
                    )
                    kwargs["blocks"] = task.get("blocks")
                return float(
                    self.cost_model.predict_task(
                        str(task["kind"]),
                        task.get("rows_in"),
                        task.get("bytes_in"),
                        **kwargs,
                    )
                )

            for name, tasks in candidates.items():
                predicted_compute[name] = sum(predict_task(task) for task in tasks)
                predicted_network[name] = self._network_cost_ms(tasks)
            predicted_total = {
                name: predicted_compute[name] + predicted_network[name]
                for name in candidates
            }
            chosen = min(predicted_total, key=predicted_total.get)
            decision.update(
                {
                    "chosen": chosen,
                    "source": "cost_model",
                    "predicted_ms": predicted_compute,
                    "predicted_network_ms": predicted_network,
                    "predicted_total_ms": predicted_total,
                    "used_network": self.network_model is not None,
                }
            )
            self.decisions.append(decision)
            return chosen
        except Exception as exc:  # fall back to the deterministic rule
            decision.update(
                {
                    "chosen": rule_choice,
                    "source": "rule_fallback",
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
            self.decisions.append(decision)
            return rule_choice

    def _execute_join(
        self,
        left_ids: Sequence[str],
        right_ids: Sequence[str],
        on_sql: str,
        projection: str,
        left_keys: Sequence[str],
        right_keys: Sequence[str],
    ) -> list[str]:
        """Run one join step: chosen broadcast side or shuffle of both sides."""
        left_rows = self._rows(left_ids)
        right_rows = self._rows(right_ids)
        strategy = self._choose_join_strategy(left_ids, right_ids, left_rows, right_rows)
        if strategy.startswith("broadcast_"):
            small_is_left = strategy.endswith("_left")
            small_ids = left_ids if small_is_left else right_ids
            big_ids = right_ids if small_is_left else left_ids
            small_key_columns = left_keys if small_is_left else right_keys
            big_key_columns = right_keys if small_is_left else left_keys
            by_node: dict[str, list[str]] = {}
            for subset_id in big_ids:
                by_node.setdefault(self.executor.subset(subset_id).node, []).append(subset_id)

            active_by_node: dict[str, list[str]] = {}
            for node, big_node_ids in by_node.items():
                active = [
                    subset_id
                    for subset_id in small_ids
                    if not all(
                        self._bloom_disjoint(
                            subset_id,
                            big_subset_id,
                            small_key_columns,
                            big_key_columns,
                        )
                        for big_subset_id in big_node_ids
                    )
                ]
                if active:
                    active_by_node[node] = active
            if not active_by_node:
                # The Bloom-pruned join is provably empty. Keep one normal
                # execution path instead of returning no relation here.
                active_by_node = {node: list(small_ids) for node in by_node}

            for node, active_small_ids in active_by_node.items():
                for subset_id in active_small_ids:
                    if not self.executor.subset(subset_id).is_available_on(node):
                        self.executor.replicate(subset_id, node)

            def join_on_node(item: tuple[str, list[str]]) -> str:
                node, big_node_ids = item
                active_small_ids = active_by_node[node]
                if small_is_left:
                    task = self.executor.join(
                        active_small_ids, big_node_ids, on_sql, node, projection=projection
                    )
                else:
                    task = self.executor.join(
                        big_node_ids, active_small_ids, on_sql, node, projection=projection
                    )
                return task.outputs[0]

            items = [
                (node, big_node_ids)
                for node, big_node_ids in by_node.items()
                if node in active_by_node
            ]
            return self.executor.parallel_map(join_on_node, items)

        left_partitions: dict[int, list[str]] = {}
        right_partitions: dict[int, list[str]] = {}
        for subset_id in left_ids:
            for task in self.executor.shuffle(subset_id, left_keys, self.partitions):
                left_partitions.setdefault(int(task.details["bucket"]), []).append(task.outputs[0])
        for subset_id in right_ids:
            for task in self.executor.shuffle(subset_id, right_keys, self.partitions):
                right_partitions.setdefault(int(task.details["bucket"]), []).append(task.outputs[0])
        buckets = sorted(set(left_partitions) & set(right_partitions))

        def join_bucket(bucket: int) -> str:
            node = self.executor.subset(left_partitions[bucket][0]).node
            task = self.executor.join(
                left_partitions[bucket], right_partitions[bucket], on_sql, node, projection=projection
            )
            return task.outputs[0]

        outputs = self.executor.parallel_map(join_bucket, buckets)
        if not outputs:
            raise PlannerError("join produced no tasks")
        return outputs

    def _run_joins(
        self,
        tree: Any,
        from_table: Any,
        joins: list[Any],
        base_key: str,
        alias_map: dict[str, str],
        start: int,
    ) -> QueryResult:
        from sqlglot import exp

        tables: list[tuple[str, Any]] = [(base_key, from_table)]
        used = {base_key}
        for join in joins:
            kind = (join.kind or "").upper()
            side = (join.args.get("side") or "").upper()
            if kind not in ("", "INNER") or side not in ("",):
                raise UnsupportedQueryError(f"only INNER JOIN is supported, got {side} {kind}".strip())
            if not isinstance(join.this, exp.Table):
                raise UnsupportedQueryError("JOIN must reference a single table")
            table = join.this
            if table.args.get("db") or table.args.get("catalog"):
                raise UnsupportedQueryError("qualified table names are not supported")
            key = _table_key(table.name)
            if key not in self.tables:
                raise PlannerError(f"unknown table '{table.name}'")
            if key in used:
                raise UnsupportedQueryError("joining the same table twice (self-join) is not supported yet")
            alias = table.alias_or_name.lower()
            existing = alias_map.get(alias)
            if existing is not None and existing != key:
                raise PlannerError(f"table alias '{alias}' is ambiguous")
            alias_map[key] = key
            alias_map[alias] = key
            tables.append((key, table))
            used.add(key)

        order_keys = [key for key, _ in tables]
        aliases = {key: table.alias_or_name.lower() for key, table in tables}
        columns_of = {key: self._columns(key) for key in order_keys}
        columns_ordered = {key: self._table_columns_ordered(key) for key in order_keys}

        pushed: dict[str, list[str]] = {key: [] for key in order_keys}
        residual: list[Any] = []
        where = tree.args.get("where")
        if where is not None:
            for conjunct in self._conjuncts(where.this):
                keys = self._referenced_tables(conjunct, alias_map, columns_of)
                if len(keys) == 1:
                    pushed[next(iter(keys))].append(self._unqualified_sql(conjunct))
                else:
                    residual.append(conjunct)
        table_ids: dict[str, list[str]] = {key: list(self.tables[key]) for key in order_keys}
        for key in order_keys:
            if pushed[key]:
                predicate_sql = " AND ".join(f"({part})" for part in pushed[key])
                table_ids[key] = self.executor.parallel_map(
                    lambda subset_id: self.executor.filter(subset_id, predicate_sql).outputs[0],
                    table_ids[key],
                )

        relation_ids = list(table_ids[base_key])
        relation_cols = list(columns_ordered[base_key])
        col_map: dict[tuple[str, str], str] = {
            (base_key, column): column for column in columns_ordered[base_key]
        }
        joined = {base_key}

        for index, join in enumerate(joins, start=1):
            right_key, _ = tables[index]
            on = join.args.get("on")
            if on is None:
                raise UnsupportedQueryError("JOIN without ON is not supported")
            left_keys: list[str] = []
            right_keys: list[str] = []
            on_parts: list[str] = []
            for first, second in self._equi_pairs(on):
                key_a, col_a = self._resolve_column(first, alias_map, columns_of)
                key_b, col_b = self._resolve_column(second, alias_map, columns_of)
                if key_a == right_key and key_b in joined:
                    left_col, right_col = col_map[(key_b, col_b)], col_a
                elif key_b == right_key and key_a in joined:
                    left_col, right_col = col_map[(key_a, col_a)], col_b
                else:
                    raise UnsupportedQueryError("join condition must connect the joined table with an earlier one")
                left_keys.append(left_col)
                right_keys.append(right_col)
                on_parts.append(f"l.{quote_identifier(left_col)} = r.{quote_identifier(right_col)}")
            if not left_keys:
                raise UnsupportedQueryError("join condition must contain an equality")
            on_sql = " AND ".join(on_parts)

            new_cols = list(relation_cols)
            rename: dict[str, str] = {}
            alias = aliases[right_key]
            for column in columns_ordered[right_key]:
                candidate = column if column not in new_cols else f"{alias}__{column}"
                while candidate in new_cols:
                    candidate += "_"
                rename[column] = candidate
                new_cols.append(candidate)
            projection_parts = [f"l.{quote_identifier(name)} AS {quote_identifier(name)}" for name in relation_cols]
            projection_parts += [
                f"r.{quote_identifier(column)} AS {quote_identifier(rename[column])}"
                for column in columns_ordered[right_key]
            ]
            projection = ", ".join(projection_parts)
            if self.salt_factor > 1 and self.measure_skew:
                for subset_id in relation_ids:
                    self.executor.measure_stats(subset_id, list(dict.fromkeys(left_keys)))
            right_rows = self._rows(table_ids[right_key])
            skewed = self._skewed(relation_ids, left_keys)
            imbalance_gain = self._imbalance_gain(relation_ids)
            salted = (
                self.salt_factor > 1
                and right_rows is not None
                and self.broadcast_max_rows is not None
                and right_rows <= self.broadcast_max_rows
                and skewed
                and imbalance_gain >= self.salt_min_gain
            )
            self.salt_decisions.append(
                {
                    "join": index,
                    "left_rows": self._rows(relation_ids),
                    "right_rows": right_rows,
                    "salt_factor": self.salt_factor,
                    "measure_skew": self.measure_skew,
                    "skew_threshold": self.skew_threshold,
                    "skewed": skewed,
                    "imbalance_gain": imbalance_gain,
                    "salt_min_gain": self.salt_min_gain,
                    "salted": salted,
                }
            )
            if salted:
                salted_ids = self.executor.parallel_map(
                    lambda subset_id: self.executor.derive(
                        subset_id,
                        [
                            "*",
                            f'CAST((row_number() OVER ()) % {self.salt_factor} AS INTEGER) AS "__salt"',
                        ],
                    ).outputs[0],
                    relation_ids,
                )
                salted_partitions: dict[int, list[str]] = {}
                for subset_id in salted_ids:
                    for task in self.executor.shuffle(
                        subset_id, ["__salt"], self.partitions, by_hash=False
                    ):
                        salted_partitions.setdefault(int(task.details["bucket"]), []).append(task.outputs[0])

                def join_salt_bucket(bucket: int) -> list[str]:
                    return self._execute_join(
                        salted_partitions[bucket],
                        table_ids[right_key],
                        on_sql,
                        projection,
                        left_keys,
                        right_keys,
                    )

                salt_results = self.executor.parallel_map(join_salt_bucket, sorted(salted_partitions))
                relation_ids = [output for group in salt_results for output in group]
            else:
                relation_ids = self._execute_join(
                    relation_ids, table_ids[right_key], on_sql, projection, left_keys, right_keys
                )
            for column in columns_ordered[right_key]:
                col_map[(right_key, column)] = rename[column]
            relation_cols = new_cols
            joined.add(right_key)

        if residual:
            predicate_sql = " AND ".join(
                f"({self._relation_sql(conjunct, alias_map, columns_of, col_map)})" for conjunct in residual
            )
            relation_ids = self.executor.parallel_map(
                lambda subset_id: self.executor.filter(subset_id, predicate_sql).outputs[0],
                relation_ids,
            )

        return self._finish_relation(tree, relation_ids, relation_cols, col_map, alias_map, columns_of, start)

    def _finish_relation(
        self,
        tree: Any,
        relation_ids: list[str],
        relation_cols: list[str],
        col_map: dict[tuple[str, str], str],
        alias_map: dict[str, str],
        columns_of: dict[str, set[str]],
        start: int,
    ) -> QueryResult:
        from sqlglot import exp

        order_items = self._order_items(tree)
        limit = self._limit_value(tree)
        group = tree.args.get("group")
        if group is not None or self._has_aggregate(tree):
            group_pairs: list[tuple[str, str]] = []
            if group is not None:
                for expression in group.expressions:
                    expression = self._unwrapped(expression)
                    if not isinstance(expression, exp.Column):
                        raise UnsupportedQueryError("GROUP BY supports plain columns only")
                    key, column = self._resolve_column(expression, alias_map, columns_of)
                    if (key, column) not in group_pairs:
                        group_pairs.append((key, column))
            group_rel = [col_map[pair] for pair in group_pairs]
            select_items: list[tuple[str, str]] = []
            output_names: list[str] = []
            output_map: dict[tuple[str, str], str] = {}
            has_aggregate = False
            for expression in tree.expressions:
                current = self._unwrapped(expression)
                alias: str | None = None
                if isinstance(current, exp.Alias):
                    alias = current.alias
                    current = self._unwrapped(current.this)
                if isinstance(current, exp.Column):
                    key, column = self._resolve_column(current, alias_map, columns_of)
                    if (key, column) not in group_pairs:
                        raise UnsupportedQueryError("every plain select column must appear in GROUP BY")
                    name = alias or column
                    select_items.append((quote_identifier(col_map[(key, column)]), name))
                    output_map.setdefault((key, column), name)
                elif isinstance(current, exp.AggFunc):
                    has_aggregate = True
                    rewritten = current.copy()
                    for column_node in rewritten.find_all(exp.Column):
                        key, col = self._resolve_column(column_node, alias_map, columns_of)
                        column_node.set("this", exp.to_identifier(col_map[(key, col)], quoted=True))
                        column_node.set("table", None)
                        column_node.set("db", None)
                        column_node.set("catalog", None)
                    expression_sql = rewritten.sql(dialect=self.dialect)
                    name = alias or expression_sql
                    select_items.append((expression_sql, name))
                else:
                    raise UnsupportedQueryError(f"unsupported select expression: {current.sql()}")
                if name in output_names:
                    raise UnsupportedQueryError("duplicate output column names; add aliases")
                output_names.append(name)
            if not has_aggregate:
                raise UnsupportedQueryError("GROUP BY without aggregates is not supported yet")
            gathered = self.executor.gather(relation_ids, self._live_coordinator()).outputs[0]
            aggregate = self.executor.aggregate(gathered, group_rel, select_items)
            output_id = aggregate.outputs[0]
            order_by = self._resolve_order(order_items, alias_map, columns_of, output_names, output_map)
            output_id = self._postprocess(output_id, order_by, limit)
            output = self.executor.subset(output_id)
            return QueryResult(
                subset_id=output_id,
                path=self.executor.files(output_id)[0],
                rows=int(output.rows or 0),
                tasks=tuple(self.executor.tasks[start:]),
            )

        output_names: list[str] = []
        output_map: dict[tuple[str, str], str] = {}
        select_columns: list[str] = []
        aliases_map: dict[str, str] = {}
        star = len(tree.expressions) == 1 and isinstance(self._unwrapped(tree.expressions[0]), exp.Star)
        if star:
            output_names = list(relation_cols)
            for pair, name in col_map.items():
                output_map[pair] = name
        else:
            for expression in tree.expressions:
                current = self._unwrapped(expression)
                alias: str | None = None
                if isinstance(current, exp.Alias):
                    alias = current.alias
                    current = self._unwrapped(current.this)
                if not isinstance(current, exp.Column):
                    raise UnsupportedQueryError(f"unsupported select expression: {current.sql()}")
                key, column = self._resolve_column(current, alias_map, columns_of)
                relation_name = col_map[(key, column)]
                name = alias or column
                if name in output_names:
                    raise UnsupportedQueryError("duplicate output column names; add aliases")
                if relation_name in select_columns:
                    raise UnsupportedQueryError("selecting the same column twice is not supported yet")
                output_names.append(name)
                output_map.setdefault((key, column), name)
                select_columns.append(relation_name)
                aliases_map[relation_name] = name
            relation_ids = self.executor.parallel_map(
                lambda subset_id: self.executor.project(subset_id, select_columns, aliases=aliases_map).outputs[0],
                relation_ids,
            )
        gathered = self.executor.gather(relation_ids, self._live_coordinator())
        output_id = gathered.outputs[0]
        order_by = self._resolve_order(order_items, alias_map, columns_of, output_names, output_map)
        output_id = self._postprocess(output_id, order_by, limit)
        output = self.executor.subset(output_id)
        return QueryResult(
            subset_id=output_id,
            path=self.executor.files(output_id)[0],
            rows=int(output.rows or 0),
            tasks=tuple(self.executor.tasks[start:]),
        )
