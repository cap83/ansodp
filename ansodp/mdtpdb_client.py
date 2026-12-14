"""Minimal Arrow Flight client for mdtpdb: login, do_put ingest, SQL query, health.

Mirrors the protocol used by mdtpdb's own ``MdtpFlightClient``: a session is
opened by the ``login`` action and its id/token travel as middleware headers.
Requires pyarrow at runtime.
"""

from __future__ import annotations

import json
from typing import Any
from urllib.parse import urlparse


def _flight():
    try:
        import pyarrow.flight as flight
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise RuntimeError("mdtpdb client needs pyarrow: pip install pyarrow") from exc
    return flight


class _SessionMiddleware:
    def __init__(self, factory: "_SessionFactory") -> None:
        self.factory = factory

    def sending_headers(self):
        headers = {}
        if self.factory.session_id:
            headers["session-id"] = self.factory.session_id
        if self.factory.session_token:
            headers["session-token"] = self.factory.session_token
        return headers

    def received_headers(self, headers):
        pass

    def call_completed(self, exception):
        pass


class _SessionFactory:
    def __init__(self) -> None:
        self.session_id: str | None = None
        self.session_token: str | None = None

    def start_call(self, info):
        return _SessionMiddleware(self)


class MdtpdbClient:
    """One Flight connection to one mdtpdb node."""

    def __init__(self, uri: str) -> None:
        flight = _flight()
        self.uri = uri
        self._factory = _SessionFactory()
        self.client = flight.FlightClient(uri, middleware=[self._factory])

    def login(
        self,
        user: str,
        password: str,
        *,
        database: str | None = None,
        schema: str | None = None,
    ) -> str:
        flight = _flight()
        payload: dict[str, Any] = {"user": user, "password": password}
        if database is not None:
            payload["database"] = database
        if schema is not None:
            payload["schema"] = schema
        result = next(self.client.do_action(flight.Action("login", json.dumps(payload).encode())))
        raw = result.body.to_pybytes().decode()
        data = json.loads(raw)
        if isinstance(data, dict) and data.get("session_id"):
            self._factory.session_id = str(data["session_id"])
            self._factory.session_token = data.get("session_token")
        else:
            self._factory.session_id = raw
            self._factory.session_token = None
        return self._factory.session_id or ""

    def put(
        self,
        table: Any,
        name: str,
        *,
        database: str | None = None,
        schema: str | None = None,
        mode: str = "append",
    ) -> dict[str, Any]:
        flight = _flight()
        payload: dict[str, Any] = {"table": name, "mode": mode}
        if database is not None:
            payload["database"] = database
        if schema is not None:
            payload["schema"] = schema
        descriptor = flight.FlightDescriptor.for_command(json.dumps(payload).encode())
        writer, reader = self.client.do_put(descriptor, table.schema)
        metadata = None
        try:
            writer.write_table(table)
            writer.done_writing()
            metadata = reader.read()
        finally:
            writer.close()
        raw = metadata.to_pybytes() if metadata is not None else b""
        return json.loads(raw or b"{}")

    def query(self, sql: str) -> Any:
        flight = _flight()
        info = self.client.get_flight_info(flight.FlightDescriptor.for_command(sql.encode()))
        endpoint = info.endpoints[0]
        return self.client.do_get(endpoint.ticket).read_all()

    def action(self, name: str, payload: dict[str, Any] | None = None) -> Any:
        """Call a Flight action and decode its first JSON result."""
        flight = _flight()
        body = json.dumps(payload).encode() if payload is not None else b""
        result = next(self.client.do_action(flight.Action(name, body)))
        raw = result.body.to_pybytes()
        return json.loads(raw or b"{}")

    def health(self) -> dict[str, Any]:
        flight = _flight()
        result = next(self.client.do_action(flight.Action("health", b"")))
        return json.loads(result.body.to_pybytes() or b"{}")

    # -- ai-methods node API ---------------------------------------------- #

    def ensure_database(self, name: str, location: str | None = None) -> Any:
        payload: dict[str, Any] = {"name": name}
        if location is not None:
            payload["location"] = location
        return self.action("ensure_database", payload)

    def list_tables(self, database: str | None = None, schema: str | None = None) -> Any:
        payload = {}
        if database is not None:
            payload["database"] = database
        if schema is not None:
            payload["schema"] = schema
        return self.action("list_tables", payload)

    def table_parts(
        self,
        database: str | None = None,
        schema: str | None = None,
        table: str | None = None,
        limit: int | None = None,
    ) -> Any:
        payload = {}
        for key, value in (("database", database), ("schema", schema), ("table", table), ("limit", limit)):
            if value is not None:
                payload[key] = value
        return self.action("table_parts", payload)

    def table_stats(
        self,
        database: str,
        schema: str,
        table: str,
        *,
        columns: list[str] | None = None,
        sample_rows: int | None = None,
    ) -> Any:
        payload: dict[str, Any] = {"database": database, "schema": schema, "table": table}
        if columns is not None:
            payload["columns"] = columns
        if sample_rows is not None:
            payload["sample_rows"] = sample_rows
        return self.action("table_stats", payload)

    def materialize(
        self,
        database: str,
        schema: str,
        table: str,
        sql: str,
        *,
        mode: str = "create",
    ) -> Any:
        return self.action(
            "materialize",
            {"database": database, "schema": schema, "table": table, "sql": sql, "mode": mode},
        )

    def execute_fragment(self, sql: str) -> Any:
        return self.action("execute_fragment", {"sql": sql})

    def copy_table(self, payload: dict[str, Any]) -> Any:
        return self.action("copy_table", payload)

    def register_folder(
        self,
        table: str,
        location: str,
        *,
        database: str | None = None,
        schema: str | None = None,
        tags: list[str] | None = None,
    ) -> Any:
        payload: dict[str, Any] = {"table": table, "location": location}
        if database is not None:
            payload["database"] = database
        if schema is not None:
            payload["schema"] = schema
        if tags is not None:
            payload["tags"] = tags
        return self.action("register_folder", payload)

    def list_partitions(
        self, database: str | None = None, schema: str | None = None, table: str | None = None
    ) -> Any:
        payload = {}
        for key, value in (("database", database), ("schema", schema), ("table", table)):
            if value is not None:
                payload[key] = value
        return self.action("list_partitions", payload)

    def add_partition(
        self,
        database: str,
        schema: str,
        table: str,
        name: str,
        *,
        lower: Any = None,
        upper: Any = None,
        values: Any = None,
    ) -> Any:
        payload: dict[str, Any] = {"database": database, "schema": schema, "table": table, "name": name}
        if lower is not None:
            payload["lower"] = lower
        if upper is not None:
            payload["upper"] = upper
        if values is not None:
            payload["values"] = values
        return self.action("add_partition", payload)

    def drop_partition(self, database: str, schema: str, table: str, name: str) -> Any:
        return self.action(
            "drop_partition", {"database": database, "schema": schema, "table": table, "name": name}
        )

    def detach_partition(self, database: str, schema: str, table: str, name: str, target: str) -> Any:
        return self.action(
            "detach_partition",
            {"database": database, "schema": schema, "table": table, "name": name, "target": target},
        )

    def logout(self) -> None:
        flight = _flight()
        session_id = self._factory.session_id
        if not session_id:
            return
        for _ in self.client.do_action(flight.Action("logout", session_id.encode())):
            pass
        self._factory.session_id = None
        self._factory.session_token = None

    def close(self) -> None:
        try:
            self.logout()
        finally:
            self.client.close()


def flight_uri(host: str, port: int = 8815) -> str:
    return f"grpc://{host}:{port}"


def pg_dsn(host: str, port: int, database: str, user: str, password: str) -> str:
    return f"postgresql://{user}:{password}@{host}:{port}/{database}"
