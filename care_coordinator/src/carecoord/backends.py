"""Data-access backends that execute the Unity Catalog functions with bound parameters.

* ``SparkBackend``: notebooks and jobs (uses the active Spark session).
* ``StatementExecutionBackend``: anywhere without Spark, such as Model Serving or Databricks Apps
  (uses a SQL warehouse through the Statement Execution API).

Values are always passed as named parameter markers, never concatenated into SQL.
"""

import datetime as dt
import re
import time
from typing import Any, Dict, List, Optional


def _ident(*parts: str) -> str:
    for p in parts:
        if not re.fullmatch(r"[A-Za-z0-9_]+", p or ""):
            raise ValueError(f"Invalid identifier: {p!r}")
    return ".".join(f"`{p}`" for p in parts)


def _jsonable(v: Any) -> Any:
    if isinstance(v, (dt.datetime, dt.date)):
        return v.isoformat()
    return v


class Backend:
    """Interface: call a UC table function and book a slot."""

    def __init__(self, catalog: str, schema: str):
        self.catalog, self.schema = catalog, schema

    def fq(self, name: str) -> str:
        return _ident(self.catalog, self.schema, name)

    def function_sql(self, name: str, params: Dict[str, Any], types: Optional[Dict[str, str]] = None) -> str:
        types = types or {}
        args = ", ".join(f"CAST(:{k} AS {types[k]})" if k in types else f":{k}" for k in params)
        return f"SELECT * FROM {self.fq(name)}({args})"

    def book_sql(self) -> str:
        return (f"UPDATE {self.fq('appointments')} SET status = 'booked', patient_id = :patient_id, reason = :reason "
                f"WHERE slot_id = :slot_id AND status = 'open'")

    def call_function(self, name: str, params: Dict[str, Any], types: Optional[Dict[str, str]] = None) -> List[dict]:
        raise NotImplementedError

    def book_slot(self, slot_id: str, patient_id: str, reason: str) -> bool:
        raise NotImplementedError

    def select_all(self, table: str) -> List[dict]:
        raise NotImplementedError


class SparkBackend(Backend):
    def __init__(self, spark, catalog: str, schema: str):
        super().__init__(catalog, schema)
        self.spark = spark

    def call_function(self, name, params, types=None):
        rows = self.spark.sql(self.function_sql(name, params, types), args=params).collect()
        return [{k: _jsonable(v) for k, v in r.asDict().items()} for r in rows]

    def book_slot(self, slot_id, patient_id, reason):
        res = self.spark.sql(self.book_sql(), args={"slot_id": slot_id, "patient_id": patient_id, "reason": reason}).collect()
        return bool(res) and int(res[0]["num_affected_rows"]) == 1

    def select_all(self, table):
        return [{k: _jsonable(v) for k, v in r.asDict().items()} for r in self.spark.table(self.fq(table)).collect()]


class StatementExecutionBackend(Backend):
    def __init__(self, warehouse_id: str, catalog: str, schema: str, workspace_client=None):
        super().__init__(catalog, schema)
        from databricks.sdk import WorkspaceClient

        self.w = workspace_client or WorkspaceClient()
        self.warehouse_id = warehouse_id

    def _execute(self, sql: str, params: Dict[str, Any]):
        from databricks.sdk.service.sql import StatementParameterListItem, StatementState

        resp = self.w.statement_execution.execute_statement(
            statement=sql, warehouse_id=self.warehouse_id, wait_timeout="30s",
            parameters=[StatementParameterListItem(name=k, value=None if v is None else str(v)) for k, v in params.items()],
        )
        while resp.status.state in (StatementState.PENDING, StatementState.RUNNING):
            time.sleep(1)
            resp = self.w.statement_execution.get_statement(resp.statement_id)
        if resp.status.state != StatementState.SUCCEEDED:
            raise RuntimeError(f"Statement failed: {resp.status.error}")
        cols = [c.name for c in resp.manifest.schema.columns]
        return [dict(zip(cols, row)) for row in (resp.result.data_array or [])] if resp.result else []

    def call_function(self, name, params, types=None):
        return self._execute(self.function_sql(name, params, types), params)

    def book_slot(self, slot_id, patient_id, reason):
        rows = self._execute(self.book_sql(), {"slot_id": slot_id, "patient_id": patient_id, "reason": reason})
        return bool(rows) and int(rows[0]["num_affected_rows"]) == 1

    def select_all(self, table):
        import json

        rows = self._execute(f"SELECT * FROM {self.fq(table)}", {})
        for r in rows:  # arrays arrive as JSON strings
            for k, v in r.items():
                if isinstance(v, str) and v.startswith("["):
                    try:
                        r[k] = json.loads(v)
                    except ValueError:
                        pass
        return rows
