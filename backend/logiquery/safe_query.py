"""The single path from the agent to the database.

Defence in depth. A query has to get past all three layers:
  1. validate_sql(): parse with sqlglot and allow only one read-only SELECT
     over allow-listed tables, with no dangerous functions. We then run the
     SQL that sqlglot regenerates, never the raw text, so comments and
     anything the parser did not understand are dropped.
  2. Every query runs in a READ ONLY transaction with its own statement
     timeout, and has a row cap.
  3. The logiquery_ro Postgres role (db/roles.sql) can only SELECT the
     allow-listed tables, so even a bug in layers 1-2 cannot change data.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

import psycopg
import sqlglot
from sqlglot import exp
from sqlglot.errors import SqlglotError

from .db import connect_ro, log_path
from .schema_docs import allowed_tables

DEFAULT_ROW_LIMIT = 1000
DEFAULT_TIMEOUT_MS = 5000

# Statement types that must never appear anywhere in the tree (including inside CTEs).
# getattr keeps this working across sqlglot versions that rename a class.
_FORBIDDEN_NODE_NAMES = (
    "Insert", "Update", "Delete", "Merge", "Create", "Drop", "Alter", "AlterTable",
    "TruncateTable", "Command", "Copy", "Grant", "Revoke", "Set", "Transaction",
    "Commit", "Rollback", "Use", "Into", "Lock", "LoadData", "Pragma",
)
_FORBIDDEN_NODES = tuple(
    cls for name in _FORBIDDEN_NODE_NAMES if isinstance(cls := getattr(exp, name, None), type)
)

# Functions that read files, sleep, change settings, touch sequences, or run
# SQL from a string (which would bypass the table checks below).
_BLOCKED_FUNCTION_PREFIXES = ("pg_", "lo_", "dblink")
_BLOCKED_FUNCTIONS = {
    "set_config", "current_setting", "nextval", "setval", "currval", "lastval",
    "query_to_xml", "query_to_xml_and_xmlschema", "query_to_xmlschema",
    "cursor_to_xml", "table_to_xml", "schema_to_xml", "database_to_xml",
    "txid_current", "version",
}


class UnsafeQueryError(ValueError):
    """The query was rejected before reaching the database."""


@dataclass
class QueryResult:
    ok: bool
    submitted_sql: str
    executed_sql: str | None = None
    columns: list[str] = field(default_factory=list)
    rows: list[tuple[Any, ...]] = field(default_factory=list)
    truncated: bool = False
    error_kind: str | None = None  # rejected | timeout | db_error | connection
    error: str | None = None
    elapsed_ms: float = 0.0

    @property
    def row_count(self) -> int:
        return len(self.rows)


def _function_name(node: exp.Func) -> str:
    if isinstance(node, exp.Anonymous):
        return str(node.this).lower()
    return node.sql_name().lower()


def _apply_row_limit(root: exp.Query, row_limit: int) -> exp.Query:
    """Cap the rows returned. Asks for row_limit + 1 so truncation can be detected."""
    existing = root.args.get("limit") if isinstance(root, exp.Select) else None
    if isinstance(existing, exp.Limit):
        value = existing.expression
        if isinstance(value, exp.Literal) and value.is_int and int(value.this) <= row_limit:
            return root  # the query's own LIMIT is already within the cap
    if isinstance(root, exp.Select) and (existing is None or isinstance(existing, exp.Limit)):
        return root.limit(row_limit + 1)
    # UNION, FETCH FIRST, or a non-literal LIMIT: wrap the whole query instead.
    return exp.select("*").from_(root.subquery("capped")).limit(row_limit + 1)


def validate_sql(sql_text: str, row_limit: int = DEFAULT_ROW_LIMIT) -> str:
    """Return safe, row-capped SQL to execute, or raise UnsafeQueryError."""
    if not sql_text or not sql_text.strip():
        raise UnsafeQueryError("Empty query.")
    try:
        statements = [s for s in sqlglot.parse(sql_text, read="postgres") if s is not None]
    except SqlglotError as e:
        raise UnsafeQueryError(f"Could not parse SQL: {e}") from e

    if len(statements) != 1:
        raise UnsafeQueryError(f"Exactly one statement is allowed, got {len(statements)}.")
    root = statements[0]
    if not isinstance(root, exp.Query):
        raise UnsafeQueryError(f"Only SELECT queries are allowed, got {root.key.upper()}.")

    for node in root.walk():
        if isinstance(node, _FORBIDDEN_NODES):
            raise UnsafeQueryError(f"{node.key.upper()} is not allowed; only read-only SELECT queries.")

    for func in root.find_all(exp.Func):
        name = _function_name(func)
        if name.startswith(_BLOCKED_FUNCTION_PREFIXES) or name in _BLOCKED_FUNCTIONS:
            raise UnsafeQueryError(f"Function {name}() is not allowed.")

    allowed = allowed_tables()
    cte_names = {cte.alias_or_name.lower() for cte in root.find_all(exp.CTE)}
    for table in root.find_all(exp.Table):
        if isinstance(table.this, exp.Func):  # e.g. FROM generate_series(...), already checked above
            continue
        name, schema, catalog = table.name.lower(), table.db.lower(), table.catalog.lower()
        if catalog or schema not in ("", "public"):
            raise UnsafeQueryError(f"Table {table.sql()} is outside the allowed schema.")
        if name not in allowed and not (schema == "" and name in cte_names):
            raise UnsafeQueryError(
                f"Table {name!r} is not available. Allowed tables: {', '.join(sorted(allowed))}.")

    capped = _apply_row_limit(root, row_limit)
    return capped.sql(dialect="postgres", comments=False)


def _execute(safe_sql: str, row_limit: int, timeout_ms: int) -> QueryResult:
    result = QueryResult(ok=False, submitted_sql="", executed_sql=safe_sql)
    try:
        with connect_ro() as conn:
            conn.read_only = True
            with conn.transaction(), conn.cursor() as cur:
                cur.execute(f"SET LOCAL statement_timeout = {int(timeout_ms)}")
                cur.execute(safe_sql)
                result.columns = [d.name for d in cur.description or []]
                rows = cur.fetchmany(row_limit + 1)
        result.truncated = len(rows) > row_limit
        result.rows = rows[:row_limit]
        result.ok = True
    except psycopg.errors.QueryCanceled:
        result.error_kind = "timeout"
        result.error = f"Query cancelled: it ran longer than {timeout_ms} ms. Simplify it or filter more."
    except psycopg.OperationalError as e:
        result.error_kind = "connection"
        result.error = f"Database connection failed: {e}".strip()
    except psycopg.Error as e:
        # Postgres messages (unknown column, bad cast, ...) go back to the model for self-repair.
        result.error_kind = "db_error"
        result.error = str(e).strip()
    return result


def _log(result: QueryResult, question_id: str | None) -> None:
    path = log_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    entry = {
        "ts_utc": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
        "question_id": question_id,
        "submitted_sql": result.submitted_sql,
        "executed_sql": result.executed_sql,
        "ok": result.ok,
        "error_kind": result.error_kind,
        "error": result.error,
        "row_count": result.row_count,
        "truncated": result.truncated,
        "elapsed_ms": round(result.elapsed_ms, 1),
    }
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")


def run_safe_query(
    sql_text: str,
    *,
    question_id: str | None = None,
    row_limit: int = DEFAULT_ROW_LIMIT,
    timeout_ms: int = DEFAULT_TIMEOUT_MS,
) -> QueryResult:
    """Validate, run and log one query. Never raises for bad SQL: errors come back in the result."""
    started = time.perf_counter()
    try:
        safe_sql = validate_sql(sql_text, row_limit=row_limit)
    except UnsafeQueryError as e:
        result = QueryResult(ok=False, submitted_sql=sql_text, error_kind="rejected", error=f"Rejected: {e}")
    else:
        result = _execute(safe_sql, row_limit, timeout_ms)
        result.submitted_sql = sql_text
    result.elapsed_ms = (time.perf_counter() - started) * 1000
    _log(result, question_id)
    return result
