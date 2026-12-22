"""The single path from the agent to the database.

Defence in depth. A query has to get past all three layers:
  1. validate_sql(): parse with sqlglot and allow only one read-only SELECT
     over allow-listed tables, using allow-listed functions. We then run the
     SQL that sqlglot regenerates, never the raw text, so comments and
     anything the parser did not understand are dropped.
  2. Every query runs in a READ ONLY transaction with its own statement
     timeout, a row cap and a size cap.
  3. The logiquery_ro Postgres role (db/roles.sql) can only SELECT the
     allow-listed tables, so even a bug in layers 1-2 cannot change data.
     (Postgres lets every role read its system catalogs, apart from secrets
     such as password hashes. Layer 1 is what keeps those out of reach.)
"""

from __future__ import annotations

import json
import logging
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
MAX_SQL_CHARS = 10_000
MAX_RESULT_BYTES = 1_000_000  # measured inside Postgres, before anything is downloaded

log = logging.getLogger(__name__)

# Statement types that must never appear anywhere in the tree (including inside CTEs).
# Looked up directly, so a sqlglot version that renames one fails at import instead of
# silently dropping the check. sqlglot is pinned in pyproject.toml for the same reason.
_FORBIDDEN_NODES = tuple(getattr(exp, name) for name in (
    "Insert", "Update", "Delete", "Merge", "Create", "Drop", "Alter", "TruncateTable",
    "Command", "Copy", "Grant", "Revoke", "Set", "Transaction", "Commit", "Rollback",
    "Use", "Into", "Lock", "LoadData", "Pragma",
))

# Only these functions may be called. An allowlist, because Postgres has hundreds of
# functions and some run SQL from a string (query_to_xml, ts_stat), read files, sleep,
# or build huge values. Names are the ones sqlglot reports: string_agg is group_concat,
# to_char is time_to_str, now() is current_timestamp.
_ALLOWED_FUNCTIONS = frozenset("""
    and or xor if case cast try_cast coalesce nullif greatest least exists array row
    count sum avg min max stddev stddev_pop stddev_samp variance variance_pop corr
    logical_and logical_or mode percentile_cont percentile_disc group_concat array_agg
    round abs ceil floor trunc power sqrt ln log exp sign width_bucket to_number
    row_number rank dense_rank percent_rank cume_dist ntile lag lead first_value last_value nth_value
    lower upper initcap trim length substring left right str_position split_part replace
    concat concat_ws regexp_like regexp_i_like regexp_replace
    current_date current_timestamp timestamp_trunc extract age date_from_parts make_interval
    justify_days time_to_str str_to_date str_to_time unix_to_time
    explode unnest exploding_generate_series generate_series array_size
""".split())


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
    error_kind: str | None = None  # rejected | timeout | too_large | db_error | connection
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


def _visible_ctes(table: exp.Table) -> set[str]:
    """Names of the CTEs this table reference can actually see, following Postgres scoping.

    A CTE is visible in the query its WITH belongs to (and queries nested in it), and in
    later CTEs of the same WITH. It is not visible to itself or to earlier CTEs, unless the
    WITH is RECURSIVE. Anything not visible is a real table and must be on the allow-list.
    """
    names: set[str] = set()
    child, node = table, table.parent
    while node is not None:
        if isinstance(node, exp.With):
            siblings = node.expressions if node.args.get("recursive") else (
                node.expressions[:[id(c) for c in node.expressions].index(id(child))])
            names |= {c.alias_or_name.lower() for c in siblings}
        else:
            with_ = node.args.get("with_")
            if with_ is not None and with_ is not child:
                names |= {c.alias_or_name.lower() for c in with_.expressions}
        child, node = node, node.parent
    return names


def validate_sql(sql_text: str, row_limit: int = DEFAULT_ROW_LIMIT) -> str:
    """Return safe, row-capped SQL to execute, or raise UnsafeQueryError."""
    if not sql_text or not sql_text.strip():
        raise UnsafeQueryError("Empty query.")
    if len(sql_text) > MAX_SQL_CHARS:
        raise UnsafeQueryError(f"The query is too long (over {MAX_SQL_CHARS:,} characters).")
    try:
        return _validate(sql_text, row_limit)
    except RecursionError:
        raise UnsafeQueryError("The query is nested too deeply.") from None


def _validate(sql_text: str, row_limit: int) -> str:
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
        if name not in _ALLOWED_FUNCTIONS:
            raise UnsafeQueryError(
                f"Function {name}() is not allowed. Use standard aggregate, window, date, text and math functions.")

    allowed = allowed_tables()
    for cte in root.find_all(exp.CTE):
        if cte.alias_or_name.lower().startswith("pg_"):  # reserved for system tables; never needed
            raise UnsafeQueryError(f"Rename the CTE {cte.alias_or_name!r}: names starting with pg_ are reserved.")
    for table in root.find_all(exp.Table):
        if isinstance(table.this, exp.Func):  # e.g. FROM generate_series(...), already checked above
            continue
        name, schema, catalog = table.name.lower(), table.db.lower(), table.catalog.lower()
        if catalog or schema not in ("", "public"):
            raise UnsafeQueryError(f"Table {table.sql()} is outside the allowed schema.")
        if name not in allowed and not (schema == "" and name in _visible_ctes(table)):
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
                # A row cap alone does not bound memory: one string_agg cell can be hundreds of MB.
                cur.execute(f"SELECT coalesce(sum(octet_length((lq_result.*)::text)), 0) FROM ({safe_sql}) AS lq_result")
                size = cur.fetchone()[0]
                if size > MAX_RESULT_BYTES:
                    result.error_kind = "too_large"
                    result.error = (f"The result is too large ({size / 1e6:,.1f} MB). "
                                    "Aggregate, filter, or select fewer columns.")
                    return result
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
        result.error = "The database is not reachable."  # the driver's text names the host and user
        log.warning("Database connection failed: %s", e)
    except psycopg.Error as e:
        # Postgres messages (unknown column, bad cast, ...) go back to the model for self-repair.
        result.error_kind = "db_error"
        # Only the message and hint: the quoted line would show our size-check wrapper, not the model's SQL.
        result.error = " ".join(t for t in (e.diag.message_primary, e.diag.message_hint) if t) or str(e).strip()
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
