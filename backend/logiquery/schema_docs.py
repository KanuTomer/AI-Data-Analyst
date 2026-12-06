"""Loads db/data_dictionary.yaml, the single source of truth for which tables exist,
and renders it as text for the agent."""

from __future__ import annotations

from functools import lru_cache

import yaml

from .db import PROJECT_ROOT, connect_ro

DICTIONARY_PATH = PROJECT_ROOT / "db" / "data_dictionary.yaml"

ColumnTypes = dict[str, dict[str, str]]  # table -> column -> Postgres type


@lru_cache(maxsize=1)
def load_dictionary() -> dict:
    with DICTIONARY_PATH.open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def allowed_tables() -> frozenset[str]:
    """Tables the agent may query. Used by the SQL validator and for database grants."""
    return frozenset(name.lower() for name in load_dictionary()["tables"])


@lru_cache(maxsize=1)
def load_column_types() -> ColumnTypes:
    """Column types as the read-only role sees them, read from information_schema."""
    types: ColumnTypes = {}
    with connect_ro() as conn:
        rows = conn.execute(
            "SELECT table_name, column_name, data_type FROM information_schema.columns "
            "WHERE table_schema = 'public' ORDER BY table_name, ordinal_position").fetchall()
    for table, column, data_type in rows:
        types.setdefault(table, {})[column] = data_type
    return types


def database_overview() -> str:
    """Short context for the system prompt: what the data is, conventions, and the table list."""
    d = load_dictionary()
    lines = ["Database: " + d["database"].strip(), "", "Conventions:"]
    lines += [f"- {c}" for c in d["conventions"]]
    lines += ["", "Tables (call describe_tables for their columns):"]
    lines += [f"- {name}: {t['description']}" for name, t in d["tables"].items()]
    return "\n".join(lines)


def describe_tables(names: list[str], column_types: ColumnTypes | None = None) -> str:
    """Columns, types and descriptions for the given tables. Raises KeyError on unknown names."""
    tables = load_dictionary()["tables"]
    unknown = [n for n in names if n.lower() not in tables]
    if unknown:
        raise KeyError(f"Unknown tables: {', '.join(unknown)}. Available: {', '.join(tables)}.")
    column_types = column_types or {}
    blocks = []
    for name in dict.fromkeys(n.lower() for n in names):  # de-duplicate, keep order
        t = tables[name]
        types = column_types.get(name, {})
        cols = [f"  {col} ({types[col]}): {desc}" if col in types else f"  {col}: {desc}"
                for col, desc in t["columns"].items()]
        blocks.append(f"Table {name}: {t['description']}\n" + "\n".join(cols))
    return "\n\n".join(blocks)
