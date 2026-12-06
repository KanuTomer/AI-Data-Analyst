"""Loads db/data_dictionary.yaml, the single source of truth for which tables exist."""

from __future__ import annotations

from functools import lru_cache

import yaml

from .db import PROJECT_ROOT

DICTIONARY_PATH = PROJECT_ROOT / "db" / "data_dictionary.yaml"


@lru_cache(maxsize=1)
def load_dictionary() -> dict:
    with DICTIONARY_PATH.open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def allowed_tables() -> frozenset[str]:
    """Tables the agent may query. Used by the SQL validator and for database grants."""
    return frozenset(name.lower() for name in load_dictionary()["tables"])
