"""Connection settings, read from .env at the project root."""

from __future__ import annotations

import os
from pathlib import Path

import psycopg
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")


def _require(name: str) -> str:
    value = os.getenv(name)
    if not value:
        raise RuntimeError(f"{name} is not set. Copy .env.example to .env.")
    return value


def admin_url() -> str:
    return _require("DATABASE_URL_ADMIN")


def ro_url() -> str:
    return _require("DATABASE_URL_RO")


def connect_admin(**kwargs) -> psycopg.Connection:
    return psycopg.connect(admin_url(), connect_timeout=5, **kwargs)


def connect_ro(**kwargs) -> psycopg.Connection:
    """The only connection the agent may use: logs in as the logiquery_ro role."""
    return psycopg.connect(ro_url(), connect_timeout=5, **kwargs)


def _path_from_env(name: str, default: str) -> Path:
    path = Path(os.getenv(name, default))
    return path if path.is_absolute() else PROJECT_ROOT / path


def log_path() -> Path:
    """Every SQL attempt, written by the safe query tool."""
    return _path_from_env("LOGIQUERY_LOG_PATH", "logs/queries.jsonl")


def agent_log_path() -> Path:
    """One line per question answered by the agent."""
    return _path_from_env("LOGIQUERY_AGENT_LOG_PATH", "logs/agent.jsonl")
