"""Layers 2 and 3 against the real database. Skipped if the Docker DB is not running.

Start it with:  docker compose up -d  &&  python data/generate.py
"""

import json

import psycopg
import pytest

from logiquery import safe_query
from logiquery.db import connect_ro
from logiquery.safe_query import run_safe_query


@pytest.fixture(scope="module", autouse=True)
def require_database():
    try:
        with connect_ro() as conn:
            conn.execute("SELECT 1 FROM shipments LIMIT 1")
    except Exception as e:  # noqa: BLE001 - any failure means "no usable DB"
        pytest.skip(f"Database not available: {e}")


@pytest.fixture(autouse=True)
def temp_log(tmp_path, monkeypatch):
    path = tmp_path / "queries.jsonl"
    monkeypatch.setenv("LOGIQUERY_LOG_PATH", str(path))
    return path


# Layer 3: the role itself, bypassing the validator completely.
@pytest.mark.parametrize("statement", [
    "DROP TABLE shipments",
    "UPDATE shipments SET status = 'delivered'",
    "DELETE FROM orders",
    "CREATE TABLE stolen (x int)",
])
def test_read_only_role_refuses_writes(statement):
    with connect_ro() as conn, pytest.raises(psycopg.Error):
        conn.execute(statement)


def test_read_only_role_survives_turning_off_read_only_mode():
    """Even if a session switches read-only off, the role has no write privileges."""
    with connect_ro(autocommit=True) as conn:
        conn.execute("SET default_transaction_read_only = off")
        with pytest.raises(psycopg.errors.InsufficientPrivilege):
            conn.execute("DELETE FROM orders")


# Layer 2: the safe query tool end to end.
def test_returns_rows_for_valid_query():
    result = run_safe_query("SELECT status, count(*) AS n FROM shipments GROUP BY status ORDER BY status")
    assert result.ok, result.error
    assert result.columns == ["status", "n"]
    assert {row[0] for row in result.rows} == {"cancelled", "delivered", "in_transit"}


def test_row_cap_truncates_large_results():
    result = run_safe_query("SELECT shipment_id FROM shipments", row_limit=100)
    assert result.ok and result.row_count == 100 and result.truncated


def test_small_result_is_not_marked_truncated():
    result = run_safe_query("SELECT dc_id FROM distribution_centres", row_limit=100)
    assert result.ok and result.row_count == 20 and not result.truncated


def test_timeout_cancels_heavy_query():
    result = run_safe_query(
        "SELECT count(*) FROM shipments a CROSS JOIN shipments b", timeout_ms=300)
    assert not result.ok and result.error_kind == "timeout"


def test_database_error_is_returned_for_self_repair():
    result = run_safe_query("SELECT delivery_days FROM shipments")
    assert not result.ok and result.error_kind == "db_error"
    assert "delivery_days" in result.error and "lq_result" not in result.error


def test_rejected_query_never_reaches_database(temp_log):
    result = run_safe_query("DROP TABLE shipments", question_id="q-test")
    assert not result.ok and result.error_kind == "rejected" and result.executed_sql is None
    entry = json.loads(temp_log.read_text(encoding="utf-8").splitlines()[-1])
    assert entry["question_id"] == "q-test" and entry["error_kind"] == "rejected"


def test_every_attempt_is_logged(temp_log):
    run_safe_query("SELECT 1 FROM routes LIMIT 1")
    run_safe_query("SELECT nope FROM routes")
    lines = temp_log.read_text(encoding="utf-8").splitlines()
    assert [json.loads(line)["ok"] for line in lines] == [True, False]


@pytest.mark.parametrize("sql", [
    "SELECT string_agg(a.note, b.name) FROM shipment_notes a CROSS JOIN transporters b",  # one huge cell
    "SELECT 'x'::char(2000000) AS pad FROM routes",                                        # many large cells
])
def test_oversized_results_are_refused_before_they_are_downloaded(sql):
    result = run_safe_query(sql)
    assert not result.ok and result.error_kind == "too_large" and result.rows == []


def test_connection_error_text_does_not_expose_the_host(monkeypatch):
    def refuse():
        raise psycopg.OperationalError("connection to ep-secret.neon.tech failed for user logiquery_ro")

    monkeypatch.setattr(safe_query, "connect_ro", refuse)
    result = run_safe_query("SELECT 1 FROM routes")
    assert result.error_kind == "connection"
    assert "neon" not in result.error and "logiquery_ro" not in result.error
