"""The web API, with a scripted fake model and fake query results: no API key, no database."""

from datetime import timedelta
from decimal import Decimal

import pytest
from fake_llm import FakeLLM, call
from fastapi.testclient import TestClient

from logiquery.agent import Agent
from logiquery.api import MAX_QUESTION_CHARS, MAX_ROWS_TO_BROWSER, app, get_agent
from logiquery.llm import LLMError
from logiquery.safe_query import QueryResult

SQL = "SELECT name, late_pct, avg_time FROM x"


def fake_query(rows):
    def run(sql, question_id=None):
        return QueryResult(ok=True, submitted_sql=sql, columns=["name", "late_pct", "avg_time"], rows=rows)
    return run


@pytest.fixture(autouse=True)
def temp_logs(tmp_path, monkeypatch):
    monkeypatch.setenv("LOGIQUERY_LOG_PATH", str(tmp_path / "queries.jsonl"))
    monkeypatch.setenv("LOGIQUERY_AGENT_LOG_PATH", str(tmp_path / "agent.jsonl"))


@pytest.fixture
def client_with():
    def make(turns, rows=None):
        rows = rows if rows is not None else [("Thar", Decimal("38.32"), timedelta(days=2))]
        agent = Agent(FakeLLM(turns), run_query=fake_query(rows), column_types=lambda: {})
        app.dependency_overrides[get_agent] = lambda: agent
        return TestClient(app)
    yield make
    app.dependency_overrides.clear()


def test_answer_with_table_sql_and_stats(client_with):
    client = client_with([call("run_sql", sql=SQL),
                          call("final_answer", status="answered", answer="Thar is latest.", sql=SQL)])
    body = client.post("/api/ask", json={"question": "  Who is late?  "}).json()
    assert body["status"] == "answered" and body["answer"] == "Thar is latest." and body["sql"] == SQL
    assert body["columns"] == ["name", "late_pct", "avg_time"]
    assert body["rows"] == [["Thar", 38.32, "2 days, 0:00:00"]]  # Decimal and interval made JSON-safe
    assert body["row_count"] == 1 and body["truncated"] is False
    assert body["stats"]["model"] == "fake-model" and body["stats"]["llm_calls"] == 2


def test_refusal_has_no_table(client_with):
    client = client_with([call("final_answer", status="refused", answer="I can only read data.")])
    body = client.post("/api/ask", json={"question": "Delete everything"}).json()
    assert body["status"] == "refused" and body["sql"] is None and body["rows"] == [] and body["columns"] == []


def test_large_results_are_capped_for_the_browser(client_with):
    rows = [(f"T{i}", 1.0, timedelta(hours=1)) for i in range(MAX_ROWS_TO_BROWSER + 50)]
    client = client_with([call("run_sql", sql=SQL), call("final_answer", status="answered", answer="ok", sql=SQL)],
                         rows=rows)
    body = client.post("/api/ask", json={"question": "all"}).json()
    assert len(body["rows"]) == MAX_ROWS_TO_BROWSER and body["row_count"] == MAX_ROWS_TO_BROWSER + 50
    assert body["truncated"] is True


@pytest.mark.parametrize("payload", [{}, {"question": ""}, {"question": "   "},
                                     {"question": "x" * (MAX_QUESTION_CHARS + 1)}])
def test_bad_questions_are_rejected(client_with, payload):
    client = client_with([])
    assert client.post("/api/ask", json=payload).status_code == 422


def test_model_failure_is_a_friendly_error_status(client_with):
    class Broken(FakeLLM):
        def send_user(self, message):
            raise LLMError("quota exceeded")

    app.dependency_overrides[get_agent] = lambda: Agent(Broken([]), run_query=fake_query([]),
                                                        column_types=lambda: {})
    body = TestClient(app).post("/api/ask", json={"question": "x"}).json()
    assert body["status"] == "error" and "quota exceeded" in body["answer"]


def test_health_reports_version_and_database():
    body = TestClient(app).get("/api/health").json()
    assert set(body) == {"version", "database"}


def test_cors_allows_the_dev_front_end_only():
    client = TestClient(app)
    headers = {"Access-Control-Request-Method": "POST"}
    ok = client.options("/api/ask", headers={**headers, "Origin": "http://localhost:5173"})
    assert ok.headers.get("access-control-allow-origin") == "http://localhost:5173"
    other = client.options("/api/ask", headers={**headers, "Origin": "https://evil.example"})
    assert "access-control-allow-origin" not in other.headers
