"""The web API, with a scripted fake model and fake query results: no API key, no database."""

import json
import uuid
from datetime import timedelta
from decimal import Decimal

import pytest
from fake_llm import FakeLLM, call
from fastapi.testclient import TestClient

from logiquery.agent import Agent
from logiquery.api import MAX_QUESTION_CHARS, MAX_ROWS_TO_BROWSER, WEB_AGENT_CONFIG, create_app, get_agent
from logiquery.llm import LLMError
from logiquery.ratelimit import RateLimiter, client_address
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
def app(monkeypatch):
    """A fresh app per test, with limits high enough not to interfere."""
    monkeypatch.setenv("RATE_LIMIT_PER_MINUTE", "1000")
    monkeypatch.setenv("RATE_LIMIT_PER_DAY", "1000")
    return create_app()


@pytest.fixture
def client_with(app):
    def make(turns, rows=None):
        rows = rows if rows is not None else [("Thar", Decimal("38.32"), timedelta(days=2))]
        agent = Agent(FakeLLM(turns), run_query=fake_query(rows), column_types=lambda: {})
        app.dependency_overrides[get_agent] = lambda: agent
        return TestClient(app)
    return make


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


def test_model_failure_is_a_friendly_error_status(app):
    class Broken(FakeLLM):
        def send_user(self, message):
            raise LLMError("429 rate limit in organization org-123")

    app.dependency_overrides[get_agent] = lambda: Agent(Broken([]), run_query=fake_query([]),
                                                        column_types=lambda: {})
    body = TestClient(app).post("/api/ask", json={"question": "x"}).json()
    assert body["status"] == "error" and "org-123" not in str(body) and "try again" in body["answer"]


def test_health_reports_version_and_database(app):
    body = TestClient(app).get("/api/health").json()
    assert set(body) == {"version", "database"}


def test_empty_allowed_origins_setting_falls_back_to_local_dev(monkeypatch):
    monkeypatch.setenv("ALLOWED_ORIGINS", "")  # as written by .env.example
    response = TestClient(create_app()).options(
        "/api/ask", headers={"Origin": "http://localhost:5173", "Access-Control-Request-Method": "POST"})
    assert response.headers.get("access-control-allow-origin") == "http://localhost:5173"


def test_cors_allows_the_dev_front_end_only(app):
    client = TestClient(app)
    headers = {"Access-Control-Request-Method": "POST"}
    ok = client.options("/api/ask", headers={**headers, "Origin": "http://localhost:5173"})
    assert ok.headers.get("access-control-allow-origin") == "http://localhost:5173"
    other = client.options("/api/ask", headers={**headers, "Origin": "https://evil.example"})
    assert "access-control-allow-origin" not in other.headers


# ---------------------------------------------------------------- rate limits

def test_per_client_limit_returns_friendly_429(monkeypatch):
    monkeypatch.setenv("RATE_LIMIT_PER_MINUTE", "2")
    app = create_app()
    agent = Agent(FakeLLM([call("final_answer", status="refused", answer="no")] * 3),
                  run_query=fake_query([]), column_types=lambda: {})
    app.dependency_overrides[get_agent] = lambda: agent
    client = TestClient(app)
    codes = [client.post("/api/ask", json={"question": "x"}).status_code for _ in range(3)]
    assert codes == [200, 200, 429]
    assert "wait about" in client.post("/api/ask", json={"question": "x"}).json()["detail"]


def test_invalid_requests_do_not_use_up_the_limit(monkeypatch):
    monkeypatch.setenv("RATE_LIMIT_PER_MINUTE", "1")
    app = create_app()
    app.dependency_overrides[get_agent] = lambda: Agent(FakeLLM([]), run_query=fake_query([]),
                                                        column_types=lambda: {})
    client = TestClient(app)
    assert [client.post("/api/ask", json={"question": ""}).status_code for _ in range(3)] == [422] * 3


def test_limits_reset_over_time():
    now = [0.0]
    limiter = RateLimiter(per_minute=2, per_day=100, clock=lambda: now[0])
    assert limiter.check("a") is None and limiter.check("a") is None
    assert limiter.check("a") is not None   # third in the same minute
    assert limiter.check("b") is None       # other clients are unaffected
    now[0] = 61
    assert limiter.check("a") is None       # the minute has passed


def test_daily_budget_applies_across_all_clients():
    now = [0.0]
    limiter = RateLimiter(per_minute=100, per_day=3, clock=lambda: now[0])
    assert all(limiter.check(f"ip{i}") is None for i in range(3))
    assert "daily question limit" in limiter.check("ip9")
    now[0] = 86_401
    assert limiter.check("ip9") is None


def test_forwarded_address_only_trusted_behind_proxy(monkeypatch):
    # The first entry is client-controlled; the last can be a proxy shared by every visitor.
    headers = {"x-forwarded-for": "6.6.6.6, 203.0.113.7, 10.1.1.1", "cf-connecting-ip": "203.0.113.7"}
    assert client_address(headers, "10.0.0.1") == "10.0.0.1"
    monkeypatch.setenv("TRUST_PROXY", "1")
    assert client_address(headers, "10.0.0.1") == "203.0.113.7"
    assert client_address({"x-forwarded-for": "6.6.6.6, 203.0.113.7"}, "10.0.0.1") == "203.0.113.7"


def test_idle_clients_are_forgotten():
    now = [0.0]
    limiter = RateLimiter(per_minute=2, per_day=10_000, clock=lambda: now[0])
    for i in range(500):
        limiter.check(f"ip{i}")
    now[0] = 61
    limiter.check("new")
    assert len(limiter._by_client) == 1


# ---------------------------------------------------------------- failures and logging

def test_unexpected_crash_is_a_plain_500_the_browser_can_read(app):
    class Crashing:
        def ask(self, *a, **k):
            raise RuntimeError("secret detail")

    app.dependency_overrides[get_agent] = lambda: Crashing()
    r = TestClient(app, raise_server_exceptions=False).post(
        "/api/ask", json={"question": "x"}, headers={"Origin": "http://localhost:5173"})
    assert r.status_code == 500 and "secret" not in r.text
    assert r.headers["access-control-allow-origin"] == "http://localhost:5173"  # else it looks like a dead server


def test_missing_api_key_is_a_plain_503(app):
    def no_key():
        raise LLMError("OPENAI_API_KEY is not set")

    app.dependency_overrides[get_agent] = no_key
    r = TestClient(app, raise_server_exceptions=False).post("/api/ask", json={"question": "x"})
    assert r.status_code == 503 and "OPENAI" not in r.text


def test_unusual_database_types_do_not_break_the_response(client_with):
    rows = [(b"\xff\x00", uuid.UUID(int=1), [Decimal("1.5")])]
    client = client_with([call("run_sql", sql=SQL), call("final_answer", status="answered", answer="ok", sql=SQL)],
                         rows=rows)
    r = client.post("/api/ask", json={"question": "x"})
    assert r.status_code == 200 and r.json()["rows"][0][2] == [1.5]


def test_each_web_question_gets_its_own_id_in_the_logs(client_with, tmp_path):
    client = client_with([call("final_answer", status="refused", answer="no")] * 2)
    for _ in range(2):
        client.post("/api/ask", json={"question": "x"})
    ids = [json.loads(line)["question_id"] for line in (tmp_path / "agent.jsonl").read_text().splitlines()]
    assert len(set(ids)) == 2 and all(i.startswith("web-") for i in ids)


def test_web_agent_has_a_deadline():
    assert WEB_AGENT_CONFIG.deadline_s and WEB_AGENT_CONFIG.deadline_s <= 90
