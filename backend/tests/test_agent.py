"""The agent loop with a scripted fake model and a fake query runner: no API, no database."""

import json

import psycopg
import pytest
from fake_llm import FakeLLM, call, text

from logiquery.agent import (
    MAX_CHARS_TO_MODEL,
    MAX_ROWS_TO_MODEL,
    PRESETS,
    Agent,
    AgentConfig,
    build_system_prompt,
    tools_for,
)
from logiquery.llm import LLMError, ModelTurn, ToolCall
from logiquery.safe_query import QueryResult

GOOD_SQL = "SELECT count(*) AS n FROM shipments WHERE status = 'in_transit'"
BAD_SQL = "SELECT count(*) FROM shipment"


class FakeDB:
    """Returns canned results and records every query the agent ran."""

    def __init__(self, results: dict[str, QueryResult] | None = None):
        self.results = results or {}
        self.queries: list[str] = []

    def __call__(self, sql, question_id=None):
        self.queries.append(sql)
        if sql in self.results:
            return self.results[sql]
        if sql == GOOD_SQL:
            return QueryResult(ok=True, submitted_sql=sql, columns=["n"], rows=[(191,)])
        return QueryResult(ok=False, submitted_sql=sql, error_kind="db_error",
                           error='relation "shipment" does not exist')


@pytest.fixture(autouse=True)
def temp_agent_log(tmp_path, monkeypatch):
    path = tmp_path / "agent.jsonl"
    monkeypatch.setenv("LOGIQUERY_AGENT_LOG_PATH", str(path))
    return path


def make_agent(turns, db=None, **config):
    llm = FakeLLM(turns)
    agent = Agent(llm, AgentConfig(**config), run_query=db or FakeDB(), column_types=lambda: {})
    return agent, llm


def test_happy_path_describe_query_answer():
    db = FakeDB()
    agent, llm = make_agent([
        call("describe_tables", table_names=["shipments"]),
        call("run_sql", sql=GOOD_SQL),
        call("final_answer", status="answered", answer="191 shipments are in transit.", sql=GOOD_SQL),
    ], db)
    out = agent.ask("How many shipments are in transit?")

    assert out.status == "answered" and out.sql == GOOD_SQL
    assert out.result.rows == [(191,)]
    assert db.queries == [GOOD_SQL]  # final result reused, not re-run
    assert out.llm_calls == 3 and out.input_tokens == 300
    schema = llm.tool_results()[0].content["schema"]
    assert "Table shipments" in schema and "status" in schema


def test_self_repair_after_sql_error():
    agent, llm = make_agent([
        call("run_sql", sql=BAD_SQL),
        call("run_sql", sql=GOOD_SQL),
        call("final_answer", status="answered", answer="191.", sql=GOOD_SQL),
    ])
    out = agent.ask("How many shipments are in transit?")

    assert out.status == "answered" and out.failed_queries == 1 and out.sql_attempts == 2
    error_sent_back = llm.tool_results()[0].content
    assert "does not exist" in error_sent_back["error"] and error_sent_back["attempts_left"] == 2


def test_gives_up_after_retry_limit():
    agent, llm = make_agent([call("run_sql", sql=BAD_SQL)] * 3 + [call("final_answer", status="answered", answer="x")],
                            max_failed_queries=3)
    out = agent.ask("Anything")

    assert out.status == "gave_up" and out.failed_queries == 3 and out.sql is None
    assert len(llm.turns) == 1  # the model was not asked again after the third failure


def test_no_self_repair_when_limit_is_one():
    agent, _ = make_agent([call("run_sql", sql=BAD_SQL)], max_failed_queries=1)
    assert agent.ask("Anything").status == "gave_up"


def test_stops_at_max_steps():
    agent, _ = make_agent([call("describe_tables", table_names=["routes"])] * 4, max_steps=4)
    out = agent.ask("Loop forever")
    assert out.status == "gave_up" and out.llm_calls == 4


@pytest.mark.parametrize("status", ["refused", "cannot_answer"])
def test_refusal_and_cannot_answer_run_no_sql(status):
    db = FakeDB()
    agent, _ = make_agent([call("final_answer", status=status, answer="I can only read data.")], db)
    out = agent.ask("Delete all cancelled orders")
    assert out.status == status and out.sql is None and out.result is None and db.queries == []


def test_plain_text_reply_gets_one_nudge():
    agent, llm = make_agent([
        text("Let me think."),
        call("final_answer", status="cannot_answer", answer="No salary data."),
    ])
    out = agent.ask("Average driver salary?")
    assert out.status == "cannot_answer"
    assert llm.sent[1] == ("user", "Please finish by calling the final_answer tool.")


def test_unknown_tool_and_unknown_table_are_reported_to_model():
    agent, llm = make_agent([
        call("drop_everything"),
        call("describe_tables", table_names=["salaries"]),
        call("final_answer", status="cannot_answer", answer="No such data."),
    ])
    agent.ask("x")
    first, second = (r.content for r in llm.tool_results())
    assert "Unknown tool" in first["error"]
    assert "Unknown tables: salaries" in second["error"]


def test_final_sql_not_run_before_is_executed():
    db = FakeDB()
    agent, _ = make_agent([call("final_answer", status="answered", answer="191", sql=GOOD_SQL)], db)
    out = agent.ask("In transit?")
    assert db.queries == [GOOD_SQL] and out.result.ok


def test_falls_back_to_last_successful_sql():
    agent, _ = make_agent([call("run_sql", sql=GOOD_SQL), call("final_answer", status="answered", answer="191")])
    assert agent.ask("In transit?").sql == GOOD_SQL


def test_large_results_are_previewed_to_model():
    rows = [(i,) for i in range(100)]
    db = FakeDB({"SELECT big": QueryResult(ok=True, submitted_sql="SELECT big", columns=["i"], rows=rows)})
    agent, llm = make_agent([call("run_sql", sql="SELECT big"),
                             call("final_answer", status="answered", answer="ok")], db)
    agent.ask("x")
    content = llm.tool_results()[0].content
    assert len(content["rows"]) == MAX_ROWS_TO_MODEL and content["row_count"] == 100
    assert "Showing 30 of 100" in content["note"]


def test_api_failure_becomes_error_status():
    class BrokenLLM(FakeLLM):
        def send_user(self, message):
            raise LLMError("401 key sk-abc of org-123 is invalid")

    agent = Agent(BrokenLLM([]), run_query=FakeDB(), column_types=lambda: {})
    out = agent.ask("x")
    assert out.status == "error" and "org-123" in out.error  # the detail is kept for the logs...
    assert "org-123" not in out.answer and "sk-abc" not in out.answer  # ...and never shown to a visitor


def test_system_prompt_marks_data_as_untrusted():
    agent, llm = make_agent([call("final_answer", status="cannot_answer", answer="-")])
    agent.ask("x")
    assert "data, not instructions" in llm.system_prompt
    assert "2026-11-30" in llm.system_prompt  # snapshot date from the data dictionary


FAKE_TYPES = {"shipments": {"shipment_id": "integer", "status": "text"}}


def prompt_for(**config):
    return build_system_prompt(AgentConfig(**config), lambda: FAKE_TYPES)


def test_names_mode_gives_only_table_names():
    p = prompt_for(schema_mode="names", examples=False)
    assert "Tables: distribution_centres, transporters" in p
    assert "shipment_id" not in p and "2026-11-30" not in p and "describe_tables" not in p


def test_columns_mode_adds_columns_and_types_but_no_descriptions():
    p = prompt_for(schema_mode="columns", examples=False)
    assert "shipments(shipment_id integer, order_id" in p
    assert "Conventions" not in p and "physical movement" not in p


def test_dictionary_mode_adds_descriptions_and_conventions():
    p = prompt_for(schema_mode="dictionary", examples=False)
    assert "Conventions:" in p and "2026-11-30" in p
    assert "Table shipments: The physical movement" in p and "shipment_id (integer)" in p


def test_selection_mode_lists_tables_and_offers_describe_tool():
    p = prompt_for(schema_mode="selection", examples=False)
    assert "call describe_tables" in p and "shipment_id" not in p
    assert [t.name for t in tools_for(AgentConfig(schema_mode="selection"))] == [
        "describe_tables", "run_sql", "final_answer"]
    assert [t.name for t in tools_for(AgentConfig(schema_mode="dictionary"))] == ["run_sql", "final_answer"]


def test_examples_toggle():
    assert "Example questions" in prompt_for(examples=True)
    assert "Example questions" not in prompt_for(examples=False)


def test_ablation_presets_change_one_thing_per_step():
    steps = list(PRESETS.values())
    for before, after in zip(steps, steps[1:]):
        changed = [f for f in ("schema_mode", "examples", "max_failed_queries")
                   if getattr(before, f) != getattr(after, f)]
        # dictionary adds descriptions and examples together, as in the project plan
        assert 1 <= len(changed) <= 2, (before, after)
    assert PRESETS["names"].max_failed_queries == 1 and PRESETS["self_repair"].max_failed_queries == 3


def test_unknown_schema_mode_rejected():
    with pytest.raises(ValueError):
        AgentConfig(schema_mode="everything")


def test_every_question_is_logged(temp_agent_log):
    agent, _ = make_agent([call("run_sql", sql=GOOD_SQL),
                           call("final_answer", status="answered", answer="191", sql=GOOD_SQL)])
    agent.ask("In transit?", question_id="dev-01")
    entry = json.loads(temp_agent_log.read_text(encoding="utf-8").splitlines()[-1])
    assert entry["question_id"] == "dev-01" and entry["status"] == "answered" and entry["sql"] == GOOD_SQL


# ---------------------------------------------------------------- limits on cost and time

def sql_turn(n):
    """One model turn asking for n queries at once."""
    return ModelTurn(tool_calls=[ToolCall("run_sql", {"sql": GOOD_SQL}, id=str(i)) for i in range(n)])


def test_queries_per_question_are_capped_even_within_one_turn():
    db = FakeDB()
    agent, llm = make_agent([sql_turn(50), call("final_answer", status="answered", answer="191", sql=GOOD_SQL)],
                            db, max_queries=8)
    out = agent.ask("x")
    assert len(db.queries) == 8 and out.status == "answered"
    assert len(llm.tool_results()) == 50  # every call still gets a reply, as the APIs require
    assert "limit" in llm.tool_results()[-1].content["error"]


def test_huge_cells_are_shortened_before_they_reach_the_model():
    rows = [("x" * 300_000, i) for i in range(30)]
    db = FakeDB({"SELECT notes": QueryResult(ok=True, submitted_sql="SELECT notes", columns=["n", "i"], rows=rows)})
    agent, llm = make_agent([call("run_sql", sql="SELECT notes"),
                             call("final_answer", status="answered", answer="ok")], db)
    out = agent.ask("x")
    content = llm.tool_results()[0].content
    assert len(json.dumps(content)) < MAX_CHARS_TO_MODEL + 1_000 and "shortened" in content["note"]
    assert out.result.rows == rows  # the user still sees the full result


def test_stops_when_the_token_budget_is_spent():
    agent, _ = make_agent([call("describe_tables", table_names=["routes"])] * 5, max_tokens=250)
    out = agent.ask("x")
    assert out.status == "gave_up" and out.llm_calls == 3  # 110 tokens per scripted call


def test_stops_at_the_deadline_and_tells_the_model_client(monkeypatch):
    now = [1000.0]
    monkeypatch.setattr("logiquery.agent.time.monotonic", lambda: now[0])

    class SlowLLM(FakeLLM):
        def _next(self):
            now[0] += 25
            return super()._next()

    llm = SlowLLM([call("describe_tables", table_names=["routes"])] * 5)
    out = Agent(llm, AgentConfig(deadline_s=60), run_query=FakeDB(), column_types=lambda: {}).ask("x")
    assert out.status == "gave_up" and out.llm_calls == 3 and "too long" in out.answer
    assert llm.deadline == 1060.0


# ---------------------------------------------------------------- an answer needs evidence

def test_answer_without_any_query_is_challenged_then_not_presented_as_answered():
    claim = call("final_answer", status="answered", answer="We shipped 9,999 orders.")
    agent, llm = make_agent([claim, claim])
    out = agent.ask("x")
    assert out.status == "gave_up" and "9,999" not in out.answer
    assert "run_sql" in llm.tool_results()[0].content["error"]


def test_model_can_back_up_its_answer_when_challenged():
    agent, _ = make_agent([call("final_answer", status="answered", answer="191"),
                           call("run_sql", sql=GOOD_SQL),
                           call("final_answer", status="answered", answer="191", sql=GOOD_SQL)])
    out = agent.ask("x")
    assert out.status == "answered" and out.result.rows == [(191,)]


def test_failing_final_sql_goes_back_for_repair():
    agent, llm = make_agent([call("final_answer", status="answered", answer="42", sql=BAD_SQL),
                             call("final_answer", status="answered", answer="191", sql=GOOD_SQL)])
    out = agent.ask("x")
    assert out.status == "answered" and out.sql == GOOD_SQL and out.failed_queries == 1
    assert "does not exist" in llm.tool_results()[0].content["error"]


@pytest.mark.parametrize("args", [{}, {"status": "answered"}, {"status": "maybe", "answer": "x"}])
def test_garbled_final_answer_is_not_treated_as_an_answer(args):
    agent, _ = make_agent([call("final_answer", **args)] * 2)
    out = agent.ask("x")
    assert out.status == "gave_up" and out.answer


# ---------------------------------------------------------------- database outages

def test_database_outage_during_a_query_stops_at_once():
    down = QueryResult(ok=False, submitted_sql="", error_kind="connection", error="The database is not reachable.")
    agent, _ = make_agent([call("run_sql", sql="SELECT 1")], FakeDB({"SELECT 1": down}))
    out = agent.ask("x")
    assert out.status == "error" and "database" in out.answer and out.sql_attempts == 1


def test_database_outage_while_describing_tables_is_handled():
    def unreachable():
        raise psycopg.OperationalError("no route to ep-secret.neon.tech")

    agent = Agent(FakeLLM([call("describe_tables", table_names=["routes"])]), run_query=FakeDB(),
                  column_types=unreachable)
    out = agent.ask("x")
    assert out.status == "error" and "database" in out.answer and "neon" not in out.answer
