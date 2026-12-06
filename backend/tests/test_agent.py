"""The agent loop with a scripted fake model and a fake query runner: no API, no database."""

import json

import pytest
from fake_llm import FakeLLM, call, text

from logiquery.agent import (
    MAX_ROWS_TO_MODEL,
    PRESETS,
    Agent,
    AgentConfig,
    build_system_prompt,
    tools_for,
)
from logiquery.llm import LLMError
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
            raise LLMError("quota exceeded")

    agent = Agent(BrokenLLM([]), run_query=FakeDB(), column_types=lambda: {})
    out = agent.ask("x")
    assert out.status == "error" and "quota exceeded" in out.answer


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
