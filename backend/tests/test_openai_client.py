"""The OpenAI adapter (Responses and Chat Completions), with stubs in place of the network client."""

from types import SimpleNamespace

import httpx
import openai
import pytest

from logiquery import openai_client
from logiquery.agent import TOOLS
from logiquery.llm import MAX_OUTPUT_TOKENS, LLMError, LLMTimeout, ToolCall, ToolResult
from logiquery.openai_client import (
    LOCAL_MAX_OUTPUT_TOKENS,
    LocalClient,
    OpenAIClient,
    OpenAIConversation,
    OpenAIResponsesConversation,
)
from logiquery.providers import create_llm

CHAT_TOOLS = [{"type": "function", "function": {"name": "run_sql", "description": "", "parameters": {}}}]
RESPONSES_TOOLS = [{"type": "function", "name": "run_sql", "description": "", "parameters": {}, "strict": False}]


class StubClient:
    def __init__(self, replies):
        self.replies, self.requests = list(replies), []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))
        self.responses = SimpleNamespace(create=self._create)

    def _create(self, **kwargs):
        self.requests.append({**kwargs, "input": list(kwargs.get("input", []))})  # snapshot per call
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


# ---------------------------------------------------------------- Responses API (default)

def response(*items, text="", input_tokens=100, output_tokens=30):
    return SimpleNamespace(output=list(items), output_text=text,
                           usage=SimpleNamespace(input_tokens=input_tokens, output_tokens=output_tokens))


def fn_call(call_id, name, arguments):
    return SimpleNamespace(type="function_call", call_id=call_id, name=name, arguments=arguments)


REASONING = SimpleNamespace(type="reasoning", encrypted_content="opaque")


def responses_convo(stub, effort="low"):
    return OpenAIResponsesConversation(stub, "gpt-6-luna", "system", RESPONSES_TOOLS, effort, None)


def test_responses_parses_calls_and_sends_documented_settings():
    stub = StubClient([response(REASONING, fn_call("call_1", "run_sql", '{"sql": "SELECT 1"}'))])
    turn = responses_convo(stub).send_user("q")
    assert [(c.name, c.args, c.id) for c in turn.tool_calls] == [("run_sql", {"sql": "SELECT 1"}, "call_1")]
    assert (turn.usage.input_tokens, turn.usage.output_tokens) == (100, 30)
    req = stub.requests[0]
    assert req["instructions"] == "system" and req["tool_choice"] == "required"
    assert req["reasoning"] == {"effort": "low"}
    assert req["store"] is False and req["include"] == ["reasoning.encrypted_content"]
    assert "temperature" not in req


def test_responses_replays_reasoning_and_sends_outputs_by_call_id():
    call = fn_call("call_1", "run_sql", '{"sql": "SELECT 1"}')
    stub = StubClient([response(REASONING, call), response(SimpleNamespace(type="message"), text="done")])
    convo = responses_convo(stub)
    convo.send_user("q")
    convo.send_tool_results([ToolResult(ToolCall("run_sql", {}, id="call_1"), {"rows": [[1]]})])

    second_input = stub.requests[1]["input"]
    assert second_input[0] == {"role": "user", "content": "q"}
    assert second_input[1] is REASONING and second_input[2] is call  # every output item replayed
    assert second_input[3] == {"type": "function_call_output", "call_id": "call_1", "output": '{"rows": [[1]]}'}


def test_responses_bad_json_arguments_become_empty_args():
    stub = StubClient([response(fn_call("c1", "run_sql", "{not json"))])
    assert responses_convo(stub).send_user("q").tool_calls[0].args == {}


def test_responses_empty_output_raises():
    with pytest.raises(LLMError, match="no output"):
        responses_convo(StubClient([response()])).send_user("q")


# ---------------------------------------------------------------- client settings

def test_client_defaults_to_responses_and_labels_runs(monkeypatch):
    for var in ("OPENAI_MODEL", "OPENAI_API_MODE", "OPENAI_REASONING_EFFORT"):
        monkeypatch.delenv(var, raising=False)
    client = OpenAIClient(api_key="test-key")
    assert (client.model, client.api, client.reasoning_effort) == ("gpt-6-luna", "responses", "low")
    assert OpenAIClient(api_key="test-key", reasoning_effort="medium").label == "gpt-6-luna (responses, reasoning medium)"


def test_chat_with_reasoning_is_refused():
    with pytest.raises(LLMError, match="Chat Completions only supports tools"):
        OpenAIClient(api_key="test-key", api="chat", reasoning_effort="low")


def test_unknown_effort_is_refused():
    with pytest.raises(LLMError, match="Reasoning effort"):
        OpenAIClient(api_key="test-key", reasoning_effort="extreme")


# ---------------------------------------------------------------- Chat Completions

def completion(content=None, tool_calls=(), prompt=100, completion_tokens=20):
    calls = [SimpleNamespace(id=i, function=SimpleNamespace(name=n, arguments=a)) for i, n, a in tool_calls]
    message = SimpleNamespace(content=content, tool_calls=calls or None,
                              model_dump=lambda exclude_none=True: {"role": "assistant", "content": content})
    return SimpleNamespace(choices=[SimpleNamespace(message=message)],
                           usage=SimpleNamespace(prompt_tokens=prompt, completion_tokens=completion_tokens))


def test_chat_parses_tool_calls_and_usage_and_forces_tools():
    stub = StubClient([completion(tool_calls=[("c1", "run_sql", '{"sql": "SELECT 1"}')])])
    turn = OpenAIConversation(stub, "gpt-6-luna", "system", CHAT_TOOLS, None).send_user("q")
    assert [(c.name, c.args, c.id) for c in turn.tool_calls] == [("run_sql", {"sql": "SELECT 1"}, "c1")]
    assert (turn.usage.input_tokens, turn.usage.output_tokens) == (100, 20)
    req = stub.requests[0]
    assert req["tool_choice"] == "required" and req["reasoning_effort"] == "none" and "temperature" not in req


def test_chat_tool_results_are_sent_with_call_ids():
    stub = StubClient([completion(content="done")])
    convo = OpenAIConversation(stub, "m", "system", CHAT_TOOLS, None)
    convo.send_tool_results([ToolResult(ToolCall("run_sql", {}, id="c1"), {"rows": [[1]]})])
    tool_msg = next(m for m in stub.requests[0]["messages"] if m["role"] == "tool")
    assert tool_msg == {"role": "tool", "tool_call_id": "c1", "content": '{"rows": [[1]]}'}


def test_chat_no_choices_raises():
    stub = StubClient([SimpleNamespace(choices=[], usage=None)])
    with pytest.raises(LLMError):
        OpenAIConversation(stub, "m", "s", CHAT_TOOLS, None).send_user("q")


# ---------------------------------------------------------------- limits on cost and time

REQUEST = httpx.Request("POST", "https://api.openai.com")
RATE_LIMITED = openai.RateLimitError("slow down", response=httpx.Response(429, request=REQUEST), body=None)


@pytest.fixture
def clock(monkeypatch):
    now = [100.0]
    monkeypatch.setattr(openai_client.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(openai_client.time, "sleep", lambda s: now.__setitem__(0, now[0] + s))
    return now


def with_deadline(stub, deadline):
    return OpenAIResponsesConversation(stub, "m", "s", RESPONSES_TOOLS, "low", deadline)


def test_output_tokens_are_capped_on_both_apis():
    stub = StubClient([response(fn_call("c", "run_sql", "{}")), completion(content="x")])
    responses_convo(stub).send_user("q")
    OpenAIConversation(stub, "m", "s", CHAT_TOOLS, None).send_user("q")
    assert stub.requests[0]["max_output_tokens"] == stub.requests[1]["max_completion_tokens"] == MAX_OUTPUT_TOKENS


def test_each_call_gets_only_the_time_that_is_left(clock):
    stub = StubClient([response(fn_call("c", "run_sql", "{}"))])
    with_deadline(stub, 140.0).send_user("q")
    assert stub.requests[0]["timeout"] == 40.0


def test_passing_failure_is_retried_once_then_reported(clock):
    stub = StubClient([RATE_LIMITED, response(fn_call("c", "run_sql", "{}"))])
    assert with_deadline(stub, 160.0).send_user("q").tool_calls
    with pytest.raises(LLMError):
        with_deadline(StubClient([RATE_LIMITED, RATE_LIMITED]), 160.0).send_user("q")


def test_timeout_is_reported_as_out_of_time(clock):
    with pytest.raises(LLMTimeout):
        with_deadline(StubClient([openai.APITimeoutError(request=REQUEST)]), 160.0).send_user("q")
    with pytest.raises(LLMTimeout):  # nothing left: do not even call
        with_deadline(StubClient([]), 100.5).send_user("q")


# ---------------------------------------------------------------- a model on this computer

def test_local_model_gets_greedy_settings_and_no_openai_ones():
    client = LocalClient(model="granite")
    client._client = StubClient([completion(content="x")])
    client.start("system", TOOLS).send_user("q")
    req = client._client.requests[0]
    assert (req["model"], req["temperature"], req["max_tokens"]) == ("granite", 0, LOCAL_MAX_OUTPUT_TOKENS)
    assert req["extra_body"] == {"chat_template_kwargs": {"enable_thinking": False}}
    assert req["tool_choice"] == "required" and [t["function"]["name"] for t in req["tools"]] == [t.name for t in TOOLS]
    assert "reasoning_effort" not in req and "max_completion_tokens" not in req


def test_local_temperature_can_be_set_and_is_recorded(monkeypatch):
    monkeypatch.setenv("LOCAL_TEMPERATURE", "1.0")
    client = LocalClient(model="granite")
    client._client = StubClient([completion(content="x")])
    client.start("system", TOOLS).send_user("q")
    assert client._client.requests[0]["temperature"] == 1.0
    assert "temperature 1" in client.label
    for bad in ("hot", "3", "nan"):
        monkeypatch.setenv("LOCAL_TEMPERATURE", bad)
        with pytest.raises(LLMError):
            LocalClient()


def test_local_model_never_sends_questions_to_another_computer(monkeypatch):
    assert create_llm("local").base_url == "http://127.0.0.1:8080/v1"
    monkeypatch.setenv("LOCAL_LLM_URL", "http://example.com/v1")
    with pytest.raises(LLMError, match="this computer"):
        create_llm("local")


def test_local_model_needs_no_openai_key(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("LOCAL_MODEL", raising=False)
    assert create_llm("local", model="granite").model == "granite"


def test_local_model_cut_off_mid_call_gets_another_turn_but_an_outage_does_not():
    def failure(text):
        return openai.InternalServerError(text, response=httpx.Response(500, request=REQUEST), body=None)

    client = LocalClient()
    client._client = StubClient([failure("Failed to parse tool call arguments as JSON"), completion(content="x"),
                                 failure("out of memory")])
    convo = client.start("system", TOOLS)
    assert convo.send_user("q").tool_calls == []
    assert convo.send_user("again").text == "x"
    with pytest.raises(LLMError):
        convo.send_user("q")
