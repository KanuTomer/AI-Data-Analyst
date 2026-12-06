"""The Gemini adapter, with a stub in place of the network client."""

from types import SimpleNamespace

import pytest
from google.genai import errors, types

from logiquery import gemini_client
from logiquery.gemini_client import GeminiConversation, _is_daily_quota, _retry_delay_seconds
from logiquery.llm import LLMError


def rate_limit_error(delay="7s", message="Quota exceeded ... per minute. Please retry in 7.2s."):
    body = {"error": {"code": 429, "message": message, "status": "RESOURCE_EXHAUSTED",
                      "details": [{"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": delay}]}}
    return errors.ClientError(429, body)


def response_with(*parts):
    return types.GenerateContentResponse(
        candidates=[types.Candidate(content=types.Content(role="model", parts=list(parts)))],
        usage_metadata=types.GenerateContentResponseUsageMetadata(
            prompt_token_count=120, candidates_token_count=15, thoughts_token_count=5))


class StubClient:
    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.models = SimpleNamespace(generate_content=self._generate)

    def _generate(self, **kwargs):
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def conversation(outcomes):
    return GeminiConversation(StubClient(outcomes), "stub-model", types.GenerateContentConfig())


@pytest.fixture
def no_sleep(monkeypatch):
    waits = []
    monkeypatch.setattr(gemini_client.time, "sleep", waits.append)
    return waits


def test_parses_tool_calls_text_and_usage():
    turn = conversation([response_with(
        types.Part(text="thinking...", thought=True),
        types.Part(text="Checking."),
        types.Part(function_call=types.FunctionCall(id="c1", name="run_sql", args={"sql": "SELECT 1"})),
    )]).send_user("q")
    assert turn.text == "Checking."  # thought text is not shown as the answer
    assert [(c.name, c.args, c.id) for c in turn.tool_calls] == [("run_sql", {"sql": "SELECT 1"}, "c1")]
    assert (turn.usage.input_tokens, turn.usage.output_tokens) == (120, 20)


def test_reads_retry_delay_from_retry_info_and_message():
    assert _retry_delay_seconds(rate_limit_error(delay="58s")) == 58.0
    no_info = errors.ClientError(429, {"error": {"code": 429, "message": "Please retry in 5.5s."}})
    assert _retry_delay_seconds(no_info) == 5.5


def test_waits_as_asked_then_succeeds(no_sleep):
    turn = conversation([rate_limit_error(delay="7s"), response_with(types.Part(text="ok"))]).send_user("q")
    assert turn.text == "ok" and no_sleep == [8.0] and turn.waited_s == 8.0


def test_daily_quota_is_not_retried(no_sleep):
    daily = rate_limit_error(message="Quota exceeded for requests per day.")
    assert _is_daily_quota(daily)
    with pytest.raises(LLMError, match="429"):
        conversation([daily]).send_user("q")
    assert no_sleep == []


def test_gives_up_after_repeated_rate_limits(no_sleep):
    outcomes = [rate_limit_error() for _ in range(gemini_client._MAX_RATE_LIMIT_WAITS + 1)]
    with pytest.raises(LLMError):
        conversation(outcomes).send_user("q")
    assert len(no_sleep) == gemini_client._MAX_RATE_LIMIT_WAITS


def test_empty_response_raises():
    empty = types.GenerateContentResponse(candidates=[])
    with pytest.raises(LLMError, match="no content"):
        conversation([empty]).send_user("q")
