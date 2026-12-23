"""OpenAI adapter for the provider-neutral LLM interface.

Two API modes:
  responses (default) - the Responses API, which OpenAI's GPT-6 Luna docs recommend for
                        function calling. Reasoning can be on: each turn's reasoning items
                        are replayed with the tool outputs (stateless, store=False, encrypted
                        reasoning), so the model keeps its chain of thought between tool calls.
  chat                - Chat Completions. Luna only allows tools there with reasoning "none".

LocalClient uses the same Chat Completions code for a model served on this computer by
llama.cpp's llama-server, which speaks the same protocol.
"""

from __future__ import annotations

import json
import os
import time
from collections.abc import Callable
from typing import Any
from urllib.parse import urlsplit

import openai

from . import db  # noqa: F401  (loads .env)
from .llm import (
    MAX_OUTPUT_TOKENS,
    LLMError,
    LLMTimeout,
    ModelTurn,
    ToolCall,
    ToolResult,
    ToolSpec,
    Usage,
)

DEFAULT_MODEL = "gpt-6-luna"  # cheapest GPT-6 tier; override with OPENAI_MODEL or --model
DEFAULT_API = "responses"
LOCAL_MAX_OUTPUT_TOKENS = 1_500  # a small model that starts repeating itself must not run on for minutes
# "low" follows OpenAI's GPT-6 guide ("start with low"). On this benchmark none, low and
# medium all scored 29-30/30 at similar cost (README, "Tuning gpt-6-luna").
DEFAULT_REASONING = "low"
DEFAULT_LOCAL_URL = "http://127.0.0.1:8080/v1"  # llama-server's default address
REASONING_EFFORTS = ("none", "low", "medium", "high", "xhigh", "max")


class OpenAIClient:
    def __init__(self, model: str | None = None, api_key: str | None = None,
                 api: str | None = None, reasoning_effort: str | None = None):
        api_key = api_key or os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise LLMError("OPENAI_API_KEY is not set.")
        self.model = model or os.getenv("OPENAI_MODEL") or DEFAULT_MODEL
        self.api = api or os.getenv("OPENAI_API_MODE") or DEFAULT_API
        self.reasoning_effort = reasoning_effort or os.getenv("OPENAI_REASONING_EFFORT") or DEFAULT_REASONING
        if self.api not in ("responses", "chat"):
            raise LLMError(f"OPENAI_API_MODE must be 'responses' or 'chat', got {self.api!r}.")
        if self.reasoning_effort not in REASONING_EFFORTS:
            raise LLMError(f"Reasoning effort must be one of {REASONING_EFFORTS}, got {self.reasoning_effort!r}.")
        if self.api == "chat" and self.reasoning_effort != "none":
            raise LLMError("Chat Completions only supports tools with reasoning effort 'none'; use the responses API.")
        self.label = f"{self.model} ({self.api}, reasoning {self.reasoning_effort})"
        # The SDK retries 429s and 5xx with backoff, honouring Retry-After.
        self._client = openai.OpenAI(api_key=api_key, max_retries=5, timeout=90.0)

    def start(self, system_prompt: str, tools: list[ToolSpec], deadline: float | None = None):
        # With a deadline, _call() does its own short retry instead of the SDK's long ones.
        client = self._client if deadline is None else self._client.with_options(max_retries=0)
        if self.api == "chat":
            return OpenAIConversation(client, self.model, system_prompt, _chat_specs(tools), deadline)
        specs = [{"type": "function", "name": t.name, "description": t.description,
                  "parameters": t.parameters, "strict": False} for t in tools]
        return OpenAIResponsesConversation(client, self.model, system_prompt, specs,
                                           self.reasoning_effort, deadline)


class LocalClient:
    """A model running on this computer. Only for local use: the deployed app has no such server."""

    def __init__(self, model: str | None = None, base_url: str | None = None):
        self.model = model or os.getenv("LOCAL_MODEL") or "local"
        self.base_url = base_url or os.getenv("LOCAL_LLM_URL") or DEFAULT_LOCAL_URL
        host = urlsplit(self.base_url).hostname
        if host not in ("127.0.0.1", "localhost", "::1"):
            raise LLMError(f"LOCAL_LLM_URL must point to this computer, got {host!r}.")
        # 0 always picks the most likely word, so that repeated runs differ as little as possible.
        raw = os.getenv("LOCAL_TEMPERATURE") or "0"
        try:
            self.temperature = float(raw)
        except ValueError:
            self.temperature = -1.0
        if not 0 <= self.temperature <= 2:
            raise LLMError(f"LOCAL_TEMPERATURE must be a number from 0 to 2, got {raw!r}.")
        self.label = f"{self.model} (local, {self.base_url}, temperature {self.temperature:g})"
        # No key is needed; the SDK insists on a value. The first call also reads the long prompt.
        self._client = openai.OpenAI(api_key="not-needed", base_url=self.base_url, max_retries=0, timeout=300.0)

    def start(self, system_prompt: str, tools: list[ToolSpec], deadline: float | None = None):
        settings = {"temperature": self.temperature, "max_tokens": LOCAL_MAX_OUTPUT_TOKENS,
                    "extra_body": {"chat_template_kwargs": {"enable_thinking": False}}}
        return LocalConversation(self._client, self.model, system_prompt, _chat_specs(tools), deadline, settings)


def _chat_specs(tools: list[ToolSpec]) -> list[dict]:
    return [{"type": "function", "function": {"name": t.name, "description": t.description, "parameters": t.parameters}}
            for t in tools]


def _call(create: Callable[..., Any], kwargs: dict[str, Any], deadline: float | None) -> Any:
    """Call the API. With a deadline, never wait past it and retry a passing failure once."""
    for last_try in (deadline is None, True):
        if deadline is not None:
            remaining = deadline - time.monotonic()
            if remaining <= 1:
                raise LLMTimeout("Out of time before calling OpenAI.")
            kwargs = {**kwargs, "timeout": remaining}
        try:
            return create(**kwargs)
        except openai.APITimeoutError as e:
            raise (LLMError if deadline is None else LLMTimeout)(f"OpenAI timed out: {e}") from e
        except (openai.RateLimitError, openai.InternalServerError, openai.APIConnectionError) as e:
            if last_try:
                raise LLMError(f"OpenAI API error: {e}") from e
            time.sleep(1.0)
        except openai.APIError as e:
            raise LLMError(f"OpenAI API error: {e}") from e
    raise AssertionError("unreachable")


def _parse_args(raw: str | None) -> dict[str, Any]:
    try:
        args = json.loads(raw or "{}")
    except json.JSONDecodeError:
        return {}
    return args if isinstance(args, dict) else {}


class OpenAIResponsesConversation:
    """Responses API, stateless: the whole conversation is sent each turn."""

    def __init__(self, client: openai.OpenAI, model: str, system_prompt: str, tools: list[dict],
                 reasoning_effort: str, deadline: float | None):
        self._client, self._model, self._tools = client, model, tools
        self._instructions, self._effort, self._deadline = system_prompt, reasoning_effort, deadline
        self._input: list[Any] = []

    def send_user(self, text: str) -> ModelTurn:
        self._input.append({"role": "user", "content": text})
        return self._generate()

    def send_tool_results(self, results: list[ToolResult]) -> ModelTurn:
        for r in results:
            self._input.append({"type": "function_call_output", "call_id": r.call.id,
                                "output": json.dumps(r.content, default=str)})
        return self._generate()

    def _generate(self) -> ModelTurn:
        kwargs: dict[str, Any] = {
            "model": self._model, "instructions": self._instructions, "input": self._input,
            "tools": self._tools,
            "tool_choice": "required",  # call a tool every turn, so the agent finishes via final_answer
            "reasoning": {"effort": self._effort},
            # Nothing is stored at OpenAI; reasoning comes back encrypted so it can be replayed.
            "store": False, "include": ["reasoning.encrypted_content"],
            "max_output_tokens": MAX_OUTPUT_TOKENS,
        }
        response = _call(self._client.responses.create, kwargs, self._deadline)
        if not response.output:
            raise LLMError("OpenAI returned no output.")

        # Replay every output item (reasoning included) on the next turn, as the docs advise.
        self._input.extend(response.output)
        calls = [ToolCall(name=item.name, args=_parse_args(item.arguments), id=item.call_id)
                 for item in response.output if item.type == "function_call"]
        u = response.usage
        usage = Usage(input_tokens=u.input_tokens if u else 0, output_tokens=u.output_tokens if u else 0)
        return ModelTurn(text=response.output_text or "", tool_calls=calls, usage=usage)


class OpenAIConversation:
    """Chat Completions (tools only with reasoning 'none' on GPT-6 Luna)."""

    def __init__(self, client: openai.OpenAI, model: str, system_prompt: str,
                 tools: list[dict], deadline: float | None, settings: dict[str, Any] | None = None):
        self._client, self._model, self._tools, self._deadline = client, model, tools, deadline
        # gpt-6-luna allows tools on Chat Completions only without reasoning.
        self._settings = settings or {"reasoning_effort": "none", "max_completion_tokens": MAX_OUTPUT_TOKENS}
        self._messages: list[dict] = [{"role": "system", "content": system_prompt}]

    def send_user(self, text: str) -> ModelTurn:
        self._messages.append({"role": "user", "content": text})
        return self._generate()

    def send_tool_results(self, results: list[ToolResult]) -> ModelTurn:
        for r in results:
            self._messages.append({"role": "tool", "tool_call_id": r.call.id,
                                   "content": json.dumps(r.content, default=str)})
        return self._generate()

    def _generate(self) -> ModelTurn:
        kwargs = {"model": self._model, "messages": self._messages, "tools": self._tools,
                  # "required" makes the model call a tool every turn, so it finishes via final_answer.
                  "tool_choice": "required", **self._settings}
        response = _call(self._client.chat.completions.create, kwargs, self._deadline)

        if not response.choices:
            raise LLMError("OpenAI returned no choices.")
        message = response.choices[0].message
        self._messages.append(message.model_dump(exclude_none=True))

        calls = [ToolCall(name=tc.function.name, args=_parse_args(tc.function.arguments), id=tc.id)
                 for tc in message.tool_calls or []]
        u = response.usage
        usage = Usage(input_tokens=u.prompt_tokens if u else 0, output_tokens=u.completion_tokens if u else 0)
        return ModelTurn(text=message.content or "", tool_calls=calls, usage=usage)


class LocalConversation(OpenAIConversation):
    """A small model may ramble until it hits the length limit in the middle of a tool call.

    llama-server reports that as a server error. It is the model's mistake, not an outage, so it
    becomes a turn without a tool call and the agent asks once more, as it would for any model.
    """

    def _generate(self) -> ModelTurn:
        try:
            return super()._generate()
        except LLMError as e:
            if "Failed to parse tool call arguments" not in str(e):
                raise
            return ModelTurn(text="", tool_calls=[], usage=Usage())
