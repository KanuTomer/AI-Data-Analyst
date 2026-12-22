"""OpenAI adapter for the provider-neutral LLM interface.

Two API modes:
  responses (default) - the Responses API, which OpenAI's GPT-6 Luna docs recommend for
                        function calling. Reasoning can be on: each turn's reasoning items
                        are replayed with the tool outputs (stateless, store=False, encrypted
                        reasoning), so the model keeps its chain of thought between tool calls.
  chat                - Chat Completions. Luna only allows tools there with reasoning "none".
"""

from __future__ import annotations

import json
import os
import time
from collections.abc import Callable
from typing import Any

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
# "low" follows OpenAI's GPT-6 guide ("start with low"). On this benchmark none, low and
# medium all scored 29-30/30 at similar cost (README, "Tuning gpt-6-luna").
DEFAULT_REASONING = "low"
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
            specs = [{"type": "function",
                      "function": {"name": t.name, "description": t.description, "parameters": t.parameters}}
                     for t in tools]
            return OpenAIConversation(client, self.model, system_prompt, specs, deadline)
        specs = [{"type": "function", "name": t.name, "description": t.description,
                  "parameters": t.parameters, "strict": False} for t in tools]
        return OpenAIResponsesConversation(client, self.model, system_prompt, specs,
                                           self.reasoning_effort, deadline)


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
                 tools: list[dict], deadline: float | None):
        self._client, self._model, self._tools, self._deadline = client, model, tools, deadline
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
                  "tool_choice": "required",
                  # gpt-6-luna allows tools on Chat Completions only without reasoning.
                  "reasoning_effort": "none", "max_completion_tokens": MAX_OUTPUT_TOKENS}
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
