"""Gemini adapter for the provider-neutral LLM interface (google-genai SDK)."""

from __future__ import annotations

import os
import re
import sys
import time

from google import genai
from google.genai import errors, types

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

# Fast and cheap, for development runs. Override with GEMINI_MODEL or --model.
DEFAULT_MODEL = "gemini-3.5-flash-lite"

# The SDK retries transient server errors with backoff. Kept short, with a
# per-request timeout, so an overloaded model fails in about two minutes
# instead of hanging.
_RETRY = types.HttpRetryOptions(
    attempts=3, initial_delay=2.0, max_delay=20.0, http_status_codes=[500, 502, 503, 504])
_TIMEOUT_MS = 45_000

# Rate limits (429) are handled here instead, because the API says how long to
# wait (often close to a minute on the free tier's per-minute quota).
_MAX_RATE_LIMIT_WAITS = 5
_MAX_WAIT_S = 90.0


def _retry_delay_seconds(e: errors.APIError) -> float | None:
    """The wait the API asked for, from its RetryInfo detail or its message."""
    details = (e.details or {}).get("error", {}).get("details", []) if isinstance(e.details, dict) else []
    for d in details:
        if str(d.get("@type", "")).endswith("RetryInfo") and d.get("retryDelay"):
            return float(str(d["retryDelay"]).rstrip("s"))
    match = re.search(r"retry in ([\d.]+)s", str(e.message or ""))
    return float(match.group(1)) if match else None


def _is_daily_quota(e: errors.APIError) -> bool:
    text = f"{e.message} {e.details}".lower()
    return "per day" in text or "perday" in text


class GeminiClient:
    def __init__(self, model: str | None = None, api_key: str | None = None):
        api_key = api_key or os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise LLMError("GEMINI_API_KEY is not set.")
        self.model = model or os.getenv("GEMINI_MODEL") or DEFAULT_MODEL
        self._client = genai.Client(api_key=api_key, http_options=types.HttpOptions(
            retry_options=_RETRY, timeout=_TIMEOUT_MS))

    def start(self, system_prompt: str, tools: list[ToolSpec],
              deadline: float | None = None) -> GeminiConversation:
        config = types.GenerateContentConfig(
            system_instruction=system_prompt,
            max_output_tokens=MAX_OUTPUT_TOKENS,
            tools=[types.Tool(function_declarations=[
                types.FunctionDeclaration(name=t.name, description=t.description,
                                          parameters_json_schema=t.parameters)
                for t in tools])],
            # "ANY" makes the model call a tool on every turn, so it must finish
            # through the final_answer tool rather than free text.
            tool_config=types.ToolConfig(
                function_calling_config=types.FunctionCallingConfig(mode=types.FunctionCallingConfigMode.ANY)),
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
        )
        return GeminiConversation(self._client, self.model, config, deadline)


class GeminiConversation:
    def __init__(self, client: genai.Client, model: str, config: types.GenerateContentConfig,
                 deadline: float | None = None):
        self._client, self._model, self._config, self._deadline = client, model, config, deadline
        self._contents: list[types.Content] = []

    def send_user(self, text: str) -> ModelTurn:
        self._contents.append(types.Content(role="user", parts=[types.Part(text=text)]))
        return self._generate()

    def send_tool_results(self, results: list[ToolResult]) -> ModelTurn:
        parts = [types.Part(function_response=types.FunctionResponse(
            id=r.call.id, name=r.call.name, response=r.content)) for r in results]
        self._contents.append(types.Content(role="user", parts=parts))
        return self._generate()

    def _call_api(self) -> tuple[types.GenerateContentResponse, float]:
        waited = 0.0
        for attempt in range(_MAX_RATE_LIMIT_WAITS + 1):
            config = self._config
            if self._deadline is not None:
                remaining = self._deadline - time.monotonic()
                if remaining <= 1:
                    raise LLMTimeout("Out of time before calling Gemini.")
                config = config.model_copy(update={"http_options": types.HttpOptions(
                    timeout=int(min(remaining * 1000, _TIMEOUT_MS)),
                    retry_options=types.HttpRetryOptions(attempts=1))})
            try:
                response = self._client.models.generate_content(
                    model=self._model, contents=self._contents, config=config)
                return response, waited
            except errors.APIError as e:
                if e.code != 429 or attempt == _MAX_RATE_LIMIT_WAITS or _is_daily_quota(e):
                    raise LLMError(f"Gemini API error {e.code}: {e.message}") from e
                wait = min((_retry_delay_seconds(e) or 15.0) + 1.0, _MAX_WAIT_S)
                if self._deadline is not None and time.monotonic() + wait > self._deadline:
                    raise LLMTimeout(f"Gemini asked to wait {wait:.0f} s, past the deadline: {e.message}") from e
                print(f"  (rate limited by Gemini, waiting {wait:.0f} s)", file=sys.stderr, flush=True)
                time.sleep(wait)
                waited += wait
        raise AssertionError("unreachable")

    def _generate(self) -> ModelTurn:
        response, waited = self._call_api()

        candidate = response.candidates[0] if response.candidates else None
        if candidate is None or candidate.content is None or not candidate.content.parts:
            reason = candidate.finish_reason if candidate else response.prompt_feedback
            raise LLMError(f"Gemini returned no content (reason: {reason}).")

        # Keep the model's turn exactly as returned: it can carry thought
        # signatures that Gemini needs to see again on the next call.
        self._contents.append(candidate.content)

        parts = candidate.content.parts
        calls = [ToolCall(name=p.function_call.name, args=dict(p.function_call.args or {}),
                          id=p.function_call.id)
                 for p in parts if p.function_call is not None]
        text = "".join(p.text for p in parts if p.text and not p.thought)
        meta = response.usage_metadata
        usage = Usage(
            input_tokens=(meta.prompt_token_count or 0) if meta else 0,
            output_tokens=((meta.candidates_token_count or 0) + (meta.thoughts_token_count or 0)) if meta else 0,
        )
        return ModelTurn(text=text, tool_calls=calls, usage=usage, waited_s=waited)
