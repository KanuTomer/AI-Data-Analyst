"""Provider-neutral types for talking to an LLM with tools.

The agent loop depends only on these, so swapping Gemini for OpenAI or a
scripted fake (in the tests) needs no change to the loop.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    parameters: dict[str, Any]  # JSON Schema for the arguments


@dataclass(frozen=True)
class ToolCall:
    name: str
    args: dict[str, Any]
    id: str | None = None


@dataclass(frozen=True)
class ToolResult:
    call: ToolCall
    content: dict[str, Any]


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0  # includes any "thinking" tokens


@dataclass
class ModelTurn:
    text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    usage: Usage = field(default_factory=Usage)
    waited_s: float = 0.0  # time spent waiting on rate limits, excluded from latency


class LLMError(RuntimeError):
    """The model API failed or returned nothing usable. The text can name accounts or keys,
    so it goes to the logs and is never shown to a visitor."""


class LLMTimeout(LLMError):
    """The question's deadline passed while waiting for the model."""


# Upper bound per model call, hidden reasoning included. Real answers use a few hundred.
MAX_OUTPUT_TOKENS = 8_000


class Conversation(Protocol):
    def send_user(self, text: str) -> ModelTurn: ...
    def send_tool_results(self, results: list[ToolResult]) -> ModelTurn: ...


class LLMClient(Protocol):
    model: str

    def start(self, system_prompt: str, tools: list[ToolSpec],
              deadline: float | None = None) -> Conversation:
        """`deadline` is a time.monotonic() value; past it, calls raise LLMTimeout.
        None means wait as long as the provider needs (benchmark runs)."""
        ...
