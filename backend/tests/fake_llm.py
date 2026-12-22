"""A scripted stand-in for a real model, so the agent loop can be tested with no API cost."""

from __future__ import annotations

from logiquery.llm import ModelTurn, ToolCall, ToolResult, ToolSpec, Usage


def call(name: str, **args) -> ModelTurn:
    """A model turn that requests one tool call."""
    return ModelTurn(tool_calls=[ToolCall(name=name, args=args, id=f"id-{name}")],
                     usage=Usage(input_tokens=100, output_tokens=10))


def text(message: str) -> ModelTurn:
    return ModelTurn(text=message, usage=Usage(input_tokens=100, output_tokens=10))


class FakeLLM:
    model = "fake-model"

    def __init__(self, turns: list[ModelTurn]):
        self.turns = list(turns)
        self.sent: list[tuple[str, object]] = []  # everything the agent sent to the "model"
        self.system_prompt = ""
        self.tools: list[ToolSpec] = []

    def start(self, system_prompt: str, tools: list[ToolSpec], deadline: float | None = None) -> FakeLLM:
        self.system_prompt, self.tools, self.deadline = system_prompt, tools, deadline
        return self

    def send_user(self, message: str) -> ModelTurn:
        self.sent.append(("user", message))
        return self._next()

    def send_tool_results(self, results: list[ToolResult]) -> ModelTurn:
        self.sent.append(("tool_results", results))
        return self._next()

    def _next(self) -> ModelTurn:
        if not self.turns:
            raise AssertionError("The agent asked the model for more turns than were scripted.")
        return self.turns.pop(0)

    def tool_results(self) -> list[ToolResult]:
        return [r for kind, batch in self.sent if kind == "tool_results" for r in batch]
