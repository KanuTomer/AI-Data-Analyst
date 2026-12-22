"""Pick the LLM client from settings, shared by the command line and the web API."""

from __future__ import annotations

import os

from .gemini_client import GeminiClient
from .llm import LLMClient
from .openai_client import LocalClient, OpenAIClient


def create_llm(provider: str | None = None, model: str | None = None,
               reasoning: str | None = None, openai_api: str | None = None) -> LLMClient:
    """Arguments override .env (LLM_PROVIDER, OPENAI_*, GEMINI_*, LOCAL_*); the default is OpenAI."""
    provider = provider or os.getenv("LLM_PROVIDER") or "openai"
    if provider == "gemini":
        return GeminiClient(model=model)
    if provider == "openai":
        return OpenAIClient(model=model, api=openai_api, reasoning_effort=reasoning)
    if provider == "local":
        return LocalClient(model=model)
    raise ValueError(f"Unknown LLM provider {provider!r}; use 'openai', 'gemini' or 'local'.")
