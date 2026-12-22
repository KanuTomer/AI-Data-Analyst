"""Web API for the agent.

    uvicorn logiquery.api:app --reload --port 8000

POST /api/ask     {"question": "..."} -> answer, status, SQL, result table, stats
GET  /api/health  version and database status
"""

from __future__ import annotations

import logging
import os
import uuid
from functools import lru_cache
from typing import Any

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator

from . import __version__
from .agent import Agent, AgentConfig, to_jsonable
from .db import connect_ro
from .llm import LLMError
from .providers import create_llm
from .ratelimit import RateLimiter, client_address

MAX_ROWS_TO_BROWSER = 200  # the table shows a preview; the full result is capped at 1,000 rows anyway
MAX_QUESTION_CHARS = 500
WEB_AGENT_CONFIG = AgentConfig(deadline_s=60)  # a visitor is waiting; real answers take under 15 s

log = logging.getLogger(__name__)


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=MAX_QUESTION_CHARS)

    @field_validator("question")
    @classmethod
    def not_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("Question is empty.")
        return v.strip()


class Stats(BaseModel):
    model: str
    llm_calls: int
    sql_attempts: int
    failed_queries: int
    tokens: int
    seconds: float


class AskResponse(BaseModel):
    status: str  # answered | cannot_answer | refused | gave_up | error
    answer: str
    sql: str | None
    columns: list[str]
    rows: list[list[Any]]
    row_count: int       # rows in the full result (itself capped by the safe query tool)
    truncated: bool      # true if the browser gets fewer rows than the result has
    stats: Stats


@lru_cache(maxsize=1)
def get_agent() -> Agent:
    """One agent for the process, created on first use so the app starts without an API key."""
    return Agent(create_llm(), WEB_AGENT_CONFIG)


def create_app() -> FastAPI:
    app = FastAPI(title="LogiQuery", version=__version__)
    limiter = RateLimiter.from_env()
    origins = os.getenv("ALLOWED_ORIGINS") or "http://localhost:5173,http://127.0.0.1:5173"
    app.add_middleware(CORSMiddleware, allow_origins=[o.strip() for o in origins.split(",") if o.strip()],
                       allow_methods=["GET", "POST"], allow_headers=["Content-Type"])

    @app.exception_handler(LLMError)
    def not_configured(request: Request, e: LLMError) -> JSONResponse:
        log.error("Model client could not be created: %s", e)
        return JSONResponse({"detail": "The AI service isn't set up on this server."}, status_code=503)

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        try:
            with connect_ro() as conn:
                conn.execute("SELECT 1 FROM shipments LIMIT 1")
            database = "ok"
        except Exception as e:  # noqa: BLE001 - report, don't crash
            database = f"unavailable: {type(e).__name__}"
        return {"version": __version__, "database": database}

    # A plain def: FastAPI runs it in a worker thread, so slow model calls don't block other requests.
    @app.post("/api/ask", response_model=AskResponse)
    def ask(req: AskRequest, request: Request, agent: Agent = Depends(get_agent)) -> AskResponse:
        limited = limiter.check(client_address(dict(request.headers), request.client and request.client.host))
        if limited:
            raise HTTPException(status_code=429, detail=limited)
        question_id = f"web-{uuid.uuid4().hex[:12]}"  # links the question to its queries in the logs
        try:
            a = agent.ask(req.question, question_id=question_id)
        except Exception:
            # Raised as an HTTPException so the reply keeps its CORS headers. Without them the
            # browser hides the error and the page can only say the server is unreachable.
            log.exception("Question %s crashed", question_id)
            raise HTTPException(status_code=500, detail="Something went wrong on the server.") from None
        result = a.result if a.result is not None and a.result.ok else None
        rows = [[to_jsonable(v) for v in row] for row in result.rows[:MAX_ROWS_TO_BROWSER]] if result else []
        row_count = result.row_count if result else 0
        return AskResponse(
            status=a.status,
            answer=a.answer or "No answer was produced.",
            sql=a.sql,
            columns=result.columns if result else [],
            rows=rows,
            row_count=row_count,
            truncated=bool(result) and (row_count > len(rows) or result.truncated),
            stats=Stats(model=getattr(agent.llm, "label", agent.llm.model), llm_calls=a.llm_calls,
                        sql_attempts=a.sql_attempts, failed_queries=a.failed_queries,
                        tokens=a.input_tokens + a.output_tokens,
                        seconds=round((a.elapsed_ms - a.waited_ms) / 1000, 2)),
        )

    return app


app = create_app()
