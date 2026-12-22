"""In-memory rate limits for the public demo, to slow down heavy use.

Two limits:
  * per client:  at most N questions per minute from one IP address
  * global:      at most M questions per rolling 24 hours in total, even if someone
                 rotates IP addresses

The counts live in memory, so they start again whenever the server restarts. On a free
host that sleeps when idle, that is several times a day. The hard cap on spending is the
monthly limit set in the model provider's dashboard, not this file.
"""

from __future__ import annotations

import os
import threading
import time
from collections import defaultdict, deque
from collections.abc import Callable


class RateLimiter:
    def __init__(self, per_minute: int, per_day: int, clock: Callable[[], float] = time.monotonic):
        self.per_minute, self.per_day, self._clock = per_minute, per_day, clock
        self._by_client: dict[str, deque[float]] = defaultdict(deque)
        self._all: deque[float] = deque()
        self._lock = threading.Lock()

    @classmethod
    def from_env(cls) -> RateLimiter:
        return cls(per_minute=int(os.getenv("RATE_LIMIT_PER_MINUTE") or 6),
                   per_day=int(os.getenv("RATE_LIMIT_PER_DAY") or 300))

    def check(self, client: str) -> str | None:
        """Record a question from `client`. Returns None if allowed, else a message for the user."""
        now = self._clock()
        with self._lock:
            _drop_older(self._all, now - 86_400)
            if len(self._all) >= self.per_day:
                return "The demo has reached its daily question limit. Please try again tomorrow."
            recent = self._by_client[client]
            _drop_older(recent, now - 60)
            if len(recent) >= self.per_minute:
                wait = max(1, int(recent[0] + 60 - now) + 1)
                return f"You're asking quickly. Please wait about {wait} seconds and try again."
            recent.append(now)
            for idle in [c for c, times in self._by_client.items() if not times or times[-1] <= now - 60]:
                del self._by_client[idle]  # otherwise every address ever seen stays in memory
            self._all.append(now)
            return None


def _drop_older(times: deque[float], cutoff: float) -> None:
    while times and times[0] <= cutoff:
        times.popleft()


def client_address(headers: dict[str, str], peer: str | None) -> str:
    """The caller's IP. Behind a hosting proxy (TRUST_PROXY=1) it comes from a header.

    Render sits behind Cloudflare, which overwrites CF-Connecting-IP with the real address,
    so a client cannot forge it. X-Forwarded-For is the fallback: its first entry can be
    forged, and its last may be a proxy shared by every visitor.
    """
    if os.getenv("TRUST_PROXY") == "1":
        if cloudflare := headers.get("cf-connecting-ip", "").strip():
            return cloudflare
        if forwarded := headers.get("x-forwarded-for", ""):
            return forwarded.split(",")[-1].strip()
    return peer or "unknown"
