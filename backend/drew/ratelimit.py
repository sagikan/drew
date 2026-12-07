import math
import time
from collections import deque
from collections.abc import Callable

from starlette.requests import Request

from .shared.state_machine import create_machine

# Past this many callers, the ones idle for a whole window are forgotten
MAX_KEYS = 10_000
# A caller is open while they have hits left in the window, then full until their oldest hit leaves it
QUOTA = create_machine(
    "rate limit",
    initial="open",
    states={
        "open": {"hit": ["open", "full"]},
        "full": {"expire": "open"},
    },
)


class RateLimiter:
    """Allows each caller `limit` hits per sliding window. Kept in memory, so it counts per process"""

    def __init__(self, limit: int, window: float, clock: Callable[[], float] = time.monotonic):
        """Starts with no hits; `window` is in seconds, and tests pass their own clock"""
        self.limit = limit
        self.window = window
        self.clock = clock
        self.hits: dict[str, deque[float]] = {}

    def hit(self, key: str) -> int:
        """Records a hit; returns 0 when it's allowed, or else the seconds until the caller may try again"""
        now = self.clock()
        hits = self.hits.setdefault(key, deque())

        while hits and hits[0] <= now - self.window:
            hits.popleft()

        state = quota_state(len(hits), self.limit)
        after = quota_state(len(hits) + 1, self.limit)

        if not QUOTA.can(state, "hit", after):
            return max(1, math.ceil(hits[0] + self.window - now))

        hits.append(now)

        if len(self.hits) > MAX_KEYS:
            self.forget_idle(now)

        return 0

    def forget_idle(self, now: float) -> None:
        """Drops the callers with no hits left in the window"""
        for key in [key for key, hits in self.hits.items() if not hits or hits[-1] <= now - self.window]:
            del self.hits[key]


def quota_state(hits: int, limit: int) -> str:
    """Returns a caller's QUOTA state from their hits in the window"""
    return "full" if hits >= limit else "open"


def client_ip(request: Request, trust_proxy: int) -> str:
    """Finds the caller's address: behind `trust_proxy` proxies, that many entries from the right of X-Forwarded-For"""
    # Entries further left are whatever the caller chose to send
    if trust_proxy:
        forwarded = [entry.strip() for entry in request.headers.get("x-forwarded-for", "").split(",") if entry.strip()]

        if forwarded:
            return forwarded[-min(trust_proxy, len(forwarded))]

    return request.client.host if request.client else "unknown"
