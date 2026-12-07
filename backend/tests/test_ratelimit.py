import pytest
from starlette.requests import Request

from drew.ratelimit import RateLimiter, client_ip, quota_state


def request_from(host: str, forwarded: str | None = None) -> Request:
    """Builds a request from a socket address, with an X-Forwarded-For header when given"""
    headers = [(b"x-forwarded-for", forwarded.encode())] if forwarded else []

    return Request({"type": "http", "headers": headers, "client": (host, 1234)})


class TestRateLimiterHit:
    def test_counts_hits_in_a_sliding_window(self):
        now = [0.0]
        limiter = RateLimiter(2, 60, clock=lambda: now[0])
        waits = []

        for moment in (0, 30, 30, 60):
            now[0] = moment
            waits.append(limiter.hit("a"))

        assert waits == [0, 0, 30, 0]

    def test_counts_each_caller_apart(self):
        limiter = RateLimiter(1, 60, clock=lambda: 0.0)
        waits = [limiter.hit("a"), limiter.hit("b"), limiter.hit("a")]

        assert waits == [0, 0, 60]


class TestRateLimiterForgetIdle:
    def test_drops_callers_idle_for_a_whole_window(self):
        now = [0.0]
        limiter = RateLimiter(2, 60, clock=lambda: now[0])
        limiter.hit("idle")
        now[0] = 50
        limiter.hit("active")
        limiter.forget_idle(70)

        assert list(limiter.hits) == ["active"]


class TestQuotaState:
    @pytest.mark.parametrize("hits, expected", [(0, "open"), (1, "open"), (2, "full"), (3, "full")])
    def test_is_full_once_the_window_is_used_up(self, hits, expected):
        assert quota_state(hits, 2) == expected


class TestClientIp:
    @pytest.mark.parametrize(
        "trust_proxy, expected", [(0, "10.0.0.1"), (1, "203.0.113.9"), (2, "1.1.1.1"), (5, "1.1.1.1")]
    )
    def test_trusts_only_the_proxies_in_front(self, trust_proxy, expected):
        request = request_from("10.0.0.1", "1.1.1.1, 203.0.113.9")

        assert client_ip(request, trust_proxy) == expected

    def test_uses_the_socket_without_a_forwarded_header(self):
        request = request_from("10.0.0.1")

        assert client_ip(request, 1) == "10.0.0.1"
