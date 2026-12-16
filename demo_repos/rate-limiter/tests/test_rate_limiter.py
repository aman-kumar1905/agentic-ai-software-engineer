import pytest
from limiter import RateLimitExceeded, RateLimitGuard, SlidingWindowLimiter


def test_allows_within_window():
    lim = SlidingWindowLimiter(max_requests=2, window_seconds=10.0)
    assert lim.allow_request("t1", now=100.0) is True
    assert lim.allow_request("t1", now=105.0) is True
    assert lim.allow_request("t1", now=106.0) is False


def test_exact_boundary_expiration_allows_new_request():
    lim = SlidingWindowLimiter(max_requests=2, window_seconds=10.0)
    assert lim.allow_request("t1", now=100.0) is True
    assert lim.allow_request("t1", now=105.0) is True
    # At t=110.0, t=100.0 is exactly 10.0s old (expired) and must be evicted
    assert lim.allow_request("t1", now=110.0) is True
    assert lim.remaining("t1", now=110.0) == 0


def test_middleware_raises_on_limit():
    guard = RateLimitGuard(SlidingWindowLimiter(max_requests=1, window_seconds=5.0))
    guard.check("tenant-x", now=50.0)
    with pytest.raises(RateLimitExceeded):
        guard.check("tenant-x", now=51.0)
