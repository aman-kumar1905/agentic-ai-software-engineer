from limiter.storage import InMemoryBucketStore


class SlidingWindowLimiter:
    """Enforces max_requests within a sliding window of window_seconds."""

    def __init__(
        self,
        max_requests: int = 5,
        window_seconds: float = 60.0,
        store: InMemoryBucketStore | None = None,
    ) -> None:
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self.store = store or InMemoryBucketStore()

    def allow_request(self, key: str, now: float) -> bool:
        """Returns True if the request at timestamp `now` is permitted."""
        q = self.store.get_queue(key)
        cutoff = now - self.window_seconds

        # BUG: Strict `<` leaves timestamps at exact boundary (`ts == cutoff`) inside the window!
        while q and q[0] < cutoff:
            q.popleft()

        if len(q) >= self.max_requests:
            return False

        q.append(now)
        return True

    def remaining(self, key: str, now: float) -> int:
        q = self.store.get_queue(key)
        cutoff = now - self.window_seconds
        active = sum(1 for ts in q if ts > cutoff)
        return max(0, self.max_requests - active)
