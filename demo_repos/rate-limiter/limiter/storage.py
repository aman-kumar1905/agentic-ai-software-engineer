from collections import deque


class InMemoryBucketStore:
    """Stores per-key request timestamp queues."""

    def __init__(self) -> None:
        self._buckets: dict[str, deque[float]] = {}

    def get_queue(self, key: str) -> deque[float]:
        if key not in self._buckets:
            self._buckets[key] = deque()
        return self._buckets[key]

    def clear(self, key: str) -> None:
        self._buckets.pop(key, None)
