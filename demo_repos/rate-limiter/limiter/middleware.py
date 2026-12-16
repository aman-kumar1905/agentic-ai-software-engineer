from limiter.window import SlidingWindowLimiter


class RateLimitExceeded(Exception):
    """Raised when a tenant exceeds its sliding-window request quota."""


class RateLimitGuard:
    """Middleware guard enforcing per-tenant sliding-window limits."""

    def __init__(self, limiter: SlidingWindowLimiter) -> None:
        self.limiter = limiter

    def check(self, tenant_id: str, now: float) -> None:
        if not self.limiter.allow_request(tenant_id, now=now):
            raise RateLimitExceeded(f"Rate limit exceeded for tenant '{tenant_id}'")
