"""
Authentication and Tenant Verification for the sandbox worker API.

Provides:
1. Bearer-token authentication for the sandbox worker's own API (WORKER_AUTH_TOKEN).
2. HMAC-SHA256 request signing and tenant identity binding (TENANT_SIGNING_SECRET).
3. Replay protection with bounded TTL nonce tracking.
4. Support for smooth key rotation via TENANT_SIGNING_SECRET_PREVIOUS.
"""
import hashlib
import hmac
import threading
import time
from typing import Dict, Optional, Tuple

from sandbox_worker import config


def verify_token(provided_token: Optional[str], expected_token: str) -> bool:
    """Constant-time comparison via hmac.compare_digest.

    Fails closed: an unset/empty expected_token (WORKER_AUTH_TOKEN not
    configured) can never match any provided value, including another
    empty string - a worker that forgot to set WORKER_AUTH_TOKEN rejects
    every request rather than silently accepting unauthenticated ones.
    """
    if not provided_token or not expected_token:
        return False
    return hmac.compare_digest(provided_token, expected_token)


def build_canonical_tenant_payload(
    method: str,
    path: str,
    execution_id: str,
    tenant_id: str,
    timestamp: str,
    nonce: str,
) -> str:
    """
    Constructs the canonical payload string for HMAC signature generation and verification.
    Format: METHOD:PATH:EXECUTION_ID:TENANT_ID:TIMESTAMP:NONCE
    """
    return f"{method.upper()}:{path}:{execution_id}:{tenant_id}:{timestamp}:{nonce}"


def create_tenant_signature(
    secret: str,
    method: str,
    path: str,
    execution_id: str,
    tenant_id: str,
    timestamp: str,
    nonce: str,
) -> str:
    """Generates hex HMAC-SHA256 signature for canonical tenant payload."""
    canonical_payload = build_canonical_tenant_payload(
        method=method,
        path=path,
        execution_id=execution_id,
        tenant_id=tenant_id,
        timestamp=timestamp,
        nonce=nonce,
    )
    return hmac.new(
        key=secret.encode("utf-8"),
        msg=canonical_payload.encode("utf-8"),
        digestmod=hashlib.sha256,
    ).hexdigest()


class NonceReplayCache:
    """
    Thread-safe in-memory cache tracking (tenant_id, nonce) -> timestamp.
    Enforces replay protection and tenant fairness within a single-process worker instance.
    Bounds per-tenant quota, global capacity, and tenant bucket metadata.
    """

    def __init__(
        self,
        ttl_seconds: float = config.NONCE_CACHE_TTL_SECONDS,
        max_global_entries: int = getattr(config, "NONCE_CACHE_GLOBAL_MAX", 10000),
        max_per_tenant_entries: int = getattr(config, "NONCE_CACHE_TENANT_MAX", 1000),
        max_tenants: int = getattr(config, "NONCE_CACHE_MAX_TENANTS", 1000),
    ):
        self._ttl_seconds = ttl_seconds
        self._max_global_entries = max_global_entries
        self._max_per_tenant_entries = max_per_tenant_entries
        self._max_tenants = max_tenants
        self._lock = threading.Lock()
        self._tenant_nonces: Dict[str, Dict[str, float]] = {}
        self._total_entries: int = 0

    def check_and_record(
        self,
        tenant_id: str,
        nonce: str,
        current_time: float,
    ) -> Tuple[bool, str]:
        """
        Atomically checks if (tenant_id, nonce) has been seen within TTL window.
        Enforces tenant quota, global limit, and tenant bucket ceiling without allocating on rejection.
        """
        with self._lock:
            # 1. Purge expired entries across all tenants
            self._prune_expired_locked(current_time)

            tenant_dict = self._tenant_nonces.get(tenant_id)

            # 2. Replay check
            if tenant_dict is not None and nonce in tenant_dict:
                return False, "NONCE_REPLAY_DETECTED"

            # 3. Per-tenant quota check (prevents noisy neighbor DoS)
            if tenant_dict is not None and len(tenant_dict) >= self._max_per_tenant_entries:
                return False, "NONCE_CACHE_TENANT_QUOTA_EXCEEDED"

            # 4. Global capacity check (protects worker memory)
            if self._total_entries >= self._max_global_entries:
                return False, "NONCE_CACHE_GLOBAL_LIMIT_EXCEEDED"

            # 5. Tenant bucket metadata capacity check (protects against tenant key flooding)
            if tenant_dict is None and len(self._tenant_nonces) >= self._max_tenants:
                return False, "NONCE_CACHE_TENANT_LIMIT_EXCEEDED"

            # 6. ATOMIC INSERTION: only reached when all checks pass
            if tenant_dict is None:
                tenant_dict = {}
                self._tenant_nonces[tenant_id] = tenant_dict

            tenant_dict[nonce] = current_time
            self._total_entries += 1
            return True, "OK"

    def _prune_expired_locked(self, current_time: float) -> None:
        """Removes expired entries. Deletes empty tenant buckets."""
        empty_tenants = []
        for tenant_id, nonces in self._tenant_nonces.items():
            expired = [n for n, ts in nonces.items() if (current_time - ts) > self._ttl_seconds]
            for n in expired:
                del nonces[n]
                self._total_entries -= 1
            if not nonces:
                empty_tenants.append(tenant_id)

        for tenant_id in empty_tenants:
            del self._tenant_nonces[tenant_id]


global_nonce_cache = NonceReplayCache()


def verify_tenant_signature(
    signature: Optional[str],
    tenant_id: Optional[str],
    timestamp_str: Optional[str],
    nonce: Optional[str],
    method: str,
    path: str,
    execution_id: str,
    primary_secret: str,
    previous_secret: str = "",
    current_time: Optional[float] = None,
    nonce_cache: Optional[NonceReplayCache] = None,
) -> Tuple[bool, str]:
    """
    Verifies tenant identity via HMAC-SHA256 signature, drift check, and replay protection.
    Returns (is_valid, reason_str).
    """
    if not primary_secret:
        return False, "TENANT_SIGNING_SECRET_NOT_CONFIGURED"

    if not signature or not tenant_id or not timestamp_str or not nonce:
        return False, "MISSING_TENANT_AUTH_HEADERS"

    now = time.time() if current_time is None else current_time
    try:
        ts = float(timestamp_str)
    except (ValueError, TypeError):
        return False, "INVALID_TIMESTAMP"

    if abs(now - ts) > config.AUTH_TIMESTAMP_MAX_DRIFT_SECONDS:
        return False, "TIMESTAMP_DRIFT_EXCEEDED"

    # Verify signature against primary secret
    expected_primary = create_tenant_signature(
        secret=primary_secret,
        method=method,
        path=path,
        execution_id=execution_id,
        tenant_id=tenant_id,
        timestamp=timestamp_str,
        nonce=nonce,
    )

    sig_matches = hmac.compare_digest(signature, expected_primary)

    # If primary secret does not match and previous_secret is configured, check rotation
    if not sig_matches and previous_secret:
        expected_prev = create_tenant_signature(
            secret=previous_secret,
            method=method,
            path=path,
            execution_id=execution_id,
            tenant_id=tenant_id,
            timestamp=timestamp_str,
            nonce=nonce,
        )
        sig_matches = hmac.compare_digest(signature, expected_prev)

    if not sig_matches:
        return False, "INVALID_SIGNATURE"

    # Nonce replay check after cryptographic validation
    cache = global_nonce_cache if nonce_cache is None else nonce_cache
    ok_nonce, reason_nonce = cache.check_and_record(tenant_id=tenant_id, nonce=nonce, current_time=now)
    if not ok_nonce:
        return False, reason_nonce

    return True, "OK"
