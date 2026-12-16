"""
Deterministic unit and contract tests for sandbox_worker GET /executions/{execution_id}
Status API, multi-tenant bounded nonce cache, and anti-enumeration.
"""
import time
import uuid
import pytest
from starlette.testclient import TestClient

from sandbox_worker import config
from sandbox_worker.app import app
from sandbox_worker.auth import create_tenant_signature, NonceReplayCache
from sandbox_worker.registry import (
    ExecutionRegistry,
    ExecutionState,
    CreationCertainty,
    TrustedAuthContext,
)


@pytest.fixture
def auth_env(monkeypatch):
    """Sets standard auth tokens for worker testing."""
    monkeypatch.setattr(config, "WORKER_AUTH_TOKEN", "valid-test-token")
    monkeypatch.setattr(config, "TENANT_SIGNING_SECRET", "primary-secret-key-12345")
    monkeypatch.setattr(config, "TENANT_SIGNING_SECRET_PREVIOUS", "prev-secret-key-67890")
    monkeypatch.setattr(config, "AUTH_TIMESTAMP_MAX_DRIFT_SECONDS", 60.0)
    monkeypatch.setattr(config, "NONCE_CACHE_TTL_SECONDS", 120.0)


def _make_get_headers(
    execution_id: str,
    tenant_id: str = "tenant-alpha",
    secret: str = "primary-secret-key-12345",
    token: str = "valid-test-token",
    timestamp: float = None,
    nonce: str = None,
):
    ts = time.time() if timestamp is None else timestamp
    ts_str = f"{ts:.3f}"
    n = uuid.uuid4().hex if nonce is None else nonce
    path = f"/executions/{execution_id}"
    sig = create_tenant_signature(
        secret=secret,
        method="GET",
        path=path,
        execution_id=execution_id,
        tenant_id=tenant_id,
        timestamp=ts_str,
        nonce=n,
    )
    headers = {
        "Authorization": f"Bearer {token}",
        "X-Tenant-ID": tenant_id,
        "X-Signature": sig,
        "X-Timestamp": ts_str,
        "X-Nonce": n,
    }
    return headers


def test_get_status_requires_bearer_auth(auth_env):
    """GET /executions/{id} without bearer token returns 401."""
    client = TestClient(app)
    resp = client.get("/executions/exec-1")
    assert resp.status_code == 401
    assert "UNAUTHORIZED" in resp.text


def test_get_status_requires_tenant_hmac_headers(auth_env):
    """GET /executions/{id} with bearer but missing HMAC headers returns 401."""
    client = TestClient(app)
    resp = client.get("/executions/exec-1", headers={"Authorization": "Bearer valid-test-token"})
    assert resp.status_code == 401
    assert "MISSING_TENANT_AUTH_HEADERS" in resp.text


def test_get_status_rejects_timestamp_drift(auth_env):
    """GET /executions/{id} rejects timestamp drift > 60 seconds."""
    client = TestClient(app)
    headers = _make_get_headers("exec-1", timestamp=time.time() - 100.0)
    resp = client.get("/executions/exec-1", headers=headers)
    assert resp.status_code == 401
    assert "TIMESTAMP_DRIFT_EXCEEDED" in resp.text


def test_get_status_rejects_nonce_replay(auth_env):
    """GET /executions/{id} rejects replayed nonce within TTL window."""
    client = TestClient(app)
    headers = _make_get_headers("exec-1", nonce="fixed-replay-nonce-123")
    resp1 = client.get("/executions/exec-1", headers=headers)
    assert resp1.status_code in (200, 404)

    # Replay identical nonce
    resp2 = client.get("/executions/exec-1", headers=headers)
    assert resp2.status_code == 401
    assert "NONCE_REPLAY_DETECTED" in resp2.text


def test_get_status_supports_previous_secret_rotation(auth_env):
    """GET /executions/{id} verifies signatures signed with previous secret."""
    client = TestClient(app)
    headers = _make_get_headers("exec-1", secret="prev-secret-key-67890")
    resp = client.get("/executions/exec-1", headers=headers)
    # Even if 404 Not Found, authentication succeeded
    assert resp.status_code == 404
    assert resp.json().get("detail") == "EXECUTION_NOT_FOUND"


def test_get_status_uniform_404_for_unknown_and_cross_tenant(auth_env, monkeypatch):
    """Uniform 404 prevents cross-tenant enumeration of execution IDs."""
    from sandbox_worker import app as app_module
    client = TestClient(app)

    # Register an active execution for tenant-beta
    auth_ctx = TrustedAuthContext(tenant_id="tenant-beta")
    app_module.registry.register("exec-beta-only", auth_ctx)

    # Query by tenant-alpha (cross-tenant)
    headers_cross = _make_get_headers("exec-beta-only", tenant_id="tenant-alpha")
    resp_cross = client.get("/executions/exec-beta-only", headers=headers_cross)
    assert resp_cross.status_code == 404
    assert resp_cross.json().get("detail") == "EXECUTION_NOT_FOUND"

    # Query for completely non-existent execution
    headers_none = _make_get_headers("exec-does-not-exist", tenant_id="tenant-alpha")
    resp_none = client.get("/executions/exec-does-not-exist", headers=headers_none)
    assert resp_none.status_code == 404
    assert resp_none.json().get("detail") == "EXECUTION_NOT_FOUND"


def test_get_status_is_strictly_read_only(auth_env, monkeypatch):
    """GET /executions/{id} never mutates execution state or terminal records."""
    from sandbox_worker import app as app_module
    client = TestClient(app)

    auth_ctx = TrustedAuthContext(tenant_id="tenant-alpha")
    active = app_module.registry.register("exec-read-only", auth_ctx)
    initial_updated_at = active.updated_at
    initial_terminal_len = len(app_module.registry._terminal)

    headers = _make_get_headers("exec-read-only", tenant_id="tenant-alpha")
    resp = client.get("/executions/exec-read-only", headers=headers)
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "registered"
    assert data["terminal"] is False
    assert data["confirmed"] is False

    # Verify no mutation to registry object
    assert active.state == ExecutionState.REGISTERED
    assert active.updated_at == initial_updated_at
    assert len(app_module.registry._terminal) == initial_terminal_len


def test_bounded_nonce_cache_tenant_fairness_and_zero_allocation():
    """NonceReplayCache bounds per-tenant quota and does not allocate on rejection."""
    cache = NonceReplayCache(ttl_seconds=120.0, max_global_entries=100, max_per_tenant_entries=5, max_tenants=10)
    now = time.time()

    # Fill tenant-1 to quota (5)
    for i in range(5):
        ok, reason = cache.check_and_record("tenant-1", f"n-{i}", now)
        assert ok is True

    # 6th request for tenant-1 fails with quota exceeded
    ok, reason = cache.check_and_record("tenant-1", "n-6", now)
    assert ok is False
    assert reason == "NONCE_CACHE_TENANT_QUOTA_EXCEEDED"

    # Tenant-2 is unaffected (tenant fairness)
    ok_t2, _ = cache.check_and_record("tenant-2", "n-t2-0", now)
    assert ok_t2 is True

    # Check zero allocation on rejected new tenant when max_tenants is reached
    small_cache = NonceReplayCache(ttl_seconds=120.0, max_global_entries=100, max_per_tenant_entries=5, max_tenants=2)
    small_cache.check_and_record("t-1", "n1", now)
    small_cache.check_and_record("t-2", "n2", now)

    # 3rd tenant rejected
    ok_t3, reason_t3 = small_cache.check_and_record("t-3", "n3", now)
    assert ok_t3 is False
    assert reason_t3 == "NONCE_CACHE_TENANT_LIMIT_EXCEEDED"
    assert "t-3" not in small_cache._tenant_nonces
