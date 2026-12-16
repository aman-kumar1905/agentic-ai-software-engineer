"""Tests 2-3: authentication, invalid token; plus fail-closed configuration
and token-never-logged."""
import logging
from unittest.mock import patch

from sandbox_worker import config
from sandbox_worker.auth import verify_token

VALID_BODY = {
    "files": [{"path": "test_x.py", "content": "def test_ok():\n    assert True\n"}],
    "command": "pytest",
}


def test_missing_authorization_header_rejected(client):
    res = client.post("/execute", json=VALID_BODY)
    assert res.status_code == 401


def test_invalid_token_rejected(client):
    res = client.post("/execute", json=VALID_BODY, headers={"Authorization": "Bearer wrong-token"})
    assert res.status_code == 401


def test_malformed_authorization_header_rejected(client):
    res = client.post("/execute", json=VALID_BODY, headers={"Authorization": "NotBearer whatever"})
    assert res.status_code == 401


def test_valid_token_is_accepted(client, auth_headers):
    with patch("sandbox_worker.app.is_docker_available", return_value=(False, "DOCKER_EXECUTABLE_UNAVAILABLE")):
        res = client.post("/execute", json=VALID_BODY, headers=auth_headers)
    assert res.status_code == 200
    assert res.json()["status"] == "sandbox_unavailable"


def test_unconfigured_worker_auth_token_rejects_everything(client, monkeypatch):
    """A 'production-like' worker that forgot to set WORKER_AUTH_TOKEN
    must fail closed - reject every request, including one bearing an
    empty-string token, rather than silently accepting unauthenticated
    calls."""
    monkeypatch.setattr(config, "WORKER_AUTH_TOKEN", "")
    res = client.post("/execute", json=VALID_BODY, headers={"Authorization": "Bearer "})
    assert res.status_code == 401


def test_verify_token_uses_constant_time_comparison_semantics():
    assert verify_token("abc", "abc") is True
    assert verify_token("abc", "abd") is False
    assert verify_token("", "abc") is False
    assert verify_token("abc", "") is False
    assert verify_token(None, "abc") is False


def test_auth_failure_never_logs_token_value(client, caplog):
    with caplog.at_level(logging.WARNING, logger="sandbox_worker"):
        client.post("/execute", json=VALID_BODY, headers={"Authorization": "Bearer super-secret-value-12345"})
    for record in caplog.records:
        assert "super-secret-value-12345" not in record.getMessage()


def test_response_body_never_echoes_provided_or_expected_token(client):
    res = client.post("/execute", json=VALID_BODY, headers={"Authorization": "Bearer wrong-token"})
    assert "wrong-token" not in res.text
    assert config.WORKER_AUTH_TOKEN not in res.text


def test_canonical_tenant_payload():
    from sandbox_worker.auth import build_canonical_tenant_payload
    payload = build_canonical_tenant_payload(
        method="post",
        path="/cancel",
        execution_id="exec-123",
        tenant_id="tenant-alpha",
        timestamp="1700000000.000",
        nonce="nonce-abc",
    )
    assert payload == "POST:/cancel:exec-123:tenant-alpha:1700000000.000:nonce-abc"


def test_tenant_signature_verification_success_and_failure():
    from sandbox_worker.auth import (
        NonceReplayCache,
        create_tenant_signature,
        verify_tenant_signature,
    )
    secret = "secret-key-1"
    now = 1700000000.0
    nonce_cache = NonceReplayCache()

    sig = create_tenant_signature(
        secret=secret,
        method="POST",
        path="/execute",
        execution_id="exec-1",
        tenant_id="tenant-1",
        timestamp=f"{now:.3f}",
        nonce="nonce-1",
    )

    # Valid
    ok, err = verify_tenant_signature(
        signature=sig,
        tenant_id="tenant-1",
        timestamp_str=f"{now:.3f}",
        nonce="nonce-1",
        method="POST",
        path="/execute",
        execution_id="exec-1",
        primary_secret=secret,
        current_time=now,
        nonce_cache=nonce_cache,
    )
    assert ok is True
    assert err == "OK"

    # Replay of the same nonce should fail
    ok_replay, err_replay = verify_tenant_signature(
        signature=sig,
        tenant_id="tenant-1",
        timestamp_str=f"{now:.3f}",
        nonce="nonce-1",
        method="POST",
        path="/execute",
        execution_id="exec-1",
        primary_secret=secret,
        current_time=now,
        nonce_cache=nonce_cache,
    )
    assert ok_replay is False
    assert err_replay == "NONCE_REPLAY_DETECTED"

    # Wrong signature
    ok_bad_sig, err_bad_sig = verify_tenant_signature(
        signature="bad-sig",
        tenant_id="tenant-1",
        timestamp_str=f"{now:.3f}",
        nonce="nonce-2",
        method="POST",
        path="/execute",
        execution_id="exec-1",
        primary_secret=secret,
        current_time=now,
        nonce_cache=nonce_cache,
    )
    assert ok_bad_sig is False
    assert err_bad_sig == "INVALID_SIGNATURE"


def test_tenant_signature_timestamp_drift():
    from sandbox_worker.auth import (
        NonceReplayCache,
        create_tenant_signature,
        verify_tenant_signature,
    )
    secret = "secret-key-1"
    now = 1700000000.0
    nonce_cache = NonceReplayCache()

    # Timestamp drifted 61s in the past
    past_ts = now - 61.0
    sig = create_tenant_signature(
        secret=secret,
        method="POST",
        path="/execute",
        execution_id="exec-1",
        tenant_id="tenant-1",
        timestamp=f"{past_ts:.3f}",
        nonce="nonce-past",
    )
    ok, err = verify_tenant_signature(
        signature=sig,
        tenant_id="tenant-1",
        timestamp_str=f"{past_ts:.3f}",
        nonce="nonce-past",
        method="POST",
        path="/execute",
        execution_id="exec-1",
        primary_secret=secret,
        current_time=now,
        nonce_cache=nonce_cache,
    )
    assert ok is False
    assert err == "TIMESTAMP_DRIFT_EXCEEDED"


def test_tenant_signature_secret_rotation():
    from sandbox_worker.auth import (
        NonceReplayCache,
        create_tenant_signature,
        verify_tenant_signature,
    )
    primary_secret = "primary-key"
    previous_secret = "old-key"
    now = 1700000000.0
    nonce_cache = NonceReplayCache()

    # Signed with old key
    sig_old = create_tenant_signature(
        secret=previous_secret,
        method="POST",
        path="/execute",
        execution_id="exec-1",
        tenant_id="tenant-1",
        timestamp=f"{now:.3f}",
        nonce="nonce-rotation",
    )
    ok, err = verify_tenant_signature(
        signature=sig_old,
        tenant_id="tenant-1",
        timestamp_str=f"{now:.3f}",
        nonce="nonce-rotation",
        method="POST",
        path="/execute",
        execution_id="exec-1",
        primary_secret=primary_secret,
        previous_secret=previous_secret,
        current_time=now,
        nonce_cache=nonce_cache,
    )
    assert ok is True
    assert err == "OK"

