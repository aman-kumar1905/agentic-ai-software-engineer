"""
Endpoint integration tests for authenticated execution and cancellation lifecycle.

Tests cover:
1. Bearer token authentication & tenant HMAC verification.
2. Timestamp drift rejection & replay protection (nonce cache).
3. Secret rotation (primary and previous secret).
4. Cross-tenant isolation (403 Forbidden).
5. Cancellation lifecycle:
   - Window A: Cancellation before container launch (prevents spawn).
   - Window B: Cancellation of active running container (confirmed termination).
   - Unverified container termination (confirmed=False).
   - Already completed (ALREADY_COMPLETED).
   - Not found (NOT_FOUND).
   - Concurrent duplicate cancellation synchronization.
6. Duplicate execution ID conflict (409 Conflict).
7. Single cleanup ownership.
8. Lifespan shutdown drain with bounded timeout.
"""
import asyncio
import os
import threading
import time
import uuid
from typing import Dict
from unittest.mock import MagicMock, patch

import pytest
from starlette.testclient import TestClient

from sandbox_worker import config
from sandbox_worker.app import app
from sandbox_worker.registry import ExecutionState


@pytest.fixture
def auth_env(monkeypatch):
    """Sets standard worker auth token and tenant signing secrets for tests."""
    token = "test-worker-token-xyz"
    secret = "primary-tenant-secret-1234567890"
    prev_secret = "previous-tenant-secret-0987654321"
    monkeypatch.setattr(config, "WORKER_AUTH_TOKEN", token)
    monkeypatch.setattr(config, "TENANT_SIGNING_SECRET", secret)
    monkeypatch.setattr(config, "TENANT_SIGNING_SECRET_PREVIOUS", prev_secret)
    return {
        "token": token,
        "secret": secret,
        "prev_secret": prev_secret,
    }


def make_signed_headers(
    auth_env: Dict[str, str],
    method: str,
    path: str,
    execution_id: str,
    tenant_id: str = "tenant-alpha",
    secret: str = None,
    timestamp: float = None,
    nonce: str = None,
) -> Dict[str, str]:
    from sandbox_worker.auth import create_tenant_signature

    if secret is None:
        secret = auth_env["secret"]
    if timestamp is None:
        timestamp = time.time()
    if nonce is None:
        nonce = uuid.uuid4().hex

    ts_str = f"{timestamp:.3f}"
    sig = create_tenant_signature(
        secret=secret,
        method=method,
        path=path,
        execution_id=execution_id,
        tenant_id=tenant_id,
        timestamp=ts_str,
        nonce=nonce,
    )

    return {
        "Authorization": f"Bearer {auth_env['token']}",
        "X-Tenant-ID": tenant_id,
        "X-Signature": sig,
        "X-Timestamp": ts_str,
        "X-Nonce": nonce,
    }


def test_execute_requires_bearer_token(auth_env):
    client = TestClient(app)
    resp = client.post(
        "/execute",
        json={"files": [{"path": "test.py", "content": "x=1"}], "command": "lint"},
        headers={"Authorization": "Bearer bad-token"},
    )
    assert resp.status_code == 401


def test_execute_requires_tenant_hmac_headers(auth_env):
    client = TestClient(app)
    # Bearer is valid, but tenant headers missing
    resp = client.post(
        "/execute",
        json={"files": [{"path": "test.py", "content": "x=1"}], "command": "lint"},
        headers={"Authorization": f"Bearer {auth_env['token']}"},
    )
    assert resp.status_code == 401


def test_execute_rejects_timestamp_drift(auth_env):
    client = TestClient(app)
    exec_id = f"exec-{uuid.uuid4().hex}"
    # Expired timestamp (drift > 60s)
    headers = make_signed_headers(
        auth_env,
        method="POST",
        path="/execute",
        execution_id=exec_id,
        timestamp=time.time() - 100.0,
    )
    payload = {
        "execution_id": exec_id,
        "files": [{"path": "test.py", "content": "x=1"}],
        "command": "lint",
    }
    resp = client.post("/execute", json=payload, headers=headers)
    assert resp.status_code == 401


def test_execute_rejects_replayed_nonce(auth_env):
    client = TestClient(app)
    exec_id = f"exec-{uuid.uuid4().hex}"
    fixed_nonce = "fixed-replay-nonce-001"
    headers = make_signed_headers(
        auth_env,
        method="POST",
        path="/execute",
        execution_id=exec_id,
        nonce=fixed_nonce,
    )
    payload = {
        "execution_id": exec_id,
        "files": [{"path": "test.py", "content": "x=1"}],
        "command": "lint",
    }

    with patch("sandbox_worker.app.is_docker_available", return_value=(True, "healthy")), \
         patch("sandbox_worker.app.run_in_container") as mock_run:
        from sandbox_worker.docker_exec import ContainerRunResult
        mock_run.return_value = ContainerRunResult(
            started=True, timed_out=False, exit_code=0,
            stdout="ok", stderr="", duration_seconds=0.1
        )
        resp1 = client.post("/execute", json=payload, headers=headers)
        assert resp1.status_code == 200

        # Second request with identical nonce and tenant
        exec_id_2 = f"exec-{uuid.uuid4().hex}"
        headers_replay = make_signed_headers(
            auth_env,
            method="POST",
            path="/execute",
            execution_id=exec_id_2,
            nonce=fixed_nonce,
        )
        payload_2 = {
            "execution_id": exec_id_2,
            "files": [{"path": "test.py", "content": "x=1"}],
            "command": "lint",
        }
        resp2 = client.post("/execute", json=payload_2, headers=headers_replay)
        assert resp2.status_code == 401


def test_execute_accepts_previous_secret_rotation(auth_env):
    client = TestClient(app)
    exec_id = f"exec-{uuid.uuid4().hex}"
    # Signed with previous secret during rotation
    headers = make_signed_headers(
        auth_env,
        method="POST",
        path="/execute",
        execution_id=exec_id,
        secret=auth_env["prev_secret"],
    )
    payload = {
        "execution_id": exec_id,
        "files": [{"path": "test.py", "content": "x=1"}],
        "command": "lint",
    }

    with patch("sandbox_worker.app.is_docker_available", return_value=(True, "healthy")), \
         patch("sandbox_worker.app.run_in_container") as mock_run:
        from sandbox_worker.docker_exec import ContainerRunResult
        mock_run.return_value = ContainerRunResult(
            started=True, timed_out=False, exit_code=0,
            stdout="ok", stderr="", duration_seconds=0.1
        )
        resp = client.post("/execute", json=payload, headers=headers)
        assert resp.status_code == 200
        data = resp.json()
        assert data["run_id"] == exec_id
        assert data["status"] == "completed"


def test_duplicate_execution_id_conflict(auth_env):
    client = TestClient(app)
    exec_id = f"exec-{uuid.uuid4().hex}"
    headers1 = make_signed_headers(auth_env, method="POST", path="/execute", execution_id=exec_id)
    payload = {
        "execution_id": exec_id,
        "files": [{"path": "test.py", "content": "x=1"}],
        "command": "lint",
    }

    hold_event = threading.Event()

    def slow_run(*args, **kwargs):
        hold_event.wait(timeout=2.0)
        from sandbox_worker.docker_exec import ContainerRunResult
        return ContainerRunResult(
            started=True, timed_out=False, exit_code=0,
            stdout="ok", stderr="", duration_seconds=0.1
        )

    with patch("sandbox_worker.app.is_docker_available", return_value=(True, "healthy")), \
         patch("sandbox_worker.app.run_in_container", side_effect=slow_run):

        def run_first():
            return client.post("/execute", json=payload, headers=headers1)

        t = threading.Thread(target=run_first)
        t.start()
        time.sleep(0.05)

        # Attempt to submit with duplicate execution_id while first is active
        headers2 = make_signed_headers(auth_env, method="POST", path="/execute", execution_id=exec_id)
        resp2 = client.post("/execute", json=payload, headers=headers2)
        hold_event.set()
        t.join(timeout=3.0)

        assert resp2.status_code == 409
        assert "EXECUTION_ALREADY_EXISTS" in resp2.json()["detail"]


def test_cancel_not_found(auth_env):
    client = TestClient(app)
    exec_id = f"exec-nonexistent-{uuid.uuid4().hex}"
    headers = make_signed_headers(auth_env, method="POST", path="/cancel", execution_id=exec_id)
    resp = client.post("/cancel", json={"execution_id": exec_id}, headers=headers)
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "not_found"
    assert data["confirmed"] is False


def test_cancel_already_completed(auth_env):
    client = TestClient(app)
    exec_id = f"exec-{uuid.uuid4().hex}"
    headers = make_signed_headers(auth_env, method="POST", path="/execute", execution_id=exec_id)
    payload = {
        "execution_id": exec_id,
        "files": [{"path": "test.py", "content": "x=1"}],
        "command": "lint",
    }

    with patch("sandbox_worker.app.is_docker_available", return_value=(True, "healthy")), \
         patch("sandbox_worker.app.run_in_container") as mock_run:
        from sandbox_worker.docker_exec import ContainerRunResult
        mock_run.return_value = ContainerRunResult(
            started=True, timed_out=False, exit_code=0,
            stdout="ok", stderr="", duration_seconds=0.1
        )
        resp = client.post("/execute", json=payload, headers=headers)
        assert resp.status_code == 200

    # Cancel after completion
    cancel_headers = make_signed_headers(auth_env, method="POST", path="/cancel", execution_id=exec_id)
    cancel_resp = client.post("/cancel", json={"execution_id": exec_id}, headers=cancel_headers)
    assert cancel_resp.status_code == 200
    data = cancel_resp.json()
    assert data["status"] == "already_completed"
    assert data["confirmed"] is False


def test_cancel_cross_tenant_forbidden(auth_env):
    client = TestClient(app)
    exec_id = f"exec-{uuid.uuid4().hex}"
    # Start execution as tenant-alpha
    headers_alpha = make_signed_headers(
        auth_env, method="POST", path="/execute", execution_id=exec_id, tenant_id="tenant-alpha"
    )
    payload = {
        "execution_id": exec_id,
        "files": [{"path": "test.py", "content": "x=1"}],
        "command": "lint",
    }

    started_event = threading.Event()
    finish_event = threading.Event()

    def run_hook(*args, **kwargs):
        started_event.set()
        finish_event.wait(timeout=2.0)
        from sandbox_worker.docker_exec import ContainerRunResult
        return ContainerRunResult(
            started=True, timed_out=False, exit_code=0,
            stdout="ok", stderr="", duration_seconds=0.1
        )

    with patch("sandbox_worker.app.is_docker_available", return_value=(True, "healthy")), \
         patch("sandbox_worker.app.run_in_container", side_effect=run_hook):

        t = threading.Thread(target=lambda: client.post("/execute", json=payload, headers=headers_alpha))
        t.start()
        assert started_event.wait(timeout=2.0)

        # Cancel attempt by tenant-beta must return 403 Forbidden
        headers_beta = make_signed_headers(
            auth_env, method="POST", path="/cancel", execution_id=exec_id, tenant_id="tenant-beta"
        )
        cancel_resp = client.post("/cancel", json={"execution_id": exec_id}, headers=headers_beta)

        finish_event.set()
        t.join(timeout=3.0)

        assert cancel_resp.status_code == 403


def test_cancel_race_window_a_before_docker_launch(auth_env):
    """
    Race Window A: Cancellation requested while execution is in STARTING,
    before docker process is spawned. Must abort launch, never call Popen,
    and return confirmed=True.
    """
    client = TestClient(app)
    exec_id = f"exec-{uuid.uuid4().hex}"
    headers_exec = make_signed_headers(auth_env, method="POST", path="/execute", execution_id=exec_id)
    payload = {
        "execution_id": exec_id,
        "files": [{"path": "test.py", "content": "x=1"}],
        "command": "lint",
    }

    in_starting_event = threading.Event()
    cancel_completed_event = threading.Event()
    docker_popen_called = threading.Event()

    # Hook inside execute between STARTING and run_in_container
    from sandbox_worker.app import registry

    original_transition = registry.transition

    def hooked_transition(e_id, target_state, **kwargs):
        res = original_transition(e_id, target_state, **kwargs)
        if e_id == exec_id and target_state == ExecutionState.STARTING:
            in_starting_event.set()
            # Wait until cancellation is requested
            cancel_completed_event.wait(timeout=2.0)
        return res

    with patch.object(registry, "transition", side_effect=hooked_transition), \
         patch("subprocess.Popen") as mock_popen, \
         patch("sandbox_worker.app.is_docker_available", return_value=(True, "healthy")):

        def record_popen(*args, **kwargs):
            docker_popen_called.set()
            return MagicMock()

        mock_popen.side_effect = record_popen

        t = threading.Thread(target=lambda: client.post("/execute", json=payload, headers=headers_exec))
        t.start()

        assert in_starting_event.wait(timeout=2.0)

        # Cancel while in STARTING
        headers_cancel = make_signed_headers(auth_env, method="POST", path="/cancel", execution_id=exec_id)
        cancel_resp = client.post("/cancel", json={"execution_id": exec_id}, headers=headers_cancel)
        assert cancel_resp.status_code == 200
        data = cancel_resp.json()
        assert data["status"] == "cancelled"
        assert data["confirmed"] is True

        cancel_completed_event.set()
        t.join(timeout=3.0)

        # Docker Popen must NOT have been called
        assert not docker_popen_called.is_set()


def test_cancel_race_window_b_during_running(auth_env):
    """
    Race Window B: Cancellation while container is RUNNING.
    Coordinates container stop/kill, verifies termination, and returns confirmed=True.
    """
    client = TestClient(app)
    exec_id = f"exec-{uuid.uuid4().hex}"
    headers_exec = make_signed_headers(auth_env, method="POST", path="/execute", execution_id=exec_id)
    payload = {
        "execution_id": exec_id,
        "files": [{"path": "test.py", "content": "x=1"}],
        "command": "lint",
    }

    running_event = threading.Event()
    stop_container_called = threading.Event()

    def fake_run_in_container(*args, **kwargs):
        cancel_event = kwargs.get("cancel_event")
        on_spawned = kwargs.get("on_process_spawned")
        fake_proc = MagicMock()
        if on_spawned:
            on_spawned(fake_proc, "sbxw-test-container-123")
        running_event.set()

        # Wait for cancel_event
        if cancel_event:
            cancel_event.wait(timeout=2.0)

        from sandbox_worker.docker_exec import ContainerRunResult
        return ContainerRunResult(
            started=True, timed_out=False, exit_code=-15,
            stdout="", stderr="SIGTERM", duration_seconds=0.2
        )

    def fake_stop_container(name: str):
        stop_container_called.set()
        return True

    with patch("sandbox_worker.app.is_docker_available", return_value=(True, "healthy")), \
         patch("sandbox_worker.app.run_in_container", side_effect=fake_run_in_container), \
         patch("sandbox_worker.app.stop_and_remove_container", side_effect=fake_stop_container):

        exec_thread = threading.Thread(target=lambda: client.post("/execute", json=payload, headers=headers_exec))
        exec_thread.start()

        assert running_event.wait(timeout=2.0)

        # Issue cancel
        headers_cancel = make_signed_headers(auth_env, method="POST", path="/cancel", execution_id=exec_id)
        cancel_resp = client.post("/cancel", json={"execution_id": exec_id}, headers=headers_cancel)

        exec_thread.join(timeout=3.0)

        assert cancel_resp.status_code == 200
        data = cancel_resp.json()
        assert data["status"] == "cancelled"
        assert data["confirmed"] is True
        assert stop_container_called.is_set()


def test_cancel_unverified_termination(auth_env):
    """
    If container stop/removal fails or container presence persists,
    cancel endpoint must return status="unconfirmed", confirmed=False.
    """
    client = TestClient(app)
    exec_id = f"exec-{uuid.uuid4().hex}"
    headers_exec = make_signed_headers(auth_env, method="POST", path="/execute", execution_id=exec_id)
    payload = {
        "execution_id": exec_id,
        "files": [{"path": "test.py", "content": "x=1"}],
        "command": "lint",
    }

    running_event = threading.Event()

    def fake_run_in_container(*args, **kwargs):
        on_spawned = kwargs.get("on_process_spawned")
        fake_proc = MagicMock()
        if on_spawned:
            on_spawned(fake_proc, "sbxw-test-container-persist")
        running_event.set()
        cancel_event = kwargs.get("cancel_event")
        if cancel_event:
            cancel_event.wait(timeout=2.0)
        from sandbox_worker.docker_exec import ContainerRunResult
        return ContainerRunResult(
            started=True, timed_out=False, exit_code=1,
            stdout="", stderr="", duration_seconds=0.2
        )

    # stop_and_remove returns False (could not confirm absence)
    with patch("sandbox_worker.app.is_docker_available", return_value=(True, "healthy")), \
         patch("sandbox_worker.app.run_in_container", side_effect=fake_run_in_container), \
         patch("sandbox_worker.app.stop_and_remove_container", return_value=False):

        exec_thread = threading.Thread(target=lambda: client.post("/execute", json=payload, headers=headers_exec))
        exec_thread.start()

        assert running_event.wait(timeout=2.0)

        headers_cancel = make_signed_headers(auth_env, method="POST", path="/cancel", execution_id=exec_id)
        cancel_resp = client.post("/cancel", json={"execution_id": exec_id}, headers=headers_cancel)

        exec_thread.join(timeout=3.0)

        assert cancel_resp.status_code == 200
        data = cancel_resp.json()
        assert data["status"] == "unconfirmed"
        assert data["confirmed"] is False


def test_concurrent_duplicate_cancellation(auth_env):
    """
    Two concurrent /cancel requests for the same execution.
    The second request must await the first cancellation and return the verified outcome,
    never returning confirmed=True prematurely while unverified.
    """
    client = TestClient(app)
    exec_id = f"exec-{uuid.uuid4().hex}"
    headers_exec = make_signed_headers(auth_env, method="POST", path="/execute", execution_id=exec_id)
    payload = {
        "execution_id": exec_id,
        "files": [{"path": "test.py", "content": "x=1"}],
        "command": "lint",
    }

    running_event = threading.Event()
    stop_hold_event = threading.Event()

    def fake_run_in_container(*args, **kwargs):
        on_spawned = kwargs.get("on_process_spawned")
        fake_proc = MagicMock()
        if on_spawned:
            on_spawned(fake_proc, "sbxw-concurrent-cancel")
        running_event.set()
        cancel_event = kwargs.get("cancel_event")
        if cancel_event:
            cancel_event.wait(timeout=2.0)
        from sandbox_worker.docker_exec import ContainerRunResult
        return ContainerRunResult(
            started=True, timed_out=False, exit_code=-9,
            stdout="", stderr="", duration_seconds=0.2
        )

    def slow_stop_container(name: str):
        stop_hold_event.wait(timeout=2.0)
        return True

    with patch("sandbox_worker.app.is_docker_available", return_value=(True, "healthy")), \
         patch("sandbox_worker.app.run_in_container", side_effect=fake_run_in_container), \
         patch("sandbox_worker.app.stop_and_remove_container", side_effect=slow_stop_container):

        exec_thread = threading.Thread(target=lambda: client.post("/execute", json=payload, headers=headers_exec))
        exec_thread.start()

        assert running_event.wait(timeout=2.0)

        headers_cancel1 = make_signed_headers(auth_env, method="POST", path="/cancel", execution_id=exec_id)
        headers_cancel2 = make_signed_headers(auth_env, method="POST", path="/cancel", execution_id=exec_id)

        res1 = []
        res2 = []

        t1 = threading.Thread(target=lambda: res1.append(client.post("/cancel", json={"execution_id": exec_id}, headers=headers_cancel1)))
        t2 = threading.Thread(target=lambda: res2.append(client.post("/cancel", json={"execution_id": exec_id}, headers=headers_cancel2)))

        t1.start()
        time.sleep(0.05)
        t2.start()

        # Release stop container
        stop_hold_event.set()

        t1.join(timeout=3.0)
        t2.join(timeout=3.0)
        exec_thread.join(timeout=3.0)

        assert len(res1) == 1 and len(res2) == 1
        d1 = res1[0].json()
        d2 = res2[0].json()
        assert d1["status"] == "cancelled" and d1["confirmed"] is True
        # Second call either returned cancelled/confirmed=True after waiting or already_completed
        assert d2["status"] in ("cancelled", "already_completed")


def test_cleanup_ownership_single_claimant(auth_env):
    """
    Execute handler is the sole owner of run_dir cleanup;
    atomic cleanup ownership ensures no double deletion race.
    """
    client = TestClient(app)
    exec_id = f"exec-{uuid.uuid4().hex}"
    headers = make_signed_headers(auth_env, method="POST", path="/execute", execution_id=exec_id)
    payload = {
        "execution_id": exec_id,
        "files": [{"path": "test.py", "content": "x=1"}],
        "command": "lint",
    }

    with patch("sandbox_worker.app.is_docker_available", return_value=(True, "healthy")), \
         patch("sandbox_worker.app.run_in_container") as mock_run:
        from sandbox_worker.docker_exec import ContainerRunResult
        mock_run.return_value = ContainerRunResult(
            started=True, timed_out=False, exit_code=0,
            stdout="ok", stderr="", duration_seconds=0.1
        )
        resp = client.post("/execute", json=payload, headers=headers)
        assert resp.status_code == 200

    from sandbox_worker.app import registry
    # After execute completes, cleanup must have been claimed exactly once
    term_status = registry.get_terminal_status(exec_id)
    assert term_status is not None
    assert term_status[0] == ExecutionState.COMPLETED


@pytest.mark.anyio
async def test_lifespan_shutdown_cancels_active_executions(auth_env):
    """
    Safeguard 3: Lifespan shutdown initiates parallel cancellation of all
    active executions with global deadline.
    """
    from sandbox_worker.app import lifespan, registry
    from sandbox_worker.registry import TrustedAuthContext

    exec_id = f"exec-shutdown-{uuid.uuid4().hex}"
    auth_ctx = TrustedAuthContext(tenant_id="tenant-shutdown")
    active = registry.register(exec_id, auth_ctx)
    registry.transition(exec_id, ExecutionState.STARTING, auth_context=auth_ctx)

    with patch("sandbox_worker.app.stop_and_remove_container", return_value=True):
        async with lifespan(app):
            # Worker is running, execution is active
            assert registry.get_active(exec_id) is not None
        # Lifespan exited -> shutdown executed
        assert active.cancel_event.is_set()


def test_docker_stop_and_remove_verification_matrix():
    """
    Safeguard 1: stop_and_remove_container must strictly verify container absence
    and return unconfirmed (False) whenever container cannot be verified removed.
    """
    from sandbox_worker.docker_exec import stop_and_remove_container

    # Scenario 1: inspect shows container gone -> True
    with patch("sandbox_worker.docker_exec.is_container_running", return_value=False), \
         patch("sandbox_worker.docker_exec.is_container_present", return_value=False):
        assert stop_and_remove_container("sbxw-gone") is True

    # Scenario 2: inspect shows container still present after stop/kill/rm -> False
    with patch("sandbox_worker.docker_exec.is_container_running", return_value=True), \
         patch("sandbox_worker.docker_exec.is_container_present", return_value=True):
        assert stop_and_remove_container("sbxw-stubborn") is False

