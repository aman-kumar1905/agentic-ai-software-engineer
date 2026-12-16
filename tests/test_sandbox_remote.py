"""
Deterministic unit tests for Stage 4C Phase 2: Remote Sandbox Worker Integration.

Asserts:
1. Workspace serialization correctly includes project files and excludes
   .git, .venv, .worktrees, __pycache__, node_modules, locks, databases, and secrets.
2. Binary files, path traversal, symlink escapes, oversized files (>512KB), and oversized
   workspaces (>5MB) are strictly rejected.
3. Command lists map only to allowlisted SandboxCommand names ('pytest', 'lint', 'typecheck').
4. Remote client validates health endpoint, authentication (401), request payload limits (413),
   server errors (5xx), timeouts, connection errors, and malformed responses.
5. In production mode with SANDBOX_EXECUTION_BACKEND=docker_remote, ANY worker failure,
   timeout, or error fails closed and NEVER invokes host subprocess.Popen.
6. Missing SANDBOX_WORKER_URL or SANDBOX_WORKER_AUTH_TOKEN fails closed during preflight.
"""

import json
import os
from pathlib import Path
from unittest.mock import MagicMock, patch
import pytest
import httpx

from backend.developer.models import FilePatch
from backend.qa.pipeline import QualityPipeline
from backend.sandbox.models import TestExecutionResult
from backend.sandbox.remote_client import (
    MAX_FILE_BYTES,
    MAX_FILES,
    MAX_TOTAL_WORKSPACE_BYTES,
    SandboxRemoteClient,
    map_cmd_to_sandbox_command,
    serialize_workspace,
)
from backend.sandbox.runner import SandboxRunner, check_sandbox_capability
from backend.schemas.qa import FailureCategory, QualityCheckStatus
from backend.security.auth import AuthMode
from backend.security.tenant import tenant_manager


def _clean_patch() -> FilePatch:
    return FilePatch(
        file_path="app.py",
        original_code_snippet="",
        updated_code_snippet="def add(a, b): return a + b\n",
        explanation="Clean patch",
    )


def _setup_mock_workspace(tmp_path: Path) -> Path:
    ws = tmp_path / "workspace"
    ws.mkdir(parents=True, exist_ok=True)
    (ws / "app.py").write_text("def add(a, b): return a + b\n", encoding="utf-8")
    (ws / "test_app.py").write_text("from app import add\ndef test_add(): assert add(1, 2) == 3\n", encoding="utf-8")
    return ws


# ---------------------------------------------------------------------------
# Workspace Serialization & Path Containment Tests
# ---------------------------------------------------------------------------


class TestWorkspaceSerialization:
    def test_serialize_workspace_includes_valid_files(self, tmp_path):
        ws = _setup_mock_workspace(tmp_path)
        files = serialize_workspace(ws)
        paths = {f["path"] for f in files}
        assert "app.py" in paths
        assert "test_app.py" in paths
        assert len(files) == 2

    def test_serialize_workspace_excludes_secrets_and_databases(self, tmp_path):
        ws = _setup_mock_workspace(tmp_path)
        # Create sensitive files
        (ws / ".env").write_text("SECRET=12345\n", encoding="utf-8")
        (ws / ".env.production").write_text("SECRET=prod\n", encoding="utf-8")
        (ws / "server.key").write_text("PRIVATE KEY\n", encoding="utf-8")
        (ws / "cert.pem").write_text("CERTIFICATE\n", encoding="utf-8")
        (ws / "id_rsa").write_text("SSH KEY\n", encoding="utf-8")
        (ws / "id_ed25519").write_text("SSH KEY\n", encoding="utf-8")
        (ws / "telemetry.db").write_text("DB CONTENT\n", encoding="utf-8")
        (ws / "app.sqlite3").write_text("SQLITE\n", encoding="utf-8")
        (ws / "workspace.lock").write_text("LOCK\n", encoding="utf-8")

        files = serialize_workspace(ws)
        paths = {f["path"] for f in files}

        assert ".env" not in paths
        assert ".env.production" not in paths
        assert "server.key" not in paths
        assert "cert.pem" not in paths
        assert "id_rsa" not in paths
        assert "id_ed25519" not in paths
        assert "telemetry.db" not in paths
        assert "app.sqlite3" not in paths
        assert "workspace.lock" not in paths
        assert len(files) == 2

    def test_serialize_workspace_excludes_restricted_directories(self, tmp_path):
        ws = _setup_mock_workspace(tmp_path)
        # Create restricted subdirectories
        for d in [".git", ".venv", ".worktrees", "__pycache__", "node_modules", ".locks"]:
            sub = ws / d
            sub.mkdir(parents=True, exist_ok=True)
            (sub / "dummy.py").write_text("print('skip')\n", encoding="utf-8")

        files = serialize_workspace(ws)
        paths = {f["path"] for f in files}
        for d in [".git", ".venv", ".worktrees", "__pycache__", "node_modules", ".locks"]:
            assert not any(p.startswith(d) for p in paths)
        assert len(files) == 2

    def test_serialize_workspace_skips_binary_files(self, tmp_path):
        ws = _setup_mock_workspace(tmp_path)
        # Create binary file with null bytes
        (ws / "image.png").write_bytes(b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR")
        files = serialize_workspace(ws)
        paths = {f["path"] for f in files}
        assert "image.png" not in paths
        assert len(files) == 2

    def test_serialize_workspace_rejects_escaping_symlink(self, tmp_path):
        ws = _setup_mock_workspace(tmp_path)
        # Create outside target
        outside = tmp_path / "outside.txt"
        outside.write_text("outside\n", encoding="utf-8")
        # Symlink inside workspace pointing outside
        sym = ws / "symlink_escape.py"
        sym.symlink_to(outside)

        with pytest.raises(ValueError) as exc:
            serialize_workspace(ws)
        assert "UNSAFE_SYMLINK" in str(exc.value)

    def test_serialize_workspace_rejects_single_file_too_large(self, tmp_path):
        ws = _setup_mock_workspace(tmp_path)
        large_file = ws / "large.py"
        large_file.write_text("a" * (MAX_FILE_BYTES + 1024), encoding="utf-8")

        with pytest.raises(ValueError) as exc:
            serialize_workspace(ws)
        assert "FILE_TOO_LARGE" in str(exc.value)

    def test_serialize_workspace_rejects_total_workspace_too_large(self, tmp_path):
        ws = _setup_mock_workspace(tmp_path)
        # Write multiple files totaling > 5MB
        chunk_size = 400 * 1024
        for i in range(14):  # 14 * 400KB = 5.6MB > 5MB limit
            (ws / f"chunk_{i}.py").write_text("x" * chunk_size, encoding="utf-8")

        with pytest.raises(ValueError) as exc:
            serialize_workspace(ws)
        assert "WORKSPACE_TOO_LARGE" in str(exc.value)

    def test_serialize_workspace_rejects_file_count_exceeded(self, tmp_path):
        ws = _setup_mock_workspace(tmp_path)
        for i in range(MAX_FILES + 5):
            (ws / f"file_{i}.py").write_text("print(1)\n", encoding="utf-8")

        with pytest.raises(ValueError) as exc:
            serialize_workspace(ws)
        assert "FILE_COUNT_EXCEEDED" in str(exc.value)


# ---------------------------------------------------------------------------
# Command Mapping Tests
# ---------------------------------------------------------------------------


class TestCommandMapping:
    def test_map_pytest_commands(self):
        assert map_cmd_to_sandbox_command(["pytest"]) == "pytest"
        assert map_cmd_to_sandbox_command(["python", "-m", "pytest"]) == "pytest"
        assert map_cmd_to_sandbox_command(["python", "-m", "pytest", "tests/"]) == "pytest"

    def test_map_lint_commands(self):
        assert map_cmd_to_sandbox_command(["ruff", "check", "."]) == "lint"
        assert map_cmd_to_sandbox_command(["flake8", "."]) == "lint"
        assert map_cmd_to_sandbox_command(["python", "-m", "ruff", "check"]) == "lint"

    def test_map_typecheck_commands(self):
        assert map_cmd_to_sandbox_command(["mypy", "."]) == "typecheck"
        assert map_cmd_to_sandbox_command(["python", "-m", "mypy", "--ignore-missing-imports", "."]) == "typecheck"

    def test_map_unsupported_commands_rejected(self):
        for cmd in [
            ["bash", "-c", "echo 1"],
            ["python", "setup.py", "install"],
            ["pip", "install", "requests"],
            ["curl", "http://example.com"],
        ]:
            with pytest.raises(PermissionError) as exc:
                map_cmd_to_sandbox_command(cmd)
            assert "UNSUPPORTED_REMOTE_COMMAND" in str(exc.value)


# ---------------------------------------------------------------------------
# Remote Client Health Check Tests
# ---------------------------------------------------------------------------


class TestRemoteClientHealth:
    def test_health_check_healthy(self):
        def handler(request: httpx.Request) -> httpx.Response:
            assert request.url.path == "/health"
            return httpx.Response(200, json={"status": "healthy", "docker_available": True})

        client = SandboxRemoteClient(base_url="http://mock-worker:8001", transport=httpx.MockTransport(handler))
        healthy, reason = client.check_health()
        assert healthy is True
        assert reason == "healthy"

    def test_health_check_docker_unavailable(self):
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json={"status": "unhealthy", "docker_available": False})

        client = SandboxRemoteClient(base_url="http://mock-worker:8001", transport=httpx.MockTransport(handler))
        healthy, reason = client.check_health()
        assert healthy is False
        assert "WORKER_UNHEALTHY" in reason

    def test_health_check_server_error_500(self):
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(500, text="Internal Server Error")

        client = SandboxRemoteClient(base_url="http://mock-worker:8001", transport=httpx.MockTransport(handler))
        healthy, reason = client.check_health()
        assert healthy is False
        assert "WORKER_HEALTH_HTTP_500" in reason

    def test_health_check_timeout(self):
        def handler(request: httpx.Request):
            raise httpx.TimeoutException("Connection timed out")

        client = SandboxRemoteClient(base_url="http://mock-worker:8001", transport=httpx.MockTransport(handler))
        healthy, reason = client.check_health()
        assert healthy is False
        assert "WORKER_HEALTH_TIMEOUT" in reason


# ---------------------------------------------------------------------------
# Remote Execution & Error Handling Tests (Mocked Transport)
# ---------------------------------------------------------------------------


class TestRemoteExecution:
    def test_execute_success(self, tmp_path):
        ws = _setup_mock_workspace(tmp_path)

        def handler(request: httpx.Request) -> httpx.Response:
            assert request.url.path == "/execute"
            assert request.headers.get("authorization") == "Bearer secret-token-123"
            payload = json.loads(request.content.decode("utf-8"))
            assert payload["command"] == "pytest"
            assert len(payload["files"]) == 2

            return httpx.Response(
                200,
                json={
                    "run_id": "mock-run-001",
                    "status": "completed",
                    "success": True,
                    "exit_code": 0,
                    "passed_count": 1,
                    "failed_count": 0,
                    "stdout": "1 passed in 0.1s",
                    "stderr": "",
                    "duration_seconds": 0.5,
                    "error_summary": None,
                },
            )

        client = SandboxRemoteClient(
            base_url="http://mock-worker:8001",
            auth_token="secret-token-123",
            transport=httpx.MockTransport(handler),
        )
        res = client.execute(cmd=["python", "-m", "pytest"], cwd=str(ws))
        assert res.success is True
        assert res.exit_code == 0
        assert res.passed_count == 1
        assert res.failed_count == 0
        assert "1 passed" in res.stdout

    def test_execute_auth_failure_401(self, tmp_path):
        ws = _setup_mock_workspace(tmp_path)

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(401, json={"detail": "UNAUTHORIZED"})

        client = SandboxRemoteClient(
            base_url="http://mock-worker:8001",
            auth_token="wrong-token",
            transport=httpx.MockTransport(handler),
        )
        res = client.execute(cmd=["python", "-m", "pytest"], cwd=str(ws))
        assert res.success is False
        assert res.exit_code == -1
        assert "WORKER_UNAUTHORIZED" in (res.error_summary or "")

    def test_execute_request_too_large_413(self, tmp_path):
        ws = _setup_mock_workspace(tmp_path)

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(413, json={"detail": "REQUEST_TOO_LARGE"})

        client = SandboxRemoteClient(
            base_url="http://mock-worker:8001",
            auth_token="secret-token",
            transport=httpx.MockTransport(handler),
        )
        res = client.execute(cmd=["python", "-m", "pytest"], cwd=str(ws))
        assert res.success is False
        assert res.exit_code == -1
        assert "REQUEST_TOO_LARGE" in (res.error_summary or "")

    def test_execute_server_error_500(self, tmp_path):
        ws = _setup_mock_workspace(tmp_path)

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(500, text="Internal Server Error")

        client = SandboxRemoteClient(
            base_url="http://mock-worker:8001",
            auth_token="secret-token",
            transport=httpx.MockTransport(handler),
        )
        res = client.execute(cmd=["python", "-m", "pytest"], cwd=str(ws))
        assert res.success is False
        assert res.exit_code == -1
        assert "WORKER_HTTP_ERROR_500" in (res.error_summary or "")

    def test_execute_timeout_handling(self, tmp_path):
        ws = _setup_mock_workspace(tmp_path)

        def handler(request: httpx.Request):
            raise httpx.TimeoutException("Gateway Timeout")

        client = SandboxRemoteClient(
            base_url="http://mock-worker:8001",
            auth_token="secret-token",
            transport=httpx.MockTransport(handler),
        )
        res = client.execute(cmd=["python", "-m", "pytest"], cwd=str(ws), timeout=1.0)
        assert res.success is False
        assert res.exit_code == -1
        assert "REMOTE_WORKER_TIMEOUT" in (res.error_summary or "")

    def test_execute_malformed_json_response(self, tmp_path):
        ws = _setup_mock_workspace(tmp_path)

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, text="<html>502 Bad Gateway</html>")

        client = SandboxRemoteClient(
            base_url="http://mock-worker:8001",
            auth_token="secret-token",
            transport=httpx.MockTransport(handler),
        )
        res = client.execute(cmd=["python", "-m", "pytest"], cwd=str(ws))
        assert res.success is False
        assert res.exit_code == -1
        assert "MALFORMED_WORKER_RESPONSE" in (res.error_summary or "")

    def test_execute_worker_reports_sandbox_unavailable(self, tmp_path):
        ws = _setup_mock_workspace(tmp_path)

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                json={
                    "run_id": "r1",
                    "status": "sandbox_unavailable",
                    "success": False,
                    "exit_code": -1,
                    "passed_count": 0,
                    "failed_count": 0,
                    "stdout": "",
                    "stderr": "docker daemon down",
                    "duration_seconds": 0.1,
                },
            )

        client = SandboxRemoteClient(
            base_url="http://mock-worker:8001",
            auth_token="secret-token",
            transport=httpx.MockTransport(handler),
        )
        res = client.execute(cmd=["python", "-m", "pytest"], cwd=str(ws))
        assert res.success is False
        assert "sandbox unavailable" in (res.error_summary or "").lower()


# ---------------------------------------------------------------------------
# Production Non-Fallback Integration Tests
# ---------------------------------------------------------------------------


class TestProductionRemoteWorkerIntegration:
    def test_production_configured_docker_remote_delegates_to_client(self, tmp_path, monkeypatch):
        """In production with docker_remote configured, run_command calls remote client, NOT popen."""
        ws = _setup_mock_workspace(tmp_path)

        monkeypatch.setattr(tenant_manager, "auth_mode", AuthMode.PRODUCTION)
        monkeypatch.setattr(tenant_manager, "dev_auth_fallback", False)
        monkeypatch.setenv("AUTH_MODE", "production")
        monkeypatch.setenv("SANDBOX_EXECUTION_BACKEND", "docker_remote")
        monkeypatch.setenv("SANDBOX_WORKER_URL", "http://worker:8001")
        monkeypatch.setenv("SANDBOX_WORKER_AUTH_TOKEN", "test-token")
        monkeypatch.setenv("SANDBOX_WORKER_TENANT_SIGNING_SECRET", "test-secret")

        mock_result = TestExecutionResult(
            success=True,
            exit_code=0,
            passed_count=1,
            failed_count=0,
            stdout="1 passed",
            stderr="",
            duration_seconds=0.2,
        )

        with (
            patch("backend.sandbox.remote_client.SandboxRemoteClient.execute", return_value=mock_result) as mock_exec,
            patch("subprocess.Popen") as mock_popen,
        ):
            res = SandboxRunner.run_command(["python", "-m", "pytest"], cwd=str(ws), tenant_id="prod-tenant")
            mock_popen.assert_not_called()
            mock_exec.assert_called_once()
            assert res.success is True
            assert res.passed_count == 1

    def test_production_remote_worker_failure_never_falls_back_to_host(self, tmp_path, monkeypatch):
        """When remote worker fails in production, it NEVER falls back to host subprocess.Popen."""
        ws = _setup_mock_workspace(tmp_path)

        monkeypatch.setattr(tenant_manager, "auth_mode", AuthMode.PRODUCTION)
        monkeypatch.setattr(tenant_manager, "dev_auth_fallback", False)
        monkeypatch.setenv("AUTH_MODE", "production")
        monkeypatch.setenv("SANDBOX_EXECUTION_BACKEND", "docker_remote")
        monkeypatch.setenv("SANDBOX_WORKER_URL", "http://worker:8001")
        monkeypatch.setenv("SANDBOX_WORKER_AUTH_TOKEN", "test-token")
        monkeypatch.setenv("SANDBOX_WORKER_TENANT_SIGNING_SECRET", "test-secret")

        fail_result = TestExecutionResult(
            success=False,
            exit_code=-1,
            passed_count=0,
            failed_count=0,
            stdout="",
            stderr="Remote error",
            duration_seconds=1.0,
            error_summary="BLOCKED_BY_SANDBOX_UNAVAILABLE: WORKER_HTTP_ERROR_500",
        )

        with (
            patch("backend.sandbox.remote_client.SandboxRemoteClient.check_health", return_value=(True, "healthy")),
            patch("backend.sandbox.remote_client.SandboxRemoteClient.execute", return_value=fail_result) as mock_exec,
            patch("subprocess.Popen") as mock_popen,
        ):
            checks, test_result = QualityPipeline.run_all(str(ws), [_clean_patch()], tenant_id="prod-tenant")
            mock_popen.assert_not_called()
            assert test_result is not None
            assert test_result.success is False
            assert "BLOCKED_BY_SANDBOX_UNAVAILABLE" in (test_result.error_summary or "")

    def test_missing_worker_url_fails_closed(self, monkeypatch):
        monkeypatch.setattr(tenant_manager, "auth_mode", AuthMode.PRODUCTION)
        monkeypatch.setattr(tenant_manager, "dev_auth_fallback", False)
        monkeypatch.setenv("AUTH_MODE", "production")
        monkeypatch.setenv("SANDBOX_EXECUTION_BACKEND", "docker_remote")
        monkeypatch.delenv("SANDBOX_WORKER_URL", raising=False)
        monkeypatch.setenv("SANDBOX_WORKER_AUTH_TOKEN", "tok")

        cap = check_sandbox_capability()
        assert cap.available is False
        assert "SANDBOX_WORKER_URL_MISSING" in cap.reason

    def test_missing_worker_auth_token_fails_closed(self, monkeypatch):
        monkeypatch.setattr(tenant_manager, "auth_mode", AuthMode.PRODUCTION)
        monkeypatch.setattr(tenant_manager, "dev_auth_fallback", False)
        monkeypatch.setenv("AUTH_MODE", "production")
        monkeypatch.setenv("SANDBOX_EXECUTION_BACKEND", "docker_remote")
        monkeypatch.setenv("SANDBOX_WORKER_URL", "http://worker:8001")
        monkeypatch.delenv("SANDBOX_WORKER_AUTH_TOKEN", raising=False)

        cap = check_sandbox_capability()
        assert cap.available is False
        assert "SANDBOX_WORKER_AUTH_TOKEN_MISSING" in cap.reason

    def test_unhealthy_worker_blocks_pipeline_preflight(self, tmp_path, monkeypatch):
        """If worker reports unhealthy in GET /health, pipeline blocks execution."""
        ws = _setup_mock_workspace(tmp_path)

        monkeypatch.setattr(tenant_manager, "auth_mode", AuthMode.PRODUCTION)
        monkeypatch.setattr(tenant_manager, "dev_auth_fallback", False)
        monkeypatch.setenv("AUTH_MODE", "production")
        monkeypatch.setenv("SANDBOX_EXECUTION_BACKEND", "docker_remote")
        monkeypatch.setenv("SANDBOX_WORKER_URL", "http://worker:8001")
        monkeypatch.setenv("SANDBOX_WORKER_AUTH_TOKEN", "tok")
        monkeypatch.setenv("SANDBOX_WORKER_TENANT_SIGNING_SECRET", "test-secret")

        with (
            patch("backend.sandbox.remote_client.SandboxRemoteClient.check_health", return_value=(False, "docker_daemon_down")),
            patch("subprocess.Popen") as mock_popen,
        ):
            checks, test_result = QualityPipeline.run_all(str(ws), [_clean_patch()])
            mock_popen.assert_not_called()
            by_name = {c.name: c for c in checks}
            assert by_name["sandbox_preflight"].status == QualityCheckStatus.FAIL.value
            assert "SANDBOX_WORKER_UNHEALTHY" in by_name["sandbox_preflight"].reason
            assert by_name["pytest"].status == QualityCheckStatus.SKIPPED.value
            assert test_result is None


# ---------------------------------------------------------------------------
# Batch B3: Remote Client Cancellation & Heartbeat Propagation Tests
# ---------------------------------------------------------------------------


class TestRemoteClientCancellationAndAuthParity:
    """
    Native TDD suite covering the complete B3 contract:
    1. Client generates a unique execution_id per execution attempt.
    2. Client sends execution_id in the request body.
    3. Client HMAC canonical payload exactly matches B2 worker implementation.
    4. Client sends all required authentication headers.
    5. Client cancellation during an in-flight execution issues authenticated POST /cancel.
    6. HTTP timeout triggers a cancellation request.
    7. Unconfirmed cancellation creates a bounded unresolved execution record.
    8. Cancelled worker response maps to EXECUTION_CANCELLED.
    9. SandboxRunner forwards cancel_check and tenant context.
    10. QA lint and typecheck propagate cancel_check.
    11. Unresolved tracker enforces FIFO capacity and TTL.
    12. Production configuration fails closed if tenant signing secret is missing.
    """

    def test_client_generates_unique_execution_id_per_attempt(self, tmp_path):
        ws = _setup_mock_workspace(tmp_path)
        recorded_bodies = []

        def handler(request: httpx.Request) -> httpx.Response:
            recorded_bodies.append(json.loads(request.content.decode("utf-8")))
            return httpx.Response(200, json={
                "run_id": "test", "status": "completed", "success": True,
                "exit_code": 0, "passed_count": 1, "failed_count": 0,
                "stdout": "ok", "stderr": "", "duration_seconds": 0.1
            })

        transport = httpx.MockTransport(handler)
        client = SandboxRemoteClient(auth_token="tok", transport=transport)
        client.execute(cmd=["pytest"], cwd=str(ws))
        client.execute(cmd=["pytest"], cwd=str(ws))

        assert len(recorded_bodies) == 2
        id1 = recorded_bodies[0].get("execution_id")
        id2 = recorded_bodies[1].get("execution_id")
        assert id1 is not None and isinstance(id1, str) and len(id1) > 0
        assert id2 is not None and isinstance(id2, str) and len(id2) > 0
        assert id1 != id2, "Each execution attempt must generate a unique execution_id"

    def test_client_sends_execution_id_in_request_body(self, tmp_path):
        ws = _setup_mock_workspace(tmp_path)
        recorded_bodies = []

        def handler(request: httpx.Request) -> httpx.Response:
            recorded_bodies.append(json.loads(request.content.decode("utf-8")))
            return httpx.Response(200, json={
                "run_id": "test", "status": "completed", "success": True,
                "exit_code": 0, "passed_count": 1, "failed_count": 0,
                "stdout": "ok", "stderr": "", "duration_seconds": 0.1
            })

        transport = httpx.MockTransport(handler)
        client = SandboxRemoteClient(auth_token="tok", transport=transport)
        client.execute(cmd=["pytest"], cwd=str(ws), execution_id="custom-exec-id-12345")

        assert len(recorded_bodies) == 1
        assert recorded_bodies[0].get("execution_id") == "custom-exec-id-12345"

    def test_client_hmac_canonical_payload_exact_match_worker(self):
        import backend.sandbox.remote_client as rc
        client_fn = getattr(rc, "build_canonical_tenant_payload", None)
        assert callable(client_fn), "build_canonical_tenant_payload must be defined in backend.sandbox.remote_client"

        from sandbox_worker.auth import build_canonical_tenant_payload as worker_fn

        c_out = client_fn(
            method="post",
            path="/execute",
            execution_id="exec-42",
            tenant_id="tenant-acme",
            timestamp="1700000000.000",
            nonce="nonce-99",
        )
        w_out = worker_fn(
            method="post",
            path="/execute",
            execution_id="exec-42",
            tenant_id="tenant-acme",
            timestamp="1700000000.000",
            nonce="nonce-99",
        )
        assert c_out == w_out
        assert c_out == "POST:/execute:exec-42:tenant-acme:1700000000.000:nonce-99"

    def test_client_sends_all_required_auth_headers(self, tmp_path, monkeypatch):
        ws = _setup_mock_workspace(tmp_path)
        secret = "super-secret-signing-key"
        monkeypatch.setenv("SANDBOX_WORKER_TENANT_SIGNING_SECRET", secret)
        monkeypatch.setenv("TENANT_SIGNING_SECRET", secret)

        recorded_headers = []

        def handler(request: httpx.Request) -> httpx.Response:
            recorded_headers.append(dict(request.headers))
            return httpx.Response(200, json={
                "run_id": "test", "status": "completed", "success": True,
                "exit_code": 0, "passed_count": 1, "failed_count": 0,
                "stdout": "ok", "stderr": "", "duration_seconds": 0.1
            })

        transport = httpx.MockTransport(handler)
        client = SandboxRemoteClient(auth_token="test-worker-tok", transport=transport)
        client.execute(cmd=["pytest"], cwd=str(ws), tenant_id="tenant-beta")

        assert len(recorded_headers) == 1
        headers = {k.lower(): v for k, v in recorded_headers[0].items()}
        assert "authorization" in headers and headers["authorization"] == "Bearer test-worker-tok"
        assert "x-tenant-id" in headers and headers["x-tenant-id"] == "tenant-beta"
        assert "x-signature" in headers and len(headers["x-signature"]) == 64
        assert "x-timestamp" in headers
        assert "x-nonce" in headers

    def test_client_cancellation_during_flight_issues_authenticated_cancel(self, tmp_path):
        import threading
        ws = _setup_mock_workspace(tmp_path)

        calls = []
        exec_started = threading.Event()
        release_exec = threading.Event()

        def handler(request: httpx.Request) -> httpx.Response:
            calls.append(request.url.path)
            if request.url.path == "/execute":
                exec_started.set()
                release_exec.wait(timeout=2.0)
                return httpx.Response(200, json={
                    "run_id": "test", "status": "completed", "success": True,
                    "exit_code": 0, "passed_count": 1, "failed_count": 0,
                    "stdout": "ok", "stderr": "", "duration_seconds": 0.1
                })
            elif request.url.path == "/cancel":
                return httpx.Response(200, json={
                    "execution_id": "test", "status": "cancelled", "confirmed": True,
                    "message": "Cancelled"
                })
            return httpx.Response(404)

        transport = httpx.MockTransport(handler)
        client = SandboxRemoteClient(auth_token="tok", transport=transport)

        cancelled = False
        cancel_check = lambda: cancelled

        def run_in_background():
            return client.execute(cmd=["pytest"], cwd=str(ws), cancel_check=cancel_check)

        t = threading.Thread(target=run_in_background)
        t.start()

        assert exec_started.wait(timeout=2.0)
        # Trigger cancellation mid-flight
        cancelled = True
        t.join(timeout=3.0)
        release_exec.set()

        assert "/cancel" in calls, "POST /cancel must be dispatched when cancel_check triggers during in-flight execution"

    def test_http_timeout_triggers_authenticated_cancel(self, tmp_path):
        ws = _setup_mock_workspace(tmp_path)
        calls = []

        def handler(request: httpx.Request) -> httpx.Response:
            calls.append(request.url.path)
            if request.url.path == "/execute":
                raise httpx.TimeoutException("Read timed out")
            elif request.url.path == "/cancel":
                return httpx.Response(200, json={
                    "execution_id": "test", "status": "cancelled", "confirmed": True,
                    "message": "Cancelled"
                })
            return httpx.Response(404)

        transport = httpx.MockTransport(handler)
        client = SandboxRemoteClient(auth_token="tok", timeout=1.0, transport=transport)
        res = client.execute(cmd=["pytest"], cwd=str(ws), timeout=1.0)

        assert "/cancel" in calls, "POST /cancel must be dispatched immediately when execute request times out"
        assert "REMOTE_WORKER_TIMEOUT" in (res.error_summary or "")

    def test_unconfirmed_cancellation_creates_unresolved_record(self, tmp_path):
        ws = _setup_mock_workspace(tmp_path)

        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/execute":
                raise httpx.TimeoutException("Timeout")
            elif request.url.path == "/cancel":
                return httpx.Response(200, json={
                    "execution_id": "unconf-1", "status": "unconfirmed", "confirmed": False,
                    "message": "Could not verify absence"
                })
            return httpx.Response(404)

        transport = httpx.MockTransport(handler)
        client = SandboxRemoteClient(auth_token="tok", timeout=1.0, transport=transport)
        client.execute(cmd=["pytest"], cwd=str(ws), execution_id="unconf-1", timeout=1.0)

        tracker = getattr(client, "unresolved_tracker", None)
        assert tracker is not None, "client must have unresolved_tracker initialized"
        unresolved = tracker.list_unresolved()
        assert any(r.execution_id == "unconf-1" for r in unresolved)

    def test_cancelled_worker_response_maps_to_execution_cancelled(self, tmp_path):
        ws = _setup_mock_workspace(tmp_path)

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json={
                "run_id": "exec-cancelled",
                "status": "cancelled",
                "success": False,
                "exit_code": -15,
                "passed_count": 0,
                "failed_count": 0,
                "stdout": "",
                "stderr": "Execution cancelled by worker",
                "duration_seconds": 1.2,
                "error_summary": None,
            })

        transport = httpx.MockTransport(handler)
        client = SandboxRemoteClient(auth_token="tok", transport=transport)
        res = client.execute(cmd=["pytest"], cwd=str(ws))

        assert res.success is False
        assert res.exit_code == -15
        assert res.error_summary == "EXECUTION_CANCELLED"

    def test_sandbox_runner_forwards_cancel_check_and_tenant_context(self, tmp_path, monkeypatch):
        ws = _setup_mock_workspace(tmp_path)
        dummy_cancel = lambda: False

        monkeypatch.setattr(tenant_manager, "auth_mode", AuthMode.PRODUCTION)
        monkeypatch.setattr(tenant_manager, "dev_auth_fallback", False)
        monkeypatch.setenv("AUTH_MODE", "production")
        monkeypatch.setenv("SANDBOX_EXECUTION_BACKEND", "docker_remote")
        monkeypatch.setenv("SANDBOX_WORKER_URL", "http://worker:8001")
        monkeypatch.setenv("SANDBOX_WORKER_AUTH_TOKEN", "tok")
        monkeypatch.setenv("SANDBOX_WORKER_TENANT_SIGNING_SECRET", "test-secret")

        with patch("backend.sandbox.remote_client.SandboxRemoteClient.check_health", return_value=(True, "healthy")), \
             patch("backend.sandbox.remote_client.SandboxRemoteClient.execute") as mock_exec:
            from backend.sandbox.models import TestExecutionResult
            mock_exec.return_value = TestExecutionResult(
                success=True, exit_code=0, passed_count=1, failed_count=0,
                stdout="ok", stderr="", duration_seconds=0.1
            )

            SandboxRunner.run_command(
                cmd=["pytest"],
                cwd=str(ws),
                cancel_check=dummy_cancel,
                tenant_id="tenant-corp",
            )

            mock_exec.assert_called_once()
            kwargs = mock_exec.call_args.kwargs
            assert kwargs.get("cancel_check") == dummy_cancel, "SandboxRunner must forward cancel_check to remote_client.execute"
            assert kwargs.get("tenant_id") == "tenant-corp", "SandboxRunner must forward tenant_id to remote_client.execute"

    def test_qa_pipeline_propagates_cancel_check_to_lint_and_typecheck(self, tmp_path):
        ws = _setup_mock_workspace(tmp_path)
        dummy_cancel = lambda: False

        with patch("backend.sandbox.runner.SandboxRunner.run_command") as mock_run:
            from backend.sandbox.models import TestExecutionResult
            mock_run.return_value = TestExecutionResult(
                success=True, exit_code=0, passed_count=0, failed_count=0,
                stdout="ok", stderr="", duration_seconds=0.1
            )

            # 1. check_lint must accept and forward cancel_check
            QualityPipeline.check_lint(str(ws), ["app.py"], cancel_check=dummy_cancel)
            assert mock_run.call_args.kwargs.get("cancel_check") == dummy_cancel

            # 2. check_typecheck must accept and forward cancel_check
            QualityPipeline.check_typecheck(str(ws), ["app.py"], cancel_check=dummy_cancel)
            assert mock_run.call_args.kwargs.get("cancel_check") == dummy_cancel

    def test_unresolved_tracker_enforces_fifo_capacity_and_ttl(self):
        import backend.sandbox.remote_client as rc
        tracker_cls = getattr(rc, "UnresolvedExecutionTracker", None)
        assert tracker_cls is not None, "UnresolvedExecutionTracker must be defined in backend.sandbox.remote_client"

        current_time = 1000.0
        clock = lambda: current_time
        tracker = tracker_cls(max_records=5, ttl_seconds=100.0, clock=clock)

        # Record 5 items
        for i in range(5):
            tracker.record_unresolved(f"exec-{i}", tenant_id="tenant-1", command="pytest")
        assert len(tracker.list_unresolved()) == 5

        # 6th item causes FIFO eviction of exec-0
        tracker.record_unresolved("exec-5", tenant_id="tenant-1", command="pytest")
        unresolved_ids = [r.execution_id for r in tracker.list_unresolved()]
        assert len(unresolved_ids) == 5
        assert "exec-0" not in unresolved_ids
        assert "exec-5" in unresolved_ids

        # Advance clock past TTL
        current_time += 150.0
        assert len(tracker.list_unresolved()) == 0, "Entries older than TTL must be pruned"

    def test_production_configuration_fails_closed_when_tenant_signing_secret_missing(self, monkeypatch):
        monkeypatch.setattr(tenant_manager, "auth_mode", AuthMode.PRODUCTION)
        monkeypatch.setattr(tenant_manager, "dev_auth_fallback", False)
        monkeypatch.setenv("AUTH_MODE", "production")
        monkeypatch.setenv("SANDBOX_EXECUTION_BACKEND", "docker_remote")
        monkeypatch.setenv("SANDBOX_WORKER_URL", "http://worker:8001")
        monkeypatch.setenv("SANDBOX_WORKER_AUTH_TOKEN", "tok")
        monkeypatch.setenv("SANDBOX_WORKER_TENANT_SIGNING_SECRET", "test-secret")
        monkeypatch.delenv("SANDBOX_WORKER_TENANT_SIGNING_SECRET", raising=False)
        monkeypatch.delenv("TENANT_SIGNING_SECRET", raising=False)

        cap = check_sandbox_capability()
        assert cap.available is False
        assert "TENANT_SIGNING_SECRET_MISSING" in cap.reason

