"""
Integration tests for Stage 4C Phase 2 Step 2:
End-to-End QA Pipeline Integration Test for the Docker Remote Sandbox.

Covers:
Tier 1 (Deterministic / In-Process / Mocked Transport):
1. QualityPipeline.run_all() execution under SANDBOX_EXECUTION_BACKEND='docker', 'remote', and 'docker_remote'.
2. Candidate FilePatch materialization into isolated workspace verified in worker request payload.
3. Verification that persistent git repository remains completely unmodified on main.
4. Correct command mapping ('pytest', 'lint', 'typecheck') in worker request payload.
5. Bearer token authentication verified on incoming worker requests.
6. Execution response parsing (success, test failure, exit codes, passed/failed counts).
7. Fail-closed behavior on unhealthy worker (docker_available=False, 500, timeout, connection refused).
8. Strict assertion that host subprocess.Popen is NEVER invoked under any failure condition.

Tier 2 (Live Docker Daemon Integration - Gated behind RUN_DOCKER_INTEGRATION_TESTS=1):
- End-to-end execution against real loopback worker service and real Docker container.
"""

import contextlib
import json
import os
import secrets
import shutil
import socket
import subprocess
import threading
import time
from pathlib import Path
from typing import Any
from unittest.mock import patch

import httpx
import pytest
import uvicorn
from fastapi.testclient import TestClient

from backend.developer.models import FilePatch
from backend.qa.judge import StructuredQAJudge
from backend.qa.pipeline import QualityPipeline
from backend.sandbox.remote_client import SandboxRemoteClient
from backend.schemas.qa import FailureCategory, QualityCheckStatus
from backend.security.auth import AuthMode
from backend.security.tenant import tenant_manager
from sandbox_worker import config as worker_config
from sandbox_worker.app import app as worker_fastapi_app
from sandbox_worker.docker_exec import ContainerRunResult


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line(
        "markers", "docker_integration: requires a real local Docker daemon and the built sandbox image"
    )


# ---------------------------------------------------------------------------
# Test Fixtures & Helpers
# ---------------------------------------------------------------------------


@pytest.fixture
def clean_git_repo(tmp_path: Path) -> Path:
    """Creates a real disposable git repository with an initial commit on main."""
    repo_dir = tmp_path / "repo"
    repo_dir.mkdir(parents=True)
    subprocess.run(["git", "init"], cwd=str(repo_dir), capture_output=True, text=True, check=True)
    subprocess.run(["git", "config", "user.email", "test@antigravity.dev"], cwd=str(repo_dir), capture_output=True, text=True, check=True)
    subprocess.run(["git", "config", "user.name", "QA Integration Runner"], cwd=str(repo_dir), capture_output=True, text=True, check=True)
    (repo_dir / "calc.py").write_text("def add(a: int, b: int) -> int:\n    return 0  # buggy\n", encoding="utf-8")
    (repo_dir / "README.md").write_text("# Calc Repo\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=str(repo_dir), capture_output=True, text=True, check=True)
    subprocess.run(["git", "commit", "-m", "initial commit"], cwd=str(repo_dir), capture_output=True, text=True, check=True)
    subprocess.run(["git", "branch", "-M", "main"], check=False, cwd=str(repo_dir), capture_output=True, text=True)
    return repo_dir


def _candidate_patches_passing() -> list[FilePatch]:
    """Candidate patch that fixes calc.py and introduces test_calc.py."""
    return [
        FilePatch(
            file_path="calc.py",
            original_code_snippet="def add(a: int, b: int) -> int:\n    return 0  # buggy\n",
            updated_code_snippet="def add(a: int, b: int) -> int:\n    return a + b\n",
            explanation="Fix addition implementation",
        ),
        FilePatch(
            file_path="test_calc.py",
            original_code_snippet="",
            updated_code_snippet=(
                "from calc import add\n\n\n"
                "def test_add():\n"
                "    assert add(2, 3) == 5\n"
            ),
            explanation="Add tests for calc.py",
        ),
    ]


def _candidate_patches_failing() -> list[FilePatch]:
    """Candidate patch that introduces an assertion failure in test_calc.py."""
    return [
        FilePatch(
            file_path="calc.py",
            original_code_snippet="def add(a: int, b: int) -> int:\n    return 0  # buggy\n",
            updated_code_snippet="def add(a: int, b: int) -> int:\n    return a + b\n",
            explanation="Fix addition implementation",
        ),
        FilePatch(
            file_path="test_calc.py",
            original_code_snippet="",
            updated_code_snippet=(
                "from calc import add\n\n\n"
                "def test_add():\n"
                "    assert add(2, 3) == 999  # deliberate failure\n"
            ),
            explanation="Add failing test for calc.py",
        ),
    ]


def _configure_production_environment(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    backend: str = "docker",
    worker_url: str = "http://127.0.0.1:8001",
    auth_token: str = "test-worker-secret-token",
) -> None:
    """Configures the process environment for production multi-tenant execution."""
    monkeypatch.setattr(tenant_manager, "auth_mode", AuthMode.PRODUCTION)
    monkeypatch.setattr(tenant_manager, "dev_auth_fallback", False)
    monkeypatch.setenv("AUTH_MODE", "production")
    monkeypatch.delenv("ENVIRONMENT", raising=False)
    monkeypatch.setenv("SANDBOX_EXECUTION_BACKEND", backend)
    monkeypatch.setenv("SANDBOX_WORKER_URL", worker_url)
    monkeypatch.setenv("SANDBOX_WORKER_AUTH_TOKEN", auth_token)
    monkeypatch.setenv("SANDBOX_WORKER_TENANT_SIGNING_SECRET", "test-signing-secret")

    # Worker configuration
    worker_run_root = tmp_path / "worker_scratch"
    worker_run_root.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(worker_config, "WORKER_AUTH_TOKEN", auth_token)
    monkeypatch.setattr(worker_config, "TENANT_SIGNING_SECRET", "test-signing-secret")
    monkeypatch.setattr(worker_config, "RUN_ROOT", str(worker_run_root))


class MockWorkerTransportManager:
    """
    Manages in-process transport to the FastAPI worker app.
    Captures requests and allows customizing container execution results.
    """

    def __init__(self, token: str = "test-worker-secret-token") -> None:
        self.token = token
        self.captured_requests: list[dict[str, Any]] = []
        self.fastapi_client = TestClient(worker_fastapi_app)
        self.custom_container_result: ContainerRunResult | None = None
        self.docker_available: bool = True
        self.docker_reason: str = "healthy"
        self.server_error_status: int | None = None
        self.simulate_timeout: bool = False

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        if self.simulate_timeout:
            raise httpx.TimeoutException("Simulated worker timeout")

        if self.server_error_status is not None:
            return httpx.Response(self.server_error_status, text="Simulated Server Error")

        # Record captured request
        body_json = None
        if request.content:
            try:
                body_json = json.loads(request.content.decode("utf-8"))
            except (json.JSONDecodeError, UnicodeDecodeError):
                body_json = request.content.decode("utf-8", errors="ignore")

        self.captured_requests.append({
            "method": request.method,
            "path": request.url.path,
            "headers": dict(request.headers),
            "body": body_json,
        })

        # Intercept and dispatch to worker FastAPI application
        with (
            patch("sandbox_worker.app.is_docker_available", return_value=(self.docker_available, self.docker_reason)),
            patch(
                "sandbox_worker.app.run_in_container",
                return_value=self.custom_container_result
                or ContainerRunResult(
                    started=True,
                    exit_code=0,
                    stdout="=== 1 passed in 0.05s ===",
                    stderr="",
                    timed_out=False,
                    duration_seconds=0.1,
                ),
            ),
        ):
            resp = self.fastapi_client.request(
                method=request.method,
                url=request.url.path,
                headers=dict(request.headers),
                content=request.content,
            )
            return httpx.Response(
                status_code=resp.status_code,
                headers=resp.headers,
                content=resp.content,
            )


@pytest.fixture
def mock_worker_transport(monkeypatch: pytest.MonkeyPatch) -> MockWorkerTransportManager:
    """
    Hooks SandboxRemoteClient.__init__ to inject an in-process MockTransport
    routing to the FastAPI worker app.
    """
    token = "test-worker-secret-token"
    manager = MockWorkerTransportManager(token=token)
    mock_transport = httpx.MockTransport(manager.handle_request)

    orig_init = SandboxRemoteClient.__init__

    def patched_init(self, *args, **kwargs):
        if "transport" not in kwargs or kwargs["transport"] is None:
            kwargs["transport"] = mock_transport
        orig_init(self, *args, **kwargs)

    monkeypatch.setattr(SandboxRemoteClient, "__init__", patched_init)
    return manager


# ---------------------------------------------------------------------------
# Tier 1: Deterministic Pipeline-to-Worker Integration Tests
# ---------------------------------------------------------------------------


class TestTier1QAPipelineDockerIntegration:
    """
    Tier 1 tests: exercises QualityPipeline.run_all() end-to-end through the
    FastAPI worker app without opening external sockets or launching Docker containers.
    """

    def test_qa_pipeline_run_all_success_with_docker_backend(
        self, clean_git_repo: Path, mock_worker_transport: MockWorkerTransportManager, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ):
        """
        SANDBOX_EXECUTION_BACKEND='docker' executes candidate patch through remote worker.
        Asserts patch materialization, request serialization, check PASS, and NO host subprocess.Popen.
        """
        _configure_production_environment(monkeypatch, tmp_path, backend="docker")
        patches = _candidate_patches_passing()

        with patch("subprocess.Popen") as mock_popen:
            checks, test_result = QualityPipeline.run_all(str(clean_git_repo), patches, tenant_id="test-org")

        # 1. Host subprocess.Popen was NEVER called
        mock_popen.assert_not_called()

        # 2. Pipeline checks passed
        by_name = {c.name: c for c in checks}
        assert "sandbox_preflight" not in by_name  # preflight passed cleanly
        assert by_name["pytest"].status == QualityCheckStatus.PASS.value
        assert by_name["pytest"].exit_code == 0
        assert test_result is not None
        assert test_result.success is True
        assert test_result.passed_count == 1
        assert test_result.failed_count == 0

        # 3. Remote worker received GET /health and POST /execute
        paths = [r["path"] for r in mock_worker_transport.captured_requests]
        assert "/health" in paths
        assert "/execute" in paths

        # 4. Verify /execute request payload and auth
        execute_reqs = [r for r in mock_worker_transport.captured_requests if r["path"] == "/execute"]
        assert len(execute_reqs) >= 1
        pytest_req = execute_reqs[0]
        assert pytest_req["headers"].get("authorization") == "Bearer test-worker-secret-token"
        assert pytest_req["body"]["command"] == "pytest"

        # 5. Verify candidate patches were materialized into the serialized workspace
        files_map = {f["path"]: f["content"] for f in pytest_req["body"]["files"]}
        assert "calc.py" in files_map
        assert "return a + b" in files_map["calc.py"]
        assert "test_calc.py" in files_map
        assert "assert add(2, 3) == 5" in files_map["test_calc.py"]

        # 6. Verify persistent workspace remained completely unmodified on main
        persistent_calc = (clean_git_repo / "calc.py").read_text(encoding="utf-8")
        assert "return 0  # buggy" in persistent_calc
        assert not (clean_git_repo / "test_calc.py").exists()

        git_status = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=str(clean_git_repo),
            capture_output=True,
            text=True,
            check=True,
        )
        assert git_status.stdout.strip() == "", "Persistent repository working tree was modified!"

    def test_qa_pipeline_run_all_success_with_remote_alias(
        self, clean_git_repo: Path, mock_worker_transport: MockWorkerTransportManager, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ):
        """SANDBOX_EXECUTION_BACKEND='remote' alias functions identically to 'docker'."""
        _configure_production_environment(monkeypatch, tmp_path, backend="remote")
        patches = _candidate_patches_passing()

        with patch("subprocess.Popen") as mock_popen:
            checks, test_result = QualityPipeline.run_all(str(clean_git_repo), patches, tenant_id="test-org")

        mock_popen.assert_not_called()
        by_name = {c.name: c for c in checks}
        assert by_name["pytest"].status == QualityCheckStatus.PASS.value
        assert test_result is not None
        assert test_result.success is True

    def test_qa_pipeline_run_all_success_with_docker_remote_alias(
        self, clean_git_repo: Path, mock_worker_transport: MockWorkerTransportManager, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ):
        """SANDBOX_EXECUTION_BACKEND='docker_remote' canonical alias functions correctly."""
        _configure_production_environment(monkeypatch, tmp_path, backend="docker_remote")
        patches = _candidate_patches_passing()

        with patch("subprocess.Popen") as mock_popen:
            checks, test_result = QualityPipeline.run_all(str(clean_git_repo), patches, tenant_id="test-org")

        mock_popen.assert_not_called()
        by_name = {c.name: c for c in checks}
        assert by_name["pytest"].status == QualityCheckStatus.PASS.value
        assert test_result is not None
        assert test_result.success is True

    def test_qa_pipeline_captures_container_test_failure(
        self, clean_git_repo: Path, mock_worker_transport: MockWorkerTransportManager, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ):
        """When pytest fails in the container, QualityPipeline maps it to FAIL with TEST_FAILURE category."""
        _configure_production_environment(monkeypatch, tmp_path, backend="docker")
        patches = _candidate_patches_failing()

        mock_worker_transport.custom_container_result = ContainerRunResult(
            started=True,
            exit_code=1,
            stdout="=== 1 failed in 0.05s ===\nAssertionError: assert 5 == 999",
            stderr="FAILED test_calc.py::test_add",
            timed_out=False,
            duration_seconds=0.2,
        )

        with patch("subprocess.Popen") as mock_popen:
            checks, test_result = QualityPipeline.run_all(str(clean_git_repo), patches, tenant_id="test-org")

        mock_popen.assert_not_called()
        by_name = {c.name: c for c in checks}
        assert by_name["pytest"].status == QualityCheckStatus.FAIL.value
        assert by_name["pytest"].category == FailureCategory.TEST_FAILURE.value
        assert by_name["pytest"].exit_code == 1
        assert test_result is not None
        assert test_result.success is False
        assert test_result.failed_count == 1

        judge_result = StructuredQAJudge.evaluate(checks, test_result)
        assert judge_result.status == "FAIL"
        assert judge_result.failure_category == FailureCategory.TEST_FAILURE.value

    def test_unhealthy_worker_preflight_fails_closed_and_blocks_execution(
        self, clean_git_repo: Path, mock_worker_transport: MockWorkerTransportManager, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ):
        """If worker reports docker_available=False, preflight fails closed and skips all checks."""
        _configure_production_environment(monkeypatch, tmp_path, backend="docker")
        mock_worker_transport.docker_available = False
        mock_worker_transport.docker_reason = "DOCKER_DAEMON_NOT_RUNNING"

        patches = _candidate_patches_passing()

        with patch("subprocess.Popen") as mock_popen:
            checks, test_result = QualityPipeline.run_all(str(clean_git_repo), patches, tenant_id="test-org")

        mock_popen.assert_not_called()
        by_name = {c.name: c for c in checks}
        assert by_name["sandbox_preflight"].status == QualityCheckStatus.FAIL.value
        assert by_name["sandbox_preflight"].category == FailureCategory.SANDBOX_UNAVAILABLE.value
        assert "SANDBOX_WORKER_UNHEALTHY" in by_name["sandbox_preflight"].reason

        # Pytest, lint, typecheck are skipped
        assert by_name["pytest"].status == QualityCheckStatus.SKIPPED.value
        assert by_name["lint"].status == QualityCheckStatus.SKIPPED.value
        assert by_name["typecheck"].status == QualityCheckStatus.SKIPPED.value
        assert test_result is None

    def test_worker_http_500_fails_closed_without_host_execution(
        self, clean_git_repo: Path, mock_worker_transport: MockWorkerTransportManager, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ):
        """Worker returning HTTP 500 during execute fails closed without host fallback."""
        _configure_production_environment(monkeypatch, tmp_path, backend="docker")
        patches = _candidate_patches_passing()

        orig_handle = mock_worker_transport.handle_request

        def conditional_handle(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/execute":
                return httpx.Response(500, text="Internal Container Daemon Failure")
            return orig_handle(request)

        mock_transport = httpx.MockTransport(conditional_handle)

        def patched_client_init(self, *args, **kwargs):
            self.base_url = "http://127.0.0.1:8001"
            self.auth_token = "test-worker-secret-token"
            self.timeout = 35.0
            self._transport = mock_transport

        monkeypatch.setattr(SandboxRemoteClient, "__init__", patched_client_init)

        with patch("subprocess.Popen") as mock_popen:
            checks, test_result = QualityPipeline.run_all(str(clean_git_repo), patches, tenant_id="test-org")

        mock_popen.assert_not_called()
        by_name = {c.name: c for c in checks}
        assert by_name["pytest"].status == QualityCheckStatus.FAIL.value
        assert test_result is not None
        assert test_result.success is False
        assert "WORKER_HTTP_ERROR_500" in (test_result.error_summary or "")

    def test_worker_timeout_fails_closed_without_host_execution(
        self, clean_git_repo: Path, mock_worker_transport: MockWorkerTransportManager, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ):
        """Worker timeout fails closed with REMOTE_WORKER_TIMEOUT and no host fallback."""
        _configure_production_environment(monkeypatch, tmp_path, backend="docker")
        patches = _candidate_patches_passing()

        orig_handle = mock_worker_transport.handle_request

        def timeout_on_execute(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/execute":
                raise httpx.TimeoutException("Remote worker execution timeout")
            return orig_handle(request)

        mock_transport = httpx.MockTransport(timeout_on_execute)

        def patched_client_init(self, *args, **kwargs):
            self.base_url = "http://127.0.0.1:8001"
            self.auth_token = "test-worker-secret-token"
            self.timeout = 35.0
            self._transport = mock_transport

        monkeypatch.setattr(SandboxRemoteClient, "__init__", patched_client_init)

        with patch("subprocess.Popen") as mock_popen:
            checks, test_result = QualityPipeline.run_all(str(clean_git_repo), patches, tenant_id="test-org")

        mock_popen.assert_not_called()
        by_name = {c.name: c for c in checks}
        assert by_name["pytest"].status == QualityCheckStatus.FAIL.value
        assert test_result is not None
        assert test_result.success is False
        assert "REMOTE_WORKER_TIMEOUT" in (test_result.error_summary or "")

    def test_worker_auth_failure_401_fails_closed(
        self, clean_git_repo: Path, mock_worker_transport: MockWorkerTransportManager, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ):
        """Worker returning 401 Unauthorized fails closed without host fallback."""
        _configure_production_environment(monkeypatch, tmp_path, backend="docker")
        patches = _candidate_patches_passing()

        orig_handle = mock_worker_transport.handle_request
        mock_transport = httpx.MockTransport(orig_handle)

        def patched_client_init(self, *args, **kwargs):
            self.base_url = "http://127.0.0.1:8001"
            self.auth_token = "wrong-invalid-token"  # mismatches worker token
            self.timeout = 35.0
            self._transport = mock_transport

        monkeypatch.setattr(SandboxRemoteClient, "__init__", patched_client_init)

        with patch("subprocess.Popen") as mock_popen:
            checks, test_result = QualityPipeline.run_all(str(clean_git_repo), patches, tenant_id="test-org")

        mock_popen.assert_not_called()
        by_name = {c.name: c for c in checks}
        assert by_name["pytest"].status == QualityCheckStatus.FAIL.value
        assert test_result is not None
        assert test_result.success is False
        assert "WORKER_UNAUTHORIZED" in (test_result.error_summary or "")

    def test_command_mapping_for_lint_and_typecheck(
        self, clean_git_repo: Path, mock_worker_transport: MockWorkerTransportManager, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ):
        """Verifies that check_lint and check_typecheck dispatch 'lint' and 'typecheck' commands to the worker."""
        _configure_production_environment(monkeypatch, tmp_path, backend="docker")

        with patch("subprocess.Popen") as mock_popen:
            lint_check = QualityPipeline.check_lint(str(clean_git_repo), ["calc.py"], tenant_id="test-org")
            type_check = QualityPipeline.check_typecheck(str(clean_git_repo), ["calc.py"], tenant_id="test-org")

        mock_popen.assert_not_called()
        assert lint_check.status == QualityCheckStatus.PASS.value
        assert type_check.status == QualityCheckStatus.PASS.value

        commands_sent = [
            r["body"]["command"]
            for r in mock_worker_transport.captured_requests
            if r["path"] == "/execute" and isinstance(r.get("body"), dict)
        ]
        assert "lint" in commands_sent
        assert "typecheck" in commands_sent

    def test_missing_auth_token_blocks_preflight(
        self, clean_git_repo: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ):
        """Missing worker auth token fails closed during capability preflight before execution."""
        _configure_production_environment(monkeypatch, tmp_path, backend="docker")
        monkeypatch.delenv("SANDBOX_WORKER_AUTH_TOKEN", raising=False)
        monkeypatch.delenv("WORKER_AUTH_TOKEN", raising=False)

        with patch("subprocess.Popen") as mock_popen:
            checks, test_result = QualityPipeline.run_all(str(clean_git_repo), _candidate_patches_passing(), tenant_id="test-org")

        mock_popen.assert_not_called()
        by_name = {c.name: c for c in checks}
        assert by_name["sandbox_preflight"].status == QualityCheckStatus.FAIL.value
        assert "SANDBOX_WORKER_AUTH_TOKEN_MISSING" in by_name["sandbox_preflight"].reason
        assert by_name["pytest"].status == QualityCheckStatus.SKIPPED.value
        assert test_result is None

    def test_worker_connection_refused_blocks_preflight(
        self, clean_git_repo: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ):
        """Unreachable worker daemon fails closed during preflight health check."""
        _configure_production_environment(monkeypatch, tmp_path, backend="docker")

        def connection_refused_handler(request: httpx.Request):
            raise httpx.ConnectError("Connection refused")

        mock_transport = httpx.MockTransport(connection_refused_handler)

        def patched_client_init(self, *args, **kwargs):
            self.base_url = "http://127.0.0.1:8001"
            self.auth_token = "test-worker-secret-token"
            self.timeout = 35.0
            self._transport = mock_transport

        monkeypatch.setattr(SandboxRemoteClient, "__init__", patched_client_init)

        with patch("subprocess.Popen") as mock_popen:
            checks, test_result = QualityPipeline.run_all(str(clean_git_repo), _candidate_patches_passing(), tenant_id="test-org")

        mock_popen.assert_not_called()
        by_name = {c.name: c for c in checks}
        assert by_name["sandbox_preflight"].status == QualityCheckStatus.FAIL.value
        assert "SANDBOX_WORKER_UNHEALTHY: WORKER_HEALTH_UNREACHABLE" in by_name["sandbox_preflight"].reason
        assert by_name["pytest"].status == QualityCheckStatus.SKIPPED.value
        assert test_result is None


# ---------------------------------------------------------------------------
# Tier 2: Live Docker Daemon Integration Tests (Gated by RUN_DOCKER_INTEGRATION_TESTS=1)
# ---------------------------------------------------------------------------


@contextlib.contextmanager
def live_loopback_worker(tmp_path: Path, token: str | None = None):
    """
    Spawns an ephemeral in-process uvicorn server running sandbox_worker.app:app
    bound strictly to 127.0.0.1 on an OS-assigned dynamic port.
    Guarantees clean shutdown and thread join in finally.
    """
    token = token or secrets.token_hex(16)

    # Bind strictly to dynamic OS port on 127.0.0.1 only
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]

    worker_scratch = tmp_path / "live_worker_scratch"
    worker_scratch.mkdir(parents=True, exist_ok=True)

    orig_token = worker_config.WORKER_AUTH_TOKEN
    orig_root = worker_config.RUN_ROOT
    worker_config.WORKER_AUTH_TOKEN = token
    worker_config.RUN_ROOT = str(worker_scratch)

    server = None
    thread = None

    try:
        config = uvicorn.Config(
            worker_fastapi_app,
            host="127.0.0.1",
            port=port,
            log_level="error",
            access_log=False,
        )
        server = uvicorn.Server(config)

        thread = threading.Thread(target=server.run, daemon=True)
        thread.start()

        # Wait for server to respond to GET /health (up to 5s)
        worker_url = f"http://127.0.0.1:{port}"
        deadline = time.time() + 5.0
        started = False
        while time.time() < deadline:
            try:
                with httpx.Client(timeout=1.0) as client:
                    resp = client.get(f"{worker_url}/health")
                    if resp.status_code == 200:
                        started = True
                        break
            except (httpx.ConnectError, httpx.TimeoutException):
                time.sleep(0.1)

        if not started:
            raise RuntimeError(f"Live test sandbox worker failed to start on {worker_url}")

        yield worker_url, token
    finally:
        try:
            if server is not None:
                server.should_exit = True
            if thread is not None and thread.is_alive():
                thread.join(timeout=5.0)
                if thread.is_alive():
                    raise RuntimeError(
                        f"Cleanup failure: worker server thread {thread.ident} did not terminate within 5.0s grace period."
                    )
        finally:
            worker_config.WORKER_AUTH_TOKEN = orig_token
            worker_config.RUN_ROOT = orig_root
            shutil.rmtree(worker_scratch, ignore_errors=True)


def _tier2_docker_enabled() -> bool:
    if os.getenv("RUN_DOCKER_INTEGRATION_TESTS", "").strip() != "1":
        return False
    if shutil.which("docker") is None:
        return False
    from sandbox_worker.docker_exec import is_docker_available
    available, _ = is_docker_available()
    return available


@pytest.mark.docker_integration
@pytest.mark.skipif(
    not _tier2_docker_enabled(),
    reason="Tier 2 live Docker integration tests require RUN_DOCKER_INTEGRATION_TESTS=1 and Docker daemon",
)
class TestTier2LiveDockerIntegration:
    """
    Tier 2 tests: executes QualityPipeline.run_all() against a real loopback
    sandbox_worker service and real Docker containers using sandbox-worker-exec:latest.
    Strictly opt-in: never runs unless explicitly approved and enabled.
    """

    def test_live_docker_pipeline_successful_patch(
        self, clean_git_repo: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ):
        """End-to-end live test: QualityPipeline -> HTTP worker -> real Docker container -> pytest PASS."""
        with live_loopback_worker(tmp_path) as (worker_url, auth_token):
            _configure_production_environment(
                monkeypatch,
                tmp_path,
                backend="docker",
                worker_url=worker_url,
                auth_token=auth_token,
            )
            patches = _candidate_patches_passing()

            with patch("subprocess.Popen", wraps=subprocess.Popen) as spy_popen:
                checks, test_result = QualityPipeline.run_all(str(clean_git_repo), patches, tenant_id="test-org")

            # Verify no host command was executed outside of docker
            for call_args in spy_popen.call_args_list:
                args = call_args[0]
                cmd = args[0] if args else call_args[1].get("cmd", [])
                assert cmd[0] == "docker", f"Host subprocess executed non-docker command: {cmd}"

            # Assert test execution succeeded
            by_name = {c.name: c for c in checks}
            assert "sandbox_preflight" not in by_name
            assert by_name["pytest"].status == QualityCheckStatus.PASS.value
            assert by_name["pytest"].exit_code == 0
            assert test_result is not None
            assert test_result.success is True
            assert test_result.passed_count == 1
            assert test_result.failed_count == 0

            # Verify persistent git workspace on main remains untouched
            persistent_calc = (clean_git_repo / "calc.py").read_text(encoding="utf-8")
            assert "return 0  # buggy" in persistent_calc
            assert not (clean_git_repo / "test_calc.py").exists()

            git_status = subprocess.run(
                ["git", "status", "--porcelain"],
                check=False,
                cwd=str(clean_git_repo),
                capture_output=True,
                text=True,
            )
            assert git_status.stdout.strip() == "", "Persistent repo was modified by live container!"

    def test_live_docker_pipeline_failing_patch(
        self, clean_git_repo: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ):
        """End-to-end live test: failing assertion in container is mapped to FAIL with TEST_FAILURE."""
        with live_loopback_worker(tmp_path) as (worker_url, auth_token):
            _configure_production_environment(
                monkeypatch,
                tmp_path,
                backend="docker",
                worker_url=worker_url,
                auth_token=auth_token,
            )
            patches = _candidate_patches_failing()

            checks, test_result = QualityPipeline.run_all(str(clean_git_repo), patches, tenant_id="test-org")

            by_name = {c.name: c for c in checks}
            assert by_name["pytest"].status == QualityCheckStatus.FAIL.value
            assert by_name["pytest"].category == FailureCategory.TEST_FAILURE.value
            assert by_name["pytest"].exit_code == 1
            assert test_result is not None
            assert test_result.success is False
            assert test_result.failed_count == 1

            judge_result = StructuredQAJudge.evaluate(checks, test_result)
            assert judge_result.status == "FAIL"
            assert judge_result.failure_category == FailureCategory.TEST_FAILURE.value

            # Verify persistent git workspace on main remains untouched
            git_status = subprocess.run(
                ["git", "status", "--porcelain"],
                check=False,
                cwd=str(clean_git_repo),
                capture_output=True,
                text=True,
            )
            assert git_status.stdout.strip() == "", "Persistent repo was modified by live container!"

    def test_live_docker_pipeline_invalid_image_fails_closed(
        self, clean_git_repo: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ):
        """
        When worker is configured with a nonexistent image tag, docker image inspect
        fails, causing preflight to fail closed without running or touching sandbox-worker-exec:latest.
        """
        nonexistent_image = "sandbox-worker-exec:nonexistent-tag-safeguard-never-exists"
        with live_loopback_worker(tmp_path) as (worker_url, auth_token):
            _configure_production_environment(
                monkeypatch,
                tmp_path,
                backend="docker",
                worker_url=worker_url,
                auth_token=auth_token,
            )
            # Override worker image setting
            monkeypatch.setattr(worker_config, "SANDBOX_IMAGE", nonexistent_image)
            monkeypatch.setenv("SANDBOX_WORKER_IMAGE", nonexistent_image)

            with patch("subprocess.Popen", wraps=subprocess.Popen) as spy_popen:
                checks, test_result = QualityPipeline.run_all(str(clean_git_repo), _candidate_patches_passing(), tenant_id="test-org")

            for call_args in spy_popen.call_args_list:
                args = call_args[0]
                cmd = args[0] if args else call_args[1].get("cmd", [])
                assert cmd[0] == "docker", f"Host subprocess executed non-docker command: {cmd}"

            by_name = {c.name: c for c in checks}
            assert by_name["sandbox_preflight"].status == QualityCheckStatus.FAIL.value
            assert by_name["sandbox_preflight"].category == FailureCategory.SANDBOX_UNAVAILABLE.value
            assert "SANDBOX_WORKER_UNHEALTHY" in by_name["sandbox_preflight"].reason
            assert by_name["pytest"].status == QualityCheckStatus.SKIPPED.value
            assert test_result is None

    def test_live_docker_pipeline_unavailable_worker_fails_closed(
        self, clean_git_repo: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ):
        """Unreachable worker URL fails closed without host fallback."""
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", 0))
            unused_port = s.getsockname()[1]

        _configure_production_environment(
            monkeypatch,
            tmp_path,
            backend="docker",
            worker_url=f"http://127.0.0.1:{unused_port}",
            auth_token="dummy-token",
        )

        with patch("subprocess.Popen") as mock_popen:
            checks, test_result = QualityPipeline.run_all(str(clean_git_repo), _candidate_patches_passing(), tenant_id="test-org")

        mock_popen.assert_not_called()
        by_name = {c.name: c for c in checks}
        assert by_name["sandbox_preflight"].status == QualityCheckStatus.FAIL.value
        assert "SANDBOX_WORKER_UNHEALTHY" in by_name["sandbox_preflight"].reason
        assert by_name["pytest"].status == QualityCheckStatus.SKIPPED.value
        assert test_result is None
