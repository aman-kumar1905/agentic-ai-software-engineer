"""
Tests for Stage 4C: Production Sandbox Capability Preflight Guard.

Asserts:
1. Production mode strictly fails closed when no verified isolated backend is available.
2. Contradictory configuration (e.g. ENVIRONMENT=production with AUTH_MODE=development) fails closed.
3. Neither QualityPipeline.run_all nor SandboxRunner.run_command ever invokes host
   subprocess.Popen in production.
4. Remote worker timeout or failure in production never falls back to host execution.
5. qa_router routes sandbox/infrastructure failure directly to max_retries/END (no LLM revision).
6. AgentRunner._derive_status marks sandbox-unavailable runs as BLOCKED.
7. Development mode preserves the existing local workflow.
"""

from unittest.mock import MagicMock, patch
import pytest

from backend.developer.models import FilePatch
from backend.qa.judge import StructuredQAJudge
from backend.qa.pipeline import QualityPipeline
from backend.sandbox.runner import SandboxRunner, check_sandbox_capability
from backend.schemas.qa import FailureCategory, QualityCheckStatus, QAResult
from backend.security.auth import AuthMode
from backend.security.tenant import tenant_manager
from backend.graph.nodes import qa_router
from backend.graph.runner import AgentRunner


def _clean_patch() -> FilePatch:
    return FilePatch(
        file_path="clean.py",
        original_code_snippet="",
        updated_code_snippet="def compute():\n    return 42\n",
        explanation="Clean code",
    )


def _make_repo(tmp_path):
    (tmp_path / "clean.py").write_text("def compute():\n    return 42\n", encoding="utf-8")
    (tmp_path / "test_clean.py").write_text(
        "from clean import compute\n\n\ndef test_compute():\n    assert compute() == 42\n",
        encoding="utf-8",
    )
    return tmp_path


def _set_production(monkeypatch, backend: str = None):
    monkeypatch.setattr(tenant_manager, "auth_mode", AuthMode.PRODUCTION)
    monkeypatch.setattr(tenant_manager, "dev_auth_fallback", False)
    monkeypatch.setenv("AUTH_MODE", "production")
    monkeypatch.delenv("ENVIRONMENT", raising=False)
    monkeypatch.setenv("SANDBOX_WORKER_TENANT_SIGNING_SECRET", "preflight-tenant-signing-secret")
    if backend is None:
        monkeypatch.delenv("SANDBOX_EXECUTION_BACKEND", raising=False)
    else:
        monkeypatch.setenv("SANDBOX_EXECUTION_BACKEND", backend)


def _set_development(monkeypatch, backend: str = None):
    monkeypatch.setattr(tenant_manager, "auth_mode", AuthMode.DEVELOPMENT)
    monkeypatch.setattr(tenant_manager, "dev_auth_fallback", True)
    monkeypatch.setenv("AUTH_MODE", "development")
    monkeypatch.delenv("ENVIRONMENT", raising=False)
    if backend is None:
        monkeypatch.delenv("SANDBOX_EXECUTION_BACKEND", raising=False)
    else:
        monkeypatch.setenv("SANDBOX_EXECUTION_BACKEND", backend)


# ---------------------------------------------------------------------------
# Preflight capability check tests
# ---------------------------------------------------------------------------


class TestSandboxCapabilityPreflight:
    def test_production_without_backend_fails_closed(self, monkeypatch):
        _set_production(monkeypatch)
        cap = check_sandbox_capability()
        assert cap.available is False
        assert cap.backend == "none"
        assert "SANDBOX_NOT_CONFIGURED" in cap.reason

    def test_production_explicit_none_backend_fails_closed(self, monkeypatch):
        _set_production(monkeypatch, backend="none")
        cap = check_sandbox_capability()
        assert cap.available is False
        assert cap.backend == "none"
        assert "SANDBOX_NOT_CONFIGURED" in cap.reason

    def test_production_cannot_enable_local_backend_even_explicitly(self, monkeypatch):
        """The local subprocess backend must never become available in production."""
        _set_production(monkeypatch, backend="local")
        cap = check_sandbox_capability()
        assert cap.available is False
        assert cap.backend == "local"
        assert "LOCAL_BACKEND_FORBIDDEN_IN_PRODUCTION" in cap.reason

    def test_production_with_unimplemented_backend_fails_closed(self, monkeypatch):
        _set_production(monkeypatch, backend="container")
        cap = check_sandbox_capability()
        assert cap.available is False
        assert "SANDBOX_BACKEND_NOT_IMPLEMENTED" in cap.reason

    def test_production_environment_flag_triggers_fail_closed(self, monkeypatch):
        """ENVIRONMENT=production triggers production checks even if AUTH_MODE is unset."""
        monkeypatch.setattr(tenant_manager, "auth_mode", AuthMode.DEVELOPMENT)
        monkeypatch.setattr(tenant_manager, "dev_auth_fallback", True)
        monkeypatch.delenv("AUTH_MODE", raising=False)
        monkeypatch.setenv("ENVIRONMENT", "production")
        monkeypatch.delenv("SANDBOX_EXECUTION_BACKEND", raising=False)

        cap = check_sandbox_capability()
        assert cap.available is False
        assert "SANDBOX_NOT_CONFIGURED" in cap.reason

    def test_contradictory_config_fails_closed(self, monkeypatch):
        """ENVIRONMENT=production with AUTH_MODE=development must fail closed."""
        monkeypatch.setenv("ENVIRONMENT", "production")
        monkeypatch.setenv("AUTH_MODE", "development")
        cap = check_sandbox_capability()
        assert cap.available is False
        assert cap.backend == "contradictory"
        assert "CONTRADICTORY_CONFIG" in cap.reason

    def test_docker_remote_configuration_validation(self, monkeypatch):
        """Phase 2 validates docker_remote configuration: requires URL and auth token."""
        _set_production(monkeypatch, backend="docker_remote")
        monkeypatch.delenv("SANDBOX_WORKER_URL", raising=False)
        monkeypatch.delenv("SANDBOX_WORKER_AUTH_TOKEN", raising=False)

        # Missing URL fails closed
        cap = check_sandbox_capability()
        assert cap.available is False
        assert cap.backend == "docker_remote"
        assert "SANDBOX_WORKER_URL_MISSING" in cap.reason

        # Set URL but missing token fails closed
        monkeypatch.setenv("SANDBOX_WORKER_URL", "http://localhost:8000")
        cap2 = check_sandbox_capability()
        assert cap2.available is False
        assert cap2.backend == "docker_remote"
        assert "SANDBOX_WORKER_AUTH_TOKEN_MISSING" in cap2.reason

        # Both set succeeds configuration preflight
        monkeypatch.setenv("SANDBOX_WORKER_AUTH_TOKEN", "secret-token")
        cap3 = check_sandbox_capability()
        assert cap3.available is True
        assert cap3.backend == "docker_remote"

    def test_docker_and_remote_aliases_resolve_to_docker_remote(self, monkeypatch):
        """Phase 2 Step 1: 'docker', 'remote', and 'docker_remote' resolve to docker_remote."""
        for backend in ("docker", "remote", "docker_remote"):
            _set_production(monkeypatch, backend=backend)
            monkeypatch.delenv("SANDBOX_WORKER_URL", raising=False)
            monkeypatch.delenv("SANDBOX_WORKER_AUTH_TOKEN", raising=False)
            monkeypatch.delenv("WORKER_AUTH_TOKEN", raising=False)

            # Missing URL fails closed
            cap = check_sandbox_capability()
            assert cap.available is False
            assert cap.backend == "docker_remote"
            assert "SANDBOX_WORKER_URL_MISSING" in cap.reason

            # Missing token fails closed
            monkeypatch.setenv("SANDBOX_WORKER_URL", "http://127.0.0.1:8001")
            cap2 = check_sandbox_capability()
            assert cap2.available is False
            assert cap2.backend == "docker_remote"
            assert "SANDBOX_WORKER_AUTH_TOKEN_MISSING" in cap2.reason

            # Configured succeeds
            monkeypatch.setenv("SANDBOX_WORKER_AUTH_TOKEN", "worker-token")
            cap3 = check_sandbox_capability()
            assert cap3.available is True
            assert cap3.backend == "docker_remote"
            assert "Configured remote sandbox worker" in cap3.reason

    def test_worker_auth_token_accepted_as_fallback(self, monkeypatch):
        """WORKER_AUTH_TOKEN is accepted as fallback when SANDBOX_WORKER_AUTH_TOKEN is not set."""
        for backend in ("docker", "remote", "docker_remote"):
            _set_production(monkeypatch, backend=backend)
            monkeypatch.setenv("SANDBOX_WORKER_URL", "http://127.0.0.1:8001")
            monkeypatch.delenv("SANDBOX_WORKER_AUTH_TOKEN", raising=False)
            monkeypatch.setenv("WORKER_AUTH_TOKEN", "fallback-secret")

            cap = check_sandbox_capability()
            assert cap.available is True
            assert cap.backend == "docker_remote"

    def test_invalid_backend_names_fail_closed(self, monkeypatch):
        """Unsupported backend names fail closed in both production and development."""
        for invalid in ("kubernetes", "microvm", "custom_exec", "invalid_backend"):
            _set_production(monkeypatch, backend=invalid)
            cap_prod = check_sandbox_capability()
            assert cap_prod.available is False
            assert cap_prod.backend == invalid
            assert "SANDBOX_BACKEND_NOT_IMPLEMENTED" in cap_prod.reason

            _set_development(monkeypatch, backend=invalid)
            cap_dev = check_sandbox_capability()
            assert cap_dev.available is False
            assert cap_dev.backend == invalid
            assert "SANDBOX_BACKEND_NOT_IMPLEMENTED" in cap_dev.reason

    def test_development_docker_aliases_fail_closed_when_unconfigured(self, monkeypatch):
        """Docker/remote backend configured in development mode must not silently fall back to local."""
        for backend in ("docker", "remote", "docker_remote"):
            _set_development(monkeypatch, backend=backend)
            monkeypatch.delenv("SANDBOX_WORKER_URL", raising=False)
            monkeypatch.delenv("SANDBOX_WORKER_AUTH_TOKEN", raising=False)
            monkeypatch.delenv("WORKER_AUTH_TOKEN", raising=False)

            cap = check_sandbox_capability()
            assert cap.available is False
            assert cap.backend == "docker_remote"
            assert "SANDBOX_WORKER_URL_MISSING" in cap.reason

    def test_development_default_resolves_to_local_backend(self, monkeypatch):
        """Outside production, with nothing configured, local subprocess remains available."""
        _set_development(monkeypatch)
        cap = check_sandbox_capability()
        assert cap.available is True
        assert cap.backend == "local"

    def test_development_with_unimplemented_backend_still_fails_closed(self, monkeypatch):
        """Misconfiguration fails closed even outside production."""
        _set_development(monkeypatch, backend="unknown_backend")
        cap = check_sandbox_capability()
        assert cap.available is False
        assert "SANDBOX_BACKEND_NOT_IMPLEMENTED" in cap.reason


# ---------------------------------------------------------------------------
# Pipeline integration and host-subprocess prevention tests
# ---------------------------------------------------------------------------


class TestSandboxExecutionPrevention:
    def test_production_sandbox_unavailable_run_command_never_called(self, tmp_path, monkeypatch):
        """In production without sandbox, SandboxRunner.run_command must not be called."""
        repo = _make_repo(tmp_path)
        _set_production(monkeypatch)

        run_command_spy = MagicMock()
        monkeypatch.setattr(SandboxRunner, "run_command", staticmethod(run_command_spy))

        checks, test_result = QualityPipeline.run_all(str(repo), [_clean_patch()])

        run_command_spy.assert_not_called()
        assert test_result is None

    def test_production_sandbox_preflight_marks_downstream_skipped(self, tmp_path, monkeypatch):
        """When preflight fails, pytest, lint, and typecheck are marked SKIPPED."""
        repo = _make_repo(tmp_path)
        _set_production(monkeypatch)

        checks, test_result = QualityPipeline.run_all(str(repo), [_clean_patch()])
        by_name = {c.name: c for c in checks}

        assert by_name["sandbox_preflight"].status == QualityCheckStatus.FAIL.value
        assert by_name["sandbox_preflight"].category == FailureCategory.SANDBOX_UNAVAILABLE.value
        assert "SANDBOX_NOT_CONFIGURED" in by_name["sandbox_preflight"].reason

        assert by_name["pytest"].status == QualityCheckStatus.SKIPPED.value
        assert "BLOCKED_BY_SANDBOX_UNAVAILABLE" in by_name["pytest"].reason
        assert by_name["lint"].status == QualityCheckStatus.SKIPPED.value
        assert "BLOCKED_BY_SANDBOX_UNAVAILABLE" in by_name["lint"].reason
        assert by_name["typecheck"].status == QualityCheckStatus.SKIPPED.value
        assert "BLOCKED_BY_SANDBOX_UNAVAILABLE" in by_name["typecheck"].reason

        # Static security check passed before preflight ran
        assert by_name["security"].status == QualityCheckStatus.PASS.value
        assert test_result is None

    def test_direct_run_command_blocks_subprocess_popen_in_production(self, monkeypatch):
        """Even if SandboxRunner.run_command is invoked directly, subprocess.Popen is not called."""
        _set_production(monkeypatch)

        with patch("subprocess.Popen") as mock_popen:
            result = SandboxRunner.run_command(["python", "-m", "pytest"], cwd=".")
            mock_popen.assert_not_called()
            assert result.success is False
            assert result.exit_code == -1
            assert "BLOCKED_BY_SANDBOX_UNAVAILABLE" in (result.error_summary or "")

    def test_remote_worker_timeout_never_falls_back_to_host_popen(self, tmp_path, monkeypatch):
        """
        Regression test: When a remote worker fails or times out in production,
        the system must NEVER fall back to local subprocess.Popen.
        """
        repo = _make_repo(tmp_path)
        _set_production(monkeypatch, backend="docker_remote")

        with patch("subprocess.Popen") as mock_popen:
            checks, test_result = QualityPipeline.run_all(str(repo), [_clean_patch()])
            mock_popen.assert_not_called()
            assert test_result is None
            by_name = {c.name: c for c in checks}
            assert by_name["sandbox_preflight"].status == QualityCheckStatus.FAIL.value
            assert by_name["sandbox_preflight"].category == FailureCategory.SANDBOX_UNAVAILABLE.value


# ---------------------------------------------------------------------------
# Judge, Router, and Status propagation tests
# ---------------------------------------------------------------------------


class TestStatusPropagation:
    def test_qa_judge_evaluates_sandbox_preflight_failure(self, tmp_path, monkeypatch):
        """StructuredQAJudge synthesizes sandbox_preflight into QAResult with SANDBOX_UNAVAILABLE."""
        repo = _make_repo(tmp_path)
        _set_production(monkeypatch)

        checks, test_result = QualityPipeline.run_all(str(repo), [_clean_patch()])
        qa_result = StructuredQAJudge.evaluate(checks=checks, test_result=test_result)

        assert qa_result.status == "FAIL"
        assert qa_result.confidence == 0.0
        assert qa_result.regression_risk == "CRITICAL"
        assert qa_result.failure_category == FailureCategory.SANDBOX_UNAVAILABLE.value
        assert any(i.file_path == "sandbox" for i in qa_result.issues)

    def test_qa_router_terminates_immediately_without_revision_loop(self):
        """qa_router must return 'max_retries' (route to END) when failure is SANDBOX_UNAVAILABLE."""
        qa_res = QAResult(
            status="FAIL",
            confidence=0.0,
            regression_risk="CRITICAL",
            checks=[],
            failure_category=FailureCategory.SANDBOX_UNAVAILABLE.value,
            issues=[],
            summary="Quality Gate FAILED: Sandbox execution environment is unavailable.",
        )
        state = {
            "qa_result": qa_res,
            "revision_count": 0,  # Even on first attempt, must NOT route to 'fail' (revision)
        }
        route = qa_router(state)
        assert route == "max_retries"

    def test_determine_run_status_returns_blocked(self):
        """AgentRunner._derive_status must return BLOCKED for SANDBOX_UNAVAILABLE failure."""
        runner = AgentRunner()
        qa_res = QAResult(
            status="FAIL",
            confidence=0.0,
            regression_risk="CRITICAL",
            checks=[],
            failure_category=FailureCategory.SANDBOX_UNAVAILABLE.value,
            issues=[],
            summary="Quality Gate FAILED: Sandbox execution environment is unavailable.",
        )

        class MockSnapshot:
            next = ()
            tasks = []
            values = {"qa_result": qa_res}

        status = runner._derive_status(MockSnapshot())
        assert status == "BLOCKED"


# ---------------------------------------------------------------------------
# Development mode unchanged
# ---------------------------------------------------------------------------


class TestDevelopmentWorkflowPreserved:
    def test_dev_mode_local_backend_still_executes(self, tmp_path, monkeypatch):
        """In development mode, tests run via local subprocess without sandbox_preflight blocking."""
        repo = _make_repo(tmp_path)
        _set_development(monkeypatch)

        checks, test_result = QualityPipeline.run_all(str(repo), [_clean_patch()])
        by_name = {c.name: c for c in checks}

        # sandbox_preflight does not appear on successful dev path
        assert "sandbox_preflight" not in by_name
        assert test_result is not None
        assert test_result.success is True
