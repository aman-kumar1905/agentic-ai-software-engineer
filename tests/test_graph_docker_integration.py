"""
tests/test_graph_docker_integration.py

End-to-end integration tests for the full LangGraph agent workflow:
User request -> Router -> Planner -> Developer -> Docker QA -> Policy -> Approval (interrupt) -> Resume -> Git Commit.

Supports two tiers:
- Tier 1: Deterministic non-live full graph orchestration with in-process mock worker.
- Tier 2: Live Docker integration using real sandbox_worker service and real Docker containers.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any
from unittest.mock import patch

import httpx
import pytest
from pydantic import BaseModel

from backend.developer.models import FilePatch
from backend.graph.runner import AgentRunner
from backend.sandbox.remote_client import SandboxRemoteClient
from backend.schemas.developer import DeveloperResult, FileChange
from backend.schemas.planning import ExecutionPlan, PlanStep
from backend.schemas.qa import QAResult
from backend.schemas.routing import RoutingDecision, TaskType
from backend.vcs.models import ApprovalDecision
from backend.vcs.workspace_lock import WorkspaceLockManager
from sandbox_worker.docker_exec import ContainerRunResult
from tests.test_qa_pipeline_docker_integration import (
    MockWorkerTransportManager,
    _tier2_docker_enabled,
    live_loopback_worker,
)

# ---------------------------------------------------------------------------
# Test Fixtures & Environment Helpers
# ---------------------------------------------------------------------------


@pytest.fixture
def disposable_git_workspace(tmp_path: Path) -> Path:
    """
    Creates an isolated Git repository with a baseline Python library and test suite.
    Located entirely under tmp_path; never touches the persistent project repository.
    """
    repo = tmp_path / "workspaces" / "test-org" / "test-project"
    repo.mkdir(parents=True, exist_ok=True)

    # Initialize git repository on main branch
    subprocess.run(["git", "init", "-b", "main"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "Test Agent"], cwd=repo, check=True, capture_output=True)
    subprocess.run(
        ["git", "config", "user.email", "test-agent@antigravity.dev"],
        cwd=repo,
        check=True,
        capture_output=True,
    )
    subprocess.run(
        ["git", "config", "commit.gpgsign", "false"],
        cwd=repo,
        check=True,
        capture_output=True,
    )

    # Seed baseline files: math_lib has a bug (return a - b) that test_math catches
    math_lib_content = "def add(a: int, b: int) -> int:\n    return a - b\n"
    test_math_content = (
        "from math_lib import add\n\n\ndef test_add():\n    assert add(2, 3) == 5\n"
    )

    (repo / "math_lib.py").write_text(math_lib_content, encoding="utf-8")
    tests_dir = repo / "tests"
    tests_dir.mkdir(parents=True, exist_ok=True)
    (tests_dir / "test_math.py").write_text(test_math_content, encoding="utf-8")

    # Commit baseline
    subprocess.run(["git", "add", "."], cwd=repo, check=True, capture_output=True)
    subprocess.run(
        ["git", "commit", "-m", "Initial baseline commit with buggy add()"],
        cwd=repo,
        check=True,
        capture_output=True,
    )

    return repo


def _setup_mock_agents(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Sets up deterministic mock responses for LLM agent nodes:
    - router: TaskType.CODE_GENERATION, requires_planning=True, requires_knowledge=False
    - planner: ExecutionPlan with single step to fix math_lib.py
    - developer: FilePatch replacing 'return a - b' with 'return a + b'
    - qa review: advisory PASS
    """
    # 1. Router node mock
    monkeypatch.setattr(
        "backend.graph.nodes.route_task",
        lambda msg: RoutingDecision(
            task_type=TaskType.CODE_GENERATION,
            confidence=0.99,
            reasoning="Deterministic test routing: bug fix in math_lib",
            requires_planning=True,
            requires_knowledge=False,
        ),
    )

    # 2. Planner node mock
    monkeypatch.setattr(
        "backend.graph.nodes.create_plan",
        lambda *args, **kwargs: ExecutionPlan(
            goal="Fix addition bug in math_lib.py",
            steps=[
                PlanStep(
                    step_number=1,
                    action="Update add to return a + b",
                    agent="developer",
                    files=["math_lib.py"],
                    symbols=["add"],
                    tests=["tests/test_math.py"],
                )
            ],
            success_criteria="tests/test_math.py passes",
        ),
    )

    # 3. Developer node patch generator mock
    class _PatchResponse(BaseModel):
        patches: list[FilePatch]

    def _fake_invoke_structured(llm: Any, schema: Any, prompt: str) -> Any:
        return _PatchResponse(
            patches=[
                FilePatch(
                    file_path="math_lib.py",
                    original_code_snippet="def add(a: int, b: int) -> int:\n    return a - b\n",
                    updated_code_snippet="def add(a: int, b: int) -> int:\n    return a + b\n",
                    explanation="Fix addition operator to return a + b",
                )
            ]
        )

    monkeypatch.setattr("backend.graph.nodes.invoke_structured", _fake_invoke_structured)
    monkeypatch.setattr("backend.services.llm.get_llm", lambda *args, **kwargs: object())

    # 4. QA advisory reviewer mock
    monkeypatch.setattr(
        "backend.graph.nodes.review_code_changes",
        lambda *args, **kwargs: QAResult(
            status="PASS",
            issues=[],
            test_cases=["tests/test_math.py"],
            summary="Advisory review passed.",
        ),
    )


class SequenceWorkerTransportManager(MockWorkerTransportManager):
    """
    Mock transport manager that yields a sequence of container execution results
    for pytest on successive /execute requests. Simulates a failing first attempt
    followed by a passing revised attempt, while letting non-pytest commands (lint, typecheck)
    pass cleanly.
    """

    def __init__(
        self,
        token: str,
        pytest_results: list[ContainerRunResult] | None = None,
        results: list[ContainerRunResult] | None = None,
        default_pytest_result: ContainerRunResult | None = None,
    ) -> None:
        super().__init__(token=token)
        raw_results = pytest_results if pytest_results is not None else (results or [])
        self.pytest_results_queue = list(raw_results)
        self.default_pytest_result = default_pytest_result

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        if request.url.path == "/execute":
            cmd = None
            if request.content:
                try:
                    body = json.loads(request.content.decode("utf-8"))
                    cmd = body.get("command")
                except (json.JSONDecodeError, UnicodeDecodeError, AttributeError):
                    cmd = None
            if cmd == "pytest":
                if self.pytest_results_queue:
                    self.custom_container_result = self.pytest_results_queue.pop(0)
                elif self.default_pytest_result is not None:
                    self.custom_container_result = self.default_pytest_result
            elif cmd in ("lint", "typecheck"):
                self.custom_container_result = ContainerRunResult(
                    started=True,
                    exit_code=0,
                    stdout="All checks passed.",
                    stderr="",
                    timed_out=False,
                    duration_seconds=0.05,
                )
        return super().handle_request(request)


def _setup_mock_agents_revision(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Sets up deterministic mock responses for the revision scenario:
    - router: TaskType.CODE_GENERATION, requires_planning=True, requires_knowledge=False
    - planner: ExecutionPlan for math_lib fix
    - developer (initial attempt): FilePatch introducing intentional multiplication bug (a * b)
    - revision (attempt 1): generate_revision_patches returns corrected FilePatch (a + b)
    - revise_code_changes: returns DeveloperResult with corrected code
    - qa review: advisory PASS
    """
    monkeypatch.setattr(
        "backend.graph.nodes.route_task",
        lambda msg: RoutingDecision(
            task_type=TaskType.CODE_GENERATION,
            confidence=0.99,
            reasoning="Deterministic test routing: bug fix in math_lib",
            requires_planning=True,
            requires_knowledge=False,
        ),
    )

    monkeypatch.setattr(
        "backend.graph.nodes.create_plan",
        lambda *args, **kwargs: ExecutionPlan(
            goal="Fix addition bug in math_lib.py",
            steps=[
                PlanStep(
                    step_number=1,
                    action="Update add to return a + b",
                    agent="developer",
                    files=["math_lib.py"],
                    symbols=["add"],
                    tests=["tests/test_math.py"],
                )
            ],
            success_criteria="tests/test_math.py passes",
        ),
    )

    class _PatchResponse(BaseModel):
        patches: list[FilePatch]

    def _fake_developer_invoke(llm: Any, schema: Any, prompt: str) -> Any:
        return _PatchResponse(
            patches=[
                FilePatch(
                    file_path="math_lib.py",
                    original_code_snippet="def add(a: int, b: int) -> int:\n    return a - b\n",
                    updated_code_snippet="def add(a: int, b: int) -> int:\n    return a * b  # buggy attempt 1\n",
                    explanation="Initial attempt introducing deliberate multiplication bug",
                )
            ]
        )

    monkeypatch.setattr("backend.graph.nodes.invoke_structured", _fake_developer_invoke)
    monkeypatch.setattr("backend.services.llm.get_llm", lambda *args, **kwargs: object())

    # Revision node mocks
    def _mock_generate_revision_patches(*args: Any, **kwargs: Any) -> list[FilePatch]:
        return [
            FilePatch(
                file_path="math_lib.py",
                original_code_snippet="def add(a: int, b: int) -> int:\n    return a - b\n",
                updated_code_snippet="def add(a: int, b: int) -> int:\n    return a + b  # corrected in revision\n",
                explanation="Revision attempt 1: corrected addition operator",
            )
        ]

    monkeypatch.setattr(
        "backend.agents.revision.generate_revision_patches",
        _mock_generate_revision_patches,
    )

    def _mock_revise_code_changes(*args: Any, **kwargs: Any) -> DeveloperResult:
        return DeveloperResult(
            summary="Corrected addition logic to return a + b.",
            changes=[
                FileChange(
                    file_path="math_lib.py",
                    change_type="MODIFY",
                    content="def add(a: int, b: int) -> int:\n    return a + b  # corrected in revision\n",
                    reason="Fixed operator from * to +",
                )
            ],
            requires_testing=True,
            notes=[],
        )

    monkeypatch.setattr(
        "backend.agents.developer.revise_code_changes",
        _mock_revise_code_changes,
    )

    monkeypatch.setattr(
        "backend.graph.nodes.review_code_changes",
        lambda *args, **kwargs: QAResult(
            status="PASS",
            issues=[],
            test_cases=["tests/test_math.py"],
            summary="Advisory review passed.",
        ),
    )


def _isolate_workspace(monkeypatch: pytest.MonkeyPatch, workspace_path: Path) -> None:
    """
    Locks down workspace path resolution across all nodes and runners to ensure
    all operations are strictly confined to the disposable workspace_path.
    """
    monkeypatch.setattr(
        "backend.vcs.workspace_paths.resolve_workspace_path",
        lambda org, proj: workspace_path,
    )
    monkeypatch.setattr(
        "backend.graph.nodes.resolve_workspace_path",
        lambda org, proj: workspace_path,
    )
    monkeypatch.setattr(
        "backend.graph.runner.resolve_workspace_path",
        lambda org, proj: workspace_path,
    )


# ---------------------------------------------------------------------------
# Tier 1: Deterministic Non-Live Full Graph Orchestration Tests
# ---------------------------------------------------------------------------


class TestTier1GraphDockerIntegration:
    """
    Tier 1 tests: full compiled LangGraph workflow execution with deterministic
    mock LLM agents and in-process mocked Docker worker.
    Runs fast (< 2 seconds) and offline without launching Docker containers or Uvicorn.
    """

    def test_full_workflow_happy_path_mocked(
        self,
        disposable_git_workspace: Path,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        """
        Executes the entire LangGraph workflow happy path from user prompt to Git commit:
        1. create_run: Router -> Planner -> Developer -> QA (Mock Worker PASS) -> Git Prepare -> Policy -> Approval
        2. Graph pauses at approval_node via interrupt(), status becomes WAITING_APPROVAL.
        3. Checkpoint verified in SQLite DB.
        4. resume_run with matching ApprovalDecision and patch_hash.
        5. Graph resumes -> approval_node -> git_commit_node -> END.
        6. Feature branch and commit verified in disposable Git repo with expected contents.
        7. Proves zero host subprocess execution during QA.
        """
        # Configure workspace isolation
        _isolate_workspace(monkeypatch, disposable_git_workspace)
        _setup_mock_agents(monkeypatch)

        # Configure environment for Docker remote backend
        worker_url = "http://127.0.0.1:8001"
        auth_token = "mock-graph-auth-token"
        monkeypatch.setenv("SANDBOX_EXECUTION_BACKEND", "docker")
        monkeypatch.setenv("SANDBOX_WORKER_URL", worker_url)
        monkeypatch.setenv("SANDBOX_WORKER_AUTH_TOKEN", auth_token)
        monkeypatch.setenv("SANDBOX_ALLOWED_COMMANDS", "pytest,python,flake8,mypy,ruff")
        monkeypatch.setenv("DISABLE_LOCAL_SANDBOX_DEV_FALLBACK", "1")

        # Configure worker application configuration
        from sandbox_worker import config as worker_config
        worker_run_root = tmp_path / "worker_scratch"
        worker_run_root.mkdir(parents=True, exist_ok=True)
        monkeypatch.setattr(worker_config, "WORKER_AUTH_TOKEN", auth_token)
        monkeypatch.setattr(worker_config, "RUN_ROOT", str(worker_run_root))

        # Inject in-process MockTransport into SandboxRemoteClient
        manager = MockWorkerTransportManager(token=auth_token)
        mock_transport = httpx.MockTransport(manager.handle_request)
        orig_init = SandboxRemoteClient.__init__

        def patched_init(self_client: Any, *args: Any, **kwargs: Any) -> None:
            if "transport" not in kwargs or kwargs["transport"] is None:
                kwargs["transport"] = mock_transport
            orig_init(self_client, *args, **kwargs)

        monkeypatch.setattr(SandboxRemoteClient, "__init__", patched_init)

        # Initialize AgentRunner with temporary SQLite checkpointer
        checkpoint_db = tmp_path / "checkpoints.db"
        runner = AgentRunner(
            checkpoint_db_path=str(checkpoint_db),
            lock_manager=WorkspaceLockManager(),
        )

        run_id = "test-run-happy-path-tier1"
        org_id = "test-org"
        project_id = "test-project"

        # Scope subprocess.Popen check specifically to sandbox runner execution
        with patch("backend.sandbox.runner.subprocess.Popen", wraps=subprocess.Popen) as spy_sandbox_popen:
            # 1. Start run: executes up to approval interrupt
            initial_response = runner.start_run(
                run_id=run_id,
                user_message="Fix add() in math_lib.py to return a + b instead of a - b",
                project_id=project_id,
                organization_id=org_id,
            )

            # Assert graph paused at human approval gate
            assert initial_response.error_summary is None, f"Run failed with error: {initial_response.error_summary}"
            assert initial_response.status == "WAITING_APPROVAL"
            assert initial_response.current_node == "approval"
            assert initial_response.git_diff is not None

            # Assert QA check succeeded via worker
            assert initial_response.qa_result is not None
            assert initial_response.qa_result.status == "PASS"

            # Assert policy evaluation succeeded
            assert initial_response.policy_result is not None
            assert initial_response.policy_result.decision.value in ("ALLOW", "REVIEW")

            # Extract generated patch_hash and branch name
            staged_hash = initial_response.git_diff.patch_hash
            branch_name = initial_response.git_diff.branch_name
            assert len(staged_hash) == 64
            assert branch_name.startswith("agent/task-")

            # Verify checkpointed state before resume
            saved_values = runner.get_state_values(run_id, organization_id=org_id)
            assert saved_values["run_id"] == run_id
            assert saved_values["plan"] is not None
            assert len(saved_values["generated_patches"]) == 1
            assert saved_values["patch_hash"] == staged_hash

            # 2. Resume run with valid cryptographic approval
            approval = ApprovalDecision(
                approved=True,
                reviewer="senior-engineer",
                patch_hash=staged_hash,
                reviewer_role="OWNER",
                user_id="user-123",
            )
            resumed_response = runner.resume_run(
                run_id=run_id,
                approval_decision=approval,
                organization_id=org_id,
            )

            # Assert run completed successfully
            assert resumed_response.status == "COMPLETED"

            # Assert no host sandbox subprocess was ever invoked for QA or tests.
            # Legitimate Git subprocess operations (git add, git commit, etc.) are allowed,
            # but no sandbox/test execution commands (e.g. pytest) may run on the host.
            for call_args in spy_sandbox_popen.call_args_list:
                cmd = call_args.args[0] if call_args.args else call_args.kwargs.get("args", [])
                assert isinstance(cmd, (list, tuple))
                assert cmd[0] == "git", f"Non-git command executed on host: {cmd}"
                assert not any("pytest" in str(arg) for arg in cmd), f"Host pytest execution detected: {cmd}"

        # 3. Post-execution state verification
        final_values = runner.get_state_values(run_id, organization_id=org_id)
        assert final_values["approval_status"] == "COMMITTED"

        # 4. Git repository verification in disposable workspace
        branches = subprocess.check_output(
            ["git", "branch", "--list"], cwd=disposable_git_workspace, text=True
        )
        assert branch_name in branches

        # Verify committed file content on feature branch
        committed_math_lib = subprocess.check_output(
            ["git", "show", f"{branch_name}:math_lib.py"],
            cwd=disposable_git_workspace,
            text=True,
        )
        assert "return a + b" in committed_math_lib
        assert "return a - b" not in committed_math_lib

        # Verify git commit message
        log_message = subprocess.check_output(
            ["git", "log", "-1", "--pretty=%B", branch_name],
            cwd=disposable_git_workspace,
            text=True,
        )
        assert "agent:" in log_message

        # Clean up runner DB connection
        if runner._conn:
            runner._conn.close()

    def test_full_workflow_revision_recovery_mocked(
        self,
        disposable_git_workspace: Path,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        """
        Executes the entire LangGraph workflow with revision recovery:
        1. Developer initially produces candidate patch with intentional bug (a * b).
        2. Remote QA worker returns test failure (exit code 1, AssertionError).
        3. qa_router routes to revision_node.
        4. revision_node records attempt in revision_history and produces corrected patch (a + b).
        5. revision_node routes to qa_node; QA re-evaluates and worker returns PASS (exit code 0).
        6. qa_router routes to git_prepare -> policy -> approval (interrupt).
        7. State checkpointed in SQLite: revision_count=1, 1 attempt recorded in revision_history.
        8. resume_run with matching ApprovalDecision and patch_hash.
        9. git_commit_node creates feature branch and commits only the corrected patch.
        10. Verifies feature branch contains 'return a + b', and neither 'return a * b' nor 'return a - b'.
        11. Proves zero host subprocess test execution during both QA cycles.
        """
        _isolate_workspace(monkeypatch, disposable_git_workspace)
        _setup_mock_agents_revision(monkeypatch)

        worker_url = "http://127.0.0.1:8001"
        auth_token = "mock-graph-auth-token-rev"
        monkeypatch.setenv("SANDBOX_EXECUTION_BACKEND", "docker")
        monkeypatch.setenv("SANDBOX_WORKER_URL", worker_url)
        monkeypatch.setenv("SANDBOX_WORKER_AUTH_TOKEN", auth_token)
        monkeypatch.setenv("SANDBOX_ALLOWED_COMMANDS", "pytest,python,flake8,mypy,ruff")
        monkeypatch.setenv("DISABLE_LOCAL_SANDBOX_DEV_FALLBACK", "1")

        from sandbox_worker import config as worker_config
        worker_run_root = tmp_path / "worker_scratch"
        worker_run_root.mkdir(parents=True, exist_ok=True)
        monkeypatch.setattr(worker_config, "WORKER_AUTH_TOKEN", auth_token)
        monkeypatch.setattr(worker_config, "RUN_ROOT", str(worker_run_root))

        # Setup sequence of pytest results: attempt 1 fails, attempt 2 passes
        pytest_results = [
            ContainerRunResult(
                started=True,
                exit_code=1,
                stdout="FAILED tests/test_math.py::test_add - AssertionError: assert 6 == 5\n=== 1 failed in 0.05s ===",
                stderr="",
                timed_out=False,
                duration_seconds=0.1,
            ),
            ContainerRunResult(
                started=True,
                exit_code=0,
                stdout="=== 1 passed in 0.05s ===",
                stderr="",
                timed_out=False,
                duration_seconds=0.1,
            ),
        ]
        manager = SequenceWorkerTransportManager(token=auth_token, pytest_results=pytest_results)
        mock_transport = httpx.MockTransport(manager.handle_request)
        orig_init = SandboxRemoteClient.__init__

        def patched_init(self_client: Any, *args: Any, **kwargs: Any) -> None:
            if "transport" not in kwargs or kwargs["transport"] is None:
                kwargs["transport"] = mock_transport
            orig_init(self_client, *args, **kwargs)

        monkeypatch.setattr(SandboxRemoteClient, "__init__", patched_init)

        checkpoint_db = tmp_path / "checkpoints.db"
        runner = AgentRunner(
            checkpoint_db_path=str(checkpoint_db),
            lock_manager=WorkspaceLockManager(),
        )

        run_id = "test-run-revision-recovery-tier1"
        org_id = "test-org"
        project_id = "test-project"

        with patch("backend.sandbox.runner.subprocess.Popen", wraps=subprocess.Popen) as spy_sandbox_popen:
            # 1. Start run: developer -> QA fail -> revision -> QA pass -> git_prepare -> policy -> approval interrupt
            initial_response = runner.start_run(
                run_id=run_id,
                user_message="Fix add() in math_lib.py to return a + b instead of a - b",
                project_id=project_id,
                organization_id=org_id,
            )

            assert initial_response.error_summary is None, f"Run failed with error: {initial_response.error_summary}"
            assert initial_response.status == "WAITING_APPROVAL"
            assert initial_response.current_node == "approval"
            assert initial_response.git_diff is not None

            # Assert QA check succeeded after revision
            assert initial_response.qa_result is not None
            assert initial_response.qa_result.status == "PASS"

            # Assert policy evaluation succeeded
            assert initial_response.policy_result is not None
            assert initial_response.policy_result.decision.value in ("ALLOW", "REVIEW")

            staged_hash = initial_response.git_diff.patch_hash
            branch_name = initial_response.git_diff.branch_name
            assert len(staged_hash) == 64
            assert branch_name.startswith("agent/task-")

            # Verify checkpointed state: revision count and history accurately preserved
            saved_values = runner.get_state_values(run_id, organization_id=org_id)
            assert saved_values["run_id"] == run_id
            assert saved_values["plan"] is not None
            assert saved_values["revision_count"] == 1
            assert saved_values["revision_history"] is not None
            assert len(saved_values["revision_history"].attempts) == 1

            attempt = saved_values["revision_history"].attempts[0]
            assert attempt.attempt_number == 1
            assert attempt.applied_patch is not None
            assert attempt.diagnosis is not None

            assert len(saved_values["generated_patches"]) == 1
            assert saved_values["patch_hash"] == staged_hash

            # 2. Resume run with valid cryptographic approval
            approval = ApprovalDecision(
                approved=True,
                reviewer="qa-lead",
                patch_hash=staged_hash,
                reviewer_role="OWNER",
                user_id="user-rev-456",
            )
            resumed_response = runner.resume_run(
                run_id=run_id,
                approval_decision=approval,
                organization_id=org_id,
            )

            assert resumed_response.status == "COMPLETED"

            # Assert no host sandbox subprocess was ever invoked for QA or tests
            for call_args in spy_sandbox_popen.call_args_list:
                cmd = call_args.args[0] if call_args.args else call_args.kwargs.get("args", [])
                assert isinstance(cmd, (list, tuple))
                assert cmd[0] == "git", f"Non-git command executed on host: {cmd}"
                assert not any("pytest" in str(arg) for arg in cmd), f"Host pytest execution detected: {cmd}"

        # 3. Post-execution state verification
        final_values = runner.get_state_values(run_id, organization_id=org_id)
        assert final_values["approval_status"] == "COMMITTED"
        assert final_values["revision_count"] == 1

        # 4. Git repository verification in disposable workspace
        branches = subprocess.check_output(
            ["git", "branch", "--list"], cwd=disposable_git_workspace, text=True
        )
        assert branch_name in branches

        committed_math_lib = subprocess.check_output(
            ["git", "show", f"{branch_name}:math_lib.py"],
            cwd=disposable_git_workspace,
            text=True,
        )
        assert "return a + b" in committed_math_lib
        assert "return a * b" not in committed_math_lib
        assert "return a - b" not in committed_math_lib

        log_message = subprocess.check_output(
            ["git", "log", "-1", "--pretty=%B", branch_name],
            cwd=disposable_git_workspace,
            text=True,
        )
        assert "agent:" in log_message

        if runner._conn:
            runner._conn.close()

    def test_full_workflow_rejection_mocked(
        self,
        disposable_git_workspace: Path,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        """
        Executes full workflow up to human approval, then simulates reviewer rejection:
        1. create_run: Router -> Planner -> Developer -> QA (Pass) -> Git Prepare -> Policy -> Approval (WAITING_APPROVAL).
        2. resume_run with ApprovalDecision(approved=False, rejection_reason="Architecture violation").
        3. route_after_approval routes to cleanup_node.
        4. cleanup_node cleans up branch and discards uncommitted workspace edits.
        5. Assert run status is COMPLETED with approval_status indicating rejection.
        6. Assert no feature branch remains in the repository.
        7. Assert baseline main branch has no agent commits and baseline math_lib.py is preserved.
        8. Proves zero host pytest execution during QA.
        """
        _isolate_workspace(monkeypatch, disposable_git_workspace)
        _setup_mock_agents(monkeypatch)

        worker_url = "http://127.0.0.1:8001"
        auth_token = "mock-graph-auth-token-rej"
        monkeypatch.setenv("SANDBOX_EXECUTION_BACKEND", "docker")
        monkeypatch.setenv("SANDBOX_WORKER_URL", worker_url)
        monkeypatch.setenv("SANDBOX_WORKER_AUTH_TOKEN", auth_token)
        monkeypatch.setenv("SANDBOX_ALLOWED_COMMANDS", "pytest,python,flake8,mypy,ruff")
        monkeypatch.setenv("DISABLE_LOCAL_SANDBOX_DEV_FALLBACK", "1")

        from sandbox_worker import config as worker_config
        worker_run_root = tmp_path / "worker_scratch"
        worker_run_root.mkdir(parents=True, exist_ok=True)
        monkeypatch.setattr(worker_config, "WORKER_AUTH_TOKEN", auth_token)
        monkeypatch.setattr(worker_config, "RUN_ROOT", str(worker_run_root))

        manager = MockWorkerTransportManager(token=auth_token)
        mock_transport = httpx.MockTransport(manager.handle_request)
        orig_init = SandboxRemoteClient.__init__

        def patched_init(self_client: Any, *args: Any, **kwargs: Any) -> None:
            if "transport" not in kwargs or kwargs["transport"] is None:
                kwargs["transport"] = mock_transport
            orig_init(self_client, *args, **kwargs)

        monkeypatch.setattr(SandboxRemoteClient, "__init__", patched_init)

        checkpoint_db = tmp_path / "checkpoints.db"
        runner = AgentRunner(
            checkpoint_db_path=str(checkpoint_db),
            lock_manager=WorkspaceLockManager(),
        )

        run_id = "test-run-rejection-tier1"
        org_id = "test-org"
        project_id = "test-project"

        with patch("backend.sandbox.runner.subprocess.Popen", wraps=subprocess.Popen) as spy_sandbox_popen:
            # 1. Start run up to approval interrupt
            initial_response = runner.start_run(
                run_id=run_id,
                user_message="Fix add() in math_lib.py to return a + b instead of a - b",
                project_id=project_id,
                organization_id=org_id,
            )

            assert initial_response.error_summary is None, f"Run failed with error: {initial_response.error_summary}"
            assert initial_response.status == "WAITING_APPROVAL"
            assert initial_response.current_node == "approval"
            assert initial_response.git_diff is not None

            staged_hash = initial_response.git_diff.patch_hash
            branch_name = initial_response.git_diff.branch_name

            # 2. Resume run with explicit human rejection
            rejection_decision = ApprovalDecision(
                approved=False,
                reviewer="principal-architect",
                rejection_reason="Architecture violation",
                patch_hash=staged_hash,
                reviewer_role="OWNER",
                user_id="user-arch-1",
            )
            resumed_response = runner.resume_run(
                run_id=run_id,
                approval_decision=rejection_decision,
                organization_id=org_id,
            )

            # Assert run completed the graph cleanly
            assert resumed_response.status == "COMPLETED"

            # Assert no host sandbox subprocess was ever invoked for QA or tests
            for call_args in spy_sandbox_popen.call_args_list:
                cmd = call_args.args[0] if call_args.args else call_args.kwargs.get("args", [])
                assert isinstance(cmd, (list, tuple))
                assert cmd[0] == "git", f"Non-git command executed on host: {cmd}"
                assert not any("pytest" in str(arg) for arg in cmd), f"Host pytest execution detected: {cmd}"

        # 3. Checkpointed state verification
        final_values = runner.get_state_values(run_id, organization_id=org_id)
        assert final_values["approval"].approved is False
        assert final_values["approval"].rejection_reason == "Architecture violation"
        assert "REJECTED_AND_CLEANED" in final_values["approval_status"]
        assert "Architecture violation" in final_values["approval_status"]

        # 4. Git repository verification: workspace and history remain clean
        branches = subprocess.check_output(
            ["git", "branch", "--list"], cwd=disposable_git_workspace, text=True
        )
        assert branch_name not in branches

        # Working tree must be completely clean (no unstaged edits)
        status_porcelain = subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=disposable_git_workspace, text=True
        )
        assert status_porcelain.strip() == "", f"Working tree is not clean: {status_porcelain}"

        # Only baseline commit exists on main
        log_message = subprocess.check_output(
            ["git", "log", "-1", "--pretty=%B", "main"],
            cwd=disposable_git_workspace,
            text=True,
        )
        assert "Initial baseline commit with buggy add()" in log_message
        assert "agent:" not in log_message

        # Baseline file remains untouched on disk
        math_lib_content = (disposable_git_workspace / "math_lib.py").read_text(encoding="utf-8")
        assert "return a - b" in math_lib_content
        assert "return a + b" not in math_lib_content

        if runner._conn:
            runner._conn.close()

    def test_full_workflow_hash_tampering_mocked(
        self,
        disposable_git_workspace: Path,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        """
        Executes full workflow up to approval gate, then resumes with a tampered patch hash:
        1. create_run halts at approval interrupt with valid staged_hash.
        2. resume_run with ApprovalDecision carrying an altered/mismatched patch_hash.
        3. approval_node detects cryptographic mismatch, fail-closed into rejection.
        4. route_after_approval routes to cleanup_node instead of git_commit_node.
        5. Verify no agent commit is created and feature branch is cleaned up.
        6. Verify checkpoint records rejection reason containing PATCH_HASH_MISMATCH.
        7. Proves zero host pytest execution.
        """
        _isolate_workspace(monkeypatch, disposable_git_workspace)
        _setup_mock_agents(monkeypatch)

        worker_url = "http://127.0.0.1:8001"
        auth_token = "mock-graph-auth-token-tamper"
        monkeypatch.setenv("SANDBOX_EXECUTION_BACKEND", "docker")
        monkeypatch.setenv("SANDBOX_WORKER_URL", worker_url)
        monkeypatch.setenv("SANDBOX_WORKER_AUTH_TOKEN", auth_token)
        monkeypatch.setenv("SANDBOX_ALLOWED_COMMANDS", "pytest,python,flake8,mypy,ruff")
        monkeypatch.setenv("DISABLE_LOCAL_SANDBOX_DEV_FALLBACK", "1")

        from sandbox_worker import config as worker_config
        worker_run_root = tmp_path / "worker_scratch"
        worker_run_root.mkdir(parents=True, exist_ok=True)
        monkeypatch.setattr(worker_config, "WORKER_AUTH_TOKEN", auth_token)
        monkeypatch.setattr(worker_config, "RUN_ROOT", str(worker_run_root))

        manager = MockWorkerTransportManager(token=auth_token)
        mock_transport = httpx.MockTransport(manager.handle_request)
        orig_init = SandboxRemoteClient.__init__

        def patched_init(self_client: Any, *args: Any, **kwargs: Any) -> None:
            if "transport" not in kwargs or kwargs["transport"] is None:
                kwargs["transport"] = mock_transport
            orig_init(self_client, *args, **kwargs)

        monkeypatch.setattr(SandboxRemoteClient, "__init__", patched_init)

        checkpoint_db = tmp_path / "checkpoints.db"
        runner = AgentRunner(
            checkpoint_db_path=str(checkpoint_db),
            lock_manager=WorkspaceLockManager(),
        )

        run_id = "test-run-tampering-tier1"
        org_id = "test-org"
        project_id = "test-project"

        with patch("backend.sandbox.runner.subprocess.Popen", wraps=subprocess.Popen) as spy_sandbox_popen:
            # 1. Start run up to approval interrupt
            initial_response = runner.start_run(
                run_id=run_id,
                user_message="Fix add() in math_lib.py to return a + b instead of a - b",
                project_id=project_id,
                organization_id=org_id,
            )

            assert initial_response.error_summary is None
            assert initial_response.status == "WAITING_APPROVAL"
            assert initial_response.git_diff is not None

            staged_hash = initial_response.git_diff.patch_hash
            branch_name = initial_response.git_diff.branch_name

            # 2. Resume run with a tampered SHA-256 hash (all zeros)
            tampered_hash = "0000000000000000000000000000000000000000000000000000000000000000"
            assert tampered_hash != staged_hash

            tampered_approval = ApprovalDecision(
                approved=True,
                reviewer="adversary",
                patch_hash=tampered_hash,
                reviewer_role="OWNER",
                user_id="user-tamper-1",
            )
            resumed_response = runner.resume_run(
                run_id=run_id,
                approval_decision=tampered_approval,
                organization_id=org_id,
            )

            # Assert run completed through cleanup
            assert resumed_response.status == "COMPLETED"

            # Assert no host sandbox subprocess was ever invoked for QA or tests
            for call_args in spy_sandbox_popen.call_args_list:
                cmd = call_args.args[0] if call_args.args else call_args.kwargs.get("args", [])
                assert isinstance(cmd, (list, tuple))
                assert cmd[0] == "git", f"Non-git command executed on host: {cmd}"
                assert not any("pytest" in str(arg) for arg in cmd), f"Host pytest execution detected: {cmd}"

        # 3. Checkpointed state verification: failed closed due to hash tampering
        final_values = runner.get_state_values(run_id, organization_id=org_id)
        assert final_values["approval"].approved is False
        assert "PATCH_HASH_MISMATCH" in final_values["approval"].rejection_reason
        assert "REJECTED_AND_CLEANED" in final_values["approval_status"]
        assert "PATCH_HASH_MISMATCH" in final_values["approval_status"]

        # 4. Git repository verification: branch deleted, no commit created
        branches = subprocess.check_output(
            ["git", "branch", "--list"], cwd=disposable_git_workspace, text=True
        )
        assert branch_name not in branches

        status_porcelain = subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=disposable_git_workspace, text=True
        )
        assert status_porcelain.strip() == ""

        log_message = subprocess.check_output(
            ["git", "log", "-1", "--pretty=%B", "main"],
            cwd=disposable_git_workspace,
            text=True,
        )
        assert "Initial baseline commit with buggy add()" in log_message
        assert "agent:" not in log_message

        math_lib_content = (disposable_git_workspace / "math_lib.py").read_text(encoding="utf-8")
        assert "return a - b" in math_lib_content
        assert "return a + b" not in math_lib_content

        if runner._conn:
            runner._conn.close()

    def test_full_workflow_revision_exhaustion_mocked(
        self,
        disposable_git_workspace: Path,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        """
        Executes full workflow where all candidate patches continuously fail QA:
        1. Developer generates initial candidate; QA fails.
        2. qa_router loops to revision_node (revision 1); QA fails again.
        3. qa_router loops to revision_node (revision 2); QA fails again.
        4. qa_router loops to revision_node (revision 3); QA fails again.
        5. qa_router circuit breaker fires at MAX_REVISIONS (3) -> max_retries -> END.
        6. Workflow terminates without reaching git_prepare, policy, or approval.
        7. Assert final run status is FAILED and current_node is None.
        8. Assert checkpoint records revision_count == 3 and 3 attempts in revision_history.
        9. Assert git repository was never mutated.
        10. Proves zero host pytest execution across all QA cycles.
        """
        _isolate_workspace(monkeypatch, disposable_git_workspace)
        _setup_mock_agents_revision(monkeypatch)

        worker_url = "http://127.0.0.1:8001"
        auth_token = "mock-graph-auth-token-exhaust"
        monkeypatch.setenv("SANDBOX_EXECUTION_BACKEND", "docker")
        monkeypatch.setenv("SANDBOX_WORKER_URL", worker_url)
        monkeypatch.setenv("SANDBOX_WORKER_AUTH_TOKEN", auth_token)
        monkeypatch.setenv("SANDBOX_ALLOWED_COMMANDS", "pytest,python,flake8,mypy,ruff")
        monkeypatch.setenv("DISABLE_LOCAL_SANDBOX_DEV_FALLBACK", "1")

        from sandbox_worker import config as worker_config
        worker_run_root = tmp_path / "worker_scratch"
        worker_run_root.mkdir(parents=True, exist_ok=True)
        monkeypatch.setattr(worker_config, "WORKER_AUTH_TOKEN", auth_token)
        monkeypatch.setattr(worker_config, "RUN_ROOT", str(worker_run_root))

        # Every pytest execution fails with AssertionError
        persistent_failure = ContainerRunResult(
            started=True,
            exit_code=1,
            stdout="FAILED tests/test_math.py::test_add - AssertionError: assert False\n=== 1 failed in 0.05s ===",
            stderr="",
            timed_out=False,
            duration_seconds=0.1,
        )
        manager = SequenceWorkerTransportManager(
            token=auth_token,
            default_pytest_result=persistent_failure,
        )
        mock_transport = httpx.MockTransport(manager.handle_request)
        orig_init = SandboxRemoteClient.__init__

        def patched_init(self_client: Any, *args: Any, **kwargs: Any) -> None:
            if "transport" not in kwargs or kwargs["transport"] is None:
                kwargs["transport"] = mock_transport
            orig_init(self_client, *args, **kwargs)

        monkeypatch.setattr(SandboxRemoteClient, "__init__", patched_init)

        checkpoint_db = tmp_path / "checkpoints.db"
        runner = AgentRunner(
            checkpoint_db_path=str(checkpoint_db),
            lock_manager=WorkspaceLockManager(),
        )

        run_id = "test-run-exhaustion-tier1"
        org_id = "test-org"
        project_id = "test-project"

        with patch("backend.sandbox.runner.subprocess.Popen", wraps=subprocess.Popen) as spy_sandbox_popen:
            # Start run: executes initial attempt + 3 revisions, then terminates at END via max_retries
            initial_response = runner.start_run(
                run_id=run_id,
                user_message="Fix add() in math_lib.py to return a + b instead of a - b",
                project_id=project_id,
                organization_id=org_id,
            )

            # Assert run terminated with FAILED status and did NOT reach approval
            assert initial_response.status == "FAILED"
            assert initial_response.current_node is None
            assert initial_response.git_diff is None
            assert initial_response.qa_result is not None
            assert initial_response.qa_result.status == "FAIL"

            # Assert no host sandbox subprocess was ever invoked for QA or tests
            for call_args in spy_sandbox_popen.call_args_list:
                cmd = call_args.args[0] if call_args.args else call_args.kwargs.get("args", [])
                assert isinstance(cmd, (list, tuple))
                assert cmd[0] == "git", f"Non-git command executed on host: {cmd}"
                assert not any("pytest" in str(arg) for arg in cmd), f"Host pytest execution detected: {cmd}"

        # Verify checkpointed state: revision_count == 3 and 3 revision attempts recorded
        saved_values = runner.get_state_values(run_id, organization_id=org_id)
        assert saved_values["run_id"] == run_id
        assert saved_values["plan"] is not None
        assert saved_values["revision_count"] == 3
        assert saved_values["revision_history"] is not None
        assert len(saved_values["revision_history"].attempts) == 3

        attempt_numbers = [a.attempt_number for a in saved_values["revision_history"].attempts]
        assert attempt_numbers == [1, 2, 3]

        for attempt in saved_values["revision_history"].attempts:
            assert attempt.applied_patch is not None
            assert attempt.diagnosis is not None

        # Verify git_prepare and approval were never executed
        assert saved_values.get("git_diff") is None
        assert saved_values.get("approval") is None
        assert saved_values.get("approval_status") is None

        # Verify Git repository remains completely unmodified
        branches = subprocess.check_output(
            ["git", "branch", "--list"], cwd=disposable_git_workspace, text=True
        )
        assert "agent/task-" not in branches

        status_porcelain = subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=disposable_git_workspace, text=True
        )
        assert status_porcelain.strip() == ""

        log_message = subprocess.check_output(
            ["git", "log", "-1", "--pretty=%B", "main"],
            cwd=disposable_git_workspace,
            text=True,
        )
        assert "Initial baseline commit with buggy add()" in log_message
        assert "agent:" not in log_message

        math_lib_content = (disposable_git_workspace / "math_lib.py").read_text(encoding="utf-8")
        assert "return a - b" in math_lib_content
        assert "return a + b" not in math_lib_content

        if runner._conn:
            runner._conn.close()


# ---------------------------------------------------------------------------
# Tier 2: Live Docker Full-Graph Integration Tests (Strictly Opt-In)
# ---------------------------------------------------------------------------


@pytest.mark.docker_integration
@pytest.mark.skipif(
    not _tier2_docker_enabled(),
    reason="Tier 2 live Docker graph integration requires RUN_DOCKER_INTEGRATION_TESTS=1 and Docker daemon",
)
class TestTier2GraphDockerIntegration:
    """
    Tier 2 tests: executes the entire LangGraph workflow end-to-end against a real
    loopback sandbox_worker service and real Docker containers using sandbox-worker-exec:latest.
    Strictly opt-in: never runs unless approved and enabled.
    """

    def test_full_workflow_happy_path_live_docker(
        self,
        disposable_git_workspace: Path,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        """
        End-to-end live test:
        1. Compiles real LangGraph workflow with SQLite checkpointer.
        2. Spawns real loopback sandbox_worker on 127.0.0.1.
        3. Generates candidate patch via deterministic mock agent.
        4. Executes QualityPipeline.run_all() inside real Docker container (sandbox-worker-exec:latest).
        5. Docker container runs pytest tests/test_math.py -> PASS (exit code 0).
        6. Policy evaluated -> graph pauses at WAITING_APPROVAL.
        7. Resumed with cryptographic ApprovalDecision -> git_commit_node creates feature branch and commits.
        8. Proves zero host fallback during QA.
        """
        _isolate_workspace(monkeypatch, disposable_git_workspace)
        _setup_mock_agents(monkeypatch)

        checkpoint_db = tmp_path / "checkpoints.db"
        runner = AgentRunner(
            checkpoint_db_path=str(checkpoint_db),
            lock_manager=WorkspaceLockManager(),
        )

        run_id = "test-run-happy-path-tier2-live"
        org_id = "test-org"
        project_id = "test-project"

        try:
            with live_loopback_worker(tmp_path) as (worker_url, auth_token):
                monkeypatch.setenv("SANDBOX_EXECUTION_BACKEND", "docker")
                monkeypatch.setenv("SANDBOX_WORKER_URL", worker_url)
                monkeypatch.setenv("SANDBOX_WORKER_AUTH_TOKEN", auth_token)
                monkeypatch.setenv("SANDBOX_ALLOWED_COMMANDS", "pytest,python,flake8,mypy,ruff")
                monkeypatch.setenv("DISABLE_LOCAL_SANDBOX_DEV_FALLBACK", "1")

                with patch("backend.sandbox.runner.subprocess.Popen", wraps=subprocess.Popen) as spy_sandbox_popen:
                    # 1. Execute up to approval gate
                    initial_response = runner.start_run(
                        run_id=run_id,
                        user_message="Fix add() in math_lib.py to return a + b instead of a - b",
                        project_id=project_id,
                        organization_id=org_id,
                    )

                    assert initial_response.status == "WAITING_APPROVAL"
                    assert initial_response.current_node == "approval"
                    assert initial_response.git_diff is not None

                    # Verify real container QA result
                    assert initial_response.qa_result is not None
                    assert initial_response.qa_result.status == "PASS"

                    # Verify policy result
                    assert initial_response.policy_result is not None
                    assert initial_response.policy_result.decision.value in ("ALLOW", "REVIEW")

                    staged_hash = initial_response.git_diff.patch_hash
                    branch_name = initial_response.git_diff.branch_name
                    assert len(staged_hash) == 64

                    # 2. Resume run
                    approval = ApprovalDecision(
                        approved=True,
                        reviewer="lead-architect",
                        patch_hash=staged_hash,
                        reviewer_role="OWNER",
                        user_id="user-live-1",
                    )
                    resumed_response = runner.resume_run(
                        run_id=run_id,
                        approval_decision=approval,
                        organization_id=org_id,
                    )

                    assert resumed_response.status == "COMPLETED"
                    for call_args in spy_sandbox_popen.call_args_list:
                        cmd = call_args.args[0] if call_args.args else call_args.kwargs.get("args", [])
                        assert isinstance(cmd, (list, tuple))
                        assert cmd[0] in ("git", "docker"), f"Unexpected host command executed: {cmd}"
                        if cmd[0] != "docker":
                            assert not any("pytest" in str(arg) for arg in cmd), f"Host pytest execution detected outside docker: {cmd}"

            # 3. Post-execution repository assertions
            final_values = runner.get_state_values(run_id, organization_id=org_id)
            assert final_values["approval_status"] == "COMMITTED"

            committed_math_lib = subprocess.check_output(
                ["git", "show", f"{branch_name}:math_lib.py"],
                cwd=disposable_git_workspace,
                text=True,
            )
            assert "return a + b" in committed_math_lib
            assert "return a - b" not in committed_math_lib

            log_message = subprocess.check_output(
                ["git", "log", "-1", "--pretty=%B", branch_name],
                cwd=disposable_git_workspace,
                text=True,
            )
            assert "agent:" in log_message

        finally:
            if runner._conn:
                runner._conn.close()

    def test_full_workflow_revision_recovery_live_docker(
        self,
        disposable_git_workspace: Path,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        """
        End-to-end live Docker revision recovery test:
        1. Compiles real LangGraph workflow with SQLite checkpointer.
        2. Spawns real loopback sandbox_worker on 127.0.0.1.
        3. Initial candidate introduces intentional multiplication bug (a * b).
        4. Real Docker QA executes pytest inside container -> FAILS (exit code 1).
        5. Graph routes to revision node, revision_count becomes 1, attempt recorded.
        6. Revision generates corrected patch (a + b).
        7. Real Docker QA re-executes pytest inside container -> PASSES (exit code 0).
        8. Graph routes to git_prepare -> policy -> pauses at WAITING_APPROVAL.
        9. Checkpointed state verified: revision_count=1, 1 revision attempt.
        10. Resumed with cryptographic ApprovalDecision -> local commit on feature branch.
        11. Verified: committed file contains 'return a + b', neither 'return a * b' nor 'return a - b'.
        12. Proves zero host subprocess fallback during both container QA runs.
        """
        _isolate_workspace(monkeypatch, disposable_git_workspace)
        _setup_mock_agents_revision(monkeypatch)

        checkpoint_db = tmp_path / "checkpoints.db"
        runner = AgentRunner(
            checkpoint_db_path=str(checkpoint_db),
            lock_manager=WorkspaceLockManager(),
        )

        run_id = "test-run-revision-recovery-tier2-live"
        org_id = "test-org"
        project_id = "test-project"

        try:
            with live_loopback_worker(tmp_path) as (worker_url, auth_token):
                monkeypatch.setenv("SANDBOX_EXECUTION_BACKEND", "docker")
                monkeypatch.setenv("SANDBOX_WORKER_URL", worker_url)
                monkeypatch.setenv("SANDBOX_WORKER_AUTH_TOKEN", auth_token)
                monkeypatch.setenv("SANDBOX_ALLOWED_COMMANDS", "pytest,python,flake8,mypy,ruff")
                monkeypatch.setenv("DISABLE_LOCAL_SANDBOX_DEV_FALLBACK", "1")

                with patch("backend.sandbox.runner.subprocess.Popen", wraps=subprocess.Popen) as spy_sandbox_popen:
                    # 1. Execute up to approval gate (through developer -> QA fail -> revision -> QA pass -> git_prepare -> policy)
                    initial_response = runner.start_run(
                        run_id=run_id,
                        user_message="Fix add() in math_lib.py to return a + b instead of a - b",
                        project_id=project_id,
                        organization_id=org_id,
                    )

                    assert initial_response.error_summary is None, f"Run failed with error: {initial_response.error_summary}"
                    assert initial_response.status == "WAITING_APPROVAL"
                    assert initial_response.current_node == "approval"
                    assert initial_response.git_diff is not None

                    # Verify real container QA result after revision is PASS
                    assert initial_response.qa_result is not None
                    assert initial_response.qa_result.status == "PASS"

                    # Verify policy result
                    assert initial_response.policy_result is not None
                    assert initial_response.policy_result.decision.value in ("ALLOW", "REVIEW")

                    staged_hash = initial_response.git_diff.patch_hash
                    branch_name = initial_response.git_diff.branch_name
                    assert len(staged_hash) == 64
                    assert branch_name.startswith("agent/task-")

                    # Verify checkpointed state: revision occurred and recorded
                    saved_values = runner.get_state_values(run_id, organization_id=org_id)
                    assert saved_values["run_id"] == run_id
                    assert saved_values["plan"] is not None
                    assert saved_values["revision_count"] == 1
                    assert saved_values["revision_history"] is not None
                    assert len(saved_values["revision_history"].attempts) == 1

                    attempt = saved_values["revision_history"].attempts[0]
                    assert attempt.attempt_number == 1
                    assert attempt.applied_patch is not None
                    assert attempt.diagnosis is not None

                    assert len(saved_values["generated_patches"]) == 1
                    assert saved_values["patch_hash"] == staged_hash

                    # 2. Resume run with valid cryptographic approval
                    approval = ApprovalDecision(
                        approved=True,
                        reviewer="lead-architect",
                        patch_hash=staged_hash,
                        reviewer_role="OWNER",
                        user_id="user-live-revision-1",
                    )
                    resumed_response = runner.resume_run(
                        run_id=run_id,
                        approval_decision=approval,
                        organization_id=org_id,
                    )

                    assert resumed_response.status == "COMPLETED"

                    # Assert no host sandbox subprocess was ever invoked for QA or tests
                    for call_args in spy_sandbox_popen.call_args_list:
                        cmd = call_args.args[0] if call_args.args else call_args.kwargs.get("args", [])
                        assert isinstance(cmd, (list, tuple))
                        assert cmd[0] in ("git", "docker"), f"Unexpected host command executed: {cmd}"
                        if cmd[0] != "docker":
                            assert not any("pytest" in str(arg) for arg in cmd), f"Host pytest execution detected outside docker: {cmd}"

            # 3. Post-execution repository assertions
            final_values = runner.get_state_values(run_id, organization_id=org_id)
            assert final_values["approval_status"] == "COMMITTED"
            assert final_values["revision_count"] == 1

            # Verify committed content on feature branch
            committed_math_lib = subprocess.check_output(
                ["git", "show", f"{branch_name}:math_lib.py"],
                cwd=disposable_git_workspace,
                text=True,
            )
            assert "return a + b" in committed_math_lib
            assert "return a * b" not in committed_math_lib
            assert "return a - b" not in committed_math_lib

            log_message = subprocess.check_output(
                ["git", "log", "-1", "--pretty=%B", branch_name],
                cwd=disposable_git_workspace,
                text=True,
            )
            assert "agent:" in log_message

        finally:
            if runner._conn:
                runner._conn.close()
