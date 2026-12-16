"""
Regression tests for QA candidate-patch materialization into isolated sandbox
and workspace immutability during graph execution.

Covers:
1. Candidate patches materialized in sandbox and tested by pytest.
2. Fail-closed behavior on invalid/unmatched patches with execution skipped.
3. Revision cycles testing only the latest revised candidate set in fresh sandbox.
4. Context-aware classification of pytest exit code 5 (FAIL when test files exist/introduced vs. SKIPPED when test-less).
5. Workspace immutability: persistent workspace remains clean on main before git_prepare_node.
"""

import os
import subprocess
from pathlib import Path

import pytest

from backend.developer.models import FilePatch
from backend.graph.nodes import developer_node, qa_node
from backend.graph.state import AgentState
from backend.qa.judge import StructuredQAJudge
from backend.qa.pipeline import QualityPipeline
from backend.schemas.planning import ExecutionPlan
from backend.schemas.qa import FailureCategory, QualityCheck, QualityCheckStatus


@pytest.fixture
def clean_git_repo(tmp_path):
    """Creates a real git repo in tmp_path with a main branch and initial commit."""
    repo_dir = tmp_path / "repo"
    repo_dir.mkdir(parents=True)
    subprocess.run(["git", "init"], cwd=str(repo_dir), capture_output=True, text=True, check=True)
    subprocess.run(["git", "config", "user.email", "test@antigravity.dev"], cwd=str(repo_dir), capture_output=True, text=True, check=True)
    subprocess.run(["git", "config", "user.name", "Test Runner"], cwd=str(repo_dir), capture_output=True, text=True, check=True)
    (repo_dir / "README.md").write_text("# Test Repo\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=str(repo_dir), capture_output=True, text=True, check=True)
    subprocess.run(["git", "commit", "-m", "initial commit"], cwd=str(repo_dir), capture_output=True, text=True, check=True)
    subprocess.run(["git", "branch", "-M", "main"], cwd=str(repo_dir), capture_output=True, text=True)
    return repo_dir


# ---------------------------------------------------------------------------
# Test 1: Successful Patch Materialization in Sandbox
# ---------------------------------------------------------------------------
def test_qa_pipeline_materializes_patches_in_sandbox_and_runs_pytest(clean_git_repo):
    """
    Candidate patches (calc.py update + test_calc.py addition) must be materialized
    into the ephemeral sandbox where pytest runs against them and passes, while the
    persistent repo_path remains byte-for-byte unchanged.
    """
    calc_path = clean_git_repo / "calc.py"
    initial_calc = "def add(a: int, b: int) -> int:\n    return 0\n"
    calc_path.write_text(initial_calc, encoding="utf-8")
    subprocess.run(["git", "add", "calc.py"], cwd=str(clean_git_repo), check=True)
    subprocess.run(["git", "commit", "-m", "add buggy calc"], cwd=str(clean_git_repo), check=True)

    patches = [
        FilePatch(
            file_path="calc.py",
            original_code_snippet="    return 0\n",
            updated_code_snippet="    return a + b\n",
            explanation="Fix addition implementation",
        ),
        FilePatch(
            file_path="test_calc.py",
            original_code_snippet="",
            updated_code_snippet="from calc import add\n\ndef test_add():\n    assert add(2, 3) == 5\n",
            explanation="Add test suite for calc",
        ),
    ]

    checks, test_result = QualityPipeline.run_all(str(clean_git_repo), patches)

    by_name = {c.name: c for c in checks}
    assert by_name["ast"].status == QualityCheckStatus.PASS.value
    assert by_name["pytest"].status == QualityCheckStatus.PASS.value
    assert test_result is not None
    assert test_result.passed_count == 1
    assert test_result.failed_count == 0

    # Verify persistent repo_path is untouched
    assert calc_path.read_text(encoding="utf-8") == initial_calc
    assert not (clean_git_repo / "test_calc.py").exists()


# ---------------------------------------------------------------------------
# Test 2: Fail-Closed on Invalid or Malformed Patch
# ---------------------------------------------------------------------------
def test_qa_pipeline_fails_closed_on_anchor_mismatch_and_skips_downstream(clean_git_repo):
    """
    An invalid candidate patch (anchor mismatch) must immediately fail the AST/pre-flight
    check with FailureCategory.PATCH_APPLICATION_FAILURE and abort execution, marking
    pytest, lint, and typecheck as SKIPPED.
    """
    app_path = clean_git_repo / "app.py"
    app_path.write_text("x = 1\n", encoding="utf-8")
    subprocess.run(["git", "add", "app.py"], cwd=str(clean_git_repo), check=True)
    subprocess.run(["git", "commit", "-m", "add app.py"], cwd=str(clean_git_repo), check=True)

    bad_patch = FilePatch(
        file_path="app.py",
        original_code_snippet="NON_EXISTENT_ANCHOR_SNIPPET\n",
        updated_code_snippet="x = 2\n",
        explanation="Broken anchor patch",
    )

    checks, test_result = QualityPipeline.run_all(str(clean_git_repo), [bad_patch])

    by_name = {c.name: c for c in checks}
    assert by_name["ast"].status == QualityCheckStatus.FAIL.value
    assert by_name["ast"].category == FailureCategory.PATCH_APPLICATION_FAILURE.value
    assert by_name["pytest"].status == QualityCheckStatus.SKIPPED.value
    assert by_name["lint"].status == QualityCheckStatus.SKIPPED.value
    assert by_name["typecheck"].status == QualityCheckStatus.SKIPPED.value
    assert test_result is None

    judge_result = StructuredQAJudge.evaluate(checks)
    assert judge_result.status == "FAIL"
    assert judge_result.failure_category == FailureCategory.PATCH_APPLICATION_FAILURE.value


# ---------------------------------------------------------------------------
# Test 3: Revision Replacement in Fresh Sandbox
# ---------------------------------------------------------------------------
def test_revision_cycle_tests_only_latest_revised_patches(clean_git_repo):
    """
    Every revision cycle must test only its latest candidate patch in a fresh sandbox.
    Cycle 1 fails, Cycle 2 passes; the persistent workspace remains pristine.
    """
    svc_path = clean_git_repo / "service.py"
    initial_svc = "def run() -> int:\n    return 100\n"
    svc_path.write_text(initial_svc, encoding="utf-8")
    subprocess.run(["git", "add", "service.py"], cwd=str(clean_git_repo), check=True)
    subprocess.run(["git", "commit", "-m", "add service"], cwd=str(clean_git_repo), check=True)

    # Cycle 1: Buggy implementation
    cycle1_patches = [
        FilePatch(
            file_path="service.py",
            original_code_snippet="    return 100\n",
            updated_code_snippet="    return 200\n",
            explanation="Cycle 1 incorrect fix",
        ),
        FilePatch(
            file_path="test_service.py",
            original_code_snippet="",
            updated_code_snippet="from service import run\n\ndef test_run():\n    assert run() == 300\n",
            explanation="Test expecting 300",
        ),
    ]

    checks1, test_res1 = QualityPipeline.run_all(str(clean_git_repo), cycle1_patches)
    by_name1 = {c.name: c for c in checks1}
    assert by_name1["pytest"].status == QualityCheckStatus.FAIL.value
    assert test_res1.failed_count > 0

    # Cycle 2: Revised implementation
    cycle2_patches = [
        FilePatch(
            file_path="service.py",
            original_code_snippet="    return 100\n",
            updated_code_snippet="    return 300\n",
            explanation="Cycle 2 correct fix",
        ),
        FilePatch(
            file_path="test_service.py",
            original_code_snippet="",
            updated_code_snippet="from service import run\n\ndef test_run():\n    assert run() == 300\n",
            explanation="Test expecting 300",
        ),
    ]

    checks2, test_res2 = QualityPipeline.run_all(str(clean_git_repo), cycle2_patches)
    by_name2 = {c.name: c for c in checks2}
    assert by_name2["pytest"].status == QualityCheckStatus.PASS.value
    assert test_res2.passed_count == 1
    assert test_res2.failed_count == 0

    # Persistent service.py remains untouched
    assert svc_path.read_text(encoding="utf-8") == initial_svc


# ---------------------------------------------------------------------------
# Test 4: Pytest Exit Code 5 Semantic Differentiation
# ---------------------------------------------------------------------------
def test_pytest_exit_code_5_classified_as_fail_when_tests_expected(clean_git_repo):
    """
    Case A: Candidate patch introduces a test file with misnamed test functions.
    Pytest exits with code 5 (0 tests collected). This must be classified as FAIL.

    Case B: Repo has only documentation, patch changes documentation.
    Pytest exits with code 5. This is classified as SKIPPED and non-blocking.
    """
    # Case A: Test file introduced, 0 tests collected
    misnamed_test_patch = FilePatch(
        file_path="test_feature.py",
        original_code_snippet="",
        updated_code_snippet="def check_behavior():\n    assert True\n",
        explanation="Misnamed test function; pytest collects 0 tests",
    )
    checks_a, res_a = QualityPipeline.run_all(str(clean_git_repo), [misnamed_test_patch])
    by_name_a = {c.name: c for c in checks_a}
    assert by_name_a["pytest"].status == QualityCheckStatus.FAIL.value
    assert by_name_a["pytest"].category == FailureCategory.TEST_FAILURE.value
    assert "exit code 5" in (by_name_a["pytest"].reason or "")

    # Case B: Test-less repo and documentation patch
    doc_patch = FilePatch(
        file_path="README.md",
        original_code_snippet="# Test Repo\n",
        updated_code_snippet="# Test Repo\nUpdated docs.\n",
        explanation="Update readme",
    )
    checks_b, res_b = QualityPipeline.run_all(str(clean_git_repo), [doc_patch])
    by_name_b = {c.name: c for c in checks_b}
    assert by_name_b["pytest"].status == QualityCheckStatus.SKIPPED.value
    judge_b = StructuredQAJudge.evaluate(checks_b)
    assert judge_b.status == "PASS"
    assert "skipped checks" in judge_b.summary.lower()


# ---------------------------------------------------------------------------
# Test 5: Workspace Immutability During Full Graph Execution
# ---------------------------------------------------------------------------
def test_workspace_unmodified_until_git_prepare_node(tmp_path, monkeypatch):
    """
    Verifies that running developer_node and qa_node does not leave any
    uncommitted modifications or untracked files in the workspace.
    The workspace stays clean on main at its initial commit.
    """
    org_id = "default-org"
    project_id = "immutability-test-proj"
    workspace_dir = tmp_path / "workspace" / org_id / project_id
    workspace_dir.mkdir(parents=True)
    subprocess.run(["git", "init"], cwd=str(workspace_dir), capture_output=True, text=True, check=True)
    subprocess.run(["git", "config", "user.email", "test@antigravity.dev"], cwd=str(workspace_dir), check=True)
    subprocess.run(["git", "config", "user.name", "Test Runner"], cwd=str(workspace_dir), check=True)
    (workspace_dir / "app.py").write_text("def hello(): return 'hello'\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=str(workspace_dir), check=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=str(workspace_dir), check=True)
    subprocess.run(["git", "branch", "-M", "main"], cwd=str(workspace_dir), check=True)

    initial_head = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=str(workspace_dir), capture_output=True, text=True, check=True
    ).stdout.strip()

    monkeypatch.setattr(os, "getcwd", lambda: str(tmp_path))

    state: AgentState = {
        "user_message": "Update hello greeting to hi",
        "organization_id": org_id,
        "project_id": project_id,
        "plan": ExecutionPlan(goal="Update hello", steps=[], success_criteria="Done"),
        "repo_context": [],
    }

    patch_cand = FilePatch(
        file_path="app.py",
        original_code_snippet="return 'hello'",
        updated_code_snippet="return 'hi'",
        explanation="update return",
    )
    class _FakeResult:
        patches = [patch_cand]

    from backend.schemas.qa import QAResult
    monkeypatch.setattr("backend.graph.nodes.invoke_structured", lambda *a, **k: _FakeResult())
    monkeypatch.setattr(
        "backend.graph.nodes.review_code_changes",
        lambda user_request, plan, developer_result: QAResult(
            status="PASS",
            confidence=0.9,
            summary="Clean implementation",
            issues=[],
            test_cases=[],
        ),
    )

    # 1. Run developer_node
    dev_out = developer_node(state)
    state.update(dev_out)

    # 2. Run qa_node
    qa_out = qa_node(state)
    state.update(qa_out)

    # Assert workspace is completely clean
    git_status = subprocess.run(
        ["git", "status", "--porcelain"], cwd=str(workspace_dir), capture_output=True, text=True, check=True
    ).stdout.strip()
    assert git_status == "", f"Workspace was modified! git status: {git_status}"

    current_head = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=str(workspace_dir), capture_output=True, text=True, check=True
    ).stdout.strip()
    assert current_head == initial_head


# ---------------------------------------------------------------------------
# Test 6: Remote Sandbox Serialization Includes Candidate Patches
# ---------------------------------------------------------------------------
def test_remote_sandbox_serialization_includes_candidate_patches(clean_git_repo):
    """
    Verifies that when isolated_workspace materializes candidate patches,
    serialize_workspace(sandbox_dir) captures the candidate patches in the
    serialized payload sent to the remote Docker sandbox container.
    """
    from backend.sandbox.remote_client import serialize_workspace
    from backend.sandbox.runner import isolated_workspace

    patches = [
        FilePatch(
            file_path="src/service.py",
            original_code_snippet="",
            updated_code_snippet="def run(): return 42\n",
            explanation="Add run method",
        ),
        FilePatch(
            file_path="tests/test_service.py",
            original_code_snippet="",
            updated_code_snippet="from src.service import run\n\ndef test_run():\n    assert run() == 42\n",
            explanation="Add test_run",
        ),
    ]

    with isolated_workspace(clean_git_repo) as sandbox_dir:
        for p in patches:
            abs_p = Path(sandbox_dir) / p.file_path
            abs_p.parent.mkdir(parents=True, exist_ok=True)
            abs_p.write_text(p.updated_code_snippet, encoding="utf-8")

        serialized = serialize_workspace(sandbox_dir)
        by_path = {item["path"]: item["content"] for item in serialized}

        assert "src/service.py" in by_path
        assert by_path["src/service.py"] == "def run(): return 42\n"
        assert "tests/test_service.py" in by_path
        assert by_path["tests/test_service.py"] == "from src.service import run\n\ndef test_run():\n    assert run() == 42\n"

    # Workspace remains pristine
    assert not (clean_git_repo / "src" / "service.py").exists()


# ---------------------------------------------------------------------------
# Test 7: Docker Remote Execution Fail-Closed on Unhealthy Worker
# ---------------------------------------------------------------------------
def test_docker_remote_unhealthy_fails_closed_and_skips_execution(clean_git_repo, monkeypatch):
    """
    When SANDBOX_EXECUTION_BACKEND is docker_remote but the remote worker is unreachable
    or unhealthy, QualityPipeline.run_all must fail closed on sandbox_preflight with
    FailureCategory.SANDBOX_UNAVAILABLE and skip all execution-based checks (pytest, lint, typecheck).
    """
    monkeypatch.setenv("SANDBOX_EXECUTION_BACKEND", "docker_remote")
    monkeypatch.setenv("SANDBOX_WORKER_URL", "http://127.0.0.1:9999")
    monkeypatch.setenv("SANDBOX_WORKER_AUTH_TOKEN", "test-token")

    patch = FilePatch(
        file_path="README.md",
        original_code_snippet="# Test Repo\n",
        updated_code_snippet="# Test Repo\nUpdated content.\n",
        explanation="Update readme",
    )

    checks, test_result = QualityPipeline.run_all(str(clean_git_repo), [patch])
    by_name = {c.name: c for c in checks}

    assert "sandbox_preflight" in by_name
    assert by_name["sandbox_preflight"].status == QualityCheckStatus.FAIL.value
    assert by_name["sandbox_preflight"].category == FailureCategory.SANDBOX_UNAVAILABLE.value
    assert by_name["pytest"].status == QualityCheckStatus.SKIPPED.value
    assert by_name["lint"].status == QualityCheckStatus.SKIPPED.value
    assert by_name["typecheck"].status == QualityCheckStatus.SKIPPED.value
    assert test_result is None

    judge_result = StructuredQAJudge.evaluate(checks)
    assert judge_result.status == "FAIL"
    assert judge_result.failure_category == FailureCategory.SANDBOX_UNAVAILABLE.value


# ---------------------------------------------------------------------------
# Test 8: Typecheck Validation on Candidate Patches
# ---------------------------------------------------------------------------
def test_typecheck_execution_on_candidate_files(clean_git_repo):
    """
    Typecheck check must PASS on clean typed candidate code, and FAIL closed
    when candidate introduces explicit type errors.
    """
    from backend.sandbox.runner import isolated_workspace

    good_patch = FilePatch(
        file_path="service.py",
        original_code_snippet="",
        updated_code_snippet="def add(a: int, b: int) -> int:\n    return a + b\n",
        explanation="Add service",
    )
    with isolated_workspace(clean_git_repo) as sbox:
        (Path(sbox) / "service.py").write_text(good_patch.updated_code_snippet, encoding="utf-8")
        good_check = QualityPipeline.check_typecheck(sbox, ["service.py"])
        assert good_check.status == QualityCheckStatus.PASS.value
        assert "0 errors" in (good_check.stdout_summary or "")

    bad_patch = FilePatch(
        file_path="service_bad.py",
        original_code_snippet="",
        updated_code_snippet="def add(a: int, b: int) -> int:\n    return 'not an integer'\n",
        explanation="Add bad service",
    )
    with isolated_workspace(clean_git_repo) as sbox:
        (Path(sbox) / "service_bad.py").write_text(bad_patch.updated_code_snippet, encoding="utf-8")
        bad_check = QualityPipeline.check_typecheck(sbox, ["service_bad.py"])
        assert bad_check.status == QualityCheckStatus.FAIL.value
        assert "Incompatible return value type" in (bad_check.stderr_summary or "")

        # StructuredQAJudge must fail closed on typecheck failure
        result = StructuredQAJudge.evaluate([bad_check])
        assert result.status == "FAIL"
        assert result.failure_category == FailureCategory.TYPECHECK_FAILURE.value


# ---------------------------------------------------------------------------
# Test 9: StructuredQAJudge Fallback Fails Closed on Unhandled Failed Checks
# ---------------------------------------------------------------------------
def test_judge_fallback_fails_closed_on_unhandled_check():
    """
    If any check in checks has status FAIL that is not explicitly handled by
    predefined rules, the judge fallback rule must fail closed.
    """
    custom_failed_check = QualityCheck(
        name="custom_audit_stage",
        status=QualityCheckStatus.FAIL.value,
        exit_code=1,
        duration_ms=10,
        stderr_summary="Custom stage detected violation.",
    )
    result = StructuredQAJudge.evaluate([custom_failed_check])
    assert result.status == "FAIL"
    assert "custom_audit_stage" in result.summary


