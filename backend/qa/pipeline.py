import ast
import re
import shutil
import time
from pathlib import Path
from typing import Callable, List, Optional, Tuple

from backend.developer.models import FilePatch
from backend.developer.patcher import SafePatcher
from backend.policy.path_filter import safe_repo_relative_path
from backend.sandbox.models import TestExecutionResult
from backend.sandbox.runner import (
    SandboxRunner,
    check_sandbox_capability,
    get_sandbox_env,
    isolated_workspace,
)
from backend.schemas.qa import FailureCategory, QualityCheck, QualityCheckStatus


# Dangerous patterns for static AST security checks
DANGEROUS_CALLS = {"eval", "exec", "compile", "__import__"}
DANGEROUS_OS_CALLS = {"system", "popen", "popen2", "popen3", "popen4"}
SECRET_PATTERNS = [
    r"(?i)(?:api_key|apikey|secret_key|private_key|auth_token|access_token|password)\s*=\s*['\"][A-Za-z0-9_\-\.]{16,}['\"]",
    r"ghp_[A-Za-z0-9]{36}",  # GitHub personal access token
    r"sk-[A-Za-z0-9]{32,}",   # OpenAI / standard secret key
    r"AIza[0-9A-Za-z-_]{35}", # Google API Key
]


class QualityPipeline:
    """
    Orchestrates the multi-check quality assurance pipeline in the isolated sandbox.
    Detects repository environment and executes only applicable checks without blindly
    failing if optional tooling is absent.
    """

    @classmethod
    def check_ast(
        cls,
        repo_path: str,
        patches: List[FilePatch],
    ) -> QualityCheck:
        """
        Validates Python AST structure and syntax of all file patches before and after application.
        """
        start = time.time()
        if not patches:
            return QualityCheck(
                name="ast",
                status=QualityCheckStatus.PASS.value,
                exit_code=0,
                duration_ms=int((time.time() - start) * 1000),
                stdout_summary="No patches to validate.",
            )

        repo = Path(repo_path)
        syntax_errors = []
        # SafePatcher.apply_patch enforces two distinct things behind one
        # result: the anchor/snippet must exist in the target file (every
        # file type, mandatory), and - only for .py files - the patched
        # content must parse as valid Python. Track which of those actually
        # failed so the failure can be reported/categorized accurately
        # instead of unconditionally calling every failure a Python/AST
        # error (a README.md snippet mismatch is not a syntax error).
        has_python_syntax_failure = False
        has_patch_preflight_failure = False

        for patch in patches:
            # SECURITY: patch.file_path is LLM-controlled - contained the
            # same way every other read/write site in this codebase must
            # be. An unsafe path is treated as a patch pre-flight failure
            # (surfaces as a normal QA FAIL, routing to revision/rejection)
            # rather than being read from wherever it might actually point.
            abs_path = safe_repo_relative_path(repo, patch.file_path)
            source = ""
            if abs_path is None:
                syntax_errors.append(
                    f"{patch.file_path}: not a safe repository-relative path."
                )
                has_patch_preflight_failure = True
                continue
            if abs_path.exists():
                try:
                    with open(abs_path, "r", encoding="utf-8", errors="ignore") as f:
                        source = f.read()
                except Exception:
                    pass

            result = SafePatcher.apply_patch(source, patch)
            if not result.is_valid:
                err_msg = f"{patch.file_path}: {', '.join(result.syntax_errors or ['AST validation failed'])}"
                syntax_errors.append(err_msg)
                is_anchor_failure = any("target original snippet not found" in err.lower() for err in (result.syntax_errors or []))
                if is_anchor_failure:
                    has_patch_preflight_failure = True
                elif patch.file_path.lower().endswith(".py"):
                    has_python_syntax_failure = True
                else:
                    has_patch_preflight_failure = True

        duration_ms = int((time.time() - start) * 1000)

        if syntax_errors:
            summary = "\n".join(syntax_errors)
            if has_python_syntax_failure and has_patch_preflight_failure:
                reason = (
                    f"AST syntax validation failed and patch pre-flight validation "
                    f"failed, {len(syntax_errors)} patch(es) total."
                )
                category = "MIXED"
            elif has_python_syntax_failure:
                reason = f"AST syntax validation failed on {len(syntax_errors)} patch(es)."
                category = FailureCategory.AST_FAILURE.value
            else:
                reason = (
                    f"Patch pre-flight validation failed on {len(syntax_errors)} "
                    f"patch(es) (target snippet not found; not a Python syntax error)."
                )
                category = FailureCategory.PATCH_APPLICATION_FAILURE.value
            return QualityCheck(
                name="ast",
                status=QualityCheckStatus.FAIL.value,
                exit_code=1,
                duration_ms=duration_ms,
                stderr_summary=summary,
                reason=reason,
                category=category,
            )

        return QualityCheck(
            name="ast",
            status=QualityCheckStatus.PASS.value,
            exit_code=0,
            duration_ms=duration_ms,
            stdout_summary=f"AST pre-flight passed for {len(patches)} patch(es).",
        )

    @classmethod
    def check_patch_scope(
        cls,
        repo_path: str,
        patches: List[FilePatch],
        user_request: str = "",
        original_file_snapshots: Optional[dict] = None,
        true_original_snapshots: Optional[dict] = None,
    ) -> QualityCheck:
        """
        Deterministic guard (backend/developer/patch_scope.py): for an
        additive request, rejects a patch that deletes a large fraction of
        an existing non-Python file's original content instead of
        preserving it, unless the user explicitly asked for a rewrite.

        Never applies to .py files: developer_node's exact-snippet prompt
        for Python files is built from AST-fragment context, never a
        whole-file view (see backend/indexer/ast_chunker.py's
        whole_file_chunk_for_patch_context, which explicitly excludes .py),
        so this specific failure mode cannot occur there.

        Two different "before" values are used deliberately, for two
        different purposes:

        - `original_file_snapshots` (file_path -> content immediately
          before THIS candidate was written - see developer_node/
          revision_node) is used to actually apply the patch
          (SafePatcher.apply_patch), since an anchor-based candidate's
          original_code_snippet may only match whatever was on disk right
          before it, not the file's original content from before this run
          started. Preferred over a fresh disk read when available: by the
          time qa_node runs, developer_node has typically already written
          the patched result to repo_path, so re-reading the file from
          disk here would just compare the patched content against itself
          - this was the exact discrepancy that let a real ~83%-deletion
          patch through as "PASS". Falls back to a disk read only when no
          snapshot was recorded for that file.
        - `true_original_snapshots` (file_path -> content from before this
          RUN ever touched the file - see AgentState.true_original_snapshots,
          captured once and never overwritten across revision cycles) is
          what the actual destructiveness measurement
          (detect_unsafe_additive_rewrite) below always compares the
          applied result against. Using `original_file_snapshots` (or a
          live disk read) for this instead would compare a new candidate
          against an intermediate, possibly ALSO-fabricated, already-
          rejected revision attempt rather than the real original - which
          a whole-file-replacement candidate (empty original_code_snippet,
          always accepted by SafePatcher regardless of the baseline) can
          exploit: two independently-fabricated rewrites that happen to
          resemble each other would show a low/safe deletion fraction
          against each other while both are 100% destructive relative to
          the true original. Falls back to whatever baseline validated the
          patch when no true-original entry was ever recorded (e.g. a
          caller/test that never populated it).
        """
        from backend.developer.patch_scope import detect_patch_wrapper_artifacts, detect_unsafe_additive_rewrite

        start = time.time()
        if not patches or not user_request:
            return QualityCheck(
                name="patch_scope",
                status=QualityCheckStatus.PASS.value,
                exit_code=0,
                duration_ms=int((time.time() - start) * 1000),
                stdout_summary="No patches or no user request to evaluate.",
            )

        repo = Path(repo_path)
        violations = []

        for patch in patches:
            if patch.file_path.lower().endswith(".py"):
                continue

            original = None
            if original_file_snapshots is not None and patch.file_path in original_file_snapshots:
                original = original_file_snapshots[patch.file_path]
            else:
                abs_path = safe_repo_relative_path(repo, patch.file_path)
                if abs_path is None or not abs_path.exists():
                    continue
                try:
                    with open(abs_path, "r", encoding="utf-8", errors="ignore") as f:
                        original = f.read()
                except Exception:
                    continue

            result = SafePatcher.apply_patch(original, patch)
            if not result.is_valid or result.applied_content is None:
                # Already reported (or will be) by check_ast - not this
                # check's concern.
                continue

            # Unconditional - unlike detect_unsafe_additive_rewrite below,
            # never gated behind is_additive_request/is_explicit_rewrite_request:
            # a hallucinated patch-editor wrapper (e.g. "*** Begin Patch")
            # is never legitimate file content for ANY request, additive or
            # an explicit rewrite alike. Catches the case where a
            # context-aware revision candidate (which never writes to disk
            # itself - see revision_node) contains this artifact and would
            # otherwise only be caught once it's actually written, later.
            wrapper_reason = detect_patch_wrapper_artifacts(result.applied_content)
            if wrapper_reason:
                violations.append(f"{patch.file_path}: {wrapper_reason}")
                continue

            if true_original_snapshots is not None and patch.file_path in true_original_snapshots:
                true_original = true_original_snapshots[patch.file_path]
            else:
                true_original = original

            reason = detect_unsafe_additive_rewrite(user_request, true_original, result.applied_content)
            if reason:
                violations.append(f"{patch.file_path}: {reason}")

        duration_ms = int((time.time() - start) * 1000)

        if violations:
            return QualityCheck(
                name="patch_scope",
                status=QualityCheckStatus.FAIL.value,
                exit_code=1,
                duration_ms=duration_ms,
                stderr_summary="\n".join(violations),
                reason=(
                    "Additive request produced a patch that deletes most of "
                    "an existing file's content instead of preserving it."
                ),
                category=FailureCategory.PATCH_APPLICATION_FAILURE.value,
            )

        return QualityCheck(
            name="patch_scope",
            status=QualityCheckStatus.PASS.value,
            exit_code=0,
            duration_ms=duration_ms,
            stdout_summary="No unsafe additive-rewrite patches detected.",
        )

    @classmethod
    def check_pytest(
        cls,
        repo_path: str,
        timeout: float = 30.0,
        cancel_check: Optional[Callable[[], bool]] = None,
        patches: Optional[List[FilePatch]] = None,
        tenant_id: Optional[str] = None,
    ) -> Tuple[QualityCheck, Optional[TestExecutionResult]]:
        """
        Executes pytest in the sandbox. Returns QualityCheck and TestExecutionResult.
        """
        start = time.time()
        repo = Path(repo_path)
        if not repo.exists():
            duration_ms = int((time.time() - start) * 1000)
            return (
                QualityCheck(
                    name="pytest",
                    status=QualityCheckStatus.SKIPPED.value,
                    exit_code=0,
                    duration_ms=duration_ms,
                    reason="Workspace directory does not exist.",
                ),
                None,
            )

        try:
            cmd = ["python", "-m", "pytest"]
            test_result = SandboxRunner.run_command(
                cmd, cwd=str(repo), timeout=timeout, cancel_check=cancel_check, tenant_id=tenant_id
            )
        except Exception as e:
            duration_ms = int((time.time() - start) * 1000)
            test_result = TestExecutionResult(
                success=False,
                exit_code=-1,
                passed_count=0,
                failed_count=0,
                stdout="",
                stderr=str(e),
                duration_seconds=duration_ms / 1000.0,
                error_summary=str(e),
            )

        duration_ms = int((time.time() - start) * 1000)

        stdout_summary = (
            f"Passed: {test_result.passed_count}, Failed: {test_result.failed_count}"
            if test_result.passed_count > 0 or test_result.failed_count > 0
            else (test_result.stdout[:200] if test_result.stdout else "Pytest completed.")
        )
        stderr_summary = test_result.error_summary or (test_result.stderr[:300] if test_result.stderr else "")

        category = None
        if test_result.exit_code == 5:
            # Check if any candidate patch introduces or modifies test files
            candidate_touches_tests = False
            if patches:
                candidate_touches_tests = any(
                    (
                        p.file_path.startswith("test")
                        or "/test" in p.file_path
                        or p.file_path.endswith("_test.py")
                        or Path(p.file_path).name.startswith("test_")
                    )
                    for p in patches
                )

            # Check if workspace contains any test files
            workspace_has_tests = False
            try:
                for f in repo.rglob("*.py"):
                    parts = f.parts
                    if any(part in (".venv", "venv", "__pycache__", ".git", ".tox") for part in parts):
                        continue
                    if f.name.startswith("test_") or f.name.endswith("_test.py"):
                        workspace_has_tests = True
                        break
            except Exception:
                pass

            if candidate_touches_tests or workspace_has_tests:
                status = QualityCheckStatus.FAIL.value
                category = FailureCategory.TEST_FAILURE.value
                reason = (
                    "Pytest collected 0 tests (exit code 5) despite test files existing "
                    "in the candidate changeset or workspace. Test discovery or naming convention failure."
                )
            else:
                status = QualityCheckStatus.SKIPPED.value
                category = None
                reason = "No tests collected (pytest exit code 5) - repository has no test suite; not treated as a failure."
        elif test_result.success:
            status = QualityCheckStatus.PASS.value
            reason = None
        else:
            status = QualityCheckStatus.FAIL.value
            category = FailureCategory.TEST_FAILURE.value
            reason = stderr_summary

        check = QualityCheck(
            name="pytest",
            status=status,
            exit_code=test_result.exit_code,
            duration_ms=duration_ms,
            stdout_summary=stdout_summary,
            stderr_summary=stderr_summary,
            reason=reason,
            category=category,
        )

        return check, test_result

    @classmethod
    def check_lint(
        cls,
        repo_path: str,
        files_to_check: Optional[List[str]] = None,
        cancel_check: Optional[Callable[[], bool]] = None,
        tenant_id: Optional[str] = None,
    ) -> QualityCheck:
        """
        Executes ruff or flake8 if available in the sandbox environment.
        Gracefully returns SKIPPED if neither linter is installed or configured.
        """
        start = time.time()
        env = get_sandbox_env()
        path_var = env.get("PATH", "")

        # Find linter executable
        linter = None
        for candidate in ["ruff", "flake8"]:
            if shutil.which(candidate, path=path_var):
                linter = candidate
                break

        if not linter:
            cap = check_sandbox_capability()
            if cap.available and cap.backend == "docker_remote":
                linter = "ruff"
            else:
                return QualityCheck(
                    name="lint",
                    status=QualityCheckStatus.SKIPPED.value,
                    exit_code=0,
                    duration_ms=int((time.time() - start) * 1000),
                    reason="NOT_AVAILABLE: Neither ruff nor flake8 is installed in environment.",
                )

        cmd = [linter]
        if linter == "ruff":
            cmd.extend(["check"])

        if files_to_check:
            # Filter to existing python files
            existing = [f for f in files_to_check if (Path(repo_path) / f).exists() and f.endswith(".py")]
            if existing:
                cmd.extend(existing)
            else:
                return QualityCheck(
                    name="lint",
                    status=QualityCheckStatus.SKIPPED.value,
                    exit_code=0,
                    duration_ms=int((time.time() - start) * 1000),
                    reason="NOT_APPLICABLE: No Python files modified to lint.",
                )

        try:
            res = SandboxRunner.run_command(cmd, cwd=repo_path, timeout=20.0, cancel_check=cancel_check, tenant_id=tenant_id)
            duration_ms = int((time.time() - start) * 1000)

            if res.success:
                return QualityCheck(
                    name="lint",
                    status=QualityCheckStatus.PASS.value,
                    exit_code=res.exit_code,
                    duration_ms=duration_ms,
                    stdout_summary=f"{linter} passed with 0 errors.",
                )
            else:
                summary = res.error_summary or res.stdout[:300] or res.stderr[:300]
                return QualityCheck(
                    name="lint",
                    status=QualityCheckStatus.FAIL.value,
                    exit_code=res.exit_code,
                    duration_ms=duration_ms,
                    stderr_summary=summary,
                    reason=f"{linter} detected style/lint violations.",
                )
        except Exception as e:
            duration_ms = int((time.time() - start) * 1000)
            return QualityCheck(
                name="lint",
                status=QualityCheckStatus.SKIPPED.value,
                exit_code=-1,
                duration_ms=duration_ms,
                reason=f"Linter execution skipped: {e}",
            )

    @classmethod
    def check_typecheck(
        cls,
        repo_path: str,
        files_to_check: Optional[List[str]] = None,
        cancel_check: Optional[Callable[[], bool]] = None,
        tenant_id: Optional[str] = None,
    ) -> QualityCheck:
        """
        Executes mypy if installed and configured. Returns SKIPPED if not available.
        """
        start = time.time()
        env = get_sandbox_env()
        mypy_bin = shutil.which("mypy", path=env.get("PATH", ""))

        if not mypy_bin:
            cap = check_sandbox_capability()
            if cap.available and cap.backend == "docker_remote":
                mypy_bin = "mypy"
            else:
                return QualityCheck(
                    name="typecheck",
                    status=QualityCheckStatus.SKIPPED.value,
                    exit_code=0,
                    duration_ms=int((time.time() - start) * 1000),
                    reason="NOT_AVAILABLE: mypy type checker is not installed in environment.",
                )

        cmd = ["mypy", "--ignore-missing-imports"]
        if files_to_check:
            existing = [f for f in files_to_check if (Path(repo_path) / f).exists() and f.endswith(".py")]
            if existing:
                cmd.extend(existing)
            else:
                return QualityCheck(
                    name="typecheck",
                    status=QualityCheckStatus.SKIPPED.value,
                    exit_code=0,
                    duration_ms=int((time.time() - start) * 1000),
                    reason="NOT_APPLICABLE: No Python files to typecheck.",
                )
        else:
            py_files = list(Path(repo_path).glob("**/*.py"))
            if not py_files:
                return QualityCheck(
                    name="typecheck",
                    status=QualityCheckStatus.SKIPPED.value,
                    exit_code=0,
                    duration_ms=int((time.time() - start) * 1000),
                    reason="NOT_APPLICABLE: No Python files to typecheck.",
                )
            cmd.append(".")

        try:
            res = SandboxRunner.run_command(cmd, cwd=repo_path, timeout=30.0, cancel_check=cancel_check, tenant_id=tenant_id)
            duration_ms = int((time.time() - start) * 1000)
            if res.success:
                return QualityCheck(
                    name="typecheck",
                    status=QualityCheckStatus.PASS.value,
                    exit_code=0,
                    duration_ms=duration_ms,
                    stdout_summary="mypy type check passed with 0 errors.",
                )
            else:
                return QualityCheck(
                    name="typecheck",
                    status=QualityCheckStatus.FAIL.value,
                    exit_code=res.exit_code,
                    duration_ms=duration_ms,
                    stderr_summary=res.error_summary or res.stdout[:300],
                    reason="mypy reported type errors.",
                )
        except Exception as e:
            return QualityCheck(
                name="typecheck",
                status=QualityCheckStatus.SKIPPED.value,
                exit_code=-1,
                duration_ms=int((time.time() - start) * 1000),
                reason=f"Typecheck execution skipped: {e}",
            )

    @classmethod
    def check_security(
        cls,
        repo_path: str,
        patches: List[FilePatch],
    ) -> QualityCheck:
        """
        Static AST security analyzer that inspects patch code for dangerous execution,
        insecure subprocess usage (shell=True), and leaked secrets/tokens.
        """
        start = time.time()
        findings = []

        for patch in patches:
            code = patch.updated_code_snippet or ""
            fpath = patch.file_path

            # 1. Regex check for hardcoded secrets
            for pattern in SECRET_PATTERNS:
                matches = re.findall(pattern, code)
                if matches:
                    findings.append(f"Hardcoded credential or token detected in {fpath}.")
                    break

            # 2. AST check for dangerous function calls and shell=True
            import textwrap
            try:
                tree = ast.parse(textwrap.dedent(code))
                for node in ast.walk(tree):
                    # Check Call nodes
                    if isinstance(node, ast.Call):
                        # Detect direct calls to eval, exec, compile
                        if isinstance(node.func, ast.Name) and node.func.id in DANGEROUS_CALLS:
                            findings.append(f"Dangerous builtin '{node.func.id}()' called in {fpath}.")

                        # Detect os.system, os.popen
                        elif (
                            isinstance(node.func, ast.Attribute)
                            and isinstance(node.func.value, ast.Name)
                            and node.func.value.id == "os"
                            and node.func.attr in DANGEROUS_OS_CALLS
                        ):
                            findings.append(f"Insecure OS command execution 'os.{node.func.attr}()' in {fpath}.")

                        # Detect shell=True in subprocess calls
                        for kw in node.keywords:
                            if kw.arg == "shell" and isinstance(kw.value, ast.Constant) and kw.value.value is True:
                                findings.append(f"Prohibited 'shell=True' execution detected in {fpath}.")

            except Exception:
                # If code is a partial snippet that cannot parse standalone, scan textually
                if "shell=True" in code:
                    findings.append(f"Prohibited 'shell=True' execution detected in {fpath}.")
                for d in DANGEROUS_CALLS:
                    if f"{d}(" in code:
                        findings.append(f"Dangerous builtin '{d}()' detected in {fpath}.")

        duration_ms = int((time.time() - start) * 1000)

        if findings:
            return QualityCheck(
                name="security",
                status=QualityCheckStatus.FAIL.value,
                exit_code=1,
                duration_ms=duration_ms,
                stderr_summary="\n".join(findings),
                reason=f"Security analysis flagged {len(findings)} blocking issue(s).",
            )

        return QualityCheck(
            name="security",
            status=QualityCheckStatus.PASS.value,
            exit_code=0,
            duration_ms=duration_ms,
            stdout_summary="Static security scan passed with 0 violations.",
        )

    @classmethod
    def run_all(
        cls,
        repo_path: str,
        patches: List[FilePatch],
        timeout: float = 30.0,
        cancel_check: Optional[Callable[[], bool]] = None,
        user_request: str = "",
        original_file_snapshots: Optional[dict] = None,
        true_original_snapshots: Optional[dict] = None,
        tenant_id: Optional[str] = None,
    ) -> Tuple[List[QualityCheck], Optional[TestExecutionResult]]:
        """
        Executes all configured quality checks. Order matters for safety,
        not just reporting:

        1. check_ast         - syntax-only preflight, no execution.
        2. check_patch_scope - deterministic additive-vs-rewrite deletion
                                guard (in-memory diff, no execution).
        3. check_security    - static AST/regex scan of the patch content
                                itself (in-memory, no execution) - runs
                                BEFORE anything is executed, not after.
        4. Only if check_security passes: check_pytest, check_lint,
           check_typecheck - the only checks that actually execute code -
           run inside a disposable copy of repo_path (isolated_workspace),
           never against the persistent, git-tracked workspace itself.
           If check_security fails, all three are skipped outright rather
           than executed anyway and merely reported alongside the failure.

        repo_path remains the sole source of truth for the proposed diff/
        commit throughout - only the copy used for execution is disposable;
        nothing written by pytest/lint/typecheck can reach it.
        """
        files = [p.file_path for p in patches]

        # 1. AST Validation - reads repo_path, executes nothing.
        ast_check = cls.check_ast(repo_path, patches)

        # 2. Deterministic additive-vs-rewrite scope guard - in-memory
        # diff only, executes nothing.
        scope_check = cls.check_patch_scope(
            repo_path, patches, user_request=user_request,
            original_file_snapshots=original_file_snapshots,
            true_original_snapshots=true_original_snapshots,
        )

        # 3. Static Security Scan - in-memory only, executes nothing.
        # Deliberately runs before any execution-based check: it must be
        # able to block them, not just be reported alongside them.
        security_check = cls.check_security(repo_path, patches)

        if ast_check.status == QualityCheckStatus.FAIL.value:
            blocked_reason = f"BLOCKED_BY_PATCH_VALIDATION_FAILURE: {ast_check.reason or 'AST validation failed'}; execution was not attempted."
            skipped = lambda name: QualityCheck(
                name=name,
                status=QualityCheckStatus.SKIPPED.value,
                exit_code=0,
                duration_ms=0,
                reason=blocked_reason,
            )
            all_checks = [ast_check, skipped("pytest"), security_check, skipped("lint"), skipped("typecheck"), scope_check]
            return all_checks, None

        if scope_check.status == QualityCheckStatus.FAIL.value:
            blocked_reason = f"BLOCKED_BY_PATCH_SCOPE_FAILURE: {scope_check.reason or 'Scope check failed'}; execution was not attempted."
            skipped = lambda name: QualityCheck(
                name=name,
                status=QualityCheckStatus.SKIPPED.value,
                exit_code=0,
                duration_ms=0,
                reason=blocked_reason,
            )
            all_checks = [ast_check, skipped("pytest"), security_check, skipped("lint"), skipped("typecheck"), scope_check]
            return all_checks, None

        if security_check.status == QualityCheckStatus.FAIL.value:
            blocked_reason = "BLOCKED_BY_SECURITY_GATE: static security scan failed; execution was not attempted."
            skipped = lambda name: QualityCheck(
                name=name,
                status=QualityCheckStatus.SKIPPED.value,
                exit_code=0,
                duration_ms=0,
                reason=blocked_reason,
            )
            all_checks = [ast_check, skipped("pytest"), security_check, skipped("lint"), skipped("typecheck"), scope_check]
            return all_checks, None

        # 4. Sandbox capability preflight - fails closed rather than ever
        # silently falling back to the unsandboxed local subprocess path in production.
        capability = check_sandbox_capability(target_workspace=repo_path)
        if capability.available and capability.backend == "docker_remote":
            from backend.sandbox.remote_client import SandboxRemoteClient
            from backend.sandbox.runner import SandboxCapability
            client = SandboxRemoteClient()
            healthy, health_reason = client.check_health()
            if not healthy:
                capability = SandboxCapability(
                    False,
                    "docker_remote",
                    f"SANDBOX_WORKER_UNHEALTHY: {health_reason}",
                )

        if not capability.available:
            blocked_reason = f"BLOCKED_BY_SANDBOX_UNAVAILABLE: {capability.reason}"
            sandbox_check = QualityCheck(
                name="sandbox_preflight",
                status=QualityCheckStatus.FAIL.value,
                exit_code=1,
                duration_ms=0,
                stderr_summary=capability.reason,
                reason=blocked_reason,
                category=FailureCategory.SANDBOX_UNAVAILABLE.value,
            )
            skipped = lambda name: QualityCheck(
                name=name,
                status=QualityCheckStatus.SKIPPED.value,
                exit_code=0,
                duration_ms=0,
                reason=blocked_reason,
            )
            all_checks = [
                ast_check,
                skipped("pytest"),
                security_check,
                skipped("lint"),
                skipped("typecheck"),
                scope_check,
                sandbox_check,
            ]
            return all_checks, None

        # 5. Execution-based checks run inside a disposable copy of
        # repo_path - never directly against the persistent workspace.
        with isolated_workspace(repo_path) as sandbox_dir:
            sandbox_root = Path(sandbox_dir)
            materialization_error = None

            for patch in patches:
                abs_path = safe_repo_relative_path(sandbox_root, patch.file_path)
                if abs_path is None:
                    materialization_error = f"Unsafe candidate patch path '{patch.file_path}': path traversal or invalid path detected."
                    break

                try:
                    resolved_target = abs_path.resolve(strict=False)
                    resolved_root = sandbox_root.resolve()
                    if resolved_target != resolved_root and resolved_root not in resolved_target.parents:
                        materialization_error = f"Unsafe candidate patch path '{patch.file_path}': escapes sandbox boundary."
                        break
                except Exception as e:
                    materialization_error = f"Path resolution error for '{patch.file_path}': {e}"
                    break

                source_content = ""
                if abs_path.exists():
                    try:
                        with open(abs_path, "r", encoding="utf-8", errors="ignore") as f:
                            source_content = f.read()
                    except Exception as e:
                        materialization_error = f"Failed to read existing file '{patch.file_path}' in sandbox: {e}"
                        break

                val_result = SafePatcher.apply_patch(source_content, patch)
                if not val_result.is_valid:
                    err_msg = ", ".join(val_result.syntax_errors or ["AST validation or anchor mismatch"])
                    materialization_error = f"Patch application failed for '{patch.file_path}': {err_msg}"
                    break

                try:
                    abs_path.parent.mkdir(parents=True, exist_ok=True)
                    with open(abs_path, "w", encoding="utf-8") as f:
                        f.write(val_result.applied_content or "")
                except Exception as e:
                    materialization_error = f"Failed to write patched file '{patch.file_path}' in sandbox: {e}"
                    break

            if materialization_error:
                blocked_reason = f"BLOCKED_BY_PATCH_APPLICATION_FAILURE: {materialization_error}; execution was not attempted."
                mat_fail_check = QualityCheck(
                    name="ast",
                    status=QualityCheckStatus.FAIL.value,
                    exit_code=1,
                    duration_ms=0,
                    stderr_summary=materialization_error,
                    reason=blocked_reason,
                    category=FailureCategory.PATCH_APPLICATION_FAILURE.value,
                )
                skipped = lambda name: QualityCheck(
                    name=name,
                    status=QualityCheckStatus.SKIPPED.value,
                    exit_code=0,
                    duration_ms=0,
                    reason=blocked_reason,
                )
                all_checks = [
                    mat_fail_check,
                    skipped("pytest"),
                    security_check,
                    skipped("lint"),
                    skipped("typecheck"),
                    scope_check,
                ]
                return all_checks, None

            pytest_check, test_result = cls.check_pytest(
                sandbox_dir, timeout=timeout, cancel_check=cancel_check, patches=patches, tenant_id=tenant_id
            )
            lint_check = cls.check_lint(sandbox_dir, files, cancel_check=cancel_check, tenant_id=tenant_id)
            type_check = cls.check_typecheck(sandbox_dir, files, cancel_check=cancel_check, tenant_id=tenant_id)

        all_checks = [ast_check, pytest_check, security_check, lint_check, type_check, scope_check]
        return all_checks, test_result
