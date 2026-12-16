import os
import re
import sys
import time
import signal
import subprocess
import threading
from pathlib import Path
from typing import Callable, List, NamedTuple, Tuple, Optional
from backend.sandbox.models import TestExecutionResult

DEMO_REPOS_ROOT = (Path(__file__).resolve().parent.parent.parent / "demo_repos").resolve()
_AUTHORIZED_DEMO_LOCK = threading.Lock()
_AUTHORIZED_DEMO_WORKSPACES: set[str] = set()


def is_demo_sandbox_enabled() -> bool:
    """Returns True when DEMO_SANDBOX_MODE is explicitly enabled."""
    return os.getenv("DEMO_SANDBOX_MODE", "").strip().lower() in ("true", "1", "yes")


def authorize_demo_workspace(workspace_path: str) -> None:
    """Registers an ephemeral or demo workspace provisioned strictly from demo_repos/."""
    resolved = str(Path(workspace_path).resolve(strict=False))
    with _AUTHORIZED_DEMO_LOCK:
        _AUTHORIZED_DEMO_WORKSPACES.add(resolved)


def revoke_demo_workspace(workspace_path: str) -> None:
    resolved = str(Path(workspace_path).resolve(strict=False))
    with _AUTHORIZED_DEMO_LOCK:
        _AUTHORIZED_DEMO_WORKSPACES.discard(resolved)


def is_path_inside_demo_repos(path: Optional[str]) -> bool:
    """Strict containment check: True only if path resolves inside a preset dir under demo_repos/."""
    if not path or not isinstance(path, str):
        return False
    try:
        resolved = Path(path).resolve(strict=False)
        return resolved != DEMO_REPOS_ROOT and DEMO_REPOS_ROOT in resolved.parents
    except Exception:
        return False


def is_authorized_demo_workspace(path: Optional[str]) -> bool:
    """Returns True if path is strictly inside demo_repos/ OR was provisioned from demo_repos/."""
    if not path or not isinstance(path, str):
        return False
    if is_path_inside_demo_repos(path):
        return True
    try:
        resolved = Path(path).resolve(strict=False)
        with _AUTHORIZED_DEMO_LOCK:
            for auth_root in _AUTHORIZED_DEMO_WORKSPACES:
                auth_p = Path(auth_root)
                if resolved == auth_p or auth_p in resolved.parents:
                    return True
    except Exception:
        return False
    return False

# How often to poll the subprocess for completion, and how it notices a
# cancellation or timeout without blocking indefinitely on communicate().
_POLL_INTERVAL_SECONDS = 0.2
# Grace period after terminate() before escalating to kill() - long enough
# for pytest/python to flush and exit cleanly, short enough to never hang
# a cancellation or timeout indefinitely.
_TERMINATE_GRACE_SECONDS = 5.0
_SIGTERM = getattr(signal, "SIGTERM", 15)
_SIGKILL = getattr(signal, "SIGKILL", 9)


def validate_command(cmd: List[str]):
    """
    Validates a command against the security allowlist.
    Only allows pytest, python -m pytest, ruff, flake8, and mypy.
    """
    if not cmd:
        raise PermissionError("Empty command is not allowed.")

    executable = cmd[0]
    if executable not in ["pytest", "python", "ruff", "flake8", "mypy"]:
        raise PermissionError(f"Command executable '{executable}' is not allowed.")

    if executable == "python":
        for arg in cmd[1:]:
            if arg.startswith("-") and arg not in ["-m", "-v", "-q", "--tb", "--verbose"]:
                raise PermissionError(f"Python flag '{arg}' is not allowed.")

        if "-m" in cmd:
            idx = cmd.index("-m")
            if idx + 1 < len(cmd):
                module = cmd[idx + 1]
                if module not in ["pytest", "ruff", "flake8", "mypy"]:
                    raise PermissionError(
                        f"Python module '{module}' is not allowed to be executed."
                    )
            else:
                raise PermissionError("Invalid python -m command syntax.")

    if executable == "mypy":
        ALLOWED_MYPY_FLAGS = {
            "--ignore-missing-imports",
            "--follow-imports=silent",
            "--follow-imports=skip",
            "--strict",
            "--no-error-summary",
            "--show-error-codes",
            "-v",
            "-q",
        }
        for arg in cmd[1:]:
            if arg.startswith("-") and arg not in ALLOWED_MYPY_FLAGS:
                raise PermissionError(f"Mypy flag '{arg}' is not allowed.")


import contextlib
import shutil
import tempfile


SENSITIVE_ENV_SUBSTRINGS = [
    "TOKEN",
    "SECRET",
    "KEY",
    "PASSWORD",
    "CREDENTIAL",
    "PRIVATE",
    "AUTH",
]

# Essential system/runtime environment variables permitted into the sandbox
PERMITTED_SYS_VARS = {
    "PATH", "SYSTEMROOT", "SYSTEMDRIVE", "TEMP", "TMP", "TMPDIR",
    "USER", "USERNAME", "HOME", "USERPROFILE",
    "PYTHONPATH", "PYTHONHOME", "PYTHONIOENCODING", "PYTHONUTF8",
    "VIRTUAL_ENV", "LANG", "LC_ALL", "LC_CTYPE",
    "COMSPEC", "PATHEXT", "OS", "WINDIR", "APPDATA", "LOCALAPPDATA",
    "ALLUSERSPROFILE", "PROGRAMDATA", "PROGRAMFILES", "PROGRAMFILES(X86)",
    "COMMONPROGRAMFILES", "PROCESSOR_ARCHITECTURE", "NUMBER_OF_PROCESSORS",
}


def get_sandbox_env(allow_network: bool = False) -> dict:
    """
    Constructs a hardened, isolated environment for sandbox execution.
    Strips host credentials, API keys, and secrets to ensure child processes
    cannot access GitHub tokens, OpenAI/NVIDIA API keys, or cloud credentials.
    """
    env = {}

    for k, v in os.environ.items():
        k_upper = k.upper()
        # Strictly exclude any variable containing sensitive markers
        if any(sub in k_upper for sub in SENSITIVE_ENV_SUBSTRINGS):
            continue

        # Retain permitted system or runtime configuration
        if k_upper in PERMITTED_SYS_VARS or k_upper.startswith("PYTEST"):
            env[k] = v

    # Prepend virtual environment bin/Scripts directory to PATH
    venv_dir = sys.prefix
    if os.path.exists(os.path.join(venv_dir, "Scripts")):
        venv_bin = os.path.join(venv_dir, "Scripts")
    elif os.path.exists(os.path.join(venv_dir, "bin")):
        venv_bin = os.path.join(venv_dir, "bin")
    else:
        venv_bin = None

    if venv_bin:
        path_sep = ";" if os.name == "nt" else ":"
        env["PATH"] = venv_bin + path_sep + env.get("PATH", "")

    if not allow_network:
        env["PIP_NO_INDEX"] = "1"
        env["PIP_FIND_LINKS"] = ""

    return env


class SandboxCapability(NamedTuple):
    """Result of check_sandbox_capability(): whether a trustworthy execution
    boundary is available, which backend that verdict is about, and why."""
    available: bool
    backend: str
    reason: str


def get_active_sandbox_mode() -> str:
    """Returns the effective sandbox execution mode (docker_remote, demo_local, local, etc.)."""
    cap = check_sandbox_capability()
    return cap.backend


def check_sandbox_capability(target_workspace: Optional[str] = None) -> SandboxCapability:
    """
    Determines whether a trustworthy execution boundary is available for
    running untrusted, LLM-generated code, before SandboxRunner.run_command
    is ever invoked.

    This is a CONFIGURATION check, not proof of isolation. shell=False, the
    command allowlist (validate_command), isolated_workspace()'s disposable
    temp-dir copy, and get_sandbox_env()'s credential scrubbing are real,
    useful hardening, but none of them are an OS/container execution
    boundary - the code they run still executes as the same OS user as the
    server, with no container, chroot, cgroup, seccomp filter, or network
    namespace. The only backend this codebase actually implements today is
    that bare local subprocess. SANDBOX_EXECUTION_BACKEND makes that fact an
    explicit, inspectable configuration state instead of an implicit
    default, and ties it to AUTH_MODE and ENVIRONMENT so a production
    deployment can never silently end up running generated code unsandboxed.

    Recognized SANDBOX_EXECUTION_BACKEND values (case-insensitive):
    - unset / "" / "none": no backend explicitly configured. In production
      (AUTH_MODE=production, ENVIRONMENT=production, or dev auth fallback disabled),
      this fails closed. Outside production - the existing dev/test default -
      it resolves to "local" so local development and the existing test suite
      keep working without every fixture needing to opt in individually.
    - "local": the existing bare-subprocess SandboxRunner path, explicitly.
      Never available in production, regardless of this setting - only
      running outside production mode makes it available.
    - "docker_remote", "docker", "remote": remote execution service (sandbox_worker)
      running hardened Docker containers. Requires SANDBOX_WORKER_URL and
      SANDBOX_WORKER_AUTH_TOKEN (or WORKER_AUTH_TOKEN).
    - anything else: names a backend this codebase does not implement yet
      (e.g. "kubernetes", "microvm") - always fails closed rather than
      silently falling through to "local".
    """
    from backend.security.auth import AuthMode
    from backend.security.tenant import tenant_manager

    auth_mode_env = os.getenv("AUTH_MODE", "").strip().lower()
    env_name = os.getenv("ENVIRONMENT", "").strip().lower()

    # Contradictory configuration detection: e.g. ENVIRONMENT=production with AUTH_MODE=development
    if env_name == "production" and auth_mode_env == "development":
        return SandboxCapability(
            False,
            "contradictory",
            "CONTRADICTORY_CONFIG: ENVIRONMENT is 'production' but AUTH_MODE is 'development'; "
            "refusing to execute under ambiguous security posture.",
        )

    is_production = (
        auth_mode_env == "production"
        or env_name == "production"
        or tenant_manager.auth_mode == AuthMode.PRODUCTION
        or not tenant_manager.dev_auth_fallback
    )

    backend_name = os.getenv("SANDBOX_EXECUTION_BACKEND", "").strip().lower()

    if is_demo_sandbox_enabled() and backend_name in ("", "none", "local", "demo_local"):
        if target_workspace is not None and not is_authorized_demo_workspace(target_workspace):
            return SandboxCapability(
                False,
                "demo_local",
                "DEMO_SANDBOX_FORBIDDEN_PATH: DEMO_SANDBOX_MODE strictly restricts execution "
                "to bundled demo_repos/ workspaces; arbitrary paths or external clones are rejected.",
            )
        return SandboxCapability(
            True,
            "demo_local",
            "Restricted demo sandbox enabled (execution strictly limited to bundled demo_repos/).",
        )

    if backend_name in ("", "none"):
        if is_production:
            return SandboxCapability(
                False,
                "none",
                "SANDBOX_NOT_CONFIGURED: no SANDBOX_EXECUTION_BACKEND is configured for this "
                "production deployment; refusing to execute generated code unsandboxed.",
            )
        backend_name = "local"

    if backend_name == "local":
        if is_production:
            return SandboxCapability(
                False,
                "local",
                "LOCAL_BACKEND_FORBIDDEN_IN_PRODUCTION: the local subprocess backend has no "
                "OS-level isolation and is a development-only sandbox execution path; it must "
                "never run in production.",
            )
        return SandboxCapability(
            True,
            "local",
            "Development/test-only local subprocess execution explicitly enabled "
            "(AUTH_MODE/ENVIRONMENT is not 'production').",
        )

    if backend_name in ("docker_remote", "docker", "remote"):
        worker_url = os.getenv("SANDBOX_WORKER_URL", "").strip()
        auth_token = (os.getenv("SANDBOX_WORKER_AUTH_TOKEN") or os.getenv("WORKER_AUTH_TOKEN", "")).strip()
        if not worker_url:
            return SandboxCapability(
                False,
                "docker_remote",
                f"SANDBOX_WORKER_URL_MISSING: SANDBOX_EXECUTION_BACKEND is '{backend_name}' but "
                "SANDBOX_WORKER_URL is not configured; refusing execution.",
            )
        tenant_secret = (os.getenv("SANDBOX_WORKER_TENANT_SIGNING_SECRET") or os.getenv("TENANT_SIGNING_SECRET", "")).strip()
        if not auth_token:
            return SandboxCapability(
                False,
                "docker_remote",
                f"SANDBOX_WORKER_AUTH_TOKEN_MISSING: SANDBOX_EXECUTION_BACKEND is '{backend_name}' but "
                "neither SANDBOX_WORKER_AUTH_TOKEN nor WORKER_AUTH_TOKEN is configured; refusing execution.",
            )
        if is_production and not tenant_secret:
            return SandboxCapability(
                False,
                "docker_remote",
                f"TENANT_SIGNING_SECRET_MISSING: SANDBOX_EXECUTION_BACKEND is '{backend_name}' in production "
                "but neither SANDBOX_WORKER_TENANT_SIGNING_SECRET nor TENANT_SIGNING_SECRET is configured; refusing execution.",
            )
        return SandboxCapability(
            True,
            "docker_remote",
            f"Configured remote sandbox worker at {worker_url}.",
        )

    return SandboxCapability(
        False,
        backend_name,
        f"SANDBOX_BACKEND_NOT_IMPLEMENTED: '{backend_name}' is not a supported execution backend; "
        "refusing to execute generated code.",
    )


@contextlib.contextmanager
def isolated_workspace(source_dir: str):
    """
    Creates an ephemeral copy of a workspace directory for sandboxed test execution.
    Automatically cleans up the temporary directory upon exit.
    """
    temp_dir = tempfile.mkdtemp(prefix="agy_sandbox_")
    propagate_demo = is_demo_sandbox_enabled() and is_authorized_demo_workspace(source_dir)
    if propagate_demo:
        authorize_demo_workspace(temp_dir)
    try:
        if os.path.exists(source_dir):
            shutil.copytree(source_dir, temp_dir, dirs_exist_ok=True)
        yield temp_dir
    finally:
        if propagate_demo:
            revoke_demo_workspace(temp_dir)
        shutil.rmtree(temp_dir, ignore_errors=True)


def parse_pytest_summary(stdout: str) -> Tuple[int, int]:
    """
    Parses pytest stdout to extract passed and failed test counts.
    """
    passed = 0
    failed = 0
    lines = stdout.splitlines()

    for line in reversed(lines):
        # Match lines like "=== 2 failed, 41 passed, 1 warning in 1.23s ==="
        if "in" in line and ("passed" in line or "failed" in line):
            passed_match = re.search(r"(\d+)\s+passed", line)
            if passed_match:
                passed = int(passed_match.group(1))

            failed_match = re.search(r"(\d+)\s+failed", line)
            if failed_match:
                failed = int(failed_match.group(1))
            break

    return passed, failed


def extract_failures_and_errors(stdout: str) -> Optional[str]:
    """
    Extracts concise failure traceback and errors sections from pytest output.
    """
    lines = stdout.splitlines()
    captured_lines = []
    capture = False

    for line in lines:
        is_header = line.startswith("===") and line.endswith("===")
        if is_header and ("FAILURES" in line or "ERRORS" in line):
            capture = True
            captured_lines.append(line)
            continue

        if capture:
            # Stop if we hit test summary or summary lines
            if is_header and (
                "short test summary info" in line
                or "passed" in line
                or "failed" in line
                or "warnings" in line
                or "error" in line
            ):
                break
            captured_lines.append(line)

    if captured_lines:
        return "\n".join(captured_lines)
    return None


class SandboxRunner:
    """
    An isolated sandbox runner that secure-executes command suites.
    """

    @staticmethod
    def _terminate_safely(proc: subprocess.Popen) -> Tuple[str, str]:
        """
        Terminates a subprocess and its complete process group, waiting a bounded
        grace period before escalating to SIGKILL. Always waits with bounded pipe
        drains so it never hangs indefinitely or leaves orphan processes.
        """
        stdout_buf: str = ""
        stderr_buf: str = ""

        def _send_signal(sig: int) -> None:
            if os.name != "nt":
                is_pg_leader = getattr(proc, "_is_pg_leader", False)
                if not is_pg_leader:
                    try:
                        is_pg_leader = (os.getpgid(proc.pid) == proc.pid)
                    except (ProcessLookupError, PermissionError, OSError):
                        is_pg_leader = False

                if is_pg_leader:
                    try:
                        os.killpg(proc.pid, sig)
                        return
                    except (ProcessLookupError, PermissionError, OSError):
                        pass

            try:
                if sig == _SIGKILL:
                    proc.kill()
                else:
                    proc.terminate()
            except (ProcessLookupError, PermissionError, OSError):
                pass

        # Step 1: Send graceful termination signal (SIGTERM)
        _send_signal(_SIGTERM)

        # Step 2: Bounded drain during grace period
        try:
            out, err = proc.communicate(timeout=_TERMINATE_GRACE_SECONDS)
            if out:
                stdout_buf = out
            if err:
                stderr_buf = err
            return stdout_buf, stderr_buf
        except subprocess.TimeoutExpired as exc:
            if exc.stdout:
                stdout_buf = exc.stdout if isinstance(exc.stdout, str) else exc.stdout.decode("utf-8", errors="replace")
            if exc.stderr:
                stderr_buf = exc.stderr if isinstance(exc.stderr, str) else exc.stderr.decode("utf-8", errors="replace")

        # Step 3: Escalate to force kill (SIGKILL)
        _send_signal(_SIGKILL)

        # Step 4: Bounded drain after SIGKILL
        try:
            out, err = proc.communicate(timeout=2.0)
            if out:
                stdout_buf = out
            if err:
                stderr_buf = err
            return stdout_buf, stderr_buf
        except subprocess.TimeoutExpired as exc:
            if exc.stdout:
                stdout_buf = exc.stdout if isinstance(exc.stdout, str) else exc.stdout.decode("utf-8", errors="replace")
            if exc.stderr:
                stderr_buf = exc.stderr if isinstance(exc.stderr, str) else exc.stderr.decode("utf-8", errors="replace")

        # Step 5: Close pipe descriptors explicitly to prevent hanging on inherited descriptors
        if proc.stdout and not proc.stdout.closed:
            try:
                proc.stdout.close()
            except Exception:
                pass
        if proc.stderr and not proc.stderr.closed:
            try:
                proc.stderr.close()
            except Exception:
                pass

        # Step 6: Bounded final wait
        try:
            proc.wait(timeout=1.0)
        except Exception:
            pass

        return stdout_buf, stderr_buf

    @staticmethod
    def run_command(
        cmd: List[str],
        cwd: str,
        timeout: float = 30.0,
        allow_network: bool = False,
        cancel_check: Optional[Callable[[], bool]] = None,
        tenant_id: Optional[str] = None,
        execution_id: Optional[str] = None,
    ) -> TestExecutionResult:
        """
        Runs `cmd` under the sandbox allowlist and environment, polling for
        completion so a cancellation request (checked via `cancel_check`)
        can terminate the process instead of only a fixed timeout. Uses
        Popen rather than subprocess.run specifically so the process can be
        signaled mid-execution - shell=False and the command allowlist are
        unchanged from before.
        """
        # Validate command against the allowlist
        validate_command(cmd)

        # Enforce sandbox capability preflight before invoking any host subprocess
        capability = check_sandbox_capability(target_workspace=cwd)
        if not capability.available:
            return TestExecutionResult(
                success=False,
                exit_code=-1,
                passed_count=0,
                failed_count=0,
                stdout="",
                stderr=capability.reason,
                duration_seconds=0.0,
                error_summary=f"BLOCKED_BY_SANDBOX_UNAVAILABLE: {capability.reason}",
            )

        if capability.backend == "docker_remote":
            from backend.security.tenant import tenant_manager
            from backend.security.auth import AuthMode
            auth_mode_env = os.getenv("AUTH_MODE", "").strip().lower()
            env_name = os.getenv("ENVIRONMENT", "").strip().lower()
            is_production = (
                auth_mode_env == "production"
                or env_name == "production"
                or tenant_manager.auth_mode == AuthMode.PRODUCTION
                or not tenant_manager.dev_auth_fallback
            )
            clean_tenant = tenant_id.strip() if isinstance(tenant_id, str) else None
            if is_production and (not clean_tenant or clean_tenant.lower() == "default"):
                reason = "TENANT_IDENTITY_REQUIRED: production remote execution requires an authenticated, non-default organization/tenant identity."
                return TestExecutionResult(
                    success=False,
                    exit_code=-1,
                    passed_count=0,
                    failed_count=0,
                    stdout="",
                    stderr=reason,
                    duration_seconds=0.0,
                    error_summary=reason,
                )

            from backend.sandbox.remote_client import SandboxRemoteClient
            client = SandboxRemoteClient()
            return client.execute(
                cmd=cmd,
                cwd=cwd,
                timeout=timeout,
                cancel_check=cancel_check,
                tenant_id=clean_tenant or tenant_id,
                execution_id=execution_id,
            )

        env = get_sandbox_env(allow_network=allow_network)
        start_time = time.time()

        try:
            popen_kwargs = {
                "cwd": cwd,
                "env": env,
                "stdout": subprocess.PIPE,
                "stderr": subprocess.PIPE,
                "text": True,
                "shell": False,
            }
            if os.name != "nt":
                popen_kwargs["start_new_session"] = True

            proc = subprocess.Popen(cmd, **popen_kwargs)
            if os.name != "nt":
                proc._is_pg_leader = True
        except Exception as e:
            duration = time.time() - start_time
            return TestExecutionResult(
                success=False,
                exit_code=-1,
                passed_count=0,
                failed_count=0,
                stdout="",
                stderr=str(e),
                duration_seconds=duration,
                error_summary=str(e),
            )

        cancelled = False
        timed_out = False
        stdout = stderr = ""
        try:
            while True:
                try:
                    stdout, stderr = proc.communicate(timeout=_POLL_INTERVAL_SECONDS)
                    break
                except subprocess.TimeoutExpired as exc:
                    if exc.stdout:
                        stdout = exc.stdout if isinstance(exc.stdout, str) else exc.stdout.decode("utf-8", errors="replace")
                    if exc.stderr:
                        stderr = exc.stderr if isinstance(exc.stderr, str) else exc.stderr.decode("utf-8", errors="replace")

                    # If the main process has already exited, any lingering open pipes
                    # are from inherited/detached child processes. Terminate them safely.
                    if proc.poll() is not None:
                        term_out, term_err = SandboxRunner._terminate_safely(proc)
                        stdout = stdout or term_out
                        stderr = stderr or term_err
                        break

                    elapsed = time.time() - start_time
                    if elapsed > timeout:
                        timed_out = True
                        term_out, term_err = SandboxRunner._terminate_safely(proc)
                        stdout = stdout or term_out
                        stderr = stderr or term_err
                        break
                    if cancel_check is not None and cancel_check():
                        cancelled = True
                        term_out, term_err = SandboxRunner._terminate_safely(proc)
                        stdout = stdout or term_out
                        stderr = stderr or term_err
                        break
                    continue
        finally:
            # Belt-and-suspenders: never return with the process still
            # alive, whatever exit path was taken above.
            if proc.poll() is None:
                term_out, term_err = SandboxRunner._terminate_safely(proc)
                stdout = stdout or term_out
                stderr = stderr or term_err

        duration = time.time() - start_time
        stdout = stdout or ""
        stderr = stderr or ""
        exit_code = proc.returncode if proc.returncode is not None else -1

        if cancelled:
            return TestExecutionResult(
                success=False,
                exit_code=-1,
                passed_count=0,
                failed_count=0,
                stdout=stdout,
                stderr=stderr,
                duration_seconds=duration,
                error_summary="Cancelled by user request.",
            )

        if timed_out:
            return TestExecutionResult(
                success=False,
                exit_code=-1,
                passed_count=0,
                failed_count=0,
                stdout=stdout,
                stderr=stderr,
                duration_seconds=duration,
                error_summary=f"Timeout expired after {timeout} seconds.",
            )

        # Extract metrics
        passed_count, failed_count = parse_pytest_summary(stdout)
        error_summary = extract_failures_and_errors(stdout)

        # Fallback if no pytest failures block is parsed but code is non-zero
        if not error_summary and exit_code != 0:
            error_summary = stderr.strip() or stdout.strip()
            if len(error_summary) > 500:
                error_summary = error_summary[:500] + "... [truncated]"

        success = exit_code == 0

        return TestExecutionResult(
            success=success,
            exit_code=exit_code,
            passed_count=passed_count,
            failed_count=failed_count,
            stdout=stdout,
            stderr=stderr,
            duration_seconds=duration,
            error_summary=error_summary if error_summary else None,
        )
