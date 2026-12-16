"""
Docker container lifecycle for the sandbox worker: build the hardened
`docker run` invocation, launch it, enforce the soft/hard timeout
escalation, and guarantee cleanup.

Mirrors the poll-loop / terminate-then-kill pattern already established
in backend/sandbox/runner.py's SandboxRunner.run_command (subprocess.
Popen, poll via a short communicate() timeout, escalate on a deadline),
applied at the container level (docker stop / docker kill / docker rm -f)
instead of the OS-process level (terminate/kill) - intentionally similar
in shape so the pattern is recognizable to a future reader of either
module.
"""
import subprocess
import threading
import time
import uuid
from enum import Enum
from pathlib import Path
from typing import Callable, Dict, List, NamedTuple, Optional, Set, Tuple

from sandbox_worker import config
from sandbox_worker.env_policy import build_container_env

# The fixed, closed mapping from a SandboxCommand enum value to the exact
# argument list executed inside the container. The client never supplies
# a command string or arguments directly - only ever this enum name.
COMMAND_MAP = {
    "pytest": ["python", "-m", "pytest"],
    "lint": ["ruff", "check", "."],
    "typecheck": ["mypy", "--ignore-missing-imports", "."],
}


class ContainerRunResult(NamedTuple):
    started: bool  # False only if the `docker` binary itself could not be invoked at all
    timed_out: bool
    exit_code: int
    stdout: str
    stderr: str
    duration_seconds: float
    start_error: Optional[str] = None


def is_docker_available() -> Tuple[bool, str]:
    """Cheap, fast checks used by /health and as a per-request execution
    preflight. Never a substitute for the per-run timeout/cleanup
    guarantees in run_in_container() below."""
    try:
        result = subprocess.run(
            ["docker", "version", "--format", "{{.Server.Version}}"],
            capture_output=True, text=True, timeout=5,
        )
        if result.returncode != 0:
            return False, "DOCKER_DAEMON_UNREACHABLE"
    except (OSError, subprocess.TimeoutExpired):
        return False, "DOCKER_EXECUTABLE_UNAVAILABLE"

    try:
        result = subprocess.run(
            ["docker", "image", "inspect", config.SANDBOX_IMAGE],
            capture_output=True, text=True, timeout=5,
        )
        if result.returncode != 0:
            return False, "SANDBOX_IMAGE_NOT_AVAILABLE"
    except (OSError, subprocess.TimeoutExpired):
        return False, "SANDBOX_IMAGE_CHECK_FAILED"

    return True, "healthy"


def build_docker_run_argv(
    container_name: str,
    workspace_dir: Path,
    command_args: List[str],
    labels: Optional[Dict[str, str]] = None,
) -> List[str]:
    """Builds the exact `docker run` invocation as a plain argument list
    (never a shell string). A standalone function so tests can assert on
    the constructed command directly - including the negative assertions
    (no docker.sock mount, no --privileged, no --network=host) - without
    needing a real Docker daemon.

    Intentionally excludes:
    - any bind mount other than the one per-run workspace directory
    - /var/run/docker.sock, under any circumstance
    - --privileged, --network=host, or any other privilege-escalating flag
    - inherited host environment variables (see env_policy.build_container_env)
    """
    env_flags = []
    for key, value in build_container_env().items():
        env_flags.extend(["-e", f"{key}={value}"])

    label_flags = []
    if labels:
        for k, v in labels.items():
            label_flags.extend(["--label", f"{k}={v}"])

    return [
        "docker", "run",
        "--name", container_name,
        "--rm",
        "--network=none",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges",
        "--read-only",
        f"--pids-limit={config.PIDS_LIMIT}",
        f"--memory={config.MEMORY_MB}m",
        f"--cpus={config.CPUS}",
        "--tmpfs", "/tmp:size=64m",
        "-v", f"{workspace_dir}:/workspace:rw",
        "-w", "/workspace",
        "-u", config.CONTAINER_USER,
        *label_flags,
        *env_flags,
        config.SANDBOX_IMAGE,
        *command_args,
    ]


class ContainerInspectionResult(str, Enum):
    ABSENT = "absent"
    PRESENT = "present"
    UNAVAILABLE = "unavailable"


def inspect_container_presence(name: Optional[str], timeout: float = 3.0) -> ContainerInspectionResult:
    """
    Authoritatively checks container presence via docker inspect.
    Fails closed: missing identity or daemon unreachable returns UNAVAILABLE.
    Returns ABSENT only if daemon explicitly reports no such container.
    """
    if not name or not isinstance(name, str) or not name.strip():
        return ContainerInspectionResult.UNAVAILABLE

    try:
        result = subprocess.run(
            ["docker", "inspect", name.strip()],
            capture_output=True, text=True, timeout=timeout,
        )
    except (OSError, subprocess.TimeoutExpired):
        return ContainerInspectionResult.UNAVAILABLE

    if result.returncode == 0:
        return ContainerInspectionResult.PRESENT

    combined = f"{(result.stderr or '').lower()} {(result.stdout or '').lower()}"
    if "no such object" in combined or "no such container" in combined or "error: no such" in combined:
        return ContainerInspectionResult.ABSENT

    return ContainerInspectionResult.UNAVAILABLE


def is_container_running(name: str) -> bool:
    """Checks if container is currently running via docker inspect."""
    try:
        result = subprocess.run(
            ["docker", "inspect", "-f", "{{.State.Running}}", name],
            capture_output=True, text=True, timeout=3,
        )
        return result.returncode == 0 and result.stdout.strip().lower() == "true"
    except Exception:
        return False


def is_container_present(name: str) -> bool:
    """Checks if container exists (running, stopped, or created) via docker inspect.
    Fails closed: if daemon is unreachable or result is UNAVAILABLE, returns True
    so cleanup is not falsely assumed."""
    res = inspect_container_presence(name)
    if res == ContainerInspectionResult.ABSENT:
        return False
    # PRESENT or UNAVAILABLE both fail closed to True
    return True


def stop_and_remove_container(name: str, stop_timeout: int = 2) -> bool:
    """
    Terminates and removes a container using bounded stop/kill escalation,
    and strictly verifies that the container no longer exists.
    Returns True ONLY if container is confirmed absent; False if unconfirmed.
    """
    # 1. Graceful stop
    try:
        subprocess.run(
            ["docker", "stop", "--time", str(stop_timeout), name],
            capture_output=True, timeout=stop_timeout + 3,
        )
    except Exception:
        pass

    # 2. Force kill if still running
    if is_container_running(name):
        try:
            subprocess.run(["docker", "kill", name], capture_output=True, timeout=3)
        except Exception:
            pass

    # 3. Force remove
    try:
        subprocess.run(["docker", "rm", "-f", name], capture_output=True, timeout=3)
    except Exception:
        pass

    # 4. Final verification: container must not be present
    return not is_container_present(name)


_reaper_lock = threading.RLock()


def reap_execution_containers(execution_id: str) -> Tuple[int, List[str]]:
    """
    Discovers and force-removes all containers matching execution_id by deterministic name
    or by label 'org.agentic.execution_id={execution_id}'.
    Serialized via _reaper_lock to prevent concurrent reaper races.
    Returns (removed_count, removed_identifiers).
    """
    with _reaper_lock:
        removed = []
        det_name = f"sbxw-{execution_id}"
        try:
            rm_det = subprocess.run(["docker", "rm", "-f", det_name], capture_output=True, timeout=5)
            if rm_det.returncode == 0:
                removed.append(det_name)
        except Exception:
            pass

        # Query by label
        try:
            res = subprocess.run(
                ["docker", "ps", "-a", "--filter", f"label=org.agentic.execution_id={execution_id}", "--format", "{{.ID}}"],
                capture_output=True, text=True, timeout=5,
            )
            if res.returncode == 0 and res.stdout.strip():
                for cid in res.stdout.strip().splitlines():
                    cid = cid.strip()
                    if cid and cid not in removed:
                        rm_cid = subprocess.run(["docker", "rm", "-f", cid], capture_output=True, timeout=5)
                        if rm_cid.returncode == 0:
                            removed.append(cid)
        except Exception:
            pass

        return len(removed), removed


def reap_all_orphan_containers() -> Tuple[int, List[str]]:
    """
    Discovers and force-removes all orphan sandbox containers on the daemon
    by label 'org.agentic.execution_id' or prefix 'sbxw-'.
    Invoked during worker startup reconciliation.
    Serialized via _reaper_lock.
    Returns (removed_count, removed_identifiers).
    """
    with _reaper_lock:
        removed = []
        found_ids: set[str] = set()

        try:
            # Query by label
            res_lbl = subprocess.run(
                ["docker", "ps", "-a", "--filter", "label=org.agentic.execution_id", "--format", "{{.ID}}"],
                capture_output=True, text=True, timeout=5,
            )
            if res_lbl.returncode == 0 and res_lbl.stdout:
                for line in res_lbl.stdout.strip().splitlines():
                    if line.strip():
                        found_ids.add(line.strip())

            # Query by prefix name sbxw-
            res_name = subprocess.run(
                ["docker", "ps", "-a", "--filter", "name=^/sbxw-", "--format", "{{.ID}}"],
                capture_output=True, text=True, timeout=5,
            )
            if res_name.returncode == 0 and res_name.stdout:
                for line in res_name.stdout.strip().splitlines():
                    if line.strip():
                        found_ids.add(line.strip())
        except Exception:
            return 0, []

        for cid in found_ids:
            try:
                res_rm = subprocess.run(["docker", "rm", "-f", cid], capture_output=True, timeout=5)
                if res_rm.returncode == 0:
                    removed.append(cid)
            except Exception:
                pass

        return len(removed), removed



def _docker_stop(name: str) -> None:
    try:
        subprocess.run(["docker", "stop", "--time", "5", name], capture_output=True, timeout=10)
    except Exception:
        pass


def _docker_kill(name: str) -> None:
    try:
        subprocess.run(["docker", "kill", name], capture_output=True, timeout=10)
    except Exception:
        pass


def _docker_rm_force(name: str) -> None:
    """Always safe to call, even if the container is already gone (--rm
    already removed it, or it was never created) - idempotent cleanup,
    called unconditionally from a `finally` so a crash anywhere in this
    module's own logic can never leave a container behind."""
    try:
        subprocess.run(["docker", "rm", "-f", name], capture_output=True, timeout=10)
    except Exception:
        pass


def run_in_container(
    workspace_dir: Path,
    command: str,
    soft_timeout: Optional[float] = None,
    hard_timeout: Optional[float] = None,
    container_name: Optional[str] = None,
    cancel_event: Optional[threading.Event] = None,
    on_process_spawned: Optional[Callable[[subprocess.Popen, str], None]] = None,
    authorize_create: Optional[Callable[[str], bool]] = None,
    execution_id: Optional[str] = None,
) -> ContainerRunResult:
    """Runs `command` (a SandboxCommand.value) inside a fresh, single-use,
    hardened container bind-mounted to `workspace_dir`.

    Lifecycle: start -> poll -> soft timeout issues `docker stop`
    (graceful) -> hard timeout issues `docker kill` (forceful) -> a
    `docker rm -f` is issued unconditionally in a `finally`, regardless of
    which path was taken, so the container can never outlive this call.
    """
    command_args = COMMAND_MAP[command]
    soft_timeout = config.SOFT_TIMEOUT_SECONDS if soft_timeout is None else soft_timeout
    hard_timeout = config.HARD_TIMEOUT_SECONDS if hard_timeout is None else hard_timeout
    hard_timeout = max(hard_timeout, soft_timeout + 1.0)

    # Pre-launch cancellation gate: deterministic prevention of container spawn
    if cancel_event is not None and cancel_event.is_set():
        return ContainerRunResult(
            started=False, timed_out=False, exit_code=-1,
            stdout="", stderr="", duration_seconds=0.0,
            start_error="CANCELLED_BEFORE_LAUNCH",
        )

    if not container_name:
        container_name = f"sbxw-{uuid.uuid4().hex[:20]}"

    # Atomic create authorization handshake: ensure cancellation has not won
    if authorize_create is not None:
        if not authorize_create(container_name):
            return ContainerRunResult(
                started=False, timed_out=False, exit_code=-1,
                stdout="", stderr="", duration_seconds=0.0,
                start_error="CANCELLED_BEFORE_LAUNCH",
            )

    labels = {"org.agentic.execution_id": execution_id} if execution_id else None
    argv = build_docker_run_argv(container_name, workspace_dir, command_args, labels=labels)

    start = time.time()
    try:
        proc = subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, shell=False)
    except (OSError, FileNotFoundError) as e:
        return ContainerRunResult(
            started=False, timed_out=False, exit_code=-1,
            stdout="", stderr="", duration_seconds=0.0, start_error=str(e),
        )

    # Synchronize process spawn with registry
    if on_process_spawned:
        try:
            on_process_spawned(proc, container_name)
        except Exception:
            # If transition or registration fails (e.g. cancellation won during spawn)
            try:
                proc.kill()
                proc.communicate(timeout=2.0)
            except Exception:
                pass
            _docker_rm_force(container_name)
            return ContainerRunResult(
                started=True, timed_out=False, exit_code=-15,
                stdout="", stderr="CANCELLED", duration_seconds=time.time() - start,
            )

    stop_issued = False
    timed_out = False
    stdout = stderr = ""
    try:
        while True:
            # Check for cancellation signal
            if cancel_event is not None and cancel_event.is_set():
                try:
                    stdout, stderr = proc.communicate(timeout=2.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    try:
                        stdout, stderr = proc.communicate(timeout=2.0)
                    except Exception:
                        pass
                break

            try:
                stdout, stderr = proc.communicate(timeout=config.POLL_INTERVAL_SECONDS)
                break
            except subprocess.TimeoutExpired:
                elapsed = time.time() - start
                if elapsed > hard_timeout:
                    timed_out = True
                    _docker_kill(container_name)
                    try:
                        stdout, stderr = proc.communicate(timeout=5.0)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        try:
                            stdout, stderr = proc.communicate(timeout=2.0)
                        except Exception:
                            pass
                    break
                if elapsed > soft_timeout and not stop_issued:
                    stop_issued = True
                    _docker_stop(container_name)
                continue
    finally:
        # Belt-and-suspenders: unconditional, idempotent force-removal
        # regardless of which exit path above was taken.
        _docker_rm_force(container_name)

    duration = time.time() - start
    exit_code = proc.returncode if proc.returncode is not None else -1

    return ContainerRunResult(
        started=True,
        timed_out=timed_out,
        exit_code=exit_code,
        stdout=stdout or "",
        stderr=stderr or "",
        duration_seconds=duration,
    )
