import os
import signal
import sys
import time
import subprocess
import pytest
from backend.sandbox.runner import SandboxRunner


def test_successful_pytest_execution(tmp_path):
    """
    Test that a passing test suite yields success=True, exit_code=0, and correct pass counts.
    """
    test_file = tmp_path / "test_success.py"
    test_file.write_text(
        """def test_one():
    assert 1 == 1

def test_two():
    assert True
""",
        encoding="utf-8",
    )

    res = SandboxRunner.run_command(["python", "-m", "pytest", "test_success.py"], cwd=str(tmp_path))
    assert res.success is True
    assert res.exit_code == 0
    assert res.passed_count == 2
    assert res.failed_count == 0
    assert res.error_summary is None


def test_failed_pytest_execution(tmp_path):
    """
    Test that a failing test suite yields success=False, non-zero exit_code,
    correct failed counts, and captures tracebacks in error_summary.
    """
    test_file = tmp_path / "test_fail.py"
    test_file.write_text(
        """def test_pass():
    assert 1 == 1

def test_fail():
    assert 1 == 2
""",
        encoding="utf-8",
    )

    res = SandboxRunner.run_command(["python", "-m", "pytest", "test_fail.py"], cwd=str(tmp_path))
    assert res.success is False
    assert res.exit_code == 1
    assert res.passed_count == 1
    assert res.failed_count == 1
    assert res.error_summary is not None
    assert "test_fail" in res.error_summary
    assert "assert 1 == 2" in res.error_summary


def test_security_rejection_of_unapproved_commands():
    """
    Verify that unapproved executables or module flags raise PermissionError.
    """
    # 1. Blocked executables
    for cmd in [
        ["bash", "-c", "echo hello"],
        ["sh", "script.sh"],
        ["rm", "-rf", "/"],
        ["curl", "https://google.com"],
    ]:
        with pytest.raises(PermissionError) as exc_info:
            SandboxRunner.run_command(cmd, cwd=".")
        assert "not allowed" in str(exc_info.value)

    # 2. Blocked python modules
    for cmd in [
        ["python", "-m", "pip", "install", "requests"],
        ["python", "-m", "http.server"],
        ["python", "-c", "import os; os.system('echo dangerous')"],
    ]:
        with pytest.raises(PermissionError) as exc_info:
            SandboxRunner.run_command(cmd, cwd=".")
        assert "not allowed" in str(exc_info.value) or "python -m" in str(exc_info.value)


def test_execution_timeout_handling(tmp_path):
    """
    Verify that test runs exceeding the specified timeout are terminated
    and return a failure result with timeout error summary.
    """
    test_file = tmp_path / "test_timeout.py"
    test_file.write_text(
        """import time
def test_long():
    time.sleep(5)
    assert True
""",
        encoding="utf-8",
    )

    res = SandboxRunner.run_command(
        ["python", "-m", "pytest", "test_timeout.py"], cwd=str(tmp_path), timeout=1.0
    )
    assert res.success is False
    assert res.exit_code == -1
    assert "Timeout expired" in res.error_summary


def test_validate_command_permits_mypy_and_flags():
    """
    Verify that mypy executable, python -m mypy, and allowed flags pass validate_command,
    while unapproved flags are strictly rejected.
    """
    from backend.sandbox.runner import validate_command

    # Permitted mypy invocations
    validate_command(["mypy", "--ignore-missing-imports", "foo.py"])
    validate_command(["python", "-m", "mypy", "foo.py"])
    validate_command(["mypy", "--strict", "bar.py"])

    # Rejected unknown/dangerous flags
    with pytest.raises(PermissionError) as exc_info:
        validate_command(["mypy", "--dangerous-flag", "foo.py"])
    assert "not allowed" in str(exc_info.value)


@pytest.mark.skipif(os.name == "nt", reason="POSIX process group termination required")
def test_process_group_cleanup_on_timeout(tmp_path):
    """
    Verify that when execution times out, the entire process group including
    any detached grandchild processes are terminated.
    """
    pid_file = tmp_path / "grandchild.pid"
    test_file = tmp_path / "test_timeout_tree.py"
    test_file.write_text(
        f"""import os
import sys
import time
import subprocess

def test_spawns_grandchild():
    p = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(30)"],
    )
    with open(r'{pid_file}', 'w') as f:
        f.write(str(p.pid))
    time.sleep(10)
""",
        encoding="utf-8",
    )

    res = SandboxRunner.run_command(
        ["python", "-m", "pytest", "test_timeout_tree.py"],
        cwd=str(tmp_path),
        timeout=1.0,
    )
    assert res.success is False
    assert "Timeout expired" in (res.error_summary or "")

    assert pid_file.exists(), "Grandchild PID file was not created"
    grandchild_pid = int(pid_file.read_text().strip())

    try:
        deadline = time.time() + 3.0
        alive = True
        while time.time() < deadline:
            try:
                os.kill(grandchild_pid, 0)
                time.sleep(0.1)
            except ProcessLookupError:
                alive = False
                break
        assert not alive, f"Grandchild process {grandchild_pid} was not terminated on timeout"
    finally:
        try:
            os.kill(grandchild_pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass


@pytest.mark.skipif(os.name == "nt", reason="POSIX process group termination required")
def test_process_group_cleanup_on_cancellation(tmp_path):
    """
    Verify that when execution is cancelled via cancel_check, the entire process
    group including any detached grandchild processes are terminated.
    """
    pid_file = tmp_path / "grandchild.pid"
    test_file = tmp_path / "test_cancel_tree.py"
    test_file.write_text(
        f"""import os
import sys
import time
import subprocess

def test_spawns_grandchild():
    p = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(30)"],
    )
    with open(r'{pid_file}', 'w') as f:
        f.write(str(p.pid))
    time.sleep(10)
""",
        encoding="utf-8",
    )

    def should_cancel():
        return pid_file.exists()

    res = SandboxRunner.run_command(
        ["python", "-m", "pytest", "test_cancel_tree.py"],
        cwd=str(tmp_path),
        timeout=10.0,
        cancel_check=should_cancel,
    )
    assert res.success is False
    assert "Cancelled" in (res.error_summary or "")

    assert pid_file.exists(), "Grandchild PID file was not created"
    grandchild_pid = int(pid_file.read_text().strip())

    try:
        deadline = time.time() + 3.0
        alive = True
        while time.time() < deadline:
            try:
                os.kill(grandchild_pid, 0)
                time.sleep(0.1)
            except ProcessLookupError:
                alive = False
                break
        assert not alive, f"Grandchild process {grandchild_pid} was not terminated on cancellation"
    finally:
        try:
            os.kill(grandchild_pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass


@pytest.mark.skipif(os.name == "nt", reason="POSIX process group termination required")
def test_pipe_deadlock_prevention_on_inherited_stdout(tmp_path):
    """
    Verify that when a grandchild process inherits stdout and sleeps,
    the runner terminates the process group within a bounded timeout
    and does not hang waiting indefinitely for stdout EOF.
    """
    pid_file = tmp_path / "grandchild.pid"
    test_file = tmp_path / "test_stdout_leak.py"
    test_file.write_text(
        f"""import os
import sys
import time
import subprocess

def test_leak_stdout():
    p = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(15)"],
        stdout=sys.stdout,
    )
    with open(r'{pid_file}', 'w') as f:
        f.write(str(p.pid))
    time.sleep(10)
""",
        encoding="utf-8",
    )

    start = time.time()
    res = SandboxRunner.run_command(
        ["python", "-m", "pytest", "test_stdout_leak.py"],
        cwd=str(tmp_path),
        timeout=1.0,
    )
    elapsed = time.time() - start

    assert pid_file.exists(), "Grandchild PID file was not created"
    grandchild_pid = int(pid_file.read_text().strip())
    try:
        assert elapsed < 4.0, f"Execution hung on open pipe: elapsed {elapsed:.2f}s"
        assert res.success is False
    finally:
        try:
            os.kill(grandchild_pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass


@pytest.mark.skipif(os.name == "nt", reason="POSIX process group termination required")
def test_pipe_deadlock_prevention_on_inherited_stderr(tmp_path):
    """
    Verify that when a grandchild process inherits stderr and sleeps,
    the runner terminates the process group within a bounded timeout
    and does not hang waiting indefinitely for stderr EOF.
    """
    pid_file = tmp_path / "grandchild.pid"
    test_file = tmp_path / "test_stderr_leak.py"
    test_file.write_text(
        f"""import os
import sys
import time
import subprocess

def test_leak_stderr():
    p = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(15)"],
        stderr=sys.stderr,
    )
    with open(r'{pid_file}', 'w') as f:
        f.write(str(p.pid))
    time.sleep(10)
""",
        encoding="utf-8",
    )

    start = time.time()
    res = SandboxRunner.run_command(
        ["python", "-m", "pytest", "test_stderr_leak.py"],
        cwd=str(tmp_path),
        timeout=1.0,
    )
    elapsed = time.time() - start

    assert pid_file.exists(), "Grandchild PID file was not created"
    grandchild_pid = int(pid_file.read_text().strip())
    try:
        assert elapsed < 4.0, f"Execution hung on open pipe: elapsed {elapsed:.2f}s"
        assert res.success is False
    finally:
        try:
            os.kill(grandchild_pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass


def test_terminate_safely_handles_already_exited_process():
    """
    Verify that _terminate_safely handles a process that has already exited
    without raising ProcessLookupError or any exception.
    """
    proc = subprocess.Popen(
        [sys.executable, "-c", "import sys; sys.exit(0)"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    proc.wait()
    stdout, stderr = SandboxRunner._terminate_safely(proc)
    assert isinstance(stdout, str)
    assert isinstance(stderr, str)


def test_repeated_termination_calls_are_idempotent():
    """
    Verify that multiple consecutive calls to _terminate_safely on the same
    process are idempotent and safe.
    """
    proc = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(10)"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=(os.name != "nt"),
    )
    out1, err1 = SandboxRunner._terminate_safely(proc)
    out2, err2 = SandboxRunner._terminate_safely(proc)
    out3, err3 = SandboxRunner._terminate_safely(proc)
    assert isinstance(out1, str)
    assert isinstance(out2, str)
    assert isinstance(out3, str)


@pytest.mark.skipif(os.name == "nt", reason="POSIX process group termination required")
def test_process_group_escalates_to_sigkill_when_sigterm_ignored(tmp_path, monkeypatch):
    """
    Verify that when processes in the process group ignore SIGTERM,
    _terminate_safely escalates to SIGKILL and forcefully cleans up the tree.
    """
    import backend.sandbox.runner as runner_mod
    monkeypatch.setattr(runner_mod, "_TERMINATE_GRACE_SECONDS", 0.5)

    pid_file = tmp_path / "grandchild_sigkill.pid"
    code = f'''
import os, sys, time, subprocess, signal
signal.signal(signal.SIGTERM, signal.SIG_IGN)
g = subprocess.Popen([sys.executable, "-c", "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(30)"])
with open(r"{pid_file}", "w") as f:
    f.write(str(g.pid))
time.sleep(30)
'''
    proc = subprocess.Popen(
        [sys.executable, "-c", code],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    proc._is_pg_leader = True

    deadline = time.time() + 3.0
    while time.time() < deadline and not pid_file.exists():
        time.sleep(0.05)

    assert pid_file.exists(), "Grandchild PID file was not created"
    grandchild_pid = int(pid_file.read_text().strip())

    start = time.time()
    stdout, stderr = SandboxRunner._terminate_safely(proc)
    elapsed = time.time() - start

    assert elapsed < 3.0, f"Termination took too long ({elapsed:.2f}s)"

    try:
        dead = False
        deadline = time.time() + 2.0
        while time.time() < deadline:
            try:
                os.kill(grandchild_pid, 0)
                time.sleep(0.05)
            except ProcessLookupError:
                dead = True
                break
        assert dead, f"Grandchild process {grandchild_pid} survived SIGKILL escalation"
    finally:
        try:
            os.kill(grandchild_pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
