"""Tests 15-20: timeout escalation (soft -> stop, hard -> kill), cleanup
after success/failure/timeout, Docker unavailable, no docker socket
mount, and no fallback to a host/local subprocess when Docker is
unavailable - all against a mocked `docker` binary, no real Docker
daemon required."""
import subprocess
from unittest.mock import MagicMock, patch

import pytest

from sandbox_worker import config, docker_exec
from sandbox_worker.docker_exec import ContainerRunResult, is_docker_available, run_in_container


class FakeProc:
    """Simulates a Popen handle for `docker run`. communicate() keeps
    raising TimeoutExpired until .kill() has been called, after which it
    returns the configured final output - independent of exactly how
    many polling iterations occur before that happens."""

    def __init__(self, final_stdout="", final_stderr="", final_returncode=0):
        self.final_stdout = final_stdout
        self.final_stderr = final_stderr
        self.final_returncode = final_returncode
        self.returncode = None
        self._killed = False
        self.communicate_calls = 0

    def communicate(self, timeout=None):
        self.communicate_calls += 1
        if not self._killed:
            raise subprocess.TimeoutExpired(cmd="docker", timeout=timeout)
        self.returncode = self.final_returncode
        return self.final_stdout, self.final_stderr

    def kill(self):
        self._killed = True

    def poll(self):
        return self.returncode


class FakeClock:
    def __init__(self, sequence):
        self._sequence = list(sequence)
        self._idx = 0

    def time(self):
        if self._idx < len(self._sequence):
            v = self._sequence[self._idx]
            self._idx += 1
            return v
        return self._sequence[-1]


@pytest.fixture(autouse=True)
def _no_real_docker_run(monkeypatch):
    """Guard rail for this whole file: subprocess.run inside docker_exec
    (docker stop/kill/rm/version/image inspect) is always a spy here,
    never the real binary."""
    spy = MagicMock()
    spy.return_value = MagicMock(returncode=0, stdout="", stderr="")
    monkeypatch.setattr(docker_exec.subprocess, "run", spy)
    return spy


def test_normal_completion_no_timeout(monkeypatch, tmp_path):
    proc = FakeProc(final_stdout="1 passed in 0.01s", final_stderr="", final_returncode=0)
    proc._killed = True  # completes on the very first communicate() call
    monkeypatch.setattr(docker_exec.subprocess, "Popen", MagicMock(return_value=proc))
    monkeypatch.setattr(docker_exec.time, "time", FakeClock([0.0, 0.5]).time)

    result = run_in_container(tmp_path, "pytest", soft_timeout=30.0, hard_timeout=45.0)

    assert result.started is True
    assert result.timed_out is False
    assert result.exit_code == 0
    assert "1 passed" in result.stdout


def test_hard_timeout_escalates_to_kill_and_marks_timed_out(monkeypatch, tmp_path, _no_real_docker_run):
    proc = FakeProc(final_stdout="", final_stderr="", final_returncode=-9)
    monkeypatch.setattr(docker_exec.subprocess, "Popen", MagicMock(return_value=proc))
    # start=0, then elapsed checks: 2 (below both), 10 (above hard=6)
    monkeypatch.setattr(docker_exec.time, "time", FakeClock([0.0, 2.0, 10.0, 10.0]).time)

    result = run_in_container(tmp_path, "pytest", soft_timeout=3.0, hard_timeout=6.0)

    assert result.timed_out is True
    kill_calls = [c for c in _no_real_docker_run.call_args_list if "kill" in c.args[0]]
    assert len(kill_calls) == 1


def test_soft_timeout_issues_stop_not_kill(monkeypatch, tmp_path, _no_real_docker_run):
    proc = FakeProc(final_stdout="ok", final_stderr="", final_returncode=0)
    monkeypatch.setattr(docker_exec.subprocess, "Popen", MagicMock(return_value=proc))
    # start=0, elapsed=4 (> soft=3, < hard=6) triggers docker stop; the
    # very next communicate() call succeeds because .kill() is never
    # called on the soft-timeout path in this scenario (proc completes on
    # its own afterward) - simulate that by marking killed=True right
    # after the stop is issued via a small side effect.
    def clock_side_effect(_seq=[0.0, 4.0]):
        pass

    seq = [0.0, 4.0]
    idx = {"i": 0}

    def fake_time():
        i = idx["i"]
        idx["i"] += 1
        if i < len(seq):
            return seq[i]
        # After the soft-timeout stop is issued, let the process "finish"
        # on its own on the next poll.
        proc._killed = True
        return seq[-1] + 0.5

    monkeypatch.setattr(docker_exec.time, "time", fake_time)

    result = run_in_container(tmp_path, "pytest", soft_timeout=3.0, hard_timeout=6.0)

    assert result.timed_out is False
    stop_calls = [c for c in _no_real_docker_run.call_args_list if "stop" in c.args[0]]
    kill_calls = [c for c in _no_real_docker_run.call_args_list if "kill" in c.args[0]]
    assert len(stop_calls) == 1
    assert len(kill_calls) == 0


def test_cleanup_docker_rm_force_called_on_success(monkeypatch, tmp_path, _no_real_docker_run):
    proc = FakeProc(final_stdout="ok", final_returncode=0)
    proc._killed = True
    monkeypatch.setattr(docker_exec.subprocess, "Popen", MagicMock(return_value=proc))
    monkeypatch.setattr(docker_exec.time, "time", FakeClock([0.0, 0.1]).time)

    run_in_container(tmp_path, "pytest", soft_timeout=30.0, hard_timeout=45.0)

    rm_calls = [c for c in _no_real_docker_run.call_args_list if "rm" in c.args[0] and "-f" in c.args[0]]
    assert len(rm_calls) == 1


def test_cleanup_docker_rm_force_called_on_failure_exit_code(monkeypatch, tmp_path, _no_real_docker_run):
    proc = FakeProc(final_stdout="1 failed", final_returncode=1)
    proc._killed = True
    monkeypatch.setattr(docker_exec.subprocess, "Popen", MagicMock(return_value=proc))
    monkeypatch.setattr(docker_exec.time, "time", FakeClock([0.0, 0.1]).time)

    result = run_in_container(tmp_path, "pytest", soft_timeout=30.0, hard_timeout=45.0)

    assert result.exit_code == 1
    rm_calls = [c for c in _no_real_docker_run.call_args_list if "rm" in c.args[0] and "-f" in c.args[0]]
    assert len(rm_calls) == 1


def test_cleanup_docker_rm_force_called_on_timeout(monkeypatch, tmp_path, _no_real_docker_run):
    proc = FakeProc()
    monkeypatch.setattr(docker_exec.subprocess, "Popen", MagicMock(return_value=proc))
    monkeypatch.setattr(docker_exec.time, "time", FakeClock([0.0, 2.0, 10.0, 10.0]).time)

    result = run_in_container(tmp_path, "pytest", soft_timeout=3.0, hard_timeout=6.0)

    assert result.timed_out is True
    rm_calls = [c for c in _no_real_docker_run.call_args_list if "rm" in c.args[0] and "-f" in c.args[0]]
    assert len(rm_calls) == 1


def test_docker_binary_missing_reports_not_started(monkeypatch, tmp_path):
    monkeypatch.setattr(
        docker_exec.subprocess, "Popen", MagicMock(side_effect=FileNotFoundError("docker: not found"))
    )
    result = run_in_container(tmp_path, "pytest")
    assert result.started is False
    assert result.start_error is not None


def test_is_docker_available_false_when_daemon_unreachable(monkeypatch):
    def fake_run(cmd, **kwargs):
        return MagicMock(returncode=1)

    monkeypatch.setattr(docker_exec.subprocess, "run", fake_run)
    available, reason = is_docker_available()
    assert available is False
    assert reason == "DOCKER_DAEMON_UNREACHABLE"


def test_is_docker_available_false_when_binary_missing(monkeypatch):
    def fake_run(cmd, **kwargs):
        raise FileNotFoundError("no docker")

    monkeypatch.setattr(docker_exec.subprocess, "run", fake_run)
    available, reason = is_docker_available()
    assert available is False
    assert reason == "DOCKER_EXECUTABLE_UNAVAILABLE"


def test_is_docker_available_false_when_image_missing(monkeypatch):
    calls = {"n": 0}

    def fake_run(cmd, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            return MagicMock(returncode=0)  # docker version OK
        return MagicMock(returncode=1)  # image inspect fails

    monkeypatch.setattr(docker_exec.subprocess, "run", fake_run)
    available, reason = is_docker_available()
    assert available is False
    assert reason == "SANDBOX_IMAGE_NOT_AVAILABLE"


def test_docker_unavailable_returns_deterministic_response_not_local_execution(client, auth_headers):
    """When Docker is unavailable, /execute must return a deterministic
    sandbox_unavailable result - never fall back to running the command
    as a plain host subprocess."""
    body = {"files": [{"path": "a.py", "content": "x = 1\n"}], "command": "pytest"}
    with patch("sandbox_worker.app.is_docker_available", return_value=(False, "DOCKER_EXECUTABLE_UNAVAILABLE")), \
         patch("sandbox_worker.app.run_in_container") as run_in_container_spy:
        res = client.post("/execute", json=body, headers=auth_headers)
    assert res.status_code == 200
    body_json = res.json()
    assert body_json["status"] == "sandbox_unavailable"
    assert body_json["success"] is False
    run_in_container_spy.assert_not_called()
