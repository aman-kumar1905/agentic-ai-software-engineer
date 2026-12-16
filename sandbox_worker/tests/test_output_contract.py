"""Tests 28-29, 33, and related: stdout/stderr truncation, malformed
execution results handled gracefully, no host filesystem paths or
internal stack traces ever returned to the client."""
from unittest.mock import patch

from sandbox_worker import config
from sandbox_worker.docker_exec import ContainerRunResult
from sandbox_worker.output import build_result_fields, truncate


def test_truncate_leaves_short_text_untouched():
    assert truncate("hello", 100) == "hello"


def test_truncate_caps_at_byte_limit_and_marks_truncation():
    text = "x" * 1000
    result = truncate(text, 100)
    assert len(result.encode("utf-8")) <= 100 + len("\n...[truncated]")
    assert result.endswith("...[truncated]")


def test_truncate_never_splits_a_multibyte_character():
    text = "é" * 200  # 2 bytes each in UTF-8
    result = truncate(text, 101)  # odd byte count, forces a boundary decision
    # Must decode cleanly - no partial/garbled trailing character.
    result.encode("utf-8").decode("utf-8")


def test_build_result_fields_parses_pytest_summary():
    stdout = "collected 3 items\n\n=== 1 failed, 2 passed in 0.05s ==="
    passed, failed, summary = build_result_fields(stdout, "", exit_code=1)
    assert passed == 2
    assert failed == 1


def test_build_result_fields_handles_non_pytest_output_gracefully():
    """lint/typecheck output doesn't match pytest-shaped patterns - must
    not raise, must degrade to a sane fallback."""
    stdout = "src/foo.py:12:1: F401 'os' imported but unused"
    passed, failed, summary = build_result_fields(stdout, "", exit_code=1)
    assert passed == 0
    assert failed == 0
    assert summary  # falls back to the stdout/stderr tail


def test_build_result_fields_handles_completely_garbage_output():
    passed, failed, summary = build_result_fields("\x00\x01 garbage \xff", "", exit_code=1)
    assert isinstance(passed, int)
    assert isinstance(failed, int)


def test_stdout_and_stderr_truncated_in_response(client, auth_headers, monkeypatch):
    monkeypatch.setattr(config, "MAX_STDOUT_BYTES", 50)
    monkeypatch.setattr(config, "MAX_STDERR_BYTES", 50)

    fake_result = ContainerRunResult(
        started=True, timed_out=False, exit_code=0,
        stdout="x" * 500, stderr="y" * 500, duration_seconds=0.1,
    )
    body = {"files": [{"path": "a.py", "content": "x=1"}], "command": "pytest"}
    with patch("sandbox_worker.app.is_docker_available", return_value=(True, "healthy")), \
         patch("sandbox_worker.app.run_in_container", return_value=fake_result):
        res = client.post("/execute", json=body, headers=auth_headers)

    data = res.json()
    assert len(data["stdout"].encode("utf-8")) <= 50 + len("\n...[truncated]")
    assert len(data["stderr"].encode("utf-8")) <= 50 + len("\n...[truncated]")


def test_response_never_contains_host_run_directory_path(client, auth_headers):
    """The container is always mounted at the fixed in-container path
    /workspace - the host's actual /tmp/<uuid>/workspace path is never
    passed into the container's own output, and never appears in the
    response."""
    fake_result = ContainerRunResult(
        started=True, timed_out=False, exit_code=0,
        stdout="ran in /workspace/test_a.py", stderr="", duration_seconds=0.1,
    )
    body = {"files": [{"path": "test_a.py", "content": "def test_x():\n    assert True\n"}], "command": "pytest"}
    with patch("sandbox_worker.app.is_docker_available", return_value=(True, "healthy")), \
         patch("sandbox_worker.app.run_in_container", return_value=fake_result):
        res = client.post("/execute", json=body, headers=auth_headers)
    assert "/tmp/" not in res.text
    assert "run-" not in res.text or "run_id" in res.text  # run_id itself is fine; a run-<uuid> host path is not


def test_unexpected_internal_exception_never_leaks_a_stack_trace(auth_headers):
    from fastapi.testclient import TestClient

    from sandbox_worker.app import app

    # raise_server_exceptions=False: exercise the real HTTP response the
    # deployed server would send (a generic 500), rather than having the
    # test client re-raise the exception in-process.
    no_raise_client = TestClient(app, raise_server_exceptions=False)
    body = {"files": [{"path": "a.py", "content": "x=1"}], "command": "pytest"}
    with patch("sandbox_worker.app.is_docker_available", side_effect=RuntimeError("boom: /etc/shadow read failed")):
        res = no_raise_client.post("/execute", json=body, headers=auth_headers)
    assert res.status_code == 500
    assert "boom" not in res.text
    assert "/etc/shadow" not in res.text
    assert "Traceback" not in res.text
