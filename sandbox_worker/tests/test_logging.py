"""Logging discipline: only safe metadata (run UUID, file count, byte
count, command, duration, exit code, status) is ever logged - never
source code, stdout/stderr bodies, or the authorization header."""
import logging
from unittest.mock import patch

from sandbox_worker.docker_exec import ContainerRunResult


def test_source_code_never_appears_in_logs(client, auth_headers, caplog):
    secret_marker = "THIS_IS_TENANT_SOURCE_CODE_MARKER_98765"
    fake_result = ContainerRunResult(
        started=True, timed_out=False, exit_code=0,
        stdout=f"# {secret_marker} appeared in output too\n1 passed",
        stderr="", duration_seconds=0.01,
    )
    body = {"files": [{"path": "a.py", "content": f"x = '{secret_marker}'\n"}], "command": "pytest"}
    with caplog.at_level(logging.DEBUG, logger="sandbox_worker"), \
         patch("sandbox_worker.app.is_docker_available", return_value=(True, "healthy")), \
         patch("sandbox_worker.app.run_in_container", return_value=fake_result):
        client.post("/execute", json=body, headers=auth_headers)

    for record in caplog.records:
        assert secret_marker not in record.getMessage()


def test_authorization_header_value_never_appears_in_logs(client, caplog):
    body = {"files": [{"path": "a.py", "content": "x=1"}], "command": "pytest"}
    secret_token = "definitely-not-the-configured-token-99999"
    with caplog.at_level(logging.DEBUG, logger="sandbox_worker"):
        client.post("/execute", json=body, headers={"Authorization": f"Bearer {secret_token}"})
    for record in caplog.records:
        assert secret_token not in record.getMessage()


def test_run_completed_log_line_contains_only_safe_metadata(client, auth_headers, caplog):
    fake_result = ContainerRunResult(
        started=True, timed_out=False, exit_code=0, stdout="1 passed", stderr="", duration_seconds=0.05,
    )
    body = {"files": [{"path": "a.py", "content": "x=1"}], "command": "pytest"}
    with caplog.at_level(logging.INFO, logger="sandbox_worker"), \
         patch("sandbox_worker.app.is_docker_available", return_value=(True, "healthy")), \
         patch("sandbox_worker.app.run_in_container", return_value=fake_result):
        client.post("/execute", json=body, headers=auth_headers)

    completed_records = [r for r in caplog.records if "run_completed" in r.getMessage()]
    assert len(completed_records) == 1
    msg = completed_records[0].getMessage()
    assert "run_id=" in msg
    assert "command=" in msg
    assert "exit_code=" in msg
    assert "duration=" in msg
    assert "files=" in msg
    assert "bytes=" in msg
    assert "x=1" not in msg  # file content never in the log line
