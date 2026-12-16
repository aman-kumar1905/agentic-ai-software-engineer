"""Tests 11-14: file count limit, file size limit, total workspace limit,
request size limit. Every limit is a hard ceiling a client can never
exceed regardless of what it requests."""
from unittest.mock import patch

from sandbox_worker import config


def test_file_count_limit_enforced(client, auth_headers, monkeypatch):
    monkeypatch.setattr(config, "MAX_FILES", 3)
    body = {
        "files": [{"path": f"f{i}.py", "content": "x=1"} for i in range(4)],
        "command": "pytest",
    }
    with patch("sandbox_worker.docker_exec.subprocess.Popen") as popen:
        res = client.post("/execute", json=body, headers=auth_headers)
    assert res.status_code == 400
    assert "FILE_COUNT_EXCEEDED" in res.json()["detail"]
    popen.assert_not_called()


def test_individual_file_size_limit_enforced(client, auth_headers, monkeypatch):
    monkeypatch.setattr(config, "MAX_FILE_BYTES", 100)
    body = {"files": [{"path": "big.py", "content": "x" * 200}], "command": "pytest"}
    with patch("sandbox_worker.docker_exec.subprocess.Popen") as popen:
        res = client.post("/execute", json=body, headers=auth_headers)
    assert res.status_code == 400
    assert "FILE_TOO_LARGE" in res.json()["detail"]
    popen.assert_not_called()


def test_total_workspace_size_limit_enforced(client, auth_headers, monkeypatch):
    monkeypatch.setattr(config, "MAX_FILE_BYTES", 1000)
    monkeypatch.setattr(config, "MAX_TOTAL_WORKSPACE_BYTES", 150)
    body = {
        "files": [
            {"path": "a.py", "content": "x" * 100},
            {"path": "b.py", "content": "x" * 100},
        ],
        "command": "pytest",
    }
    with patch("sandbox_worker.docker_exec.subprocess.Popen") as popen:
        res = client.post("/execute", json=body, headers=auth_headers)
    assert res.status_code == 400
    assert "WORKSPACE_TOO_LARGE" in res.json()["detail"]
    popen.assert_not_called()


def test_request_body_over_content_length_limit_rejected(client, auth_headers, monkeypatch):
    monkeypatch.setattr(config, "MAX_REQUEST_BODY_BYTES", 50)
    body = {"files": [{"path": "a.py", "content": "x" * 500}], "command": "pytest"}
    res = client.post("/execute", json=body, headers=auth_headers)
    assert res.status_code == 413


def test_a_client_cannot_configure_limits_above_hard_ceiling(monkeypatch):
    """Even if an operator misconfigures the environment, the effective
    limit can never exceed the module's hard ceiling."""
    monkeypatch.setenv("SANDBOX_WORKER_MAX_FILES", "999999")
    import importlib

    from sandbox_worker import config as cfg
    reloaded = importlib.reload(cfg)
    try:
        assert reloaded.MAX_FILES <= reloaded.HARD_MAX_FILES
    finally:
        importlib.reload(cfg)  # restore normal state for subsequent tests


def test_timeout_above_absolute_hard_ceiling_rejected_by_schema(client, auth_headers):
    body = {"files": [{"path": "a.py", "content": "x=1"}], "command": "pytest", "timeout_seconds": 999999}
    res = client.post("/execute", json=body, headers=auth_headers)
    assert res.status_code == 422


def test_timeout_request_clamped_to_configured_ceiling(client, auth_headers, monkeypatch):
    monkeypatch.setattr(config, "SOFT_TIMEOUT_SECONDS", 5.0)
    captured = {}

    def fake_run_in_container(workspace_dir, command, soft_timeout=None, hard_timeout=None):
        captured["soft_timeout"] = soft_timeout
        from sandbox_worker.docker_exec import ContainerRunResult
        return ContainerRunResult(started=True, timed_out=False, exit_code=0, stdout="1 passed in 0.01s", stderr="", duration_seconds=0.01)

    # Below the model's absolute hard bound (config.HARD_MAX_HARD_TIMEOUT_SECONDS,
    # which Pydantic itself enforces at the schema level) but above the
    # monkeypatched, deployment-configured ceiling this test exercises.
    body = {"files": [{"path": "a.py", "content": "x=1"}], "command": "pytest", "timeout_seconds": 80}
    with patch("sandbox_worker.app.is_docker_available", return_value=(True, "healthy")), \
         patch("sandbox_worker.app.run_in_container", side_effect=fake_run_in_container):
        res = client.post("/execute", json=body, headers=auth_headers)
    assert res.status_code == 200
    assert captured["soft_timeout"] == 5.0
