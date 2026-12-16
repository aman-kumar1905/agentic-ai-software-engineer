"""Test 31: .git is absent. The worker never clones a repository and
never runs `git` for any reason - only the files explicitly submitted by
the client are ever written to the per-run workspace."""
from unittest.mock import MagicMock, patch


def test_worker_never_invokes_git(client, auth_headers):
    """No code path - not staging files, not checking Docker health, not
    running the container - ever shells out to `git`. Asserted by
    patching every subprocess entry point the worker has and inspecting
    every command actually invoked during a full request."""
    from sandbox_worker import docker_exec

    invoked_commands = []

    def record_run(cmd, **kwargs):
        invoked_commands.append(cmd)
        return MagicMock(returncode=1, stdout="", stderr="")

    with patch.object(docker_exec.subprocess, "run", side_effect=record_run):
        body = {"files": [{"path": "test_a.py", "content": "def test_x():\n    assert True\n"}], "command": "pytest"}
        client.post("/execute", json=body, headers=auth_headers)

    assert invoked_commands, "expected at least one subprocess.run call (the docker availability check)"
    for cmd in invoked_commands:
        assert cmd[0] != "git"


def test_dot_git_directory_never_created_for_a_normal_request(client, auth_headers):
    """Inspects the workspace directory's actual on-disk contents WHILE
    it still exists (from inside the mocked execution call, before the
    handler's `finally` deletes it) and asserts no .git path was created
    by the worker itself - only the explicitly submitted file exists."""
    from sandbox_worker.docker_exec import ContainerRunResult

    assertions = {}

    def fake_run_in_container(workspace_dir, command, soft_timeout=None, hard_timeout=None):
        assertions["git_exists"] = (workspace_dir / ".git").exists()
        assertions["submitted_file_exists"] = (workspace_dir / "test_a.py").exists()
        assertions["only_expected_entries"] = sorted(p.name for p in workspace_dir.iterdir())
        return ContainerRunResult(started=True, timed_out=False, exit_code=0, stdout="1 passed", stderr="", duration_seconds=0.01)

    body = {"files": [{"path": "test_a.py", "content": "def test_x():\n    assert True\n"}], "command": "pytest"}
    with patch("sandbox_worker.app.is_docker_available", return_value=(True, "healthy")), \
         patch("sandbox_worker.app.run_in_container", side_effect=fake_run_in_container):
        client.post("/execute", json=body, headers=auth_headers)

    assert assertions["git_exists"] is False
    assert assertions["submitted_file_exists"] is True
    assert assertions["only_expected_entries"] == ["test_a.py"]
