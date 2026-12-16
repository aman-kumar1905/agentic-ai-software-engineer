"""Tests 4-5: strict request schema, unknown command rejected."""


def test_unknown_command_rejected(client, auth_headers):
    body = {
        "files": [{"path": "a.py", "content": "x = 1\n"}],
        "command": "rm -rf /",
    }
    res = client.post("/execute", json=body, headers=auth_headers)
    assert res.status_code == 422


def test_arbitrary_shell_command_rejected_not_executed(client, auth_headers):
    """The command field can never carry an arbitrary string - only the
    fixed enum. Confirms this at the schema level, not just by
    convention."""
    body = {
        "files": [{"path": "a.py", "content": "x = 1\n"}],
        "command": "pytest; rm -rf /",
    }
    res = client.post("/execute", json=body, headers=auth_headers)
    assert res.status_code == 422


def test_missing_files_field_rejected(client, auth_headers):
    res = client.post("/execute", json={"command": "pytest"}, headers=auth_headers)
    assert res.status_code == 422


def test_empty_files_list_rejected(client, auth_headers):
    res = client.post("/execute", json={"files": [], "command": "pytest"}, headers=auth_headers)
    assert res.status_code == 422


def test_missing_command_field_rejected(client, auth_headers):
    body = {"files": [{"path": "a.py", "content": "x = 1\n"}]}
    res = client.post("/execute", json=body, headers=auth_headers)
    assert res.status_code == 422


def test_file_missing_path_field_rejected(client, auth_headers):
    body = {"files": [{"content": "x = 1\n"}], "command": "pytest"}
    res = client.post("/execute", json=body, headers=auth_headers)
    assert res.status_code == 422


def test_wrong_type_for_files_rejected(client, auth_headers):
    body = {"files": "not-a-list", "command": "pytest"}
    res = client.post("/execute", json=body, headers=auth_headers)
    assert res.status_code == 422


def test_completely_malformed_json_rejected(client, auth_headers):
    res = client.post(
        "/execute",
        content=b"{not valid json",
        headers={**auth_headers, "Content-Type": "application/json"},
    )
    assert res.status_code == 422


def test_valid_commands_all_accepted_by_schema(client, auth_headers):
    from unittest.mock import patch

    for command in ("pytest", "lint", "typecheck"):
        body = {"files": [{"path": "a.py", "content": "x = 1\n"}], "command": command}
        with patch("sandbox_worker.app.is_docker_available", return_value=(False, "x")):
            res = client.post("/execute", json=body, headers=auth_headers)
        assert res.status_code == 200, command
