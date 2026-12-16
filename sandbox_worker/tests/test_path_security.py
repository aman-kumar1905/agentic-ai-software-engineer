"""Tests 6-10: path traversal, absolute path, Windows drive path, UNC
path, null byte, symlink escape - every submitted path must be validated
before any filesystem write, reusing backend.policy.path_filter.
safe_repo_relative_path (resolve()-based containment)."""
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

from sandbox_worker.path_safety import safe_workspace_path


def _post_with_path(client, auth_headers, bad_path):
    body = {"files": [{"path": bad_path, "content": "x = 1\n"}], "command": "pytest"}
    with patch("sandbox_worker.docker_exec.subprocess.Popen") as popen:
        res = client.post("/execute", json=body, headers=auth_headers)
    return res, popen


@pytest.mark.parametrize(
    "bad_path",
    [
        "../etc/passwd",
        "../../etc/passwd",
        "a/../../b.py",
        "..",
    ],
)
def test_relative_traversal_rejected(client, auth_headers, bad_path):
    res, popen = _post_with_path(client, auth_headers, bad_path)
    assert res.status_code == 400
    assert "UNSAFE_PATH_REJECTED" in res.json()["detail"]
    popen.assert_not_called()


@pytest.mark.parametrize("bad_path", ["/etc/passwd", "/a.py"])
def test_absolute_posix_path_rejected(client, auth_headers, bad_path):
    res, popen = _post_with_path(client, auth_headers, bad_path)
    assert res.status_code == 400
    popen.assert_not_called()


@pytest.mark.parametrize("bad_path", ["C:\\Windows\\System32\\evil.py", "C:/Windows/evil.py"])
def test_windows_drive_path_rejected(client, auth_headers, bad_path):
    res, popen = _post_with_path(client, auth_headers, bad_path)
    assert res.status_code == 400
    popen.assert_not_called()


def test_unc_path_rejected(client, auth_headers):
    res, popen = _post_with_path(client, auth_headers, "\\\\server\\share\\evil.py")
    assert res.status_code == 400
    popen.assert_not_called()


def test_null_byte_path_rejected(client, auth_headers):
    res, popen = _post_with_path(client, auth_headers, "a.py\x00.txt")
    assert res.status_code == 400
    popen.assert_not_called()


def test_empty_path_rejected(client, auth_headers):
    res, popen = _post_with_path(client, auth_headers, "")
    # Pydantic's min_length=1 on FileEntry.path rejects this at the
    # schema level (422) before it ever reaches path_safety.
    assert res.status_code in (400, 422)
    popen.assert_not_called()


@pytest.mark.skipif(sys.platform == "win32", reason="creating symlinks on Windows requires elevation")
def test_symlink_escape_rejected(tmp_path):
    """Direct unit test of safe_workspace_path: a symlink *inside* the
    workspace root that points outside it must be rejected by the
    resolve()-based containment check, not just a literal '../' token."""
    workspace_root = tmp_path / "workspace"
    workspace_root.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.txt").write_text("secret")

    link = workspace_root / "escape_link"
    link.symlink_to(outside)

    # The candidate path itself contains no '../' - it's the symlink
    # target, resolved, that would escape.
    result = safe_workspace_path(workspace_root, "escape_link/secret.txt")
    assert result is None


def test_normal_relative_path_is_accepted(tmp_path):
    workspace_root = tmp_path / "workspace"
    workspace_root.mkdir()
    result = safe_workspace_path(workspace_root, "sub/dir/test_ok.py")
    assert result is not None
    assert workspace_root.resolve() in result.resolve().parents


def test_none_and_non_string_like_inputs_rejected(tmp_path):
    workspace_root = tmp_path / "workspace"
    workspace_root.mkdir()
    assert safe_workspace_path(workspace_root, None) is None
