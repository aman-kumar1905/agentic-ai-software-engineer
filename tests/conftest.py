"""
Shared pytest fixtures.
"""
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import warnings

import pytest

# Pre-collection session isolation: guarantees import-time singletons
# do not touch workspace/*.db
_SESSION_DB_DIR = tempfile.mkdtemp(prefix="agy_pytest_session_dbs_")
os.environ["CHECKPOINT_DB_PATH"] = os.path.join(_SESSION_DB_DIR, "session_checkpoints.db")
os.environ["TELEMETRY_DB_PATH"] = os.path.join(_SESSION_DB_DIR, "session_telemetry.db")
os.environ["REPOSITORIES_DB_PATH"] = os.path.join(_SESSION_DB_DIR, "session_repositories.db")
os.environ["IDEMPOTENCY_DB_PATH"] = os.path.join(_SESSION_DB_DIR, "session_idempotency.db")


def pytest_sessionfinish(session, exitstatus):
    """Explicitly cleans up session temporary directory, reporting cleanup failure without crashing."""
    if os.path.exists(_SESSION_DB_DIR):
        try:
            shutil.rmtree(_SESSION_DB_DIR)
        except Exception as exc:
            warnings.warn(
                f"[Test Isolation] Warning: Could not remove temporary session directory {_SESSION_DB_DIR}: {exc}. "
                "Any open file handles will be cleaned up by the operating system.",
                UserWarning,
            )


@pytest.fixture(autouse=True)
def _ensure_default_test_llm_key(monkeypatch):
    """
    Provides a test-safe dummy NVIDIA_API_KEY when running in clean CI environments
    without .env so tests mocking invoke_structured() do not fail in get_llm() ->
    validate_config(). Tests verifying missing-key fail-closed behavior explicitly
    delete or clear env vars via monkeypatch/patch.dict.
    """
    if not os.environ.get("NVIDIA_API_KEY"):
        monkeypatch.setenv("NVIDIA_API_KEY", "test-ci-nvidia-key")


@pytest.fixture(autouse=True)
def _reset_nvidia_resilience_state(monkeypatch):
    """
    backend/services/nvidia_resilience.py's concurrency semaphore and
    circuit breaker are process-local singletons shared across the whole
    test session. Without this, one test's simulated NVIDIA capacity
    failures could leave the circuit breaker open (or its bounded retry's
    real time.sleep() calls slow) for a later, unrelated test. Resets the
    breaker to a fresh CLOSED state and no-ops the backoff sleep by default
    for every test; a test that specifically wants to observe real sleep
    calls or timing can still monkeypatch it back locally.
    """
    from backend.services import nvidia_resilience

    nvidia_resilience.nvidia_circuit.reset()
    monkeypatch.setattr(nvidia_resilience, "sleep", lambda seconds: None)
    yield
    nvidia_resilience.nvidia_circuit.reset()


@pytest.fixture
def fake_clone_creates_real_git_repo():
    """
    Stand-in for GitWorkspaceManager.clone_repository() used by tests that
    mock cloning: creates a REAL, minimal git repository at project_path
    with its own `.git` and an `origin` remote set to the exact clone_url
    it was asked to clone - satisfying AgentRunner._ensure_workspace_provisioned's
    post-clone verification (a workspace must demonstrably be its own valid
    git clone with a matching origin, never just "some directory exists"),
    the same way a real `git clone <clone_url> <project_path>` would.
    """
    def _fake_clone(clone_url, project_path, timeout=60, auth_header=None):
        os.makedirs(project_path, exist_ok=True)
        subprocess.run(["git", "init"], cwd=project_path, capture_output=True, text=True, check=True)
        # A directory being "(re-)cloned" may already have a .git with a
        # stale origin (e.g. a different repository's leftover clone) -
        # set-url-or-add mirrors what a real `git clone` into a fresh
        # checkout would leave behind either way.
        result = subprocess.run(
            ["git", "remote", "set-url", "origin", clone_url],
            cwd=project_path, capture_output=True, text=True,
        )
        if result.returncode != 0:
            subprocess.run(
                ["git", "remote", "add", "origin", clone_url],
                cwd=project_path, capture_output=True, text=True, check=True,
            )
        return True
    return _fake_clone


REPO_ROOT = Path(__file__).resolve().parent.parent
WORKSPACE_DIR = REPO_ROOT / "workspace"


def _hash_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(131072):
            h.update(chunk)
    return h.hexdigest()


def _snapshot_database_state() -> dict:
    snapshot = {}
    visited = set()
    targets = [
        (REPO_ROOT, "*.db*"),
        (REPO_ROOT, "*.sqlite*"),
        (WORKSPACE_DIR, "*.db*"),
        (WORKSPACE_DIR, "**/*.db*"),
        (WORKSPACE_DIR, "*.sqlite*"),
        (WORKSPACE_DIR, "**/*.sqlite*"),
    ]
    for base_dir, pat in targets:
        if not base_dir.exists():
            continue
        for p in base_dir.glob(pat):
            parts = p.parts
            if any(ignore in parts for ignore in (".venv", "node_modules", ".git")):
                continue
            resolved = p.resolve()
            if p.is_file() and resolved not in visited:
                visited.add(resolved)
                st = p.stat()
                snapshot[str(resolved)] = {
                    "size": st.st_size,
                    "mtime_ns": st.st_mtime_ns,
                    "hash": _hash_file(p),
                }
    return snapshot


def _verify_database_immutability(pre: dict, post: dict) -> None:
    new_files = set(post.keys()) - set(pre.keys())
    if new_files:
        raise AssertionError(f"Workspace database immutability violated: unexpected new DB files created: {new_files}")
    deleted = set(pre.keys()) - set(post.keys())
    if deleted:
        raise AssertionError(f"Workspace database immutability violated: DB files deleted: {deleted}")
    for p, pre_meta in pre.items():
        post_meta = post[p]
        if pre_meta["size"] != post_meta["size"]:
            raise AssertionError(f"Workspace database immutability violated: size change in {p} ({pre_meta['size']} -> {post_meta['size']})")
        if pre_meta["mtime_ns"] != post_meta["mtime_ns"]:
            raise AssertionError(f"Workspace database immutability violated: mtime change in {p} ({pre_meta['mtime_ns']} -> {post_meta['mtime_ns']})")
        if pre_meta["hash"] != post_meta["hash"]:
            raise AssertionError(f"Workspace database immutability violated: content hash mismatch in {p}")


@pytest.fixture(autouse=True)
def guard_workspace_database_immutability():
    """
    Guarantees that no test creates, deletes, or mutates any database,
    WAL, or SHM file in the workspace directory or repository root.
    """
    pre_snapshot = _snapshot_database_state()
    test_exc = None
    try:
        yield
    except BaseException as exc:
        test_exc = exc
        raise
    finally:
        guard_error = None
        try:
            post_snapshot = _snapshot_database_state()
            _verify_database_immutability(pre_snapshot, post_snapshot)
        except AssertionError as ge:
            guard_error = ge

        if guard_error is not None:
            if test_exc is not None:
                raise guard_error from test_exc
            else:
                raise guard_error

