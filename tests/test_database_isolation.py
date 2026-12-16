"""
Acceptance test suite verifying Task 1: Global Pytest Database Isolation.

Covers:
1. Constructor path precedence contract across all stores and AgentRunner.
2. Subprocess-based import-time zero mutation test.
3. Explicit-path multi-instance persistence verification.
4. Database immutability guard sensitivity and error chaining.
"""
import os
from pathlib import Path
import subprocess
import sys
import pytest

from backend.graph.runner import AgentRunner
from backend.observability.store import TelemetryStore
from backend.security.idempotency import IdempotencyStore
from backend.security.repository_store import RepositoryStore
from backend.schemas.tenant import Repository
from tests.conftest import _verify_database_immutability, _snapshot_database_state, REPO_ROOT, WORKSPACE_DIR


def test_constructor_path_precedence(tmp_path, monkeypatch):
    """
    Verifies the path precedence contract across all stores and AgentRunner:
    Explicit Constructor Argument > Environment Variable > Production Default.
    """
    explicit_db = str(tmp_path / "explicit.db")
    env_db = str(tmp_path / "env.db")

    # --- TelemetryStore ---
    # 1. Explicit argument overrides environment variable
    monkeypatch.setenv("TELEMETRY_DB_PATH", env_db)
    store_explicit = TelemetryStore(explicit_db)
    assert store_explicit.db_path == explicit_db

    # 2. Environment variable overrides default
    store_env = TelemetryStore()
    assert store_env.db_path == env_db

    # 3. Absent environment variable uses production default
    # Mock _init_db so path resolution is tested without opening the production database
    monkeypatch.delenv("TELEMETRY_DB_PATH", raising=False)
    monkeypatch.setattr(TelemetryStore, "_init_db", lambda self: None)
    store_default = TelemetryStore()
    assert store_default.db_path == str(Path("workspace") / "telemetry.db")

    # --- RepositoryStore ---
    # 1. Explicit argument overrides environment variable
    monkeypatch.setenv("REPOSITORIES_DB_PATH", env_db)
    repo_explicit = RepositoryStore(explicit_db)
    assert repo_explicit.db_path == str(Path(explicit_db).resolve())

    # 2. Environment variable overrides default
    repo_env = RepositoryStore()
    assert repo_env.db_path == str(Path(env_db).resolve())

    # 3. Absent environment variable uses production default
    monkeypatch.delenv("REPOSITORIES_DB_PATH", raising=False)
    monkeypatch.setattr(RepositoryStore, "_init_db", lambda self: None)
    repo_default = RepositoryStore()
    assert repo_default.db_path == str(Path("workspace").resolve() / "repositories.db")

    # --- IdempotencyStore ---
    # 1. Explicit argument overrides environment variable
    monkeypatch.setenv("IDEMPOTENCY_DB_PATH", env_db)
    idemp_explicit = IdempotencyStore(explicit_db)
    assert idemp_explicit.db_path == explicit_db

    # 2. Environment variable overrides default
    idemp_env = IdempotencyStore()
    assert idemp_env.db_path == env_db

    # 3. Absent environment variable uses production default
    monkeypatch.delenv("IDEMPOTENCY_DB_PATH", raising=False)
    monkeypatch.setattr(IdempotencyStore, "_init_db", lambda self: None)
    idemp_default = IdempotencyStore()
    assert idemp_default.db_path == "workspace/idempotency.db"

    # --- AgentRunner ---
    # 1. Explicit argument overrides environment variable
    monkeypatch.setenv("CHECKPOINT_DB_PATH", env_db)
    runner_explicit = AgentRunner(checkpoint_db_path=explicit_db)
    assert runner_explicit._checkpoint_db_path == explicit_db

    # 2. Environment variable overrides default
    runner_env = AgentRunner()
    assert runner_env._checkpoint_db_path == env_db

    # 3. Absent environment variable uses production default
    monkeypatch.delenv("CHECKPOINT_DB_PATH", raising=False)
    monkeypatch.setattr(AgentRunner, "_init_checkpointer", lambda self, p: None)
    runner_default = AgentRunner()
    assert runner_default._checkpoint_db_path == "workspace/checkpoints.db"


def test_subprocess_import_time_zero_mutation(tmp_path):
    """
    Genuinely verifies import-time isolation in a clean Python subprocess:
    Imports all backend singletons and asserts that zero database files
    in workspace/ or repository root are created or modified.
    """
    session_dir = str(tmp_path / "subp_session")
    os.makedirs(session_dir, exist_ok=True)

    checkpoints_path = os.path.join(session_dir, "checkpoints.db")
    telemetry_path = os.path.join(session_dir, "telemetry.db")
    repositories_path = os.path.join(session_dir, "repositories.db")
    idempotency_path = os.path.join(session_dir, "idempotency.db")

    child_env = os.environ.copy()
    child_env["CHECKPOINT_DB_PATH"] = checkpoints_path
    child_env["TELEMETRY_DB_PATH"] = telemetry_path
    child_env["REPOSITORIES_DB_PATH"] = repositories_path
    child_env["IDEMPOTENCY_DB_PATH"] = idempotency_path

    code = """
import sys
import backend.api.app
from backend.observability.store import telemetry_store
from backend.security.tenant import tenant_manager
from backend.security.idempotency import idempotency_store

# Assert all singletons targeted the temporary paths
assert telemetry_store.db_path == sys.argv[1], f"telemetry_store db_path: {telemetry_store.db_path}"
assert tenant_manager._repository_store.db_path == sys.argv[2], f"tenant_manager db_path: {tenant_manager._repository_store.db_path}"
assert idempotency_store.db_path == sys.argv[3], f"idempotency_store db_path: {idempotency_store.db_path}"
assert backend.api.app.app.state.runner._checkpoint_db_path == sys.argv[4], f"runner db_path: {backend.api.app.app.state.runner._checkpoint_db_path}"
print("OK")
"""
    pre_snap = _snapshot_database_state()

    result = subprocess.run(
        [
            sys.executable,
            "-c",
            code,
            telemetry_path,
            str(Path(repositories_path).resolve()),
            idempotency_path,
            checkpoints_path,
        ],
        cwd=str(REPO_ROOT),
        env=child_env,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, f"Subprocess failed:\nSTDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"
    assert "OK" in result.stdout

    post_snap = _snapshot_database_state()
    _verify_database_immutability(pre_snap, post_snap)


def test_explicit_path_persistence_across_instances(tmp_path):
    """
    Verifies that multiple instances explicitly targeting the same temporary file
    share persistent records, ensuring simulated restart tests work as intended.
    """
    test_db = str(tmp_path / "shared_repos.db")
    r1 = RepositoryStore(test_db)
    repo = Repository(
        id="acme/api",
        organization_id="org-1",
        name="api",
        full_name="acme/api",
        default_branch="main",
        allowed_branches=["main"],
        is_private=True,
        is_authorized=True,
    )
    r1.upsert(repo)

    # Simulated restart: distinct instance pointing at same explicit path
    r2 = RepositoryStore(test_db)
    loaded = r2.get("acme/api", "org-1")
    assert loaded is not None
    assert loaded.id == "acme/api"
    assert loaded.organization_id == "org-1"


def test_immutability_guard_detects_mutations(tmp_path):
    """
    Verifies that _verify_database_immutability detects file creation, deletion,
    size change, mtime change, and content hash change.
    """
    dummy = str(tmp_path / "dummy.db")

    # 1. New file creation
    pre = {dummy: {"size": 100, "mtime_ns": 1000, "hash": "abc"}}
    post_new = dict(pre)
    post_new[str(tmp_path / "unexpected.db")] = {"size": 50, "mtime_ns": 2000, "hash": "def"}
    with pytest.raises(AssertionError, match="unexpected new DB files created"):
        _verify_database_immutability(pre, post_new)

    # 2. File deletion
    with pytest.raises(AssertionError, match="DB files deleted"):
        _verify_database_immutability(pre, {})

    # 3. Size change
    post_size = {dummy: {"size": 200, "mtime_ns": 1000, "hash": "abc"}}
    with pytest.raises(AssertionError, match="size change"):
        _verify_database_immutability(pre, post_size)

    # 4. Mtime change
    post_mtime = {dummy: {"size": 100, "mtime_ns": 9999, "hash": "abc"}}
    with pytest.raises(AssertionError, match="mtime change"):
        _verify_database_immutability(pre, post_mtime)

    # 5. Content hash change (even if size and mtime were identical)
    post_hash = {dummy: {"size": 100, "mtime_ns": 1000, "hash": "corrupted"}}
    with pytest.raises(AssertionError, match="content hash mismatch"):
        _verify_database_immutability(pre, post_hash)
