import shutil
import tempfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from sandbox_worker import config
from sandbox_worker.app import app

VALID_TOKEN = "test-worker-secret-do-not-use-in-prod"


def pytest_configure(config):  # noqa: ARG001 - pytest hook signature
    config.addinivalue_line(
        "markers", "docker_integration: requires a real local Docker daemon and the built sandbox image"
    )


@pytest.fixture(autouse=True)
def _isolated_run_root(tmp_path, monkeypatch):
    """Every test gets its own scratch root for per-run directories, and
    it's guaranteed removed afterward regardless of what the test left
    behind."""
    run_root = tmp_path / "sandbox_worker_runs"
    run_root.mkdir()
    monkeypatch.setattr(config, "RUN_ROOT", str(run_root))
    yield run_root
    shutil.rmtree(run_root, ignore_errors=True)


@pytest.fixture(autouse=True)
def _configured_auth_token(monkeypatch):
    """Default to a valid, configured token so most tests don't need to
    think about auth at all; tests that specifically exercise auth
    override this themselves."""
    monkeypatch.setattr(config, "WORKER_AUTH_TOKEN", VALID_TOKEN)


@pytest.fixture
def client():
    return TestClient(app)


@pytest.fixture
def auth_headers():
    return {"Authorization": f"Bearer {VALID_TOKEN}"}
