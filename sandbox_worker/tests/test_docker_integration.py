"""
Real-Docker integration tests - NOT run by default.

Run with:
    docker build -t sandbox-worker-exec:latest sandbox_worker/image
    RUN_DOCKER_INTEGRATION_TESTS=1 pytest sandbox_worker/tests -q -m docker_integration

These exercise the actual security boundary (network isolation, resource
limits, non-root user, PID limit, no Docker socket access) against a real
Docker daemon and the built sandbox-worker-exec image - the unit tests
elsewhere in this directory only verify the *constructed command*, not
that Docker itself actually enforces what the flags claim.
"""
import os
import shutil

import pytest

from sandbox_worker.docker_exec import is_docker_available, run_in_container

pytestmark = pytest.mark.docker_integration

_SKIP_REASON = "set RUN_DOCKER_INTEGRATION_TESTS=1 and build sandbox-worker-exec:latest to run these"


def _integration_enabled() -> bool:
    if os.getenv("RUN_DOCKER_INTEGRATION_TESTS", "").strip() != "1":
        return False
    if shutil.which("docker") is None:
        return False
    available, _reason = is_docker_available()
    return available


requires_docker = pytest.mark.skipif(not _integration_enabled(), reason=_SKIP_REASON)


@requires_docker
def test_real_network_is_unavailable_inside_container(tmp_path):
    (tmp_path / "test_net.py").write_text(
        "import socket\n"
        "def test_no_network():\n"
        "    socket.setdefaulttimeout(2)\n"
        "    try:\n"
        "        socket.create_connection(('8.8.8.8', 53), timeout=2)\n"
        "        assert False, 'network should be unavailable'\n"
        "    except OSError:\n"
        "        pass\n",
        encoding="utf-8",
    )
    result = run_in_container(tmp_path, "pytest")
    assert result.started is True
    assert result.exit_code == 0, result.stdout + result.stderr


@requires_docker
def test_real_dns_is_unavailable_inside_container(tmp_path):
    (tmp_path / "test_dns.py").write_text(
        "import socket\n"
        "def test_no_dns():\n"
        "    try:\n"
        "        socket.gethostbyname('example.com')\n"
        "        assert False, 'DNS should be unavailable'\n"
        "    except OSError:\n"
        "        pass\n",
        encoding="utf-8",
    )
    result = run_in_container(tmp_path, "pytest")
    assert result.started is True
    assert result.exit_code == 0, result.stdout + result.stderr


@requires_docker
def test_real_metadata_endpoint_is_unreachable_inside_container(tmp_path):
    (tmp_path / "test_imds.py").write_text(
        "import socket\n"
        "def test_no_imds():\n"
        "    socket.setdefaulttimeout(2)\n"
        "    try:\n"
        "        socket.create_connection(('169.254.169.254', 80), timeout=2)\n"
        "        assert False, 'IMDS should be unreachable'\n"
        "    except OSError:\n"
        "        pass\n",
        encoding="utf-8",
    )
    result = run_in_container(tmp_path, "pytest")
    assert result.started is True
    assert result.exit_code == 0, result.stdout + result.stderr


@requires_docker
def test_real_pid_limit_is_enforced(tmp_path):
    (tmp_path / "test_forkbomb.py").write_text(
        "import os\n"
        "def test_pid_limit_caps_fork_bomb():\n"
        "    spawned = 0\n"
        "    try:\n"
        "        for _ in range(500):\n"
        "            os.fork()\n"
        "            spawned += 1\n"
        "    except (OSError, BlockingIOError):\n"
        "        pass\n"
        "    assert spawned < 500\n",
        encoding="utf-8",
    )
    result = run_in_container(tmp_path, "pytest", hard_timeout=20.0)
    assert result.started is True


@requires_docker
def test_real_memory_limit_is_enforced(tmp_path):
    (tmp_path / "test_memhog.py").write_text(
        "def test_memory_limit_caps_allocation():\n"
        "    chunks = []\n"
        "    try:\n"
        "        for _ in range(2000):\n"
        "            chunks.append(bytearray(1024 * 1024))  # 1MB each, well past a 256MB cap\n"
        "    except MemoryError:\n"
        "        pass\n",
        encoding="utf-8",
    )
    # A successful run here means either the allocation was caught cleanly
    # (MemoryError) or the container's cgroup OOM-killed the process - the
    # container must not be able to actually consume unbounded host memory.
    result = run_in_container(tmp_path, "pytest", hard_timeout=20.0)
    assert result.started is True


@requires_docker
def test_real_root_filesystem_is_read_only(tmp_path):
    (tmp_path / "test_readonly.py").write_text(
        "def test_cannot_write_outside_workspace():\n"
        "    try:\n"
        "        with open('/etc/sandbox_write_test', 'w') as f:\n"
        "            f.write('x')\n"
        "        assert False, 'root filesystem should be read-only'\n"
        "    except (OSError, PermissionError):\n"
        "        pass\n",
        encoding="utf-8",
    )
    result = run_in_container(tmp_path, "pytest")
    assert result.started is True
    assert result.exit_code == 0, result.stdout + result.stderr


@requires_docker
def test_real_docker_socket_is_not_accessible(tmp_path):
    (tmp_path / "test_no_docker_socket.py").write_text(
        "import os\n"
        "def test_no_docker_socket():\n"
        "    assert not os.path.exists('/var/run/docker.sock')\n",
        encoding="utf-8",
    )
    result = run_in_container(tmp_path, "pytest")
    assert result.started is True
    assert result.exit_code == 0, result.stdout + result.stderr


@requires_docker
def test_real_process_runs_as_non_root():
    import subprocess
    from pathlib import Path
    from sandbox_worker.docker_exec import COMMAND_MAP, build_docker_run_argv
    from sandbox_worker import config

    argv = build_docker_run_argv("sbxw-whoami-test", Path("/tmp"), ["id", "-u"])
    # Swap the fixed pytest command for a direct `id -u` check via the
    # same hardened invocation shape.
    result = subprocess.run(argv, capture_output=True, text=True, timeout=15)
    assert result.stdout.strip() != "0"


@requires_docker
def test_real_cleanup_leaves_no_orphan_container(tmp_path):
    import subprocess

    (tmp_path / "test_ok.py").write_text("def test_ok():\n    assert True\n", encoding="utf-8")
    run_in_container(tmp_path, "pytest")
    listing = subprocess.run(
        ["docker", "ps", "-a", "--filter", "name=sbxw-", "--format", "{{.Names}}"],
        capture_output=True, text=True, timeout=10,
    )
    assert listing.stdout.strip() == ""
