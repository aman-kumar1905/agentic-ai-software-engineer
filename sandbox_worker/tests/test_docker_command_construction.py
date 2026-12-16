"""Tests 21-23 (and related): the exact `docker run` invocation carries
every required hardening flag and never carries a dangerous one. Pure
unit tests against build_docker_run_argv - no Docker daemon required."""
from pathlib import Path

from sandbox_worker.docker_exec import COMMAND_MAP, build_docker_run_argv
from sandbox_worker import config


def _argv(workspace_dir=Path("/tmp/run-abc/workspace")):
    return build_docker_run_argv("sbxw-test", workspace_dir, COMMAND_MAP["pytest"])


def test_network_none_present():
    assert "--network=none" in _argv()


def test_cap_drop_all_present():
    assert "--cap-drop=ALL" in _argv()


def test_no_new_privileges_present():
    assert "--security-opt=no-new-privileges" in _argv()


def test_read_only_present():
    assert "--read-only" in _argv()


def test_pids_limit_present_and_matches_config():
    argv = _argv()
    assert f"--pids-limit={config.PIDS_LIMIT}" in argv


def test_memory_limit_present_and_matches_config():
    argv = _argv()
    assert f"--memory={config.MEMORY_MB}m" in argv


def test_cpu_limit_present_and_matches_config():
    argv = _argv()
    assert f"--cpus={config.CPUS}" in argv


def test_rm_present():
    assert "--rm" in _argv()


def test_tmpfs_present_with_size_cap():
    argv = _argv()
    assert "--tmpfs" in argv
    idx = argv.index("--tmpfs")
    assert argv[idx + 1] == "/tmp:size=64m"


def test_runs_as_non_root_configured_user():
    argv = _argv()
    idx = argv.index("-u")
    assert argv[idx + 1] == config.CONTAINER_USER
    assert argv[idx + 1] != "0:0"
    assert argv[idx + 1] != "root"


def test_docker_socket_never_mounted():
    argv = _argv()
    joined = " ".join(argv)
    assert "docker.sock" not in joined


def test_privileged_flag_never_present():
    assert "--privileged" not in _argv()


def test_network_host_never_present():
    argv = _argv()
    assert "--network=host" not in argv
    assert not any(a == "--network" for a in argv)  # only the "=none" form is ever used


def test_only_one_bind_mount_the_per_run_workspace():
    workspace_dir = Path("/tmp/run-xyz/workspace")
    argv = build_docker_run_argv("sbxw-test", workspace_dir, COMMAND_MAP["pytest"])
    mount_flags = [i for i, a in enumerate(argv) if a == "-v"]
    assert len(mount_flags) == 1
    mount_value = argv[mount_flags[0] + 1]
    assert mount_value == f"{workspace_dir}:/workspace:rw"


def test_environment_only_contains_allowlisted_vars():
    argv = _argv()
    env_pairs = []
    for i, a in enumerate(argv):
        if a == "-e":
            env_pairs.append(argv[i + 1])
    keys = {pair.split("=", 1)[0] for pair in env_pairs}
    assert keys == {"PATH", "HOME", "PYTHONUNBUFFERED", "PYTHONDONTWRITEBYTECODE"}


def test_command_uses_fixed_argument_list_never_client_string():
    for name, args in COMMAND_MAP.items():
        argv = build_docker_run_argv("sbxw-test", Path("/tmp/x"), args)
        # The command tail is exactly the fixed argument list for this
        # enum value - never a single interpolated string.
        assert argv[-len(args):] == args
