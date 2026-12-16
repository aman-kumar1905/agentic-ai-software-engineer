"""
Deterministic unit and integration tests for fail-closed Docker creation lifecycle,
creation certainty states, and reaper safety.
"""
import time
import pytest
from unittest.mock import MagicMock, patch

from sandbox_worker.registry import (
    ExecutionRegistry,
    ExecutionState,
    CreationCertainty,
    TrustedAuthContext,
    UnresolvedBackpressureError,
)
from sandbox_worker.docker_exec import (
    inspect_container_presence,
    ContainerInspectionResult,
    reap_execution_containers,
    reap_all_orphan_containers,
    build_docker_run_argv,
    COMMAND_MAP,
)
from pathlib import Path


def test_create_not_issued_finalization_rules():
    """Rule 1: If Docker create was never issued, pre-launch cancellation confirms cleanup."""
    reg = ExecutionRegistry()
    auth = TrustedAuthContext(tenant_id="tenant-1")
    exec_record = reg.register("exec-not-issued-1", auth)

    assert exec_record.creation_state == CreationCertainty.CREATE_NOT_ISSUED

    outcome = reg.request_cancellation("exec-not-issued-1", auth)
    assert outcome.status == "cancelled"
    assert outcome.confirmed is True

    # Complete execution
    reg.complete("exec-not-issued-1", ExecutionState.CANCELLED, exit_code=-15)

    status = reg.get_status("exec-not-issued-1", auth)
    assert status["terminal"] is True
    assert status["confirmed"] is True
    assert status["cleanup_verified"] is True
    assert status["container_absent"] is True
    assert status["creation_state"] == "CREATE_NOT_ISSUED"


def test_create_acknowledged_requires_verified_removal():
    """Rule 2: CREATE_ACKNOWLEDGED tracks container ID, requires removal and absence verification."""
    reg = ExecutionRegistry()
    auth = TrustedAuthContext(tenant_id="tenant-1")
    exec_record = reg.register("exec-ack-1", auth)

    # Container creation acknowledged
    exec_record.creation_state = CreationCertainty.CREATE_ACKNOWLEDGED
    exec_record.container_id = "cid-12345"
    exec_record.container_name = "sbxw-exec-ack-1"

    # If removal succeeded and inspect returned ABSENT
    reg.complete(
        "exec-ack-1",
        ExecutionState.COMPLETED,
        exit_code=0,
        cleanup_verified=True,
        container_absent=True,
        process_terminated=True,
    )

    status = reg.get_status("exec-ack-1", auth)
    assert status["terminal"] is True
    assert status["confirmed"] is True
    assert status["cleanup_verified"] is True
    assert status["creation_state"] == "CREATE_ACKNOWLEDGED"

    # If removal failed or container still present
    reg2 = ExecutionRegistry()
    exec_record2 = reg2.register("exec-ack-fail", auth)
    exec_record2.creation_state = CreationCertainty.CREATE_ACKNOWLEDGED
    exec_record2.container_id = "cid-failed-rm"

    reg2.complete(
        "exec-ack-fail",
        ExecutionState.FAILED,
        exit_code=1,
        cleanup_verified=False,
        container_absent=False,
        process_terminated=True,
    )
    status2 = reg2.get_status("exec-ack-fail", auth)
    assert status2["terminal"] is True
    assert status2["confirmed"] is False
    assert status2["cleanup_verified"] is False


def test_create_ambiguous_never_resolves_to_confirmed():
    """Rule 3 & 4: CREATE_AMBIGUOUS must strictly preserve confirmed=False and cleanup_verified=False,
    even if inspect reports ABSENT or rm succeeds."""
    reg = ExecutionRegistry()
    auth = TrustedAuthContext(tenant_id="tenant-1")
    exec_record = reg.register("exec-ambig-1", auth)

    # Creation timed out or response was lost
    exec_record.creation_state = CreationCertainty.CREATE_AMBIGUOUS

    # Attempt completion with inspect claiming ABSENT
    reg.complete(
        "exec-ambig-1",
        ExecutionState.FAILED,
        exit_code=-1,
        cleanup_verified=True,  # Even if caller erroneously attempts True
        container_absent=True,
        process_terminated=True,
    )

    status = reg.get_status("exec-ambig-1", auth)
    assert status["terminal"] is True
    # Rule 4: CREATE_AMBIGUOUS must NEVER resolve to confirmed=True
    assert status["confirmed"] is False
    assert status["cleanup_verified"] is False
    assert status["creation_state"] == "CREATE_AMBIGUOUS"


def test_inspect_container_presence_three_way_classification():
    """Inspects container presence: ABSENT only on explicit not found; UNAVAILABLE on error/empty."""
    with patch("subprocess.run") as mock_run:
        # 1. Container exists
        mock_run.return_value = MagicMock(returncode=0, stdout="{}", stderr="")
        assert inspect_container_presence("my-container") == ContainerInspectionResult.PRESENT

        # 2. Container definitely not found
        mock_run.return_value = MagicMock(returncode=1, stdout="", stderr="Error: No such container: my-container")
        assert inspect_container_presence("my-container") == ContainerInspectionResult.ABSENT

        # 3. Docker daemon unreachable
        mock_run.return_value = MagicMock(returncode=1, stdout="", stderr="Cannot connect to the Docker daemon")
        assert inspect_container_presence("my-container") == ContainerInspectionResult.UNAVAILABLE

        # 4. Empty name fails closed to UNAVAILABLE (never ABSENT)
        assert inspect_container_presence("") == ContainerInspectionResult.UNAVAILABLE
        assert inspect_container_presence(None) == ContainerInspectionResult.UNAVAILABLE


def test_reaper_discovers_and_removes_containers_by_name_and_label():
    """Rule 5: Reaper discovers late-created containers by name and label without confirming ambiguous cleanup."""
    with patch("subprocess.run") as mock_run:
        # Mocking docker ps -a label filter returning a late-created container ID
        def fake_run(cmd, *args, **kwargs):
            if "ps" in cmd and "--filter" in cmd:
                return MagicMock(returncode=0, stdout="cid-late-999\n", stderr="")
            if "rm" in cmd:
                return MagicMock(returncode=0, stdout="cid-late-999\n", stderr="")
            return MagicMock(returncode=0, stdout="", stderr="")

        mock_run.side_effect = fake_run

        removed_count, removed_ids = reap_execution_containers("exec-test-123")
        assert "cid-late-999" in removed_ids or "sbxw-exec-test-123" in removed_ids


def test_ttl_never_deletes_unresolved_audit_evidence():
    """Rule 6: TTL must never delete unresolved audit evidence or silently confirm cleanup."""
    clock_time = 1000.0
    reg = ExecutionRegistry(
        max_terminal_records=10,
        terminal_ttl_seconds=300.0,
        clock=lambda: clock_time,
    )
    auth = TrustedAuthContext(tenant_id="tenant-1")

    # Record 1: confirmed normal completion
    reg.register("exec-confirmed", auth)
    reg.complete("exec-confirmed", ExecutionState.COMPLETED, exit_code=0, cleanup_verified=True, container_absent=True)

    # Record 2: ambiguous unresolved execution
    exec_ambig = reg.register("exec-unresolved-ambig", auth)
    exec_ambig.creation_state = CreationCertainty.CREATE_AMBIGUOUS
    reg.complete("exec-unresolved-ambig", ExecutionState.FAILED, exit_code=-1)

    # Record 3: unconfirmed cancellation
    exec_unconf = reg.register("exec-unresolved-unconf", auth)
    exec_unconf.creation_state = CreationCertainty.CREATE_ACKNOWLEDGED
    reg.complete("exec-unresolved-unconf", ExecutionState.CANCELLED, exit_code=-15, cleanup_verified=False)

    # Advance clock past TTL (e.g. 500s later)
    clock_time = 1500.0

    # Query status - confirmed record has expired under TTL
    status_conf = reg.get_status("exec-confirmed", auth)
    assert status_conf is None

    # Unresolved records MUST NOT be pruned by TTL - audit evidence preserved!
    status_ambig = reg.get_status("exec-unresolved-ambig", auth)
    assert status_ambig is not None
    assert status_ambig["confirmed"] is False
    assert status_ambig["creation_state"] == "CREATE_AMBIGUOUS"

    status_unconf = reg.get_status("exec-unresolved-unconf", auth)
    assert status_unconf is not None
    assert status_unconf["confirmed"] is False
    assert status_unconf["cleanup_verified"] is False


def test_atomic_launch_authorization_handshake_cancellation_wins():
    """Area A: When cancellation arrives before Docker launch authorization,
    launch authorization is permanently denied, preventing Docker Popen."""
    reg = ExecutionRegistry()
    auth = TrustedAuthContext(tenant_id="tenant-1")
    exec_rec = reg.register("exec-cancel-first", auth)
    reg.transition("exec-cancel-first", ExecutionState.STARTING, auth_context=auth)

    # Cancellation arrives first
    outcome = reg.request_cancellation("exec-cancel-first", auth)
    assert outcome.status == "cancelled"
    assert outcome.confirmed is True

    # Launch thread tries to authorize launch
    authorized = reg.authorize_launch("exec-cancel-first", "sbxw-cancel-first")
    assert authorized is False, "Launch authorization must be permanently rejected once cancelled"


def test_atomic_launch_authorization_handshake_launch_wins():
    """Area A: When Docker launch authorization is acquired before cancellation,
    cancellation recognizes an in-flight create and CANNOT confirm pre-launch cleanup."""
    reg = ExecutionRegistry()
    auth = TrustedAuthContext(tenant_id="tenant-1")
    exec_rec = reg.register("exec-launch-first", auth)
    reg.transition("exec-launch-first", ExecutionState.STARTING, auth_context=auth)

    # Launch thread authorizes launch
    authorized = reg.authorize_launch("exec-launch-first", "sbxw-launch-first")
    assert authorized is True
    assert exec_rec.creation_state == CreationCertainty.CREATE_AMBIGUOUS

    # Cancellation arrives while create is in-flight
    outcome = reg.request_cancellation("exec-launch-first", auth)
    # Must NOT claim confirmed=True!
    assert outcome.confirmed is False
    assert outcome.status == "unconfirmed"


def test_build_docker_run_argv_labels():
    """Area A: Docker run args must carry org.agentic.execution_id label for reaper tracking."""
    argv = build_docker_run_argv(
        container_name="sbxw-label-test",
        workspace_dir=Path("/tmp/ws"),
        command_args=COMMAND_MAP["pytest"],
        labels={"org.agentic.execution_id": "exec-label-123"},
    )
    assert "--label" in argv
    label_idx = argv.index("--label")
    assert argv[label_idx + 1] == "org.agentic.execution_id=exec-label-123"


def test_startup_orphan_reconciliation_discovers_and_removes_containers():
    """Area B: Worker startup reconciliation discovers and force-removes all orphan containers."""
    with patch("subprocess.run") as mock_run:
        def fake_run(cmd, *args, **kwargs):
            cmd_str = " ".join(cmd)
            if "ps" in cmd_str and "label=org.agentic.execution_id" in cmd_str:
                return MagicMock(returncode=0, stdout="cid-orphan-lbl\n", stderr="")
            if "ps" in cmd_str and "name=^/sbxw-" in cmd_str:
                return MagicMock(returncode=0, stdout="cid-orphan-name\n", stderr="")
            if "rm" in cmd_str:
                return MagicMock(returncode=0, stdout="removed\n", stderr="")
            return MagicMock(returncode=0, stdout="", stderr="")

        mock_run.side_effect = fake_run

        count, ids = reap_all_orphan_containers()
        assert count == 2
        assert "cid-orphan-lbl" in ids
        assert "cid-orphan-name" in ids


def test_admission_backpressure_on_unresolved_capacity_limit():
    """Area C: Registry enforces bounded admission backpressure when unresolved records reach ceiling."""
    reg = ExecutionRegistry(max_terminal_records=10, max_unresolved_records=2)
    auth = TrustedAuthContext(tenant_id="tenant-1")

    # Add 2 ambiguous unresolved executions
    e1 = reg.register("exec-amb-1", auth)
    e1.creation_state = CreationCertainty.CREATE_AMBIGUOUS
    reg.complete("exec-amb-1", ExecutionState.FAILED, exit_code=-1)

    e2 = reg.register("exec-amb-2", auth)
    e2.creation_state = CreationCertainty.CREATE_AMBIGUOUS
    reg.complete("exec-amb-2", ExecutionState.FAILED, exit_code=-1)

    # 3rd registration must be rejected with admission backpressure
    with pytest.raises(UnresolvedBackpressureError) as exc_info:
        reg.register("exec-amb-3", auth)

    assert "Worker has reached maximum unresolved execution capacity" in str(exc_info.value)
    # Ambiguous records must remain intact
    assert reg.get_status("exec-amb-1", auth) is not None
    assert reg.get_status("exec-amb-2", auth) is not None


