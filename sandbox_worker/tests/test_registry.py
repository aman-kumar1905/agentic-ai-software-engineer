"""
Unit tests for sandbox_worker Execution State Machine, Registry, and Cleanup Ownership.

Covers:
1. State Machine transitions:
   REGISTERED -> STARTING -> RUNNING -> COMPLETED / TIMED_OUT / FAILED
2. Deterministic race synchronization:
   - Cancellation in REGISTERED state blocks STARTING/RUNNING.
   - Cancellation during STARTING state blocks Docker process spawn.
   - Cancellation in RUNNING state coordinates stop/kill escalation.
   - Verification that unverified container termination yields unconfirmed outcome.
3. Trusted Tenant Identity & Isolation:
   - Tenant identity derived from trusted authenticated context.
   - Cross-tenant cancellation strictly rejected.
4. Single Cleanup Ownership:
   - Atomic cleanup claim; exactly one caller can claim cleanup.
5. Terminal status cache:
   - Deterministic FIFO eviction using injected frozen clock.
   - Deterministic TTL expiration using injected frozen clock.
   - Unknown execution ID returns not_found.
"""
import importlib
import threading
from unittest.mock import MagicMock
import pytest


def _get_registry_mod():
    """
    Dynamically loads the runtime registry module so that pytest collects
    all test items cleanly and reports individual test failures when not yet implemented.
    """
    try:
        return importlib.import_module("sandbox_worker.registry")
    except ModuleNotFoundError as e:
        pytest.fail(f"NOT_YET_IMPLEMENTED: {e}")


class TestExecutionStateMachine:
    def test_state_machine_valid_lifecycle_transitions(self):
        registry_mod = _get_registry_mod()
        """Verifies legal lifecycle transitions for normal, timeout, and failure paths."""
        ExecutionRegistry = registry_mod.ExecutionRegistry
        ExecutionState = registry_mod.ExecutionState
        TrustedAuthContext = registry_mod.TrustedAuthContext

        auth = TrustedAuthContext(tenant_id="tenant-alpha", user_id="user-1")
        registry = ExecutionRegistry()

        # Path 1: REGISTERED -> STARTING -> RUNNING -> COMPLETED
        exec1 = registry.register(execution_id="exec-1", auth_context=auth)
        assert exec1.state == ExecutionState.REGISTERED

        registry.transition(execution_id="exec-1", target_state=ExecutionState.STARTING, auth_context=auth)
        assert exec1.state == ExecutionState.STARTING

        registry.transition(
            execution_id="exec-1",
            target_state=ExecutionState.RUNNING,
            auth_context=auth,
            container_name="sbxw-exec-1",
            proc=MagicMock(),
        )
        assert exec1.state == ExecutionState.RUNNING
        assert exec1.container_name == "sbxw-exec-1"

        registry.complete(execution_id="exec-1", terminal_state=ExecutionState.COMPLETED, exit_code=0)
        assert registry.get_terminal_status("exec-1") == (ExecutionState.COMPLETED, 0)

        # Path 2: REGISTERED -> STARTING -> RUNNING -> TIMED_OUT
        exec2 = registry.register(execution_id="exec-2", auth_context=auth)
        registry.transition(execution_id="exec-2", target_state=ExecutionState.STARTING, auth_context=auth)
        registry.transition(
            execution_id="exec-2",
            target_state=ExecutionState.RUNNING,
            auth_context=auth,
            container_name="sbxw-exec-2",
            proc=MagicMock(),
        )
        registry.complete(execution_id="exec-2", terminal_state=ExecutionState.TIMED_OUT, exit_code=-1)
        assert registry.get_terminal_status("exec-2") == (ExecutionState.TIMED_OUT, -1)

        # Path 3: REGISTERED -> STARTING -> FAILED
        exec3 = registry.register(execution_id="exec-3", auth_context=auth)
        registry.transition(execution_id="exec-3", target_state=ExecutionState.STARTING, auth_context=auth)
        registry.complete(execution_id="exec-3", terminal_state=ExecutionState.FAILED, exit_code=-1)
        assert registry.get_terminal_status("exec-3") == (ExecutionState.FAILED, -1)

    def test_state_machine_rejects_illegal_transitions(self):
        registry_mod = _get_registry_mod()
        """Terminal states cannot transition, and invalid backward steps are blocked."""
        ExecutionRegistry = registry_mod.ExecutionRegistry
        ExecutionState = registry_mod.ExecutionState
        TrustedAuthContext = registry_mod.TrustedAuthContext
        InvalidStateTransitionError = registry_mod.InvalidStateTransitionError

        auth = TrustedAuthContext(tenant_id="tenant-alpha", user_id="user-1")
        registry = ExecutionRegistry()

        registry.register(execution_id="exec-illegal", auth_context=auth)
        registry.transition(execution_id="exec-illegal", target_state=ExecutionState.STARTING, auth_context=auth)
        registry.transition(
            execution_id="exec-illegal",
            target_state=ExecutionState.RUNNING,
            auth_context=auth,
            container_name="sbxw-test",
            proc=MagicMock(),
        )
        registry.complete(execution_id="exec-illegal", terminal_state=ExecutionState.COMPLETED, exit_code=0)

        # Cannot cancel an already completed execution
        with pytest.raises(InvalidStateTransitionError):
            registry.transition(execution_id="exec-illegal", target_state=ExecutionState.CANCELLING, auth_context=auth)

        # Cannot move back to RUNNING or REGISTERED
        with pytest.raises(InvalidStateTransitionError):
            registry.transition(execution_id="exec-illegal", target_state=ExecutionState.RUNNING, auth_context=auth)


class TestCancellationRacesAndLifecycle:
    def test_cancellation_in_registered_state_blocks_starting(self):
        registry_mod = _get_registry_mod()
        """
        When cancellation arrives while in REGISTERED, state transitions to CANCELLED
        and subsequent transition to STARTING or RUNNING is rejected.
        """
        ExecutionRegistry = registry_mod.ExecutionRegistry
        ExecutionState = registry_mod.ExecutionState
        TrustedAuthContext = registry_mod.TrustedAuthContext
        InvalidStateTransitionError = registry_mod.InvalidStateTransitionError

        auth = TrustedAuthContext(tenant_id="tenant-alpha", user_id="user-1")
        registry = ExecutionRegistry()
        registry.register(execution_id="exec-pre-spawn", auth_context=auth)

        outcome = registry.request_cancellation(execution_id="exec-pre-spawn", auth_context=auth)
        assert outcome.status == "cancelled"
        assert outcome.confirmed is True

        with pytest.raises(InvalidStateTransitionError):
            registry.transition(execution_id="exec-pre-spawn", target_state=ExecutionState.STARTING, auth_context=auth)

        with pytest.raises(InvalidStateTransitionError):
            registry.transition(
                execution_id="exec-pre-spawn",
                target_state=ExecutionState.RUNNING,
                auth_context=auth,
                container_name="sbxw-should-not-start",
                proc=MagicMock(),
            )

    def test_cancellation_during_starting_state_blocks_docker_spawn_deterministic_race(self):
        registry_mod = _get_registry_mod()
        """
        Deterministic race test:
        1. Thread A enters STARTING state (staging directory/preparing command).
        2. A barrier synchronizes Thread B (cancellation) to execute while Thread A is between STARTING and RUNNING.
        3. Thread B calls request_cancellation, which sets cancel_event and marks state CANCELLING/CANCELLED.
        4. Thread A attempts to transition to RUNNING with the spawned Docker process.
        5. The transition is rejected, and Thread A is required to abort and clean up.
        """
        ExecutionRegistry = registry_mod.ExecutionRegistry
        ExecutionState = registry_mod.ExecutionState
        TrustedAuthContext = registry_mod.TrustedAuthContext
        InvalidStateTransitionError = registry_mod.InvalidStateTransitionError

        auth = TrustedAuthContext(tenant_id="tenant-alpha", user_id="user-1")
        registry = ExecutionRegistry()
        exec_item = registry.register(execution_id="exec-starting-race", auth_context=auth)
        registry.transition(execution_id="exec-starting-race", target_state=ExecutionState.STARTING, auth_context=auth)

        cancel_barrier = threading.Barrier(2)
        cancel_outcome_holder = {}
        spawn_rejected_holder = {}

        def cancel_worker():
            cancel_barrier.wait()
            outcome = registry.request_cancellation(execution_id="exec-starting-race", auth_context=auth)
            cancel_outcome_holder["outcome"] = outcome

        def spawn_worker():
            cancel_barrier.wait()
            # Give cancel_worker a deterministic window to acquire execution lock
            import time
            time.sleep(0.05)
            try:
                registry.transition(
                    execution_id="exec-starting-race",
                    target_state=ExecutionState.RUNNING,
                    auth_context=auth,
                    container_name="sbxw-should-be-blocked",
                    proc=MagicMock(),
                )
                spawn_rejected_holder["rejected"] = False
            except InvalidStateTransitionError:
                spawn_rejected_holder["rejected"] = True

        t_cancel = threading.Thread(target=cancel_worker)
        t_spawn = threading.Thread(target=spawn_worker)

        t_cancel.start()
        t_spawn.start()

        t_cancel.join(timeout=3.0)
        t_spawn.join(timeout=3.0)

        assert cancel_outcome_holder["outcome"].status == "cancelled"
        assert cancel_outcome_holder["outcome"].confirmed is True
        assert spawn_rejected_holder["rejected"] is True
        assert exec_item.state == ExecutionState.CANCELLED

    def test_cancellation_in_running_state_escalates_and_confirms(self):
        registry_mod = _get_registry_mod()
        """
        When cancellation arrives when state is RUNNING, state becomes CANCELLING,
        stop_container_fn hook is called, and confirmed cancellation is returned.
        """
        ExecutionRegistry = registry_mod.ExecutionRegistry
        ExecutionState = registry_mod.ExecutionState
        TrustedAuthContext = registry_mod.TrustedAuthContext

        auth = TrustedAuthContext(tenant_id="tenant-alpha", user_id="user-1")
        registry = ExecutionRegistry()
        registry.register(execution_id="exec-running", auth_context=auth)
        registry.transition(execution_id="exec-running", target_state=ExecutionState.STARTING, auth_context=auth)

        mock_proc = MagicMock()
        registry.transition(
            execution_id="exec-running",
            target_state=ExecutionState.RUNNING,
            auth_context=auth,
            container_name="sbxw-running",
            proc=mock_proc,
        )

        stop_mock = MagicMock(return_value=True)
        outcome = registry.request_cancellation(
            execution_id="exec-running",
            auth_context=auth,
            stop_container_fn=stop_mock,
        )
        assert outcome.status == "cancelled"
        assert outcome.confirmed is True
        stop_mock.assert_called_once_with("sbxw-running")

    def test_cancellation_unconfirmed_when_container_termination_unverified(self):
        registry_mod = _get_registry_mod()
        """
        Verify that cancellation confirmation fails if stop_container_fn
        reports the container is still running or could not be removed.
        """
        ExecutionRegistry = registry_mod.ExecutionRegistry
        ExecutionState = registry_mod.ExecutionState
        TrustedAuthContext = registry_mod.TrustedAuthContext

        auth = TrustedAuthContext(tenant_id="tenant-alpha", user_id="user-1")
        registry = ExecutionRegistry()
        registry.register(execution_id="exec-stubborn", auth_context=auth)
        registry.transition(execution_id="exec-stubborn", target_state=ExecutionState.STARTING, auth_context=auth)
        registry.transition(
            execution_id="exec-stubborn",
            target_state=ExecutionState.RUNNING,
            auth_context=auth,
            container_name="sbxw-stubborn",
            proc=MagicMock(),
        )

        outcome = registry.request_cancellation(
            execution_id="exec-stubborn",
            auth_context=auth,
            stop_container_fn=MagicMock(return_value=False),
        )
        assert outcome.status == "unconfirmed"
        assert outcome.confirmed is False


class TestTrustedTenantIsolation:
    def test_trusted_auth_context_enforces_tenant_isolation(self):
        registry_mod = _get_registry_mod()
        """
        Tenant identity must be derived from trusted authenticated context.
        Cross-tenant cancellation is strictly rejected with CrossTenantAccessError,
        and the execution remains in RUNNING.
        """
        ExecutionRegistry = registry_mod.ExecutionRegistry
        ExecutionState = registry_mod.ExecutionState
        TrustedAuthContext = registry_mod.TrustedAuthContext
        CrossTenantAccessError = registry_mod.CrossTenantAccessError

        auth_alpha = TrustedAuthContext(tenant_id="tenant-alpha", user_id="user-1")
        auth_bravo = TrustedAuthContext(tenant_id="tenant-bravo", user_id="user-2")

        registry = ExecutionRegistry()
        registry.register(execution_id="exec-tenant-a", auth_context=auth_alpha)
        registry.transition(execution_id="exec-tenant-a", target_state=ExecutionState.STARTING, auth_context=auth_alpha)
        registry.transition(
            execution_id="exec-tenant-a",
            target_state=ExecutionState.RUNNING,
            auth_context=auth_alpha,
            container_name="sbxw-tenant-a",
            proc=MagicMock(),
        )

        # Cross-tenant attacker (tenant-bravo) tries to cancel tenant-alpha's execution
        with pytest.raises(CrossTenantAccessError):
            registry.request_cancellation(execution_id="exec-tenant-a", auth_context=auth_bravo)

        # Execution must remain in RUNNING state
        active = registry.get_active("exec-tenant-a")
        assert active is not None
        assert active.state == ExecutionState.RUNNING


class TestCleanupOwnership:
    def test_cleanup_ownership_is_strictly_atomic(self):
        registry_mod = _get_registry_mod()
        """
        Cleanup ownership is atomic: only one caller can claim cleanup responsibility.
        Concurrent or repeated claims return False.
        """
        ExecutionRegistry = registry_mod.ExecutionRegistry
        TrustedAuthContext = registry_mod.TrustedAuthContext

        auth = TrustedAuthContext(tenant_id="tenant-alpha", user_id="user-1")
        registry = ExecutionRegistry()
        registry.register(execution_id="exec-cleanup", auth_context=auth)

        # First claim succeeds
        assert registry.claim_cleanup_ownership("exec-cleanup") is True
        # Second claim fails
        assert registry.claim_cleanup_ownership("exec-cleanup") is False


class TestTerminalCacheFIFOAndTTL:
    def test_terminal_cache_strict_fifo_eviction_with_frozen_clock(self):
        registry_mod = _get_registry_mod()
        """
        Deterministic FIFO eviction using an injected frozen clock.
        When capacity limit (e.g. 5) is exceeded, the oldest inserted items are evicted first.
        """
        ExecutionRegistry = registry_mod.ExecutionRegistry
        ExecutionState = registry_mod.ExecutionState
        TrustedAuthContext = registry_mod.TrustedAuthContext

        clock_time = 1000.0
        registry = ExecutionRegistry(
            max_terminal_records=5,
            terminal_ttl_seconds=300.0,
            clock=lambda: clock_time,
        )
        auth = TrustedAuthContext(tenant_id="tenant-alpha", user_id="user-1")

        # Add 5 items
        for i in range(5):
            eid = f"exec-{i}"
            registry.register(execution_id=eid, auth_context=auth)
            registry.complete(execution_id=eid, terminal_state=ExecutionState.COMPLETED, exit_code=0)

        # Verify all 5 exist
        for i in range(5):
            assert registry.get_terminal_status(f"exec-{i}") is not None

        # Insert 6th item: exec-0 must be evicted via FIFO
        registry.register(execution_id="exec-5", auth_context=auth)
        registry.complete(execution_id="exec-5", terminal_state=ExecutionState.COMPLETED, exit_code=0)

        assert registry.get_terminal_status("exec-0") is None
        assert registry.get_terminal_status("exec-5") is not None

    def test_terminal_cache_ttl_expiration_with_frozen_clock(self):
        registry_mod = _get_registry_mod()
        """
        Deterministic TTL expiration using an injected frozen clock.
        Items past TTL (300.0s) are pruned on access.
        """
        ExecutionRegistry = registry_mod.ExecutionRegistry
        ExecutionState = registry_mod.ExecutionState
        TrustedAuthContext = registry_mod.TrustedAuthContext

        clock_time = 1000.0
        registry = ExecutionRegistry(
            max_terminal_records=1000,
            terminal_ttl_seconds=300.0,
            clock=lambda: clock_time,
        )
        auth = TrustedAuthContext(tenant_id="tenant-alpha", user_id="user-1")

        registry.register(execution_id="exec-ttl", auth_context=auth)
        registry.complete(execution_id="exec-ttl", terminal_state=ExecutionState.COMPLETED, exit_code=0)

        # Immediately accessible
        assert registry.get_terminal_status("exec-ttl") == (ExecutionState.COMPLETED, 0)

        # Advance clock by 301 seconds (past 300s TTL)
        clock_time = 1301.0
        assert registry.get_terminal_status("exec-ttl") is None

    def test_unknown_execution_id_returns_not_found(self):
        registry_mod = _get_registry_mod()
        """
        Querying an unknown execution ID returns None / not found.
        """
        ExecutionRegistry = registry_mod.ExecutionRegistry
        TrustedAuthContext = registry_mod.TrustedAuthContext

        auth = TrustedAuthContext(tenant_id="tenant-alpha", user_id="user-1")
        registry = ExecutionRegistry()

        assert registry.get_active("exec-nonexistent") is None
        assert registry.get_terminal_status("exec-nonexistent") is None

        outcome = registry.request_cancellation(execution_id="exec-nonexistent", auth_context=auth)
        assert outcome.status == "not_found"
        assert outcome.confirmed is False
