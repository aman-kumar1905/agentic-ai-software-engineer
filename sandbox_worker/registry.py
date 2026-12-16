"""
Execution State Machine, Registry, and Cleanup Ownership for sandbox_worker.

Enforces:
1. An explicit 8-state execution lifecycle:
   REGISTERED -> STARTING -> RUNNING -> COMPLETED / TIMED_OUT / FAILED
   with deterministic preemption transitions to CANCELLING -> CANCELLED.
2. Race-free synchronization between execution startup and cancellation:
   - Cancellation in REGISTERED or STARTING sets cancel_event and marks CANCELLED,
     guaranteeing no Docker process can be spawned.
   - Cancellation in RUNNING coordinates stop/kill escalation and confirms termination.
3. Trusted Tenant Identity & Isolation:
   - Tenant identity is derived strictly from a TrustedAuthContext.
   - Cross-tenant cancellation or state inspection raises CrossTenantAccessError.
4. Single Cleanup Ownership:
   - Exactly one caller can atomically claim filesystem cleanup ownership.
5. Deterministic Bounded FIFO Terminal Cache:
   - Clamped to max_terminal_records (default 1,000) using strict FIFO eviction.
   - Pruned using terminal_ttl_seconds (default 300.0s) and an injectable clock.
"""
from collections import OrderedDict
from dataclasses import dataclass, field
from enum import Enum
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple


class ExecutionState(str, Enum):
    REGISTERED = "registered"
    STARTING = "starting"
    RUNNING = "running"
    CANCELLING = "cancelling"
    CANCELLED = "cancelled"
    COMPLETED = "completed"
    TIMED_OUT = "timed_out"
    FAILED = "failed"


class CreationCertainty(str, Enum):
    CREATE_NOT_ISSUED = "CREATE_NOT_ISSUED"
    CREATE_ACKNOWLEDGED = "CREATE_ACKNOWLEDGED"
    CREATE_AMBIGUOUS = "CREATE_AMBIGUOUS"


TERMINAL_STATES = {
    ExecutionState.COMPLETED,
    ExecutionState.TIMED_OUT,
    ExecutionState.FAILED,
    ExecutionState.CANCELLED,
}

# Legal state transitions
LEGAL_TRANSITIONS: Dict[ExecutionState, set[ExecutionState]] = {
    ExecutionState.REGISTERED: {
        ExecutionState.STARTING,
        ExecutionState.CANCELLING,
        ExecutionState.CANCELLED,
        ExecutionState.FAILED,
    },
    ExecutionState.STARTING: {
        ExecutionState.RUNNING,
        ExecutionState.CANCELLING,
        ExecutionState.CANCELLED,
        ExecutionState.FAILED,
    },
    ExecutionState.RUNNING: {
        ExecutionState.COMPLETED,
        ExecutionState.TIMED_OUT,
        ExecutionState.CANCELLING,
        ExecutionState.FAILED,
    },
    ExecutionState.CANCELLING: {
        ExecutionState.CANCELLED,
        ExecutionState.FAILED,
    },
    ExecutionState.CANCELLED: set(),
    ExecutionState.COMPLETED: set(),
    ExecutionState.TIMED_OUT: set(),
    ExecutionState.FAILED: set(),
}


class InvalidStateTransitionError(Exception):
    """Raised when an illegal lifecycle transition is attempted."""
    pass


class CrossTenantAccessError(Exception):
    """Raised when an operation is attempted across tenant boundaries."""
    pass


class UnresolvedBackpressureError(Exception):
    """Raised when the registry cannot admit new executions due to unresolved execution ceiling."""
    pass


@dataclass(frozen=True)
class TrustedAuthContext:
    """
    Trusted authenticated context derived from control-plane authentication.
    Tenant identity must always be taken from this context, never from unverified request parameters.
    """
    tenant_id: str
    user_id: Optional[str] = None
    roles: Optional[List[str]] = None


@dataclass
class CancelOutcome:
    """Result of a cancellation request."""
    status: str  # "cancelled", "unconfirmed", "not_found", "already_completed"
    confirmed: bool
    message: str = ""


@dataclass
class ActiveExecution:
    """An active in-flight execution managed by the worker registry."""
    execution_id: str
    tenant_id: str
    auth_context: TrustedAuthContext
    state: ExecutionState
    container_name: Optional[str] = None
    container_id: Optional[str] = None
    proc: Optional[Any] = None
    creation_state: CreationCertainty = CreationCertainty.CREATE_NOT_ISSUED
    launch_attempted: bool = False
    process_terminated: bool = False
    container_absent: bool = False
    cleanup_verified: bool = False
    cleanup_verified_at: Optional[float] = None
    cancel_event: threading.Event = field(default_factory=threading.Event)
    cancellation_settled_event: threading.Event = field(default_factory=threading.Event)
    cancellation_result: Optional[CancelOutcome] = None
    lock: threading.Lock = field(default_factory=threading.Lock)
    cleanup_claimed: bool = False
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)


@dataclass
class TerminalRecord:
    """A cached summary of a completed/terminal execution for post-completion queries."""
    execution_id: str
    tenant_id: str
    state: ExecutionState
    exit_code: int
    finished_at: float
    creation_state: CreationCertainty = CreationCertainty.CREATE_NOT_ISSUED
    container_id: Optional[str] = None
    container_name: Optional[str] = None
    cleanup_verified: bool = False
    container_absent: bool = False
    process_terminated: bool = False
    cleanup_verified_at: Optional[float] = None


class ExecutionRegistry:
    """
    Thread-safe registry for execution lifecycle management, race synchronization,
    and bounded terminal caching.
    """

    def __init__(
        self,
        max_terminal_records: int = 1000,
        terminal_ttl_seconds: float = 300.0,
        clock: Optional[Callable[[], float]] = None,
        max_unresolved_records: int = 500,
    ):
        self._max_terminal_records = max_terminal_records
        self._terminal_ttl_seconds = terminal_ttl_seconds
        self._clock = clock if clock is not None else time.time
        self._max_unresolved_records = max_unresolved_records

        self._registry_lock = threading.Lock()
        self._active: Dict[str, ActiveExecution] = {}
        self._terminal: OrderedDict[str, TerminalRecord] = OrderedDict()

    def register(self, execution_id: str, auth_context: TrustedAuthContext) -> ActiveExecution:
        """
        Registers a new execution in the REGISTERED state.
        Binds tenant identity from trusted authentication context.
        Enforces admission backpressure if unresolved executions reach capacity.
        """
        now = self._clock()
        execution = ActiveExecution(
            execution_id=execution_id,
            tenant_id=auth_context.tenant_id,
            auth_context=auth_context,
            state=ExecutionState.REGISTERED,
            created_at=now,
            updated_at=now,
        )

        with self._registry_lock:
            # Check unresolved backpressure limit
            unresolved_count = sum(
                1 for r in self._terminal.values()
                if r.creation_state == CreationCertainty.CREATE_AMBIGUOUS or not r.cleanup_verified
            )
            if unresolved_count >= self._max_unresolved_records:
                raise UnresolvedBackpressureError(
                    f"Worker has reached maximum unresolved execution capacity ({unresolved_count}/{self._max_unresolved_records}). Operator attention required."
                )
            self._active[execution_id] = execution

        return execution

    def authorize_launch(
        self,
        execution_id: str,
        container_name: str,
    ) -> bool:
        """
        Atomically authorizes Docker launch before subprocess creation.
        Returns True if launch is authorized and sets creation_state to CREATE_AMBIGUOUS.
        Returns False if cancellation won before launch authorization.
        """
        with self._registry_lock:
            execution = self._active.get(execution_id)
            if execution is None:
                return False

        with execution.lock:
            if execution.cancel_event.is_set() or execution.state in TERMINAL_STATES or execution.state == ExecutionState.CANCELLING:
                return False

            if execution.state != ExecutionState.STARTING:
                return False

            execution.container_name = container_name
            execution.container_id = container_name
            execution.launch_attempted = True
            execution.creation_state = CreationCertainty.CREATE_AMBIGUOUS
            execution.updated_at = self._clock()
            return True

    def transition(
        self,
        execution_id: str,
        target_state: ExecutionState,
        auth_context: Optional[TrustedAuthContext] = None,
        container_name: Optional[str] = None,
        proc: Optional[Any] = None,
    ) -> ActiveExecution:
        """
        Transitions an execution to target_state with validation and concurrency guards.
        """
        with self._registry_lock:
            execution = self._active.get(execution_id)
            if execution is None:
                # Check if it was already terminal
                term = self._terminal.get(execution_id)
                if term:
                    raise InvalidStateTransitionError(
                        f"Cannot transition execution '{execution_id}': already in terminal state '{term.state}'."
                    )
                raise InvalidStateTransitionError(
                    f"Cannot transition unknown execution '{execution_id}'."
                )

        if auth_context and auth_context.tenant_id != execution.tenant_id:
            raise CrossTenantAccessError(
                f"Tenant '{auth_context.tenant_id}' cannot modify execution owned by '{execution.tenant_id}'."
            )

        with execution.lock:
            # Deterministic race gate: if cancellation has been requested or executed,
            # transition to RUNNING or STARTING is strictly rejected.
            if execution.cancel_event.is_set() or execution.state in (
                ExecutionState.CANCELLING,
                ExecutionState.CANCELLED,
            ):
                if target_state in (ExecutionState.STARTING, ExecutionState.RUNNING):
                    raise InvalidStateTransitionError(
                        f"Execution '{execution_id}' was cancelled; cannot transition to '{target_state}'."
                    )

            if target_state not in LEGAL_TRANSITIONS.get(execution.state, set()):
                raise InvalidStateTransitionError(
                    f"Illegal transition from '{execution.state}' to '{target_state}' for execution '{execution_id}'."
                )

            execution.state = target_state
            execution.updated_at = self._clock()

            if container_name is not None:
                execution.container_name = container_name
            if proc is not None:
                execution.proc = proc

            return execution

    def complete(
        self,
        execution_id: str,
        terminal_state: ExecutionState,
        exit_code: int = 0,
        creation_state: Optional[CreationCertainty] = None,
        container_id: Optional[str] = None,
        container_name: Optional[str] = None,
        cleanup_verified: Optional[bool] = None,
        container_absent: Optional[bool] = None,
        process_terminated: Optional[bool] = None,
        cleanup_verified_at: Optional[float] = None,
    ) -> None:
        """
        Marks an execution as terminal and moves it from the active registry
        into the bounded FIFO terminal cache.
        """
        if terminal_state not in TERMINAL_STATES:
            raise ValueError(f"State '{terminal_state}' is not a valid terminal state.")

        now = self._clock()

        with self._registry_lock:
            execution = self._active.pop(execution_id, None)
            tenant_id = execution.tenant_id if execution else "unknown"

            if execution:
                with execution.lock:
                    execution.state = terminal_state
                    execution.updated_at = now

            eff_creation = creation_state or (execution.creation_state if execution else CreationCertainty.CREATE_NOT_ISSUED)
            eff_cid = container_id or (execution.container_id if execution else None)
            eff_cname = container_name or (execution.container_name if execution else None)

            # Apply fail-closed evidence rules:
            if eff_creation == CreationCertainty.CREATE_NOT_ISSUED:
                eff_cleanup_verified = True
                eff_container_absent = True
                eff_proc_term = True
                eff_verified_at = now
            elif eff_creation == CreationCertainty.CREATE_ACKNOWLEDGED:
                eff_container_absent = bool(container_absent if container_absent is not None else (execution.container_absent if execution else False))
                eff_proc_term = bool(process_terminated if process_terminated is not None else (execution.process_terminated if execution else (exit_code != -1)))
                eff_cleanup_verified = bool(cleanup_verified if cleanup_verified is not None else (eff_container_absent and eff_proc_term))
                eff_verified_at = now if eff_cleanup_verified else None
            else:
                # CREATE_AMBIGUOUS: Rule 4: Repeated ABSENT inspections, empty label queries,
                # elapsed time, or successful removal must NEVER resolve CREATE_AMBIGUOUS.
                eff_cleanup_verified = False
                eff_container_absent = False
                eff_proc_term = bool(process_terminated if process_terminated is not None else (execution.process_terminated if execution else True))
                eff_verified_at = None

            # Prune expired terminal records
            self._prune_terminal_cache_locked(now)

            # Enforce FIFO capacity limit (evicting confirmed records first to protect audit evidence)
            while len(self._terminal) >= self._max_terminal_records:
                evict_key = next(
                    (k for k, v in self._terminal.items() if v.cleanup_verified and v.creation_state != CreationCertainty.CREATE_AMBIGUOUS),
                    None
                )
                if evict_key is not None:
                    del self._terminal[evict_key]
                else:
                    # Do not silently evict unresolved records; admission backpressure preserves bound
                    break

            self._terminal[execution_id] = TerminalRecord(
                execution_id=execution_id,
                tenant_id=tenant_id,
                state=terminal_state,
                exit_code=exit_code,
                finished_at=now,
                creation_state=eff_creation,
                container_id=eff_cid,
                container_name=eff_cname,
                cleanup_verified=eff_cleanup_verified,
                container_absent=eff_container_absent,
                process_terminated=eff_proc_term,
                cleanup_verified_at=eff_verified_at,
            )

    def request_cancellation(
        self,
        execution_id: str,
        auth_context: TrustedAuthContext,
        stop_container_fn: Optional[Callable[[str], bool]] = None,
    ) -> CancelOutcome:
        """
        Requests cancellation of an execution with tenant verification and container stop/kill.
        """
        now = self._clock()

        with self._registry_lock:
            execution = self._active.get(execution_id)
            if execution is None:
                self._prune_terminal_cache_locked(now)
                term = self._terminal.get(execution_id)
                if term:
                    if auth_context.tenant_id != term.tenant_id:
                        raise CrossTenantAccessError(
                            f"Tenant '{auth_context.tenant_id}' cannot cancel execution owned by '{term.tenant_id}'."
                        )
                    return CancelOutcome(
                        status="already_completed",
                        confirmed=False,
                        message=f"Execution already finished with state: {term.state.value}",
                    )
                return CancelOutcome(
                    status="not_found",
                    confirmed=False,
                    message="Execution ID not found in active or cached executions.",
                )

        # Cross-tenant security check
        if auth_context.tenant_id != execution.tenant_id:
            raise CrossTenantAccessError(
                f"Tenant '{auth_context.tenant_id}' cannot cancel execution owned by '{execution.tenant_id}'."
            )

        with execution.lock:
            # Deterministic precedence: if already in a terminal state, return already_completed
            if execution.state in TERMINAL_STATES:
                return CancelOutcome(
                    status="already_completed",
                    confirmed=False,
                    message=f"Execution already finished with state: {execution.state.value}",
                )

            # Concurrent cancellation already underway: wait for settlement
            if execution.state == ExecutionState.CANCELLING:
                wait_for_settlement = True
            else:
                wait_for_settlement = False

            # Pre-launch cancellation: if still in REGISTERED or STARTING, container was not launched
            if execution.state in (ExecutionState.REGISTERED, ExecutionState.STARTING):
                execution.cancel_event.set()
                if execution.creation_state == CreationCertainty.CREATE_NOT_ISSUED:
                    execution.state = ExecutionState.CANCELLED
                    execution.updated_at = now
                    execution.cleanup_verified = True
                    execution.container_absent = True
                    execution.process_terminated = True
                    execution.cleanup_verified_at = now
                    outcome = CancelOutcome(
                        status="cancelled",
                        confirmed=True,
                        message="Cancelled prior to container launch.",
                    )
                    execution.cancellation_result = outcome
                    execution.cancellation_settled_event.set()
                    return outcome
                else:
                    # Launch was authorized and is in flight; cannot confirm pre-launch absence
                    execution.state = ExecutionState.CANCELLING
                    execution.updated_at = now
                    container_name = execution.container_name

            # Active running container
            if execution.state == ExecutionState.RUNNING:
                execution.cancel_event.set()
                execution.state = ExecutionState.CANCELLING
                execution.updated_at = now
                container_name = execution.container_name

        if wait_for_settlement:
            settled = execution.cancellation_settled_event.wait(timeout=5.0)
            with execution.lock:
                if execution.cancellation_result is not None:
                    return execution.cancellation_result
                if settled and execution.state in TERMINAL_STATES:
                    return CancelOutcome(
                        status="cancelled" if execution.state == ExecutionState.CANCELLED else "already_completed",
                        confirmed=(execution.state == ExecutionState.CANCELLED and execution.creation_state != CreationCertainty.CREATE_AMBIGUOUS),
                        message=f"Cancellation completed with state: {execution.state.value}",
                    )
                return CancelOutcome(
                    status="cancelling",
                    confirmed=False,
                    message="Cancellation in progress; termination unconfirmed.",
                )

        if execution.creation_state == CreationCertainty.CREATE_AMBIGUOUS:
            # Rule 3 & 4: Ambiguous creation must NEVER return confirmed=True
            if stop_container_fn and container_name:
                try:
                    stop_container_fn(container_name)
                except Exception:
                    pass
            with execution.lock:
                outcome = CancelOutcome(
                    status="unconfirmed",
                    confirmed=False,
                    message="Container creation was ambiguous; termination unconfirmed.",
                )
                execution.cancellation_result = outcome
                execution.cancellation_settled_event.set()
                return outcome

        # Invoke container termination without holding execution or registry lock
        stop_confirmed = True
        if stop_container_fn and container_name:
            try:
                stop_confirmed = bool(stop_container_fn(container_name))
            except Exception:
                stop_confirmed = False

        with execution.lock:
            if stop_confirmed and execution.creation_state != CreationCertainty.CREATE_AMBIGUOUS:
                execution.state = ExecutionState.CANCELLED
                execution.updated_at = self._clock()
                execution.cleanup_verified = True
                execution.container_absent = True
                execution.process_terminated = True
                execution.cleanup_verified_at = self._clock()
                outcome = CancelOutcome(
                    status="cancelled",
                    confirmed=True,
                    message="Container stopped and removed.",
                )
            else:
                # Do not falsely mark CANCELLED if termination was unverified
                outcome = CancelOutcome(
                    status="unconfirmed",
                    confirmed=False,
                    message="Container termination could not be verified.",
                )
            execution.cancellation_result = outcome
            execution.cancellation_settled_event.set()
            return outcome

    def claim_cleanup_ownership(self, execution_id: str) -> bool:
        """
        Atomically claims cleanup ownership for an execution.
        Returns True for the first caller; False for all subsequent callers.
        """
        with self._registry_lock:
            execution = self._active.get(execution_id)
            if execution is None:
                return False

        with execution.lock:
            if execution.cleanup_claimed:
                return False
            execution.cleanup_claimed = True
            return True

    def get_active(self, execution_id: str, auth_context: Optional[TrustedAuthContext] = None) -> Optional[ActiveExecution]:
        """Returns the active execution record if currently in-flight, else None."""
        with self._registry_lock:
            active = self._active.get(execution_id)
            if active and auth_context and auth_context.tenant_id != active.tenant_id:
                raise CrossTenantAccessError(
                    f"Tenant '{auth_context.tenant_id}' cannot access execution owned by '{active.tenant_id}'."
                )
            return active

    def get_terminal_status(self, execution_id: str, auth_context: Optional[TrustedAuthContext] = None) -> Optional[Tuple[ExecutionState, int]]:
        """
        Returns (state, exit_code) from the terminal cache if present and unexpired, else None.
        """
        now = self._clock()
        with self._registry_lock:
            self._prune_terminal_cache_locked(now)
            record = self._terminal.get(execution_id)
            if record is not None:
                if auth_context and auth_context.tenant_id != record.tenant_id:
                    raise CrossTenantAccessError(
                        f"Tenant '{auth_context.tenant_id}' cannot access execution owned by '{record.tenant_id}'."
                    )
                return (record.state, record.exit_code)
            return None

    def list_active_executions(self) -> List[ActiveExecution]:
        """Returns a snapshot list of current active executions."""
        with self._registry_lock:
            return list(self._active.values())

    def get_status(
        self,
        execution_id: str,
        auth_context: Optional[TrustedAuthContext] = None,
    ) -> Optional[Dict[str, Any]]:
        """
        Returns full status dictionary for an active or terminal execution.
        Strictly read-only; never mutates registry or terminal records.
        """
        now = self._clock()
        with self._registry_lock:
            active = self._active.get(execution_id)
            if active is not None:
                if auth_context and auth_context.tenant_id != active.tenant_id:
                    raise CrossTenantAccessError(
                        f"Tenant '{auth_context.tenant_id}' cannot access execution owned by '{active.tenant_id}'."
                    )
                with active.lock:
                    return {
                        "execution_id": active.execution_id,
                        "tenant_id": active.tenant_id,
                        "status": active.state.value,
                        "terminal": False,
                        "exit_code": None,
                        "creation_state": active.creation_state.value,
                        "container_id": active.container_id,
                        "container_name": active.container_name,
                        "cleanup_verified": False,
                        "container_absent": False,
                        "process_terminated": False,
                        "confirmed": False,
                        "cleanup_verified_at": None,
                    }

            self._prune_terminal_cache_locked(now)
            term = self._terminal.get(execution_id)
            if term is not None:
                if auth_context and auth_context.tenant_id != term.tenant_id:
                    raise CrossTenantAccessError(
                        f"Tenant '{auth_context.tenant_id}' cannot access execution owned by '{term.tenant_id}'."
                    )
                is_confirmed = bool(
                    term.cleanup_verified
                    and term.creation_state != CreationCertainty.CREATE_AMBIGUOUS
                )
                return {
                    "execution_id": term.execution_id,
                    "tenant_id": term.tenant_id,
                    "status": term.state.value,
                    "terminal": True,
                    "exit_code": term.exit_code,
                    "creation_state": term.creation_state.value,
                    "container_id": term.container_id,
                    "container_name": term.container_name,
                    "cleanup_verified": term.cleanup_verified,
                    "container_absent": term.container_absent,
                    "process_terminated": term.process_terminated,
                    "confirmed": is_confirmed,
                    "cleanup_verified_at": term.cleanup_verified_at,
                }

            return None

    def _prune_terminal_cache_locked(self, now: float) -> None:
        """Removes expired entries from the terminal cache. Must be called with _registry_lock held.
        Per Rule 6, TTL must never delete unresolved audit evidence or silently confirm cleanup.
        Only records that are conclusively resolved and verified clean may be pruned by TTL.
        """
        expired_keys = [
            k for k, v in self._terminal.items()
            if (now - v.finished_at) > self._terminal_ttl_seconds
            and v.cleanup_verified is True
            and v.creation_state != CreationCertainty.CREATE_AMBIGUOUS
        ]
        for k in expired_keys:
            del self._terminal[k]

