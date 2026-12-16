"""
Sandbox worker HTTP service.

POST /execute - runs one of a fixed set of commands (pytest/lint/
typecheck) against client-submitted files, inside a single-use, hardened
Docker container.
POST /cancel - cancels an in-flight execution and coordinates container
stop/kill and resource cleanup.
GET /health - reports whether the worker is actually capable of
executing right now (not just "the process is up").

Everything the worker receives is treated as untrusted: file content is
written only under a fresh, worker-generated per-run directory after
strict path containment (sandbox_worker.path_safety); no client input is
ever interpolated into a shell command (the client selects a command by
fixed enum name only - sandbox_worker.docker_exec.COMMAND_MAP); the
container gets no host secrets, no Docker socket, no network, and hard
resource ceilings that cannot be exceeded regardless of configuration or
client request (sandbox_worker.config).
"""
import asyncio
from contextlib import asynccontextmanager
import inspect
import logging
import shutil
import tempfile
import uuid
from pathlib import Path
from typing import Any, Callable, Optional, Tuple

from fastapi import FastAPI, Header, HTTPException, Request
from starlette.responses import JSONResponse

from sandbox_worker import config
from sandbox_worker.auth import verify_tenant_signature, verify_token
from sandbox_worker.docker_exec import (
    is_docker_available,
    reap_all_orphan_containers,
    run_in_container,
    stop_and_remove_container,
)
from sandbox_worker.models import (
    CancelRequest,
    CancelResponse,
    ExecuteRequest,
    ExecuteResponse,
    ExecuteStatus,
    ExecutionStatusResponse,
    HealthResponse,
)
from sandbox_worker.output import build_result_fields, truncate
from sandbox_worker.path_safety import safe_workspace_path
from sandbox_worker.registry import (
    CreationCertainty,
    CrossTenantAccessError,
    ExecutionRegistry,
    ExecutionState,
    TrustedAuthContext,
    UnresolvedBackpressureError,
)

logger = logging.getLogger("sandbox_worker")

# Shared thread-safe execution registry
registry = ExecutionRegistry()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Lifespan context manager for startup and graceful shutdown.
    On startup, performs safe orphan container reconciliation.
    On shutdown, triggers parallel cancellation of all active executions
    with a single global deadline.
    """
    try:
        reaped_count, reaped_ids = reap_all_orphan_containers()
        if reaped_count > 0:
            logger.info("startup_orphan_reconciliation_completed reaped=%d containers=%s", reaped_count, reaped_ids)
    except Exception as e:
        logger.warning("startup_orphan_reconciliation_failed: %s", e)

    yield
    # Shutdown drain: cancel active executions concurrently within global deadline
    logger.info("worker_shutdown_initiated")
    active_executions = registry.list_active_executions()
    if active_executions:
        logger.info("cancelling_active_executions_on_shutdown count=%d", len(active_executions))

        async def cancel_single(e):
            return await asyncio.to_thread(
                registry.request_cancellation,
                e.execution_id,
                e.auth_context,
                stop_and_remove_container,
            )

        tasks = [asyncio.create_task(cancel_single(e)) for e in active_executions]
        _done, pending = await asyncio.wait(
            tasks,
            timeout=config.SHUTDOWN_TIMEOUT_SECONDS,
        )
        if pending:
            logger.warning(
                "shutdown_timeout_expired_unresolved_executions count=%d (active worker threads cannot be forcibly killed)",
                len(pending),
            )
            for t in pending:
                t.cancel()


app = FastAPI(title="Sandbox Worker", lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)


def _run_root() -> Path:
    base = Path(config.RUN_ROOT) if config.RUN_ROOT else Path(tempfile.gettempdir())
    base.mkdir(parents=True, exist_ok=True)
    return base


@app.middleware("http")
async def enforce_content_length(request: Request, call_next):
    """Defense-in-depth: reject an oversized /execute request by its
    declared Content-Length before the body is even parsed. The
    authoritative check is still the actual decoded file-content size
    performed inside the handler (Content-Length can be absent or, with
    chunked transfer, misleading)."""
    if request.url.path == "/execute":
        content_length = request.headers.get("content-length")
        if content_length is not None:
            try:
                if int(content_length) > config.MAX_REQUEST_BODY_BYTES:
                    return JSONResponse(
                        status_code=413,
                        content={"detail": "REQUEST_TOO_LARGE: request body exceeds the configured limit."},
                    )
            except ValueError:
                pass
    return await call_next(request)


@app.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    available, _reason = is_docker_available()
    return HealthResponse(status="healthy" if available else "unhealthy", docker_available=available)


def _extract_bearer(authorization: Optional[str]) -> Optional[str]:
    if authorization and authorization.lower().startswith("bearer "):
        return authorization[len("bearer "):].strip()
    return None


def _require_auth(authorization: Optional[str]) -> None:
    provided = _extract_bearer(authorization)
    if not verify_token(provided, config.WORKER_AUTH_TOKEN):
        # Never logs the provided or expected token value.
        logger.warning("auth_failed")
        raise HTTPException(status_code=401, detail="UNAUTHORIZED")


def _verify_tenant_auth(
    method: str,
    path: str,
    execution_id: str,
    authorization: Optional[str],
    x_tenant_id: Optional[str],
    x_signature: Optional[str],
    x_timestamp: Optional[str],
    x_nonce: Optional[str],
) -> TrustedAuthContext:
    """
    Validates caller authorization and HMAC tenant identity signature.
    Returns TrustedAuthContext or raises HTTPException(401).
    """
    _require_auth(authorization)

    if config.TENANT_SIGNING_SECRET:
        if not x_tenant_id or not x_signature or not x_timestamp or not x_nonce:
            logger.warning("missing_tenant_auth_headers")
            raise HTTPException(status_code=401, detail="MISSING_TENANT_AUTH_HEADERS")

        ok, reason = verify_tenant_signature(
            signature=x_signature,
            tenant_id=x_tenant_id,
            timestamp_str=x_timestamp,
            nonce=x_nonce,
            method=method,
            path=path,
            execution_id=execution_id,
            primary_secret=config.TENANT_SIGNING_SECRET,
            previous_secret=config.TENANT_SIGNING_SECRET_PREVIOUS,
        )
        if not ok:
            logger.warning("tenant_auth_failed reason=%s", reason)
            raise HTTPException(status_code=401, detail=f"UNAUTHORIZED: {reason}")

        return TrustedAuthContext(tenant_id=x_tenant_id)
    else:
        # Backward compatibility mode for tests without TENANT_SIGNING_SECRET configured
        if x_tenant_id:
            raise HTTPException(status_code=401, detail="TENANT_SIGNING_SECRET_NOT_CONFIGURED")
        return TrustedAuthContext(tenant_id="default")


def _validate_files(request: ExecuteRequest) -> Tuple[int, list]:
    """Validates count/size/path-containment for every submitted file.
    Raises HTTPException (400) on the first violation - the whole request
    is rejected, never a partial/best-effort subset of files."""
    if len(request.files) > config.MAX_FILES:
        raise HTTPException(status_code=400, detail=f"FILE_COUNT_EXCEEDED: max {config.MAX_FILES} files.")

    total_bytes = 0
    for f in request.files:
        size = len(f.content.encode("utf-8"))
        if size > config.MAX_FILE_BYTES:
            raise HTTPException(
                status_code=400,
                detail=f"FILE_TOO_LARGE: '{f.path}' exceeds {config.MAX_FILE_BYTES} bytes.",
            )
        total_bytes += size
    if total_bytes > config.MAX_TOTAL_WORKSPACE_BYTES:
        raise HTTPException(
            status_code=400,
            detail=f"WORKSPACE_TOO_LARGE: total exceeds {config.MAX_TOTAL_WORKSPACE_BYTES} bytes.",
        )

    return total_bytes, list(request.files)


def _resolve_and_stage_paths(workspace_dir: Path, files: list) -> list:
    """Path-safety check for every file BEFORE anything is written.
    Returns [(resolved_target_path, content), ...] or raises 400 on the
    first unsafe path - the entire request fails closed together."""
    resolved = []
    for f in files:
        target = safe_workspace_path(workspace_dir, f.path)
        if target is None:
            raise HTTPException(
                status_code=400,
                detail=f"UNSAFE_PATH_REJECTED: '{f.path}' is not a safe workspace-relative path.",
            )
        resolved.append((target, f.content))
    return resolved


def _invoke_run_in_container(
    fn: Any,
    workspace_dir: Path,
    command: str,
    soft_timeout: float,
    hard_timeout: float,
    cancel_event: Any,
    on_process_spawned: Any,
    authorize_create: Optional[Callable[[str], bool]] = None,
    execution_id: Optional[str] = None,
) -> Any:
    target_fn = getattr(fn, "side_effect", None)
    if not callable(target_fn):
        target_fn = fn
    kwargs: dict[str, Any] = {
        "workspace_dir": workspace_dir,
        "command": command,
        "soft_timeout": soft_timeout,
        "hard_timeout": hard_timeout,
    }
    try:
        sig = inspect.signature(target_fn)
        has_var_kwargs = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
        if "cancel_event" in sig.parameters or has_var_kwargs:
            kwargs["cancel_event"] = cancel_event
        if "on_process_spawned" in sig.parameters or has_var_kwargs:
            kwargs["on_process_spawned"] = on_process_spawned
        if "authorize_create" in sig.parameters or has_var_kwargs:
            kwargs["authorize_create"] = authorize_create
        if "execution_id" in sig.parameters or has_var_kwargs:
            kwargs["execution_id"] = execution_id
    except (ValueError, TypeError):
        kwargs["cancel_event"] = cancel_event
        kwargs["on_process_spawned"] = on_process_spawned
        kwargs["authorize_create"] = authorize_create
        kwargs["execution_id"] = execution_id

    return fn(**kwargs)


@app.post("/execute", response_model=ExecuteResponse)
async def execute(
    request: ExecuteRequest,
    authorization: Optional[str] = Header(default=None),
    x_tenant_id: Optional[str] = Header(default=None, alias="X-Tenant-ID"),
    x_signature: Optional[str] = Header(default=None, alias="X-Signature"),
    x_timestamp: Optional[str] = Header(default=None, alias="X-Timestamp"),
    x_nonce: Optional[str] = Header(default=None, alias="X-Nonce"),
) -> ExecuteResponse:
    execution_id = request.execution_id or uuid.uuid4().hex
    auth_context = _verify_tenant_auth(
        method="POST",
        path="/execute",
        execution_id=execution_id,
        authorization=authorization,
        x_tenant_id=x_tenant_id,
        x_signature=x_signature,
        x_timestamp=x_timestamp,
        x_nonce=x_nonce,
    )

    if registry.get_active(execution_id) is not None:
        raise HTTPException(status_code=409, detail=f"EXECUTION_ALREADY_EXISTS: {execution_id}")

    total_bytes, files = _validate_files(request)

    run_dir = _run_root() / f"run-{execution_id}"
    workspace_dir = run_dir / "workspace"

    resolved_targets = _resolve_and_stage_paths(workspace_dir, files)

    timeout_seconds = request.timeout_seconds if request.timeout_seconds is not None else config.SOFT_TIMEOUT_SECONDS
    timeout_seconds = min(timeout_seconds, config.SOFT_TIMEOUT_SECONDS)

    try:
        active_exec = registry.register(execution_id, auth_context)
    except UnresolvedBackpressureError as e:
        logger.error("admission_backpressure_rejection execution_id=%s: %s", execution_id, e)
        raise HTTPException(
            status_code=503,
            detail=f"UNRESOLVED_RECORD_BACKPRESSURE: {str(e)}",
        )

    try:
        workspace_dir.mkdir(parents=True, exist_ok=False)
        for target, content in resolved_targets:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")

        available, reason = is_docker_available()
        if not available:
            logger.info("run_blocked run_id=%s reason=%s", execution_id, reason)
            registry.complete(execution_id, ExecutionState.FAILED, exit_code=-1, creation_state=CreationCertainty.CREATE_NOT_ISSUED)
            return ExecuteResponse(
                run_id=execution_id,
                status=ExecuteStatus.SANDBOX_UNAVAILABLE,
                success=False, exit_code=-1, passed_count=0, failed_count=0,
                stdout="", stderr="", duration_seconds=0.0,
                error_summary=f"SANDBOX_UNAVAILABLE: {reason}",
            )

        registry.transition(execution_id, ExecutionState.STARTING, auth_context=auth_context)

        # Check if cancelled during STARTING before container launch
        if active_exec.cancel_event.is_set():
            registry.complete(execution_id, ExecutionState.CANCELLED, exit_code=-15, creation_state=CreationCertainty.CREATE_NOT_ISSUED)
            return ExecuteResponse(
                run_id=execution_id,
                status=ExecuteStatus.CANCELLED,
                success=False, exit_code=-15, passed_count=0, failed_count=0,
                stdout="", stderr="Cancelled prior to container launch.", duration_seconds=0.0,
                error_summary="EXECUTION_CANCELLED: cancelled prior to container launch.",
            )

        def on_process_spawned(proc: Any, container_name: str) -> None:
            with active_exec.lock:
                active_exec.creation_state = CreationCertainty.CREATE_ACKNOWLEDGED
                active_exec.container_name = container_name
                active_exec.container_id = container_name
                active_exec.launch_attempted = True
            registry.transition(
                execution_id,
                ExecutionState.RUNNING,
                auth_context=auth_context,
                container_name=container_name,
                proc=proc,
            )

        def authorize_create(c_name: str) -> bool:
            return registry.authorize_launch(execution_id, c_name)

        result = await asyncio.to_thread(
            _invoke_run_in_container,
            run_in_container,
            workspace_dir=workspace_dir,
            command=request.command.value,
            soft_timeout=timeout_seconds,
            hard_timeout=config.HARD_TIMEOUT_SECONDS,
            cancel_event=active_exec.cancel_event,
            on_process_spawned=on_process_spawned,
            authorize_create=authorize_create,
            execution_id=execution_id,
        )

        stdout = truncate(result.stdout, config.MAX_STDOUT_BYTES)
        stderr = truncate(result.stderr, config.MAX_STDERR_BYTES)

        # Check container absence after run_in_container's finally cleanup
        from sandbox_worker.docker_exec import inspect_container_presence, ContainerInspectionResult
        is_absent = (
            inspect_container_presence(active_exec.container_name) == ContainerInspectionResult.ABSENT
            if active_exec.container_name else True
        )

        if active_exec.cancel_event.is_set():
            creation_st = active_exec.creation_state
            registry.complete(
                execution_id,
                ExecutionState.CANCELLED,
                exit_code=result.exit_code,
                creation_state=creation_st,
                cleanup_verified=is_absent if creation_st == CreationCertainty.CREATE_ACKNOWLEDGED else (creation_st == CreationCertainty.CREATE_NOT_ISSUED),
                container_absent=is_absent,
                process_terminated=True,
            )
            return ExecuteResponse(
                run_id=execution_id,
                status=ExecuteStatus.CANCELLED,
                success=False, exit_code=result.exit_code, passed_count=0, failed_count=0,
                stdout=stdout, stderr=stderr, duration_seconds=result.duration_seconds,
                error_summary="EXECUTION_CANCELLED: execution was cancelled.",
            )

        if not result.started:
            logger.error("container_start_failed run_id=%s error=%s", execution_id, result.start_error)
            err_str = str(result.start_error or "")
            if result.start_error == "CANCELLED_BEFORE_LAUNCH":
                c_state = CreationCertainty.CREATE_NOT_ISSUED
            elif "FileNotFoundError" in err_str or "No such file or directory" in err_str:
                c_state = CreationCertainty.CREATE_NOT_ISSUED
            else:
                c_state = CreationCertainty.CREATE_AMBIGUOUS
            registry.complete(
                execution_id,
                ExecutionState.FAILED,
                exit_code=-1,
                creation_state=c_state,
                cleanup_verified=(c_state == CreationCertainty.CREATE_NOT_ISSUED),
                container_absent=(c_state == CreationCertainty.CREATE_NOT_ISSUED),
                process_terminated=True,
            )
            return ExecuteResponse(
                run_id=execution_id,
                status=ExecuteStatus.WORKER_ERROR,
                success=False, exit_code=-1, passed_count=0, failed_count=0,
                stdout="", stderr="", duration_seconds=0.0,
                error_summary="WORKER_ERROR: could not start the execution container.",
            )

        if result.timed_out:
            logger.info("run_timeout run_id=%s duration=%.2f", execution_id, result.duration_seconds)
            registry.complete(
                execution_id,
                ExecutionState.TIMED_OUT,
                exit_code=result.exit_code,
                creation_state=CreationCertainty.CREATE_ACKNOWLEDGED,
                cleanup_verified=is_absent,
                container_absent=is_absent,
                process_terminated=True,
            )
            return ExecuteResponse(
                run_id=execution_id,
                status=ExecuteStatus.TIMEOUT,
                success=False, exit_code=-1, passed_count=0, failed_count=0,
                stdout=stdout, stderr=stderr, duration_seconds=result.duration_seconds,
                error_summary=f"Timeout expired after {config.HARD_TIMEOUT_SECONDS} seconds.",
            )

        passed_count, failed_count, error_summary = build_result_fields(stdout, stderr, result.exit_code)
        terminal_state = ExecutionState.COMPLETED if result.exit_code == 0 else ExecutionState.FAILED
        registry.complete(
            execution_id,
            terminal_state,
            exit_code=result.exit_code,
            creation_state=CreationCertainty.CREATE_ACKNOWLEDGED,
            cleanup_verified=is_absent,
            container_absent=is_absent,
            process_terminated=True,
        )

        logger.info(
            "run_completed run_id=%s command=%s exit_code=%s duration=%.2f files=%d bytes=%d",
            execution_id, request.command.value, result.exit_code, result.duration_seconds, len(files), total_bytes,
        )

        return ExecuteResponse(
            run_id=execution_id,
            status=ExecuteStatus.COMPLETED,
            success=(result.exit_code == 0),
            exit_code=result.exit_code,
            passed_count=passed_count,
            failed_count=failed_count,
            stdout=stdout, stderr=stderr, duration_seconds=result.duration_seconds,
            error_summary=error_summary,
        )
    finally:
        if registry.claim_cleanup_ownership(execution_id):
            shutil.rmtree(run_dir, ignore_errors=True)


@app.post("/cancel", response_model=CancelResponse)
async def cancel(
    request: CancelRequest,
    authorization: Optional[str] = Header(default=None),
    x_tenant_id: Optional[str] = Header(default=None, alias="X-Tenant-ID"),
    x_signature: Optional[str] = Header(default=None, alias="X-Signature"),
    x_timestamp: Optional[str] = Header(default=None, alias="X-Timestamp"),
    x_nonce: Optional[str] = Header(default=None, alias="X-Nonce"),
) -> CancelResponse:
    auth_context = _verify_tenant_auth(
        method="POST",
        path="/cancel",
        execution_id=request.execution_id,
        authorization=authorization,
        x_tenant_id=x_tenant_id,
        x_signature=x_signature,
        x_timestamp=x_timestamp,
        x_nonce=x_nonce,
    )

    try:
        outcome = await asyncio.to_thread(
            registry.request_cancellation,
            execution_id=request.execution_id,
            auth_context=auth_context,
            stop_container_fn=stop_and_remove_container,
        )
    except CrossTenantAccessError:
        raise HTTPException(status_code=403, detail="FORBIDDEN: cross-tenant cancellation not permitted")

    return CancelResponse(
        execution_id=request.execution_id,
        status=outcome.status,
        confirmed=outcome.confirmed,
        message=outcome.message,
    )


@app.get("/executions/{execution_id}", response_model=ExecutionStatusResponse)
async def get_execution_status(
    execution_id: str,
    authorization: Optional[str] = Header(default=None),
    x_tenant_id: Optional[str] = Header(default=None, alias="X-Tenant-ID"),
    x_signature: Optional[str] = Header(default=None, alias="X-Signature"),
    x_timestamp: Optional[str] = Header(default=None, alias="X-Timestamp"),
    x_nonce: Optional[str] = Header(default=None, alias="X-Nonce"),
) -> ExecutionStatusResponse:
    """
    Returns authoritative execution lifecycle status and cleanup evidence.
    Strictly read-only and idempotent; never mutates registry or triggers cancellation.
    Returns uniform 404 for unknown or cross-tenant execution IDs to prevent enumeration.
    """
    auth_context = _verify_tenant_auth(
        method="GET",
        path=f"/executions/{execution_id}",
        execution_id=execution_id,
        authorization=authorization,
        x_tenant_id=x_tenant_id,
        x_signature=x_signature,
        x_timestamp=x_timestamp,
        x_nonce=x_nonce,
    )

    try:
        status_info = registry.get_status(execution_id, auth_context)
    except CrossTenantAccessError:
        logger.warning(
            "cross_tenant_status_attempt execution_id=%s caller_tenant=%s",
            execution_id,
            auth_context.tenant_id,
        )
        raise HTTPException(status_code=404, detail="EXECUTION_NOT_FOUND")

    if status_info is None:
        raise HTTPException(status_code=404, detail="EXECUTION_NOT_FOUND")

    return ExecutionStatusResponse(**status_info)
