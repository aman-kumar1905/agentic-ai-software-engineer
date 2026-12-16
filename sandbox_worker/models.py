"""
Request/response schemas for the sandbox worker API.

The response field names deliberately mirror backend.sandbox.models.
TestExecutionResult exactly (success, exit_code, passed_count,
failed_count, stdout, stderr, duration_seconds, error_summary) so a
future Stage 2B mapping from ExecuteResponse -> TestExecutionResult is a
near-direct field copy, not a translation layer.
"""
from enum import Enum
from typing import List, Optional

from pydantic import BaseModel, Field

from sandbox_worker import config


class SandboxCommand(str, Enum):
    """The fixed, closed set of commands the worker will ever execute.
    The client selects one of these by name - it can never supply an
    arbitrary shell command or argument list. Mirrors the allowlist
    philosophy of backend.sandbox.runner.validate_command on the
    control-plane side."""
    PYTEST = "pytest"
    LINT = "lint"
    TYPECHECK = "typecheck"


class ExecuteStatus(str, Enum):
    COMPLETED = "completed"
    SANDBOX_UNAVAILABLE = "sandbox_unavailable"
    TIMEOUT = "timeout"
    WORKER_ERROR = "worker_error"
    CANCELLED = "cancelled"


class FileEntry(BaseModel):
    """One submitted file. `path` is validated for containment by
    sandbox_worker.path_safety before anything is written to disk -
    nothing about this model itself guarantees safety on its own."""
    path: str = Field(..., min_length=1, max_length=4096)
    content: str = Field(default="")


class ExecuteRequest(BaseModel):
    files: List[FileEntry] = Field(..., min_length=1)
    command: SandboxCommand
    # Optional; always clamped server-side to the worker's configured
    # ceiling (sandbox_worker.config.SOFT_TIMEOUT_SECONDS) regardless of
    # what is requested here - never trusted at face value.
    timeout_seconds: Optional[float] = Field(default=None, gt=0, le=config.HARD_MAX_HARD_TIMEOUT_SECONDS)
    execution_id: Optional[str] = Field(default=None, description="Worker execution tracking ID")


class ExecuteResponse(BaseModel):
    run_id: str = Field(description="Worker-generated correlation id - never a filesystem path.")
    status: ExecuteStatus
    success: bool
    exit_code: int
    passed_count: int
    failed_count: int
    stdout: str
    stderr: str
    duration_seconds: float
    error_summary: Optional[str] = None


class CancelRequest(BaseModel):
    execution_id: str = Field(..., min_length=1)


class CancelResponse(BaseModel):
    execution_id: str
    status: str
    confirmed: bool
    message: str = ""


class HealthResponse(BaseModel):
    status: str
    docker_available: bool


class ExecutionStatusResponse(BaseModel):
    execution_id: str
    tenant_id: str
    status: str
    terminal: bool
    exit_code: Optional[int] = None
    creation_state: str = "CREATE_NOT_ISSUED"
    container_id: Optional[str] = None
    container_name: Optional[str] = None
    cleanup_verified: bool = False
    container_absent: bool = False
    process_terminated: bool = False
    confirmed: bool = False
    cleanup_verified_at: Optional[float] = None
    duration_seconds: Optional[float] = None
    error_summary: Optional[str] = None


class ExecutionNotFoundResponse(BaseModel):
    detail: str = "EXECUTION_NOT_FOUND"
    execution_id: Optional[str] = None
    status: str = "not_found"
    terminal: bool = False

