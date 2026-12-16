"""
Remote sandbox execution client for Stage 4C Phase 2 & Batch B3 Parity.

Handles:
1. Strict workspace serialization with path-containment validation, binary/secret
   filtering, symlink escape checks, file count and size limits.
2. Mapping QualityPipeline command lists to sandbox_worker's allowlisted commands
   ('pytest', 'lint', 'typecheck').
3. HTTP communication via httpx (POST /execute, POST /cancel, GET /health) with Bearer token
   and canonical HMAC-SHA256 tenant identity authentication.
4. Bounded cooperative polling during in-flight executions with cancel_check propagation.
5. In-flight and timeout cancellation coordination via authenticated POST /cancel.
6. Bounded, thread-safe tracking of unconfirmed remote executions (UnresolvedExecutionTracker).
7. Fail-closed error handling (timeouts, HTTP errors, malformed responses).
   NEVER falls back to host subprocess execution.
"""
from collections import OrderedDict
from dataclasses import dataclass
import hashlib
import hmac
import json
import os
import re
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

import httpx
import logging

logger = logging.getLogger(__name__)

from backend.sandbox.models import TestExecutionResult


# Ceilings matching sandbox_worker/config.py
MAX_FILES = 200
MAX_FILE_BYTES = 512 * 1024  # 512 KB
MAX_TOTAL_WORKSPACE_BYTES = 5 * 1024 * 1024  # 5 MB

EXCLUDED_DIR_NAMES: Set[str] = {
    ".git",
    ".venv",
    ".worktrees",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    "node_modules",
    ".locks",
    ".locks.windows.bak",
}

EXCLUDED_FILE_PATTERNS: List[re.Pattern] = [
    re.compile(r"^\.env(\..*)?$", re.IGNORECASE),
    re.compile(r".*\.pem$", re.IGNORECASE),
    re.compile(r".*\.key$", re.IGNORECASE),
    re.compile(r".*id_rsa.*", re.IGNORECASE),
    re.compile(r".*id_ed25519.*", re.IGNORECASE),
    re.compile(r".*\.sqlite.*", re.IGNORECASE),
    re.compile(r".*\.db$", re.IGNORECASE),
    re.compile(r".*\.lock$", re.IGNORECASE),
]


def is_binary_content(chunk: bytes) -> bool:
    """Detects binary content via null-byte presence."""
    return b"\x00" in chunk


def is_excluded_file(filename: str) -> bool:
    """Checks whether a file matches sensitive secret or binary patterns."""
    for pattern in EXCLUDED_FILE_PATTERNS:
        if pattern.match(filename):
            return True
    return False


def serialize_workspace(workspace_dir: str | Path) -> List[Dict[str, str]]:
    """
    Serializes repository files under workspace_dir into a list of
    {"path": rel_path, "content": text} dicts suitable for sandbox_worker.

    Enforces:
    - Path containment (no traversal, no absolute paths, no symlink escape).
    - Directory exclusions (.git, .venv, .worktrees, __pycache__, node_modules, etc.).
    - Secret/db exclusions (.env, *.pem, *.key, id_rsa, *.sqlite, *.db, *.lock).
    - Binary file exclusions (skips non-text files).
    - File limits: max 200 files, max 512 KB per file, max 5 MB total.
    - Duplicate path prevention.
    """
    root = Path(workspace_dir).resolve()
    if not root.exists() or not root.is_dir():
        raise ValueError(f"WORKSPACE_NOT_FOUND: Workspace directory '{workspace_dir}' does not exist.")

    files: List[Dict[str, str]] = []
    seen_paths: Set[str] = set()
    total_bytes = 0

    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        current_dir = Path(dirpath)

        # Exclude directories in-place to prune walk
        dirnames[:] = [d for d in dirnames if d not in EXCLUDED_DIR_NAMES]

        for fname in filenames:
            if is_excluded_file(fname):
                continue

            file_path = current_dir / fname

            # Symlink safety check: ensure target is within root
            if file_path.is_symlink():
                try:
                    resolved_target = file_path.resolve()
                    if not resolved_target.is_relative_to(root):
                        raise ValueError(
                            f"UNSAFE_SYMLINK: Symlink '{file_path}' resolves outside workspace boundary."
                        )
                except (OSError, RuntimeError) as e:
                    raise ValueError(f"INVALID_SYMLINK: '{file_path}' could not be resolved: {e}")

            # Compute normalized relative path
            try:
                rel_path = file_path.relative_to(root).as_posix()
            except ValueError:
                raise ValueError(f"PATH_ESCAPE: File '{file_path}' is outside workspace root.")

            # Reject path traversal / absolute paths
            if rel_path.startswith("/") or rel_path.startswith("\\") or ".." in rel_path.split("/"):
                raise ValueError(f"PATH_TRAVERSAL: Unsafe relative path detected: '{rel_path}'.")

            if rel_path in seen_paths:
                raise ValueError(f"DUPLICATE_PATH: Conflicting path '{rel_path}' detected.")
            seen_paths.add(rel_path)

            # Check raw size before reading
            try:
                raw_size = file_path.stat().st_size
            except OSError:
                continue

            if raw_size > MAX_FILE_BYTES:
                raise ValueError(
                    f"FILE_TOO_LARGE: '{rel_path}' ({raw_size} bytes) exceeds {MAX_FILE_BYTES} byte limit."
                )

            # Read and verify content is text
            try:
                with open(file_path, "rb") as f:
                    sample = f.read(1024)
                    if is_binary_content(sample):
                        continue  # Skip binary file
                    f.seek(0)
                    raw_bytes = f.read()

                content = raw_bytes.decode("utf-8")
            except (UnicodeDecodeError, OSError):
                continue  # Skip non-UTF8 or unreadable files

            file_bytes = len(content.encode("utf-8"))
            if file_bytes > MAX_FILE_BYTES:
                raise ValueError(
                    f"FILE_TOO_LARGE: '{rel_path}' ({file_bytes} encoded bytes) exceeds {MAX_FILE_BYTES} byte limit."
                )

            total_bytes += file_bytes
            if total_bytes > MAX_TOTAL_WORKSPACE_BYTES:
                raise ValueError(
                    f"WORKSPACE_TOO_LARGE: Total serialized workspace ({total_bytes} bytes) "
                    f"exceeds {MAX_TOTAL_WORKSPACE_BYTES} byte limit."
                )

            files.append({"path": rel_path, "content": content})

            if len(files) > MAX_FILES:
                raise ValueError(
                    f"FILE_COUNT_EXCEEDED: Workspace contains more than {MAX_FILES} eligible files."
                )

    return files


def map_cmd_to_sandbox_command(cmd: List[str]) -> str:
    """
    Maps an allowlisted command argument list to one of sandbox_worker's
    three closed enum values: 'pytest', 'lint', 'typecheck'.
    Rejects any command that cannot be mapped.
    """
    if not cmd:
        raise PermissionError("Empty command cannot be executed remotely.")

    exe = cmd[0]

    if exe == "pytest" or (exe == "python" and "-m" in cmd and "pytest" in cmd):
        return "pytest"

    if exe in ("ruff", "flake8") or (exe == "python" and "-m" in cmd and any(m in cmd for m in ("ruff", "flake8"))):
        return "lint"

    if exe == "mypy" or (exe == "python" and "-m" in cmd and "mypy" in cmd):
        return "typecheck"

    raise PermissionError(
        f"UNSUPPORTED_REMOTE_COMMAND: Command '{cmd}' cannot be mapped to an allowlisted "
        "remote sandbox command (allowed: pytest, lint, typecheck)."
    )


def build_canonical_tenant_payload(
    method: str,
    path: str,
    execution_id: str,
    tenant_id: str,
    timestamp: str,
    nonce: str,
) -> str:
    """
    Constructs the canonical payload string matching sandbox_worker/auth.py byte-for-byte.
    Format: METHOD:PATH:EXECUTION_ID:TENANT_ID:TIMESTAMP:NONCE
    """
    return f"{method.upper()}:{path}:{execution_id}:{tenant_id}:{timestamp}:{nonce}"


def create_tenant_signature(
    secret: str,
    method: str,
    path: str,
    execution_id: str,
    tenant_id: str,
    timestamp: str,
    nonce: str,
) -> str:
    """Generates hex HMAC-SHA256 signature for canonical tenant payload."""
    canonical_payload = build_canonical_tenant_payload(
        method=method,
        path=path,
        execution_id=execution_id,
        tenant_id=tenant_id,
        timestamp=timestamp,
        nonce=nonce,
    )
    return hmac.new(
        key=secret.encode("utf-8"),
        msg=canonical_payload.encode("utf-8"),
        digestmod=hashlib.sha256,
    ).hexdigest()


@dataclass
class UnresolvedExecutionRecord:
    execution_id: str
    tenant_id: str
    command: str
    created_at: float
    last_attempt_at: float
    attempts: int = 1
    status: str = "unconfirmed"
    message: str = ""


class UnresolvedExecutionTracker:
    """
    Thread-safe tracker for executions whose cancellation or termination could not
    be confirmed. Clamped to max_records (FIFO eviction) and bounded by ttl_seconds.
    Contains no secrets or authentication tokens.
    """

    def __init__(
        self,
        max_records: int = 1000,
        ttl_seconds: float = 3600.0,
        clock: Optional[Callable[[], float]] = None,
    ):
        self._max_records = max_records
        self._ttl_seconds = ttl_seconds
        self._clock = clock if clock is not None else time.time
        self._lock = threading.Lock()
        self._records: OrderedDict[str, UnresolvedExecutionRecord] = OrderedDict()

    def record_unresolved(
        self,
        execution_id: str,
        tenant_id: str = "default",
        command: str = "unknown",
        status: str = "unconfirmed",
        message: str = "",
    ) -> None:
        now = self._clock()
        with self._lock:
            self._prune_expired_locked(now)
            while len(self._records) >= self._max_records:
                self._records.popitem(last=False)

            existing = self._records.get(execution_id)
            if existing:
                existing.last_attempt_at = now
                existing.attempts += 1
                existing.status = status
                existing.message = message
            else:
                self._records[execution_id] = UnresolvedExecutionRecord(
                    execution_id=execution_id,
                    tenant_id=tenant_id,
                    command=command,
                    created_at=now,
                    last_attempt_at=now,
                    attempts=1,
                    status=status,
                    message=message,
                )

    def list_unresolved(self) -> List[UnresolvedExecutionRecord]:
        now = self._clock()
        with self._lock:
            self._prune_expired_locked(now)
            return list(self._records.values())

    def remove_unresolved(self, execution_id: str) -> None:
        with self._lock:
            self._records.pop(execution_id, None)

    def _prune_expired_locked(self, now: float) -> None:
        expired = [
            k for k, v in self._records.items()
            if (now - v.last_attempt_at) > self._ttl_seconds
        ]
        for k in expired:
            del self._records[k]


class SandboxRemoteClient:
    """
    HTTP client for the sandbox_worker execution service.
    Guarantees fail-closed behavior: never falls back to host execution.
    """
    tenant_signing_secret: Optional[str] = None
    unresolved_tracker: Optional[UnresolvedExecutionTracker] = None

    def __init__(
        self,
        base_url: Optional[str] = None,
        auth_token: Optional[str] = None,
        tenant_signing_secret: Optional[str] = None,
        timeout: Optional[float] = None,
        transport: Optional[httpx.BaseTransport] = None,
    ):
        raw_url = base_url if base_url is not None else os.getenv("SANDBOX_WORKER_URL", "http://127.0.0.1:8001")
        self.base_url = raw_url.strip().rstrip("/")
        self.auth_token = auth_token if auth_token is not None else (
            os.getenv("SANDBOX_WORKER_AUTH_TOKEN") or os.getenv("WORKER_AUTH_TOKEN", "")
        ).strip()
        self.tenant_signing_secret = tenant_signing_secret if tenant_signing_secret is not None else (
            os.getenv("SANDBOX_WORKER_TENANT_SIGNING_SECRET") or os.getenv("TENANT_SIGNING_SECRET", "")
        ).strip()
        self.timeout = timeout if timeout is not None else float(os.getenv("SANDBOX_WORKER_TIMEOUT_SECONDS", "35.0"))
        self._transport = transport
        self.unresolved_tracker = UnresolvedExecutionTracker()

    def record_unresolved(
        self,
        execution_id: str,
        organization_id: Optional[str] = None,
        tenant_id: Optional[str] = None,
        command: str = "unknown",
        status: str = "unconfirmed",
        message: str = "",
        run_id: Optional[str] = None,
        confirmed: bool = False,
    ) -> None:
        auth_mode_env = os.getenv("AUTH_MODE", "").strip().lower()
        env_name = os.getenv("ENVIRONMENT", "").strip().lower()
        is_production = (
            auth_mode_env == "production"
            or env_name == "production"
        )
        try:
            from backend.security.tenant import tenant_manager
            from backend.security.auth import AuthMode
            if tenant_manager.auth_mode == AuthMode.PRODUCTION or not tenant_manager.dev_auth_fallback:
                is_production = True
        except Exception:
            pass

        raw_org = organization_id if organization_id is not None else tenant_id
        clean_org = raw_org.strip() if isinstance(raw_org, str) else ""

        if is_production and (not clean_org or clean_org.lower() == "default"):
            raise ValueError(
                "TENANT_IDENTITY_REQUIRED: Cannot record unresolved execution without an authenticated, "
                "non-default organization/tenant identity in production."
            )

        org_id = clean_org if clean_org else "default"
        if self.unresolved_tracker is not None:
            self.unresolved_tracker.record_unresolved(
                execution_id=execution_id,
                tenant_id=org_id,
                command=command,
                status=status,
                message=message,
            )
        try:
            from backend.observability.store import telemetry_store
            if telemetry_store is not None:
                telemetry_store.record_unresolved_execution(
                    execution_id=execution_id,
                    organization_id=org_id,
                    command=command,
                    status=status,
                    confirmed=confirmed,
                    message=message,
                    run_id=run_id,
                )
        except Exception as e:
            logger.warning(f"Failed to persist unresolved execution to telemetry store: {e}")

    def list_unresolved(self, tenant_id: Optional[str] = None) -> List[UnresolvedExecutionRecord]:
        try:
            from backend.observability.store import telemetry_store
            if telemetry_store is not None and tenant_id is not None:
                raw_recs = telemetry_store.list_unresolved_executions(organization_id=tenant_id)
                records = []
                for r in raw_recs:
                    records.append(
                        UnresolvedExecutionRecord(
                            execution_id=r["execution_id"],
                            tenant_id=r["organization_id"],
                            command=r["command"],
                            created_at=r["created_at"],
                            last_attempt_at=r.get("updated_at", r["created_at"]),
                            attempts=1,
                            status=r["status"],
                            message=r.get("error_message") or "",
                        )
                    )
                return records
        except Exception as e:
            logger.warning(f"Failed to query telemetry store for unresolved records: {e}")

        if self.unresolved_tracker is not None:
            local_records = self.unresolved_tracker.list_unresolved()
            if tenant_id:
                return [r for r in local_records if r.tenant_id == tenant_id]
            return local_records
        return []

    def check_health(self) -> Tuple[bool, str]:
        """
        Queries GET /health on the remote worker without authentication.
        Returns (is_healthy, reason_or_status).
        """
        if not self.base_url:
            return False, "SANDBOX_WORKER_URL_MISSING"

        url = f"{self.base_url}/health"
        try:
            with httpx.Client(transport=self._transport, timeout=5.0) as client:
                resp = client.get(url)
                if resp.status_code != 200:
                    return False, f"WORKER_HEALTH_HTTP_{resp.status_code}"
                data = resp.json()
                if not isinstance(data, dict):
                    return False, "WORKER_HEALTH_INVALID_JSON"

                docker_avail = data.get("docker_available", False)
                status = data.get("status", "unknown")
                if status == "healthy" and docker_avail:
                    return True, "healthy"
                return False, f"WORKER_UNHEALTHY: status='{status}', docker_available={docker_avail}"
        except httpx.TimeoutException:
            return False, "WORKER_HEALTH_TIMEOUT"
        except Exception as e:
            return False, f"WORKER_HEALTH_UNREACHABLE: {e.__class__.__name__}"

    def _build_headers(
        self,
        method: str,
        path: str,
        execution_id: str,
        tenant_id: str = "default",
    ) -> Dict[str, str]:
        headers = {
            "Authorization": f"Bearer {self.auth_token}",
            "Content-Type": "application/json",
        }
        signing_secret = (
            getattr(self, "tenant_signing_secret", None)
            or os.getenv("SANDBOX_WORKER_TENANT_SIGNING_SECRET")
            or os.getenv("TENANT_SIGNING_SECRET", "")
        ).strip()
        if signing_secret:
            timestamp_str = f"{time.time():.3f}"
            nonce = uuid.uuid4().hex
            sig = create_tenant_signature(
                secret=signing_secret,
                method=method,
                path=path,
                execution_id=execution_id,
                tenant_id=tenant_id,
                timestamp=timestamp_str,
                nonce=nonce,
            )
            headers.update({
                "X-Tenant-ID": tenant_id,
                "X-Signature": sig,
                "X-Timestamp": timestamp_str,
                "X-Nonce": nonce,
            })
        return headers

    def cancel(
        self,
        execution_id: str,
        tenant_id: str = "default",
        timeout: float = 5.0,
    ) -> Tuple[bool, str, Dict[str, Any]]:
        """
        Sends an authenticated POST /cancel request to the remote worker.
        Returns (confirmed: bool, status: str, response_data: dict).
        Never throws unhandled network exceptions; returns unconfirmed on failure.
        """
        url = f"{self.base_url}/cancel"
        headers = self._build_headers(
            method="POST",
            path="/cancel",
            execution_id=execution_id,
            tenant_id=tenant_id,
        )
        body = {"execution_id": execution_id}
        try:
            with httpx.Client(transport=self._transport, timeout=timeout) as client:
                resp = client.post(url, json=body, headers=headers)
                if resp.status_code == 200:
                    data = resp.json()
                    status = data.get("status", "unknown")
                    confirmed = bool(data.get("confirmed", False))
                    return confirmed, status, data
                return False, f"HTTP_{resp.status_code}", {"error": resp.text[:300]}
        except Exception as e:
            return False, "CONNECTION_ERROR", {"error": str(e)}

    def get_status(
        self,
        execution_id: str,
        tenant_id: str = "default",
        timeout: float = 5.0,
    ) -> Dict[str, Any]:
        """
        Queries GET /executions/{execution_id} on the remote worker with B3 HMAC tenant signing.
        Returns the parsed status dictionary, or an unconfirmed/error dictionary on failure.
        Never raises network exceptions.
        """
        url = f"{self.base_url}/executions/{execution_id}"
        headers = self._build_headers(
            method="GET",
            path=f"/executions/{execution_id}",
            execution_id=execution_id,
            tenant_id=tenant_id,
        )
        try:
            with httpx.Client(transport=self._transport, timeout=timeout) as client:
                resp = client.get(url, headers=headers)
                if resp.status_code == 200:
                    return resp.json()
                elif resp.status_code == 404:
                    return {
                        "execution_id": execution_id,
                        "tenant_id": tenant_id,
                        "status": "not_found",
                        "terminal": False,
                        "confirmed": False,
                        "cleanup_verified": False,
                    }
                return {
                    "execution_id": execution_id,
                    "tenant_id": tenant_id,
                    "status": f"HTTP_{resp.status_code}",
                    "terminal": False,
                    "confirmed": False,
                    "cleanup_verified": False,
                    "error": resp.text[:300],
                }
        except Exception as e:
            return {
                "execution_id": execution_id,
                "tenant_id": tenant_id,
                "status": "CONNECTION_ERROR",
                "terminal": False,
                "confirmed": False,
                "cleanup_verified": False,
                "error": str(e),
            }

    def reconcile_unresolved_execution(
        self,
        execution_id: str,
        tenant_id: str = "default",
    ) -> Tuple[bool, str]:
        """
        Queries worker status and authoritatively resolves an unresolved execution record
        in TelemetryStore if all confirmation invariants are met.
        Returns (is_resolved: bool, current_status: str).
        """
        auth_mode_env = os.getenv("AUTH_MODE", "").strip().lower()
        env_name = os.getenv("ENVIRONMENT", "").strip().lower()
        is_production = (
            auth_mode_env == "production"
            or env_name == "production"
        )
        try:
            from backend.security.tenant import tenant_manager
            from backend.security.auth import AuthMode
            if tenant_manager.auth_mode == AuthMode.PRODUCTION or not tenant_manager.dev_auth_fallback:
                is_production = True
        except Exception:
            pass

        clean_tenant = tenant_id.strip() if isinstance(tenant_id, str) else ""
        if is_production and (not clean_tenant or clean_tenant.lower() == "default"):
            raise ValueError("TENANT_IDENTITY_REQUIRED: reconciliation requires an authenticated tenant.")

        effective_tenant = clean_tenant or "default"
        status_data = self.get_status(execution_id, tenant_id=effective_tenant)
        current_status = status_data.get("status", "unknown")

        # Identity binding verification
        if status_data.get("execution_id") != execution_id or status_data.get("tenant_id") != effective_tenant:
            return False, "IDENTITY_MISMATCH"

        is_terminal = bool(status_data.get("terminal", False))
        is_confirmed = bool(status_data.get("confirmed", False))
        cleanup_verified = bool(status_data.get("cleanup_verified", False))
        creation_state = status_data.get("creation_state", "CREATE_AMBIGUOUS")
        exit_code = status_data.get("exit_code")

        # Invariant check:
        # Rule 4: CREATE_AMBIGUOUS can NEVER be resolved to confirmed=1!
        if (
            is_terminal
            and is_confirmed
            and cleanup_verified
            and creation_state in ("CREATE_NOT_ISSUED", "CREATE_ACKNOWLEDGED")
            and creation_state != "CREATE_AMBIGUOUS"
            and exit_code is not None
        ):
            try:
                from backend.observability.store import telemetry_store
                if telemetry_store is not None:
                    telemetry_store.resolve_unresolved_execution(
                        execution_id=execution_id,
                        organization_id=effective_tenant,
                        status=current_status.upper(),
                        confirmed=True,
                    )
            except Exception as e:
                logger.warning(f"Failed to resolve unresolved execution in store: {e}")

            if self.unresolved_tracker is not None:
                self.unresolved_tracker.remove_unresolved(execution_id)

            return True, current_status

        return False, current_status

    def execute(
        self,
        cmd: List[str],
        cwd: str,
        timeout: float = 30.0,
        cancel_check: Optional[Callable[[], bool]] = None,
        tenant_id: Optional[str] = None,
        execution_id: Optional[str] = None,
    ) -> TestExecutionResult:
        """
        Executes a command suite on the remote worker.
        Serializes the workspace at `cwd`, validates the command, and sends
        ExecuteRequest to POST /execute with bounded cancellation polling.
        Never falls back to host execution on error.
        """
        start_time = time.time()
        auth_mode_env = os.getenv("AUTH_MODE", "").strip().lower()
        env_name = os.getenv("ENVIRONMENT", "").strip().lower()
        is_production = (
            auth_mode_env == "production"
            or env_name == "production"
        )
        try:
            from backend.security.tenant import tenant_manager
            from backend.security.auth import AuthMode
            if tenant_manager.auth_mode == AuthMode.PRODUCTION or not tenant_manager.dev_auth_fallback:
                is_production = True
        except Exception:
            pass

        clean_tenant = tenant_id.strip() if isinstance(tenant_id, str) else None
        if is_production and (not clean_tenant or clean_tenant.lower() == "default"):
            reason = "TENANT_IDENTITY_REQUIRED: production remote execution requires an authenticated, non-default organization/tenant identity."
            return TestExecutionResult(
                success=False,
                exit_code=-1,
                passed_count=0,
                failed_count=0,
                stdout="",
                stderr=reason,
                duration_seconds=0.0,
                error_summary=reason,
            )

        effective_tenant_id = clean_tenant or tenant_id or "default"
        effective_execution_id = execution_id or f"exec-{uuid.uuid4().hex}"

        # 1. Map command
        try:
            command_name = map_cmd_to_sandbox_command(cmd)
        except PermissionError as pe:
            return TestExecutionResult(
                success=False,
                exit_code=-1,
                passed_count=0,
                failed_count=0,
                stdout="",
                stderr=str(pe),
                duration_seconds=0.0,
                error_summary=f"BLOCKED_BY_SANDBOX_UNAVAILABLE: {str(pe)}",
            )

        # 2. Check auth token presence
        if not self.auth_token:
            return TestExecutionResult(
                success=False,
                exit_code=-1,
                passed_count=0,
                failed_count=0,
                stdout="",
                stderr="SANDBOX_AUTH_TOKEN_MISSING: Cannot authenticate with remote sandbox worker.",
                duration_seconds=0.0,
                error_summary="BLOCKED_BY_SANDBOX_UNAVAILABLE: SANDBOX_AUTH_TOKEN_MISSING",
            )

        # 3. Serialize workspace files
        try:
            files_payload = serialize_workspace(cwd)
        except Exception as e:
            duration = time.time() - start_time
            return TestExecutionResult(
                success=False,
                exit_code=-1,
                passed_count=0,
                failed_count=0,
                stdout="",
                stderr=f"WORKSPACE_SERIALIZATION_FAILED: {str(e)}",
                duration_seconds=duration,
                error_summary=f"BLOCKED_BY_SANDBOX_UNAVAILABLE: WORKSPACE_SERIALIZATION_FAILED: {str(e)}",
            )

        if not files_payload:
            return TestExecutionResult(
                success=False,
                exit_code=-1,
                passed_count=0,
                failed_count=0,
                stdout="",
                stderr="NO_FILES_TO_EXECUTE: Workspace contains no eligible files for execution.",
                duration_seconds=time.time() - start_time,
                error_summary="BLOCKED_BY_SANDBOX_UNAVAILABLE: NO_FILES_TO_EXECUTE",
            )

        # 4. Construct payload and headers
        url = f"{self.base_url}/execute"
        headers = self._build_headers(
            method="POST",
            path="/execute",
            execution_id=effective_execution_id,
            tenant_id=effective_tenant_id,
        )
        body: Dict[str, Any] = {
            "command": command_name,
            "timeout_seconds": timeout,
            "files": files_payload,
            "execution_id": effective_execution_id,
        }

        # 5. Send HTTP request with transport timeout and cooperative cancellation polling
        http_timeout = max(self.timeout, timeout + 5.0)
        resp_holder: List[Optional[httpx.Response]] = [None]
        exc_holder: List[Optional[Exception]] = [None]
        done_event = threading.Event()

        def do_request():
            try:
                with httpx.Client(transport=self._transport, timeout=http_timeout) as client:
                    resp_holder[0] = client.post(url, json=body, headers=headers)
            except Exception as e:
                exc_holder[0] = e
            finally:
                done_event.set()

        req_thread = threading.Thread(target=do_request, daemon=True)
        req_thread.start()

        # Cooperative polling loop
        cancelled_during_flight = False
        while not done_event.is_set():
            if cancel_check is not None and cancel_check():
                cancelled_during_flight = True
                break
            done_event.wait(timeout=0.2)

        if cancelled_during_flight:
            # Issue immediate authenticated cancellation
            confirmed, c_status, c_data = self.cancel(
                execution_id=effective_execution_id,
                tenant_id=effective_tenant_id,
                timeout=5.0,
            )
            if not confirmed:
                self.record_unresolved(
                    execution_id=effective_execution_id,
                    organization_id=effective_tenant_id,
                    command=command_name,
                    status=c_status,
                    message=c_data.get("message", "Cancellation unconfirmed"),
                )
            req_thread.join(timeout=2.0)
            duration = time.time() - start_time
            return TestExecutionResult(
                success=False,
                exit_code=-15,
                passed_count=0,
                failed_count=0,
                stdout="",
                stderr="Execution cancelled by control plane",
                duration_seconds=duration,
                error_summary="EXECUTION_CANCELLED",
            )

        req_thread.join(timeout=2.0)
        duration = time.time() - start_time

        if exc_holder[0] is not None:
            exc = exc_holder[0]
            if isinstance(exc, httpx.TimeoutException):
                confirmed, c_status, c_data = self.cancel(
                    execution_id=effective_execution_id,
                    tenant_id=effective_tenant_id,
                    timeout=5.0,
                )
                if not confirmed:
                    self.record_unresolved(
                        execution_id=effective_execution_id,
                        organization_id=effective_tenant_id,
                        command=command_name,
                        status=c_status,
                        message=c_data.get("message", "Timeout cancellation unconfirmed"),
                    )
                return TestExecutionResult(
                    success=False,
                    exit_code=-1,
                    passed_count=0,
                    failed_count=0,
                    stdout="",
                    stderr=f"REMOTE_WORKER_TIMEOUT: Worker request timed out after {http_timeout:.1f}s.",
                    duration_seconds=duration,
                    error_summary=f"BLOCKED_BY_SANDBOX_UNAVAILABLE: REMOTE_WORKER_TIMEOUT after {http_timeout:.1f}s",
                )
            else:
                return TestExecutionResult(
                    success=False,
                    exit_code=-1,
                    passed_count=0,
                    failed_count=0,
                    stdout="",
                    stderr=f"REMOTE_WORKER_CONNECTION_ERROR: {exc.__class__.__name__}",
                    duration_seconds=duration,
                    error_summary=f"BLOCKED_BY_SANDBOX_UNAVAILABLE: REMOTE_WORKER_CONNECTION_ERROR: {exc.__class__.__name__}",
                )

        resp = resp_holder[0]
        if resp is None:
            return TestExecutionResult(
                success=False,
                exit_code=-1,
                passed_count=0,
                failed_count=0,
                stdout="",
                stderr="NO_RESPONSE_RECEIVED: Worker request returned None.",
                duration_seconds=duration,
                error_summary="BLOCKED_BY_SANDBOX_UNAVAILABLE: NO_RESPONSE_RECEIVED",
            )

        # 6. Handle HTTP response status
        if resp.status_code == 401:
            return TestExecutionResult(
                success=False,
                exit_code=-1,
                passed_count=0,
                failed_count=0,
                stdout="",
                stderr="UNAUTHORIZED: Remote sandbox worker rejected the authentication token.",
                duration_seconds=duration,
                error_summary="BLOCKED_BY_SANDBOX_UNAVAILABLE: WORKER_UNAUTHORIZED",
            )
        elif resp.status_code == 413:
            return TestExecutionResult(
                success=False,
                exit_code=-1,
                passed_count=0,
                failed_count=0,
                stdout="",
                stderr="REQUEST_TOO_LARGE: Remote worker rejected request body as oversized.",
                duration_seconds=duration,
                error_summary="BLOCKED_BY_SANDBOX_UNAVAILABLE: REQUEST_TOO_LARGE",
            )
        elif resp.status_code != 200:
            return TestExecutionResult(
                success=False,
                exit_code=-1,
                passed_count=0,
                failed_count=0,
                stdout="",
                stderr=f"WORKER_HTTP_ERROR_{resp.status_code}: {resp.text[:300]}",
                duration_seconds=duration,
                error_summary=f"BLOCKED_BY_SANDBOX_UNAVAILABLE: WORKER_HTTP_ERROR_{resp.status_code}",
            )

        # 7. Parse and map response fields
        try:
            data = resp.json()
            if not isinstance(data, dict):
                raise ValueError("Worker response body is not a JSON object.")

            required_fields = [
                "status", "success", "exit_code", "passed_count",
                "failed_count", "stdout", "stderr", "duration_seconds"
            ]
            missing = [f for f in required_fields if f not in data]
            if missing:
                raise ValueError(f"Worker response missing required fields: {missing}")

            worker_status = data["status"]
            if worker_status == "cancelled":
                return TestExecutionResult(
                    success=False,
                    exit_code=int(data.get("exit_code", -15)),
                    passed_count=0,
                    failed_count=0,
                    stdout=data.get("stdout", ""),
                    stderr=data.get("stderr", "Execution cancelled by worker"),
                    duration_seconds=float(data.get("duration_seconds", duration)),
                    error_summary="EXECUTION_CANCELLED",
                )
            elif worker_status == "sandbox_unavailable":
                return TestExecutionResult(
                    success=False,
                    exit_code=-1,
                    passed_count=0,
                    failed_count=0,
                    stdout=data.get("stdout", ""),
                    stderr=data.get("stderr", ""),
                    duration_seconds=float(data.get("duration_seconds", duration)),
                    error_summary="BLOCKED_BY_SANDBOX_UNAVAILABLE: Remote worker reported sandbox unavailable.",
                )
            elif worker_status == "worker_error":
                return TestExecutionResult(
                    success=False,
                    exit_code=-1,
                    passed_count=0,
                    failed_count=0,
                    stdout=data.get("stdout", ""),
                    stderr=data.get("stderr", ""),
                    duration_seconds=float(data.get("duration_seconds", duration)),
                    error_summary="BLOCKED_BY_SANDBOX_UNAVAILABLE: Remote worker encountered an execution error.",
                )
            elif worker_status == "timeout":
                return TestExecutionResult(
                    success=False,
                    exit_code=-1,
                    passed_count=0,
                    failed_count=0,
                    stdout=data.get("stdout", ""),
                    stderr=data.get("stderr", ""),
                    duration_seconds=float(data.get("duration_seconds", duration)),
                    error_summary=f"Timeout expired after {timeout} seconds.",
                )

            # Normal completed execution
            return TestExecutionResult(
                success=bool(data["success"]),
                exit_code=int(data["exit_code"]),
                passed_count=int(data["passed_count"]),
                failed_count=int(data["failed_count"]),
                stdout=str(data["stdout"]),
                stderr=str(data["stderr"]),
                duration_seconds=float(data["duration_seconds"]),
                error_summary=data.get("error_summary"),
            )
        except Exception as e:
            return TestExecutionResult(
                success=False,
                exit_code=-1,
                passed_count=0,
                failed_count=0,
                stdout="",
                stderr=f"MALFORMED_WORKER_RESPONSE: {str(e)}",
                duration_seconds=duration,
                error_summary=f"BLOCKED_BY_SANDBOX_UNAVAILABLE: MALFORMED_WORKER_RESPONSE: {str(e)}",
            )
