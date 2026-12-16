"""
Configuration for the sandbox worker.

Every resource limit is environment-configurable but ALWAYS clamped to a
hard, non-overridable ceiling defined in this module - a misconfigured or
malicious SANDBOX_WORKER_* environment value can never push a limit past
what's hardcoded here. A client request is, separately, always clamped to
these same effective values (never trusted to request more). This mirrors
the "no single knob can ever exceed a hard ceiling" discipline
backend/sandbox/runner.py's SANDBOX_EXECUTION_BACKEND handling already
applies on the control-plane side.
"""
import os


def _clamped_float(env_name: str, default: float, hard_max: float, hard_min: float = 0.0) -> float:
    raw = os.getenv(env_name)
    try:
        value = float(raw) if raw not in (None, "") else default
    except (TypeError, ValueError):
        value = default
    return max(hard_min, min(value, hard_max))


def _clamped_int(env_name: str, default: int, hard_max: int, hard_min: int = 0) -> int:
    raw = os.getenv(env_name)
    try:
        value = int(raw) if raw not in (None, "") else default
    except (TypeError, ValueError):
        value = default
    return max(hard_min, min(value, hard_max))


# --- Hard ceilings: no environment value, and no client-requested value,
# can ever exceed these, regardless of how they are configured. ---
HARD_MAX_CPUS = 1.0
HARD_MAX_MEMORY_MB = 512
HARD_MAX_PIDS = 128
HARD_MAX_SOFT_TIMEOUT_SECONDS = 60.0
HARD_MAX_HARD_TIMEOUT_SECONDS = 90.0
# The byte/count limits below have no separate "tuning room" above the
# demo defaults - the defaults given in the Stage 2A spec effectively
# *are* the ceiling for these; only the resource limits above (which have
# a legitimate reason to be tuned per deployment) get daylight between
# their default and their hard ceiling.
HARD_MAX_REQUEST_BODY_BYTES = 5 * 1024 * 1024
HARD_MAX_FILES = 200
HARD_MAX_FILE_BYTES = 512 * 1024
HARD_MAX_TOTAL_WORKSPACE_BYTES = 5 * 1024 * 1024
HARD_MAX_STDOUT_BYTES = 256 * 1024
HARD_MAX_STDERR_BYTES = 256 * 1024

# --- Effective, configurable-but-clamped operating values. ---
CPUS = _clamped_float("SANDBOX_WORKER_CPUS", 0.5, HARD_MAX_CPUS, hard_min=0.1)
MEMORY_MB = _clamped_int("SANDBOX_WORKER_MEMORY_MB", 256, HARD_MAX_MEMORY_MB, hard_min=64)
PIDS_LIMIT = _clamped_int("SANDBOX_WORKER_PIDS_LIMIT", 64, HARD_MAX_PIDS, hard_min=8)
SOFT_TIMEOUT_SECONDS = _clamped_float(
    "SANDBOX_WORKER_SOFT_TIMEOUT_SECONDS", 30.0, HARD_MAX_SOFT_TIMEOUT_SECONDS, hard_min=1.0
)
HARD_TIMEOUT_SECONDS = _clamped_float(
    "SANDBOX_WORKER_HARD_TIMEOUT_SECONDS", 45.0, HARD_MAX_HARD_TIMEOUT_SECONDS, hard_min=SOFT_TIMEOUT_SECONDS + 1.0
)
MAX_REQUEST_BODY_BYTES = _clamped_int(
    "SANDBOX_WORKER_MAX_REQUEST_BODY_BYTES", HARD_MAX_REQUEST_BODY_BYTES, HARD_MAX_REQUEST_BODY_BYTES, hard_min=1024
)
MAX_FILES = _clamped_int("SANDBOX_WORKER_MAX_FILES", HARD_MAX_FILES, HARD_MAX_FILES, hard_min=1)
MAX_FILE_BYTES = _clamped_int("SANDBOX_WORKER_MAX_FILE_BYTES", HARD_MAX_FILE_BYTES, HARD_MAX_FILE_BYTES, hard_min=1)
MAX_TOTAL_WORKSPACE_BYTES = _clamped_int(
    "SANDBOX_WORKER_MAX_TOTAL_WORKSPACE_BYTES", HARD_MAX_TOTAL_WORKSPACE_BYTES, HARD_MAX_TOTAL_WORKSPACE_BYTES, hard_min=1024
)
MAX_STDOUT_BYTES = _clamped_int(
    "SANDBOX_WORKER_MAX_STDOUT_BYTES", HARD_MAX_STDOUT_BYTES, HARD_MAX_STDOUT_BYTES, hard_min=256
)
MAX_STDERR_BYTES = _clamped_int(
    "SANDBOX_WORKER_MAX_STDERR_BYTES", HARD_MAX_STDERR_BYTES, HARD_MAX_STDERR_BYTES, hard_min=256
)

# --- Auth: the worker's own credential, unrelated to any application
# secret. Empty/unset means "fail closed" - see sandbox_worker/auth.py. ---
WORKER_AUTH_TOKEN = (os.getenv("WORKER_AUTH_TOKEN") or os.getenv("SANDBOX_WORKER_AUTH_TOKEN", "")).strip()

# --- Tenant HMAC Authentication & Replay Protection ---
# Deployed as a single-process worker instance. The in-memory nonce cache
# provides replay prevention within a single worker instance. If scaled to
# multiple worker processes/nodes in the future, a shared backing store
# (e.g., Redis or distributed token cache) is required.
# WORKER_AUTH_TOKEN and TENANT_SIGNING_SECRET are kept strictly separate:
# WORKER_AUTH_TOKEN verifies service-level caller authenticity, while
# TENANT_SIGNING_SECRET validates tenant identity and request integrity.
TENANT_SIGNING_SECRET = (os.getenv("TENANT_SIGNING_SECRET") or os.getenv("SANDBOX_WORKER_TENANT_SIGNING_SECRET", "")).strip()
TENANT_SIGNING_SECRET_PREVIOUS = (os.getenv("TENANT_SIGNING_SECRET_PREVIOUS") or os.getenv("SANDBOX_WORKER_TENANT_SIGNING_SECRET_PREVIOUS", "")).strip()

AUTH_TIMESTAMP_MAX_DRIFT_SECONDS = 60.0
NONCE_CACHE_TTL_SECONDS = 120.0
SHUTDOWN_TIMEOUT_SECONDS = 5.0

# --- The hardened execution image (see sandbox_worker/image/) that every
# container is launched from. Never "latest" in a real deployment - pin a
# digest once the image is built and published (Stage 2B/3 concern). ---
SANDBOX_IMAGE = os.getenv("SANDBOX_WORKER_IMAGE", "sandbox-worker-exec:latest")

# --- Root directory under which per-run directories are created. None
# means the OS temp directory (tempfile.gettempdir()). ---
RUN_ROOT = os.getenv("SANDBOX_WORKER_RUN_ROOT") or None

# --- Non-root UID:GID the container runs as (baked into the image). ---
CONTAINER_USER = os.getenv("SANDBOX_WORKER_CONTAINER_USER", "1000:1000")

POLL_INTERVAL_SECONDS = 0.2
