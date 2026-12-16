"""Public Interactive & Restricted-Live Recruiter Demo API.

Exposes:
- GET  /api/v1/demo/presets       : 3 bundled sample presets + pre-recorded Phase 2 replays.
- POST /api/v1/demo/run           : Trigger a live run on a bundled preset ONLY, rate-limited (5/hr/IP).
- GET  /api/v1/demo/runs/{run_id} : Read-only status polling scoped strictly to public demo runs.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import threading
import time
import uuid
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Request, Response, status
from pydantic import BaseModel, Field

from backend.api.models import RunStatusResponse
from backend.graph.runner import AgentRunner
from backend.observability.store import telemetry_store
from backend.sandbox.runner import (
    DEMO_REPOS_ROOT,
    authorize_demo_workspace,
    check_sandbox_capability,
    get_active_sandbox_mode,
    is_demo_sandbox_enabled,
)
from backend.vcs.workspace_paths import resolve_workspace_path

DEMO_ORGANIZATION_ID = "demo-public"
DEMO_USER_ID = "demo-visitor"
REPLAYS_PATH = (
    Path(__file__).resolve().parent.parent.parent / "benchmarks" / "results" / "demo_replays.json"
)


class DemoPresetDefinition(BaseModel):
    preset_id: str
    title: str
    subtitle: str
    category: str
    default_prompt: str
    target_files: List[str]
    highlights: List[str]
    replay: Optional[Dict[str, Any]] = None


class DemoPresetsResponse(BaseModel):
    demo_sandbox_mode: bool
    sandbox_mode: str
    rate_limit_per_hour: int
    remaining_quota: int
    presets: List[DemoPresetDefinition]


class StartDemoRunRequest(BaseModel):
    preset_id: str = Field(description="Must be one of the bundled demo preset IDs.")
    user_message: Optional[str] = Field(
        default=None,
        max_length=1000,
        description="Optional override task instruction; defaults to the preset's curated prompt.",
    )


class StartDemoRunResponse(BaseModel):
    run_id: str
    preset_id: str
    status: str
    sandbox_mode: str
    remaining_quota: int
    rate_limit: int
    reset_seconds: int
    message: str


_PRESET_CATALOG: List[Dict[str, Any]] = [
    {
        "preset_id": "ledger-service",
        "title": "Multi-File Currency & Idempotency Bug",
        "subtitle": "Decimal ROUND_HALF_UP precision + replay-safe account debiting",
        "category": "Multi-File Logic Bug",
        "default_prompt": (
            "Fix cross-currency ROUND_HALF_UP conversion in ledger/currency.py and ensure "
            "replayed idempotency_key transfers in ledger/service.py return the cached "
            "TransferResult before debiting the source account."
        ),
        "target_files": ["ledger/currency.py", "ledger/service.py"],
        "highlights": [
            "Hybrid BM25+FAISS multi-file localization",
            "6-gate QA verification across dependent modules",
            "SHA-256 tamper-evident HITL patch approval binding",
        ],
    },
    {
        "preset_id": "config-parser",
        "title": "Security Gate & Auto-Revision Guardrail",
        "subtitle": "Blocks unsafe eval()/os.system() and revises to AST-whitelisted arithmetic",
        "category": "Security Policy & Auto-Revision",
        "default_prompt": (
            "Update parse_numeric_expr in parser/loader.py to safely evaluate simple integer "
            "binary arithmetic expressions like '30 * 2' and '1024 + 512' using ast.parse "
            "without eval() or exec(), and raise ConfigValidationError for unsafe payloads."
        ),
        "target_files": ["parser/loader.py"],
        "highlights": [
            "Static AST security scanner blocks unsafe primitives pre-execution",
            "Self-correction revision loop rewrites patch safely",
            "Policy & protected-path checks verified before approval",
        ],
    },
    {
        "preset_id": "rate-limiter",
        "title": "Sliding-Window Boundary Regression",
        "subtitle": "Fixes <= cutoff eviction off-by-one and verifies boundary unit tests",
        "category": "Boundary Edge Case",
        "default_prompt": (
            "Fix SlidingWindowLimiter._evict_expired in limiter/window.py so timestamps at "
            "exact cutoff (ts <= cutoff) are evicted consistently with remaining(), passing "
            "all boundary unit tests."
        ),
        "target_files": ["limiter/window.py"],
        "highlights": [
            "Sub-millisecond AST chunk retrieval",
            "Isolated disposable workspace pytest + ruff + mypy verification",
            "Deterministic audit trail & per-node LLM telemetry",
        ],
    },
]

_ALLOWED_PRESET_IDS = {p["preset_id"] for p in _PRESET_CATALOG}


class SlidingWindowRateLimiter:
    """Thread-safe per-IP sliding-window rate limiter (fail-closed)."""

    def __init__(self, max_requests: int = 5, window_seconds: int = 3600) -> None:
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._lock = threading.Lock()
        self._hits: Dict[str, List[float]] = defaultdict(list)

    def _prune(self, key: str, now: float) -> List[float]:
        cutoff = now - self.window_seconds
        kept = [ts for ts in self._hits.get(key, []) if ts > cutoff]
        if kept:
            self._hits[key] = kept
        else:
            self._hits.pop(key, None)
        return kept

    def inspect(self, key: str, now: Optional[float] = None) -> tuple[int, int]:
        """Returns (remaining_quota, reset_seconds) without consuming a slot."""
        ts = time.time() if now is None else now
        with self._lock:
            kept = self._prune(key, ts)
            remaining = max(0, self.max_requests - len(kept))
            reset_s = int(max(1, self.window_seconds - (ts - kept[0]))) if kept else 0
            return remaining, reset_s

    def check_and_consume(self, key: str, now: Optional[float] = None) -> tuple[bool, int, int]:
        """Atomically checks and consumes 1 quota unit. Returns (allowed, remaining, retry_after_s)."""
        ts = time.time() if now is None else now
        with self._lock:
            kept = self._prune(key, ts)
            if len(kept) >= self.max_requests:
                retry_after = int(max(1, (kept[0] + self.window_seconds) - ts))
                return False, 0, retry_after
            kept.append(ts)
            self._hits[key] = kept
            remaining = max(0, self.max_requests - len(kept))
            reset_s = int(max(1, self.window_seconds - (ts - kept[0])))
            return True, remaining, reset_s

    def reset(self) -> None:
        with self._lock:
            self._hits.clear()


demo_rate_limiter = SlidingWindowRateLimiter(max_requests=5, window_seconds=3600)


def _get_client_ip(request: Request) -> str:
    xff = request.headers.get("x-forwarded-for", "").strip()
    if xff:
        return xff.split(",")[0].strip()
    if request.client and request.client.host:
        return request.client.host
    return "unknown"


def _load_replays() -> Dict[str, Any]:
    if not REPLAYS_PATH.exists():
        return {}
    try:
        data = json.loads(REPLAYS_PATH.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _provision_demo_workspace(preset_id: str, project_id: str) -> str:
    """Clones a fresh copy of demo_repos/<preset_id> into the demo org workspace and authorizes it."""
    if preset_id not in _ALLOWED_PRESET_IDS:
        raise ValueError(f"Unsupported demo preset: {preset_id}")

    src_dir = (DEMO_REPOS_ROOT / preset_id).resolve()
    if not src_dir.exists() or DEMO_REPOS_ROOT not in src_dir.parents:
        raise FileNotFoundError(f"Bundled demo repository missing for preset '{preset_id}'.")

    dest_str = resolve_workspace_path(DEMO_ORGANIZATION_ID, project_id)
    if not dest_str:
        raise RuntimeError("Failed to resolve isolated demo workspace path.")

    dest_dir = Path(dest_str).resolve()
    if dest_dir.exists():
        shutil.rmtree(dest_dir)
    dest_dir.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(src_dir, dest_dir)

    subprocess.run(["git", "init"], cwd=dest_dir, capture_output=True, check=True)
    subprocess.run(["git", "config", "user.name", "Demo Bot"], cwd=dest_dir, capture_output=True, check=True)
    subprocess.run(["git", "config", "user.email", "demo@local.test"], cwd=dest_dir, capture_output=True, check=True)
    subprocess.run(["git", "add", "."], cwd=dest_dir, capture_output=True, check=True)
    subprocess.run(["git", "commit", "-m", "initial demo baseline"], cwd=dest_dir, capture_output=True, check=True)

    authorize_demo_workspace(str(dest_dir))
    return str(dest_dir)


def _has_any_llm_key() -> bool:
    for env_key in ("NVIDIA_API_KEY", "GOOGLE_API_KEY", "GEMINI_API_KEY", "GROQ_API_KEY", "OPENAI_API_KEY"):
        if os.getenv(env_key, "").strip():
            return True
    return False


def create_demo_router(get_runner_dep: Any = None) -> APIRouter:
    router = APIRouter(prefix="/api/v1/demo", tags=["Demo"])
    if get_runner_dep is None:
        def _default_runner(request: Request) -> AgentRunner:
            return request.app.state.runner
        runner_dep = _default_runner
    else:
        runner_dep = get_runner_dep

    @router.get(
        "/presets",
        response_model=DemoPresetsResponse,
        summary="List bundled interactive demo presets with captured replays",
    )
    def list_demo_presets(request: Request) -> DemoPresetsResponse:
        client_ip = _get_client_ip(request)
        remaining, _ = demo_rate_limiter.inspect(client_ip)
        replays = _load_replays()

        presets: List[DemoPresetDefinition] = []
        for entry in _PRESET_CATALOG:
            pid = entry["preset_id"]
            presets.append(
                DemoPresetDefinition(
                    preset_id=pid,
                    title=entry["title"],
                    subtitle=entry["subtitle"],
                    category=entry["category"],
                    default_prompt=entry["default_prompt"],
                    target_files=list(entry["target_files"]),
                    highlights=list(entry["highlights"]),
                    replay=replays.get(pid),
                )
            )

        return DemoPresetsResponse(
            demo_sandbox_mode=is_demo_sandbox_enabled(),
            sandbox_mode=get_active_sandbox_mode(),
            rate_limit_per_hour=demo_rate_limiter.max_requests,
            remaining_quota=remaining,
            presets=presets,
        )

    @router.post(
        "/run",
        response_model=StartDemoRunResponse,
        status_code=status.HTTP_202_ACCEPTED,
        summary="Trigger a live sandboxed AI run on one of the 3 bundled demo presets",
    )
    def start_demo_run(
        payload: StartDemoRunRequest,
        request: Request,
        response: Response,
        background_tasks: BackgroundTasks,
        runner_instance: AgentRunner = Depends(runner_dep),
    ) -> StartDemoRunResponse:
        preset_id = (payload.preset_id or "").strip()
        if preset_id not in _ALLOWED_PRESET_IDS:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=(
                    f"DEMO_PRESET_REQUIRED: preset_id '{preset_id}' is not an authorized bundled "
                    f"preset. Allowed presets: {sorted(_ALLOWED_PRESET_IDS)}."
                ),
            )

        capability = check_sandbox_capability()
        if not capability.available:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=f"DEMO_SANDBOX_UNAVAILABLE: {capability.reason}",
            )

        client_ip = _get_client_ip(request)
        allowed, remaining, retry_after = demo_rate_limiter.check_and_consume(client_ip)
        if not allowed:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail=(
                    "Rate limit exceeded: max 5 live demo runs per hour per IP. "
                    "Use Instant Interactive Replay immediately or retry after cooldown."
                ),
                headers={
                    "Retry-After": str(retry_after),
                    "X-RateLimit-Remaining": "0",
                },
            )

        if not _has_any_llm_key():
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=(
                    "DEMO_LLM_KEY_MISSING: Server has no LLM provider key configured for live AI runs. "
                    "Use Instant Interactive Replay instead."
                ),
            )

        preset_meta = next(p for p in _PRESET_CATALOG if p["preset_id"] == preset_id)
        user_msg = (payload.user_message or "").strip() or preset_meta["default_prompt"]
        run_id = f"demo_{uuid.uuid4().hex[:12]}"
        project_id = f"{preset_id}-{run_id}"

        _provision_demo_workspace(preset_id, project_id)

        runner_instance.register_run(
            run_id=run_id,
            metadata={"demo_preset": preset_id, "sandbox_mode": capability.backend},
            organization_id=DEMO_ORGANIZATION_ID,
        )
        background_tasks.add_task(
            runner_instance.start_run,
            run_id=run_id,
            user_message=user_msg,
            project_id=project_id,
            metadata={"demo_preset": preset_id, "sandbox_mode": capability.backend},
            organization_id=DEMO_ORGANIZATION_ID,
            user_id=DEMO_USER_ID,
            repository_id=None,
        )

        response.headers["X-RateLimit-Remaining"] = str(remaining)
        return StartDemoRunResponse(
            run_id=run_id,
            preset_id=preset_id,
            status="RUNNING",
            sandbox_mode=capability.backend,
            remaining_quota=remaining,
            rate_limit=demo_rate_limiter.max_requests,
            reset_seconds=retry_after,
            message="Live demo run dispatched in restricted demo sandbox.",
        )

    @router.get(
        "/runs/{run_id}",
        response_model=RunStatusResponse,
        summary="Poll read-only status of a public demo run",
    )
    def get_demo_run_status(
        run_id: str,
        runner_instance: AgentRunner = Depends(runner_dep),
    ) -> RunStatusResponse:
        if not run_id.startswith("demo_"):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Public demo endpoint may only query demo_* runs.",
            )
        status_resp = runner_instance.get_status(run_id=run_id, organization_id=DEMO_ORGANIZATION_ID)
        if not status_resp or status_resp.status == "NOT_FOUND":
            rec = telemetry_store.get_run(run_id, DEMO_ORGANIZATION_ID)
            if not rec:
                raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Demo run '{run_id}' not found.")
        return status_resp

    @router.get(
        "/runs/{run_id}/events",
        summary="List read-only chronological events for a public demo run",
    )
    def get_demo_run_events(run_id: str) -> Dict[str, Any]:
        if not run_id.startswith("demo_"):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Public demo endpoint may only query demo_* runs.",
            )
        events = telemetry_store.list_events(run_id=run_id, organization_id=DEMO_ORGANIZATION_ID)
        if not events:
            rec = telemetry_store.get_run(run_id, DEMO_ORGANIZATION_ID)
            if not rec:
                raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Demo run '{run_id}' not found.")
        return {"run_id": run_id, "events": [e.model_dump() if hasattr(e, "model_dump") else e for e in events]}

    return router
