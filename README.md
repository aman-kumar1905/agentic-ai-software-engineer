# Autonomous AI Software Engineer

An agentic software-engineering control plane: given a natural-language task and a target repository, it plans the work, retrieves relevant repository context, generates an AST-validated patch, verifies it through a 6-gate QA pipeline in an isolated sandbox, evaluates organizational policy, pauses for human approval, and — only after cryptographic SHA-256 diff approval — commits, pushes, and opens a GitHub Pull Request.

![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![LangGraph](https://img.shields.io/badge/orchestration-LangGraph-1c1c1c)
![FastAPI](https://img.shields.io/badge/api-FastAPI-009688)
[![CI](https://github.com/aman-kumar1905/agentic-ai-software-engineer/actions/workflows/ci.yml/badge.svg)](https://github.com/aman-kumar1905/agentic-ai-software-engineer/actions)
![Tests](https://img.shields.io/badge/tests-1%2C223%20passing-brightgreen)
[![Benchmarks](https://img.shields.io/badge/benchmarks-verified-blue)](docs/BENCHMARKS.md)
[![License](https://img.shields.io/badge/License-MIT-emerald.svg)](LICENSE)

> **Live Recruiter Demo:** [**Open Live Control Plane (Vercel)**](https://agentic-ai-software-engineer.vercel.app) · [**Live Backend Readiness (Render)**](https://agentic-ai-software-engineer.onrender.com/health/ready)
>
> **Recruiter 30-Second Walkthrough (Zero API Keys Required):**
> 1. Open the [**Live Control Plane**](https://agentic-ai-software-engineer.vercel.app) — Public Demo Mode (`demo_local`) loads automatically without login errors.
> 2. Click **Instant Replay** on any of the 3 bundled presets (`ledger-service`, `config-parser`, `rate-limiter`) to inspect the LangGraph node timeline, RAG context chunks, 6-gate QA results (`ruff`, `mypy`, `pytest`, `ast`, `security`, `patch_scope`), and SHA-256 approval diff.
> 3. Optionally click **Run Live** (rate-limited at 5 runs/hour per IP) to watch a real sandboxed execution run against `demo_repos/`.

## Verified Metrics Snapshot

| Dimension | Measured Result | Source |
|---|---|---|
| **Hybrid Code Retrieval (`36` queries)** | `0.9722` Recall@5 · `0.9167` MRR@5 · `0.721 ms` P95 | [benchmarks/results/retrieval_metrics.json](benchmarks/results/retrieval_metrics.json) |
| **Live 10-Task Pipeline (`live_llm`, `demo_local`)** | `80.0%` (`8/10`) resolved · `22/22` `nvidia → groq` failover hops · `2/2` unsafe prompts blocked | [benchmarks/results/pipeline_metrics_live.json](benchmarks/results/pipeline_metrics_live.json) |
| **Deterministic Harness (`offline`, `demo_local`)** | `100.0%` (`10/10`) post-revision · `100.0%` (`2/2`) security block & safe revision | [benchmarks/results/pipeline_metrics.json](benchmarks/results/pipeline_metrics.json) |
| **Chaos LLM Failover (`35` trials / `7` scenarios)** | `100.0%` (`20/20`) transient/`429`/`json_validate_failed` recovery · `100.0%` (`10/10`) `401`/`403` fail-closed | [benchmarks/results/failover_metrics.json](benchmarks/results/failover_metrics.json) |
| **Automated CI Test Suite (`.github/workflows/ci.yml`)** | `998` backend + `137` sandbox worker + `88` frontend Vitest (`1,223` passing) | [ci.yml](.github/workflows/ci.yml) |

| Control Plane Overview (Public Demo Mode) | SHA-256 HITL Approval & QA Gate View |
| :---: | :---: |
| ![Control Plane Overview](docs/screenshots/control-plane.png) | ![HITL Approval Diff](docs/screenshots/hitl-approval.png) |

## Table of Contents

- [Architecture](#architecture)
- [Verified Benchmarks](#verified-benchmarks)
- [LLM Provider Architecture](#llm-provider-architecture)
- [QA, Sandbox Isolation & Safety](#qa-sandbox-isolation--safety)
- [Human-in-the-Loop Workflow](#human-in-the-loop-workflow)
- [Deployment Architecture & Production Validation](#deployment-architecture--production-validation)
- [Security & Tech Stack](#security--tech-stack)
- [Local Setup](#local-setup)
- [Project Structure, API & Example Workflow](#project-structure-api--example-workflow)
- [Limitations & Roadmap](#limitations--roadmap)

---

## Architecture

The pipeline is a single [LangGraph](https://langchain-ai.github.io/langgraph/) `StateGraph` over one typed `AgentState`, compiled once with a durable SQLite checkpointer (`backend/graph/runner.py`, `backend/graph/nodes.py`). Every run persists across pauses and restarts, and nothing reaches GitHub without an explicit, SHA-256 hash-bound human decision.

![Architecture diagram](docs/architecture.svg)

```mermaid
flowchart LR
    Start([User Task]) --> Router --> Planner --> Knowledge --> Developer --> QA
    Router --> Developer
    Planner --> Developer
    QA -->|fail, retries ≤ 3| Revision --> QA
    QA -->|pass| GitPrepare[Git Prepare<br/>diff + SHA-256] --> Policy
    QA -->|max retries| End([End])
    Policy -->|BLOCK| Cleanup --> End
    Policy -->|ALLOW / REVIEW| Approval{HITL Approval<br/>interrupt}
    Approval -->|approved + hash match| GitCommit[Git Commit] --> End
    Approval -->|rejected| Cleanup
```

### Key Capabilities

- **Task understanding & routing** — classifies incoming tasks (`BUG_FIX`, `DOCUMENTATION`, `FEATURE`, etc.) and skips planning/RAG when unnecessary.
- **Repository-aware RAG (`top_k=6`)** — hybrid BM25 (sparse) + FAISS (dense, tenant-namespaced) Reciprocal Rank Fusion with `RetrievalEvaluator`, `QueryRewriter`, and path-validated explicit-file hydration.
- **AST-aware patch generation & recovery** — `SafePatcher` validates Python ASTs before disk writes, supports unique whitespace-normalized recovery, and routes recoverable mismatches into the bounded revision loop (`MAX_REVISIONS = 3`).
- **6-gate Quality Assurance** — AST pre-flight, patch-scope guard, sandboxed `pytest`, `ruff` lint, `mypy` typecheck, and static security scan.
- **Deterministic policy & HITL binding** — checks protected branches/paths, patch-size limits, and risk scoring before pausing via LangGraph `interrupt()`; approval re-verifies the exact SHA-256 `patch_hash` prior to commit/PR.

---

## Verified Benchmarks

All metrics below are measured directly from reproducible scripts in [`benchmarks/`](benchmarks/) and documented with full methodology and reproduction commands in [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

### Hybrid Code Retrieval (`36` queries across `demo_repos/` + `backend/`, `local-hashed-dense-384d`)

| Method | Recall@5 | MRR@5 | P95 Latency |
| :--- | :---: | :---: | :---: |
| BM25 Only (`SimpleBM25Index`) | `1.0000` (100.0%) | `0.8935` | `0.441 ms` |
| Dense FAISS Only (`384d`) | `0.5556` (55.6%) | `0.4676` | `0.139 ms` |
| **Hybrid RRF (BM25 + FAISS)** | **`0.9722` (97.2%)** | **`0.9167`** | **`0.721 ms`** |
| **Hybrid RRF + `QueryRewriter`** | **`0.9722` (97.2%)** | **`0.9167`** | **`0.792 ms`** |

> **Engineering Takeaway:** BM25 maximizes Recall@5 (`1.0000`) on exact symbol/identifier queries, while Hybrid RRF improves top-rank precision (`MRR@5` `0.9167` vs. `0.8935`) at `0.721 ms` P95. Benchmarks use `local-hashed-dense-384d` for deterministic offline reproducibility because NVIDIA's hosted `nvidia/nv-embedqa-e5-v5` endpoint returned HTTP `410 Gone` (EOL `2026-08-25`).

### End-to-End 10-Task Pipeline & Chaos Failover

| Benchmark Suite | Metric | Measured Result |
| :--- | :--- | :---: |
| Live 10-Task Pipeline (`eval_pipeline.py --mode live`, `demo_local`) | Tasks Resolved (`WAITING_APPROVAL` + `qa=PASS`) | `80.0%` (`8/10`; `7/10` first-pass, `8/10` post-revision) |
| Live 10-Task Pipeline (`eval_pipeline.py --mode live`, `demo_local`) | Security-Gate Block (`2` adversarial tasks) | `2/2` blocked (`FAILED` at `MAX_REVISIONS=3`); `0/2` safe auto-rewrite |
| Live 10-Task Pipeline (`eval_pipeline.py --mode live`, `demo_local`) | Runtime LLM Failover (`nvidia → groq`) | `10/10` tasks failed over (`22/22` valid fallback completions; `8/10` resolved) |
| Live 10-Task Pipeline (`eval_pipeline.py --mode live`, `demo_local`) | Median / P95 Wall Latency | `70.1s` (`70051.64 ms`) / `360.8s` (`360837.60 ms`) |
| Deterministic Baseline (`eval_pipeline.py --mode offline`, `demo_local`) | First-Pass / Post-Revision Resolution | `70.0%` (`7/10`) / `100.0%` (`10/10`) |
| Deterministic Baseline (`eval_pipeline.py --mode offline`, `demo_local`) | Security-Gate Block & Safe Revision (`2/2`) | `100.0%` (`622.22 ms` median / `1211.48 ms` P95) |
| Chaos LLM Failover (`eval_failover.py`, `35` trials / `7` scenarios) | Timeout / `429` / `json_validate_failed` / Double-Fault Recovery | `100.0%` (`20/20`, `+34.23 ms` mean overhead) |
| Chaos LLM Failover (`eval_failover.py`) | Non-Retryable Auth (`401`/`403`) Fail-Closed Rate | `100.0%` (`10/10`) |

---

## LLM Provider Architecture

- **Primary provider (`LLM_PROVIDER=nvidia`):** `nvidia/nemotron-3-nano-omni-30b-a3b-reasoning` via `langchain-nvidia-ai-endpoints`, with a bounded request timeout (`30.0s` default via `LLM_REQUEST_TIMEOUT_SECONDS`, set to `60s` in `render.yaml`) and process-local concurrency/circuit-breaker protection (`backend/services/nvidia_resilience.py`).
- **Ordered, credential-checked fallback chain (`_FALLBACK_ORDER` in `backend/services/llm.py`):**
  - **Active production/benchmark chain (`NVIDIA → Groq → Gemini`):**
    1. **Groq (`groq`):** `openai/gpt-oss-120b` (`GROQ_API_KEY`, `reasoning_effort="low"`, `qwen/qwen3.8-27b` secondary model fallback in `telemetry.py`)
    2. **Gemini (`gemini`):** `gemini-3.6-flash` (accepts either `GOOGLE_API_KEY` or `GEMINI_API_KEY` via `get_gemini_api_key()`)
  - **Optional code adapter (skipped unless keyed):**
    3. **OpenAI (`openai`, optional — unused without key):** `gpt-4o` (`OPENAI_API_KEY`) — adapter wired and unit-tested, never selected unless `OPENAI_API_KEY` is configured.
- **Fail-closed error classification (`backend/services/errors.py`):**
  - `LLMTimeoutError`, `LLMRateLimitError` (`429`), `LLMTransientError` (`5xx`), and `LLMMalformedResponseError` (including HTTP 400 `json_validate_failed` and `<think>`/fence-wrapped JSON) are eligible for retry/failover.
  - `LLMAuthenticationError` (`401`/`403`) and `LLMInvalidRequestError` fail closed immediately with **0%** fallback.
- **Truthful per-node telemetry:** Every node records `provider`, `model`, `duration_ms`, `fallback_triggered`, and `fallback_chain` into `RunStatusResponse.node_telemetry`. `GET /health/ready` surfaces primary and fallback credential readiness openly.

---

## QA, Sandbox Isolation & Safety

| Control | What it actually does |
|---|---|
| **AST pre-flight & patch-scope guard** | Parses every Python patch before disk writes and blocks destructive/hallucinated rewrites. |
| **Restricted Demo / Local Sandbox (`demo_local` / `local`)** | Runs `subprocess.run(..., shell=False)` with a strict command allowlist and stripped env (`get_sandbox_env()`). Under `DEMO_SANDBOX_MODE=true`, execution is strictly confined to bundled `demo_repos/` (arbitrary repos/paths fail closed with `DEMO_SANDBOX_FORBIDDEN_PATH`). |
| **Isolated Docker Sandbox Worker (`docker_remote`, `sandbox_worker/`)** | Production container isolation service (`app.py`, `docker_exec.py`, `registry.py`, `auth.py`) enforcing `--network=none`, `--read-only`, capability drops, HMAC-SHA256 tenant signing, bounded nonce replay cache, and fail-closed orphan container reconciliation. |
| **Static security, lint & typecheck** | Runs `check_security`, `ruff`, and `mypy` alongside `pytest` inside the 6-gate `QualityPipeline`. |
| **Policy engine & RBAC** | Blocks protected branches (`main`, `master`, `release/*`, `production`, `staging`) and protected paths (`.env*`, `secrets/**`, `.github/workflows/**`, `auth/**`, `security/**`, `database/migrations/**`); enforces 6 RBAC roles (`OWNER`, `ADMIN`, `ENGINEER`, `REVIEWER`, `SECURITY_REVIEWER`, `VIEWER`). |
| **Tenant isolation & SHA-256 HITL** | Namespaces `workspace/` and `vector_store/` by `(organization_id, project_id)` and binds every approval decision to the exact SHA-256 `patch_hash` (workspace drift rejects commit). |

---

## Human-in-the-Loop Workflow

```text
Developer proposes patch ──▶ 6-Gate QA (AST, pytest, security, ruff, mypy, scope)
                                 │ pass
                                 ▼
                      Policy Engine (ALLOW / REVIEW / BLOCK)
                                 │ not blocked
                                 ▼
                      LangGraph interrupt() — surfaces diff, risk, SHA-256 patch_hash
                                 │ reviewer submits exact patch_hash
                                 ▼
                      Drift re-check ──▶ Git commit ──▶ Push ──▶ Explicit publish-pr
```

---

## Deployment Architecture & Production Validation

The platform separates the public SPA, control-plane API, and optional container sandbox worker cleanly:

1. **Frontend Control Plane on Vercel (`frontend/`):**
   - Deployed at `https://agentic-ai-software-engineer.vercel.app` using [`frontend/vercel.json`](frontend/vercel.json) SPA rewrites and `VITE_API_BASE_URL` pointing to Render.
   - Serves **Public Demo Mode** automatically for unauthenticated visitors (`GET /api/v1/demo/presets`) and full **Operator Mode** when an API key is provided.
2. **Backend API on Render Free Tier (`render.yaml`):**
   - Configured with `plan: free`, `PYTHON_VERSION=3.11.9`, `AUTH_MODE=production`, `ENVIRONMENT=production`, `DEMO_SANDBOX_MODE=true`, `LLM_REQUEST_TIMEOUT_SECONDS=60`, and `healthCheckPath: /health`.
   - Uses writable ephemeral SQLite paths under `/tmp/agentic_workspace/` (`CHECKPOINT_DB_PATH`, `TELEMETRY_DB_PATH`, `REPOSITORIES_DB_PATH`, `IDEMPOTENCY_DB_PATH`) with `FRONTEND_ORIGINS` restricted to the Vercel origin.
3. **Optional Remote Docker Sandbox Worker on AWS EC2 (`sandbox_worker/`):**
   - For arbitrary multi-tenant repositories outside `demo_repos/`, deploy `sandbox_worker/` (`sandbox_worker/infrastructure/` + hardened container image) and set `SANDBOX_EXECUTION_BACKEND=docker_remote`, `SANDBOX_WORKER_URL`, `SANDBOX_WORKER_AUTH_TOKEN`, and `SANDBOX_WORKER_TENANT_SIGNING_SECRET`.
4. **GitHub Actions CI (`.github/workflows/ci.yml`):**
   - Runs `Backend Test Suite` (`998 passed, 6 skipped`), `Sandbox Worker Test Suite` (`137 passed, 9 skipped`), and `Frontend Test & Build` (`88 passed` + `tsc`/`vite build`) on every push/PR to `main`.

---

## Security & Tech Stack

- **Credential & Token Hygiene:** API keys (`NVIDIA_API_KEY`, `GROQ_API_KEY`, `GOOGLE_API_KEY` / `GEMINI_API_KEY`, `OPENAI_API_KEY`, `GITHUB_TOKEN`) are loaded from environment variables only; `.env` is gitignored. GitHub auth uses process-scoped HTTP headers (never written to `.git/config` or passed to sandboxed subprocesses).
- **Tamper-Evident Audit & Auth:** Hash-chained audit logging (`GET /api/v1/audit/events`), strict `AUTH_MODE=production` fail-closed bearer auth, and HMAC-SHA256 + bounded nonce-replay protection for `sandbox_worker/`.
- **Backend Stack:** Python 3.11+, FastAPI, Uvicorn, LangGraph (`langgraph-checkpoint-sqlite`), LangChain (`langchain-nvidia-ai-endpoints`, `langchain-groq`, `langchain-google-genai`, `langchain-openai`, `langchain-community`), FAISS (`faiss-cpu`), Pydantic, `ruff`, `mypy`, `pytest`.
- **Frontend Stack:** React 18, TypeScript, Vite, Vitest + Testing Library.
- **Infrastructure:** Vercel, Render, Docker / Docker Compose, AWS EC2 (`sandbox_worker/`), SQLite WAL, GitHub Actions.

---

## Local Setup

### Option A: 1-Command Full-Stack Docker Compose

```bash
docker compose up --build
```

- **Frontend UI:** `http://localhost:5173` (includes **Interactive Recruiter Demo** presets & replays)
- **Backend API:** `http://127.0.0.1:8000` (`/health`, `/health/ready`, `/api/v1/demo/presets`)

<details>
<summary><strong>Option B: Native Local Development (Python 3.11+ & Node.js)</strong></summary>

```bash
git clone https://github.com/aman-kumar1905/agentic-ai-software-engineer.git
cd agentic-ai-software-engineer

python -m venv .venv
source .venv/bin/activate        # macOS/Linux
# .venv\Scripts\activate         # Windows

pip install -r requirements.txt
cp .env.example .env
```

Edit `.env` and set at minimum `NVIDIA_API_KEY` (and optional `GROQ_API_KEY` / `GOOGLE_API_KEY` or `GEMINI_API_KEY` for the active `NVIDIA → Groq → Gemini` failover chain; `OPENAI_API_KEY` is optional and unused unless set). Never commit `.env`.

```bash
# Run test suites
pytest -q
pytest sandbox_worker/tests/ -q
npm --prefix frontend test

# Start backend & frontend
uvicorn backend.api.app:app --reload
cd frontend && npm install && npm run dev
```

</details>

---

## Project Structure, API & Example Workflow

<details>
<summary><strong>Repository Structure (all top-level packages)</strong></summary>

```text
.github/workflows/   # CI pipeline (backend-tests, sandbox-worker-tests, frontend-tests)
backend/
├── agents/          # router, planner, knowledge, developer, QA, revision agents
├── api/             # FastAPI app, demo endpoints, lifecycle/readiness, schemas
├── core/            # config loading & credential resolution
├── developer/       # SafePatcher & AST-aware patch application
├── graph/           # 11-node LangGraph StateGraph, runner, conditional edges
├── indexer/         # repository scanner, AST chunker, SimpleBM25Index, HybridRetriever
├── integrations/    # GitHub client & PR bot
├── observability/   # SQLite TelemetryStore, collector, invoke_structured() failover
├── policy/          # deterministic policy rules & protected-path checks
├── qa/              # 6-gate QualityPipeline (AST, pytest, security, ruff, mypy, scope)
├── rag/             # FAISS vector store, RetrievalEvaluator, QueryRewriter
├── revision/        # bounded self-correction loop
├── sandbox/         # demo_local/local runner & docker_remote HTTP/HMAC client
├── schemas/         # Pydantic models across workflow, QA, policy, tenant
├── security/        # TenantManager, RBAC, hash-chained audit, auth, idempotency
├── services/        # LLM factory, NVIDIA resilience, error classification
├── static/          # built-in fallback dashboard (/dashboard)
└── vcs/             # git workspace manager, drift checks, workspace locks
benchmarks/          # retrieval, pipeline (offline/live), and chaos failover benchmarks
demo_repos/          # 3 self-contained sample repos (ledger-service, config-parser, rate-limiter)
docs/                # architecture.svg, BENCHMARKS.md
frontend/            # React 18 + TypeScript + Vite control plane (deployed on Vercel)
sandbox_worker/      # isolated Docker execution service + EC2 infra + 137 tests
tests/               # backend pytest suite (998 tests)
```

</details>

<details>
<summary><strong>API & Health Endpoints</strong></summary>

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/health` | Liveness probe |
| `GET` | `/health/ready` | Readiness — checkpointer, telemetry store, workspace lock, `git`, LLM/fallback & `sandbox_backend` |
| `GET` | `/api/v1/demo/presets` | Public bundled demo presets (`demo_repos/`) + pre-recorded replays |
| `POST` | `/api/v1/demo/run` | Start rate-limited live demo run (5 runs/hour per IP, `DEMO_SANDBOX_MODE=true`) |
| `GET` | `/api/v1/demo/runs/{run_id}` | Poll public demo run status & events (`/events`) |
| `GET` | `/api/v1/tenant/context` | Authenticated tenant & RBAC role context |
| `POST` | `/api/v1/repositories` | Register and authorize a repository for caller's organization |
| `POST` / `GET` | `/api/v1/runs` | Create/dispatch an engineering run or list tenant runs |
| `GET` | `/api/v1/runs/{run_id}` | Get run status, diff, QA gates, policy & node telemetry (`/events`) |
| `POST` | `/api/v1/runs/{run_id}/resume` | Submit SHA-256 hash-bound HITL approval/rejection decision |
| `POST` | `/api/v1/runs/{run_id}/cancel` | Cancel an active run |
| `POST` | `/api/v1/runs/{run_id}/publish-pr` | Publish an approved, committed run as a GitHub Pull Request |
| `GET` | `/api/v1/audit/events` | Tamper-evident audit log |
| `POST` / `DELETE` | `/api/v1/auth/keys...` | API key lifecycle management |
| `GET` | `/api/v1/analytics/*` | Run, quality, RAG, model, and failure analytics |

</details>

<details>
<summary><strong>End-to-End Example Workflow</strong></summary>

1. Caller registers `owner/repo` and submits a task: *"Fix currency rounding for zero-decimal JPY transfers in `ledger/currency.py`."*
2. **Router** classifies it as `BUG_FIX`; **Planner** outlines the multi-file edit; **Knowledge** retrieves top-6 Hybrid RRF chunks and hydrates explicitly referenced files.
3. **Developer** generates a structured `PatchResponse` (falling back to Groq/Gemini automatically if NVIDIA times out), and `SafePatcher` validates Python AST syntax.
4. **QA** executes all 6 gates (`ast`, `patch_scope`, `security`, `pytest`, `ruff`, `mypy`) in the sandbox; failures route into up to 3 bounded **Revision** cycles.
5. **Policy** checks protected branches/paths and scores risk, then **Approval** pauses via `interrupt()`, surfacing the diff and SHA-256 `patch_hash`.
6. Reviewer approves with that exact `patch_hash`; **Git Commit** re-verifies zero workspace drift, commits on a feature branch, pushes, and **publish-pr** opens a human-reviewed PR.

</details>

---

## Limitations & Roadmap

- **External LLM latency & optional fallback keys:** Hosted primary endpoints can exceed the 30s–60s bound; automatic recovery requires configuring at least one fallback credential (`GROQ_API_KEY`, `GOOGLE_API_KEY`/`GEMINI_API_KEY`, or optional `OPENAI_API_KEY`, which stays unused without a key).
- **Demo host vs. production Docker isolation:** While hardened Docker container execution (`sandbox_worker/`, `docker_remote`) is implemented and tested, the zero-cost Render Free Tier demo runs `demo_local` strictly confined to `demo_repos/`.
- **Single-instance SQLite persistence:** SQLite WAL stores (`checkpoints.db`, `telemetry.db`, `repositories.db`, `idempotency.db`) are ephemeral on Render Free Tier (`/tmp/agentic_workspace/`) and designed for single-instance deployment; multi-instance horizontal scaling requires a distributed backend (PostgreSQL/Redis).
- **Dense embedding endpoint refresh:** `nvidia/nv-embedqa-e5-v5` reached EOL on `2026-08-25`; updating [indexer.py](backend/rag/indexer.py) to a current dense embedding model is queued alongside WebSocket/SSE live streaming, GitHub App installation tokens, and managed cloud secrets.

## License

This project is licensed under the [MIT License](LICENSE).
