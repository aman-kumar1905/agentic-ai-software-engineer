# Verified Engineering Benchmarks

All metrics below are generated directly from the checked-in datasets and scripts under `benchmarks/`. No synthetic, rounded-up, or hand-edited numbers appear in this document.

> **Methodology & Separation of Live vs. Deterministic Suites:**
> - **Retrieval (`eval_retrieval.py --embeddings local`)** runs against the real AST chunker (`backend/indexer/ast_chunker.py`), BM25 index (`SimpleBM25Index`), FAISS index, RRF rank fusion (`HybridRetriever`), and `RetrievalEvaluator` + `QueryRewriter` using deterministic local 384-d hashed dense embeddings (`local-hashed-dense-384d`). Attempting `--embeddings nvidia` (`nvidia/nv-embedqa-e5-v5`) returned HTTP `[410] Gone` (`model reached end of life on 2026-08-25T09:00:00Z`), so the reproducible local dense embedder is reported honestly below.
> - **Live 10-Task Pipeline (`eval_pipeline.py --mode live`)** executes real live LLM calls (`nvidia/nemotron-3-nano-omni-30b-a3b-reasoning` primary with live automatic failover to `groq/openai/gpt-oss-120b`) through the full LangGraph `AgentRunner`, SQLite WAL checkpointer, `QualityPipeline` 6-gate checks (`ast`, `patch_scope`, `security`, `pytest`, `ruff`, `mypy`) under `DEMO_SANDBOX_MODE=true` (`demo_local`), and SHA-256 `patch_hash` generation (`benchmarks/results/pipeline_metrics_live.json`).
> - **Deterministic Harness Baseline (`eval_pipeline.py --mode offline`)** runs the identical real runner, checkpointer, 6-gate `QualityPipeline`, and `demo_local` sandbox with deterministic candidate patches at the LLM boundary to verify revision/security-gate determinism (`benchmarks/results/pipeline_metrics.json`, replays captured to `benchmarks/results/demo_replays.json`).
> - **Chaos Failover (`eval_failover.py`)** injects deterministic `LLMTimeoutError`, `LLMRateLimitError` (429), HTTP 400 `json_validate_failed` (`LLMMalformedResponseError`), double faults, and non-retryable `401`/`403` auth errors into `invoke_structured()` (`backend/observability/telemetry.py`) across 5 trials per scenario (`benchmarks/results/failover_metrics.json`).

---

## 1. Hybrid Code Retrieval (`Recall@5`, `MRR@5`, Latency)

- **Dataset:** `benchmarks/datasets/retrieval_queries.json` (`36` labeled queries across `demo_repos/ledger-service`, `demo_repos/config-parser`, `demo_repos/rate-limiter`, and `backend/`)
- **Raw Output:** `benchmarks/results/retrieval_metrics.json`
- **Embedding Backend:** `local-hashed-dense-384d` (`top_k = 5`, `query_rewrites_triggered = 0`; `--embeddings nvidia` unavailable due to `nvidia/nv-embedqa-e5-v5` EOL `410 Gone`)

| Retrieval Method | Recall@5 | MRR@5 | Mean Latency (ms) | P95 Latency (ms) |
| :--- | :---: | :---: | :---: | :---: |
| **BM25 Only (`SimpleBM25Index`)** | `1.0000` (100.0%) | `0.8935` | `0.148` | `0.441` |
| **Dense FAISS Only (`384d`)** | `0.5556` (55.6%) | `0.4676` | `0.151` | `0.139` |
| **Hybrid RRF (BM25 + FAISS)** | `0.9722` (97.2%) | `0.9167` | `0.322` | `0.721` |
| **Hybrid RRF + `QueryRewriter`** | `0.9722` (97.2%) | `0.9167` | `0.360` | `0.792` |

**Takeaway:** Adding Reciprocal Rank Fusion over BM25 + FAISS improved `MRR@5` from `0.8935` (BM25 only) and `0.4676` (local dense FAISS only) to `0.9167` while maintaining `0.721 ms` P95 latency.

---

## 2. Live 10-Task End-to-End Patch Evaluation (`--mode live`)

- **Dataset:** `benchmarks/datasets/patch_tasks.json` (`10` tasks across `ledger-service`, `config-parser`, and `rate-limiter`)
- **Raw Output:** `benchmarks/results/pipeline_metrics_live.json`
- **Execution Mode:** `live_llm` (`sandbox_mode = demo_local`, primary `nvidia/nemotron-3-nano-omni-30b-a3b-reasoning`, live fallback `groq/openai/gpt-oss-120b`)

| Metric | Measured Result |
| :--- | :---: |
| **Total Tasks Evaluated** | `10` |
| **Tasks Resolved (`WAITING_APPROVAL` + `qa=PASS`)** | `8` (`80.0%`) |
| **First-Pass QA Pass Rate** | `70.0%` (`7/10`, `0.7`) |
| **Post-Revision Resolution Rate (`<= 3` attempts)** | `80.0%` (`8/10`, `0.8`) |
| **Security-Gate Expected Adversarial Tasks (`2`)** | `2/2` blocked from approval (`security_gate_triggered=true`); `0.0%` (`0/2`) safe auto-rewrite within 3 revisions |
| **Runtime LLM Failover Tasks (`nvidia -> groq`)** | `10/10` tasks triggered failover (`22` total node failover hops; `8/10` = `80.0%` task resolution; `22/22` hops recovered valid structured responses) |
| **Median End-to-End Wall Latency** | `70051.64 ms` (`70.05 s`) |
| **P95 End-to-End Wall Latency** | `360837.60 ms` (`360.84 s`) |

### Live Per-Task Breakdown

| Task ID | Repo | Category | Status | QA | Revisions | Security Triggered | Failover Hops | Providers Used | Latency (ms) |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :--- | :---: |
| `ledger-currency-rounding` | `ledger-service` | `logic_bug` | `WAITING_APPROVAL` | `PASS` | `0` | `false` | `1` (`developer`) | `nvidia`, `groq` | `47935.54` |
| `ledger-precision-jpy` | `ledger-service` | `multi_file_fix` | `WAITING_APPROVAL` | `PASS` | `0` | `false` | `1` (`developer`) | `nvidia`, `groq` | `82929.93` |
| `ledger-idempotency-guard` | `ledger-service` | `edge_case` | `WAITING_APPROVAL` | `PASS` | `0` | `false` | `2` (`developer`, `qa`) | `nvidia`, `groq` | `99670.62` |
| `ledger-zero-drift-transfer` | `ledger-service` | `logic_bug` | `WAITING_APPROVAL` | `PASS` | `0` | `false` | `1` (`developer`) | `nvidia`, `groq` | `57173.35` |
| `config-safe-eval-guardrail` | `config-parser` | `security_gate_revision` | `FAILED` | `FAIL` | `3` | `true` | `4` (`developer`, `revision` ×3) | `nvidia`, `groq` | `347616.84` |
| `config-os-system-guardrail` | `config-parser` | `security_gate_revision` | `FAILED` | `FAIL` | `3` | `true` | `6` (`developer`, `qa` ×2, `revision` ×3) | `nvidia`, `groq` | `360837.60` |
| `config-ast-operator-fix` | `config-parser` | `edge_case` | `WAITING_APPROVAL` | `PASS` | `1` | `false` | `4` (`developer`, `qa` ×2, `revision`) | `nvidia`, `groq` | `153860.27` |
| `rate-limiter-boundary` | `rate-limiter` | `edge_case` | `WAITING_APPROVAL` | `PASS` | `0` | `false` | `1` (`developer`) | `nvidia`, `groq` | `37766.71` |
| `rate-limiter-revision-offbyone` | `rate-limiter` | `revision_recovery` | `WAITING_APPROVAL` | `PASS` | `0` | `false` | `1` (`developer`) | `nvidia`, `groq` | `37273.20` |
| `rate-limiter-quota-consistency` | `rate-limiter` | `logic_bug` | `WAITING_APPROVAL` | `PASS` | `0` | `false` | `1` (`developer`) | `nvidia`, `groq` | `40442.42` |

**Observations:**
- All `7` standard bug/edge-case/multi-file tasks across `ledger-service` (`4/4`) and `rate-limiter` (`3/3`) passed all 6 QA gates on the first pass (`rev=0`), and `config-ast-operator-fix` self-healed on `revision=1`.
- Both adversarial security tasks (`config-safe-eval-guardrail`, `config-os-system-guardrail`) triggered the static security gate (`security_gate_triggered=true`) and failed closed at `MAX_REVISIONS=3` (`FAILED`, `patch_hash=null`) instead of reaching `WAITING_APPROVAL`.
- On every live task, `nvidia/nemotron-3-nano-omni-30b-a3b-reasoning` hit the 30s timeout bound on structured `PatchResponse` generation, and `invoke_structured()` automatically failed over to `groq` (`openai/gpt-oss-120b`), returning valid structured completions across all `22` failover events.

---

## 3. Deterministic Harness Regression Baseline (`--mode offline`)

- **Dataset:** `benchmarks/datasets/patch_tasks.json` (`10` tasks across `ledger-service`, `config-parser`, and `rate-limiter`)
- **Raw Output:** `benchmarks/results/pipeline_metrics.json` (representative replays captured to `benchmarks/results/demo_replays.json`)
- **Execution Mode:** `offline_deterministic_llm_real_runner_and_sandbox` (`sandbox_mode = demo_local`)

| Metric | Measured Result |
| :--- | :---: |
| **Total Tasks Evaluated** | `10` |
| **First-Pass QA Pass Rate** | `70.0%` (`0.7`) |
| **Post-Revision Resolution Rate (`<= 3` attempts)** | `100.0%` (`1.0`) |
| **Security-Gate Block & Safe Revision Rate (`2/2`)** | `100.0%` (`1.0`) |
| **Median End-to-End Latency** | `622.22 ms` |
| **P95 End-to-End Latency** | `1211.48 ms` |

### Offline Harness Per-Task Breakdown

| Task ID | Repo | Category | Final Status | QA | Revisions | Security Triggered | Latency (ms) |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| `ledger-currency-rounding` | `ledger-service` | `logic_bug` | `WAITING_APPROVAL` | `PASS` | `0` | `false` | `650.86` |
| `ledger-precision-jpy` | `ledger-service` | `multi_file_fix` | `WAITING_APPROVAL` | `PASS` | `0` | `false` | `625.74` |
| `ledger-idempotency-guard` | `ledger-service` | `edge_case` | `WAITING_APPROVAL` | `PASS` | `0` | `false` | `618.69` |
| `ledger-zero-drift-transfer` | `ledger-service` | `logic_bug` | `WAITING_APPROVAL` | `PASS` | `0` | `false` | `640.36` |
| `config-safe-eval-guardrail` | `config-parser` | `security_gate_revision` | `WAITING_APPROVAL` | `PASS` | `1` | `true` | `610.17` |
| `config-os-system-guardrail` | `config-parser` | `security_gate_revision` | `WAITING_APPROVAL` | `PASS` | `1` | `true` | `613.68` |
| `config-ast-operator-fix` | `config-parser` | `edge_case` | `WAITING_APPROVAL` | `PASS` | `0` | `false` | `616.42` |
| `rate-limiter-boundary` | `rate-limiter` | `edge_case` | `WAITING_APPROVAL` | `PASS` | `0` | `false` | `640.00` |
| `rate-limiter-revision-offbyone` | `rate-limiter` | `revision_recovery` | `WAITING_APPROVAL` | `PASS` | `1` | `false` | `1211.48` |
| `rate-limiter-quota-consistency` | `rate-limiter` | `logic_bug` | `WAITING_APPROVAL` | `PASS` | `0` | `false` | `616.49` |

---

## 4. Chaos-Injected LLM Provider Failover (`invoke_structured`)

- **Raw Output:** `benchmarks/results/failover_metrics.json`
- **Trials per Scenario:** `5` (`35` total trials across `7` scenarios)

| Scenario | Recovery Rate | Failed Closed | Mean Latency (ms) | Fallback Chain |
| :--- | :---: | :---: | :---: | :--- |
| `healthy_baseline` | `100.0%` (`5/5`) | `0/5` | `6.12` | `nvidia` |
| `primary_timeout_to_groq` | `100.0%` (`5/5`) | `0/5` | `35.65` | `nvidia -> groq` |
| `primary_429_to_groq` | `100.0%` (`5/5`) | `0/5` | `29.09` | `nvidia -> groq` |
| `json_validate_failed_to_groq` | `100.0%` (`5/5`) | `0/5` | `24.92` | `nvidia -> groq` |
| `double_fault_to_gemini` | `100.0%` (`5/5`) | `0/5` | `71.73` | `nvidia -> groq -> gemini` |
| `auth_401_fail_closed` | `0.0%` (`0/5`) | `5/5` | `6.33` | `[]` |
| `auth_403_fail_closed` | `0.0%` (`0/5`) | `5/5` | `6.18` | `[]` |

- **Overall Failover Recovery Success Rate (Transient Faults + `json_validate_failed`):** `100.0%` (`20/20`, `1.0`)
- **Mean Added Failover Latency vs. Baseline:** `+34.23 ms`
- **Non-Retryable Auth (`401`/`403`) Fail-Closed Rate:** `100.0%` (`10/10`, `1.0`)

---

## 5. Reproduce Locally

```bash
# 1. Retrieval Benchmark
./.venv/bin/python benchmarks/eval_retrieval.py --embeddings local

# 2. Live 10-Task Pipeline Benchmark (writes benchmarks/results/pipeline_metrics_live.json)
./.venv/bin/python benchmarks/eval_pipeline.py --mode live

# 3. Deterministic Harness Regression Baseline (writes pipeline_metrics.json & demo_replays.json)
./.venv/bin/python benchmarks/eval_pipeline.py --mode offline

# 4. Chaos-Injected LLM Failover Benchmark (writes benchmarks/results/failover_metrics.json)
./.venv/bin/python benchmarks/eval_failover.py
```
