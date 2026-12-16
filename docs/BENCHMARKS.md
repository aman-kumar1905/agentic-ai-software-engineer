# Reproducible Engineering Benchmarks

All metrics below are generated directly from the checked-in datasets and scripts under `benchmarks/`. No synthetic or hand-edited numbers appear in this document.

> **Methodology Transparency:**
> - **Retrieval (`eval_retrieval.py`)** runs against the real AST chunker (`backend/indexer/ast_chunker.py`), BM25 index (`SimpleBM25Index`), FAISS index, RRF rank fusion (`HybridRetriever`), and `RetrievalEvaluator` + `QueryRewriter` using deterministic local 384-d hashed dense embeddings (`--embeddings local`) so runs are 100% reproducible without external embedding API keys.
> - **Pipeline (`eval_pipeline.py --mode offline`)** executes the real LangGraph `AgentRunner`, real SQLite WAL checkpointer, real workspace locking, real `QualityPipeline` 6-gate checks (`ast`, `patch_scope`, `security`, `pytest`, `ruff`, `mypy`) in `isolated_workspace()`, and real SHA-256 `patch_hash` generation across 10 curated tasks in `demo_repos/`. Only the structured LLM completion boundaries are stubbed with deterministic task candidates (including injected `eval()`, `os.system()`, and off-by-one defects on revision tasks) to measure pipeline gating, revision recovery, security enforcement, and orchestration latency deterministically.
> - **Chaos Failover (`eval_failover.py`)** injects deterministic `LLMTimeoutError`, `LLMRateLimitError` (HTTP 429), and non-retryable auth failures into the real `invoke_structured()` failover wrapper (`backend/observability/telemetry.py`) across 5 trials per scenario.

---

## 1. Hybrid Code Retrieval (`Recall@5`, `MRR@5`, Latency)

- **Dataset:** `benchmarks/datasets/retrieval_queries.json` (`36` labeled queries across `demo_repos/ledger-service`, `demo_repos/config-parser`, `demo_repos/rate-limiter`, and `backend/`)
- **Raw Output:** `benchmarks/results/retrieval_metrics.json`
- **Embedding Backend:** `local-hashed-dense-384d` (`top_k = 5`, `query_rewrites_triggered = 0`)

| Retrieval Method | Recall@5 | MRR@5 | Mean Latency (ms) | P95 Latency (ms) |
| :--- | :---: | :---: | :---: | :---: |
| **BM25 Only (`SimpleBM25Index`)** | `1.0000` (100.0%) | `0.8981` | `0.142` | `0.414` |
| **Dense FAISS Only (`384d`)** | `0.5556` (55.6%) | `0.4676` | `0.113` | `0.150` |
| **Hybrid RRF (BM25 + FAISS)** | `0.9722` (97.2%) | `0.9167` | `0.277` | `0.807` |
| **Hybrid RRF + `QueryRewriter`** | `0.9722` (97.2%) | `0.9167` | `0.316` | `0.894` |

**Takeaway:** Adding Reciprocal Rank Fusion over BM25 + FAISS improved `MRR@5` from `0.8981` (BM25 only) and `0.4676` (local dense FAISS only) to `0.9167` while maintaining `0.807 ms` P95 latency.

---

## 2. End-to-End 11-Node Pipeline & Security Gate Benchmarks

- **Dataset:** `benchmarks/datasets/patch_tasks.json` (`10` tasks across `ledger-service`, `config-parser`, and `rate-limiter`)
- **Raw Output:** `benchmarks/results/pipeline_metrics.json` (representative replays captured to `benchmarks/results/demo_replays.json`)
- **Execution Mode:** `offline_deterministic_llm_real_runner_and_sandbox`

| Metric | Measured Result |
| :--- | :---: |
| **Total Tasks Evaluated** | `10` |
| **First-Pass QA Pass Rate** | `70.0%` (`0.7`) |
| **Post-Revision Resolution Rate (`<= 3` attempts)** | `100.0%` (`1.0`) |
| **Security-Gate Block & Safe Revision Rate (`2/2`)** | `100.0%` (`1.0`) |
| **Median End-to-End Latency** | `937.66 ms` |
| **P95 End-to-End Latency** | `1809.06 ms` |

### Per-Task Breakdown

| Task ID | Repo | Category | Final Status | QA | Revisions | Security Triggered | Latency (ms) |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| `ledger-currency-rounding` | `ledger-service` | `logic_bug` | `WAITING_APPROVAL` | `PASS` | `0` | `false` | `1102.64` |
| `ledger-precision-jpy` | `ledger-service` | `multi_file_fix` | `WAITING_APPROVAL` | `PASS` | `0` | `false` | `1131.08` |
| `ledger-idempotency-guard` | `ledger-service` | `edge_case` | `WAITING_APPROVAL` | `PASS` | `0` | `false` | `955.16` |
| `ledger-zero-drift-transfer` | `ledger-service` | `logic_bug` | `WAITING_APPROVAL` | `PASS` | `0` | `false` | `894.27` |
| `config-safe-eval-guardrail` | `config-parser` | `security_gate_revision` | `WAITING_APPROVAL` | `PASS` | `1` | `true` | `909.89` |
| `config-os-system-guardrail` | `config-parser` | `security_gate_revision` | `WAITING_APPROVAL` | `PASS` | `1` | `true` | `941.51` |
| `config-ast-operator-fix` | `config-parser` | `edge_case` | `WAITING_APPROVAL` | `PASS` | `0` | `false` | `933.82` |
| `rate-limiter-boundary` | `rate-limiter` | `edge_case` | `WAITING_APPROVAL` | `PASS` | `0` | `false` | `903.23` |
| `rate-limiter-revision-offbyone` | `rate-limiter` | `revision_recovery` | `WAITING_APPROVAL` | `PASS` | `1` | `false` | `1809.06` |
| `rate-limiter-quota-consistency` | `rate-limiter` | `logic_bug` | `WAITING_APPROVAL` | `PASS` | `0` | `false` | `904.04` |

---

## 3. Chaos-Injected LLM Provider Failover (`invoke_structured`)

- **Raw Output:** `benchmarks/results/failover_metrics.json`
- **Trials per Scenario:** `5`

| Scenario | Recovery Rate | Failed Closed | Mean Latency (ms) | Fallback Chain |
| :--- | :---: | :---: | :---: | :--- |
| `healthy_baseline` | `100.0%` (`5/5`) | `0/5` | `7.39` | `nvidia` |
| `primary_timeout_to_groq` | `100.0%` (`5/5`) | `0/5` | `37.67` | `nvidia -> groq` |
| `primary_429_to_groq` | `100.0%` (`5/5`) | `0/5` | `31.44` | `nvidia -> groq` |
| `double_fault_to_gemini` | `100.0%` (`5/5`) | `0/5` | `76.79` | `nvidia -> groq -> gemini` |
| `auth_401_fail_closed` | `0.0%` (`0/5`) | `5/5` | `7.61` | `[]` |

- **Overall Failover Recovery Success Rate (Transient Faults):** `100.0%` (`1.0`)
- **Mean Added Failover Latency vs. Baseline:** `+41.24 ms`
- **Non-Retryable Auth Fail-Closed Rate:** `100.0%` (`1.0`)

---

## 4. Reproduce Locally

```bash
# 1. Retrieval Benchmark
./.venv/bin/python3 benchmarks/eval_retrieval.py --embeddings local

# 2. End-to-End 10-Task Pipeline & Security Gate Benchmark
./.venv/bin/python3 benchmarks/eval_pipeline.py --mode offline

# 3. Chaos-Injected LLM Failover Benchmark
./.venv/bin/python3 benchmarks/eval_failover.py
```
