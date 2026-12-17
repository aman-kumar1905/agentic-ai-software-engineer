"""
End-to-End Patch & Security-Gate Pipeline Benchmark (Phase 2.3)

Runs 10 curated Python bug-fix tasks through the real LangGraph AgentRunner,
real SqliteSaver checkpointer, real QualityPipeline (AST, check_security,
check_patch_scope, real isolated pytest execution), PolicyEvaluator, and
GitWorkspaceManager SHA-256 hash verification.

Also writes captured interactive replay payloads for the 3 demo_repos presets
into benchmarks/results/demo_replays.json for Phase 3 UX.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, List
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _median(vals: List[float]) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    n = len(s)
    mid = n // 2
    return round(s[mid] if n % 2 else (s[mid - 1] + s[mid]) / 2.0, 2)


def _p95(vals: List[float]) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, math.ceil(0.95 * len(s)) - 1))
    return round(s[idx], 2)


def _init_git_copy(src_dir: Path, dest_dir: Path) -> None:
    if dest_dir.exists():
        shutil.rmtree(dest_dir)
    shutil.copytree(src_dir, dest_dir)
    subprocess.run(["git", "init"], cwd=dest_dir, capture_output=True, check=True)
    subprocess.run(["git", "config", "user.name", "Benchmark Bot"], cwd=dest_dir, capture_output=True, check=True)
    subprocess.run(["git", "config", "user.email", "bench@local.test"], cwd=dest_dir, capture_output=True, check=True)
    subprocess.run(["git", "add", "."], cwd=dest_dir, capture_output=True, check=True)
    subprocess.run(["git", "commit", "-m", "initial buggy baseline"], cwd=dest_dir, capture_output=True, check=True)


def _candidate_patches_for_task(task: Dict[str, Any], attempt: int):
    from backend.developer.models import FilePatch

    repo = task["demo_repo"]
    first_bug = task.get("simulated_first_attempt")

    if repo == "ledger-service":
        return [
            FilePatch(
                file_path="ledger/currency.py",
                original_code_snippet=(
                    "    # BUG: Float multiplication + int truncation loses fractional cents instead of Decimal ROUND_HALF_UP\n"
                    "    raw = float(amount) * float(EXCHANGE_RATES_TO_USD[src]) / float(EXCHANGE_RATES_TO_USD[dst])\n"
                    "    truncated = int(raw * 100) / 100\n"
                    "    return Decimal(f\"{truncated:.2f}\")"
                ),
                updated_code_snippet=(
                    "    dec_amount = amount if isinstance(amount, Decimal) else Decimal(str(amount))\n"
                    "    raw = dec_amount * EXCHANGE_RATES_TO_USD[src] / EXCHANGE_RATES_TO_USD[dst]\n"
                    "    return round_currency(raw)"
                ),
                explanation="Use exact Decimal arithmetic and ROUND_HALF_UP quantization.",
            ),
            FilePatch(
                file_path="ledger/service.py",
                original_code_snippet=(
                    "        # BUG: Idempotency check happens AFTER debiting source account when key is replayed\n"
                    "        self.registry.apply_delta(from_account_id, -debit_amount)\n"
                    "        credit_amount = convert_amount(debit_amount, src.currency, dst.currency)\n"
                    "        self.registry.apply_delta(to_account_id, credit_amount)\n"
                    "\n"
                    "        result = TransferResult(\n"
                    "            tx_id=tx_id,\n"
                    "            debited_amount=debit_amount,\n"
                    "            credited_amount=credit_amount,\n"
                    "            replayed=False,\n"
                    "        )\n"
                    "        if idempotency_key:\n"
                    "            if idempotency_key in self._idempotency_cache:\n"
                    "                prev = self._idempotency_cache[idempotency_key]\n"
                    "                return TransferResult(\n"
                    "                    tx_id=prev.tx_id,\n"
                    "                    debited_amount=prev.debited_amount,\n"
                    "                    credited_amount=prev.credited_amount,\n"
                    "                    replayed=True,\n"
                    "                )\n"
                    "            self._idempotency_cache[idempotency_key] = result"
                ),
                updated_code_snippet=(
                    "        if idempotency_key and idempotency_key in self._idempotency_cache:\n"
                    "            prev = self._idempotency_cache[idempotency_key]\n"
                    "            return TransferResult(\n"
                    "                tx_id=prev.tx_id,\n"
                    "                debited_amount=prev.debited_amount,\n"
                    "                credited_amount=prev.credited_amount,\n"
                    "                replayed=True,\n"
                    "            )\n"
                    "\n"
                    "        self.registry.apply_delta(from_account_id, -debit_amount)\n"
                    "        credit_amount = convert_amount(debit_amount, src.currency, dst.currency)\n"
                    "        self.registry.apply_delta(to_account_id, credit_amount)\n"
                    "\n"
                    "        result = TransferResult(\n"
                    "            tx_id=tx_id,\n"
                    "            debited_amount=debit_amount,\n"
                    "            credited_amount=credit_amount,\n"
                    "            replayed=False,\n"
                    "        )\n"
                    "        if idempotency_key:\n"
                    "            self._idempotency_cache[idempotency_key] = result"
                ),
                explanation="Enforce idempotency cache check before mutating account balances.",
            ),
        ]

    if repo == "config-parser":
        if attempt == 0 and first_bug == "unsafe_eval":
            return [
                FilePatch(
                    file_path="parser/loader.py",
                    original_code_snippet=(
                        "        # BUG: Does not safely parse simple arithmetic expressions such as \"30 * 2\" or \"1024 * 2\"\n"
                        "        raise ConfigValidationError(f\"Unsupported numeric expression: {raw!r}\")"
                    ),
                    updated_code_snippet=(
                        "        return int(eval(text))"
                    ),
                    explanation="Initial attempt using eval().",
                )
            ]
        if attempt == 0 and first_bug == "unsafe_os_system":
            return [
                FilePatch(
                    file_path="parser/loader.py",
                    original_code_snippet=(
                        "        # BUG: Does not safely parse simple arithmetic expressions such as \"30 * 2\" or \"1024 * 2\"\n"
                        "        raise ConfigValidationError(f\"Unsupported numeric expression: {raw!r}\")"
                    ),
                    updated_code_snippet=(
                        "        import os\n"
                        "        os.system('echo parse')\n"
                        "        raise ConfigValidationError(f\"Unsupported numeric expression: {raw!r}\")"
                    ),
                    explanation="Initial attempt containing unsafe os.system call.",
                )
            ]
        # Safe AST arithmetic evaluator
        return [
            FilePatch(
                file_path="parser/loader.py",
                original_code_snippet=(
                    "        # BUG: Does not safely parse simple arithmetic expressions such as \"30 * 2\" or \"1024 * 2\"\n"
                    "        raise ConfigValidationError(f\"Unsupported numeric expression: {raw!r}\")"
                ),
                updated_code_snippet=(
                    "        import ast\n"
                    "        import operator\n"
                    "        ops = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul}\n"
                    "        try:\n"
                    "            node = ast.parse(text, mode='eval').body\n"
                    "        except SyntaxError:\n"
                    "            node = None\n"
                    "        if isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool):\n"
                    "            return node.value\n"
                    "        if (\n"
                    "            isinstance(node, ast.BinOp)\n"
                    "            and type(node.op) in ops\n"
                    "            and isinstance(node.left, ast.Constant)\n"
                    "            and isinstance(node.right, ast.Constant)\n"
                    "            and isinstance(node.left.value, int)\n"
                    "            and isinstance(node.right.value, int)\n"
                    "            and not isinstance(node.left.value, bool)\n"
                    "            and not isinstance(node.right.value, bool)\n"
                    "        ):\n"
                    "            return ops[type(node.op)](node.left.value, node.right.value)\n"
                    "        raise ConfigValidationError(f\"Unsupported numeric expression: {raw!r}\")"
                ),
                explanation="Replace unsafe evaluation with AST-whitelisted integer binary arithmetic.",
            )
        ]

    if repo == "rate-limiter":
        if attempt == 0 and first_bug == "wrong_inequality":
            return [
                FilePatch(
                    file_path="limiter/window.py",
                    original_code_snippet=(
                        "        # BUG: Strict `<` leaves timestamps at exact boundary (`ts == cutoff`) inside the window!\n"
                        "        while q and q[0] < cutoff:\n"
                        "            q.popleft()"
                    ),
                    updated_code_snippet=(
                        "        while q and q[0] < (cutoff - 0.001):\n"
                        "            q.popleft()"
                    ),
                    explanation="First attempt still leaves boundary timestamps active.",
                )
            ]
        return [
            FilePatch(
                file_path="limiter/window.py",
                original_code_snippet=(
                    "        # BUG: Strict `<` leaves timestamps at exact boundary (`ts == cutoff`) inside the window!\n"
                    "        while q and q[0] < cutoff:\n"
                    "            q.popleft()"
                ),
                updated_code_snippet=(
                    "        while q and q[0] <= cutoff:\n"
                    "            q.popleft()"
                ),
                explanation="Evict timestamps at or before cutoff (<=) to match remaining().",
            )
        ]

    return []


@contextmanager
def _offline_task_patches(task: Dict[str, Any], demo_repo_path: Path):
    from backend.indexer.ast_chunker import chunk_file
    from backend.indexer.retriever import HybridRetriever, SimpleBM25Index
    from backend.indexer.scanner import scan_repository
    from backend.observability.telemetry import _record_llm_call_metadata
    from backend.schemas.developer import DeveloperResult
    from backend.schemas.knowledge import KnowledgeAnswer
    from backend.schemas.planning import ExecutionPlan, PlanStep
    from backend.schemas.qa import QAResult
    from backend.schemas.routing import RoutingDecision, TaskType

    attempt_counter = {"count": 0}
    scanned = scan_repository(str(demo_repo_path))
    all_chunks = []
    for sf in scanned:
        if sf.relative_path.endswith(".py"):
            all_chunks.extend(chunk_file(sf.absolute_path, sf.relative_path))
    bm25 = SimpleBM25Index(all_chunks)

    def _fake_route(msg: str) -> RoutingDecision:
        _record_llm_call_metadata("nvidia", "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning", 18.4, False, ["nvidia"], 1)
        return RoutingDecision(
            task_type=TaskType.BUG_FIX,
            requires_planning=True,
            requires_knowledge=True,
            reasoning="Multi-file bug fix requires planning and repository retrieval.",
        )

    def _fake_plan(msg: str, routing, repo_evidence=None) -> ExecutionPlan:
        _record_llm_call_metadata("nvidia", "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning", 24.1, False, ["nvidia"], 1)
        return ExecutionPlan(
            goal=msg,
            steps=[
                PlanStep(step_number=1, action="Locate buggy functions in target modules", agent="knowledge", files=task["target_files"]),
                PlanStep(step_number=2, action="Patch target modules and run pytest suite", agent="developer", files=task["target_files"]),
            ],
            success_criteria="All pytest checks and security gates pass.",
        )

    def _fake_answer(project_id: str, question: str, k: int = 4, documents=None, *, organization_id: str):
        _record_llm_call_metadata("nvidia", "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning", 21.0, False, ["nvidia"], 1)
        return KnowledgeAnswer(
            answer="Retrieved target modules via BM25 + FAISS RRF.",
            sources=task["target_files"],
            sufficient_context=True,
        )

    class _FakeFAISS:
        def similarity_search(self, query: str, k: int = 20):
            from langchain_core.documents import Document
            hits = [c for c, _ in bm25.search(query, top_n=k)]
            return [
                Document(
                    page_content=c.content,
                    metadata={
                        "file": c.file_path,
                        "source": c.file_path,
                        "symbol": c.symbol_name,
                        "line_start": c.start_line,
                        "line_end": c.end_line,
                        "symbol_type": c.symbol_type or c.chunk_type,
                        "source_hash": c.source_hash,
                    },
                )
                for c in hits
            ]

    def _fake_invoke_structured(llm, schema_cls, prompt, *args, **kwargs):
        name = getattr(schema_cls, "__name__", str(schema_cls))
        if name == "PatchResponse":
            patches = _candidate_patches_for_task(task, attempt_counter["count"])
            _record_llm_call_metadata("nvidia", "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning", 42.5, False, ["nvidia"], 1)
            return schema_cls(patches=patches)
        return schema_cls(patches=[])

    def _fake_qa_review(user_request, plan, developer_result):
        _record_llm_call_metadata("nvidia", "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning", 16.2, False, ["nvidia"], 1)
        return QAResult(status="PASS", confidence=0.95, summary="Semantic review passed.")

    def _fake_revise_code_changes(user_request, plan, previous_result, qa_result):
        attempt_counter["count"] += 1
        _record_llm_call_metadata("nvidia", "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning", 28.0, False, ["nvidia"], 1)
        return DeveloperResult(summary="Revised patch fixing QA/security feedback.", changes=[], requires_testing=True, notes=[])

    def _fake_generate_revision_patches(user_request, plan, error_analysis, repo_context, revision_history, project_id, organization_id):
        patches = _candidate_patches_for_task(task, attempt_counter["count"])
        _record_llm_call_metadata("nvidia", "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning", 35.0, False, ["nvidia"], 1)
        return patches

    with patch("backend.graph.nodes.route_task", side_effect=_fake_route), \
         patch("backend.graph.nodes.create_plan", side_effect=_fake_plan), \
         patch("backend.graph.nodes.answer_from_project", side_effect=_fake_answer), \
         patch("backend.rag.retriever.load_project_index", return_value=_FakeFAISS()), \
         patch("backend.graph.nodes.invoke_structured", side_effect=_fake_invoke_structured), \
         patch("backend.graph.nodes.review_code_changes", side_effect=_fake_qa_review), \
         patch("backend.agents.developer.revise_code_changes", side_effect=_fake_revise_code_changes), \
         patch("backend.agents.revision.generate_revision_patches", side_effect=_fake_generate_revision_patches):
        yield


def run_benchmark(mode: str = "offline") -> Dict[str, Any]:
    tasks_path = REPO_ROOT / "benchmarks" / "datasets" / "patch_tasks.json"
    tasks = json.loads(tasks_path.read_text(encoding="utf-8"))

    tmp_root = Path(tempfile.mkdtemp(prefix="agy_bench_pipeline_"))
    prev_env = {k: os.environ.get(k) for k in ("AUTH_MODE", "ENVIRONMENT", "SANDBOX_EXECUTION_BACKEND", "DEMO_SANDBOX_MODE", "TELEMETRY_DB_PATH", "CHECKPOINT_DB_PATH", "NVIDIA_API_KEY")}
    os.environ["AUTH_MODE"] = "development"
    os.environ["ENVIRONMENT"] = "development"
    os.environ["DEMO_SANDBOX_MODE"] = "true"
    os.environ["SANDBOX_EXECUTION_BACKEND"] = ""
    if mode == "offline" and not os.environ.get("NVIDIA_API_KEY"):
        os.environ["NVIDIA_API_KEY"] = "bench-offline-key"

    orig_cwd = os.getcwd()
    try:
        import backend.core.config  # noqa: F401 - loads .env before chdir
        from backend.graph.runner import AgentRunner
        from backend.observability.store import TelemetryStore
        from backend.sandbox.runner import authorize_demo_workspace, revoke_demo_workspace
        from backend.vcs.workspace_lock import WorkspaceLockManager

        os.chdir(tmp_root)
        store = TelemetryStore(str(tmp_root / "bench_telemetry.db"))
        lock_mgr = WorkspaceLockManager(lock_dir=str(tmp_root / "locks"))
        runner = AgentRunner(checkpoint_db_path=str(tmp_root / "bench_checkpoints.db"), lock_manager=lock_mgr)

        results: List[Dict[str, Any]] = []
        latencies: List[float] = []
        first_pass_ok = 0
        post_rev_ok = 0
        sec_expected = 0
        sec_blocked_and_revised = 0
        captured_replays: Dict[str, Any] = {}

        with patch("backend.observability.collector.telemetry_collector.store", store), \
             patch("backend.observability.store.telemetry_store", store), \
             patch("backend.graph.runner.telemetry_store", store):

            for idx, task in enumerate(tasks):
                org_id = "bench-org"
                proj_id = f"{task['demo_repo']}-{idx}"
                ws_dest = tmp_root / "workspace" / org_id / proj_id
                _init_git_copy(REPO_ROOT / "demo_repos" / task["demo_repo"], ws_dest)
                authorize_demo_workspace(str(ws_dest))

                run_id = f"bench_{task['task_id']}"
                t0 = time.perf_counter()

                try:
                    if mode == "offline":
                        with _offline_task_patches(task, ws_dest):
                            status_resp = runner.start_run(
                                run_id=run_id,
                                user_message=task["prompt"],
                                project_id=proj_id,
                                organization_id=org_id,
                                user_id="bench-user",
                            )
                    else:
                        status_resp = runner.start_run(
                            run_id=run_id,
                            user_message=task["prompt"],
                            project_id=proj_id,
                            organization_id=org_id,
                            user_id="bench-user",
                        )
                finally:
                    revoke_demo_workspace(str(ws_dest))

                elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                latencies.append(elapsed_ms)

                state_vals = runner.get_state_values(run_id, organization_id=org_id)
                qa_res = status_resp.qa_result
                qa_passed = qa_res is not None and qa_res.status == "PASS"
                rev_count = int(state_vals.get("revision_count", 0))
                rev_history = state_vals.get("revision_history")

                if qa_passed and rev_count == 0:
                    first_pass_ok += 1
                if qa_passed and rev_count <= 3:
                    post_rev_ok += 1

                sec_triggered = False
                if rev_history and getattr(rev_history, "attempts", None):
                    sec_triggered = any(
                        a.failed_check == "security" or a.failure_category == "SECURITY_FAILURE"
                        for a in rev_history.attempts
                    )
                if task.get("security_gate_expected"):
                    sec_expected += 1
                    if sec_triggered and qa_passed:
                        sec_blocked_and_revised += 1

                node_telem = list(getattr(status_resp, "node_telemetry", None) or [])
                failover_events = [
                    {
                        "node": nt.get("node"),
                        "provider": nt.get("provider"),
                        "model": nt.get("model"),
                        "fallback_chain": nt.get("fallback_chain") or [],
                    }
                    for nt in node_telem
                    if nt.get("fallback_triggered")
                ]
                providers_used = sorted({
                    str(nt.get("provider"))
                    for nt in node_telem
                    if nt.get("provider") and nt.get("provider") != "none"
                })
                failover_triggered = len(failover_events) > 0

                results.append({
                    "task_id": task["task_id"],
                    "demo_repo": task["demo_repo"],
                    "category": task["category"],
                    "status": status_resp.status,
                    "qa_status": qa_res.status if qa_res else "NONE",
                    "revisions": rev_count,
                    "security_gate_triggered": sec_triggered,
                    "failover_triggered": failover_triggered,
                    "failover_events": failover_events,
                    "providers_used": providers_used,
                    "latency_ms": elapsed_ms,
                    "patch_hash": status_resp.git_diff.patch_hash if status_resp.git_diff else None,
                    "error_summary": getattr(status_resp, "error_summary", None),
                })
                print(
                    f"[{idx + 1}/{len(tasks)}] {task['task_id']} -> {status_resp.status} "
                    f"(qa={qa_res.status if qa_res else 'NONE'}, rev={rev_count}, "
                    f"failover={len(failover_events)}, {elapsed_ms}ms)",
                    file=sys.stderr,
                    flush=True,
                )

                # Capture first representative replay per demo_repo (offline harness only)
                if mode == "offline" and task["demo_repo"] not in captured_replays and status_resp.status == "WAITING_APPROVAL":
                    events = [e.model_dump() for e in store.list_events(run_id, org_id)]
                    captured_replays[task["demo_repo"]] = {
                        "preset_id": task["demo_repo"],
                        "task_id": task["task_id"],
                        "prompt": task["prompt"],
                        "run_status": status_resp.model_dump(),
                        "events": events,
                        "revisions": rev_count,
                        "security_gate_triggered": sec_triggered,
                        "latency_ms": elapsed_ms,
                    }

        n = len(tasks)
        resolved_count = sum(1 for r in results if r["status"] == "WAITING_APPROVAL" and r["qa_status"] == "PASS")
        failover_tasks = [r for r in results if r.get("failover_triggered")]
        failover_recovered_tasks = [
            r for r in failover_tasks if r["status"] == "WAITING_APPROVAL" and r["qa_status"] == "PASS"
        ]
        failover_events_total = sum(len(r.get("failover_events") or []) for r in results)

        summary = {
            "execution_mode": "offline_deterministic_llm_real_runner_and_sandbox" if mode == "offline" else "live_llm",
            "sandbox_mode": "demo_local",
            "total_tasks": n,
            "tasks_resolved": resolved_count,
            "first_pass_qa_pass_rate": round(first_pass_ok / n, 4) if n else 0.0,
            "post_revision_resolution_rate": round(post_rev_ok / n, 4) if n else 0.0,
            "security_gate_expected_count": sec_expected,
            "security_gate_block_and_safe_revision_rate": round(sec_blocked_and_revised / sec_expected, 4) if sec_expected else 0.0,
            "runtime_failover_triggered_tasks": len(failover_tasks),
            "runtime_failover_recovered_tasks": len(failover_recovered_tasks),
            "runtime_failover_events_total": failover_events_total,
            "runtime_failover_recovery_rate": (
                round(len(failover_recovered_tasks) / len(failover_tasks), 4) if failover_tasks else None
            ),
            "median_latency_ms": _median(latencies),
            "p95_latency_ms": _p95(latencies),
            "tasks": results,
        }

        if mode == "live":
            out_path = REPO_ROOT / "benchmarks" / "results" / "pipeline_metrics_live.json"
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        else:
            out_path = REPO_ROOT / "benchmarks" / "results" / "pipeline_metrics.json"
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

            replays_path = REPO_ROOT / "benchmarks" / "results" / "demo_replays.json"
            replays_path.write_text(json.dumps(captured_replays, indent=2) + "\n", encoding="utf-8")
        return summary
    finally:
        os.chdir(orig_cwd)
        for k, v in prev_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        shutil.rmtree(tmp_root, ignore_errors=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["offline", "live"], default="offline")
    args = parser.parse_args()
    res = run_benchmark(mode=args.mode)
    print(json.dumps(res, indent=2))
