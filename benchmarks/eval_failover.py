"""
Chaos-Injected LLM Failover Benchmark (Phase 2.3)

Exercises the real backend.observability.telemetry.invoke_structured() runtime
failover pipeline under injected faults:
1. Healthy baseline (no fault)
2. Primary timeout (LLMTimeoutError) -> Secondary provider recovery
3. Primary rate limit (HTTP 429 LLMRateLimitError) -> Secondary provider recovery
4. Double fault (Primary timeout + Secondary 429) -> Tertiary provider recovery
5. Non-transient authentication error (401) -> Must fail closed (0% fallback)

Saves results to benchmarks/results/failover_metrics.json.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, List
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.observability.telemetry import collect_llm_telemetry, invoke_structured
from backend.schemas.routing import RoutingDecision, TaskType
from backend.services.errors import LLMAuthenticationError


class _FakeProviderClient:
    def __init__(self, provider: str, model: str) -> None:
        self._provider = provider
        self.model = model


def run_chaos_failover_benchmark(trials_per_scenario: int = 5) -> Dict[str, Any]:
    prev_keys = {k: os.environ.get(k) for k in ("NVIDIA_API_KEY", "GROQ_API_KEY", "GOOGLE_API_KEY", "LLM_FALLBACK_ENABLED")}
    os.environ["NVIDIA_API_KEY"] = "bench-nvidia-dummy"
    os.environ["GROQ_API_KEY"] = "bench-groq-dummy"
    os.environ["GOOGLE_API_KEY"] = "bench-google-dummy"
    os.environ["LLM_FALLBACK_ENABLED"] = "true"

    def _fake_get_llm(provider=None, timeout=None):
        p = (provider or "nvidia").lower()
        models = {
            "nvidia": "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning",
            "groq": "openai/gpt-oss-120b",
            "gemini": "gemini-3.6-flash",
        }
        return _FakeProviderClient(p, models.get(p, "unknown"))

    scenarios = [
        {"name": "healthy_baseline", "fault": None, "inject_delay_ms": 5.0},
        {"name": "primary_timeout_to_groq", "fault": "primary_timeout", "inject_delay_ms": 15.0},
        {"name": "primary_429_to_groq", "fault": "primary_429", "inject_delay_ms": 12.0},
        {"name": "json_validate_failed_to_groq", "fault": "json_validate_failed", "inject_delay_ms": 10.0},
        {"name": "double_fault_to_gemini", "fault": "double_fault", "inject_delay_ms": 20.0},
        {"name": "auth_401_fail_closed", "fault": "auth_401", "inject_delay_ms": 5.0},
        {"name": "auth_403_fail_closed", "fault": "auth_403", "inject_delay_ms": 5.0},
    ]

    scenario_reports: List[Dict[str, Any]] = []
    baseline_mean_ms = 0.0
    eligible_total = 0
    eligible_recovered = 0
    added_latencies_ms: List[float] = []
    auth_fail_closed_count = 0
    auth_total_count = 0

    try:
        with patch("backend.services.llm.get_llm", side_effect=_fake_get_llm), \
             patch("backend.observability.collector.telemetry_collector.on_provider_fallback"):
            for sc in scenarios:
                latencies: List[float] = []
                recovered = 0
                failed_closed = 0
                chains: List[List[str]] = []

                for _ in range(trials_per_scenario):
                    def _dispatch(llm, schema, prompt):
                        prov = getattr(llm, "_provider", "nvidia")
                        time.sleep(sc["inject_delay_ms"] / 1000.0)
                        fault = sc["fault"]
                        if fault == "primary_timeout" and prov == "nvidia":
                            raise TimeoutError("Simulated NVIDIA socket timeout")
                        if fault == "primary_429" and prov == "nvidia":
                            raise RuntimeError("HTTP 429 Too Many Requests")
                        if fault == "json_validate_failed" and prov == "nvidia":
                            raise RuntimeError("Error code: 400 - {'error': {'code': 'json_validate_failed', 'message': 'Failed to validate JSON'}}")
                        if fault == "double_fault":
                            if prov == "nvidia":
                                raise TimeoutError("Simulated NVIDIA timeout")
                            if prov == "groq":
                                raise RuntimeError("HTTP 429 rate limit exceeded")
                        if fault == "auth_401" and prov == "nvidia":
                            raise PermissionError("HTTP 401 unauthorized invalid api key")
                        if fault == "auth_403" and prov == "nvidia":
                            raise PermissionError("HTTP 403 forbidden permission denied")
                        return RoutingDecision(
                            task_type=TaskType.BUG_FIX,
                            requires_planning=True,
                            requires_knowledge=True,
                            reasoning="Recovered via runtime failover",
                        )

                    t0 = time.perf_counter()
                    with patch("backend.observability.telemetry._dispatch_invoke", side_effect=_dispatch):
                        try:
                            with collect_llm_telemetry() as calls:
                                _res = invoke_structured(
                                    _FakeProviderClient("nvidia", "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning"),
                                    RoutingDecision,
                                    "Fix bug",
                                    run_id="chaos-bench",
                                    organization_id="bench-org",
                                )
                            elapsed = (time.perf_counter() - t0) * 1000.0
                            latencies.append(elapsed)
                            recovered += 1
                            if calls:
                                chains.append(calls[0]["fallback_chain"])
                        except LLMAuthenticationError:
                            elapsed = (time.perf_counter() - t0) * 1000.0
                            latencies.append(elapsed)
                            failed_closed += 1

                mean_ms = round(sum(latencies) / len(latencies), 2) if latencies else 0.0
                if sc["name"] == "healthy_baseline":
                    baseline_mean_ms = mean_ms
                elif sc["name"] in ("primary_timeout_to_groq", "primary_429_to_groq", "json_validate_failed_to_groq", "double_fault_to_gemini"):
                    eligible_total += trials_per_scenario
                    eligible_recovered += recovered
                    added_latencies_ms.append(round(max(0.0, mean_ms - baseline_mean_ms), 2))
                elif sc["name"] in ("auth_401_fail_closed", "auth_403_fail_closed"):
                    auth_total_count += trials_per_scenario
                    auth_fail_closed_count += failed_closed

                scenario_reports.append({
                    "scenario": sc["name"],
                    "trials": trials_per_scenario,
                    "recovered": recovered,
                    "failed_closed": failed_closed,
                    "recovery_rate": round(recovered / trials_per_scenario, 4),
                    "mean_latency_ms": mean_ms,
                    "sample_fallback_chain": chains[0] if chains else [],
                })

        summary = {
            "trials_per_scenario": trials_per_scenario,
            "failover_recovery_success_rate": round(eligible_recovered / eligible_total, 4) if eligible_total else 0.0,
            "mean_added_failover_latency_ms": round(sum(added_latencies_ms) / len(added_latencies_ms), 2) if added_latencies_ms else 0.0,
            "auth_fail_closed_rate": round(auth_fail_closed_count / auth_total_count, 4) if auth_total_count else 0.0,
            "scenarios": scenario_reports,
        }

        out_path = REPO_ROOT / "benchmarks" / "results" / "failover_metrics.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        return summary
    finally:
        for k, v in prev_keys.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


if __name__ == "__main__":
    res = run_chaos_failover_benchmark()
    print(json.dumps(res, indent=2))
