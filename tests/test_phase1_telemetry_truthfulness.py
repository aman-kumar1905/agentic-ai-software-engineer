"""Tests for Phase 1.3: RAG analytics SQL filter, confidence attribute, and truthful LLM/node telemetry."""
from unittest.mock import MagicMock

from backend.observability.collector import TelemetryCollector
from backend.observability.store import TelemetryStore
from backend.observability.telemetry import (
    collect_llm_telemetry,
    get_last_llm_metadata,
    invoke_structured,
)
from backend.schemas.rag import RetrievalEvaluation
from backend.schemas.routing import RoutingDecision, TaskType
from backend.schemas.telemetry import RunRecord


def test_rag_analytics_counts_actual_rag_status_values(tmp_path):
    store = TelemetryStore(str(tmp_path / "rag_tel.db"))
    store.create_or_update_run(
        RunRecord(run_id="r-1", organization_id="org-1", rag_status="RAG_RETRIEVAL_SUCCESS")
    )
    store.create_or_update_run(
        RunRecord(run_id="r-2", organization_id="org-1", rag_status="RAG_RETRIEVAL_SUCCESS")
    )
    store.create_or_update_run(
        RunRecord(run_id="r-3", organization_id="org-1", rag_status="RAG_INSUFFICIENT_CONTEXT")
    )

    analytics = store.get_rag_analytics("org-1")
    assert analytics.total_retrievals == 3
    assert analytics.sufficient_context_count == 2
    assert analytics.insufficient_context_count == 1
    assert analytics.retrieval_success_rate == 0.67


def test_on_run_completed_uses_confidence_and_unknown_without_hardcoded_openai(tmp_path):
    store = TelemetryStore(str(tmp_path / "comp_tel.db"))
    collector = TelemetryCollector(store=store)
    collector.on_run_created("r-conf", organization_id="org-1")

    eval_obj = RetrievalEvaluation(status="RELEVANT", confidence=0.92, reason="Matched all files")
    collector.on_run_completed(
        "r-conf",
        organization_id="org-1",
        state_values={"rag_evaluation": eval_obj, "rag_status": "RAG_RETRIEVAL_SUCCESS"},
        duration_ms=120.0,
    )

    rec = store.get_run("r-conf", "org-1")
    assert rec is not None
    assert rec.rag_quality_summary == "Confidence: 0.92"
    assert rec.provider == "unknown"
    assert rec.model == "unknown"


def test_invoke_structured_captures_failover_telemetry(monkeypatch):
    class _FakePrimary:
        model = "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning"
        _provider = "nvidia"

    class _FakeFallback:
        model = "gemini-3.6-flash"
        _provider = "gemini"

    monkeypatch.setenv("GOOGLE_API_KEY", "dummy-google-key")
    monkeypatch.setenv("LLM_FALLBACK_ENABLED", "true")
    monkeypatch.setattr("backend.services.llm.get_fallback_provider", lambda primary=None, exclude=None: "gemini")
    monkeypatch.setattr("backend.services.llm.get_llm", lambda provider=None, timeout=None: _FakeFallback())

    def _fake_dispatch(llm, schema, prompt):
        if getattr(llm, "_provider", None) == "nvidia":
            raise TimeoutError("Read timed out")
        return RoutingDecision(
            task_type=TaskType.BUG_FIX,
            requires_planning=False,
            requires_knowledge=True,
            reasoning="Bug fix detected",
        )

    monkeypatch.setattr("backend.observability.telemetry._dispatch_invoke", _fake_dispatch)

    with collect_llm_telemetry() as calls:
        res = invoke_structured(_FakePrimary(), RoutingDecision, "Fix bug", run_id="r-fb", organization_id="org-1")

    assert res.task_type == TaskType.BUG_FIX
    assert len(calls) == 1
    assert calls[0]["provider"] == "gemini"
    assert calls[0]["model"] == "gemini-3.6-flash"
    assert calls[0]["fallback_triggered"] is True
    assert calls[0]["fallback_chain"] == ["nvidia", "gemini"]
    assert calls[0]["attempt_count"] == 2
    assert calls[0]["latency_ms"] >= 0.0
    assert get_last_llm_metadata() == calls[0]
