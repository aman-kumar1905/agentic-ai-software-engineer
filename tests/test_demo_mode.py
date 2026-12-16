import os
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

from backend.api.app import create_app
from backend.api.demo import demo_rate_limiter
from backend.sandbox.runner import (
    DEMO_REPOS_ROOT,
    SandboxRunner,
    check_sandbox_capability,
    get_active_sandbox_mode,
)


def _mock_runner() -> MagicMock:
    runner = MagicMock()
    runner.register_run = MagicMock()
    runner.start_run = MagicMock()
    return runner


def test_demo_presets_include_captured_replays():
    demo_rate_limiter.reset()
    app = create_app(runner=_mock_runner())
    client = TestClient(app)

    resp = client.get("/api/v1/demo/presets")
    assert resp.status_code == 200
    data = resp.json()
    assert data["rate_limit_per_hour"] == 5
    preset_ids = {p["preset_id"] for p in data["presets"]}
    assert preset_ids == {"ledger-service", "config-parser", "rate-limiter"}
    for preset in data["presets"]:
        replay = preset["replay"]
        assert replay is not None, f"Missing captured replay for {preset['preset_id']}"
        assert replay["run_status"]["status"] == "WAITING_APPROVAL"
        assert replay["run_status"]["qa_result"]["status"] == "PASS"
        assert replay["run_status"]["git_diff"]["patch_hash"]
        assert len(replay["events"]) > 0


def test_demo_sandbox_mode_allows_demo_repos_and_rejects_arbitrary_paths(tmp_path):
    with patch.dict(
        os.environ,
        {
            "DEMO_SANDBOX_MODE": "true",
            "AUTH_MODE": "production",
            "ENVIRONMENT": "production",
            "SANDBOX_EXECUTION_BACKEND": "",
        },
        clear=False,
    ):
        assert get_active_sandbox_mode() == "demo_local"

        ok_cap = check_sandbox_capability(target_workspace=str(DEMO_REPOS_ROOT / "ledger-service"))
        assert ok_cap.available is True
        assert ok_cap.backend == "demo_local"

        bad_cap = check_sandbox_capability(target_workspace=str(tmp_path))
        assert bad_cap.available is False
        assert "DEMO_SANDBOX_FORBIDDEN_PATH" in bad_cap.reason

        exec_res = SandboxRunner.run_command(["pytest", "-q"], cwd=str(tmp_path))
        assert exec_res.success is False
        assert "DEMO_SANDBOX_FORBIDDEN_PATH" in (exec_res.error_summary or "")


def test_demo_mode_rejects_arbitrary_repo_and_external_runs_via_api():
    demo_rate_limiter.reset()
    with patch.dict(
        os.environ,
        {
            "DEMO_SANDBOX_MODE": "true",
            "AUTH_MODE": "development",
            "ENVIRONMENT": "development",
            "SANDBOX_EXECUTION_BACKEND": "",
        },
        clear=False,
    ):
        app = create_app(runner=_mock_runner())
        client = TestClient(app)

        repo_resp = client.post(
            "/api/v1/repositories",
            json={"repo_full_name": "external-user/arbitrary-repo"},
        )
        assert repo_resp.status_code == 403
        assert "DEMO_SANDBOX_RESTRICTED" in repo_resp.json()["detail"]

        run_ext = client.post(
            "/api/v1/runs",
            json={"user_message": "Fix bug", "repository_id": "external-user/arbitrary-repo"},
        )
        assert run_ext.status_code == 403
        assert "DEMO_SANDBOX_RESTRICTED" in run_ext.json()["detail"]

        run_arb_ws = client.post(
            "/api/v1/runs",
            json={"user_message": "Fix bug", "project_id": "not-a-demo-workspace"},
        )
        assert run_arb_ws.status_code == 403
        assert "DEMO_SANDBOX_FORBIDDEN_WORKSPACE" in run_arb_ws.json()["detail"]


def test_demo_run_rate_limit_429_and_preset_allowlist():
    demo_rate_limiter.reset()
    runner = _mock_runner()
    with patch.dict(
        os.environ,
        {
            "DEMO_SANDBOX_MODE": "true",
            "AUTH_MODE": "production",
            "ENVIRONMENT": "production",
            "SANDBOX_EXECUTION_BACKEND": "",
            "NVIDIA_API_KEY": "test-key-present",
        },
        clear=False,
    ):
        app = create_app(runner=runner)
        client = TestClient(app)

        # Invalid preset blocked before quota consumption
        bad = client.post(
            "/api/v1/demo/run",
            json={"preset_id": "../../arbitrary-repo"},
            headers={"X-Forwarded-For": "203.0.113.9"},
        )
        assert bad.status_code == 403
        assert "DEMO_PRESET_REQUIRED" in bad.json()["detail"]

        # 5 allowed requests per hour
        for idx in range(5):
            ok = client.post(
                "/api/v1/demo/run",
                json={"preset_id": "ledger-service"},
                headers={"X-Forwarded-For": "203.0.113.9"},
            )
            assert ok.status_code == 202, ok.text
            body = ok.json()
            assert body["sandbox_mode"] == "demo_local"
            assert body["remaining_quota"] == 4 - idx

        # 6th request hits 429 with Retry-After
        blocked = client.post(
            "/api/v1/demo/run",
            json={"preset_id": "ledger-service"},
            headers={"X-Forwarded-For": "203.0.113.9"},
        )
        assert blocked.status_code == 429
        assert "Retry-After" in blocked.headers
        assert int(blocked.headers["Retry-After"]) >= 1


def test_health_ready_reports_sandbox_backend_and_probes_remote_worker():
    from backend.api.lifecycle import AppLifecycleState, LifecycleManager

    with patch.dict(
        os.environ,
        {
            "SANDBOX_EXECUTION_BACKEND": "docker_remote",
            "SANDBOX_WORKER_URL": "http://127.0.0.1:9999",
            "SANDBOX_WORKER_AUTH_TOKEN": "worker-token",
            "SANDBOX_WORKER_TENANT_SIGNING_SECRET": "signing-secret",
            "AUTH_MODE": "production",
            "ENVIRONMENT": "production",
        },
        clear=False,
    ):
        mgr = LifecycleManager(initial_state=AppLifecycleState.READY)
        with patch("backend.sandbox.remote_client.SandboxRemoteClient.check_health", return_value=(False, "CONNECTION_REFUSED")):
            report_down = mgr.check_readiness(watchdog_task=None)
        assert report_down["is_ready"] is False
        assert report_down["sandbox_backend"]["backend"] == "docker_remote"
        assert report_down["sandbox_backend"]["worker_reachable"] is False

        with patch("backend.sandbox.remote_client.SandboxRemoteClient.check_health", return_value=(True, "ok")):
            report_up = mgr.check_readiness(watchdog_task=None)
        assert report_up["checks"]["sandbox_backend"]["worker_reachable"] is True
        assert report_up["checks"]["sandbox_backend"]["ready"] is True


def test_demo_mode_accepts_google_api_key_only():
    from backend.api.demo import _has_any_llm_key

    demo_rate_limiter.reset()
    with patch.dict(
        os.environ,
        {
            "DEMO_SANDBOX_MODE": "true",
            "AUTH_MODE": "production",
            "ENVIRONMENT": "production",
            "SANDBOX_EXECUTION_BACKEND": "",
            "NVIDIA_API_KEY": "",
            "GEMINI_API_KEY": "",
            "GROQ_API_KEY": "",
            "OPENAI_API_KEY": "",
            "GOOGLE_API_KEY": "google-gemini-test-key",
        },
        clear=False,
    ):
        assert _has_any_llm_key() is True

        app = create_app(runner=_mock_runner())
        client = TestClient(app)
        resp = client.post(
            "/api/v1/demo/run",
            json={"preset_id": "ledger-service"},
            headers={"X-Forwarded-For": "198.51.100.42"},
        )
        assert resp.status_code == 202, resp.text
        assert resp.json()["preset_id"] == "ledger-service"


def test_gemini_api_key_unified_resolution_and_groq_fallback_order(monkeypatch):
    from unittest.mock import MagicMock
    import backend.core.config as cfg_mod
    from backend.observability.pricing import ModelPricingManager
    import backend.services.llm as llm_mod

    for k in ("NVIDIA_API_KEY", "GOOGLE_API_KEY", "GEMINI_API_KEY", "GROQ_API_KEY", "OPENAI_API_KEY", "LLM_FALLBACK_PROVIDER", "LLM_FALLBACK_ENABLED"):
        monkeypatch.delenv(k, raising=False)
    for attr in ("NVIDIA_API_KEY", "GOOGLE_API_KEY", "GROQ_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.setattr(llm_mod, attr, None)
        monkeypatch.setattr(cfg_mod, attr, None)

    monkeypatch.setenv("GEMINI_API_KEY", "gem-only-secret")
    cfg_mod.validate_config("gemini")
    assert llm_mod._has_provider_credentials("gemini") is True
    assert llm_mod.get_fallback_provider(primary="nvidia") == "gemini"

    fake_cls = MagicMock()
    with patch("langchain_google_genai.ChatGoogleGenerativeAI", fake_cls):
        llm_mod.get_llm(provider="gemini")
    assert fake_cls.call_args.kwargs["google_api_key"] == "gem-only-secret"

    # Groq included in gemini and openai fallback chains and explicit override
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("GOOGLE_API_KEY", "google-key")
    monkeypatch.setenv("OPENAI_API_KEY", "openai-key")
    monkeypatch.setenv("GROQ_API_KEY", "groq-key")
    assert llm_mod.get_fallback_provider(primary="gemini") == "groq"
    assert llm_mod.get_fallback_provider(primary="openai") == "groq"
    monkeypatch.setenv("LLM_FALLBACK_PROVIDER", "groq")
    assert llm_mod.get_fallback_provider(primary="nvidia") == "groq"

    rate = ModelPricingManager().get_rate("gemini-3.6-flash")
    assert rate is not None
    assert rate.prompt_per_1k == 0.00075
    assert rate.completion_per_1k == 0.00375
