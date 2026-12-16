"""
Unit and integration tests for SandboxRemoteClient status API queries,
reconciliation against TelemetryStore, and fail-closed tenant validation.
"""
import os
import pytest
from unittest.mock import MagicMock, patch

from backend.sandbox.remote_client import SandboxRemoteClient
from backend.observability.store import TelemetryStore
from backend.security.auth import AuthMode
from backend.security.tenant import tenant_manager


def test_direct_record_unresolved_fails_closed_in_production(monkeypatch):
    """P3 Fix: record_unresolved() must reject missing, blank, or default tenant in production."""
    monkeypatch.setattr(tenant_manager, "auth_mode", AuthMode.PRODUCTION)
    monkeypatch.setattr(tenant_manager, "dev_auth_fallback", False)
    monkeypatch.setenv("ENVIRONMENT", "production")

    client = SandboxRemoteClient(auth_token="tok")

    # Missing / None tenant
    with pytest.raises(ValueError, match="TENANT_IDENTITY_REQUIRED"):
        client.record_unresolved(execution_id="exec-p3-1", organization_id=None, tenant_id=None)

    # "default" tenant
    with pytest.raises(ValueError, match="TENANT_IDENTITY_REQUIRED"):
        client.record_unresolved(execution_id="exec-p3-2", organization_id="default")

    # Valid tenant succeeds
    client.record_unresolved(execution_id="exec-p3-3", organization_id="tenant-prod-alpha")
    unres = client.list_unresolved(tenant_id="tenant-prod-alpha")
    assert any(r.execution_id == "exec-p3-3" for r in unres)


def test_get_status_constructs_b3_hmac_and_queries_worker(monkeypatch):
    """SandboxRemoteClient.get_status sends authenticated GET request with B3 canonical signature."""
    client = SandboxRemoteClient(
        base_url="http://mock-worker:8001",
        auth_token="test-token",
        tenant_signing_secret="test-secret-123",
    )

    with patch("httpx.Client.get") as mock_get:
        mock_get.return_value = MagicMock(
            status_code=200,
            json=lambda: {
                "execution_id": "exec-100",
                "tenant_id": "tenant-alpha",
                "status": "completed",
                "terminal": True,
                "exit_code": 0,
                "creation_state": "CREATE_ACKNOWLEDGED",
                "cleanup_verified": True,
                "container_absent": True,
                "process_terminated": True,
                "confirmed": True,
            },
        )

        res = client.get_status("exec-100", tenant_id="tenant-alpha")
        assert res["status"] == "completed"
        assert res["confirmed"] is True
        assert res["cleanup_verified"] is True
        assert res["creation_state"] == "CREATE_ACKNOWLEDGED"

        # Verify headers sent
        call_kwargs = mock_get.call_args[1]
        headers = call_kwargs["headers"]
        assert headers["Authorization"] == "Bearer test-token"
        assert headers["X-Tenant-ID"] == "tenant-alpha"
        assert "X-Signature" in headers
        assert "X-Timestamp" in headers
        assert "X-Nonce" in headers


def test_reconcile_resolves_when_cleanup_verified_and_acknowledged(tmp_path, monkeypatch):
    """Reconciliation marks confirmed=1 in TelemetryStore when cleanup is verified and creation acknowledged."""
    test_db = str(tmp_path / "telemetry_reconcile_test.db")
    store = TelemetryStore(test_db)
    monkeypatch.setattr("backend.observability.store.telemetry_store", store)

    client = SandboxRemoteClient(base_url="http://mock-worker:8001", auth_token="tok")

    store.record_unresolved_execution(
        execution_id="exec-rec-1",
        organization_id="tenant-acme",
        command="pytest",
        status="UNCONFIRMED_CANCELLATION",
        confirmed=False,
    )

    with patch.object(client, "get_status") as mock_get_status:
        mock_get_status.return_value = {
            "execution_id": "exec-rec-1",
            "tenant_id": "tenant-acme",
            "status": "cancelled",
            "terminal": True,
            "exit_code": -15,
            "creation_state": "CREATE_ACKNOWLEDGED",
            "cleanup_verified": True,
            "container_absent": True,
            "process_terminated": True,
            "confirmed": True,
        }

        resolved, final_status = client.reconcile_unresolved_execution("exec-rec-1", "tenant-acme")
        assert resolved is True
        assert final_status == "cancelled"

        raw = store.get_unresolved_execution_raw("exec-rec-1")
        assert raw["confirmed"] == 1
        assert raw["status"] == "CANCELLED"


def test_reconcile_refuses_to_resolve_create_ambiguous(tmp_path, monkeypatch):
    """Rule 4: Reconciliation NEVER resolves CREATE_AMBIGUOUS to confirmed=1, even if exit code exists."""
    test_db = str(tmp_path / "telemetry_ambig_test.db")
    store = TelemetryStore(test_db)
    monkeypatch.setattr("backend.observability.store.telemetry_store", store)

    client = SandboxRemoteClient(base_url="http://mock-worker:8001", auth_token="tok")

    store.record_unresolved_execution(
        execution_id="exec-ambig-rec",
        organization_id="tenant-acme",
        command="pytest",
        status="UNCONFIRMED_CANCELLATION",
        confirmed=False,
    )

    with patch.object(client, "get_status") as mock_get_status:
        mock_get_status.return_value = {
            "execution_id": "exec-ambig-rec",
            "tenant_id": "tenant-acme",
            "status": "failed",
            "terminal": True,
            "exit_code": -1,
            "creation_state": "CREATE_AMBIGUOUS",
            "cleanup_verified": False,
            "container_absent": False,
            "process_terminated": True,
            "confirmed": False,
        }

        resolved, status = client.reconcile_unresolved_execution("exec-ambig-rec", "tenant-acme")
        assert resolved is False
        assert status == "failed"

        raw = store.get_unresolved_execution_raw("exec-ambig-rec")
        assert raw["confirmed"] == 0
        assert raw["status"] != "RESOLVED"


def test_reconcile_rejects_identity_mismatch(tmp_path, monkeypatch):
    """Area E: Reconciliation strictly rejects status payloads with mismatched execution_id or tenant_id."""
    test_db = str(tmp_path / "telemetry_mismatch_test.db")
    store = TelemetryStore(test_db)
    monkeypatch.setattr("backend.observability.store.telemetry_store", store)

    client = SandboxRemoteClient(base_url="http://mock-worker:8001", auth_token="tok")

    store.record_unresolved_execution(
        execution_id="exec-original",
        organization_id="tenant-original",
        command="pytest",
        status="UNCONFIRMED_CANCELLATION",
        confirmed=False,
    )

    with patch.object(client, "get_status") as mock_get_status:
        # Worker returned mismatched execution ID or tenant ID
        mock_get_status.return_value = {
            "execution_id": "exec-spoofed",
            "tenant_id": "tenant-original",
            "status": "completed",
            "terminal": True,
            "exit_code": 0,
            "creation_state": "CREATE_ACKNOWLEDGED",
            "cleanup_verified": True,
            "container_absent": True,
            "process_terminated": True,
            "confirmed": True,
        }

        resolved, status = client.reconcile_unresolved_execution("exec-original", "tenant-original")
        assert resolved is False
        assert status == "IDENTITY_MISMATCH"

        raw = store.get_unresolved_execution_raw("exec-original")
        assert raw["confirmed"] == 0


