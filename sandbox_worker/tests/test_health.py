"""Test 1: health endpoint."""
from unittest.mock import patch


def test_health_reports_healthy_when_docker_available(client):
    with patch("sandbox_worker.app.is_docker_available", return_value=(True, "healthy")):
        res = client.get("/health")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "healthy"
    assert body["docker_available"] is True


def test_health_reports_unhealthy_when_docker_unavailable(client):
    with patch("sandbox_worker.app.is_docker_available", return_value=(False, "DOCKER_EXECUTABLE_UNAVAILABLE")):
        res = client.get("/health")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "unhealthy"
    assert body["docker_available"] is False


def test_health_does_not_expose_internal_diagnostics(client):
    with patch("sandbox_worker.app.is_docker_available", return_value=(False, "DOCKER_EXECUTABLE_UNAVAILABLE")):
        res = client.get("/health")
    body = res.json()
    assert set(body.keys()) == {"status", "docker_available"}
    assert "DOCKER_EXECUTABLE_UNAVAILABLE" not in res.text


def test_health_requires_no_auth(client):
    """The client above never sends an Authorization header - /health
    must still respond, since Render's capability probe needs a cheap,
    unauthenticated liveness check."""
    with patch("sandbox_worker.app.is_docker_available", return_value=(True, "healthy")):
        res = client.get("/health")
    assert res.status_code == 200
