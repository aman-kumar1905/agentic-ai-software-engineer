"""Test 30: environment secret filtering. The container's environment is
built from a fixed allowlist, never from os.environ - this is true
regardless of what secrets happen to be set in the worker process's own
environment."""
from sandbox_worker.env_policy import ALLOWED_CONTAINER_ENV, build_container_env


def test_container_env_never_includes_secrets_even_if_present_in_os_environ(monkeypatch):
    monkeypatch.setenv("GITHUB_TOKEN", "ghp_should_never_appear")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-should-never-appear")
    monkeypatch.setenv("GOOGLE_API_KEY", "should-never-appear")
    monkeypatch.setenv("NVIDIA_API_KEY", "should-never-appear")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "should-never-appear")
    monkeypatch.setenv("WORKER_AUTH_TOKEN", "should-never-appear")

    env = build_container_env()

    for forbidden in (
        "GITHUB_TOKEN", "OPENAI_API_KEY", "GOOGLE_API_KEY",
        "NVIDIA_API_KEY", "AWS_SECRET_ACCESS_KEY", "WORKER_AUTH_TOKEN",
    ):
        assert forbidden not in env
    for value in env.values():
        assert "should-never-appear" not in value
        assert "should_never_appear" not in value


def test_container_env_is_exactly_the_fixed_allowlist():
    env = build_container_env()
    assert set(env.keys()) == {"PATH", "HOME", "PYTHONUNBUFFERED", "PYTHONDONTWRITEBYTECODE"}
    assert env == ALLOWED_CONTAINER_ENV
    # returns a copy, not the shared module-level dict
    env["PATH"] = "tampered"
    assert ALLOWED_CONTAINER_ENV["PATH"] != "tampered"


def test_container_env_never_derived_from_os_environ_wholesale(monkeypatch):
    monkeypatch.setenv("SOME_RANDOM_HOST_VAR", "leak-me-if-you-can")
    env = build_container_env()
    assert "SOME_RANDOM_HOST_VAR" not in env
