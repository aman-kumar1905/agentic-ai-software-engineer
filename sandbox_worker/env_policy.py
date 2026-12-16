"""
The explicit, minimal environment passed into every sandbox container.

Deliberately an ALLOWLIST built from scratch, not os.environ minus a
denylist (contrast with backend/sandbox/runner.py's get_sandbox_env(),
which strips sensitive-looking names from an inherited environment for
the existing local backend). This worker is a fresh design with no
legacy env-var surface to preserve, so the stricter allowlist is
strictly safer: nothing the worker process itself holds - WORKER_AUTH_TOKEN,
GITHUB_TOKEN, LLM API keys, AWS credentials, or anything else that might
ever be set in this process's own environment - can reach a sandbox
container, deliberately or via a future accidental os.environ.copy().
"""

ALLOWED_CONTAINER_ENV = {
    "PATH": "/usr/local/bin:/usr/bin:/bin",
    "HOME": "/home/sandbox",
    "PYTHONUNBUFFERED": "1",
    "PYTHONDONTWRITEBYTECODE": "1",
}


def build_container_env() -> dict:
    """Returns a fresh copy of the fixed, minimal environment. Never
    derived from os.environ."""
    return dict(ALLOWED_CONTAINER_ENV)
