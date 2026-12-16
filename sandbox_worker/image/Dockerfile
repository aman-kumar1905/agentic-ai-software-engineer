# Hardened execution image every sandbox container is launched from.
#
# This is NOT the worker service's own image - it is the disposable
# image `docker run` (see sandbox_worker/docker_exec.py) launches ONE
# per QA request, mounted read-only except for the one bind-mounted
# workspace directory, network-disabled, capabilities dropped, and run
# as a non-root user. Build locally for integration testing; do not push
# anywhere or deploy in Stage 2A.
#
# Build:   docker build -t sandbox-worker-exec:latest sandbox_worker/image
# Pin a digest (`docker inspect --format='{{.Id}}' sandbox-worker-exec:latest`)
# before ever using this outside local integration testing.

FROM python:3.11-slim

# Minimal, pinned toolchain - only what pytest/ruff/mypy need to run.
COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir --no-compile -r /tmp/requirements.txt \
    && rm /tmp/requirements.txt

# Non-root user - UID:GID must match sandbox_worker.config.CONTAINER_USER
# ("1000:1000" by default). Running as root inside the container is
# never acceptable even with capabilities dropped.
RUN useradd --uid 1000 --create-home --shell /usr/sbin/nologin sandbox
USER 1000:1000

WORKDIR /workspace
