# Sandbox Worker (Stage 2A)

A self-contained HTTP service that executes untrusted, tenant-submitted
Python code (`pytest` / `lint` / `typecheck`) inside a single-use,
hardened Docker container.

**Status: implemented and tested locally. Not deployed. Not wired to the
main application.** `backend/sandbox/runner.py`'s `SandboxRunner.
run_command()` and `check_sandbox_capability()` are unchanged - nothing
in `backend/` calls this service yet. That integration is Stage 2B.

## Running locally

```bash
pip install -r sandbox_worker/requirements.txt
docker build -t sandbox-worker-exec:latest sandbox_worker/image
WORKER_AUTH_TOKEN=<a-long-random-secret> python -m sandbox_worker.main
```

`WORKER_AUTH_TOKEN` must be set or every request is rejected with 401 -
this is deliberate fail-closed behavior, not a missing feature.

## API

- `GET /health` - no auth required. Reports whether Docker is actually
  reachable and the execution image is present, not just "the process is
  up."
- `POST /execute` - `Authorization: Bearer <WORKER_AUTH_TOKEN>` required.
  See `sandbox_worker/models.py` for the exact request/response schema.
  `command` is one of a fixed enum (`pytest`/`lint`/`typecheck`) - never
  an arbitrary shell command.

## Tests

```bash
# Unit tests (no Docker required - Docker calls are mocked)
pytest sandbox_worker/tests -q

# Docker integration tests (require a local Docker daemon AND the image
# built above; skipped automatically otherwise)
RUN_DOCKER_INTEGRATION_TESTS=1 pytest sandbox_worker/tests -q -m docker_integration
```

## Known limitations (Stage 2A)

- **No concurrency throttling at the worker level.** Each request is
  isolated by construction (its own UUID-named directory and container),
  but the worker does not itself cap how many containers run
  simultaneously - only per-container CPU/memory/PID limits bound any one
  run. A future stage may want a semaphore if the host is small.
- **Replay protection is bearer-token-over-TLS only.** A captured,
  valid request could in principle be replayed within the token's
  validity. A nonce/timestamp-signed request scheme is a reasonable
  future hardening, not implemented here.
- **Auth is checked inside the handler, not in HTTP middleware.** A
  request that is both unauthenticated AND has a malformed JSON body may
  return 422 instead of 401 (FastAPI resolves body validation and the
  handler's own auth check in a way that doesn't strictly guarantee auth
  runs first for malformed bodies). No functionality executes and no
  data is exposed either way - this is a response-code cosmetic gap, not
  a security bypass - but is worth closing with a proper auth middleware
  before a real deployment.
- **Kernel-level container escape is not eliminated**, only made
  meaningfully harder (`--cap-drop=ALL`, `--security-opt=no-new-
  privileges`, `--read-only`, `--network=none`, non-root user, minimal
  base image). A stronger runtime (gVisor/Kata) is a future option, not
  implemented here.
- **TLS termination, the worker's own deployment, and network topology**
  (public endpoint vs. private link) are Stage 2B/3 concerns - this
  service assumes it sits behind whatever TLS-terminating reverse proxy
  or load balancer the eventual deployment provides.
