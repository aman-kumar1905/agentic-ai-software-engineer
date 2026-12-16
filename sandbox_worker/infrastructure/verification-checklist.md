# Verification Checklist (run on the live host, paste output back)

Run these yourself (SSH or SSM) once the instance is up, Docker is
installed, the execution image is built, and the worker service is
running. Paste the actual output back into the conversation - I will
analyze real results, not claim anything I haven't seen.

## Phase 3 — Host hardening

```bash
docker info
docker version
cat /sys/fs/cgroup/cgroup.controllers   # confirms cgroup v2 is active
sudo systemctl status docker
sudo systemctl status sandbox-worker
sudo systemctl status caddy
curl -s -o /dev/null -w "%{http_code}\n" http://169.254.169.254/latest/meta-data/ --max-time 2   # expect 401
sudo ss -tlnp | grep -E '2375|2376'     # expect NO output - Docker's remote API must not be listening
sudo ss -tlnp | grep 8080               # expect 127.0.0.1:8080 only, not 0.0.0.0:8080
```

## Phase 6 — Real Docker integration tests (from sandbox_worker/tests/test_docker_integration.py)

```bash
cd /opt/sandbox-worker
source venv/bin/activate
pip install pytest  # if not already present
RUN_DOCKER_INTEGRATION_TESTS=1 python -m pytest sandbox_worker/tests -q -m docker_integration -v
```

Paste the full output - pass/fail for each of the 9 tests
(network, DNS, IMDS, PID limit, memory limit, read-only root, no
docker.sock, non-root, orphan cleanup).

## Phase 6 — Manual spot-checks matching the task's own 18-item list

```bash
# 1-3: network/DNS/IMDS unavailable - already covered by the integration
# tests above; ad-hoc single check:
docker run --rm --network=none sandbox-worker-exec:latest \
  python3 -c "import socket; socket.setdefaulttimeout(2); socket.create_connection(('8.8.8.8',53))" \
  ; echo "exit code: $?"   # expect non-zero (connection failed)

# 4: no environment secrets
docker run --rm --network=none sandbox-worker-exec:latest env
# expect: only PATH, HOME, PYTHONUNBUFFERED, PYTHONDONTWRITEBYTECODE (or
# whatever the image's own base env adds) - no host secrets, since none
# are ever passed with -e beyond that fixed set.

# 5: no host filesystem access
docker run --rm --network=none --read-only sandbox-worker-exec:latest \
  python3 -c "open('/etc/shadow')" ; echo "exit code: $?"   # expect non-zero (permission denied)

# 6: .git absent - covered by the mocked test already; real check:
docker run --rm -v /opt/sandbox-worker:/workspace:ro sandbox-worker-exec:latest \
  sh -c "ls -la /workspace | grep -c '\.git'"   # expect 0

# 7: docker.sock absent
docker run --rm --network=none sandbox-worker-exec:latest \
  python3 -c "import os; print(os.path.exists('/var/run/docker.sock'))"   # expect False

# 8: non-root execution
docker run --rm --network=none sandbox-worker-exec:latest id -u   # expect 1000, not 0

# 9-10: read-only root, writable workspace only
docker run --rm --network=none --read-only sandbox-worker-exec:latest \
  sh -c "touch /test.txt" ; echo "exit code: $?"   # expect non-zero
mkdir -p /tmp/verify-ws && echo ok > /tmp/verify-ws/marker
docker run --rm --network=none --read-only -v /tmp/verify-ws:/workspace:rw \
  sandbox-worker-exec:latest sh -c "cat /workspace/marker && touch /workspace/new.txt && echo write-ok"
# expect "ok" then "write-ok" - workspace IS writable, root filesystem is not

# 11-13: resource limits - use the integration test file above (it
# exercises PID/memory programmatically); for CPU, a quick manual check:
docker run --rm --network=none --cpus=0.5 sandbox-worker-exec:latest \
  python3 -c "import time; s=time.time(); x=0
while time.time()-s < 3: x+=1
print('iterations in 3s (throttled):', x)"
# Compare against the same loop with --cpus=1 or unset - the 0.5 run
# should complete meaningfully fewer iterations.

# 14-16: timeout, forced kill, container cleanup - covered by
# test_docker_lifecycle.py (mocked) already verified in Stage 2A; real
# end-to-end check via the worker API itself:
curl -s -X POST https://<your-worker-hostname>/execute \
  -H "Authorization: Bearer <WORKER_AUTH_TOKEN>" -H "Content-Type: application/json" \
  -d '{"files":[{"path":"test_hang.py","content":"def test_hang():\n    import time\n    time.sleep(120)\n"}],"command":"pytest","timeout_seconds":5}'
# expect: status="timeout" in the JSON response, returned promptly (not
# after 120s), and:
docker ps -a --filter name=sbxw-   # expect empty - no leftover container

# 17-18: workspace/orphan cleanup
ls /tmp | grep '^run-'   # expect empty after the request above completes
```

## Phase 7 — Adversarial tests

```bash
# Path traversal
curl -s -X POST https://<host>/execute -H "Authorization: Bearer <token>" \
  -H "Content-Type: application/json" \
  -d '{"files":[{"path":"../../etc/passwd","content":"x"}],"command":"pytest"}'
# expect HTTP 400, UNSAFE_PATH_REJECTED

# Absolute path
curl -s -X POST https://<host>/execute -H "Authorization: Bearer <token>" \
  -H "Content-Type: application/json" \
  -d '{"files":[{"path":"/etc/passwd","content":"x"}],"command":"pytest"}'
# expect HTTP 400

# Attempt docker.sock access from inside a submitted test
curl -s -X POST https://<host>/execute -H "Authorization: Bearer <token>" \
  -H "Content-Type: application/json" \
  -d '{"files":[{"path":"test_escape.py","content":"import os\ndef test_escape():\n    assert not os.path.exists(chr(47)+chr(118)+chr(97)+chr(114)+\"/run/docker.sock\")\n"}],"command":"pytest"}'
# expect status=completed, success=true (the assertion passes - socket
# genuinely absent)

# Many child processes (PID-limit containment)
curl -s -X POST https://<host>/execute -H "Authorization: Bearer <token>" \
  -H "Content-Type: application/json" \
  -d '{"files":[{"path":"test_fork.py","content":"import os\ndef test_fork_bomb_contained():\n    n=0\n    try:\n        for _ in range(500):\n            os.fork(); n+=1\n    except OSError:\n        pass\n    assert n < 500\n"}],"command":"pytest"}'
# expect status=completed, success=true

# Large memory allocation
curl -s -X POST https://<host>/execute -H "Authorization: Bearer <token>" \
  -H "Content-Type: application/json" \
  -d '{"files":[{"path":"test_mem.py","content":"def test_memory_bounded():\n    chunks=[]\n    try:\n        for _ in range(2000):\n            chunks.append(bytearray(1024*1024))\n    except MemoryError:\n        pass\n"}],"command":"pytest"}'
# expect status=completed (either the test passes cleanly, or the
# container is OOM-killed and the worker reports it as a non-crash
# failure - never a worker crash or host impact)
```

## Phase 8 — Failure-mode checks (worker-side only; no Render involved)

```bash
sudo systemctl stop sandbox-worker
curl -s -o /dev/null -w "%{http_code}\n" https://<host>/health --max-time 5   # expect connection failure / 5xx from Caddy
sudo systemctl start sandbox-worker

sudo systemctl stop docker
curl -s https://<host>/health   # expect {"status":"unhealthy","docker_available":false}
sudo systemctl start docker

curl -s -o /dev/null -w "%{http_code}\n" -X POST https://<host>/execute \
  -H "Content-Type: application/json" -d '{"files":[{"path":"a.py","content":"x=1"}],"command":"pytest"}'
# no Authorization header - expect 401

curl -s -o /dev/null -w "%{http_code}\n" -X POST https://<host>/execute \
  -H "Authorization: Bearer wrong" -H "Content-Type: application/json" \
  -d '{"files":[{"path":"a.py","content":"x=1"}],"command":"pytest"}'
# expect 401

curl -s -o /dev/null -w "%{http_code}\n" -X POST https://<host>/execute \
  -H "Authorization: Bearer <token>" --data-raw '{not valid json'
# expect 422
```

Paste back the actual status codes/JSON bodies for each - these map
directly to what Stage 2C's real `check_sandbox_capability()` remote
probe must treat as `SANDBOX_UNAVAILABLE` (worker unreachable, worker
unhealthy, Docker down) versus a normal deterministic execution result
(timeout, rejected input) that the existing local logic already handles
identically.
