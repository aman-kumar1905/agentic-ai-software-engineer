"""
Entrypoint: `python -m sandbox_worker.main`.

WORKER_AUTH_TOKEN must be set for the worker to accept any request at all
- see sandbox_worker/auth.py. Not setting it does not open the worker up;
it makes every request fail closed with 401 instead.
"""
import os

import uvicorn


def main() -> None:
    host = os.getenv("SANDBOX_WORKER_HOST", "0.0.0.0")
    port = int(os.getenv("SANDBOX_WORKER_PORT", "8001"))
    uvicorn.run("sandbox_worker.app:app", host=host, port=port, log_level="info")


if __name__ == "__main__":
    main()
