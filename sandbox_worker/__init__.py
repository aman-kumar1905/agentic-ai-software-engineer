"""
Sandbox worker: a self-contained HTTP service that executes untrusted,
tenant-submitted Python code (pytest/lint/typecheck) inside a single-use,
hardened Docker container.

This package is intentionally standalone - it does not import from
`backend.*` except for the one shared, already-audited path-containment
primitive (backend.policy.path_filter.safe_repo_relative_path) and the
existing pytest-output parsing helpers (backend.sandbox.runner), so the
worker's own execution-safety semantics can never quietly drift from the
main application's.

Stage 2A scope: this service exists and is fully tested, but nothing in
`backend/` calls it yet. SandboxRunner.run_command() and
check_sandbox_capability() are unchanged - wiring them to this worker is
Stage 2B.
"""
