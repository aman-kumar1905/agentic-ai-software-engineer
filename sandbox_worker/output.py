"""
Output shaping for the sandbox worker's ExecuteResponse - deliberately
identical in behavior to the tail of backend.sandbox.runner.SandboxRunner.
run_command(), reusing its two parsing helpers rather than duplicating
the parsing logic, so the worker's response semantics can never quietly
drift from the existing local backend's TestExecutionResult semantics.
"""
from typing import Optional, Tuple

from backend.sandbox.runner import extract_failures_and_errors, parse_pytest_summary


def build_result_fields(stdout: str, stderr: str, exit_code: int) -> Tuple[int, int, Optional[str]]:
    """Mirrors SandboxRunner.run_command's own tail exactly: parse
    pass/fail counts and a failure summary from stdout (harmless no-ops
    for non-pytest commands, whose output simply won't match the
    pytest-shaped patterns), falling back to a truncated stderr/stdout
    tail when nothing was parsed but the command still failed."""
    passed_count, failed_count = parse_pytest_summary(stdout)
    error_summary = extract_failures_and_errors(stdout)

    if not error_summary and exit_code != 0:
        error_summary = stderr.strip() or stdout.strip()
        if len(error_summary) > 500:
            error_summary = error_summary[:500] + "... [truncated]"

    return passed_count, failed_count, (error_summary or None)


def truncate(text: str, limit_bytes: int) -> str:
    """Truncates `text` to at most `limit_bytes` UTF-8 bytes, never
    splitting a multi-byte character, appending a clear marker."""
    encoded = text.encode("utf-8", errors="replace")
    if len(encoded) <= limit_bytes:
        return text
    return encoded[:limit_bytes].decode("utf-8", errors="ignore") + "\n...[truncated]"
