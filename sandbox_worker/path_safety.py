"""
Path containment for files submitted to the sandbox worker.

Reuses backend.policy.path_filter.safe_repo_relative_path - the same
resolve()-based, symlink-safe containment primitive P0-1 already
established for every other LLM/tenant-controlled file_path in this
codebase - rather than reimplementing traversal/absolute/drive-letter/UNC
detection a second time here.

One addition on top of it: an explicit NUL-byte check. Embedding a NUL
byte in a path can raise a ValueError from Path()/the OS layer on some
platforms rather than being cleanly rejected as `None` the way every
other unsafe shape already is - a raised exception here must never be
allowed to escape as an unhandled 500.
"""
from pathlib import Path
from typing import Optional

from backend.policy.path_filter import safe_repo_relative_path


def safe_workspace_path(workspace_root: Path, candidate_path: Optional[str]) -> Optional[Path]:
    """Returns the absolute, contained path for `candidate_path` under
    `workspace_root`, or None if it is unsafe in any way. Callers MUST
    treat None as a hard rejection of the entire request - never write
    anything, never fall back to a guessed or partial path."""
    if candidate_path is None or "\x00" in candidate_path:
        return None
    try:
        return safe_repo_relative_path(workspace_root, candidate_path)
    except (OSError, ValueError):
        # Path()/resolve() can themselves raise on some malformed inputs
        # (e.g. invalid unicode surrogate escapes) on some platforms -
        # treat any such failure as unsafe rather than letting it
        # propagate as an unhandled error.
        return None
