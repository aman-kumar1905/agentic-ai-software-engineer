import ast
from typing import Tuple, Optional
from backend.developer.models import FilePatch, PatchValidationResult


def validate_python_syntax(code: str) -> Tuple[bool, Optional[str]]:
    """
    Validates Python source code syntax using Python's AST parser.
    Returns (True, None) if syntax is correct, or (False, error_message)
    if there are syntax or indentation errors.
    """
    try:
        ast.parse(code)
        return True, None
    except SyntaxError as e:
        error_msg = f"SyntaxError: {e.msg} (line {e.lineno}, column {e.offset})"
        if e.text:
            error_msg += f"\nCode line: {e.text.strip()}"
        return False, error_msg
    except Exception as e:
        return False, f"Error: {str(e)}"


def strip_markdown_fence(code: str) -> str:
    """
    Strips outer markdown code block fences (e.g. ```python ... ```) if present.
    """
    if not code:
        return code
    stripped = code.strip()
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        if lines and lines[0].strip().startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        return "\n".join(lines)
    return code


def _line_spans(text: str) -> list[tuple[int, int, int, str]]:
    """Returns [(start_idx, end_no_nl_idx, end_with_nl_idx, raw_line_no_nl), ...]."""
    spans: list[tuple[int, int, int, str]] = []
    pos = 0
    for line in text.splitlines(keepends=True):
        end_with_nl = pos + len(line)
        raw_no_nl = line.rstrip("\r\n")
        end_no_nl = pos + len(raw_no_nl)
        spans.append((pos, end_no_nl, end_with_nl, raw_no_nl))
        pos = end_with_nl
    return spans


def _find_unique_normalized_span(
    source_content: str, snippet: str, upd: str
) -> Optional[tuple[int, int]]:
    """
    Strictly fail-closed normalized line-matching fallback.
    Level A: line endings + trailing whitespace normalized.
    Level B: collapsed internal horizontal whitespace per line (only if Level A finds 0).
    Returns exact character span (start, end) ONLY if the normalized sequence matches
    EXACTLY ONCE in `source_content`; returns None on 0 matches or >=2 (ambiguous) matches.
    """
    snip_lines = snippet.replace("\r\n", "\n").splitlines()
    while snip_lines and not snip_lines[0].strip():
        snip_lines.pop(0)
    while snip_lines and not snip_lines[-1].strip():
        snip_lines.pop()

    if not snip_lines:
        return None

    src_spans = _line_spans(source_content)
    m = len(snip_lines)
    if len(src_spans) < m:
        return None

    def _span_indices_for(norm_fn) -> list[int]:
        target_norm = [norm_fn(line) for line in snip_lines]
        if not any(target_norm):
            return []
        hits: list[int] = []
        for i in range(len(src_spans) - m + 1):
            window = [norm_fn(src_spans[i + k][3]) for k in range(m)]
            if window == target_norm:
                hits.append(i)
                if len(hits) > 1:
                    return hits
        return hits

    # Level A: line-ending & trailing-whitespace normalization
    hits = _span_indices_for(lambda s: s.rstrip(" \t\r\n"))
    if len(hits) > 1:
        return None  # Ambiguous match: strictly fail closed
    if not hits:
        # Level B: collapsed internal whitespace (only when Level A found zero)
        hits = _span_indices_for(lambda s: " ".join(s.split()))
        if len(hits) != 1:
            return None

    start_line_idx = hits[0]
    end_line_idx = start_line_idx + m - 1
    start_char = src_spans[start_line_idx][0]
    has_trailing_nl = src_spans[end_line_idx][1] < src_spans[end_line_idx][2]
    # Preserve EOF newline strictness: if the snippet explicitly ended with a newline
    # but the final matched line in source_content lacks a trailing newline, reject.
    if snippet.endswith(("\n", "\r\n")) and not has_trailing_nl:
        return None
    end_char = (
        src_spans[end_line_idx][2]
        if (has_trailing_nl and upd.endswith(("\n", "\r\n")))
        else src_spans[end_line_idx][1]
    )
    return start_char, end_char


class SafePatcher:
    """
    Safely applies patches to code strings and validates the output syntax for Python files.
    """

    @staticmethod
    def apply_patch(source_content: str, patch: FilePatch) -> PatchValidationResult:
        orig = patch.original_code_snippet
        upd = patch.updated_code_snippet

        if not orig:
            applied = upd
        elif orig in source_content:
            # Primary path: exact verbatim substring match
            applied = source_content.replace(orig, upd, 1)
        else:
            # Strict unique whitespace/line-ending normalized fallback
            span = _find_unique_normalized_span(source_content, orig, upd)
            if span is None:
                return PatchValidationResult(
                    is_valid=False,
                    syntax_errors=[
                        f"Target original snippet not found in source file: {patch.file_path}"
                    ],
                    applied_content=None,
                )
            start_char, end_char = span
            applied = source_content[:start_char] + upd + source_content[end_char:]

        # Validate syntax if the target file is a Python file
        if patch.file_path.lower().endswith(".py"):
            is_valid, error_msg = validate_python_syntax(applied)
            if not is_valid:
                # If the LLM wrapped the snippet in markdown code fences, strip and re-validate
                cleaned = strip_markdown_fence(applied)
                if cleaned != applied:
                    is_valid_cleaned, error_cleaned = validate_python_syntax(cleaned)
                    if is_valid_cleaned:
                        applied = cleaned
                        is_valid = True
                        error_msg = None

            if not is_valid:
                return PatchValidationResult(
                    is_valid=False,
                    syntax_errors=[error_msg] if error_msg else ["Unknown syntax error"],
                    applied_content=None,
                )

        return PatchValidationResult(
            is_valid=True,
            syntax_errors=[],
            applied_content=applied,
        )
