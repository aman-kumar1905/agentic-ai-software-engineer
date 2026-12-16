import json
from typing import Any

from parser.schema import ConfigSchema, ConfigValidationError
from parser.validator import validate_config_dict


def parse_numeric_expr(raw: Any) -> int:
    """Parses integer configuration expressions safely without arbitrary code execution."""
    if isinstance(raw, bool):
        raise ConfigValidationError("Boolean is not a valid numeric config expression")
    if isinstance(raw, int):
        return raw
    if isinstance(raw, str):
        text = raw.strip()
        if text.isdigit():
            return int(text)
        # BUG: Does not safely parse simple arithmetic expressions such as "30 * 2" or "1024 * 2"
        raise ConfigValidationError(f"Unsupported numeric expression: {raw!r}")
    raise ConfigValidationError(f"Expected int or expression string, got {type(raw).__name__}")


def load_config(raw_json: str, schema: ConfigSchema | None = None) -> dict[str, int]:
    """Loads JSON configuration, resolves numeric expressions, and validates bounds."""
    data = json.loads(raw_json)
    if not isinstance(data, dict):
        raise ConfigValidationError("Root config must be a JSON object")

    resolved: dict[str, int] = {}
    for key, val in data.items():
        resolved[key] = parse_numeric_expr(val)

    validate_config_dict(resolved, schema or ConfigSchema())
    return resolved
