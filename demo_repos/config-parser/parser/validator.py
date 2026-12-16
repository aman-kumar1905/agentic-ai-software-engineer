
from parser.schema import ConfigSchema, ConfigValidationError


def validate_config_dict(config: dict[str, int], schema: ConfigSchema) -> None:
    """Validates required keys and range bounds for normalized integer configuration."""
    for req in schema.required_keys:
        if req not in config:
            raise ConfigValidationError(f"Missing required key: {req}")

    timeout = config["timeout_seconds"]
    if timeout < schema.min_timeout or timeout > schema.max_timeout:
        raise ConfigValidationError(
            f"timeout_seconds={timeout} out of range [{schema.min_timeout}, {schema.max_timeout}]"
        )

    mem = config["memory_mb"]
    if mem <= 0 or mem > schema.max_memory_mb:
        raise ConfigValidationError(
            f"memory_mb={mem} out of range [1, {schema.max_memory_mb}]"
        )
