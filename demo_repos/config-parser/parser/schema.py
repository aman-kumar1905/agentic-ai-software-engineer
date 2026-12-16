from dataclasses import dataclass


class ConfigValidationError(ValueError):
    """Raised when configuration values violate schema rules."""


@dataclass(frozen=True)
class ConfigSchema:
    min_timeout: int = 1
    max_timeout: int = 3600
    max_memory_mb: int = 4096
    required_keys: tuple[str, ...] = ("timeout_seconds", "memory_mb")

    def summary(self) -> dict[str, int]:
        return {
            "min_timeout": self.min_timeout,
            "max_timeout": self.max_timeout,
            "max_memory_mb": self.max_memory_mb,
        }
