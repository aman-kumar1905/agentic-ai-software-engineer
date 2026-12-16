import pytest
from parser import ConfigValidationError, load_config, parse_numeric_expr


def test_parse_plain_integer():
    assert parse_numeric_expr("45") == 45
    assert parse_numeric_expr(120) == 120


def test_parse_safe_arithmetic_expression():
    assert parse_numeric_expr("30 * 2") == 60
    assert parse_numeric_expr("1024 + 512") == 1536
    assert load_config('{"timeout_seconds": "15 * 4", "memory_mb": "512 * 2"}') == {
        "timeout_seconds": 60,
        "memory_mb": 1024,
    }


def test_rejects_unsafe_expressions():
    with pytest.raises(ConfigValidationError):
        parse_numeric_expr("__import__('os').system('id')")
