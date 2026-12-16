from decimal import ROUND_HALF_UP, Decimal

EXCHANGE_RATES_TO_USD: dict[str, Decimal] = {
    "USD": Decimal("1.00"),
    "EUR": Decimal("1.085"),
    "GBP": Decimal("1.265"),
    "JPY": Decimal("0.0067"),
}


def round_currency(value: float | Decimal) -> Decimal:
    """Rounds a monetary value to 2 decimal places using banker-safe half-up rounding."""
    dec = value if isinstance(value, Decimal) else Decimal(str(value))
    return dec.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)


def convert_amount(amount: float | Decimal, from_currency: str, to_currency: str) -> Decimal:
    """Converts an amount between supported currencies."""
    src = from_currency.upper()
    dst = to_currency.upper()
    if src not in EXCHANGE_RATES_TO_USD or dst not in EXCHANGE_RATES_TO_USD:
        raise ValueError(f"Unsupported currency pair: {src}->{dst}")
    if src == dst:
        return round_currency(amount)

    # BUG: Float multiplication + int truncation loses fractional cents instead of Decimal ROUND_HALF_UP
    raw = float(amount) * float(EXCHANGE_RATES_TO_USD[src]) / float(EXCHANGE_RATES_TO_USD[dst])
    truncated = int(raw * 100) / 100
    return Decimal(f"{truncated:.2f}")
