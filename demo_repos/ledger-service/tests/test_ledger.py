from decimal import Decimal

from ledger import AccountRegistry, LedgerService, convert_amount


def test_same_currency_conversion():
    assert convert_amount(Decimal("12.345"), "USD", "USD") == Decimal("12.35")


def test_cross_currency_half_up_rounding():
    # 10.00 EUR -> USD: 10.00 * 1.085 / 1.00 = 10.85
    assert convert_amount(Decimal("10.00"), "EUR", "USD") == Decimal("10.85")
    # 1.00 EUR -> GBP: 1.085 / 1.265 = 0.8577... -> rounds half-up to 0.86 (bug truncates to 0.85)
    assert convert_amount(Decimal("1.00"), "EUR", "GBP") == Decimal("0.86")


def test_idempotent_transfer_does_not_double_debit():
    reg = AccountRegistry()
    reg.create_account("acct-a", "EUR", "100.00")
    reg.create_account("acct-b", "USD", "0.00")
    svc = LedgerService(reg)

    first = svc.transfer("tx-1", "acct-a", "acct-b", "10.00", idempotency_key="idem-1")
    replay = svc.transfer("tx-2", "acct-a", "acct-b", "10.00", idempotency_key="idem-1")

    assert first.replayed is False
    assert replay.replayed is True
    assert reg.get("acct-a").balance == Decimal("90.00")
    assert reg.get("acct-b").balance == Decimal("10.85")
