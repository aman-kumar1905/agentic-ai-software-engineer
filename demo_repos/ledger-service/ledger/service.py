from dataclasses import dataclass
from decimal import Decimal

from ledger.accounts import AccountRegistry
from ledger.currency import convert_amount, round_currency


@dataclass
class TransferResult:
    tx_id: str
    debited_amount: Decimal
    credited_amount: Decimal
    replayed: bool = False


class LedgerService:
    """Executes currency-aware transfers with idempotency guarantees."""

    def __init__(self, registry: AccountRegistry) -> None:
        self.registry = registry
        self._idempotency_cache: dict[str, TransferResult] = {}

    def transfer(
        self,
        tx_id: str,
        from_account_id: str,
        to_account_id: str,
        amount: Decimal | str,
        idempotency_key: str | None = None,
    ) -> TransferResult:
        src = self.registry.get(from_account_id)
        dst = self.registry.get(to_account_id)
        debit_amount = round_currency(Decimal(str(amount)))
        if debit_amount <= Decimal("0.00"):
            raise ValueError("Transfer amount must be positive")

        # BUG: Idempotency check happens AFTER debiting source account when key is replayed
        self.registry.apply_delta(from_account_id, -debit_amount)
        credit_amount = convert_amount(debit_amount, src.currency, dst.currency)
        self.registry.apply_delta(to_account_id, credit_amount)

        result = TransferResult(
            tx_id=tx_id,
            debited_amount=debit_amount,
            credited_amount=credit_amount,
            replayed=False,
        )
        if idempotency_key:
            if idempotency_key in self._idempotency_cache:
                prev = self._idempotency_cache[idempotency_key]
                return TransferResult(
                    tx_id=prev.tx_id,
                    debited_amount=prev.debited_amount,
                    credited_amount=prev.credited_amount,
                    replayed=True,
                )
            self._idempotency_cache[idempotency_key] = result
        return result
