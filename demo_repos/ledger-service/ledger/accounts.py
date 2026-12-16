from dataclasses import dataclass, field
from decimal import Decimal


@dataclass
class Account:
    account_id: str
    currency: str = "USD"
    balance: Decimal = field(default_factory=lambda: Decimal("0.00"))


class AccountRegistry:
    """In-memory tenant-isolated account store."""

    def __init__(self) -> None:
        self._accounts: dict[str, Account] = {}

    def create_account(self, account_id: str, currency: str = "USD", initial_balance: str = "0.00") -> Account:
        acc = Account(account_id=account_id, currency=currency.upper(), balance=Decimal(initial_balance))
        self._accounts[account_id] = acc
        return acc

    def get(self, account_id: str) -> Account:
        if account_id not in self._accounts:
            raise KeyError(f"Account not found: {account_id}")
        return self._accounts[account_id]

    def apply_delta(self, account_id: str, delta: Decimal) -> Decimal:
        acc = self.get(account_id)
        updated = acc.balance + delta
        if updated < Decimal("0.00"):
            raise ValueError(f"Insufficient funds in account {account_id}")
        acc.balance = updated
        return acc.balance
