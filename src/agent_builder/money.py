"""Dollar amounts are Decimals with exactly two decimal places."""

from __future__ import annotations

from decimal import Decimal

CENT = Decimal("0.01")
ZERO = Decimal("0.00")


def to_cents(value: Decimal) -> Decimal:
    """Give an amount two decimals, so 50, 50.0 and 5E+1 all read as 50.00."""
    return value.quantize(CENT)
