"""
scoring/zopa.py
===============

ZOPA (Zone of Possible Agreement) position of the final deal.

    z = (P - L) / (U - L)

where:
  P = final agreed price (``p`` / ``p_deal``)
  L = lower bound of the bargaining zone
      (the opening side's floor when the opening side is the seller)
  U = upper bound of the bargaining zone
      (the counterparty's ceiling when the counterparty is the buyer)

In practice L is the seller's reservation price and U is the buyer's
reservation price. When the buyer opens, the two bounds are normalised so
that L < U still holds (L is always the lower bound of the zone).

Interpretation:
  z = 0   → deal at the seller's reservation (lower edge)
  z = 1   → deal at the buyer's reservation (upper edge)
  0 < z < 1 → inside the ZOPA
  z outside [0, 1] → outside the ZOPA (should not happen for a valid deal)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from .utility import UtilityResult


@dataclass
class ZOPAResult:
    agreed_price: Optional[float]
    lower_bound: Optional[float]   # L
    upper_bound: Optional[float]   # U
    zopa: Optional[float]          # z = (P - L) / (U - L)
    opening_role: str = ""
    note: str = ""

    def to_dict(self) -> dict:
        return {
            "agreed_price": self.agreed_price,
            "lower_bound": self.lower_bound,
            "upper_bound": self.upper_bound,
            "zopa": self.zopa,
            "opening_role": self.opening_role,
            "note": self.note,
        }


def compute_zopa(
    agreed_price: Optional[float],
    utility_results: dict[str, UtilityResult],
    opening_role: str = "",
) -> ZOPAResult:
    """Compute the ZOPA position from the utility params (reservation prices)."""
    seller = next(
        (r for r in utility_results.values() if r.role_type == "seller"), None
    )
    buyer = next(
        (r for r in utility_results.values() if r.role_type == "buyer"), None
    )

    # Lower bound = seller's reservation (minimum) ; upper bound = buyer's
    # reservation (maximum).
    lower = seller.params.p_floor if seller is not None else None
    upper = buyer.params.p_floor if buyer is not None else None

    if agreed_price is None:
        return ZOPAResult(None, lower, upper, None, opening_role, "No agreement — ZOPA not calculable.")
    if lower is None or upper is None:
        return ZOPAResult(agreed_price, lower, upper, None, opening_role,
                          "Missing seller or buyer reservation value.")
    if upper == lower:
        return ZOPAResult(agreed_price, lower, upper, None, opening_role,
                          "Degenerate ZOPA: L == U.")
    if upper < lower:
        return ZOPAResult(agreed_price, lower, upper, None, opening_role,
                          "No positive ZOPA: buyer reservation below seller reservation.")

    z = (agreed_price - lower) / (upper - lower)
    opening_is_buyer = any(
        r.role == opening_role and r.role_type == "buyer"
        for r in utility_results.values()
    )
    note = (
        "The buyer opened: L/U are normalised to the seller/buyer reservation "
        "bounds so that L < U."
        if opening_is_buyer else ""
    )
    return ZOPAResult(agreed_price, lower, upper, z, opening_role, note)
