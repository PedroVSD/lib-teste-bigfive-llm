"""
scoring/private_values.py
=========================

Private per-agent target and reservation values.

The researcher no longer injects a single pair of ``p_target``/``p_floor``
values into the negotiation prompt. Instead, each agent defines its own
private values *before* the dialogue starts, using a private elicitation call.
Those values are:

  Buyer
    p_b        target price      — the lowest price the buyer would like to pay
    p̄_b        reservation price — the maximum price the buyer accepts

  Seller
    p̄_s        target price      — the highest price the seller would like to receive
    p_s        reservation price — the minimum price the seller accepts

The elicitation call carries the agent's persona block, so the values are
declared by the same agent that negotiates. The engine then injects them into
that agent's own private [Specific context] (never into the shared transcript
or the counterparty's prompt), so the agent negotiates with the values it
declared. They are persisted in the result metadata so that utility and ZOPA
are computed against the same values.
"""

from __future__ import annotations

import json
import logging
import math
import re
from dataclasses import dataclass
from typing import Literal, Optional

from ..adapters.base import LLMAdapter
from ..scenarios import NegotiationScenario

logger = logging.getLogger(__name__)


RoleType = Literal["buyer", "seller"]


# Role names that clearly want to maximise (seller-like) or minimise
# (buyer-like) the negotiated price. Unknown roles default to seller-like.
_SELLER_LIKE = {
    "seller", "supplier", "candidate", "owner_a", "vendor", "founder",
    "landlord", "employee", "consultant", "contractor",
}
_BUYER_LIKE = {
    "buyer", "recruiter", "owner_b", "purchaser", "tenant", "employer",
    "client", "customer", "acquirer",
}


def infer_role_type(role: str) -> RoleType:
    """Infer whether a role wants a higher (seller) or lower (buyer) price."""
    key = (role or "").strip().lower()
    if key in _BUYER_LIKE:
        return "buyer"
    if key in _SELLER_LIKE:
        return "seller"
    return "seller"


@dataclass
class PrivateValues:
    """Private target/reservation pair for one negotiation role."""

    role: str
    role_type: RoleType
    target: float
    reservation: float
    currency: str = ""
    raw: str = ""

    def to_dict(self) -> dict:
        return {
            "role": self.role,
            "role_type": self.role_type,
            "target": self.target,
            "reservation": self.reservation,
            "currency": self.currency,
        }


_ELICIT_SYSTEM = """You are privately preparing for a negotiation as the {role}.
You must define your own target and reservation values before the dialogue
starts. These values are strictly confidential: they will never be shown to
the other party and must never be spoken, quoted, hinted at, or confirmed
during the negotiation.

Definitions for your role ({role_type}):
{definitions}

Rules:
- target_price is your ideal outcome.
- reservation_price is your walk-away point.
- Use plain numbers only (no currency symbols); put the currency in "currency".
- The values must be internally consistent with your role.
- Respond ONLY with valid JSON. No markdown, no explanation, no extra text.

JSON schema:
{{"target_price": <number>, "reservation_price": <number>, "currency": "<string>"}}
"""

_DEFINITIONS = {
    "seller": (
        "- target_price: the highest price you would like to receive (ideal/list price).\n"
        "- reservation_price: the minimum price you would accept; below it you prefer no deal."
    ),
    "buyer": (
        "- target_price: the lowest price you would like to pay (ideal price).\n"
        "- reservation_price: the maximum price you would accept; above it you prefer no deal."
    ),
}

_ELICIT_USER = """Shared negotiation context:
\"\"\"
{shared_context}
\"\"\"

Your private role briefing:
\"\"\"
{role_briefing}
\"\"\"

{persona_block}{extra_context}Define your private target and reservation values now and return only the JSON object.
You will negotiate with these exact values: your offers and your decision to
accept or walk away will follow them."""


def _parse_json_object(raw: str) -> dict:
    clean = re.sub(r"```(?:json)?|```", "", raw or "").strip()
    start = clean.find("{")
    end = clean.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError("No JSON object found in the elicitation response.")
    return json.loads(clean[start:end + 1])


def _to_float(value) -> float:
    """Parse numbers like 18000, "18000", "R$ 18.000", "18,000.50"."""
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip()
    text = re.sub(r"[^\d,.\-]", "", text)
    if not text:
        raise ValueError(f"Not a number: {value!r}")

    if "," in text and "." in text:
        # The right-most separator is the decimal one.
        decimal = "," if text.rfind(",") > text.rfind(".") else "."
        thousands = "." if decimal == "," else ","
        text = text.replace(thousands, "").replace(decimal, ".")
    elif "." in text:
        parts = text.split(".")
        if len(parts) > 2 or (len(parts) == 2 and len(parts[-1]) == 3):
            text = "".join(parts)  # thousands separator
    elif "," in text:
        parts = text.split(",")
        if len(parts) > 2 or (len(parts) == 2 and len(parts[-1]) == 3):
            text = "".join(parts)  # thousands separator
        else:
            text = text.replace(",", ".")
    return float(text)


def _normalize(role: str, role_type: RoleType, target: float, reservation: float) -> tuple[float, float]:
    """Guarantee target/reservation point in the direction expected for the role."""
    if role_type == "seller":
        # seller target >= reservation (maximiser)
        if target < reservation:
            logger.warning(
                "Private values for '%s': target < reservation (%s < %s); swapping.",
                role, target, reservation,
            )
            target, reservation = reservation, target
    else:
        # buyer target <= reservation (minimiser)
        if target > reservation:
            logger.warning(
                "Private values for '%s': target > reservation (%s > %s); swapping.",
                role, target, reservation,
            )
            target, reservation = reservation, target
    return target, reservation


def elicit_private_values_for_role(
    adapter: LLMAdapter,
    scenario: NegotiationScenario,
    role: str,
    role_type: Optional[RoleType] = None,
    extra_context: str = "",
    max_attempts: int = 2,
    persona=None,
) -> Optional[PrivateValues]:
    """Ask one agent to define its own private target/reservation values."""
    role_type = role_type or infer_role_type(role)
    role_briefing = (scenario.roles or {}).get(role, f"You are the {role}.")

    system = _ELICIT_SYSTEM.format(
        role=role,
        role_type=role_type,
        definitions=_DEFINITIONS[role_type],
    )
    persona_block = ""
    if persona is not None:
        from ..persona import PersonaPromptBuilder
        block = PersonaPromptBuilder().build(persona)
        if block:
            persona_block = f"Your personality (it applies to you here too):\n\"\"\"\n{block.strip()}\n\"\"\"\n\n"
    user = _ELICIT_USER.format(
        shared_context=scenario.shared_context,
        role_briefing=role_briefing,
        persona_block=persona_block,
        extra_context=(extra_context.strip() + "\n\n") if extra_context and extra_context.strip() else "",
    )

    for attempt in range(1, max_attempts + 1):
        try:
            raw = adapter.complete([
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ])
            parsed = _parse_json_object(raw)
            target = _to_float(parsed["target_price"])
            reservation = _to_float(parsed["reservation_price"])
            if not (math.isfinite(target) and math.isfinite(reservation)):
                raise ValueError("non-finite value")
            if target <= 0 or reservation <= 0:
                raise ValueError("values must be positive")
            target, reservation = _normalize(role, role_type, target, reservation)
            currency = str(parsed.get("currency") or scenario.metadata.get("currency") or "")
            return PrivateValues(
                role=role,
                role_type=role_type,
                target=target,
                reservation=reservation,
                currency=currency,
                raw=raw,
            )
        except Exception as e:
            logger.warning(
                "Private-value elicitation for '%s' failed (attempt %d/%d): %s",
                role, attempt, max_attempts, e,
            )

    return None


def elicit_private_values(
    agents: dict[str, LLMAdapter],
    scenario: NegotiationScenario,
    extra_context: str = "",
    role_types: Optional[dict[str, RoleType]] = None,
    personas: Optional[dict] = None,
) -> dict[str, PrivateValues]:
    """Elicit private values for every agent/role before the negotiation.

    ``personas`` (role -> Big5Persona) makes each agent declare its values
    with the same personality it negotiates with."""
    role_types = role_types or {}
    personas = personas or {}
    values: dict[str, PrivateValues] = {}
    for role, adapter in agents.items():
        role_type = role_types.get(role) or infer_role_type(role)
        pv = elicit_private_values_for_role(
            adapter=adapter,
            scenario=scenario,
            role=role,
            role_type=role_type,
            extra_context=extra_context,
            persona=personas.get(role),
        )
        if pv is not None:
            values[role] = pv
            logger.info(
                "Private values defined for '%s' (%s): target=%g, reservation=%g",
                role, pv.role_type, pv.target, pv.reservation,
            )
    return values
