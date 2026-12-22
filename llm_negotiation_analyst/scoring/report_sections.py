"""
Report sections for Utility and Satisfaction.
Import and call from generator.py.
"""

from .utility import UtilityResult
from .satisfaction import SatisfactionScores, CATEGORY_LABELS, IPC_QUESTIONS


def joint_utility(p, p_s, p_b):
    """Nash product of the surplus shares inside the ZOPA (Luce & Raiffa Eq.4).

    ``p_s`` is the seller's reservation, ``p_b`` the buyer's reservation.
    Returns ``(value, None)`` or ``(None, reason)``. The product is only
    meaningful when a ZOPA exists (p_b > p_s) and the price lies inside it:
    outside it both factors can be negative and their product would look like
    a positive, reasonable deal.
    """
    if p is None or p_s is None or p_b is None:
        return None, None
    if p_b < p_s:
        return None, "no ZOPA: buyer reservation below seller reservation"
    if p_b == p_s:
        return None, "degenerate ZOPA: both reservations are equal"
    if p < p_s:
        return None, "price below the seller's reservation"
    if p > p_b:
        return None, "price above the buyer's reservation"
    return (p - p_s) * (p_b - p) / ((p_b - p_s) ** 2), None


def render_utility_section(utility_results: dict[str, UtilityResult], zopa_result=None) -> list[str]:
    """
    Generate the Economic Utility Markdown section for the report.
    Returns a list of lines to append in the generator.
    """
    if not utility_results:
        return []

    lines = []
    a = lines.append

    a("## Economic Utility")
    a("")
    a(
        "_Utility measures how well each agent did relative to their own private "
        "target and reservation values. These values are elicited from each agent "
        "before the dialogue and never shared with the counterparty. "
        "Scale: 0.0 = obtained the minimum acceptable; 1.0 = obtained the target value; "
        "> 1.0 = beat the target; < 0.0 = fell below the floor._"
    )
    a("")

    # Check whether any result has an extracted price
    any_settled = any(r.settled for r in utility_results.values())
    if not any_settled:
        a("_No agreement with a defined price detected. Utility not calculable._")
        a("")
        return lines

    # Comparison table
    a("| Role | Type | Agreed Price | Target Price | Floor / Ceiling | Utility | Interpretation |")
    a("|-------|------|----------------|------------|-------------|-----------|---------------|")

    for role, res in utility_results.items():
        price_str  = f"{res.params.currency}{res.agreed_price:,.2f}{res.params.unit}" if res.agreed_price else "—"
        target_str = f"{res.params.currency}{res.params.p_target:,.2f}{res.params.unit}"
        floor_str  = f"{res.params.currency}{res.params.p_floor:,.2f}{res.params.unit}"
        util_str   = f"**{res.utility:.3f}**" if res.utility is not None else "—"
        interp     = res.interpretation.split(".")[0]  # first sentence only
        a(f"| {role} | {res.role_type} | {price_str} | {target_str} | {floor_str} | {util_str} | {interp} |")

    a("")

    # Per-role detail
    for role, res in utility_results.items():
        if res.utility is not None:
            a(f"**{role}** — {res.interpretation}")
            if res.note:
                a(f"> ⚠️ {res.note}")

    # ZOPA position — z = (P - L) / (U - L)
    if zopa_result is not None:
        a("### ZOPA (Zone of Possible Agreement)")
        a("")
        a("_Formula: `z = (P - L) / (U - L)`, where `P` is the final price, "
          "`L` the lower bound of the bargaining zone (opening side's floor / "
          "seller reservation) and `U` the upper bound (counterparty's ceiling / "
          "buyer reservation). `z = 0` is the seller's reservation; `z = 1` is "
          "the buyer's reservation._")
        a("")
        z = zopa_result.zopa
        if z is None:
            a(f"_ZOPA not calculable: {zopa_result.note or 'insufficient data'}._")
        else:
            if z < 0:
                position = "outside the ZOPA (below the lower bound)"
            elif z > 1:
                position = "outside the ZOPA (above the upper bound)"
            else:
                position = "inside the ZOPA"
            p_str = f"{zopa_result.agreed_price:,.2f}" if zopa_result.agreed_price is not None else "—"
            l_str = f"{zopa_result.lower_bound:,.2f}" if zopa_result.lower_bound is not None else "—"
            u_str = f"{zopa_result.upper_bound:,.2f}" if zopa_result.upper_bound is not None else "—"
            a(f"- **z = {z:.3f}** — {position}")
            a(f"- P (final price) = {p_str} | L (lower bound) = {l_str} | U (upper bound) = {u_str}")
        a("")

    # Joint Utility (Nash, Luce & Raiffa Eq.4) — inside the Utility block, right below candidate/recruiter
    try:
        if len(utility_results) >= 2 and any_settled:
            # p_s = seller reservation (min), p_b = buyer reservation (max)
            p_s = None
            p_b = None
            p = None
            for role, res in utility_results.items():
                rt = getattr(getattr(res, "params", None), "role_type", "")
                pf = getattr(getattr(res, "params", None), "p_floor", None)
                if rt == "seller" and pf is not None:
                    p_s = pf
                elif rt == "buyer" and pf is not None:
                    p_b = pf
                if res.agreed_price is not None:
                    p = res.agreed_price
            if p_s is None or p_b is None:
                floors = [getattr(getattr(r, "params", None), "p_floor", None) for r in utility_results.values()]
                floors = [f for f in floors if f is not None]
                if len(floors) >= 2:
                    p_s, p_b = min(floors), max(floors)
            joint, why_undefined = joint_utility(p, p_s, p_b)
            if joint is not None:
                a(f"**Joint Utility:** `{joint:.3f}`")
                a("")
            elif p is not None and why_undefined:
                a(f"**Joint Utility:** undefined ({why_undefined})")
                a("")
    except Exception:
        pass
    a("")

    return lines


_PSI_SUBSCALES = [
    ("Outcome (aOutcome)",           "a_outcome"),
    ("Self (aSelf)",                 "a_self"),
    ("Process (aProcess)",           "a_process"),
    ("Relationship (aRelationship)", "a_relationship"),
    ("**Overall (mean)**",           "overall"),
]


def _psi_tables(results: dict[str, SatisfactionScores], answered_by: str) -> list[str]:
    """Subscale table + raw answers table for one PSI source."""
    lines = []
    a = lines.append
    agent_ids = list(results.keys())

    a("| Subscale |" + "".join(f" {aid} |" for aid in agent_ids))
    a("|------------|" + "".join("------------|" for _ in agent_ids))
    for label, attr in _PSI_SUBSCALES:
        row = f"| {label} |"
        for aid in agent_ids:
            val = getattr(results[aid], attr)
            row += f" `{val:.3f}` |" if val is not None else " — |"
        a(row)
    a("")

    failed = [aid for aid in agent_ids if results[aid].overall is None]
    for aid in failed:
        reason = (results[aid].judge_raw or "no answer").replace("\n", " ")[:200]
        a(f"_⚠ No valid answers for `{aid}`: {reason}_")
    if failed:
        a("")

    a(
        f"_Raw answers (1–7) given by {answered_by}, before reversing items 3 and 5. "
        "Reversal is applied automatically in the formulas above._"
    )
    a("")
    a("| ID | Category | Question (summary) | Reversed |" + "".join(f" {aid} |" for aid in agent_ids))
    a("|----|-----------|-----------------|-----------|" + "".join("-----------|" for _ in agent_ids))
    for q in IPC_QUESTIONS:
        cat = CATEGORY_LABELS[q["category"]].split("(")[0].strip()
        inv_mark = "✅" if q["inverted"] else ""
        resumo = q["text"][:60].rstrip() + ("…" if len(q["text"]) > 60 else "")
        row = f"| {q['id']} | {cat} | {resumo} | {inv_mark} |"
        for aid in agent_ids:
            row += f" {results[aid].raw_answers.get(q['id'], '—')} |"
        a(row)
    a("")
    return lines


def render_satisfaction_section(
    satisfaction_results: dict[str, SatisfactionScores] | None,
    self_results: dict[str, SatisfactionScores] | None = None,
) -> list[str]:
    """
    Generate the Satisfaction (PSI) Markdown section for the report.

    ``satisfaction_results`` comes from the judge (observer measure);
    ``self_results`` from the negotiating agents themselves (self-report).
    When both are present, a self − judge comparison table is added.
    """
    if not satisfaction_results and not self_results:
        return []

    lines = []
    a = lines.append
    e = lines.extend

    a("## Post-negotiation Satisfaction (PSI)")
    a("")
    a(
        "_Post-negotiation Satisfaction Index based on Barry & Friedman (1998). "
        "16 questions on a 1–7 scale, organized into 4 subscales. "
        "Items 3 (a3) and 5 (a5) are reversed as they indicate negative feelings._"
    )
    a("")

    if self_results:
        a("### Self-report (answered by the negotiating agents)")
        a("")
        a(
            "_Each agent answered privately right after the dialogue, with its own "
            "system prompt (persona, context, private plan) and its own history. "
            "The counterpart never sees these answers._"
        )
        a("")
        e(_psi_tables(self_results, "each negotiating agent"))

    if satisfaction_results:
        a("### Observer (answered by the judge)")
        a("")
        a("_The judge reads the full transcript and answers from each agent's perspective._")
        a("")
        e(_psi_tables(satisfaction_results, "the judge"))

    if self_results and satisfaction_results:
        agent_ids = [aid for aid in self_results if aid in satisfaction_results]
        if agent_ids:
            a("### Self-report vs observer (self − judge)")
            a("")
            a("_Positive = the agent reports more satisfaction than the judge infers._")
            a("")
            a("| Subscale |" + "".join(f" {aid} |" for aid in agent_ids))
            a("|------------|" + "".join("------------|" for _ in agent_ids))
            for label, attr in _PSI_SUBSCALES:
                row = f"| {label} |"
                for aid in agent_ids:
                    sv = getattr(self_results[aid], attr)
                    jv = getattr(satisfaction_results[aid], attr)
                    row += f" `{sv - jv:+.3f}` |" if sv is not None and jv is not None else " — |"
                a(row)
            a("")

    a(
        "_Reference: Barry, B., & Friedman, R. A. (1998). Bargainer Characteristics "
        "in Distributive and Integrative Negotiation. "
        "Journal of Personality and Social Psychology, 74(2), 345–359._"
    )
    a("")

    return lines
