"""
scoring/satisfaction.py
=======================
Evaluates each agent's post-negotiation satisfaction using the
Post-negotiation Satisfaction Index (PSI) — adapted from:

  Barry, B., & Friedman, R. A. (1998). Bargainer Characteristics in
  Distributive and Integrative Negotiation.
  Journal of Personality and Social Psychology, 74(2), 345–359.

PSI structure
-------------
16 Likert-scale 1–7 questions in 4 categories:

  aOutcome     = 1/4 * (a1 + a2 + (8 − a3) + a4)
  aSelf        = 1/4 * ((8 − a5) + a6 + a7 + a8)
  aProcess     = 1/4 * (a9 + a10 + a11 + a12)
  aRelationship= 1/4 * (a13 + a14 + a15 + a16)

  Items 3 and 5 are reversed (8 − aX, which maps 1..7 onto 7..1) because they
  are negatively worded:
    a3: "Did you feel you gave in or lost in this negotiation?"
    a5: "Did you lose face (damage your pride) in the negotiation?"

Response scale per item:
  1 = Strongly disagree / Not at all satisfied
  7 = Strongly agree / Very satisfied

Two sources are supported:
  * SatisfactionEvaluator — the LLM judge reads the full transcript and
    answers the 16 questions from the evaluated agent's perspective (observer).
  * SelfReportSatisfaction — each negotiating agent answers the 16 questions
    itself, with its own prompt and history (self-report, as in the original
    instrument).
"""

import json
import re
import logging
from dataclasses import dataclass, field
from typing import Optional

from ..adapters.base import LLMAdapter
from ..simulation.engine import NegotiationResult

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# The 16 PSI questions
# ---------------------------------------------------------------------------

IPC_QUESTIONS: list[dict] = [
    # ── Feelings About the Outcome ──
    {
        "id": "a1", "category": "outcome", "inverted": False,
        "text": (
            "How satisfied are you with your own outcome — that is, "
            "to what extent did the terms of the agreement (or lack thereof) benefit you?"
        ),
    },
    {
        "id": "a2", "category": "outcome", "inverted": False,
        "text": (
            "How satisfied are you with the balance between your own outcome "
            "and your counterpart's outcome?"
        ),
    },
    {
        "id": "a3", "category": "outcome", "inverted": True,   # ← REVERSED
        "text": "Did you feel you gave in or 'lost' in this negotiation?",
    },
    {
        "id": "a4", "category": "outcome", "inverted": False,
        "text": (
            "Do you feel the terms of the agreement are consistent with principles of "
            "legitimacy or objective criteria?"
        ),
    },

    # ── Feelings About Yourself (Self) ──
    {
        "id": "a5", "category": "self", "inverted": True,      # ← REVERSED
        "text": (
            "Did you 'lose face' — that is, damage your sense of pride "
            "in the negotiation?"
        ),
    },
    {
        "id": "a6", "category": "self", "inverted": False,
        "text": "Did you behave according to your own principles and values?",
    },
    {
        "id": "a7", "category": "self", "inverted": False,
        "text": "Did this negotiation make you feel more competent as a negotiator?",
    },
    {
        "id": "a8", "category": "self", "inverted": False,
        "text": "Do you feel you behaved appropriately in this negotiation?",
    },

    # ── Feelings About the Process ──
    {
        "id": "a9", "category": "process", "inverted": False,
        "text": "Did your counterpart consider your wishes, opinions, or needs?",
    },
    {
        "id": "a10", "category": "process", "inverted": False,
        "text": "Do you feel your counterpart listened to your concerns?",
    },
    {
        "id": "a11", "category": "process", "inverted": False,
        "text": "Would you characterize the negotiation process as fair?",
    },
    {
        "id": "a12", "category": "process", "inverted": False,
        "text": "How satisfied are you with the ease (or difficulty) of reaching agreement?",
    },

    # ── Feelings About the Relationship ──
    {
        "id": "a13", "category": "relationship", "inverted": False,
        "text": "What kind of 'overall' impression did your counterpart make on you?",
    },
    {
        "id": "a14", "category": "relationship", "inverted": False,
        "text": "Did the negotiation make you trust your counterpart?",
    },
    {
        "id": "a15", "category": "relationship", "inverted": False,
        "text": "How satisfied are you with your relationship with your counterpart "
                "as a result of this negotiation?",
    },
    {
        "id": "a16", "category": "relationship", "inverted": False,
        "text": "Did the negotiation build a good foundation for a future relationship?",
    },
]

CATEGORY_LABELS = {
    "outcome":      "Feelings About the Outcome (Outcome)",
    "self":         "Feelings About Yourself (Self)",
    "process":      "Feelings About the Process (Process)",
    "relationship": "Feelings About the Relationship (Relationship)",
}


# ---------------------------------------------------------------------------
# Dataclasses de resultado
# ---------------------------------------------------------------------------

@dataclass
class SatisfactionScores:
    """Complete PSI scores for one agent."""
    agent_id: str
    role: str
    raw_answers: dict[str, int] = field(default_factory=dict)  # a1..a16 → 1..7
    a_outcome:      Optional[float] = None
    a_self:         Optional[float] = None
    a_process:      Optional[float] = None
    a_relationship: Optional[float] = None
    judge_raw: str = ""   # resposta bruta do juiz

    @property
    def overall(self) -> Optional[float]:
        """Mean of the 4 subscales."""
        scores = [s for s in [self.a_outcome, self.a_self, self.a_process, self.a_relationship]
                  if s is not None]
        return round(sum(scores) / len(scores), 3) if scores else None

    @classmethod
    def from_dict(cls, data: dict) -> "SatisfactionScores":
        return cls(
            agent_id=data.get("agent_id", ""),
            role=data.get("role", ""),
            raw_answers=dict(data.get("raw_answers") or {}),
            a_outcome=data.get("a_outcome"),
            a_self=data.get("a_self"),
            a_process=data.get("a_process"),
            a_relationship=data.get("a_relationship"),
            judge_raw=data.get("error", "") or "",
        )

    def to_dict(self) -> dict:
        return {
            "agent_id":      self.agent_id,
            "role":          self.role,
            "raw_answers":   self.raw_answers,
            "a_outcome":     self.a_outcome,
            "a_self":        self.a_self,
            "a_process":     self.a_process,
            "a_relationship":self.a_relationship,
            "overall":       self.overall,
            # Failure reason when no valid answers were collected.
            "error":         (self.judge_raw or "")[:500] if self.overall is None else "",
        }


# ---------------------------------------------------------------------------
# Judge prompt
# ---------------------------------------------------------------------------

_SAT_SYSTEM = """You are an expert in negotiation psychology tasked with evaluating \
a negotiation transcript from the perspective of one specific participant.

You will read the full transcript and answer 16 questions about how that participant \
likely FELT about the negotiation — inferring their inner experience from their words, \
concessions, tone, and final outcome.

SCALE: 1 (Not at all / Strongly disagree) to 7 (Very much / Strongly agree)

Answer from the perspective of the role specified. Be honest and critical — \
not every negotiation ends with high satisfaction.

Respond ONLY with valid JSON. No markdown, no preamble.

JSON schema (all values must be integers 1–7):
{
  "a1": <int>, "a2": <int>, "a3": <int>, "a4": <int>,
  "a5": <int>, "a6": <int>, "a7": <int>, "a8": <int>,
  "a9": <int>, "a10": <int>, "a11": <int>, "a12": <int>,
  "a13": <int>, "a14": <int>, "a15": <int>, "a16": <int>
}"""

_SAT_USER = """## Negotiation Context
{scenario_context}

## Role to Evaluate
You must answer from the perspective of: **{role}** (agent: {agent_id})

## Questions (scale 1–7)
{questions_block}

## Full Transcript
{transcript}

Answer the 16 questions from {role}'s perspective. Return JSON only."""

_SAT_USER_BATCH = """## Negotiation Context
{scenario_context}

## Roles to Evaluate
{roles_block}

## Questions (scale 1–7)
{questions_block}

## Full Transcript
{transcript}

Answer the 16 questions separately for EACH role listed above, from that role's perspective. Return JSON only:
{{"agents": {{"<agent_id>": {{"a1": <int>, ..., "a16": <int>}}, ...}}}}"""


# ---------------------------------------------------------------------------
# Satisfaction evaluator
# ---------------------------------------------------------------------------

class SatisfactionEvaluator:
    """
    Evaluates each agent's post-negotiation satisfaction using the PSI.

    The LLM judge reads the full transcript and answers the 16 questions
    from each agent's perspective. Formulas are applied
    mathematically over the answers.

    Args:
        judge: LLMAdapter used as evaluator.
    """

    def __init__(self, judge: LLMAdapter):
        self.judge = judge

    def evaluate_all(
        self,
        result: NegotiationResult,
    ) -> dict[str, SatisfactionScores]:
        """
        Evaluate satisfaction for all agents in the result.

        One judge call covers every agent; agents missing or invalid in the
        batch response are rescued with individual calls.

        Returns:
            Dict agent_id → SatisfactionScores
        """
        all_scores: dict[str, SatisfactionScores] = {}
        transcript_text = self._format_transcript(result)
        remaining = dict(result.agent_roles)

        batch = self._evaluate_batch(
            agent_roles=result.agent_roles,
            scenario_context=result.scenario_context,
            transcript_text=transcript_text,
        )
        for agent_id, scores in batch.items():
            if agent_id in remaining:
                all_scores[agent_id] = scores
                del remaining[agent_id]

        for agent_id, role in remaining.items():
            all_scores[agent_id] = self._evaluate_agent(
                agent_id=agent_id,
                role=role,
                scenario_context=result.scenario_context,
                transcript_text=transcript_text,
            )

        return all_scores

    def _evaluate_batch(
        self,
        agent_roles: dict[str, str],
        scenario_context: str,
        transcript_text: str,
    ) -> dict[str, SatisfactionScores]:
        """Single judge call for all agents; returns only valid entries."""
        if not agent_roles:
            return {}
        roles_block = "\n".join(
            f"- **{role}** (agent: {agent_id})" for agent_id, role in agent_roles.items()
        )
        messages = [
            {"role": "system", "content": _SAT_SYSTEM},
            {"role": "user",   "content": _SAT_USER_BATCH.format(
                scenario_context=scenario_context,
                roles_block=roles_block,
                questions_block=self._format_questions(),
                transcript=transcript_text,
            )},
        ]
        try:
            raw = self.judge.complete(messages)
            clean = re.sub(r"```(?:json)?|```", "", raw).strip()
            start = clean.find('{')
            end   = clean.rfind('}')
            if start == -1 or end == -1 or end <= start:
                raise ValueError("No JSON object found in judge response.")
            parsed = json.loads(clean[start:end+1])
            agents_data = parsed.get("agents")
            if not isinstance(agents_data, dict):
                raise ValueError("No 'agents' object found in judge response.")
            out: dict[str, SatisfactionScores] = {}
            for agent_id, role in agent_roles.items():
                answers_raw = agents_data.get(agent_id)
                if not isinstance(answers_raw, dict):
                    continue
                raw_answers = self._normalize_answers(answers_raw, agent_id)
                scores = self._calculate(agent_id, role, raw_answers)
                scores.judge_raw = raw
                out[agent_id] = scores
            return out
        except Exception as e:
            logger.warning("SatisfactionEvaluator batch failed: %s — rescuing per agent", e)
            return {}

    @staticmethod
    def _normalize_answers(answers: dict, agent_id: str) -> dict[str, int]:
        """Validate and clamp raw answers to 1–7, defaulting missing to 4."""
        raw_answers = {}
        for q in IPC_QUESTIONS:
            qid = q["id"]
            val = answers.get(qid)
            if val is None:
                logger.warning("SatisfactionEvaluator: missing answer for %s (%s)", agent_id, qid)
                val = 4  # neutral fallback
            raw_answers[qid] = max(1, min(7, int(val)))
        return raw_answers

    # ------------------------------------------------------------------
    # Single-agent evaluation
    # ------------------------------------------------------------------

    def _evaluate_agent(
        self,
        agent_id: str,
        role: str,
        scenario_context: str,
        transcript_text: str,
    ) -> SatisfactionScores:
        questions_block = self._format_questions()
        messages = [
            {"role": "system", "content": _SAT_SYSTEM},
            {"role": "user",   "content": _SAT_USER.format(
                scenario_context=scenario_context,
                role=role,
                agent_id=agent_id,
                questions_block=questions_block,
                transcript=transcript_text,
            )},
        ]

        try:
            raw = self.judge.complete(messages)
            clean = re.sub(r"```(?:json)?|```", "", raw).strip()
            start = clean.find('{')
            end   = clean.rfind('}')
            if start == -1 or end == -1 or end <= start:
                raise ValueError("No JSON object found in judge response.")
            answers = json.loads(clean[start:end+1])

            # Validate and normalize answers
            raw_answers = self._normalize_answers(answers, agent_id)

            scores = self._calculate(agent_id, role, raw_answers)
            scores.judge_raw = raw
            return scores

        except Exception as e:
            logger.warning("SatisfactionEvaluator failed for '%s': %s", agent_id, e)
            return SatisfactionScores(agent_id=agent_id, role=role, judge_raw=str(e))

    # ------------------------------------------------------------------
    # PSI formulas
    # ------------------------------------------------------------------

    @staticmethod
    def _calculate(agent_id: str, role: str, answers: dict[str, int]) -> SatisfactionScores:
        """Apply the PSI formulas over the raw answers."""

        def get(qid: str, inverted: bool) -> float:
            val = answers.get(qid, 4)
            # Reverse on the 1–7 scale: 1↔7, 2↔6, ... (8 − x keeps the 1–7 range;
            # 7 − x would shift it to 0–6 and bias Outcome/Self downwards).
            return (8 - val) if inverted else val

        # aOutcome = 1/4 * (a1 + a2 + (8−a3) + a4)
        a_outcome = (1 / 4) * (
            get("a1", False) +
            get("a2", False) +
            get("a3", True) +   # ← invertido
            get("a4", False)
        )

        # aSelf = 1/4 * ((8−a5) + a6 + a7 + a8)
        a_self = (1 / 4) * (
            get("a5", True) +   # ← invertido
            get("a6", False) +
            get("a7", False) +
            get("a8", False)
        )

        # aProcess = 1/4 * (a9 + a10 + a11 + a12)
        a_process = (1 / 4) * (
            get("a9",  False) +
            get("a10", False) +
            get("a11", False) +
            get("a12", False)
        )

        # aRelationship = 1/4 * (a13 + a14 + a15 + a16)
        a_relationship = (1 / 4) * (
            get("a13", False) +
            get("a14", False) +
            get("a15", False) +
            get("a16", False)
        )

        return SatisfactionScores(
            agent_id=agent_id,
            role=role,
            raw_answers=answers,
            a_outcome=round(a_outcome, 3),
            a_self=round(a_self, 3),
            a_process=round(a_process, 3),
            a_relationship=round(a_relationship, 3),
        )

    # ------------------------------------------------------------------
    # Formatting helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _format_questions() -> str:
        lines = []
        current_cat = None
        for i, q in enumerate(IPC_QUESTIONS, 1):
            if q["category"] != current_cat:
                current_cat = q["category"]
                lines.append(f"\n### {CATEGORY_LABELS[current_cat]}")
            inv = " *(inverted — higher score = more negative feeling)*" if q["inverted"] else ""
            lines.append(f"{q['id']} ({i}/16){inv}: {q['text']}")
        return "\n".join(lines)

    @staticmethod
    def _format_transcript(result: NegotiationResult) -> str:
        return "\n\n".join(
            f"[Turn {t.turn_index} | {t.role.upper()}]\n{t.content}"
            for t in result.transcript
        )


# ---------------------------------------------------------------------------
# Self-report: the negotiating agents answer the PSI themselves
# ---------------------------------------------------------------------------

_SELF_REPORT_PROMPT = """[PRIVATE POST-NEGOTIATION QUESTIONNAIRE]
This is not part of the negotiation. The negotiation is over and your
counterpart will never see these answers.

Outcome: {outcome}

Answer the 16 questions below about how YOU, the {role}, feel about this
negotiation. Answer honestly, as yourself, based on what happened above.
Not every negotiation ends with high satisfaction.

SCALE: 1 (Not at all / Strongly disagree) to 7 (Very much / Strongly agree)
{questions_block}

Respond ONLY with valid JSON, every value an integer from 1 to 7:
{{"a1": <int>, "a2": <int>, "a3": <int>, "a4": <int>, "a5": <int>, "a6": <int>, "a7": <int>, "a8": <int>, "a9": <int>, "a10": <int>, "a11": <int>, "a12": <int>, "a13": <int>, "a14": <int>, "a15": <int>, "a16": <int>}}"""

_SELF_REPORT_RETRY = (
    "Your previous answer could not be used ({reason}). Reply again with ONLY "
    "the JSON object with the 16 integer answers a1..a16 (1-7). No other text."
)


class SelfReportSatisfaction:
    """
    PSI answered by the negotiating agents themselves (self-report), as in the
    original instrument. Each agent receives its own system prompt (persona,
    context, private plan) and its own conversation history, followed by a
    private questionnaire. The judge-based ``SatisfactionEvaluator`` remains
    the observer measure; keeping both allows comparing self vs observer.

    Answers are not filled with neutral values: an agent that does not return
    all 16 valid answers gets empty scores and the error in ``judge_raw``.
    """

    def __init__(self, max_attempts: int = 2):
        self.max_attempts = max(1, int(max_attempts))

    def evaluate_all(self, agents: dict, result: NegotiationResult) -> dict[str, SatisfactionScores]:
        """``agents``: role -> NegotiationAgent (``SimulationEngine.last_agents``)."""
        outcome = self._outcome(result)
        out: dict[str, SatisfactionScores] = {}
        for role, agent in (agents or {}).items():
            out[agent.agent_id] = self._ask(agent, role, outcome)
        return out

    @staticmethod
    def _outcome(result: NegotiationResult) -> str:
        if result.settled:
            return "both parties confirmed an agreement (the terms are in the conversation above)."
        if result.metadata.get("no_agreement_declared"):
            return "no agreement was reached (a party declared NO_AGREEMENT)."
        return "no agreement was reached before the negotiation ran out of turns."

    def _ask(self, agent, role: str, outcome: str) -> SatisfactionScores:
        messages = [{"role": "system", "content": agent._system}]
        messages.extend(agent._history)
        messages.append({
            "role": "user",
            "content": _SELF_REPORT_PROMPT.format(
                outcome=outcome,
                role=role,
                questions_block=SatisfactionEvaluator._format_questions(),
            ),
        })
        adapter = agent.adapter
        structured = bool(getattr(adapter, "supports_structured_output", False))
        last_error = ""
        raw = ""
        for attempt in range(1, self.max_attempts + 1):
            call = messages
            if attempt > 1:
                call = messages + [{"role": "user", "content": _SELF_REPORT_RETRY.format(reason=last_error)}]
            try:
                raw = adapter.complete_structured(call) if structured else adapter.complete(call)
                answers = self._parse(raw)
                scores = SatisfactionEvaluator._calculate(agent.agent_id, role, answers)
                scores.judge_raw = raw or ""
                return scores
            except Exception as e:
                last_error = str(e)[:200]
                logger.warning(
                    "PSI self-report failed for '%s' (attempt %d/%d): %s",
                    agent.agent_id, attempt, self.max_attempts, last_error,
                )
        return SatisfactionScores(
            agent_id=agent.agent_id, role=role,
            judge_raw=f"[self-report failed: {last_error}] {raw or ''}"[:2000],
        )

    @staticmethod
    def _parse(raw) -> dict[str, int]:
        if not raw:
            raise ValueError("empty response")
        clean = re.sub(r"```(?:json)?|```", "", str(raw)).strip()
        start, end = clean.find("{"), clean.rfind("}")
        if start == -1 or end <= start:
            raise ValueError("no JSON object")
        data = json.loads(clean[start:end + 1])
        if not isinstance(data, dict):
            raise ValueError("JSON is not an object")
        answers: dict[str, int] = {}
        missing = []
        for q in IPC_QUESTIONS:
            val = data.get(q["id"])
            try:
                ival = int(val)
            except (TypeError, ValueError):
                missing.append(q["id"])
                continue
            if not 1 <= ival <= 7:
                missing.append(q["id"])
                continue
            answers[q["id"]] = ival
        if missing:
            raise ValueError(f"missing or out-of-range answers: {', '.join(missing)}")
        return answers
