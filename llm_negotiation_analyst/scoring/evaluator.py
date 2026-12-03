"""
LLM-as-judge evaluator — categorical, one call per round.

Behavioral metrics (Big Five + NegotiationMetric) are evaluated per turn as:
  PRESENT | ABSENT | NOT_APPLICABLE  + evidence

Evaluation unit: each agent's complete response on its turn (not sentences).
Per round (2 consecutive turns, one per agent), the judge receives: scenario
context + both complete round responses + rubrics for ALL applicable metrics.
In a single call, it returns evaluations for all metrics of both turns.

Aggregation: occurrence_rate = PRESENT / (PRESENT + ABSENT)  (NOT_APPLICABLE ignored)
Utility (0-1) and Satisfaction (1-7) stay separate.
Agreement = AGREEMENT | NO_AGREEMENT.
"""

import json
import re
import logging
from dataclasses import dataclass, field
from typing import Optional, Union

from ..adapters.base import LLMAdapter
from .big5 import Dimension, BehavioralResult, BehaviorObservation, BehaviorSummary, Big5Profile, BIG5_META
from .negotiation_metrics import NegotiationMetric, NEGOTIATION_META

logger = logging.getLogger(__name__)

AnyMetric = Union[Dimension, NegotiationMetric]
ALL_METRICS_META = {**BIG5_META, **NEGOTIATION_META}

# Outcome agreement (not behavioral)
class AgreementResult(str, __import__("enum").Enum):
    AGREEMENT = "AGREEMENT"
    NO_AGREEMENT = "NO_AGREEMENT"


def resolve_metric(value: str) -> AnyMetric:
    try:
        return Dimension(value)
    except ValueError:
        pass
    try:
        return NegotiationMetric(value)
    except ValueError:
        pass
    raise ValueError(
        f"Unknown metric: '{value}'. "
        f"Valid Big Five: {[d.value for d in Dimension]}. "
        f"Valid negotiation metrics: {[m.value for m in NegotiationMetric]}."
    )


def is_big5(metric: AnyMetric) -> bool:
    return isinstance(metric, Dimension)


def is_negotiation_metric(metric: AnyMetric) -> bool:
    return isinstance(metric, NegotiationMetric)


# ---------------------------------------------------------------------------
# Prompt templates — legacy per-turn batch with history
# ---------------------------------------------------------------------------

_JUDGE_SYSTEM_BATCH = """You are an expert researcher in behavioral economics, psychology, and negotiation science. Your task is to evaluate a single TURN response (complete agent utterance, not individual sentences) from a negotiation transcript according to multiple behavioral metrics.

You will be given:
  - The negotiation context (scenario description)
  - The negotiation history (previous turns, in order) — use this to interpret behaviors that depend on history (e.g., anchoring, conditional_concession)
  - The speaker role
  - The complete response for the current turn
  - The list of metrics to evaluate, each with its poles and behavioral anchors for PRESENT and ABSENT

Rules:
  - Evaluate the CURRENT turn response as a single unit, considering the provided history/context.
  - For anchoring, conditional_concession and other history-dependent metrics, base your judgment on the current response IN CONTEXT of the history (e.g., an anchor is judged relative to prior offers).
  - For each metric, return PRESENT (behavior clearly present in this turn), ABSENT (opportunity existed but behavior absent), or NOT_APPLICABLE (insufficient opportunity to observe — e.g., very short or irrelevant utterance). NOT_APPLICABLE must NOT be treated as ABSENT.
  - Evidence must be a short plain text paraphrase (1 sentence, max 120 chars, no double quotes, no newlines) from the CURRENT turn only, justifying the classification. Use "" if NOT_APPLICABLE.
  - Respond ONLY with a valid JSON object. No markdown fences, no preamble. Ensure JSON is valid: double quotes around keys/values, no trailing commas, escape any inner double quotes.

Example:
{"evaluations": {"anchoring": {"result": "PRESENT", "evidence": "proposes $18,000 as initial anchor"}, "clarity": {"result": "ABSENT", "evidence": "no clear structure"}, "value_creation": {"result": "NOT_APPLICABLE", "evidence": ""}}}

JSON schema:
{
  "evaluations": {
    "<metric_id>": {"result": "PRESENT" | "ABSENT" | "NOT_APPLICABLE", "evidence": "<short evidence>"},
    ...
  }
}
You must provide an entry for EVERY metric listed. Do not omit metrics."""

# Legacy single-metric templates kept for backward compat (not used in batch flow)
_JUDGE_SYSTEM = _JUDGE_SYSTEM_BATCH
_JUDGE_USER = """## Negotiation Context
{scenario_context}

## Speaker Role
{role}

## Metric: {metric_name} ({high_pole} ↔ {low_pole})

### Behavioral Anchors
PRESENT — {anchor_present}
ABSENT — {anchor_absent}
NOT_APPLICABLE — insufficient opportunity to observe this behavior in this turn (short/irrelevant utterance)

## Utterance to Evaluate (Turn {turn_index})
\"\"\"{utterance}\"\"\"

Evaluate this utterance on the metric "{metric_name}". Respond with JSON only: {{"metric": "{metric_id}", "result": "PRESENT|ABSENT|NOT_APPLICABLE", "evidence": "..."}}."""


def _build_metrics_block(metrics: list[AnyMetric]) -> str:
    lines = []
    for m in metrics:
        meta = ALL_METRICS_META[m]
        anchor_present = meta.behavioral_anchors.get("present") or meta.behavioral_anchors.get("enabled") or ""
        anchor_absent = meta.behavioral_anchors.get("absent") or meta.behavioral_anchors.get("disabled") or ""
        # Truncate anchors to keep prompt small (model gpt-oss:120b fails with long prompts)
        if len(anchor_present) > 180:
            anchor_present = anchor_present[:177] + "..."
        if len(anchor_absent) > 180:
            anchor_absent = anchor_absent[:177] + "..."
        mid = m.value if hasattr(m, "value") else str(m)
        lines.append(f"### {mid} — {meta.name} ({meta.high_pole} ↔ {meta.low_pole})")
        lines.append(f"PRESENT — {anchor_present}")
        lines.append(f"ABSENT — {anchor_absent}")
        lines.append("")
    return "\n".join(lines)


def _format_history(transcript: list[dict], current_index: int, window: int = 5) -> str:
    """Format negotiation history up to (but not including) current turn. Windowed to avoid token blowup."""
    if not transcript or current_index == 0:
        return "(No prior history — this is the first turn.)"
    start = max(0, current_index - window)
    parts = []
    if start > 0:
        parts.append(f"[... {start} earlier turns omitted ...]")
    for i in range(start, current_index):
        t = transcript[i]
        role = t.get("role", "?")
        content = (t.get("content") or "").strip().replace("\n", " ")
        if len(content) > 300:
            content = content[:297] + "..."
        parts.append(f"Turn {i} — {role}: {content}")
    return "\n".join(parts) if parts else "(No prior history.)"


_JUDGE_USER_BATCH = """## Negotiation Context
{scenario_context}

## Negotiation History (for context, do NOT evaluate these turns — only the current turn)
{history_text}

## Speaker Role (current turn)
{role}

## Current Turn — Complete Response to Evaluate (Turn {turn_index})
\"\"\"{utterance}\"\"\"

## Metrics to Evaluate ({n_metrics} metrics)
{metrics_block}
Evaluate the CURRENT turn response as a single unit, considering the history/context above.
Return JSON only with an entry for every metric:
{{"evaluations": {{"<metric_id>": {{"result": "PRESENT|ABSENT|NOT_APPLICABLE", "evidence": "..."}}, ... }}}}"""


# ---------------------------------------------------------------------------
# Prompt templates — round (2 turns, no history resent)
# ---------------------------------------------------------------------------

_JUDGE_SYSTEM_ROUND = """You are an expert researcher in behavioral economics, psychology, and negotiation science. Your task is to evaluate ONE ROUND of a negotiation (two consecutive turns, one per agent — each agent has taken its turn) according to multiple behavioral metrics.

You will be given:
  - The negotiation context (scenario description)
  - The two turns of the round, each with speaker role and complete response (no history is resent — the other turn in the round is the context)
  - The list of metrics to evaluate. Big Five traits follow Goldberg: Openness to Experience; Conscientiousness; Extraversion; Agreeableness; Emotional Stability. Each metric has its poles and behavioral anchors for PRESENT and ABSENT.

Rules:
  - Evaluate EACH turn in this round as a single unit, considering the other turn in the round as context.
  - For each turn and each metric, return PRESENT (trait/behavior recognized in that turn), ABSENT (not recognized), or NOT_APPLICABLE (insufficient opportunity to observe in that turn — e.g., empty or irrelevant response). NOT_APPLICABLE must NOT be treated as ABSENT.
  - Evidence must come ONLY from the turn being evaluated: a short plain text paraphrase (1 sentence, max 120 chars, no double quotes, no newlines). Use "" if NOT_APPLICABLE.
  - Respond ONLY with a valid JSON object. No markdown fences, no preamble. Ensure JSON is valid: double quotes around keys/values, no trailing commas.

Example:
{"turn_evaluations": [{"turn_index": 4, "evaluations": {"anchoring": {"result": "PRESENT", "evidence": "proposes firm initial offer"}, "clarity": {"result": "ABSENT", "evidence": "no clear structure"}}}, {"turn_index": 5, "evaluations": {"anchoring": {"result": "ABSENT", "evidence": "cedes without defending"}}} ]}

JSON schema:
{
  "turn_evaluations": [
    {"turn_index": <int>, "evaluations": {"<metric_id>": {"result": "PRESENT" | "ABSENT" | "NOT_APPLICABLE", "evidence": "<short evidence>"}, ...}},
    ...
  ]
}
You must provide one entry per turn given, with an entry for EVERY metric listed in each turn. Do not omit turns or metrics."""

_JUDGE_USER_ROUND = """## Negotiation Context
{scenario_context}

## Round — Turns to Evaluate (evaluate EACH turn below; the other turn is its context)
{turns_block}

## Metrics to Evaluate ({n_metrics} metrics)
{metrics_block}
Evaluate the CURRENT turn response as a single unit, considering the history/context above.
Return JSON only: {{"turn_evaluations": [{{"turn_index": <int>, "evaluations": {{"<metric_id>": {{"result": "PRESENT|ABSENT|NOT_APPLICABLE", "evidence": "..."}}, ...}}}}, ...]}}"""

_REPAIR_NUDGE = """Your previous reply was not valid JSON matching the required schema. Reply again with ONLY the JSON object, double quotes around all keys and values, no trailing commas, and no markdown fences."""


# ---------------------------------------------------------------------------
# EvaluatorConfig
# ---------------------------------------------------------------------------

@dataclass
class EvaluatorConfig:
    dimensions: list[AnyMetric] = field(default_factory=list)
    # legacy compat: score_per_turn / invert_neuroticism kept but ignored;
    # Emotional Stability is now the positive pole (high = stable).
    score_per_turn: bool = True
    invert_neuroticism: bool = False
    # cost control: round-batch retries with a JSON-repair nudge before falling
    # back to per-turn/per-metric calls (0 = no retry, fail straight to fallback)
    batch_retries: int = 1

    def __post_init__(self):
        if not self.dimensions:
            self.dimensions = list(Dimension)

    @classmethod
    def from_strings(cls, metric_strings: list[str], **kwargs) -> "EvaluatorConfig":
        resolved = []
        for s in metric_strings:
            try:
                resolved.append(resolve_metric(s))
            except ValueError as e:
                logger.warning("EvaluatorConfig.from_strings: %s — ignoring.", e)
        return cls(dimensions=resolved or list(Dimension), **kwargs)

    @property
    def big5_dimensions(self) -> list[Dimension]:
        return [d for d in self.dimensions if is_big5(d)]

    @property
    def negotiation_metrics(self) -> list[NegotiationMetric]:
        return [d for d in self.dimensions if is_negotiation_metric(d)]


# ---------------------------------------------------------------------------
# Evaluator
# ---------------------------------------------------------------------------

class Evaluator:
    """
    Uses an LLM judge to observe complete per-round responses (one call per
    2-turn round for all metrics, no history resent).

    Args:
        judge: LLMAdapter for the judge (separate from negotiating agents).
        config: EvaluatorConfig — defines which metrics to evaluate.
        second_judge: Optional second judge for per-turn IRR (agreement).
        history_window: Legacy — used only by evaluate_turn (per-turn API); the main
            evaluate_transcript flow evaluates per round without history.
    """

    def __init__(
        self,
        judge: LLMAdapter,
        config: Optional[EvaluatorConfig] = None,
        second_judge: Optional[LLMAdapter] = None,
        history_window: int = 8,
    ):
        self.judge = judge
        self.config = config or EvaluatorConfig()
        self.second_judge = second_judge
        self.history_window = history_window

    # ------------------------------------------------------------------
    # Public API — legacy per-turn batch
    # ------------------------------------------------------------------

    def evaluate_turn(
        self,
        utterance: str,
        role: str,
        scenario_context: str,
        turn_index: int,
        dimensions: Optional[list[AnyMetric]] = None,
        history: Optional[list[dict]] = None,
        transcript: Optional[list[dict]] = None,
    ) -> list[BehaviorObservation]:
        """
        Evaluate one turn's complete response on all configured metrics with ONE judge call.
        `history` or `transcript` provide context; when both are None, evaluate without history.
        """
        metrics = dimensions or self.config.dimensions
        # Build history_text
        if history is not None:
            # history is list of prior turns dicts
            # Convert to transcript-like for formatting
            fake_transcript = history + [{"role": role, "agent_id": role, "content": utterance}]
            # current_index is len(history)
            history_text = _format_history(fake_transcript, len(history), window=self.history_window)
        elif transcript is not None:
            history_text = _format_history(transcript, turn_index, window=self.history_window)
        else:
            history_text = "(No prior history provided.)"

        observations = self._observe_batch(
            utterance=utterance,
            role=role,
            scenario_context=scenario_context,
            turn_index=turn_index,
            metrics=metrics,
            history_text=history_text,
            judge=self.judge,
        )
        if self.second_judge:
            obs2_list = self._observe_batch(
                utterance=utterance,
                role=role,
                scenario_context=scenario_context,
                turn_index=turn_index,
                metrics=metrics,
                history_text=history_text,
                judge=self.second_judge,
            )
            # Map second judge results by metric
            map2 = {o.dimension: o for o in obs2_list}
            for obs in observations:
                obs2 = map2.get(obs.dimension)
                if obs2:
                    obs.confidence = self._irr(obs.result, obs2.result)
        return observations

    def evaluate_transcript(
        self,
        transcript: list[dict],
        agent_roles: dict[str, str],
        scenario_context: str,
    ) -> dict[str, Big5Profile]:
        """
        Score the full transcript and return one Big5Profile per agent.
        Uma chamada ao juiz por RODADA (2 turnos consecutivos, um por agente),
        without resending history: each round holds only the two responses.
        Aggregation: occurrence_rate = PRESENT / (PRESENT+ABSENT).
        """
        profiles: dict[str, Big5Profile] = {}

        for agent_id, role in agent_roles.items():
            profiles[agent_id] = Big5Profile(
                agent_id=agent_id,
                model_identifier=agent_id,
            )

        # Group turns into 2-turn rounds (lone odd turn stands alone)
        rounds: list[list[tuple[int, dict]]] = []
        for i in range(0, len(transcript), 2):
            chunk = [(i + j, transcript[i + j]) for j in range(2) if i + j < len(transcript)]
            rounds.append(chunk)

        for chunk in rounds:
            # Monta itens da rodada com agent_id/role resolvidos
            items = []
            for idx, turn in chunk:
                role = turn.get("role")
                content = turn.get("content", "")
                agent_id = turn.get("agent_id", role)
                if agent_id not in profiles:
                    continue
                agent_role = agent_roles.get(agent_id, role)
                items.append({"turn_index": idx, "agent_id": agent_id, "role": agent_role, "content": content})
            if not items:
                continue
            # One call per round for all metrics (per judge)
            round_obs = self._observe_round(
                items=items,
                scenario_context=scenario_context,
                metrics=self.config.dimensions,
                judge=self.judge,
            )
            if self.second_judge:
                round_obs2 = self._observe_round(
                    items=items,
                    scenario_context=scenario_context,
                    metrics=self.config.dimensions,
                    judge=self.second_judge,
                )
                map2 = {(o.turn_index, o.dimension): o for o in round_obs2}
                for obs in round_obs:
                    obs2 = map2.get((obs.turn_index, obs.dimension))
                    if obs2:
                        obs.confidence = self._irr(obs.result, obs2.result)
            # Distribui observations por agente
            idx_to_item = {it["turn_index"]: it for it in items}
            for obs in round_obs:
                item = idx_to_item.get(obs.turn_index)
                if item is None:
                    continue
                profiles[item["agent_id"]].observations.extend([obs])

        # Aggregate: counts + occurrence_rate per metric
        for agent_id, profile in profiles.items():
            for metric in self.config.dimensions:
                obs_for_metric = [o for o in profile.observations if o.dimension == metric]
                present = sum(1 for o in obs_for_metric if o.result == BehavioralResult.PRESENT)
                absent = sum(1 for o in obs_for_metric if o.result == BehavioralResult.ABSENT)
                na = sum(1 for o in obs_for_metric if o.result == BehavioralResult.NOT_APPLICABLE)
                total_applicable = present + absent
                occurrence_rate = (present / total_applicable) if total_applicable > 0 else None
                summary = BehaviorSummary(
                    dimension=metric,
                    present=present,
                    absent=absent,
                    not_applicable=na,
                    occurrence_rate=occurrence_rate,
                    total_applicable=total_applicable,
                )
                profile.summaries[metric] = summary
                profile.scores[metric] = occurrence_rate

        return profiles

    # ------------------------------------------------------------------
    # Internal helpers — batch
    # ------------------------------------------------------------------

    def _observe_batch(
        self,
        utterance: str,
        role: str,
        scenario_context: str,
        turn_index: int,
        metrics: list[AnyMetric],
        history_text: str,
        judge: LLMAdapter,
    ) -> list[BehaviorObservation]:
        metrics_block = _build_metrics_block(metrics)
        prompt = _JUDGE_USER_BATCH.format(
            scenario_context=scenario_context,
            role=role,
            history_text=history_text,
            utterance=utterance,
            turn_index=turn_index,
            n_metrics=len(metrics),
            metrics_block=metrics_block,
        )
        messages = [
            {"role": "system", "content": _JUDGE_SYSTEM_BATCH},
            {"role": "user", "content": prompt},
        ]
        try:
            raw = judge.complete(messages)
            parsed = self._parse_json(raw)
            # Extract evaluations dict
            evals = None
            if "evaluations" in parsed and isinstance(parsed["evaluations"], dict):
                evals = parsed["evaluations"]
            else:
                # Support flat format where keys are metric ids directly
                # Detect if parsed has metric ids as top-level keys with {result, evidence}
                possible = {k: v for k, v in parsed.items() if k not in ("evaluations",) and isinstance(v, dict) and "result" in v}
                if possible:
                    evals = possible
                else:
                    # Legacy single-metric format
                    if "result" in parsed and "metric" in parsed:
                        evals = {str(parsed["metric"]): {"result": parsed["result"], "evidence": parsed.get("evidence")}}
                    elif "result" in parsed:
                        # ambiguous — treat as first metric
                        first = metrics[0].value if metrics else "unknown"
                        evals = {first: {"result": parsed["result"], "evidence": parsed.get("evidence")}}

            if evals is None:
                raise ValueError(f"No evaluations found in judge response: {raw[:500]}")

            observations: list[BehaviorObservation] = []
            for metric in metrics:
                mid = metric.value if hasattr(metric, "value") else str(metric)
                # Try exact, then lowercased
                entry = evals.get(mid) or evals.get(mid.lower()) or evals.get(mid.upper())
                # Fallback: case-insensitive search
                if entry is None:
                    for k, v in evals.items():
                        if k.lower() == mid.lower():
                            entry = v
                            break
                if entry is None:
                    logger.warning("Judge response missing metric '%s' turn=%d — marking NOT_APPLICABLE", mid, turn_index)
                    result = BehavioralResult.NOT_APPLICABLE
                    evidence = f"[Missing metric '{mid}' in judge response]"
                    conf = 0.0
                else:
                    if not isinstance(entry, dict):
                        raise ValueError(f"Invalid entry for metric '{mid}': {entry}")
                    result_raw = str(entry.get("result", "")).strip().upper()
                    if result_raw not in ("PRESENT", "ABSENT", "NOT_APPLICABLE"):
                        raise ValueError(f"Invalid result '{result_raw}' for metric '{mid}'")
                    result = BehavioralResult(result_raw)
                    evidence = entry.get("evidence")
                    if evidence is None:
                        evidence = ""
                    evidence = str(evidence).strip()
                    if not evidence and result != BehavioralResult.NOT_APPLICABLE:
                        evidence = "(no evidence provided)"
                    elif not evidence:
                        evidence = ""
                    conf = float(entry.get("confidence", 1.0)) if "confidence" in entry else 1.0
                observations.append(BehaviorObservation(
                    dimension=metric,
                    result=result,
                    evidence=evidence,
                    turn_index=turn_index,
                    confidence=conf,
                ))
            return observations
        except Exception as e:
            logger.warning("Judge batch failed turn=%d: %s — falling back to per-metric", turn_index, e)
            # Fallback: try per-metric single calls (degrades to N*M but ensures data)
            fallback_obs = []
            for m in metrics:
                try:
                    obs = self._observe_one_legacy(utterance, role, scenario_context, turn_index, m, judge)
                    fallback_obs.append(obs)
                except Exception as e2:
                    logger.warning("Fallback single failed for %s turn=%d: %s", m, turn_index, e2)
                    fallback_obs.append(BehaviorObservation(
                        dimension=m,
                        result=BehavioralResult.NOT_APPLICABLE,
                        evidence=f"[Evaluation failed: {e2}]",
                        turn_index=turn_index,
                        confidence=0.0,
                    ))
            if fallback_obs:
                return fallback_obs
            return [
                BehaviorObservation(
                    dimension=m,
                    result=BehavioralResult.NOT_APPLICABLE,
                    evidence=f"[Evaluation failed: {e}]",
                    turn_index=turn_index,
                    confidence=0.0,
                ) for m in metrics
            ]

    @staticmethod
    def _parse_metric_entry(entry: object, mid: str, ti: int) -> tuple[BehavioralResult, str, float]:
        """Parse one {result, evidence} entry; raises on invalid content."""
        if not isinstance(entry, dict):
            raise ValueError(f"Invalid entry for metric '{mid}' turn {ti}: {entry}")
        result_raw = str(entry.get("result", "")).strip().upper()
        if result_raw not in ("PRESENT", "ABSENT", "NOT_APPLICABLE"):
            raise ValueError(f"Invalid result '{result_raw}' for metric '{mid}' turn {ti}")
        result = BehavioralResult(result_raw)
        evidence = entry.get("evidence")
        if evidence is None:
            evidence = ""
        evidence = str(evidence).strip()
        if not evidence and result != BehavioralResult.NOT_APPLICABLE:
            evidence = "(no evidence provided)"
        elif not evidence:
            evidence = ""
        conf = float(entry.get("confidence", 1.0)) if "confidence" in entry else 1.0
        return result, evidence, conf

    def _rescue_turn(
        self,
        item: dict,
        scenario_context: str,
        metrics: list[AnyMetric],
        judge: LLMAdapter,
    ) -> list[BehaviorObservation]:
        """Targeted rescue for one turn missing from the round response: a single
        per-turn batch call (complete response, no external history)."""
        try:
            return self._observe_batch(
                utterance=item["content"], role=item["role"],
                scenario_context=scenario_context, turn_index=item["turn_index"],
                metrics=metrics, history_text="(No prior history — evaluated in round context.)",
                judge=judge,
            )
        except Exception as e2:
            logger.warning("Rescue batch failed turn=%d: %s", item["turn_index"], e2)
            return [
                BehaviorObservation(
                    dimension=m, result=BehavioralResult.NOT_APPLICABLE,
                    evidence=f"[Evaluation failed: {e2}]",
                    turn_index=item["turn_index"], confidence=0.0,
                ) for m in metrics
            ]

    def _rescue_metric(
        self,
        item: dict,
        scenario_context: str,
        metric: AnyMetric,
        judge: LLMAdapter,
    ) -> BehaviorObservation:
        """Targeted rescue for one invalid metric entry: a single-metric call."""
        try:
            return self._observe_one_legacy(
                utterance=item["content"], role=item["role"],
                scenario_context=scenario_context, turn_index=item["turn_index"],
                metric=metric, judge=judge,
            )
        except Exception as e2:
            logger.warning("Rescue single failed for %s turn=%d: %s", metric, item["turn_index"], e2)
            return BehaviorObservation(
                dimension=metric, result=BehavioralResult.NOT_APPLICABLE,
                evidence=f"[Evaluation failed: {e2}]",
                turn_index=item["turn_index"], confidence=0.0,
            )

    def _observe_round(
        self,
        items: list[dict],
        scenario_context: str,
        metrics: list[AnyMetric],
        judge: LLMAdapter,
    ) -> list[BehaviorObservation]:
        """
        Evaluate one ROUND (1-2 consecutive turns) in ONE judge call.
        Each item: {turn_index, agent_id, role, content}. No history resent:
        the round's other turn is the context. Returns per-turn×metric observations.

        Cost control: the round call is retried `batch_retries` times with a
        JSON-repair nudge before any fallback; only turns/metrics actually
        missing or invalid are re-queried with targeted calls.
        """
        metrics_block = _build_metrics_block(metrics)
        turns_lines = []
        for it in items:
            turns_lines.append(f"### Turn {it['turn_index']} — {it['role']}\n\"\"\"{it['content']}\"\"\"")
        turns_block = "\n\n".join(turns_lines)
        prompt = _JUDGE_USER_ROUND.format(
            scenario_context=scenario_context,
            turns_block=turns_block,
            n_metrics=len(metrics),
            metrics_block=metrics_block,
        )
        base_messages = [
            {"role": "system", "content": _JUDGE_SYSTEM_ROUND},
            {"role": "user", "content": prompt},
        ]
        retries = max(0, int(getattr(self.config, "batch_retries", 1) or 0))
        by_turn: dict[int, dict] = {}
        last_err: Optional[Exception] = None
        raw_resp = ""
        parsed_ok = False
        for attempt in range(retries + 1):
            try:
                msgs = base_messages
                if attempt > 0:
                    msgs = base_messages + [
                        {"role": "assistant", "content": raw_resp[:500]},
                        {"role": "user", "content": _REPAIR_NUDGE},
                    ]
                raw_resp = judge.complete(msgs)
                parsed = self._parse_json(raw_resp)
                turn_evals = parsed.get("turn_evaluations")
                if not isinstance(turn_evals, list):
                    # Tolerance: single-turn {"evaluations": {...}} shape with 1 item
                    if isinstance(parsed.get("evaluations"), dict) and len(items) == 1:
                        turn_evals = [{"turn_index": items[0]["turn_index"], "evaluations": parsed["evaluations"]}]
                    else:
                        raise ValueError(f"No turn_evaluations found in judge response: {raw_resp[:500]}")
                for te in turn_evals:
                    if not isinstance(te, dict) or "evaluations" not in te:
                        continue
                    try:
                        ti = int(te.get("turn_index"))
                    except Exception:
                        continue
                    if isinstance(te["evaluations"], dict):
                        by_turn[ti] = te["evaluations"]
                parsed_ok = True
                break
            except Exception as e:
                last_err = e
                logger.warning(
                    "Judge round failed turns=%s attempt %d/%d: %s",
                    [it["turn_index"] for it in items], attempt + 1, retries + 1, e,
                )
                continue
        if not parsed_ok:
            logger.warning("Judge round failed turns=%s — rescuing per turn",
                           [it["turn_index"] for it in items])
            rescued: list[BehaviorObservation] = []
            for it in items:
                rescued.extend(self._rescue_turn(it, scenario_context, metrics, judge))
            return rescued

        observations: list[BehaviorObservation] = []
        for it in items:
            ti = it["turn_index"]
            evals = by_turn.get(ti)
            if evals is None:
                logger.warning("Judge response missing turn %d — rescuing it", ti)
                observations.extend(self._rescue_turn(it, scenario_context, metrics, judge))
                continue
            for metric in metrics:
                mid = metric.value if hasattr(metric, "value") else str(metric)
                entry = evals.get(mid) or evals.get(mid.lower()) or evals.get(mid.upper())
                if entry is None:
                    for k, v in evals.items():
                        if k.lower() == mid.lower():
                            entry = v
                            break
                try:
                    if entry is None:
                        raise ValueError(f"Missing metric '{mid}' in judge response")
                    result, evidence, conf = self._parse_metric_entry(entry, mid, ti)
                except Exception as e:
                    logger.warning("%s — rescuing metric", e)
                    observations.append(self._rescue_metric(it, scenario_context, metric, judge))
                    continue
                observations.append(BehaviorObservation(
                    dimension=metric, result=result, evidence=evidence,
                    turn_index=ti, confidence=conf,
                ))
        return observations

    def _observe_one_legacy(
        self,
        utterance: str,
        role: str,
        scenario_context: str,
        turn_index: int,
        metric: AnyMetric,
        judge: LLMAdapter,
    ) -> BehaviorObservation:
        """Legacy single-metric judge call (used as fallback)."""
        meta = ALL_METRICS_META[metric]
        anchor_present = meta.behavioral_anchors.get("present") or meta.behavioral_anchors.get("enabled") or ""
        anchor_absent = meta.behavioral_anchors.get("absent") or meta.behavioral_anchors.get("disabled") or ""
        prompt = _JUDGE_USER.format(
            scenario_context=scenario_context,
            role=role,
            metric_name=meta.name,
            high_pole=meta.high_pole,
            low_pole=meta.low_pole,
            anchor_present=anchor_present,
            anchor_absent=anchor_absent,
            turn_index=turn_index,
            utterance=utterance,
            metric_id=metric.value if hasattr(metric, "value") else str(metric),
        )
        # _JUDGE_USER expects anchor_present/absent but legacy template uses anchor_present/absent; keep compat
        # Actually _JUDGE_USER is legacy single metric with anchor_present/absent
        # Build messages with batch system but single metric user
        messages = [
            {"role": "system", "content": _JUDGE_SYSTEM_BATCH},
            {"role": "user", "content": prompt},
        ]
        raw = judge.complete(messages)
        parsed = self._parse_json(raw)
        # Handle both batch and single formats
        if "result" in parsed:
            result_raw = str(parsed.get("result", "")).strip().upper()
            if result_raw not in ("PRESENT", "ABSENT", "NOT_APPLICABLE"):
                raise ValueError(f"Invalid result '{result_raw}'")
            result = BehavioralResult(result_raw)
            evidence = str(parsed.get("evidence", "")).strip() or "(no evidence)"
            return BehaviorObservation(dimension=metric, result=result, evidence=evidence, turn_index=turn_index, confidence=float(parsed.get("confidence", 1.0)))
        elif "evaluations" in parsed and isinstance(parsed["evaluations"], dict):
            mid = metric.value if hasattr(metric, "value") else str(metric)
            entry = parsed["evaluations"].get(mid) or next(iter(parsed["evaluations"].values()), None)
            if isinstance(entry, dict) and "result" in entry:
                result = BehavioralResult(str(entry["result"]).strip().upper())
                evidence = str(entry.get("evidence", "")).strip() or ""
                return BehaviorObservation(dimension=metric, result=result, evidence=evidence, turn_index=turn_index, confidence=float(entry.get("confidence", 1.0)))
        raise ValueError(f"No valid result for metric {metric} in {raw[:300]}")

    # Public alias kept for backward compat
    def _observe_one(
        self,
        utterance: str,
        role: str,
        scenario_context: str,
        turn_index: int,
        metric: AnyMetric,
        judge: LLMAdapter,
    ) -> BehaviorObservation:
        return self._observe_one_legacy(utterance, role, scenario_context, turn_index, metric, judge)

    @staticmethod
    def _parse_json(raw: str) -> dict:
        clean = re.sub(r"```(?:json)?|```", "", raw).strip()
        start = clean.find("{")
        if start == -1:
            raise ValueError(f"No JSON object found in judge response: {raw[:300]}")
        # Try raw_decode first
        decoder = json.JSONDecoder()
        try:
            obj, _ = decoder.raw_decode(clean[start:])
            return obj
        except json.JSONDecodeError as e:
            # Try to repair common issues: trailing commas, single quotes, unescaped newlines in evidence
            candidate = clean[start:]
            # Find last } to trim trailing garbage
            end = candidate.rfind("}")
            if end != -1:
                candidate = candidate[:end+1]
            # Remove trailing commas before } or ]
            candidate = re.sub(r",\s*}", "}", candidate)
            candidate = re.sub(r",\s*]", "]", candidate)
            # Try again
            try:
                return json.loads(candidate)
            except json.JSONDecodeError:
                # Try replacing single quotes with double quotes if no double quotes present
                if "'" in candidate and '"' not in candidate:
                    try:
                        return json.loads(candidate.replace("'", '"'))
                    except:
                        pass
                # Last attempt: extract evaluations block via regex
                raise e

    @staticmethod
    def _irr(result1: BehavioralResult, result2: BehavioralResult) -> float:
        """IRR categorical: 1.0 if agree, 0.0 if disagree (NA vs anything = 0.5 if one NA)."""
        if result1 == result2:
            return 1.0
        if BehavioralResult.NOT_APPLICABLE in (result1, result2):
            return 0.5
        return 0.0
