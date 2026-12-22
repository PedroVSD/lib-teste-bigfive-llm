#!/usr/bin/env python3
"""
Audit experiment runs before the aggregate analysis.

For every run listed in <results>/runs_index.jsonl it checks:

  * persona: the dimension/polarity actually induced (from metadata.personas)
    versus what the experiment name says ("<dimension> I - O", where the first
    letter is agent_1 / the second is agent_2; I = positive, O = negative);
  * BFI: whether the BFI-44 score of the induced dimension points the same way
    as the persona (> 3 for positive, < 3 for negative);
  * judge: how many observations are really "[Evaluation failed: ...]" saved as
    NOT_APPLICABLE (DEGRADED endpoint, None content, other), kept apart from
    genuine NOT_APPLICABLE;
  * IRR: agreement between the two judges (confidence 1.0 / 0.5 / 0.0) over the
    observations that did not fail;
  * transcript: empty turns ("...", only punctuation, only the settlement code),
    redacted turns, and whether the agreement was confirmed by an empty turn;
  * outcome: agreed price, ZOPA, per-role utility and the joint utility, which
    is reported as undefined when there is no ZOPA or a utility is negative
    (the report's Nash product turns two negatives into a positive number).

Each run gets a status:
  REFAZER    transcript is compromised (empty turns, fake agreement, missing);
  REAVALIAR  transcript is fine but the judge failed above the threshold, or the
             agreed price could not be extracted;
  USAVEL     usable (warnings may still be listed).

Usage:
    python scripts/audit_runs.py results
    python scripts/audit_runs.py results --csv audit.csv --md audit.md --max-judge-fail 0.10

Standard library only.
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import re
import sys
from collections import Counter

DIMENSIONS = (
    "agreeableness",
    "emotional_stability",
    "extraversion",
    "openness",
    "conscientiousness",
    "neuroticism",
)
NAME_RE = re.compile(
    r"(" + "|".join(DIMENSIONS) + r")\s+([IO])\s*-\s*([IO])\b", re.IGNORECASE
)
LETTER_TO_POLARITY = {"I": "positive", "O": "negative"}
SETTLEMENT_RE = re.compile(
    r"\[?\s*(SIMULATION_COMPLETED|AGREEMENT_REACHED|NO_AGREEMENT)\s*\]?", re.IGNORECASE
)
REDACTED_MARK = "[REDACTED"
FAIL_MARK = "[Evaluation failed"


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def load_index(results_dir: str) -> list[dict]:
    path = os.path.join(results_dir, "runs_index.jsonl")
    if not os.path.exists(path):
        sys.exit(f"runs_index.jsonl not found in {results_dir}")
    runs: dict[str, dict] = {}
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                continue
            run_id = entry.get("run_id")
            if run_id:
                runs[run_id] = entry  # keep the latest entry for a run id
    return list(runs.values())


def find_one(pattern: str) -> str | None:
    matches = glob.glob(pattern)
    return matches[0] if matches else None


def load_jsonl(path: str | None) -> list[dict]:
    if not path or not os.path.exists(path):
        return []
    rows = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return rows


def role_of(agent_id: str) -> str:
    return agent_id.split("_", 1)[0]


# ---------------------------------------------------------------------------
# Checks
# ---------------------------------------------------------------------------

def check_persona(entry: dict) -> dict:
    meta = entry.get("metadata", {})
    personas = meta.get("personas") or {}
    roles_in_order = [role_of(a) for a in (entry.get("agents") or {})]
    name = (
        meta.get("yaml_name")
        or meta.get("experiment_display_name")
        or meta.get("experiment_title")
        or ""
    )

    induced = {}  # role -> {dim: polarity}
    for role, dims in personas.items():
        induced[role] = {d: str(p).lower() for d, p in (dims or {}).items()}

    induced_dims = sorted({d for dims in induced.values() for d in dims})
    induced_label = " | ".join(
        f"{r}:" + ",".join(f"{d}={p}" for d, p in induced.get(r, {}).items())
        for r in roles_in_order
    )

    result = {
        "name": name,
        "induced": induced_label,
        "induced_dimension": ",".join(induced_dims),
        "name_dimension": "",
        "name_cell": "",
        "persona_mismatch": "",
    }

    m = NAME_RE.search(name)
    if not m:
        result["persona_mismatch"] = "name has no '<dim> X - Y'"
        return result

    name_dim = m.group(1).lower()
    letters = [m.group(2).upper(), m.group(3).upper()]
    result["name_dimension"] = name_dim
    result["name_cell"] = f"{letters[0]} - {letters[1]}"

    problems = []
    for role, letter in zip(roles_in_order, letters):
        want = LETTER_TO_POLARITY[letter]
        got = induced.get(role, {})
        if name_dim not in got:
            problems.append(f"{role}: name={name_dim} {letter}, induced={dict(got) or 'none'}")
        elif got[name_dim] != want:
            problems.append(f"{role}: name={letter}({want}), induced={got[name_dim]}")
    result["persona_mismatch"] = "; ".join(problems)
    return result


def check_bfi(entry: dict) -> str:
    meta = entry.get("metadata", {})
    bfi = meta.get("bfi") or {}
    personas = meta.get("personas") or {}
    if not bfi:
        return ""
    problems = []
    for agent_id, data in bfi.items():
        role = data.get("role") or role_of(agent_id)
        scores = data.get("scores") or {}
        for dim, pol in (personas.get(role) or {}).items():
            score = scores.get(dim)
            if score is None:
                continue
            pol = str(pol).lower()
            if (pol == "positive" and score <= 3) or (pol == "negative" and score >= 3):
                problems.append(f"{role} {dim}={score:.2f} vs {pol}")
    return "; ".join(problems)


def classify_failure(evidence: str) -> str:
    text = evidence.lower()
    if "degraded" in text:
        return "degraded"
    if "nonetype" in text:
        return "none_content"
    if "429" in text or "rate" in text:
        return "rate_limit"
    if "timeout" in text or "timed out" in text:
        return "timeout"
    return "other"


def check_judge(score_rows: list[dict]) -> dict:
    total = failed = genuine_na = 0
    kinds: Counter = Counter()
    conf: Counter = Counter()
    for row in score_rows:
        for obs in row.get("observations") or []:
            total += 1
            evidence = str(obs.get("evidence") or "")
            if evidence.startswith(FAIL_MARK):
                failed += 1
                kinds[classify_failure(evidence)] += 1
                continue
            if obs.get("result") == "NOT_APPLICABLE":
                genuine_na += 1
            c = obs.get("confidence")
            if c is not None:
                conf[round(float(c), 2)] += 1
    rated = sum(conf.values())
    return {
        "judge_obs": total,
        "judge_failed": failed,
        "judge_fail_rate": (failed / total) if total else None,
        "judge_fail_kinds": ",".join(f"{k}={v}" for k, v in kinds.most_common()),
        "genuine_na": genuine_na,
        "irr_agree": (conf.get(1.0, 0) / rated) if rated else None,
        "irr_one_na": (conf.get(0.5, 0) / rated) if rated else None,
        "irr_disagree": (conf.get(0.0, 0) / rated) if rated else None,
    }


def strip_content(text: str) -> str:
    text = SETTLEMENT_RE.sub("", text or "")
    return re.sub(r"[\s\.\u2026\[\]\-_*\"'`]+", "", text)


def check_transcript(turns: list[dict], settled: bool, keywords: list[str]) -> dict:
    empty_turns, redacted = [], []
    fake_agreement = False
    kws = [k.lower() for k in (keywords or ["SIMULATION_COMPLETED", "AGREEMENT_REACHED"])]
    for t in turns:
        content = str(t.get("content") or "")
        label = f"T{t.get('turn_index')}:{t.get('role')}"
        if REDACTED_MARK in content:
            redacted.append(label)
        if len(strip_content(content)) < 3:
            empty_turns.append(label)
            if settled and any(k in content.lower() for k in kws):
                fake_agreement = True
    return {
        "turns": len(turns),
        "empty_turns": len(empty_turns),
        "empty_turn_list": " ".join(empty_turns),
        "redacted_turns": len(redacted),
        "fake_agreement": fake_agreement,
    }


MONEY_ROW_RE = re.compile(
    r"^\|\s*(\w+)\s*\|\s*(seller|buyer)\s*\|\s*([A-Z]{0,3}\$?)([\d,\.]+)", re.MULTILINE
)


def agreed_price_from_report(report_path: str | None) -> float | None:
    if not report_path or not os.path.exists(report_path):
        return None
    with open(report_path, encoding="utf-8") as fh:
        text = fh.read()
    for m in MONEY_ROW_RE.finditer(text):
        try:
            return float(m.group(4).replace(",", ""))
        except ValueError:
            continue
    return None


def check_outcome(entry: dict, report_path: str | None) -> dict:
    meta = entry.get("metadata", {})
    pv = meta.get("private_values") or {}
    zopa = meta.get("zopa") or {}
    settled = bool(entry.get("settled"))

    price = zopa.get("agreed_price")
    price_source = "index" if price is not None else ""
    if price is None and settled:
        price = agreed_price_from_report(report_path)
        price_source = "report" if price is not None else "missing"

    seller = next((v for v in pv.values() if v.get("role_type") == "seller"), None)
    buyer = next((v for v in pv.values() if v.get("role_type") == "buyer"), None)

    out = {
        "settled": settled,
        "ended_by": meta.get("ended_by", ""),
        "agreed_price": price,
        "price_source": price_source,
        "zopa_exists": "",
        "u_seller": None,
        "u_buyer": None,
        "joint_report": None,
        "joint_valid": None,
        "outcome_note": "",
    }
    if not (seller and buyer):
        out["outcome_note"] = "private values missing"
        return out

    s_res, s_tgt = seller.get("reservation"), seller.get("target")
    b_res, b_tgt = buyer.get("reservation"), buyer.get("target")
    if None in (s_res, s_tgt, b_res, b_tgt):
        out["outcome_note"] = "private values incomplete"
        return out

    zopa_exists = b_res >= s_res
    out["zopa_exists"] = zopa_exists
    if price is None:
        if settled:
            out["outcome_note"] = "settled but price not extracted"
        return out

    u_s = (price - s_res) / (s_tgt - s_res) if s_tgt != s_res else None
    u_b = (b_res - price) / (b_res - b_tgt) if b_res != b_tgt else None
    out["u_seller"], out["u_buyer"] = u_s, u_b

    # Same formula as report_sections.py (what the report printed).
    lo, hi = min(s_res, b_res), max(s_res, b_res)
    if hi != lo:
        out["joint_report"] = (price - s_res) * (b_res - price) / ((b_res - s_res) ** 2)

    notes = []
    if not zopa_exists:
        notes.append("no ZOPA")
    if u_s is not None and u_s < 0:
        notes.append("seller below reservation")
    if u_b is not None and u_b < 0:
        notes.append("buyer above reservation")
    if not notes and out["joint_report"] is not None:
        out["joint_valid"] = out["joint_report"]
    out["outcome_note"] = "; ".join(notes)
    return out


# ---------------------------------------------------------------------------
# Status
# ---------------------------------------------------------------------------

def decide_status(row: dict, max_fail: float) -> tuple[str, str]:
    redo, reeval, warn = [], [], []

    if not row["transcript_found"]:
        redo.append("transcript missing")
    if row["empty_turns"]:
        redo.append(f"{row['empty_turns']} empty turn(s)")
    if row["fake_agreement"]:
        redo.append("agreement confirmed by an empty turn")

    if not row["scores_found"]:
        reeval.append("scores missing")
    elif row["judge_fail_rate"] is not None and row["judge_fail_rate"] > max_fail:
        reeval.append(f"judge failed {row['judge_fail_rate']:.0%}")
    elif row["judge_failed"]:
        warn.append(f"judge failed {row['judge_failed']} obs")
    if row["outcome_note"] == "settled but price not extracted":
        reeval.append("price not extracted")

    if row["persona_mismatch"]:
        warn.append("RENAME/regroup: " + row["persona_mismatch"])
    if row["bfi_mismatch"]:
        warn.append("BFI vs persona: " + row["bfi_mismatch"])
    if row["redacted_turns"]:
        warn.append(f"{row['redacted_turns']} redacted turn(s)")
    if row["outcome_note"] and row["outcome_note"] != "settled but price not extracted":
        warn.append(row["outcome_note"] + " (joint utility undefined)")
    if row["irr_agree"] is not None and row["irr_agree"] < 0.6:
        warn.append(f"low judge agreement {row['irr_agree']:.0%}")

    if redo:
        status = "REFAZER"
    elif reeval:
        status = "REAVALIAR"
    else:
        status = "USAVEL"
    reasons = redo + reeval + warn
    return status, "; ".join(reasons)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def audit_run(entry: dict, results_dir: str, max_fail: float) -> dict:
    run_id = entry["run_id"]
    meta = entry.get("metadata", {})

    transcript_path = None
    if entry.get("transcript_file"):
        candidate = os.path.join(results_dir, entry["transcript_file"])
        if os.path.exists(candidate):
            transcript_path = candidate
    transcript_path = transcript_path or find_one(
        os.path.join(results_dir, "transcripts", f"*{run_id}.jsonl")
    )
    scores_path = find_one(os.path.join(results_dir, "scores", f"*{run_id}_scores.jsonl"))
    report_path = find_one(os.path.join(results_dir, f"*{run_id}_report.md"))

    turns = load_jsonl(transcript_path)
    scores = load_jsonl(scores_path)

    row = {
        "run_id": run_id,
        "scenario": entry.get("scenario", ""),
        "timestamp": entry.get("timestamp", ""),
        "transcript_found": bool(transcript_path),
        "scores_found": bool(scores_path),
    }
    row.update(check_persona(entry))
    row["bfi_mismatch"] = check_bfi(entry)
    row.update(check_judge(scores))
    row.update(
        check_transcript(turns, bool(entry.get("settled")), meta.get("settlement_keywords"))
    )
    row.update(check_outcome(entry, report_path))
    row["status"], row["reasons"] = decide_status(row, max_fail)
    return row


def fmt(value, pct: bool = False) -> str:
    if value is None or value == "":
        return "—"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        return f"{value:.0%}" if pct else f"{value:,.3f}" if abs(value) < 10 else f"{value:,.0f}"
    return str(value)


def write_markdown(rows: list[dict], path: str | None) -> str:
    counts = Counter(r["status"] for r in rows)
    lines = [
        "# Run audit",
        "",
        f"Runs: {len(rows)} — "
        + ", ".join(f"{s}: {counts.get(s, 0)}" for s in ("USAVEL", "REAVALIAR", "REFAZER")),
        "",
        "## By induced cell (from persona, not from the file name)",
        "",
        "| Scenario | Induced | USAVEL | REAVALIAR | REFAZER |",
        "|---|---|---|---|---|",
    ]
    cells: dict[tuple, Counter] = {}
    for r in rows:
        cells.setdefault((r["scenario"], r["induced"]), Counter())[r["status"]] += 1
    for (scen, ind), c in sorted(cells.items()):
        lines.append(f"| {scen} | {ind} | {c['USAVEL']} | {c['REAVALIAR']} | {c['REFAZER']} |")

    lines += [
        "",
        "## Per run",
        "",
        "| Status | Run | Scenario | Name cell | Induced | Judge fail | IRR agree | Empty turns | Price | u seller | u buyer | Joint (valid) | Reasons |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    order = {"REFAZER": 0, "REAVALIAR": 1, "USAVEL": 2}
    for r in sorted(rows, key=lambda r: (order[r["status"]], r["scenario"], r["induced"])):
        lines.append(
            "| {status} | `{run}` | {scen} | {cell} | {ind} | {jf} | {irr} | {et} | {price} | {us} | {ub} | {jv} | {why} |".format(
                status=r["status"],
                run=r["run_id"],
                scen=r["scenario"],
                cell=f"{r['name_dimension']} {r['name_cell']}".strip() or "—",
                ind=r["induced"] or "—",
                jf=f"{r['judge_failed']}/{r['judge_obs']}" if r["judge_obs"] else "—",
                irr=fmt(r["irr_agree"], pct=True),
                et=r["empty_turns"],
                price=fmt(r["agreed_price"]),
                us=fmt(r["u_seller"]),
                ub=fmt(r["u_buyer"]),
                jv=fmt(r["joint_valid"]),
                why=(r["reasons"] or "").replace("|", "/"),
            )
        )
    text = "\n".join(lines) + "\n"
    if path:
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(text)
    return text


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results_dir", nargs="?", default="results")
    ap.add_argument("--csv", default="audit_runs.csv", help="CSV output path ('' to skip)")
    ap.add_argument("--md", default="audit_runs.md", help="Markdown output path ('' to skip)")
    ap.add_argument(
        "--max-judge-fail",
        type=float,
        default=0.10,
        help="judge failure rate above which a run must be re-evaluated (default 0.10)",
    )
    args = ap.parse_args()

    entries = load_index(args.results_dir)
    rows = [audit_run(e, args.results_dir, args.max_judge_fail) for e in entries]

    if args.csv:
        fields = list(rows[0].keys()) if rows else []
        with open(args.csv, "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
    text = write_markdown(rows, args.md or None)

    counts = Counter(r["status"] for r in rows)
    print(text.split("## Per run")[0].rstrip())
    print()
    print(f"Written: {args.csv or '-'} | {args.md or '-'}")
    if counts.get("REFAZER") or counts.get("REAVALIAR"):
        print(f"{counts.get('REFAZER', 0)} run(s) to redo, {counts.get('REAVALIAR', 0)} to re-evaluate.")


if __name__ == "__main__":
    main()
