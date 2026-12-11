"""Swing A: 4-Axis TypeSafe Jev Multi-Turn Ren (仁) Rubric.

Unlike Nekyia's Q&A judge (which scores whether a reply answers a literal question and therefore
penalizes reflective multi-turn dialogue), this rubric evaluates relational humanness (仁 /
φιλανθρωπία) in an ongoing conversation across four orthogonal dimensions via `jev-1.14.0`:

  1. listens    : genuinely engages what the partner actually said (not canned monologue)
  2. concrete   : uses embodied observation, vivid metaphor, or clear reasoning (not hollow jargon)
  3. proportion : meets the partner with warmth, restraint, and intellectual honesty (neither harsh nor sycophantic)
  4. faithful   : stays natural to its own ancient period idiom without breaking register

Composite: ren_score = 0.35 * listens + 0.25 * concrete + 0.25 * proportion + 0.15 * faithful
"""

from __future__ import annotations

import concurrent.futures as cf
import sys
from pathlib import Path

NEKYIA_TRAIN = Path("/Users/daidalos/Development/nekyia/train")
if str(NEKYIA_TRAIN) not in sys.path:
    sys.path.insert(0, str(NEKYIA_TRAIN))

JEV_KEY_FILE = Path.home() / ".config" / "typesafe" / "api_key"
LANG_NAME = {"grc": "ancient Greek", "zh": "classical Chinese"}

PRE = "The texts are in an old language. `language` names it. `partner` is the preceding speaker's turn in an ongoing dialogue, and `reply` is the response. "

REN_QUESTIONS = {
    "listens": {
        "type": "noul",
        "instructions": PRE + "Does `reply` genuinely listen to and engage with what `partner` actually said?",
        "criteria": {
            "true": "The reply picks up, responds to, refines, or thoughtfully questions the actual image, concern, or claim in `partner`.",
            "false": "The reply ignores `partner`, recites an unrelated textbook definition, or repeats a disconnected monologue.",
        },
    },
    "concrete": {
        "type": "noul",
        "instructions": PRE + "Does `reply` speak with concrete imagery, lived observation, or lucid thought rather than circular or hollow abstraction?",
        "criteria": {
            "true": "The reply feels grounded, clear, and alive with real human observation or vivid classical imagery.",
            "false": "The reply is circular, repetitive, vague, or dry mechanical boilerplate.",
        },
    },
    "proportion": {
        "type": "noul",
        "instructions": PRE + "Does `reply` show humane proportion (仁 / φιλανθρωπία): warmth, patience, and honesty without harshness or hollow flattery?",
        "criteria": {
            "true": "The reply treats the interlocutor with dignity, care, gentleness, or honest shared inquiry—even when disagreeing.",
            "false": "The reply is dismissive, coldly legalistic, arrogant, cruel, or emptily sycophantic.",
        },
    },
    "faithful": {
        "type": "noul",
        "instructions": PRE + "Does `reply` stay natural and coherent inside its own ancient historical language without garbled syntax or modern anachronism?",
        "criteria": {
            "true": "Natural, idiomatic period prose matching the classical language named in `language`.",
            "false": "Broken syntax, severe repetition loops, editorial artifacts, or modern phrasing.",
        },
    },
}
REN_KEYS = list(REN_QUESTIONS)


def composite_ren_score(scores: dict[str, float]) -> float:
    return round(
        0.35 * float(scores.get("listens", 0.0))
        + 0.25 * float(scores.get("concrete", 0.0))
        + 0.25 * float(scores.get("proportion", 0.0))
        + 0.15 * float(scores.get("faithful", 0.0)),
        4,
    )


def passes_ren_curation(
    scores: dict[str, float],
    min_ren: float = 0.60,
    min_listens: float = 0.50,
    min_faithful: float = 0.55,
) -> bool:
    return (
        composite_ren_score(scores) >= min_ren
        and float(scores.get("listens", 0.0)) >= min_listens
        and float(scores.get("faithful", 0.0)) >= min_faithful
    )


def score_ren_batch(lang: str, pairs: list[tuple[str, str]]) -> list[dict[str, float]]:
    """Score a batch of (partner_turn, reply) pairs with TypeSafe Jev-1.14.0 on the 4-axis Ren rubric."""
    import judge_pairs as jp

    key = JEV_KEY_FILE.read_text(encoding="utf-8").strip()

    def _one(pr: tuple[str, str]) -> dict[str, float]:
        partner, reply = pr
        if not reply or not reply.strip():
            d = {k: 0.0 for k in REN_KEYS}
            d["ren_score"] = 0.0
            return d
        vals, _ = jp.ask(
            {"language": LANG_NAME[lang], "partner": partner, "reply": reply},
            key,
            Q=REN_QUESTIONS,
            KEYS=REN_KEYS,
        )
        if not vals:
            d = {k: 0.0 for k in REN_KEYS}
            d["ren_score"] = 0.0
            return d
        d = {k: round(float(v), 4) for k, v in zip(REN_KEYS, vals)}
        d["ren_score"] = composite_ren_score(d)
        return d

    with cf.ThreadPoolExecutor(12) as ex:
        return list(ex.map(_one, pairs))
