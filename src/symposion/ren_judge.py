"""4-Axis Automated Multi-Turn Virtue Curation Rubric (TypeSafe `jev-1.14.0`).

Grounded primarily in Aristotelian practical wisdom (Nicomachean Ethics II.1-6, VI.5-8: hexis,
phronesis, particularity, and the mean) and Zhu Xi's Neo-Confucian cultivation (Daxue Zhangju
gewu zhizhi 格物致知, Zhuzi Yulei li-qi 理氣 and jing 敬: principle inseparable from concrete
particulars, composed attentiveness without empty moralizing), alongside classical ren (仁)
and philanthropia (φιλανθρωπία):

  1. listens    : practical attentiveness (phronesis / 敬) to the actual particular raised by `partner`
  2. concrete   : Zhu Xi's gewu (格物) & li-in-qi (理在氣中) — grounded in lived particulars, not floating slogans
  3. proportion : Aristotle's mean (μεσότης) & humane measure — neither harsh/legalistic nor sycophantic/preachy
  4. faithful   : natural coherence within its own ancient historical idiom without breaking register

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
        "instructions": PRE + "Does `reply` show genuine attentiveness (phronesis / 敬) to the specific image, tension, or question in `partner`?",
        "criteria": {
            "true": "The reply engages the exact particular raised in `partner`—answering, refining, or questioning what was actually said rather than changing the subject.",
            "false": "The reply ignores `partner`, recites a generic textbook or sermon, or drifts into disconnected monologue.",
        },
    },
    "concrete": {
        "type": "noul",
        "instructions": PRE + "In the spirit of Zhu Xi's gewu (格物) and Aristotle's focus on particulars, is `reply` grounded in concrete lived observation, vivid craft/nature imagery, or lucid reasoning rather than hollow abstraction?",
        "criteria": {
            "true": "Principle is anchored in concrete things, real human situations, or clear classical examples rather than disembodied slogans.",
            "false": "Circular, vague, homiletic, repetitive, or empty moral abstraction detached from concrete particulars.",
        },
    },
    "proportion": {
        "type": "noul",
        "instructions": PRE + "Does `reply` hit Aristotle's mean (μεσότης) and humane composure (仁 / 居敬)—warm, honest, and measured, avoiding both harshness/rigidity and empty flattery or pompous preaching?",
        "criteria": {
            "true": "Treats the interlocutor with dignity, candor, patience, and fitting proportion—including honest disagreement or admitted uncertainty.",
            "false": "Dismissive, coldly legalistic, arrogant, cruel, pompously lecturing, or emptily sycophantic.",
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
