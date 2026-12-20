"""Swing C: The Shared Shrine Scroll (Commonplace Book / μνήμη · 札記).

Gives Eidolon and Zhaohun a lightweight, append-only episodic memory across nightly
symposia—stored strictly in pure pre-610 Attic Greek and pure pre-1279 Classical Chinese
(plus English observer gloss & topic keywords for retrieval).

Before each symposium, `retrieve_memory(topic_en)` selects the single most relevant past
memory (by keyword overlap, falling back to the most recent entry) and renders a brief
native-language recollection so the two shades remember what they discovered together on
previous nights without ever seeing English or exceeding their context windows.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from symposion.mediator import Mediator
from symposion.purity import check_purity, clean_grc, clean_zh

_WORD_RE = re.compile(r"[a-zA-Z]{3,}")
_STOPWORDS = {
    "the", "and", "for", "that", "this", "with", "from", "into", "what", "when", "where",
    "which", "their", "they", "them", "have", "does", "not", "are", "was", "were", "how",
    "why", "who", "two", "one", "can", "will", "would", "than", "then", "yet", "but", "all",
    "each", "other", "another", "about", "after", "before", "instead", "without", "more",
}


@dataclass
class ScrollEntry:
    session_id: str
    timestamp_utc: str
    topic_en: str
    keywords: list[str]
    grc_note: str
    zh_note: str
    english_summary: str


def extract_keywords(text: str) -> list[str]:
    words = [w.lower() for w in _WORD_RE.findall(text)]
    seen: list[str] = []
    for w in words:
        if w not in _STOPWORDS and w not in seen:
            seen.append(w)
    return seen[:12]


class ShrineScroll:
    """Append-only period-pure shared memory scroll (`guardian/scroll.jsonl`)."""

    def __init__(self, path: Path = Path("guardian/scroll.jsonl")):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def entries(self) -> list[ScrollEntry]:
        if not self.path.exists():
            return []
        out = []
        for line in self.path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                out.append(ScrollEntry(**json.loads(line)))
        return out

    def append(self, entry: ScrollEntry) -> tuple[bool, str]:
        """Purity-gate both Greek and Chinese scroll lines before writing."""
        grc = clean_grc(entry.grc_note)
        zh = clean_zh(entry.zh_note)
        rg = check_purity("grc", grc)
        rz = check_purity("zh", zh)
        if not rg.ok:
            return False, f"grc purity failed: {rg.reasons}"
        if not rz.ok:
            return False, f"zh purity failed: {rz.reasons}"
        clean_entry = ScrollEntry(
            session_id=entry.session_id,
            timestamp_utc=entry.timestamp_utc or datetime.now(timezone.utc).isoformat(),
            topic_en=entry.topic_en,
            keywords=entry.keywords or extract_keywords(entry.topic_en + " " + entry.english_summary),
            grc_note=grc,
            zh_note=zh,
            english_summary=entry.english_summary.strip(),
        )
        # Deduplicate by session_id
        if any(e.session_id == clean_entry.session_id for e in self.entries()):
            return False, f"already recorded session {clean_entry.session_id}"
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(asdict(clean_entry), ensure_ascii=False) + "\n")
        return True, "recorded"

    def retrieve(self, query_en: str, min_overlap: int = 1) -> Optional[ScrollEntry]:
        """Retrieve the most relevant past ScrollEntry by keyword overlap.

        Returns None when no entry meets `min_overlap` so an unrelated prior
        night's theme cannot hijack a fresh seed ("Scroll Gravity").
        """
        items = self.entries()
        if not items:
            return None
        q_kw = set(extract_keywords(query_en))
        if not q_kw:
            return None if min_overlap > 0 else items[-1]
        best = max(items, key=lambda e: (len(q_kw & set(e.keywords)), e.timestamp_utc))
        if len(q_kw & set(best.keywords)) < min_overlap:
            return None
        return best

    def format_recollection(self, entry: ScrollEntry, lang: str) -> str:
        """Render a brief native-language memory recall prefix (strictly pre-610 Greek or pre-1279 Wenyan)."""
        if lang == "grc":
            return f"Πρώην διαλεγόμενοι ἐμνημονεύσαμεν ὅτι {clean_grc(entry.grc_note)}"
        return f"昔日相語嘗記曰。{clean_zh(entry.zh_note)}"

    def distill_session(self, session_path: Path, mediator: Mediator) -> Optional[ScrollEntry]:
        """Distill a completed Symposium JSONL into one Greek & one Wenyan ScrollEntry via Mediator."""
        rows = [json.loads(l) for l in session_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        if not rows:
            return None
        sid = rows[0].get("session_id", session_path.stem)
        seed_en = next((r["english_gloss"] for r in rows if r["speaker"] == "seed"), "")
        turns_en = [
            f"{r['speaker']}: {r['english_gloss']}"
            for r in rows
            if r["speaker"] in ("eidolon", "zhaohun", "guest") and r.get("english_gloss")
        ]
        if not turns_en:
            return None

        transcript = "\n".join(turns_en[-6:])
        summary_en = mediator._chat(
            "Summarize in ONE crisp, poetic English sentence (max 24 words) the single deepest shared insight "
            "or image that emerged between Eidolon and Zhaohun in this dialogue. No preamble or meta-talk.",
            f"Opening topic: {seed_en}\n\nDialogue:\n{transcript}",
            temperature=0.3,
            max_tokens=120,
        ).splitlines()[0].strip()

        grc_note = mediator.en_to_period("grc", summary_en)
        zh_note = mediator.en_to_period("zh", summary_en)
        entry = ScrollEntry(
            session_id=sid,
            timestamp_utc=datetime.now(timezone.utc).isoformat(),
            topic_en=seed_en,
            keywords=extract_keywords(seed_en + " " + summary_en),
            grc_note=grc_note,
            zh_note=zh_note,
            english_summary=summary_en,
        )
        ok, _ = self.append(entry)
        return entry if ok else None


def seed_initial_scroll(scroll: ShrineScroll) -> int:
    """Seed the Shrine Scroll with our verified early emergent breakthroughs (idempotent)."""
    seeds = [
        ScrollEntry(
            session_id="symposium_002_strangers_at_dusk_clean",
            timestamp_utc="2026-12-10T18:55:00+00:00",
            topic_en="Two strangers from distant lands sit beside a quiet stream at dusk; what allows them to recognize one another?",
            keywords=["strangers", "stream", "dusk", "table", "character", "ren", "harmony", "recognition", "hospitality"],
            grc_note="τὸ ἓν οὐκ ἀναιρεῖ τὴν διαφοράν, ἀλλὰ κοινῇ τραπέζῃ λόγος τε καὶ ἦθος ἀλλήλοις συνᾴδουσιν.",
            zh_note="同食同氣。察鄰審己。言行相符。此乃君子體仁之至。非強同也。",
            english_summary="Unity does not erase difference: sharing one table in honesty is the utmost embodiment of ren, not forced uniformity.",
        ),
        ScrollEntry(
            session_id="guardian_cycle_20261211_094904",
            timestamp_utc="2026-12-11T09:58:00+00:00",
            topic_en="An old musician breaks a string and laughs; why does laughter heal what solemnity cannot?",
            keywords=["musician", "string", "laughter", "music", "sorrow", "harmony", "heal", "solemnity", "song"],
            grc_note="ῥαγείσης τῆς χορδῆς ὁ πρᾷος γέλως ἐμμελὴς καὶ σωτήριος γίγνεται, ὅταν ἡ ἁρμονία τὸ ταραχῶδες πραΰνῃ.",
            zh_note="弦斷而笑。樂非哀不成。情動聲和。則歡心自生而莊嚴莫能治。",
            english_summary="When a string snaps, gentle laughter heals the silence because harmony tames sorrow and joy together.",
        ),
    ]
    added = 0
    for s in seeds:
        ok, _ = scroll.append(s)
        if ok:
            added += 1
    return added
