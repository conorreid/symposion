"""Emergent Symposium room: puts Eidolon (Greek) and Zhaohun (Chinese) in multi-turn dialogue.

Key principle: emergence, not scripting.
- We seed only a single opening question or image (never a debate outline).
- Each shade receives the other's actual spoken words, faithfully translated into its own
  period language and checked against its purity gate.
- Each shade keeps its own native multi-turn dialogue history and inner deliberation
  (`<λογισμός>` / `<思>`), which stay private to that shade while the spoken turn crosses
  the bridge to the partner.
- Optional Modulo steering vectors decay naturally (`0.85x` per turn).
- Every turn is persisted append-only to `sessions/<session_id>.jsonl` with full provenance.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from symposion.mediator import Mediator
from symposion.modulo import SteeringVector
from symposion.purity import check_purity
from symposion.shades import ShadeRuntime


@dataclass
class SymposiumRecord:
    session_id: str
    turn_index: int
    timestamp_utc: str
    speaker: str  # "seed" | "eidolon" | "zhaohun" | "guest"
    lang: str  # "grc" | "zh" | "en"
    text: str
    thought: str
    voice: str
    sources: list[str]
    steering: dict[str, float]
    translated_for_partner: str
    partner_lang: str
    english_gloss: str
    thought_english: str
    purity_ok: bool
    purity_reasons: list[str]
    elapsed_sec: float


def run_symposium(
    eidolon: ShadeRuntime,
    zhaohun: ShadeRuntime,
    mediator: Mediator,
    seed_topic_en: str,
    turns: int = 6,
    first_speaker: str = "eidolon",
    use_rag: bool = True,
    n_cand: int = 4,
    with_guest_every: int = 0,
    eidolon_vector: Optional[tuple[SteeringVector, float, str]] = None,
    zhaohun_vector: Optional[tuple[SteeringVector, float, str]] = None,
    sessions_dir: Path = Path("sessions"),
    session_id: Optional[str] = None,
    force_chan: bool = False,
    memory_note_native: Optional[str] = None,
) -> tuple[Path, list[SymposiumRecord]]:
    sessions_dir.mkdir(parents=True, exist_ok=True)
    sid = session_id or datetime.now(timezone.utc).strftime("symposion_%Y%m%d_%H%M%S")
    out_path = sessions_dir / f"{sid}.jsonl"

    eidolon.clear_steering()
    zhaohun.clear_steering()
    if eidolon_vector:
        vec, strength, mode = eidolon_vector
        eidolon.apply_vector(vec, strength=strength, mode=mode)
    if zhaohun_vector:
        vec, strength, mode = zhaohun_vector
        zhaohun.apply_vector(vec, strength=strength, mode=mode)

    hist: dict[str, list[dict[str, str]]] = {"eidolon": [], "zhaohun": []}
    transcript_en: list[dict[str, str]] = []
    records: list[SymposiumRecord] = []

    def _emit(rec: SymposiumRecord) -> None:
        records.append(rec)
        with out_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(asdict(rec), ensure_ascii=False) + "\n")

    # Seed the opening question into the first speaker's native language
    first_lang = "grc" if first_speaker == "eidolon" else "zh"
    t0 = time.time()
    seed_native = mediator.en_to_period(first_lang, seed_topic_en)
    if memory_note_native:
        sep = " " if first_lang == "grc" else ""
        seed_native = f"{memory_note_native}{sep}{seed_native}"
    seed_purity = check_purity(first_lang, seed_native)
    hist[first_speaker].append({"role": "you", "text": seed_native})
    transcript_en.append({"speaker": "seed", "en": seed_topic_en})
    _emit(
        SymposiumRecord(
            session_id=sid,
            turn_index=0,
            timestamp_utc=datetime.now(timezone.utc).isoformat(),
            speaker="seed",
            lang=first_lang,
            text=seed_native,
            thought="",
            voice="seed",
            sources=[],
            steering={},
            translated_for_partner="",
            partner_lang="",
            english_gloss=seed_topic_en,
            thought_english="",
            purity_ok=seed_purity.ok,
            purity_reasons=seed_purity.reasons,
            elapsed_sec=round(time.time() - t0, 2),
        )
    )

    order = ["eidolon", "zhaohun"] if first_speaker == "eidolon" else ["zhaohun", "eidolon"]
    runtimes = {"eidolon": eidolon, "zhaohun": zhaohun}

    for step in range(1, turns + 1):
        speaker = order[(step - 1) % 2]
        partner = "zhaohun" if speaker == "eidolon" else "eidolon"
        rt = runtimes[speaker]

        t1 = time.time()
        shade_turn = rt.respond(hist[speaker], use_rag=use_rag, n_cand=n_cand, force_chan=(force_chan and speaker == "zhaohun"))
        hist[speaker].append({"role": "it", "text": shade_turn.reply})

        # Translate across the Attic <-> Wenyan bridge for the partner
        if speaker == "eidolon":
            partner_text = mediator.grc_to_zh(shade_turn.reply)
            partner_lang = "zh"
        else:
            partner_text = mediator.zh_to_grc(shade_turn.reply)
            partner_lang = "grc"

        en_gloss = mediator.to_english(shade_turn.lang, shade_turn.reply)
        th_gloss = mediator.to_english(shade_turn.lang, shade_turn.thought) if shade_turn.thought else ""
        purity = check_purity(shade_turn.lang, shade_turn.reply)

        hist[partner].append({"role": "you", "text": partner_text})
        transcript_en.append({"speaker": speaker, "en": en_gloss})

        _emit(
            SymposiumRecord(
                session_id=sid,
                turn_index=step,
                timestamp_utc=datetime.now(timezone.utc).isoformat(),
                speaker=speaker,
                lang=shade_turn.lang,
                text=shade_turn.reply,
                thought=shade_turn.thought,
                voice=shade_turn.voice,
                sources=shade_turn.sources,
                steering=shade_turn.steering,
                translated_for_partner=partner_text,
                partner_lang=partner_lang,
                english_gloss=en_gloss,
                thought_english=th_gloss,
                purity_ok=purity.ok,
                purity_reasons=purity.reasons,
                elapsed_sec=round(time.time() - t1, 2),
            )
        )

        # Optional sparing third guest voice (human/mentor at the table)
        if with_guest_every > 0 and step < turns and step % with_guest_every == 0:
            tg = time.time()
            next_speaker = order[step % 2]
            next_lang = "grc" if next_speaker == "eidolon" else "zh"
            guest_native, guest_en = mediator.mentor_guest_note(transcript_en, target_lang=next_lang)
            guest_purity = check_purity(next_lang, guest_native)
            # Append guest's remark to the next speaker's incoming turn
            if hist[next_speaker] and hist[next_speaker][-1]["role"] == "you":
                sep = " " if next_lang == "grc" else ""
                hist[next_speaker][-1]["text"] = hist[next_speaker][-1]["text"] + sep + guest_native
            else:
                hist[next_speaker].append({"role": "you", "text": guest_native})
            transcript_en.append({"speaker": "guest", "en": guest_en})
            _emit(
                SymposiumRecord(
                    session_id=sid,
                    turn_index=step,
                    timestamp_utc=datetime.now(timezone.utc).isoformat(),
                    speaker="guest",
                    lang=next_lang,
                    text=guest_native,
                    thought="",
                    voice="guest",
                    sources=[],
                    steering={},
                    translated_for_partner="",
                    partner_lang="",
                    english_gloss=guest_en,
                    thought_english="",
                    purity_ok=guest_purity.ok,
                    purity_reasons=guest_purity.reasons,
                    elapsed_sec=round(time.time() - tg, 2),
                )
            )

    return out_path, records
