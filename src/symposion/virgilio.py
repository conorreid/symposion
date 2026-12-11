"""Virgilio (<=1450 CE Latin / Trecento Italian) runtime and Three-Shrine Triangle runner (Experiment #10).

Seats three strictly time-quarantined Nekyia civilizations around one table:
  1. Eidolon  (Ancient Greek, <=610 CE, 975M)
  2. Zhaohun  (Classical Chinese, <=1279 CE, 1.36B)
  3. Virgilio (Trecento Italian `Discepolo./Maestro.` or Medieval Latin `A./M.`, <=1450 CE, 894M)

Tracks triangular conceptual translation:
  Greek -> Classical Chinese -> Trecento Italian -> Greek (2 full loops = 6 turns)
to observe which concepts survive three civilizational translations as human invariants
and which pivot into distinct cultural ontologies.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from symposion.mediator import Mediator
from symposion.purity import clean_grc, clean_zh
from symposion.shades import SHARED_NEKYIA, ShadeRuntime, detect_device

VIRGILIO_PATH = str(SHARED_NEKYIA / "models" / "Virgilio" / "ft-AB50")

# Pre-1450 Italian/Latin leak guard
IT_LEAKS = re.compile(r"\b(America|Colombo|Lutero|stampa|tipografia|Rinascimento|computer|modello|AI)\b", re.I)


def check_it_purity(text: str) -> tuple[bool, list[str]]:
    reasons = []
    if not text.strip():
        return False, ["empty"]
    if re.search(r"[0-9]", text):
        reasons.append("contains_digits")
    if IT_LEAKS.search(text):
        reasons.append("post_1450_leak")
    return not reasons, reasons


class VirgilioRuntime:
    """In-process loader for Nekyia Virgilio (894M Qwen3ForCausalLM, <=1450 CE; defaults to Latin)."""

    def __init__(self, model_path: str = VIRGILIO_PATH, lang: str = "la", device: Optional[str] = None):
        self.shade = "virgilio"
        self.lang = lang  # "la" (Medieval/Classical Latin, primary corpus) or "it" (Trecento Italian)
        self.device = device or detect_device()
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        dtype = torch.bfloat16 if self.device == "cuda" else (torch.float16 if self.device == "mps" else torch.float32)
        self.model = AutoModelForCausalLM.from_pretrained(model_path, dtype=dtype).to(self.device).eval()

    @torch.no_grad()
    def _lp(self, prefix: str, ans: str) -> float:
        p = self.tokenizer.encode(prefix, add_special_tokens=False)
        r = self.tokenizer.encode(" " + ans, add_special_tokens=False)
        if not r:
            return -99.0
        x = torch.tensor([p + r], device=self.device)
        lg = self.model(input_ids=x).logits[0, len(p) - 1 : -1].float().log_softmax(-1)
        return lg.gather(1, torch.tensor(r, device=self.device)[:, None]).mean().item()

    @torch.no_grad()
    def respond(self, history: list[dict[str, str]], n_cand: int = 6, max_new_tokens: int = 110, temperature: float = 0.78) -> str:
        if self.lang == "it":
            hdr = "<|doc|> lang=it date=1300..1350 id=chat source=ovi genre=dialogue\n"
            you_lbl, it_lbl = "Discepolo.", "Maestro."
            base_qs = ["Che cosa è amore?", "Che cosa è l'anima?", "Come dee l'uomo vivere per essere savio?"]
        else:
            hdr = "<|doc|> lang=la date=1250..1280 id=chat source=scta genre=dialogue\n"
            you_lbl, it_lbl = "A.", "M."
            base_qs = ["Quid est iustitia?", "Quid est amicitia?", "Quid est animus?"]

        recent = history[-6:]
        q = next((h["text"].strip() for h in reversed(recent) if h["role"] == "you"), "")
        turns = "".join(f"{you_lbl if h['role'] == 'you' else it_lbl} {h['text'].strip()}\n" for h in recent)
        prompt = hdr + turns + it_lbl
        ids = self.tokenizer(prompt, return_tensors="pt", add_special_tokens=False).input_ids.to(self.device)
        nl = self.tokenizer.encode("\n", add_special_tokens=False)[-1]
        out = self.model.generate(
            ids.repeat(n_cand, 1),
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=temperature,
            top_p=0.95,
            repetition_penalty=1.12,
            eos_token_id=[nl, self.tokenizer.eos_token_id],
            pad_token_id=self.tokenizer.pad_token_id,
        )
        cands = []
        for o in out:
            txt = self.tokenizer.decode(o[ids.shape[1] :], skip_special_tokens=True).split("\n")[0].strip()
            if len(txt.split()) >= 7:
                cands.append(txt)
        if not cands:
            return self.tokenizer.decode(out[0][ids.shape[1] :], skip_special_tokens=True).split("\n")[0].strip()
        best = max(
            cands,
            key=lambda c: self._lp(hdr + f"{you_lbl} {q}\n{it_lbl}", c)
            - sum(self._lp(hdr + f"{you_lbl} {bq}\n{it_lbl}", c) for bq in base_qs) / len(base_qs),
        )
        return best


def translate_triangle(med: Mediator, src_lang: str, dst_lang: str, text: str) -> str:
    """Faithful period-strict bridge between any pair in {grc (<=610), zh (<=1279), it (<=1450)}."""
    if src_lang == "grc" and dst_lang == "zh":
        return med.grc_to_zh(text)
    if src_lang == "zh" and dst_lang == "grc":
        return med.zh_to_grc(text)
    names = {
        "grc": "polytonic Ancient Attic Greek (pre-610 CE)",
        "zh": "traditional Classical Chinese Wenyan (pre-1279 CE, ONLY '。' punctuation)",
        "la": "classical and medieval Latin (pre-1450 CE, clear prose dialogue, no modern words)",
        "it": "Trecento Italian (1300-1350 CE, in the register of Dante's Convivio and Florentine dialogues, no modern words)",
    }
    system = (
        f"Translate this single spoken turn faithfully from {names[src_lang]} into {names[dst_lang]}. "
        "Preserve metaphors, emotional tone, and philosophical questions accurately. "
        "No speaker labels, no footnotes, no digits, single line."
    )
    raw = med._chat(system, text, temperature=0.2, max_tokens=320)
    joined = (" " if dst_lang != "zh" else "").join(l.strip() for l in raw.splitlines() if l.strip())
    if dst_lang == "grc":
        return clean_grc(joined)
    if dst_lang == "zh":
        return clean_zh(joined)
    return re.sub(r"\s+", " ", joined).strip()


def run_three_shrine_triangle(
    seed_topic_en: str,
    rounds: int = 2,
    out_dir: Path = Path("sessions/exp10_triangle"),
    session_id: str = "triangle_001_love_and_memory",
    virgilio_lang: str = "la",
) -> Path:
    """Run a 3-civilization symposium: Eidolon (grc) -> Zhaohun (zh) -> Virgilio (la/it) x `rounds`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{session_id}.jsonl"
    if out_path.exists():
        out_path.unlink()

    eid = ShadeRuntime("eidolon")
    zhao = ShadeRuntime("zhaohun")
    virg = VirgilioRuntime(lang=virgilio_lang)
    med = Mediator()

    hist = {"eidolon": [], "zhaohun": [], "virgilio": []}
    seed_grc = med.en_to_period("grc", seed_topic_en)
    hist["eidolon"].append({"role": "you", "text": seed_grc})

    def _log(rec: dict) -> None:
        with out_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    _log({"turn": 0, "speaker": "seed", "lang": "grc", "text": seed_grc, "en": seed_topic_en, "purity_ok": True})
    ring = [
        ("eidolon", "grc", "zhaohun", "zh"),
        ("zhaohun", "zh", "virgilio", virgilio_lang),
        ("virgilio", virgilio_lang, "eidolon", "grc"),
    ]
    for _ in range(rounds):
        for sp, sl, nxt, nl in ring:
            turn_num += 1
            t0 = time.time()
            if sp == "eidolon":
                st = eid.respond(hist["eidolon"], use_rag=False, n_cand=4)
                txt, thought = st.reply, st.thought
            elif sp == "zhaohun":
                st = zhao.respond(hist["zhaohun"], use_rag=False, n_cand=4)
                txt, thought = st.reply, st.thought
            else:
                txt = virg.respond(hist["virgilio"], n_cand=6)
                thought = ""

            hist[sp].append({"role": "it", "text": txt})
            bridged = translate_triangle(med, sl, nl, txt)
            hist[nxt].append({"role": "you", "text": bridged})

            if sl in ("grc", "zh"):
                en = med.to_english(sl, txt)
                from symposion.purity import check_purity

                ok = check_purity(sl, txt).ok
            else:
                lbl = "Medieval Latin" if sl == "la" else "Trecento Italian"
                en = med._chat(f"Translate this {lbl} into plain, accurate modern English.", txt, temperature=0.15, max_tokens=260)
                ok, _ = check_it_purity(txt)

            rec = {
                "turn": turn_num,
                "speaker": sp,
                "lang": sl,
                "text": txt,
                "thought": thought,
                "en": en,
                "to_next": nxt,
                "next_lang": nl,
                "bridged": bridged,
                "purity_ok": ok,
                "elapsed_sec": round(time.time() - t0, 2),
            }
            _log(rec)
            print(f"T{turn_num} {sp.upper():8s} [{sl}] pure={ok} ({rec['elapsed_sec']}s): {en[:170]}", flush=True)

    return out_path
