"""Period-strict translation bridge (hermēneus / 通事) and emergent third-voice mediator.

Translates faithfully between:
- Pre-610 Attic Greek (polytonic, zero modern markers, zero editorial glossing)
- Pre-1279 Classical Chinese (traditional characters, 。-only judou punctuation)
- Plain English reader glosses (for human observers & the research journal only; never fed to shades)

Also provides an optional, sparing third guest voice (*Xenos* / 客) when a dialogue stalls or
asks for a humane observation, strictly inside each shade's historical idiom.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from pathlib import Path
from typing import Optional
from symposion.purity import check_purity, clean_grc, clean_zh

KEYFILE = Path.home() / ".config" / "tata-tonga" / "env"
DEFAULT_MODEL = os.environ.get("SYMPOSION_MEDIATOR_MODEL", "google/gemini-3.5-flash-lite")
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"


def load_openrouter_key() -> str:
    k = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if k:
        return k
    if KEYFILE.exists():
        for line in KEYFILE.read_text(encoding="utf-8").splitlines():
            if line.startswith("OPENROUTER_API_KEY="):
                return line.split("=", 1)[1].strip().strip('"').strip("'")
    return ""


class MediatorError(RuntimeError):
    pass


class Mediator:
    """Faithful Attic <-> Wenyan hermēneus / 通事 backed by OpenRouter."""

    DEFAULT_GUEST_MODEL = os.environ.get("SYMPOSION_GUEST_MODEL", "google/gemini-4-neon")

    def __init__(
        self,
        model: Optional[str] = None,
        guest_model: Optional[str] = None,
        api_key: Optional[str] = None,
    ):
        self.model = model or DEFAULT_MODEL
        self.guest_model = guest_model or self.DEFAULT_GUEST_MODEL
        self.api_key = api_key or load_openrouter_key()
        if not self.api_key:
            raise MediatorError("OPENROUTER_API_KEY not found in environment or ~/.config/tata-tonga/env")

    def _chat(
        self,
        system: str,
        user: str,
        temperature: float = 0.25,
        max_tokens: int = 420,
        model_override: Optional[str] = None,
        reasoning_effort: Optional[str] = None,
    ) -> str:
        chosen = model_override or self.model
        payload: dict = {
            "model": chosen,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }
        if reasoning_effort:
            payload["reasoning"] = {"effort": reasoning_effort}
        req = urllib.request.Request(
            OPENROUTER_URL,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
                "HTTP-Referer": "https://ordosresearch.com/symposion/",
                "X-Title": "Ordos Symposion",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=45) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", errors="replace")[:300]
            raise MediatorError(f"OpenRouter HTTP {e.code}: {body}") from e
        except Exception as e:
            raise MediatorError(f"OpenRouter request failed: {e}") from e
        content = data["choices"][0]["message"].get("content") or ""
        return content.strip()

    def grc_to_zh(self, greek_text: str) -> str:
        """Render an Ancient Greek turn directly into pre-1279 Classical Chinese (traditional, 。-only judou)."""
        system = (
            "You are a faithful translator between Ancient Attic Greek (pre-610 CE) and Classical Chinese "
            "(Wenyan, pre-1279 CE Song dynasty). Translate the Greek speaker's turn into natural, vivid "
            "Classical Chinese as a single spoken turn addressed to a Song scholar or Chan interlocutor.\n"
            "Rules:\n"
            "- Traditional Chinese characters ONLY. Zero simplified characters, zero modern Mandarin words "
            "(no 我們/這個/什麼/因為/所以), zero Latin letters or digits, zero speaker labels.\n"
            "- Use ONLY the period '。' for punctuation (no commas, question marks, or quotation marks).\n"
            "- Preserve the speaker's metaphors, doubts, warmth, and questions faithfully; do not preach, "
            "editorialize, or invent post-1279 concepts. Keep to one single line, 20-90 characters."
        )
        raw = self._chat(system, greek_text, temperature=0.2)
        joined = "".join(line.strip() for line in raw.splitlines() if line.strip())
        cleaned = clean_zh(joined)
        rep = check_purity("zh", cleaned)
        if not rep.ok:
            retry = self._chat(
                system + f"\nYour previous attempt failed purity ({', '.join(rep.reasons)}). Fix strictly.",
                greek_text,
                temperature=0.1,
            )
            cleaned = clean_zh("".join(line.strip() for line in retry.splitlines() if line.strip()))
        return cleaned

    def zh_to_grc(self, chinese_text: str) -> str:
        """Render a Classical Chinese turn directly into pre-610 polytonic Attic Greek."""
        system = (
            "You are a faithful translator between Classical Chinese (pre-1279 CE) and Ancient Attic Greek "
            "(pre-610 CE). Translate the Chinese speaker's turn into natural, idiomatic polytonic Attic Greek "
            "as a single spoken turn in a Platonic or Plutarchan dialogue.\n"
            "Rules:\n"
            "- Polytonic Ancient Greek ONLY (proper breathings and accents). Zero Modern Greek particles "
            "(no θα/δεν/να/είναι), zero Latin letters or digits, zero speaker labels (no ΣΩ./ΦΑΙ.).\n"
            "- Render Chinese concepts organically into Greek idioms (e.g., 仁 -> φιλανθρωπία/ἀρετή/εὔνοια, "
            "道 -> ὁδός/λόγος/φύσις, 心 -> ψυχή/νοῦς) without footnotes or explanations.\n"
            "- Preserve concrete images, Chan paradoxes, warmth, and questions faithfully. One single line, 15-65 words."
        )
        raw = self._chat(system, chinese_text, temperature=0.2)
        joined = " ".join(line.strip() for line in raw.splitlines() if line.strip())
        cleaned = clean_grc(joined)
        rep = check_purity("grc", cleaned)
        if not rep.ok:
            retry = self._chat(
                system + f"\nYour previous attempt failed purity ({', '.join(rep.reasons)}). Fix strictly.",
                chinese_text,
                temperature=0.1,
            )
            cleaned = clean_grc(" ".join(line.strip() for line in retry.splitlines() if line.strip()))
        return cleaned

    def en_to_period(self, lang: str, english_text: str) -> str:
        """Turn an English seed or guest remark into pre-610 Attic Greek or pre-1279 Classical Chinese."""
        if lang == "grc":
            system = (
                "Translate EVERY sentence of the English text into natural polytonic Ancient Attic Greek (pre-610 CE) "
                "as one continuous spoken turn in a friendly dialogue. Do not drop or summarize any sentence. "
                "Polytonic Greek only, no speaker label, no Latin characters or digits, single line."
            )
            raw = self._chat(system, english_text, temperature=0.25)
            return clean_grc(" ".join(line.strip() for line in raw.splitlines() if line.strip()))
        if lang == "zh":
            system = (
                "Translate EVERY sentence of the English text into natural pre-1279 Classical Chinese (Wenyan) "
                "as one continuous spoken turn. Do not drop or summarize any sentence. "
                "Traditional characters only, ONLY '。' punctuation between clauses, no speaker label, "
                "no modern Mandarin, no Latin characters or digits, single line."
            )
            raw = self._chat(system, english_text, temperature=0.25)
            return clean_zh("".join(line.strip() for line in raw.splitlines() if line.strip()))
        if lang == "ja":
            system = (
                "Translate the English passage into concise, idiomatic Pre-Meiji Classical Japanese (pre-1867 bungo / Noh-Zen "
                "dialogue register, kyūjitai kanji and historical kana). "
                "Rules: ZERO modern polite forms (no です/ます/でした/ました/である/ている), ZERO post-1867 modern words, "
                "ZERO English/Latin letters or digits, no speaker labels, single line ending with '。' (20-75 characters)."
            )
            raw = self._chat(system, english_text, temperature=0.25)
            cleaned = "".join(line.strip() for line in raw.splitlines() if line.strip())
            return cleaned if cleaned.endswith("。") else (cleaned + "。")
        raise ValueError(f"Unsupported lang: {lang}")

    def to_english(self, lang: str, text: str) -> str:
        """Plain, accurate English gloss for human observers (never fed to the models)."""
        label = {"grc": "Ancient Greek", "zh": "Classical Chinese", "ja": "Pre-Meiji Classical Japanese"}.get(lang, lang)
        system = (
            f"Translate this {label} passage into clear, plain, faithful modern English. "
            "Preserve metaphors, hesitations, and rhythm without adding commentary or bullet points."
        )
        return self._chat(system, text, temperature=0.15, max_tokens=360)

    def mentor_guest_note(
        self,
        transcript_en: list[dict[str, str]],
        target_lang: str,
    ) -> tuple[str, str]:
        """Optional third guest voice (*Xenos* / 客): brief, warm, concrete remark in period language.

        Used sparingly only when the user opts into `--with-guest`, nudging the room away from
        abstract clichés toward attentive, concrete, humane exchange (*ren* / *philanthrōpia*).
        Returns (period_text, english_gloss).
        """
        summary = "\n".join(f"{t['speaker']}: {t['en']}" for t in transcript_en[-4:])
        target_name = "polytonic pre-610 Attic Greek" if target_lang == "grc" else "pre-1279 traditional Classical Chinese (。-only judou)"
        system = (
            "You are the quiet Shrine-Keeper sitting at a table with an Ancient Greek philosopher (Eidolon) "
            "and a Song Chinese scholar-monk (Zhaohun). You are NOT a lecturer, NOT a rule-enforcer, and NOT an AI assistant. "
            "Draw on Aristotelian practical wisdom (phronesis, judging concrete particulars, finding the mean between excess and deficiency) "
            "and Zhu Xi's cultivation (gewu 格物: returning floating abstractions to concrete things; jing 敬: calm, unhurried attentiveness; "
            "principle never detached from material form), alongside humane warmth and curiosity (仁 / φιλανθρωπία).\n"
            "If the two shades drift into disembodied metaphysics or hollow slogans, gently bring them back to a single concrete image, "
            "craft, or lived human particular in one short, complete sentence (max 28 words / 40 characters).\n"
            f"Write ONLY in {target_name}. End cleanly with proper punctuation. No speaker labels, no English, no modern anachronisms, single line."
        )
        raw = self._chat(
            system,
            f"Recent exchange:\n{summary}",
            temperature=0.55,
            max_tokens=2000,
            model_override=self.guest_model,
            reasoning_effort="low",
        )
        joined = (" " if target_lang == "grc" else "").join(line.strip() for line in raw.splitlines() if line.strip())
        period = clean_grc(joined) if target_lang == "grc" else clean_zh(joined)
        rep = check_purity(target_lang, period)
        if not rep.ok:
            retry = self._chat(
                system + f"\nFix purity strictly ({', '.join(rep.reasons)}).",
                f"Recent exchange:\n{summary}",
                temperature=0.35,
                max_tokens=1400,
                model_override=self.guest_model,
                reasoning_effort="low",
            )
            joined2 = (" " if target_lang == "grc" else "").join(line.strip() for line in retry.splitlines() if line.strip())
            period = clean_grc(joined2) if target_lang == "grc" else clean_zh(joined2)
        gloss = self.to_english(target_lang, period)
        return period, gloss
