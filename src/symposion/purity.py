"""Pre-cutoff temporal quarantine and linguistic purity gates for Eidolon (grc <=610) and Zhaohun (zh <=1279)."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Iterable

# Pre-610 Greek quarantine leaks (from nekyia/train/leak_check.py + modern markers)
GRC_LEAKS: dict[str, re.Pattern[str]] = {
    "Λειψίᾳ": re.compile(r"Λειψί"),
    "Εὐσταθίου": re.compile(r"Εὐσταθίου"),
    "Σούδα": re.compile(r"Σούδα|Σουΐδα|Σουίδα"),
    "Τζέτζης": re.compile(r"Τζέτζ"),
    "Μωάμεθ": re.compile(r"Μωάμεθ"),
    "Τούρκ": re.compile(r"Τούρκ|Ὀθωμαν"),
    "Ἀμερικ": re.compile(r"Ἀμερικ"),
    "modern_grk_particle": re.compile(r"(?:^|\s)(?:θα|δεν|να|είναι|από|στην|στον|μετάφραση)(?:\s|$)"),
}

# Pre-1279 Chinese quarantine leaks (post-Song dynasties, people, modern Mandarin)
ZH_LEAKS: dict[str, re.Pattern[str]] = {
    "post_1279_dynasty": re.compile(r"明太祖|洪武|永樂|崇禎|大明|清朝|康熙|乾隆|嘉慶|道光|光緒|民國|共和國"),
    "post_1279_figures": re.compile(r"王陽明|利瑪竇|曹雪芹|紅樓夢|四庫全書|永樂大典|紫禁城|鴉片戰爭"),
    "modern_mandarin": re.compile(r"我們|你們|他們|這個|那個|什麼|怎麼|為什麼|因為|所以然?但是|人工智能|電腦|機器|模型|程序|算法|數據|網站"),
}

_ZH_MARKS = re.compile(r"[？！，、；：．,;:!?.\u2026—–\-]")
_ZH_DROP = re.compile(r"[「」『』《》〈〉（）()\[\]【】“”‘’\"'\s]")
_LATIN_OR_DIGIT = re.compile(r"[A-Za-z0-9]")

_S2T_CACHE = None


def _s2t():
    global _S2T_CACHE
    if _S2T_CACHE is None:
        try:
            import opencc

            _S2T_CACHE = opencc.OpenCC("s2t").convert
        except Exception:
            _S2T_CACHE = lambda x: x
    return _S2T_CACHE


def clean_zh(text: str) -> str:
    """Normalize Classical Chinese turn to traditional chars with 。-only judou punctuation."""
    text = text.strip()
    if not text:
        return ""
    text = _s2t()(text)
    text = _ZH_DROP.sub("", text)
    text = _ZH_MARKS.sub("。", text)
    text = re.sub(r"。+", "。", text).lstrip("。")
    if text and not text.endswith("。"):
        text += "。"
    return text


def clean_grc(text: str) -> str:
    """Normalize Ancient Greek turn (NFC polytonic, single line, trimmed whitespace)."""
    text = unicodedata.normalize("NFC", text.strip())
    text = re.sub(r"\s+", " ", text)
    return text


def polytonic_ratio(text: str) -> float:
    """Share of Greek letters carrying polytonic/extended diacritics (U+1F00..U+1FFF or accented)."""
    letters = [c for c in text if ("\u0370" <= c <= "\u03ff") or ("\u1f00" <= c <= "\u1fff")]
    if not letters:
        return 0.0
    poly = [c for c in letters if "\u1f00" <= c <= "\u1fff"]
    return len(poly) / len(letters)


def has_ngram_loop(tokens: Iterable[str], n: int = 4) -> bool:
    seq = list(tokens)
    if len(seq) < n * 2:
        return False
    seen: set[tuple[str, ...]] = set()
    for i in range(len(seq) - n + 1):
        g = tuple(seq[i : i + n])
        if g in seen:
            return True
        seen.add(g)
    return False


@dataclass
class PurityReport:
    ok: bool
    lang: str
    reasons: list[str]
    polytonic: float = 0.0


def check_purity(lang: str, text: str) -> PurityReport:
    """Strict period-language purity check before a turn enters a shade's prompt or Afterlife store."""
    reasons: list[str] = []
    cleaned = text.strip()
    if not cleaned:
        return PurityReport(ok=False, lang=lang, reasons=["empty"])

    if _LATIN_OR_DIGIT.search(cleaned):
        reasons.append("contains_latin_or_digits")

    if lang == "grc":
        for name, rx in GRC_LEAKS.items():
            if rx.search(cleaned):
                reasons.append(f"leak:{name}")
        pr = polytonic_ratio(cleaned)
        if len(cleaned.split()) >= 5 and pr < 0.05:
            reasons.append(f"low_polytonic:{pr:.3f}")
        if has_ngram_loop(cleaned.split(), n=4):
            reasons.append("4gram_loop")
        return PurityReport(ok=not reasons, lang=lang, reasons=reasons, polytonic=pr)

    if lang == "zh":
        for name, rx in ZH_LEAKS.items():
            if rx.search(cleaned):
                reasons.append(f"leak:{name}")
        cjk = [c for c in cleaned if "\u4e00" <= c <= "\u9fff" or "\u3400" <= c <= "\u4dbf"]
        if len(cjk) < 2:
            reasons.append("too_few_cjk_chars")
        if has_ngram_loop(cjk, n=6):
            reasons.append("6char_loop")
        return PurityReport(ok=not reasons, lang=lang, reasons=reasons)

    return PurityReport(ok=False, lang=lang, reasons=[f"unsupported_lang:{lang}"])
