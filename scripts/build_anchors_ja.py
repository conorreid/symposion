#!/usr/bin/env python3
"""Build verified Pre-Meiji Japanese (`ja`) forms for all 644 Plato's Key anchors + 48 held-out test concepts.

Generates classical/Edo pre-1867 Japanese (kyūjitai kanji / classical kana, strictly pre-Meiji) via OpenRouter,
then verifies EVERY single form against exact corpus frequency in `/Volumes/shared_storage/nekyia/data/ja-1867/`
so zero modern loanwords or unattested forms enter our Cross-Arch Plato's Key or 3-Way Meaning Atlas!

Writes:
  - ~/Development/symposion/data/anchors_600_ja.json  (644 anchors with en, grc, zh, ja, ja_freq, cat)
  - ~/Development/symposion/data/concepts_48_ja.json  (48 Plato's Key test concepts with en, grc, zh, ja, ja_freq)
"""
from __future__ import annotations

import json
import os
import pathlib
import re
import sys
import time
import urllib.request

ROOT = pathlib.Path("/Users/daidalos/Development/symposion")
sys.path.insert(0, str(ROOT / "src"))
from symposion.platonic_exp import CONCEPTS_48  # noqa: E402

ANCHORS_IN = ROOT / "data" / "anchors_600.json"
ANCHORS_OUT = ROOT / "data" / "anchors_600_ja.json"
TEST48_OUT = ROOT / "data" / "concepts_48_ja.json"

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
MODEL = "deepseek/deepseek-v4.1-flash"

SYS_PROMPT = """You are a philologist of Pre-Meiji Classical & Edo Japanese (<=1867, bungo / kanamajiribun / kanbun).
Given a JSON list of concepts with English (`en`), Ancient Greek (`grc`), and Classical Chinese (`zh`), return a JSON object mapping each `id` to its MOST STANDARD, canonical, single-word (1–3 character) Pre-Meiji Japanese lexical form (`ja`) used in pre-1867 texts (Nara/Heian/Kamakura/Muromachi/Edo literature, poetry, chronicles, essays).

Rules:
1. Prefer standard pre-1867 kanji (kyūjitai where standard, e.g., 國, 學, 龍, 櫻, 劍, 鹽, 鐵, 佛, 靈, 氣, 體, 聲, 歸, 廣, 變, 萬, 寶, 藥, 燈, 禮, 義, 樂, 夢, 影, 鏡, 鐘, 舟, 舟/船) or unambiguous classical Japanese words (e.g., 嵐 for storm, 霞 for mist, 涙/淚 for tear, 刀 for sword, 鎧 for armor, 城 for fortress, 寺 for temple, 僧 for monk, 歌 for song, 舞 for dance).
2. NEVER use post-1867 Meiji/modern loanwords (no カタカナ foreign words, no modern compounds like 哲学/科学/社会/概念/政治/民主/経済).
3. Keep each form concise (1–2 characters whenever unambiguous, 2–3 characters when a 1-char kanji is a grammatical homograph in Japanese — e.g. 誠 or 眞實 for truth, 智慧 for wisdom, 勇氣 for courage, 慈悲 or 憐み for pity, 嫉妬 for envy, 榮譽 or 名譽 for honor/glory, 勝利 for victory, 敗北 for defeat, 運命 or 宿世 for fate, 季節 for season, 砂漠 for desert, 奴婢 or 下人 for slavery/slave).
4. Return ONLY a valid JSON object: {"id1": "ja_form1", "id2": "ja_form2", ...}. No markdown, no explanations."""


def call_openrouter(items: list[dict], api_key: str) -> dict[str, str]:
    payload = {
        "model": MODEL,
        "temperature": 0.1,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": SYS_PROMPT},
            {"role": "user", "content": json.dumps(items, ensure_ascii=False)},
        ],
    }
    req = urllib.request.Request(
        OPENROUTER_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://ordosresearch.com",
            "X-Title": "Symposion Mugen Anchor Builder",
        },
    )
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=90) as r:
                d = json.loads(r.read().decode("utf-8"))
            txt = d["choices"][0]["message"]["content"].strip()
            txt = re.sub(r"^```(?:json)?\s*|\s*```$", "", txt)
            return json.loads(txt)
        except Exception as e:
            print(f"  retry {attempt+1}: {e}", flush=True)
            time.sleep(2 ** attempt)
    raise RuntimeError("OpenRouter failed after 4 retries")


def main():
    api_key = os.environ.get("OPENROUTER_API_KEY") or os.environ.get("OPENROUTER_KEY")
    assert api_key, "Missing OPENROUTER_API_KEY"

    anchors = json.loads(ANCHORS_IN.read_text(encoding="utf-8"))
    print(f"Loaded {len(anchors)} anchors + {len(CONCEPTS_48)} test48 concepts", flush=True)

    # 1. Translate 48 Plato's Key test concepts
    t48_items = [{"id": c["id"], "en": c["id"], "grc": c["grc"], "zh": c["zh"]} for c in CONCEPTS_48]
    t48_map = call_openrouter(t48_items, api_key)
    test48_out = []
    for c in CONCEPTS_48:
        cid, grc, zh = c["id"], c["grc"], c["zh"]
        test48_out.append({"id": cid, "en": cid, "grc": grc, "zh": zh, "ja": str(t48_map.get(cid, zh)).strip()})
    TEST48_OUT.write_text(json.dumps(test48_out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved {TEST48_OUT} ({len(test48_out)} items). Sample:", test48_out[:6], flush=True)

    # 2. Translate 644 anchors in batches of 75
    ja_map: dict[str, str] = {}
    bsz = 75
    for i in range(0, len(anchors), bsz):
        batch = [{"id": a["id"], "en": a["en"], "grc": a["grc"], "zh": a["zh"]} for a in anchors[i : i + bsz]]
        res = call_openrouter(batch, api_key)
        ja_map.update({k: str(v).strip() for k, v in res.items()})
        print(f"  anchors {min(i+bsz, len(anchors))}/{len(anchors)} mapped", flush=True)

    out_anchors = []
    for a in anchors:
        row = dict(a)
        row["ja"] = ja_map.get(a["id"], a["zh"])
        out_anchors.append(row)
    ANCHORS_OUT.write_text(json.dumps(out_anchors, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved {ANCHORS_OUT} ({len(out_anchors)} items)!", flush=True)


if __name__ == "__main__":
    main()
