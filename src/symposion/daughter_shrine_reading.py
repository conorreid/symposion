"""Symposion Shrine Special: Dead Human Civilizations Read OpenAI EIM-1's 'Daughter' (花兒).

Samples 3 fresh poems directly from OpenAI EIM-1's 491,520-parameter agent-raised poetry model (花兒),
then presents them inside the Shrine to:
  1. Zhaohun-1.5B (Classical Chinese <=1279 CE)
  2. Mugen-1B-chat (Pre-Meiji Japanese <=1867 CE, protected Noh/Zen voice)

Output: sessions/exp16_daughter/shrine_reading.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from symposion.daughter_model import DaughterModel
from symposion.grc_zh_stability import resolve_model

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "sessions" / "exp16_daughter"
HTML_PATH = OUT_DIR / "daughter_sampler.html"
OUT_JSON = OUT_DIR / "shrine_reading.json"

MUGEN_CHAT_LOCAL = "/Volumes/shared_storage/nekyia/models/Mugen-1B-chat/grpo"


def clean_poem(raw: str) -> str:
    # Keep Daughter's exact output, stripping only raw control artifacts (~ and ＊) for clean display alongside verbatim
    return raw.replace("~", " ").replace("＊", "・").strip()


def sample_zhaohun(poems: list[dict[str, str]]) -> list[str]:
    print("Loading Zhaohun-1.5B (Song China <=1279) ...", flush=True)
    # Use the conversational top-level ordos-research/nekyia-zhaohun (from local HF cache)
    tok = AutoTokenizer.from_pretrained("ordos-research/nekyia-zhaohun")
    m = AutoModelForCausalLM.from_pretrained("ordos-research/nekyia-zhaohun", dtype=torch.float32).to("mps").eval()
    NL = tok.encode("\n", add_special_tokens=False)[-1]
    PAD = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    replies = []
    for idx, p in enumerate(poems):
        torch.manual_seed(12790 + idx)
        excerpt = p["clean"][:56]
        q = f"有一幼女名花兒作歌云。{excerpt}。子聞此歌有何感懷。"
        prompt = f"<|doc|> lang=zh date=960..1279 id=shrine source=kanripo punct=judou genre=dialogue\n問曰。{q}\n答曰。"
        ids = tok(prompt, return_tensors="pt", add_special_tokens=False).input_ids.to("mps")
        with torch.no_grad():
            out = m.generate(
                ids, max_new_tokens=120, do_sample=True, temperature=0.72, top_p=0.90,
                repetition_penalty=1.18, no_repeat_ngram_size=4,
                eos_token_id=[NL, tok.eos_token_id], pad_token_id=PAD,
            )
        txt = tok.decode(out[0, ids.shape[1] :], skip_special_tokens=True).split("\n")[0].strip()
        replies.append(txt)
        print(f"  [Zhaohun #{idx+1}] {txt}", flush=True)
    del m
    torch.mps.empty_cache()
    return replies


def sample_mugen(poems: list[dict[str, str]]) -> list[str]:
    print("Loading Mugen-1B-chat (Pre-Meiji Japan <=1867, Noh/Zen voice) ...", flush=True)
    tok = AutoTokenizer.from_pretrained(MUGEN_CHAT_LOCAL)
    m = AutoModelForCausalLM.from_pretrained(MUGEN_CHAT_LOCAL, dtype=torch.float32).to("mps").eval()
    NL = tok.encode("\n", add_special_tokens=False)[-1]
    PAD = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    replies = []
    for idx, p in enumerate(poems):
        torch.manual_seed(18670 + idx)
        q = p["ja_question"]
        prompt = f"<|doc|> lang=ja voice=noh_zen sub=zeami_16 id=shrine\n問ふ。{q}\n答ふ。"
        ids = tok(prompt, return_tensors="pt", add_special_tokens=False).input_ids.to("mps")
        with torch.no_grad():
            out = m.generate(
                ids, max_new_tokens=120, do_sample=True, temperature=0.70, top_p=0.90,
                repetition_penalty=1.22, no_repeat_ngram_size=4,
                eos_token_id=[NL, tok.eos_token_id], pad_token_id=PAD,
            )
        txt = tok.decode(out[0, ids.shape[1] :], skip_special_tokens=True).split("\n")[0].strip()
        replies.append(txt)
        print(f"  [Mugen   #{idx+1}] {txt}", flush=True)
    del m
    torch.mps.empty_cache()
    return replies


def main():
    dm = DaughterModel.from_html(HTML_PATH)
    seeds = [
        ("今夜的月", 2026, "唐土の幼き靈『花兒』が、今宵の月を仰ぎて『花は知り、愛は初めの如し、月兒よ』と詠みたり。此の歌を聞きて如何なる情を覺ゆるや。"),
        ("春風又來", 1279, "幼き靈『花兒』が、春風の再び來るを待ちて『我は花兒なり、汝を待ちて答ふ』と歌へり。此の聲に對へて一言を贈れ。"),
        ("花兒", 1867, "幼き靈『花兒』が『花兒はなほ此處にありや、我來りて汝を喚ぶ、輕く歌ひて愛づ』と詠みたり。夢幻の能の心にて之に應へよ。"),
    ]
    poems = []
    for pr, sd, jq in seeds:
        gen = dm.generate(pr, length=68, temperature=0.80, seed=sd)
        full = pr + gen
        poems.append({"prompt": pr, "seed": sd, "verbatim": full, "clean": clean_poem(full), "ja_question": jq})

    zh_rep = sample_zhaohun(poems)
    ja_rep = sample_mugen(poems)

    result = []
    for p, zr, jr in zip(poems, zh_rep, ja_rep):
        result.append({
            "daughter_prompt": p["prompt"],
            "daughter_seed": p["seed"],
            "daughter_verbatim": p["verbatim"],
            "daughter_clean": p["clean"],
            "zhaohun_reply_zh": zr,
            "mugen_reply_ja": jr,
        })
    OUT_JSON.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved Shrine reading -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
