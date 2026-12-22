"""Pilot: Atlas of Civilizational Meaning Graphs (692 Pre-Modern Concepts).

Extracts unified subject-final representations (no trailing punctuation, 50% and 75% depth)
plus unigram log-probability (corpus frequency proxy) across:
  - Akhilleus (324M, Ancient Greek <= 610 CE, 0% synthetic)
  - Dongpo    (306M, Classical Chinese <= 1279 CE, 0% synthetic)
  - ChronoGPT-1999 (1.55B 52L U-Net NanoGPT, English <= 1999)

Computes parameter-free per-concept RSM row correlation (concept universality),
top-15 k-NN graph overlap (Jaccard@15), exact top-8 semantic neighbors per civilization,
category-level universality ranking, and frequency-filtered Most Platonic vs. Most Rewired lists.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from symposion.cross_arch_chronogpt import en_word, load_chronogpt
from symposion.platonic_exp import HEADERS
from symposion.platos_key_base_replication import get_all_24_pairs
from symposion.platos_key_latin import KEY_FRAMES_ALL
from symposion.rank_scaling_exp import DEFAULT_LEXICON
from symposion.zero_synthetic_control import resolve_zero_synth

ROOT = Path(__file__).resolve().parents[2]
OUT_PATH = ROOT / "sessions" / "exp14_meaning_atlas" / "atlas_pilot_692.json"


def build_692_concepts() -> list[dict[str, str]]:
    anc = json.loads(DEFAULT_LEXICON.read_text(encoding="utf-8"))
    concepts = [{"id": a["id"], "en": a["en"], "grc": a["grc"], "zh": a["zh"], "cat": a["cat"]} for a in anc]
    seen = {c["id"] for c in concepts}
    for p in get_all_24_pairs():
        for side in ("a", "b"):
            it = p[side]
            if it["id"] not in seen:
                concepts.append({
                    "id": it["id"],
                    "en": en_word(it["id"]).lower(),
                    "grc": it["grc"],
                    "zh": it["zh"],
                    "cat": "core_48_pairs",
                })
                seen.add(it["id"])
    return concepts


def extract_qwen_atlas(
    lang: str, model_id: str, subfolder: str, concepts: list[dict[str, str]], batch_size: int = 32
) -> dict[str, Any]:
    dev = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    kw = {"subfolder": subfolder} if subfolder else {}
    tok = AutoTokenizer.from_pretrained(model_id, **kw)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float32, **kw).to(dev).eval()
    n_layers = model.config.num_hidden_layers
    l50 = max(1, round(n_layers * 0.50))
    l75 = max(1, round(n_layers * 0.75))
    hdr = HEADERS[lang]
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    # Prefix before the target word (for frequency proxy: log P(word | frame_prefix))
    prefix_str = hdr + ("Περὶ " if lang == "grc" else "論")
    prefix_ids = tok.encode(prefix_str, add_special_tokens=False)
    p_len = len(prefix_ids)

    id_lists = [tok.encode(hdr + KEY_FRAMES_ALL[lang](c[lang]), add_special_tokens=False) for c in concepts]
    h50_all, h75_all = [], []
    logp_all, ntok_all = [], []

    for start in range(0, len(id_lists), batch_size):
        chunk = id_lists[start : start + batch_size]
        max_len = max(len(s) for s in chunk)
        B = len(chunk)
        inp = torch.full((B, max_len), pad_id, dtype=torch.long, device=dev)
        mask = torch.zeros((B, max_len), dtype=torch.long, device=dev)
        last_pos = torch.zeros(B, dtype=torch.long, device=dev)
        for bi, s in enumerate(chunk):
            inp[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
            mask[bi, : len(s)] = 1
            last_pos[bi] = len(s) - 1
        with torch.no_grad():
            out = model(input_ids=inp, attention_mask=mask, output_hidden_states=True)
        b_idx = torch.arange(B, device=dev)
        h50_all.append(out.hidden_states[l50][b_idx, last_pos, :].float().cpu().numpy())
        h75_all.append(out.hidden_states[l75][b_idx, last_pos, :].float().cpu().numpy())

        logits = out.logits.float()
        for bi, s in enumerate(chunk):
            w_len = max(1, len(s) - p_len)
            lsm = F.log_softmax(logits[bi, p_len - 1 : len(s) - 1], dim=-1)
            tgt = inp[bi, p_len : len(s)]
            # Total word log-prob (better frequency proxy than mean per subword!)
            logp_all.append(float(lsm[torch.arange(len(tgt), device=dev), tgt].sum().item()))
            ntok_all.append(w_len)

    del model
    if dev == "mps":
        torch.mps.empty_cache()
    return {
        "50%": np.concatenate(h50_all, axis=0),
        "75%": np.concatenate(h75_all, axis=0),
        "word_logp": np.array(logp_all, dtype=np.float32),
        "word_ntok": np.array(ntok_all, dtype=np.int32),
    }


def extract_chrono_atlas(concepts: list[dict[str, str]], batch_size: int = 32) -> dict[str, Any]:
    dev = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    model, tok = load_chronogpt(dev)
    n_layers = len(model.blocks)
    l50 = max(1, round(n_layers * 0.50)) - 1
    l75 = max(1, round(n_layers * 0.75)) - 1
    pad_id = tok.eos_token_id
    prefix_ids = tok.encode("On", add_special_tokens=False)
    p_len = len(prefix_ids)

    id_lists = [tok.encode(f"On {c['en']}", add_special_tokens=False) for c in concepts]
    h50_all, h75_all = [], []
    logp_all, ntok_all = [], []

    for start in range(0, len(id_lists), batch_size):
        chunk = id_lists[start : start + batch_size]
        max_len = max(len(s) for s in chunk)
        B = len(chunk)
        inp = torch.full((B, max_len), pad_id, dtype=torch.long, device=dev)
        last_pos = [len(s) - 1 for s in chunk]
        for bi, s in enumerate(chunk):
            inp[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
        with torch.no_grad():
            logits, layer_outs = model(inp)
        h50 = layer_outs[l50].float().cpu()
        h75 = layer_outs[l75].float().cpu()
        h50_all.append(np.stack([h50[bi, last_pos[bi]].numpy() for bi in range(B)], axis=0))
        h75_all.append(np.stack([h75[bi, last_pos[bi]].numpy() for bi in range(B)], axis=0))

        logits_f = logits.float()
        for bi, s in enumerate(chunk):
            lsm = F.log_softmax(logits_f[bi, p_len - 1 : len(s) - 1], dim=-1)
            tgt = inp[bi, p_len : len(s)]
            logp_all.append(float(lsm[torch.arange(len(tgt), device=dev), tgt].sum().item()))
            ntok_all.append(len(s) - p_len)

    del model
    if dev == "mps":
        torch.mps.empty_cache()
    return {
        "50%": np.concatenate(h50_all, axis=0),
        "75%": np.concatenate(h75_all, axis=0),
        "word_logp": np.array(logp_all, dtype=np.float32),
        "word_ntok": np.array(ntok_all, dtype=np.int32),
    }


def norm_rsm(X: np.ndarray) -> np.ndarray:
    Xc = X - X.mean(axis=0, keepdims=True)
    Xn = Xc / (np.linalg.norm(Xc, axis=1, keepdims=True) + 1e-8)
    return Xn @ Xn.T


def analyze_pair(
    S_A: np.ndarray, S_B: np.ndarray, concepts: list[dict[str, str]], k_nn: int = 15
) -> dict[str, Any]:
    N = len(concepts)
    row_r = np.zeros(N, dtype=np.float64)
    jacc = np.zeros(N, dtype=np.float64)
    top8_A: list[list[str]] = []
    top8_B: list[list[str]] = []

    for i in range(N):
        mask = np.ones(N, dtype=bool)
        mask[i] = False
        a = S_A[i, mask]
        b = S_B[i, mask]
        row_r[i] = float(np.corrcoef(a, b)[0, 1])

        order_a = np.argsort(-S_A[i])
        order_a = [int(j) for j in order_a if j != i]
        order_b = np.argsort(-S_B[i])
        order_b = [int(j) for j in order_b if j != i]

        na, nb = set(order_a[:k_nn]), set(order_b[:k_nn])
        jacc[i] = len(na & nb) / len(na | nb)
        top8_A.append([concepts[j]["en"] for j in order_a[:8]])
        top8_B.append([concepts[j]["en"] for j in order_b[:8]])

    tri = np.triu_indices(N, k=1)
    global_r = float(np.corrcoef(S_A[tri], S_B[tri])[0, 1])
    return {
        "global_r": round(global_r, 4),
        "row_r": row_r,
        "jacc": jacc,
        "top8_A": top8_A,
        "top8_B": top8_B,
    }


def main() -> None:
    t0 = time.time()
    concepts = build_692_concepts()
    print(f"[AtlasPilot] Extracting 50%/75% meaning spaces for {len(concepts)} pre-modern concepts...", flush=True)

    akh_id, akh_sub = resolve_zero_synth("grc")
    don_id, don_sub = resolve_zero_synth("zh")
    akh = extract_qwen_atlas("grc", akh_id, akh_sub, concepts)
    don = extract_qwen_atlas("zh", don_id, don_sub, concepts)
    chrn = extract_chrono_atlas(concepts)

    # Use 75% depth (semantic peak for all three models) and also record 50%
    S_grc = norm_rsm(akh["75%"])
    S_zh = norm_rsm(don["75%"])
    S_en = norm_rsm(chrn["75%"])

    grc_zh = analyze_pair(S_grc, S_zh, concepts)
    grc_en = analyze_pair(S_grc, S_en, concepts)
    zh_en = analyze_pair(S_zh, S_en, concepts)

    S_grc50, S_zh50, S_en50 = norm_rsm(akh["50%"]), norm_rsm(don["50%"]), norm_rsm(chrn["50%"])
    grc_zh50 = analyze_pair(S_grc50, S_zh50, concepts)

    print(f"\nGlobal 692-concept RSM Pearson r (75%): Akhilleus<->Dongpo={grc_zh['global_r']:+.4f} (50%: {grc_zh50['global_r']:+.4f}) | "
          f"Akhilleus<->Chrono={grc_en['global_r']:+.4f} | Dongpo<->Chrono={zh_en['global_r']:+.4f}", flush=True)

    # Frequency filter: keep well-attested concepts (top 65% word_logp in BOTH Akhilleus and Dongpo!)
    grc_cut = float(np.percentile(akh["word_logp"], 35))
    zh_cut = float(np.percentile(don["word_logp"], 35))
    well_attested = [
        i for i in range(len(concepts))
        if akh["word_logp"][i] >= grc_cut and don["word_logp"][i] >= zh_cut
    ]
    print(f"Well-attested in BOTH Athens & Song China (above 35th pct log-prob in both): {len(well_attested)}/{len(concepts)} concepts", flush=True)

    # Category-level universality ranking (Akhilleus <-> Dongpo)
    by_cat: dict[str, list[float]] = {}
    for i in well_attested:
        by_cat.setdefault(concepts[i]["cat"], []).append(float(grc_zh["row_r"][i]))
    print("\n=== CATEGORY UNIVERSALITY (Akhilleus <=610 <-> Dongpo <=1279, well-attested) ===")
    for cat, vals in sorted(by_cat.items(), key=lambda kv: -np.mean(kv[1])):
        print(f"  {cat:20s} (n={len(vals):2d}): mean concept r = {np.mean(vals):+.4f} (median {np.median(vals):+.4f})")

    # Top 20 Most Platonic (Universal) well-attested concepts
    ranked = sorted(well_attested, key=lambda i: -grc_zh["row_r"][i])
    print("\n=== TOP 20 MOST PLATONIC / UNIVERSAL CONCEPTS (Athens <=610 <-> Song China <=1279) ===")
    for i in ranked[:20]:
        c = concepts[i]
        print(f"  r={grc_zh['row_r'][i]:+.3f} J@15={grc_zh['jacc'][i]:.2f} | {c['en']:13s} ({c['grc']:12s} / {c['zh']}) | "
              f"GRC: {', '.join(grc_zh['top8_A'][i][:5])} || ZH: {', '.join(grc_zh['top8_B'][i][:5])}")

    print("\n=== TOP 20 MOST CULTURALLY REWIRED CONCEPTS (well-attested in BOTH Athens & Song China!) ===")
    for i in reversed(ranked[-20:]):
        c = concepts[i]
        print(f"  r={grc_zh['row_r'][i]:+.3f} J@15={grc_zh['jacc'][i]:.2f} | {c['en']:13s} ({c['grc']:12s} / {c['zh']}) | "
              f"GRC: {', '.join(grc_zh['top8_A'][i][:5])} || ZH: {', '.join(grc_zh['top8_B'][i][:5])}")

    # Save full structured atlas JSON for inspection & future visualization
    entries = []
    for i, c in enumerate(concepts):
        entries.append({
            **c,
            "well_attested": i in set(well_attested),
            "grc_logp": round(float(akh["word_logp"][i]), 2),
            "zh_logp": round(float(don["word_logp"][i]), 2),
            "en_logp": round(float(chrn["word_logp"][i]), 2),
            "r_grc_zh": round(float(grc_zh["row_r"][i]), 4),
            "r_grc_en": round(float(grc_en["row_r"][i]), 4),
            "r_zh_en": round(float(zh_en["row_r"][i]), 4),
            "jacc15_grc_zh": round(float(grc_zh["jacc"][i]), 3),
            "nn_grc": grc_zh["top8_A"][i],
            "nn_zh": grc_zh["top8_B"][i],
            "nn_en": grc_en["top8_B"][i],
        })

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps({
        "n_concepts": len(concepts),
        "n_well_attested": len(well_attested),
        "elapsed_s": round(time.time() - t0, 1),
        "global_r_75": {"grc_zh": grc_zh["global_r"], "grc_en": grc_en["global_r"], "zh_en": zh_en["global_r"]},
        "global_r_50": {"grc_zh": grc_zh50["global_r"]},
        "entries": entries,
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[AtlasPilot] Saved -> {OUT_PATH} ({round(time.time() - t0, 1)}s)", flush=True)


if __name__ == "__main__":
    main()
