"""Adversarial Rigor Controls for Plato's Key Across Zero-Overlap Pre-Modern Models.

Directly runs the four decisive controls requested in adversarial peer review:
  1. Shuffled-Anchor Null Controls (Global Shuffle x 5 seeds AND Within-Category Shuffle x 5 seeds)
     at full rank across all three regimes:
       - Akhilleus (324M, 0% synth) <-> Dongpo (306M, 0% synth)
       - Eidolon-1B/base <-> Zhaohun-1.5B/base
       - ChronoGPT-1999 (1.55B 52L U-Net) <-> Eidolon & Zhaohun (ALL 4 directions!)
  2. Near-Synonym Leakage Ablation:
       - Tier 1 (`no_strict_synonyms`): removes ~50 close synonyms / antonyms of the 48 test concepts
       - Tier 2 (`no_broad_ring`): removes ~115 broader semantic-ring neighbors of the 48 test concepts
       - Each compared against 5 matched-count random anchor removals (same N!) to isolate
         genuine rank/estimation scaling from semantic proximity to test items.
  3. Missing Reverse Cross-Architecture Directions at N ~ 640:
       - ChronoGPT-1999 (block 17) -> Eidolon-1B/base (L9)
       - ChronoGPT-1999 (block 17) -> Zhaohun-1.5B/base (L10)
       (both full rank + PCA rank sweep + shuffled-anchor & random controls!)
  4. Unified Single-Method, Single-Depth 48-Concept Isolated RSA:
       - Strictly identical final-token `[0, -1]` extraction across ALL 6 base checkpoints
         (Akhilleus, Dongpo, Eidolon, Zhaohun, Virgilio, ChronoGPT-1999 + 324M & 975M random-init nulls)
         at consistent 25%, 50%, and 75% depths, plus 10k-permutation Mantel and LOO Procrustes.

All causal swap CIs are reported using 24-pair-clustered 5,000-replicate paired bootstrap
(treating the 24 concept pairs as the true sampling unit, alongside item-level counts).
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from symposion.cross_arch_chronogpt import en_word, load_chronogpt
from symposion.grc_zh_stability import resolve_model
from symposion.platonic_exp import CONCEPTS_48, HEADERS, ISOLATED_FRAMES, mantel, procrustes_loo, rsm
from symposion.platos_key_base_replication import get_all_24_pairs
from symposion.platos_key_exp import apply_platos_key
from symposion.rank_scaling_exp import (
    DEFAULT_LEXICON,
    extract_chrono_keys_batched,
    extract_qwen_keys_batched,
    fit_platos_key_topk,
    make_chrono_evaluator,
    make_qwen_evaluator,
    make_random_key_map_topk,
)
from symposion.zero_synthetic_control import resolve_zero_synth

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = ROOT / "sessions" / "exp13_platos_key" / "rigor_controls_report.json"

# Tier 1: Direct near-synonyms / close antonyms of the 48 held-out test concepts
STRICT_SYNONYMS: set[str] = {
    "ember", "hearth", "hot", "warm", "wet", "dry", "springwater", "brook", "stream", "pond",
    "flood", "drought", "dawn", "noon", "dusk", "morning", "evening", "bright", "clear", "murky",
    "siege", "treaty", "truce", "harmony", "discord", "strife", "quarrel", "rebellion",
    "frost", "hail", "cold", "cool", "wave", "tide", "shore", "beach", "peak", "ridge", "cliff",
    "glory", "disgrace", "loud", "tear", "mourning", "despair", "hope", "pity",
    "breath", "tomb", "infant", "ancient", "strong",
    "companion", "comrade", "rival", "loyalty", "fidelity", "treason",
    "sage", "scholar", "reason", "wit", "cunning", "deceit", "fraud",
    "dream", "guard", "sentinel", "lightning", "thunder", "breeze",
    "servant", "captive", "hostage", "prison",
}

# Tier 2: Broad semantic ring (adds all birds, sea creatures, metals, baked grains, sleep furniture, war roles)
BROAD_RING_EXTRA: set[str] = {
    "ash", "soot", "smoke", "coal", "charcoal", "waterfall", "marsh", "swamp", "island", "valley",
    "gorge", "rock", "boulder", "slope", "foam", "current", "whirlpool", "abyss", "mist", "fog",
    "eagle", "hawk", "raven", "crow", "owl", "swallow", "crane", "stork", "heron", "swan", "dove",
    "sparrow", "lark", "peacock", "goose", "duck", "pelican", "partridge", "quail", "pheasant",
    "magpie", "wing", "feather", "shark", "whale", "dolphin", "scale", "fisherman",
    "silver", "bronze", "tin", "lead", "brass", "steel", "smith", "hammer", "anvil",
    "wheat", "barley", "flour", "dough", "cake", "porridge", "cup", "tavern", "banquet",
    "camp", "general", "captain", "soldier", "archer", "rider", "spear", "bow", "arrow", "shield",
    "helmet", "armor", "sword", "bed", "pillow", "blanket", "watchtower",
    "grandfather", "grandmother", "maiden", "widow", "orphan", "new",
    "granary", "greed", "avarice", "plunder", "booty", "ransom", "salty", "ripe", "pale", "poet",
}
BROAD_SYNONYMS: set[str] = STRICT_SYNONYMS | BROAD_RING_EXTRA


def pair_clustered_boot(
    a_48: list[float],
    b_48: list[float],
    n_boot: int = 5000,
    seed: int = 42,
) -> dict[str, Any]:
    """24-pair-clustered paired bootstrap (averaging A->B and B->A within each concept pair first)."""
    diff = np.asarray(a_48, dtype=np.float64) - np.asarray(b_48, dtype=np.float64)
    assert len(diff) % 2 == 0
    n_pairs = len(diff) // 2
    pair_d = diff.reshape(n_pairs, 2).mean(axis=1)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_pairs, size=(n_boot, n_pairs))
    means = pair_d[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    p_one = float((np.sum(means <= 0) + 1) / (n_boot + 1)) if pair_d.mean() >= 0 else float((np.sum(means >= 0) + 1) / (n_boot + 1))
    return {
        "diff": round(float(pair_d.mean()), 4),
        "ci": [round(float(lo), 4), round(float(hi), 4)],
        "p_one": round(p_one, 5),
        "pos_pairs": f"{int(np.sum(pair_d > 0))}/{n_pairs}",
    }


def pool_pair_clustered_boot(
    a1: list[float], b1: list[float], a2: list[float], b2: list[float],
    n_boot: int = 5000, seed: int = 42,
) -> dict[str, Any]:
    """24-pair-clustered bootstrap pooled across two directions on the SAME 24 concept pairs."""
    d1 = (np.asarray(a1, dtype=np.float64) - np.asarray(b1, dtype=np.float64)).reshape(24, 2).mean(axis=1)
    d2 = (np.asarray(a2, dtype=np.float64) - np.asarray(b2, dtype=np.float64)).reshape(24, 2).mean(axis=1)
    pair_d = 0.5 * (d1 + d2)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, 24, size=(n_boot, 24))
    means = pair_d[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    p_one = float((np.sum(means <= 0) + 1) / (n_boot + 1)) if pair_d.mean() >= 0 else float((np.sum(means >= 0) + 1) / (n_boot + 1))
    return {
        "diff": round(float(pair_d.mean()), 4),
        "ci": [round(float(lo), 4), round(float(hi), 4)],
        "p_one": round(p_one, 5),
        "pos_pairs": f"{int(np.sum(pair_d > 0))}/24",
    }


def make_within_cat_perm(cats: list[str], rng: np.random.Generator) -> np.ndarray:
    """Permute anchor indices strictly within each semantic category (destroys concept identity, preserves category cloud)."""
    perm = np.arange(len(cats))
    by_cat: dict[str, list[int]] = {}
    for i, c in enumerate(cats):
        by_cat.setdefault(c, []).append(i)
    for idxs in by_cat.values():
        arr = np.array(idxs)
        shuf = rng.permutation(arr)
        # Ensure derangement where len > 1
        if len(arr) > 1 and np.any(shuf == arr):
            shuf = np.roll(shuf, 1)
        perm[arr] = shuf
    return perm


def run_rigor_direction(
    label: str,
    eval_vdict,
    anchors: list[dict[str, str]],
    donor_Z: np.ndarray,
    rec_Z: np.ndarray,
    donor_test: dict[str, np.ndarray],
    rec_test: dict[str, np.ndarray],
    run_rank_sweep: bool = False,
) -> dict[str, Any]:
    n_tot = len(anchors)
    cats = [a["cat"] for a in anchors]

    no_m = eval_vdict({})
    self_m = eval_vdict(rec_test)
    mu_vec = rec_Z.mean(axis=0).astype(np.float32)
    mu_m = eval_vdict({cid: mu_vec for cid in donor_test})
    span_mu = float(np.mean(self_m) - np.mean(mu_m))

    # 1. Full-rank aligned map
    km_full = fit_platos_key_topk(donor_Z, rec_Z, k=None)
    aligned_m = eval_vdict({cid: apply_platos_key(v, km_full) for cid, v in donor_test.items()})

    # 2. Subspace-matched Haar-random rotation (5 seeds)
    rand_runs = []
    for s in range(5):
        rm = make_random_key_map_topk(km_full, seed=1000 + s)
        rand_runs.append(eval_vdict({cid: apply_platos_key(v, rm) for cid, v in donor_test.items()}))
    rand5_m = np.mean(np.array(rand_runs), axis=0).tolist()

    # 3. Global-shuffled anchor Procrustes (5 seeds)
    rng = np.random.default_rng(202601)
    gshuf_runs = []
    for s in range(5):
        perm = rng.permutation(n_tot)
        km_s = fit_platos_key_topk(donor_Z, rec_Z[perm], k=None)
        gshuf_runs.append(eval_vdict({cid: apply_platos_key(v, km_s) for cid, v in donor_test.items()}))
    gshuf5_m = np.mean(np.array(gshuf_runs), axis=0).tolist()

    # 4. Within-category-shuffled anchor Procrustes (5 seeds)
    cshuf_runs = []
    for s in range(5):
        perm = make_within_cat_perm(cats, rng)
        km_c = fit_platos_key_topk(donor_Z, rec_Z[perm], k=None)
        cshuf_runs.append(eval_vdict({cid: apply_platos_key(v, km_c) for cid, v in donor_test.items()}))
    cshuf5_m = np.mean(np.array(cshuf_runs), axis=0).tolist()

    # 5. Near-Synonym Ablations (Tier 1: strict synonyms; Tier 2: broad semantic ring) vs 5 matched random drops
    strict_keep = np.array([i for i, a in enumerate(anchors) if a["id"] not in STRICT_SYNONYMS])
    broad_keep = np.array([i for i, a in enumerate(anchors) if a["id"] not in BROAD_SYNONYMS])

    km_strict = fit_platos_key_topk(donor_Z[strict_keep], rec_Z[strict_keep], k=None)
    strict_m = eval_vdict({cid: apply_platos_key(v, km_strict) for cid, v in donor_test.items()})

    strict_rand_runs = []
    for s in range(5):
        rk = np.sort(rng.choice(n_tot, size=len(strict_keep), replace=False))
        km_r = fit_platos_key_topk(donor_Z[rk], rec_Z[rk], k=None)
        strict_rand_runs.append(eval_vdict({cid: apply_platos_key(v, km_r) for cid, v in donor_test.items()}))
    strict_rand_m = np.mean(np.array(strict_rand_runs), axis=0).tolist()

    km_broad = fit_platos_key_topk(donor_Z[broad_keep], rec_Z[broad_keep], k=None)
    broad_m = eval_vdict({cid: apply_platos_key(v, km_broad) for cid, v in donor_test.items()})

    broad_rand_runs = []
    for s in range(5):
        rk = np.sort(rng.choice(n_tot, size=len(broad_keep), replace=False))
        km_r = fit_platos_key_topk(donor_Z[rk], rec_Z[rk], k=None)
        broad_rand_runs.append(eval_vdict({cid: apply_platos_key(v, km_r) for cid, v in donor_test.items()}))
    broad_rand_m = np.mean(np.array(broad_rand_runs), axis=0).tolist()

    def pct(m_list: list[float]) -> float:
        return round(100.0 * (float(np.mean(m_list)) - float(np.mean(mu_m))) / max(span_mu, 1e-9), 1)

    res: dict[str, Any] = {
        "n_anchors": n_tot,
        "no_swap_mean": round(float(np.mean(no_m)), 4),
        "mu_B_mean": round(float(np.mean(mu_m)), 4),
        "self_swap_mean": round(float(np.mean(self_m)), 4),
        "span_above_mu": round(span_mu, 4),
        "aligned_full_mean": round(float(np.mean(aligned_m)), 4),
        "aligned_span_pct": pct(aligned_m),
        "rand5_mean": round(float(np.mean(rand5_m)), 4),
        "global_shuf5_mean": round(float(np.mean(gshuf5_m)), 4),
        "global_shuf5_span_pct": pct(gshuf5_m),
        "cat_shuf5_mean": round(float(np.mean(cshuf5_m)), 4),
        "cat_shuf5_span_pct": pct(cshuf5_m),
        "vs_mu_B": pair_clustered_boot(aligned_m, mu_m, seed=11),
        "vs_rand5": pair_clustered_boot(aligned_m, rand5_m, seed=12),
        "vs_global_shuf5": pair_clustered_boot(aligned_m, gshuf5_m, seed=13),
        "vs_cat_shuf5": pair_clustered_boot(aligned_m, cshuf5_m, seed=14),
        "global_shuf5_vs_mu_B": pair_clustered_boot(gshuf5_m, mu_m, seed=15),
        "cat_shuf5_vs_mu_B": pair_clustered_boot(cshuf5_m, mu_m, seed=16),
        "synonym_ablation": {
            "strict_removed": n_tot - len(strict_keep),
            "strict_n_kept": len(strict_keep),
            "strict_mean": round(float(np.mean(strict_m)), 4),
            "strict_span_pct": pct(strict_m),
            "strict_vs_mu_B": pair_clustered_boot(strict_m, mu_m, seed=21),
            "strict_vs_cat_shuf5": pair_clustered_boot(strict_m, cshuf5_m, seed=22),
            "strict_matched_rand_mean": round(float(np.mean(strict_rand_m)), 4),
            "strict_matched_rand_span_pct": pct(strict_rand_m),
            "strict_minus_matched_rand": pair_clustered_boot(strict_m, strict_rand_m, seed=23),
            "broad_removed": n_tot - len(broad_keep),
            "broad_n_kept": len(broad_keep),
            "broad_mean": round(float(np.mean(broad_m)), 4),
            "broad_span_pct": pct(broad_m),
            "broad_vs_mu_B": pair_clustered_boot(broad_m, mu_m, seed=24),
            "broad_vs_cat_shuf5": pair_clustered_boot(broad_m, cshuf5_m, seed=25),
            "broad_matched_rand_mean": round(float(np.mean(broad_rand_m)), 4),
            "broad_matched_rand_span_pct": pct(broad_rand_m),
            "broad_minus_matched_rand": pair_clustered_boot(broad_m, broad_rand_m, seed=26),
        },
        "margins": {
            "mu_B": [round(x, 4) for x in mu_m],
            "aligned": [round(x, 4) for x in aligned_m],
            "rand5": [round(x, 4) for x in rand5_m],
            "global_shuf5": [round(x, 4) for x in gshuf5_m],
            "cat_shuf5": [round(x, 4) for x in cshuf5_m],
            "strict_clean": [round(x, 4) for x in strict_m],
            "broad_clean": [round(x, 4) for x in broad_m],
        },
    }

    if run_rank_sweep:
        rc = []
        for k_req in [16, 32, 64, 128, 256, 384, 512, "full"]:
            km_k = km_full if k_req == "full" else fit_platos_key_topk(donor_Z, rec_Z, k=int(k_req))
            dm_k = aligned_m if k_req == "full" else eval_vdict({cid: apply_platos_key(v, km_k) for cid, v in donor_test.items()})
            rc.append({
                "k_label": str(k_req),
                "rank": km_k["rank"],
                "donor_mean": round(float(np.mean(dm_k)), 4),
                "span_pct": pct(dm_k),
                "vs_mu_B": pair_clustered_boot(dm_k, mu_m, seed=30 + km_k["rank"]),
            })
        res["rank_curve"] = rc

    print(
        f"  [{label:16s}] aligned={res['aligned_full_mean']:+.4f} ({res['aligned_span_pct']:5.1f}%) | "
        f"gShuf={res['global_shuf5_mean']:+.4f} ({res['global_shuf5_span_pct']:5.1f}%) | "
        f"catShuf={res['cat_shuf5_mean']:+.4f} ({res['cat_shuf5_span_pct']:5.1f}%) | "
        f"vs catShuf={res['vs_cat_shuf5']['diff']:+.4f} {res['vs_cat_shuf5']['ci']} (p={res['vs_cat_shuf5']['p_one']:.4f}, {res['vs_cat_shuf5']['pos_pairs']})\n"
        f"    synonym-clean: strict(-{res['synonym_ablation']['strict_removed']})={res['synonym_ablation']['strict_span_pct']:5.1f}% "
        f"(matchedRand={res['synonym_ablation']['strict_matched_rand_span_pct']:5.1f}%) | "
        f"broad(-{res['synonym_ablation']['broad_removed']})={res['synonym_ablation']['broad_span_pct']:5.1f}% "
        f"(matchedRand={res['synonym_ablation']['broad_matched_rand_span_pct']:5.1f}%)",
        flush=True,
    )
    return res


def extract_unified_48_final_token_qwen(
    lang: str, model_id: str, subfolder: str, random_init: bool = False
) -> dict[str, np.ndarray]:
    dev = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    kw = {"subfolder": subfolder} if subfolder else {}
    tok = AutoTokenizer.from_pretrained(model_id, **kw)
    if random_init:
        torch.manual_seed(2026)
        cfg = AutoConfig.from_pretrained(model_id, **kw)
        model = AutoModelForCausalLM.from_config(cfg).to(dtype=torch.float32, device=dev)
    else:
        model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float32, **kw).to(dev)
    model.eval()
    n_layers = model.config.num_hidden_layers
    depths = {
        "25%": max(1, round(n_layers * 0.25)),
        "50%": max(1, round(n_layers * 0.50)),
        "75%": max(1, round(n_layers * 0.75)),
    }
    hdr = HEADERS[lang]
    out: dict[str, list[np.ndarray]] = {k: [] for k in depths}
    for c in CONCEPTS_48:
        ids = tok.encode(hdr + ISOLATED_FRAMES[lang](c[lang]), add_special_tokens=False)
        with torch.no_grad():
            hs = model(input_ids=torch.tensor([ids], dtype=torch.long, device=dev), output_hidden_states=True).hidden_states
        for k, li in depths.items():
            out[k].append(hs[li][0, -1].float().cpu().numpy())
    del model
    if dev == "mps":
        torch.mps.empty_cache()
    return {k: np.stack(v, axis=0) for k, v in out.items()}


def extract_unified_48_final_token_chrono(model: Any, tok: Any, device: str) -> dict[str, np.ndarray]:
    n_layers = len(model.blocks)
    depths = {
        "25%": max(1, round(n_layers * 0.25)) - 1,
        "50%": max(1, round(n_layers * 0.50)) - 1,
        "75%": max(1, round(n_layers * 0.75)) - 1,
    }
    out: dict[str, list[np.ndarray]] = {k: [] for k in depths}
    for c in CONCEPTS_48:
        ids = tok.encode(f"On {en_word(c['id'])}.", add_special_tokens=False)
        x = torch.tensor([ids], dtype=torch.long, device=device)
        with torch.no_grad():
            _, layer_outputs = model(x)
        for k, li in depths.items():
            out[k].append(layer_outputs[li][0, -1].float().cpu().numpy())
    return {k: np.stack(v, axis=0) for k, v in out.items()}


def pool_summary(d1: dict[str, Any], d2: dict[str, Any]) -> dict[str, Any]:
    m1, m2 = d1["margins"], d2["margins"]
    return {
        "vs_mu_B": pool_pair_clustered_boot(m1["aligned"], m1["mu_B"], m2["aligned"], m2["mu_B"], seed=101),
        "vs_rand5": pool_pair_clustered_boot(m1["aligned"], m1["rand5"], m2["aligned"], m2["rand5"], seed=102),
        "vs_global_shuf5": pool_pair_clustered_boot(m1["aligned"], m1["global_shuf5"], m2["aligned"], m2["global_shuf5"], seed=103),
        "vs_cat_shuf5": pool_pair_clustered_boot(m1["aligned"], m1["cat_shuf5"], m2["aligned"], m2["cat_shuf5"], seed=104),
        "global_shuf5_vs_mu_B": pool_pair_clustered_boot(m1["global_shuf5"], m1["mu_B"], m2["global_shuf5"], m2["mu_B"], seed=105),
        "cat_shuf5_vs_mu_B": pool_pair_clustered_boot(m1["cat_shuf5"], m1["mu_B"], m2["cat_shuf5"], m2["mu_B"], seed=106),
        "strict_clean_vs_mu_B": pool_pair_clustered_boot(m1["strict_clean"], m1["mu_B"], m2["strict_clean"], m2["mu_B"], seed=107),
        "broad_clean_vs_mu_B": pool_pair_clustered_boot(m1["broad_clean"], m1["mu_B"], m2["broad_clean"], m2["mu_B"], seed=108),
    }


def main() -> None:
    t0 = time.time()
    anchors = json.loads(DEFAULT_LEXICON.read_text(encoding="utf-8"))
    all_pairs = get_all_24_pairs()
    print(f"[RigorControls] Loaded {len(anchors)} cleaned pre-modern anchors", flush=True)

    # ---- PART 1: Akhilleus (324M, 0% synth) <-> Dongpo (306M, 0% synth) ----
    akh_id, akh_sub = resolve_zero_synth("grc")
    don_id, don_sub = resolve_zero_synth("zh")
    print("\n=== PART 1: Zero-Synthetic Akhilleus (324M) <-> Dongpo (306M) ===", flush=True)
    akh_k = extract_qwen_keys_batched("grc", akh_id, akh_sub, anchors, all_pairs)
    don_k = extract_qwen_keys_batched("zh", don_id, don_sub, anchors, all_pairs)

    ev_akh, clean_akh = make_qwen_evaluator("grc", akh_id, akh_sub, akh_k["layer"], all_pairs)
    don_to_akh = run_rigor_direction("Dongpo->Akhil", ev_akh, anchors, don_k["train_Z"], akh_k["train_Z"], don_k["test_keys"], akh_k["test_keys"])
    clean_akh()

    ev_don, clean_don = make_qwen_evaluator("zh", don_id, don_sub, don_k["layer"], all_pairs)
    akh_to_don = run_rigor_direction("Akhil->Dongpo", ev_don, anchors, akh_k["train_Z"], don_k["train_Z"], akh_k["test_keys"], don_k["test_keys"])
    clean_don()

    zs_pooled = pool_summary(don_to_akh, akh_to_don)
    print(f"  [POOLED Zero-Synth (24 pairs)] vs_cat_shuf={zs_pooled['vs_cat_shuf5']} | cat_shuf_vs_mu={zs_pooled['cat_shuf5_vs_mu_B']} | broad_clean_vs_mu={zs_pooled['broad_clean_vs_mu_B']}", flush=True)

    # ---- PART 2: Eidolon-1B/base <-> Zhaohun-1.5B/base + ALL 4 ChronoGPT-1999 Directions ----
    eid_id, eid_sub = resolve_model("grc")
    zha_id, zha_sub = resolve_model("zh")
    print("\n=== PART 2: Eidolon-1B/base <-> Zhaohun-1.5B/base & ChronoGPT-1999 (ALL 4 Dirs) ===", flush=True)
    eid_k = extract_qwen_keys_batched("grc", eid_id, eid_sub, anchors, all_pairs)
    zha_k = extract_qwen_keys_batched("zh", zha_id, zha_sub, anchors, all_pairs)

    dev = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    c_model, c_tok = load_chronogpt(dev)
    chrono_k = extract_chrono_keys_batched(c_model, c_tok, dev, anchors, all_pairs)
    chrono_48 = extract_unified_48_final_token_chrono(c_model, c_tok, dev)

    ev_chrono = make_chrono_evaluator(c_model, c_tok, dev, chrono_k["layer"], all_pairs)
    zha_to_chrono = run_rigor_direction("ZH->ChronoGPT", ev_chrono, anchors, zha_k["train_Z"], chrono_k["train_Z"], zha_k["test_keys"], chrono_k["test_keys"])
    eid_to_chrono = run_rigor_direction("GRC->ChronoGPT", ev_chrono, anchors, eid_k["train_Z"], chrono_k["train_Z"], eid_k["test_keys"], chrono_k["test_keys"])
    del c_model
    if dev == "mps":
        torch.mps.empty_cache()

    # Load Eidolon once for both ZH->GRC and the previously missing ChronoGPT->GRC @ N~644!
    ev_eid, clean_eid = make_qwen_evaluator("grc", eid_id, eid_sub, eid_k["layer"], all_pairs)
    zha_to_eid = run_rigor_direction("ZH->Eidolon", ev_eid, anchors, zha_k["train_Z"], eid_k["train_Z"], zha_k["test_keys"], eid_k["test_keys"])
    chrono_to_eid = run_rigor_direction("ChronoGPT->GRC", ev_eid, anchors, chrono_k["train_Z"], eid_k["train_Z"], chrono_k["test_keys"], eid_k["test_keys"], run_rank_sweep=True)
    clean_eid()

    # Load Zhaohun once for both GRC->ZH and the previously missing ChronoGPT->ZH @ N~644!
    ev_zha, clean_zha = make_qwen_evaluator("zh", zha_id, zha_sub, zha_k["layer"], all_pairs)
    eid_to_zha = run_rigor_direction("GRC->Zhaohun", ev_zha, anchors, eid_k["train_Z"], zha_k["train_Z"], eid_k["test_keys"], zha_k["test_keys"])
    chrono_to_zha = run_rigor_direction("ChronoGPT->ZH", ev_zha, anchors, chrono_k["train_Z"], zha_k["train_Z"], chrono_k["test_keys"], zha_k["test_keys"], run_rank_sweep=True)
    clean_zha()

    base_pooled = pool_summary(zha_to_eid, eid_to_zha)
    into_chrono_pooled = pool_summary(zha_to_chrono, eid_to_chrono)
    out_chrono_pooled = pool_summary(chrono_to_eid, chrono_to_zha)
    print(f"  [POOLED Eidolon<->Zhaohun (24 pairs)] vs_cat_shuf={base_pooled['vs_cat_shuf5']} | cat_shuf_vs_mu={base_pooled['cat_shuf5_vs_mu_B']} | broad_clean_vs_mu={base_pooled['broad_clean_vs_mu_B']}", flush=True)
    print(f"  [POOLED ->ChronoGPT (24 pairs)]       vs_cat_shuf={into_chrono_pooled['vs_cat_shuf5']} | cat_shuf_vs_mu={into_chrono_pooled['cat_shuf5_vs_mu_B']} | broad_clean_vs_mu={into_chrono_pooled['broad_clean_vs_mu_B']}", flush=True)
    print(f"  [POOLED ChronoGPT-> (24 pairs)]       vs_cat_shuf={out_chrono_pooled['vs_cat_shuf5']} | vs_mu_B={out_chrono_pooled['vs_mu_B']}", flush=True)

    # ---- PART 3: Unified Single-Method (Final-Token [0,-1]), Single-Depth (25%/50%/75%) 48-Concept RSA ----
    print("\n=== PART 3: Unified Final-Token 48-Concept Isolated RSA Across All 6 Base Checkpoints ===", flush=True)
    virg_local = Path("/Volumes/shared_storage/nekyia/models/Virgilio/final")
    virg_id, virg_sub = (str(virg_local), "") if virg_local.exists() else ("ordos-research/nekyia-virgilio", "base")

    H_akh = extract_unified_48_final_token_qwen("grc", akh_id, akh_sub)
    H_don = extract_unified_48_final_token_qwen("zh", don_id, don_sub)
    H_eid = extract_unified_48_final_token_qwen("grc", eid_id, eid_sub)
    H_zha = extract_unified_48_final_token_qwen("zh", zha_id, zha_sub)
    H_vir = extract_unified_48_final_token_qwen("la", virg_id, virg_sub)
    H_rand324 = extract_unified_48_final_token_qwen("grc", akh_id, akh_sub, random_init=True)
    H_rand975 = extract_unified_48_final_token_qwen("grc", eid_id, eid_sub, random_init=True)

    rsa_unified: dict[str, Any] = {}
    for pname, A_d, B_d in [
        ("akhilleus_grc__dongpo_zh", H_akh, H_don),
        ("eidolon_grc__zhaohun_zh", H_eid, H_zha),
        ("eidolon_grc__virgilio_la", H_eid, H_vir),
        ("zhaohun_zh__virgilio_la", H_zha, H_vir),
        ("chronogpt1999_en__eidolon_grc", chrono_48, H_eid),
        ("chronogpt1999_en__zhaohun_zh", chrono_48, H_zha),
        ("chronogpt1999_en__akhilleus_grc", chrono_48, H_akh),
        ("chronogpt1999_en__dongpo_zh", chrono_48, H_don),
        ("random_324m__dongpo_zh", H_rand324, H_don),
        ("random_975m__zhaohun_zh", H_rand975, H_zha),
    ]:
        rsa_unified[pname] = {}
        for dp in ("25%", "50%", "75%"):
            m = mantel(rsm(A_d[dp]), rsm(B_d[dp]), n_perm=10000)
            loo = procrustes_loo(A_d[dp], B_d[dp])
            rsa_unified[pname][dp] = {**m, **loo}
        r50 = rsa_unified[pname]["50%"]
        r75 = rsa_unified[pname]["75%"]
        print(
            f"  {pname:32s} | 50%: r={r50['pearson']:+.4f} rho={r50['spearman']:+.4f} p={r50['p']:.4f} Top5={r50['top5']*100:4.1f}% | "
            f"75%: r={r75['pearson']:+.4f} Top1={r75['top1']*100:4.1f}% Top5={r75['top5']*100:4.1f}%",
            flush=True,
        )

    report = {
        "experiment": "Exp13_Adversarial_Rigor_Controls",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_s": round(time.time() - t0, 1),
        "n_anchors_cleaned": len(anchors),
        "n_strict_synonyms_excluded": len([a for a in anchors if a["id"] in STRICT_SYNONYMS]),
        "n_broad_ring_excluded": len([a for a in anchors if a["id"] in BROAD_SYNONYMS]),
        "bootstrap_unit": "24_concept_pairs_clustered",
        "zero_synth_akhilleus_dongpo": {
            "dongpo_to_akhilleus": don_to_akh,
            "akhilleus_to_dongpo": akh_to_don,
            "pooled_24pairs": zs_pooled,
        },
        "pure_base_eidolon_zhaohun": {
            "zhaohun_to_eidolon": zha_to_eid,
            "eidolon_to_zhaohun": eid_to_zha,
            "pooled_24pairs": base_pooled,
        },
        "cross_arch_chronogpt_all_4_dirs": {
            "zhaohun_to_chronogpt": zha_to_chrono,
            "eidolon_to_chronogpt": eid_to_chrono,
            "chronogpt_to_eidolon": chrono_to_eid,
            "chronogpt_to_zhaohun": chrono_to_zha,
            "pooled_into_chrono_24pairs": into_chrono_pooled,
            "pooled_out_of_chrono_24pairs": out_chrono_pooled,
        },
        "unified_final_token_rsa_48": rsa_unified,
    }
    DEFAULT_OUT.parent.mkdir(parents=True, exist_ok=True)
    DEFAULT_OUT.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[RigorControls] Saved full report -> {DEFAULT_OUT} ({report['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
