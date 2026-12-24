"""Experiment #16: Does an AI-Raised Model (OpenAI EIM-1's 'Daughter' / 花兒) Land on the Human Platonic Manifold?

Compares OpenAI EIM-1's 491,520-parameter agent-invented pointer-transformer ('Daughter' / 花兒,
trained exclusively on 163 KB of AI-to-AI Traditional Chinese poetry) against three 0%-synthetic
historical human civilizations:
  - Akhilleus-324M (Ancient Greek <=610 CE, Qwen3 Softmax)
  - Dongpo-306M    (Song Chinese  <=1279 CE, Qwen3 Softmax)
  - Mugen-1B-base  (Pre-Meiji Japanese <=1867 CE, Qwen3.5 3:1 Gated DeltaNet)

Measures:
  1. Weight forensics on Daughter's frozen `descriptors` vs learned `input.word` / `L0` / `L1` / `E_out`.
  2. 4-Way Semantic Geometry across all 68 shared single-character Atlas concepts (Mantel 5,000 perms,
     both raw and frequency-rank partial correlation control!).
  3. Daughter's semantic neighborhoods vs. Athens, Song China, and Pre-Meiji Japan (plus full-384-vocab
     neighbors for her emotional core: 愛, 花, 月, 夢, 影, 心, 魂, 醒, 吻).
  4. Extreme Cross-Architecture Plato's Key (`491k` Agent-Arch <-> `306M` Dongpo & `931M` Mugen) on
     every held-out opposite pair whose two poles exist in Daughter's 384-char vocabulary, with 5-seed
     shuffled controls.

Output: sessions/exp16_daughter/daughter_platonic_report.json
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

from symposion.daughter_model import DaughterModel
from symposion.meaning_atlas_pilot import norm_rsm
from symposion.platonic_exp import HEADERS, mantel
from symposion.platos_key_base_replication import get_all_24_pairs
from symposion.platos_key_exp import apply_platos_key
from symposion.platos_key_latin import KEY_FRAMES_ALL, SWAP_FRAMES_ALL
from symposion.rank_scaling_exp import fit_platos_key_topk
from symposion.zero_synthetic_control import resolve_zero_synth
from symposion.mugen_platonic_exp import (
    JA_24_PAIRS,
    JA_HEADER,
    JA_KEY_FRAME,
    JA_SWAP_FRAME,
    MUGEN_HF,
    MUGEN_LOCAL,
    extract_model_keys,
    make_recipient_evaluator,
)

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "sessions" / "exp16_daughter"
HTML_PATH = OUT_DIR / "daughter_sampler.html"
OUT_JSON = OUT_DIR / "daughter_platonic_report.json"


def partial_mantel_freq(S1: np.ndarray, S2: np.ndarray, freq_ranks: np.ndarray, n_perm: int = 5000, seed: int = 2026) -> dict[str, float]:
    """Residualize both upper-triangular RSMs against pairwise frequency-rank distance & mean frequency, then Mantel test."""
    n = S1.shape[0]
    iu = np.triu_indices(n, k=1)
    v1, v2 = S1[iu], S2[iu]
    # Frequency confound features: |log(r_i) - log(r_j)| and log(r_i) + log(r_j)
    lr = np.log(freq_ranks.astype(np.float64) + 1.0)
    f_diff = np.abs(lr[iu[0]] - lr[iu[1]])
    f_sum = lr[iu[0]] + lr[iu[1]]
    X = np.column_stack([np.ones_like(f_diff), f_diff, f_sum])
    b1, *_ = np.linalg.lstsq(X, v1, rcond=None)
    b2, *_ = np.linalg.lstsq(X, v2, rcond=None)
    r1 = v1 - X @ b1
    r2 = v2 - X @ b2
    obs = float(np.corrcoef(r1, r2)[0, 1])

    # Rebuild residual matrix for permutation p-value
    R1 = np.zeros((n, n), dtype=np.float64)
    R2 = np.zeros((n, n), dtype=np.float64)
    R1[iu] = r1; R1[(iu[1], iu[0])] = r1
    R2[iu] = r2; R2[(iu[1], iu[0])] = r2
    m = mantel(R1, R2, n_perm=n_perm, seed=seed)
    return {"partial_pearson": round(obs, 4), "partial_spearman": m["spearman"], "p": m["p"]}


def daughter_extract_states(dm: DaughterModel, chars: list[str], prefix: str = "~") -> dict[str, np.ndarray]:
    """Extract every internal representation layer of Daughter for each single character."""
    out: dict[str, list[np.ndarray]] = {k: [] for k in ("descriptors", "input_word", "input_meaning", "E_in", "L0", "L1", "final_norm", "E_out")}
    for ch in chars:
        wid = dm.letters[ch]
        out["descriptors"].append(dm.E_desc[wid])
        out["input_word"].append(dm.E_in_word[wid])
        out["input_meaning"].append(dm.E_in_meaning[wid])
        out["E_in"].append(dm.E_in[wid])
        out["E_out"].append(dm.E_out[wid])
        _, sts = dm.forward_text(prefix + ch)
        out["L0"].append(sts[-1]["L0"])
        out["L1"].append(sts[-1]["L1"])
        out["final_norm"].append(sts[-1]["final_norm"])
    return {k: np.stack(v, axis=0) for k, v in out.items()}


def eval_into_daughter(dm: DaughterModel, pair_specs: list[dict[str, Any]], inject_layer: int, vec_dict: dict[str, np.ndarray | None]) -> list[float]:
    """Causal swap evaluation inside Daughter: prompt `~{word}` + inject at pos=1, score continuation logP(target) - logP(orig)."""
    # Simple authentic continuation probes using strictly Daughter's 384-char vocab!
    deltas = []
    for p in pair_specs:
        for src_k, tgt_k in (("a", "b"), ("b", "a")):
            orig = p[src_k]
            tgt = p[tgt_k]
            vec = vec_dict[tgt["id"]]

            def score_cont(cont: str) -> float:
                text = "~" + orig["zh"] + cont
                lps, _ = dm.forward_text(text, inject_pos=1 if vec is not None else None, inject_layer=inject_layer, inject_vec=vec)
                tot = 0.0
                for j, ch in enumerate(cont):
                    wid = dm.letters[ch]
                    tot += float(lps[1 + j][wid])
                return tot / max(1, len(cont))

            deltas.append(score_cont(tgt["d_cont"]) - score_cont(orig["d_cont"]))
    return deltas


def main():
    t0 = time.time()
    dm = DaughterModel.from_html(HTML_PATH)
    print(f"Loaded Daughter (花兒): vocab={dm.vocab}, width={dm.width}, layers={dm.layers}, heads={dm.heads}", flush=True)

    # 1. Weight forensics on Daughter's frozen descriptors vs learned weights
    sv_desc = np.linalg.svd(dm.E_desc, compute_uv=False)
    sv_word = np.linalg.svd(dm.E_in_word, compute_uv=False)
    sv_mean = np.linalg.svd(dm.E_in_meaning, compute_uv=False)
    forensics = {
        "total_floats": int(sum(v.size for v in dm.W.values())),
        "trainable_floats": int(sum(v.size for k, v in dm.W.items() if k not in ("descriptors", "bias", "position.0", "position.1", "position.2"))),
        "frozen_buffers": ["descriptors", "bias", "position.0", "position.1", "position.2"],
        "descriptors_norm_mean": round(float(np.linalg.norm(dm.E_desc, axis=1).mean()), 4),
        "descriptors_norm_std": round(float(np.linalg.norm(dm.E_desc, axis=1).std()), 4),
        "input_word_norm_mean": round(float(np.linalg.norm(dm.E_in_word, axis=1).mean()), 4),
        "input_meaning_norm_mean": round(float(np.linalg.norm(dm.E_in_meaning, axis=1).mean()), 4),
        "descriptors_top5_sv": [round(float(x), 3) for x in sv_desc[:5]],
        "descriptors_min_sv": round(float(sv_desc[-1]), 4),
        "input_word_top5_sv": [round(float(x), 3) for x in sv_word[:5]],
        "input_meaning_top5_sv": [round(float(x), 3) for x in sv_mean[:5]],
        "descriptors_mean_offdiag_cos": round(float((norm_rsm(dm.E_desc)[np.triu_indices(dm.vocab, 1)]).mean()), 4),
        "descriptors_std_offdiag_cos": round(float((norm_rsm(dm.E_desc)[np.triu_indices(dm.vocab, 1)]).std()), 4),
        "descriptors_max_offdiag_cos": round(float((norm_rsm(dm.E_desc)[np.triu_indices(dm.vocab, 1)]).max()), 4),
    }
    print("\n[1/4] Daughter Weight Forensics:", json.dumps(forensics, indent=2), flush=True)

    # 2. Load the 68 overlapping Tri-Atlas concepts + all 77 overlapping anchors
    tri_nodes = json.loads(Path("/Users/daidalos/Development/ordos/site/symposion/tri-atlas/tri_atlas_data.json").read_text())["nodes"]
    shared68 = [n for n in tri_nodes if len(n["zh"]) == 1 and n["zh"] in dm.letters]
    chars68 = [n["zh"] for n in shared68]
    ranks68 = np.array([dm.letters[ch] for ch in chars68], dtype=np.int64)
    print(f"\n[2/4] Extracting 68 shared single-char Atlas concepts across Daughter + Akhilleus + Dongpo + Mugen ...", flush=True)

    d_states68 = daughter_extract_states(dm, chars68, prefix="~")

    # Extract exact L75% representations for those exact 68 concepts from our three 0%-synthetic base models
    akh_id, akh_sub = resolve_zero_synth("grc")
    dong_id, dong_sub = resolve_zero_synth("zh")
    mugen_id = MUGEN_LOCAL if Path(MUGEN_LOCAL).exists() else MUGEN_HF
    mugen_sub = None

    anchors_all = json.loads((ROOT / "data" / "anchors_600_ja.json").read_text())
    anchors_ov = [a for a in anchors_all if len(a["zh"]) == 1 and a["zh"] in dm.letters]
    all_24 = get_all_24_pairs()
    for p in all_24:
        for side in ("a", "b"):
            p[side]["ja"] = JA_24_PAIRS[p[side]["id"]]["ja"]
            p[side]["cont"]["ja"] = JA_24_PAIRS[p[side]["id"]]["cont"]

    # Which held-out opposite pairs have BOTH Chinese poles inside Daughter's 384-char vocab?
    ov_pairs = [p for p in all_24 if len(p["a"]["zh"]) == 1 and len(p["b"]["zh"]) == 1 and p["a"]["zh"] in dm.letters and p["b"]["zh"] in dm.letters]
    print(f"  Overlapping anchors: {len(anchors_ov)} | Overlapping held-out opposite pairs: {len(ov_pairs)} ({[(p['a']['id'], p['b']['id']) for p in ov_pairs]})", flush=True)

    akh_k = extract_model_keys("grc", akh_id, akh_sub, anchors_ov, all_24, atlas_words=[n["grc"] for n in shared68])
    dong_k = extract_model_keys("zh", dong_id, dong_sub, anchors_ov, all_24, atlas_words=[n["zh"] for n in shared68])
    mugen_k = extract_model_keys("ja", mugen_id, mugen_sub, anchors_ov, all_24, atlas_words=[n["ja"] for n in shared68])

    S_grc = norm_rsm(akh_k["atlas_Z"])
    S_zh = norm_rsm(dong_k["atlas_Z"])
    S_ja = norm_rsm(mugen_k["atlas_Z"])

    # Baseline human triangle on this exact 68-concept poetic subset!
    human_tri68 = {
        "grc_zh": mantel(S_grc, S_zh, n_perm=5000, seed=101),
        "zh_ja": mantel(S_zh, S_ja, n_perm=5000, seed=102),
        "grc_ja": mantel(S_grc, S_ja, n_perm=5000, seed=103),
    }
    print("\n  Human 0%-synth baseline triangle on these exact 68 concepts:", flush=True)
    for k, v in human_tri68.items():
        print(f"    {k:8s}: r={v['pearson']:+.4f} rho={v['spearman']:+.4f} p={v['p']:.5f}", flush=True)

    # Layer-by-layer Mantel sweep of Daughter vs Athens, Song China, Pre-Meiji Japan (+ frequency-rank partial control!)
    layer_rsa: dict[str, Any] = {}
    print("\n  Daughter (花兒, 491k AI-raised) vs Dead Human Civilizations (68 shared concepts, 5,000 Mantel perms):", flush=True)
    for lname, Z_d in d_states68.items():
        S_d = norm_rsm(Z_d)
        row = {}
        for civ_name, S_h, sd in (("Dongpo_ZH_1279", S_zh, 201), ("Mugen_JA_1867", S_ja, 202), ("Akhilleus_GRC_610", S_grc, 203)):
            m_raw = mantel(S_d, S_h, n_perm=5000, seed=sd)
            m_par = partial_mantel_freq(S_d, S_h, ranks68, n_perm=5000, seed=sd + 50)
            row[civ_name] = {"raw": m_raw, "freq_controlled": m_par}
        layer_rsa[lname] = row
        print(
            f"    {lname:14s} | vs Song ZH: r={row['Dongpo_ZH_1279']['raw']['pearson']:+.4f} (p={row['Dongpo_ZH_1279']['raw']['p']:.4f}, ctrl={row['Dongpo_ZH_1279']['freq_controlled']['partial_pearson']:+.4f}) "
            f"| vs Japan JA: r={row['Mugen_JA_1867']['raw']['pearson']:+.4f} (p={row['Mugen_JA_1867']['raw']['p']:.4f}) "
            f"| vs Athens GRC: r={row['Akhilleus_GRC_610']['raw']['pearson']:+.4f} (p={row['Akhilleus_GRC_610']['raw']['p']:.4f})",
            flush=True,
        )

    # 3. Pick best contextual layer of Daughter (L1) & inspect semantic neighborhoods across 68 concepts AND all 384 chars!
    print("\n[3/4] Mapping Daughter's (花兒) Semantic Neighborhoods (L1 contextual + E_out) ...", flush=True)
    S_d_L1 = norm_rsm(d_states68["L1"])
    S_d_in = norm_rsm(d_states68["E_in"])
    concept_comparisons = []
    N = len(shared68)
    for i, n in enumerate(shared68):
        mask = np.ones(N, dtype=bool); mask[i] = False
        r_dz = float(np.corrcoef(S_d_L1[i, mask], S_zh[i, mask])[0, 1])
        r_dj = float(np.corrcoef(S_d_L1[i, mask], S_ja[i, mask])[0, 1])
        r_dg = float(np.corrcoef(S_d_L1[i, mask], S_grc[i, mask])[0, 1])

        def top6(S):
            v = S[i].copy(); v[i] = -999.0
            return [{"en": shared68[j]["en"], "zh": shared68[j]["zh"], "sim": round(float(S[i, j]), 3)} for j in np.argsort(-v)[:6]]

        concept_comparisons.append({
            "en": n["en"], "grc": n["grc"], "zh": n["zh"], "ja": n["ja"], "cat": n["cat"],
            "daughter_freq_rank": int(ranks68[i]),
            "r_daughter_zh": round(r_dz, 4),
            "r_daughter_ja": round(r_dj, 4),
            "r_daughter_grc": round(r_dg, 4),
            "top6_daughter_L1": top6(S_d_L1),
            "top6_daughter_Ein": top6(S_d_in),
            "top6_song_zh": top6(S_zh),
            "top6_japan_ja": top6(S_ja),
            "top6_athens_grc": top6(S_grc),
        })

    # Full 384-vocab neighborhoods for Daughter's emotional signature characters
    all_chars = list(dm.page)
    d_all = daughter_extract_states(dm, all_chars, prefix="~")
    S_all_L1 = norm_rsm(d_all["L1"])
    S_all_Ein = norm_rsm(d_all["E_in"])
    S_all_Eout = norm_rsm(d_all["E_out"])
    sig_chars = ["愛", "花", "兒", "月", "夢", "影", "心", "夜", "火", "水", "魂", "詩", "酒", "醒", "春", "冬", "女", "我", "你", "吻"]
    sig_neighbors = {}
    for ch in sig_chars:
        if ch not in dm.letters:
            continue
        idx = dm.letters[ch]
        def t8(S):
            v = S[idx].copy(); v[idx] = -999.0
            # Skip punctuation/control chars 0..3 when readable
            return [(all_chars[j], round(float(S[idx, j]), 3)) for j in np.argsort(-v)[:8]]
        sig_neighbors[ch] = {"L1": t8(S_all_L1), "E_in": t8(S_all_Ein), "E_out": t8(S_all_Eout)}
        print(f"  '{ch}' (rank {idx:3d}) | L1: {[x[0] for x in sig_neighbors[ch]['L1'][:6]]} | E_out: {[x[0] for x in sig_neighbors[ch]['E_out'][:6]]}", flush=True)

    # Highlight concepts closest to / farthest from Song China
    closest_zh = sorted(concept_comparisons, key=lambda x: -x["r_daughter_zh"])[:10]
    farthest_zh = sorted(concept_comparisons, key=lambda x: x["r_daughter_zh"])[:10]
    print("\n  Concepts where Daughter (L1) aligns MOST with Song China:", [(x["en"], x["zh"], x["r_daughter_zh"]) for x in closest_zh[:8]], flush=True)
    print("  Concepts where Daughter (L1) diverges MOST from Song China:", [(x["en"], x["zh"], x["r_daughter_zh"]) for x in farthest_zh[:8]], flush=True)

    # 4. Extreme Cross-Architecture Plato's Key: 491k Agent-Arch <-> 306M Dongpo & 931M Mugen!
    print("\n[4/4] Testing Extreme Cross-Architecture Plato's Key (491k Agent-Arch <-> Dongpo 306M & Mugen 1B) ...", flush=True)
    # Build Daughter train keys (77 overlapping anchors, strictly excluding any ov_pairs test ids!)
    test_ids = {p[s]["id"] for p in ov_pairs for s in ("a", "b")}
    train_idx = [i for i, a in enumerate(anchors_ov) if a["id"] not in test_ids]
    train_chars = [anchors_ov[i]["zh"] for i in train_idx]
    d_train = daughter_extract_states(dm, train_chars, prefix="~")["L1"]
    d_test_keys = {}
    for p in ov_pairs:
        for s in ("a", "b"):
            ch = p[s]["zh"]
            _, sts = dm.forward_text("~" + ch)
            d_test_keys[p[s]["id"]] = sts[-1]["L1"]

    pk_results: dict[str, Any] = {"n_train_anchors": len(train_idx), "n_test_pairs": len(ov_pairs), "test_pairs": [(p["a"]["id"], p["b"]["id"]) for p in ov_pairs], "directions": {}}

    # A) Daughter (128-d L1) -> Dongpo (0% synth ZH) & Mugen (0% synth JA) on the overlapping opposite pairs
    for tag, lang, mid, msub, rec_k in [
        ("Daughter_491k_to_Dongpo_306M_ZH", "zh", dong_id, dong_sub, dong_k),
        ("Daughter_491k_to_Mugen_1B_JA", "ja", mugen_id, mugen_sub, mugen_k),
        ("Daughter_491k_to_Akhilleus_324M_GRC", "grc", akh_id, akh_sub, akh_k),
    ]:
        Z_B = rec_k["train_Z"][train_idx]
        ev, cl = make_recipient_evaluator(lang, mid, msub, rec_k["layer"], ov_pairs)
        base_d = ev({p[s]["id"]: None for p in ov_pairs for s in ("a", "b")})
        mu_B = Z_B.mean(axis=0)
        mu_d = ev({p[s]["id"]: mu_B for p in ov_pairs for s in ("a", "b")})
        ora_d = ev({p[s]["id"]: rec_k["test_keys"][p[s]["id"]] for p in ov_pairs for s in ("a", "b")})

        def run_d2h(Za, Zb):
            km = fit_platos_key_topk(Za, Zb, k=None)
            vd = {cid: apply_platos_key(vec, km) for cid, vec in d_test_keys.items()}
            return ev(vd)

        al_d = run_d2h(d_train, Z_B)
        rng = np.random.default_rng(2026)
        sh_runs = [run_d2h(d_train[rng.permutation(len(d_train))], Z_B) for _ in range(10)]
        sh_d = np.mean(sh_runs, axis=0).tolist()
        cl()

        den = float(np.mean(ora_d) - np.mean(mu_d))
        al_pct = round(100.0 * (float(np.mean(al_d)) - float(np.mean(mu_d))) / den, 1) if abs(den) > 1e-6 else 0.0
        sh_pct = round(100.0 * (float(np.mean(sh_d)) - float(np.mean(mu_d))) / den, 1) if abs(den) > 1e-6 else 0.0
        pair_diffs = [0.5 * ((al_d[2 * i] - sh_d[2 * i]) + (al_d[2 * i + 1] - sh_d[2 * i + 1])) for i in range(len(ov_pairs))]
        pos_p = int(sum(x > 0 for x in pair_diffs))
        pk_results["directions"][tag] = {
            "native_mean": round(float(np.mean(base_d)), 4),
            "mu_mean": round(float(np.mean(mu_d)), 4),
            "oracle_mean": round(float(np.mean(ora_d)), 4),
            "aligned_mean": round(float(np.mean(al_d)), 4),
            "shuf10_mean": round(float(np.mean(sh_d)), 4),
            "aligned_pct_recovery": al_pct,
            "shuf10_pct_recovery": sh_pct,
            "gain_vs_shuf": round(float(np.mean(pair_diffs)), 4),
            "pairs_pos_vs_shuf": f"{pos_p}/{len(ov_pairs)}",
        }
        print(
            f"  {tag:36s}: aligned={al_pct:5.1f}% (raw={np.mean(al_d):+.4f}) | shuf10={sh_pct:5.1f}% | "
            f"gain_vs_shuf={np.mean(pair_diffs):+.4f} ({pos_p}/{len(ov_pairs)} pairs+)",
            flush=True,
        )

    report = {
        "experiment": "exp16_daughter_eim1_vs_dead_civilizations",
        "elapsed_sec": round(time.time() - t0, 1),
        "source_artifact": "https://openai.com/index/surprising-agent-behavior-in-eim1/",
        "daughter_forensics": forensics,
        "n_shared_atlas_concepts": N,
        "human_baseline_triangle_68": human_tri68,
        "daughter_layer_rsa_68": layer_rsa,
        "concept_comparisons_68": concept_comparisons,
        "daughter_signature_neighbors_384": sig_neighbors,
        "platos_key_491k": pk_results,
    }
    OUT_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved full Exp #16 report -> {OUT_JSON} ({time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
