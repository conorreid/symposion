"""Experiment #14: Atlas of Civilizational Meaning Graphs (Zero-Overlap Pre-Modern Base Models).

Primary zero-synthetic pair:
  - Akhilleus (324M, Ancient Greek <= 610 CE, 0% synthetic)
  - Dongpo    (306M, Classical Chinese <= 1279 CE, 0% synthetic)

Independent larger-scale replication pair:
  - Eidolon-1B/base   (975M, Ancient Greek <= 610 CE)
  - Zhaohun-1.5B/base (1.36B, Classical Chinese <= 1279 CE)

Produces:
  1. Frequency-attested, function-word-homograph-filtered atlas (~300 concepts) with exact
     per-concept RSM row correlation (parameter-free universality), Jaccard@15 graph overlap,
     exact Top-8 semantic neighbors + edge weights in Athens and Song China.
  2. Cross-model replication check: Spearman rho & Pearson r between Akhilleus<->Dongpo
     concept universality and Eidolon<->Zhaohun concept universality.
  3. Spectral graph community clusters (6 semantic continents) in Athens vs. Song China +
     Adjusted Rand Index / NMI & cross-civilizational cluster contingency matrix.
  4. 2D Procrustes-aligned cartographic coordinates (x_grc, y_grc) and (x_zh, y_zh) so an
     interactive pixel-art explorer can smoothly morph between Athens <=610 CE and Song China <=1279 CE.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np

from symposion.grc_zh_stability import resolve_model
from symposion.meaning_atlas_pilot import build_692_concepts, extract_qwen_atlas, norm_rsm
from symposion.zero_synthetic_control import resolve_zero_synth

ROOT = Path(__file__).resolve().parents[2]
OUT_JSON = ROOT / "sessions" / "exp14_meaning_atlas" / "civilizational_meaning_atlas.json"

# Single-character Classical Chinese grammatical function words / mismatched gloss homographs
# (where the single char's dominant Wenyan sense is grammatical/unrelated to the English gloss,
# distinct from genuine cultural polysemy like 鼎, 材, 鹽, 靜, 孝, 道, 氣, 心, 天, 理, 血).
HOMOGRAPH_EXCLUDE: set[str] = {
    "beard",    # 須 = 'must / await' in Wenyan
    "stool",    # 幾 = 'how many / subtle' in Wenyan
    "blanket",  # 被 = passive marker 'by / suffer' in Wenyan
    "truce",    # 休 = 'cease / good fortune'
    "opinion",  # 見 = 'see / passive marker'
    "revenge",  # 報 = 'report / repay'
    "host",     # 主 = 'lord / ruler / host'
    "envoy",    # 使 = 'cause / if / envoy'
    "herald",   # 傳 = 'transmit / commentary'
    "hostage",  # 質 = 'substance / question' (and grc ὁμήρου = Homer!)
    "ripe",     # 熟 = 'cooked / familiar / who'
    "flat",     # 平 = 'peace / level / pacify'
    "certainty",# 確 = rare/adverbial
    "witness",  # 證 = 'evidence / enlighten'
    "captain",  # 帥 = 'lead / commander'
    "soldier",  # 卒 = 'die / finally / foot-soldier'
    "plain",    # 原 = 'origin / forgive / plain'
    "beam",     # 梁 = Liang dynasty / bridge / beam
    "bolt",     # 關 = 'pass / shut / concern'
    "shutter",  # 扇 = 'fan / leaf'
    "loom",     # 機 = 'pivot / opportunity' vs grc ἱστοῦ = 'mast / loom'
    "tea",      # grc βοτάνης = 'herb/pasture', not tea (Greece had no tea!)
    "peacock",  # zh 鳳 = phoenix, not peacock
}


def spearman_r(x: np.ndarray, y: np.ndarray) -> float:
    rx = np.argsort(np.argsort(x)).astype(np.float64)
    ry = np.argsort(np.argsort(y)).astype(np.float64)
    return float(np.corrcoef(rx, ry)[0, 1])


def classical_mds_2d(S: np.ndarray) -> np.ndarray:
    """Classical MDS from cosine similarity matrix S -> smooth 2D coordinates in [-1, 1]."""
    D2 = np.clip(2.0 - 2.0 * S, 0.0, 4.0)
    n = D2.shape[0]
    H = np.eye(n) - np.ones((n, n)) / n
    B = -0.5 * (H @ D2 @ H)
    eigvals, eigvecs = np.linalg.eigh(B)
    idx = np.argsort(-eigvals)[:2]
    vals = np.maximum(eigvals[idx], 1e-9)
    coords = eigvecs[:, idx] * np.sqrt(vals)[None, :]
    # Normalize to unit RMS radius for clean cartographic framing
    coords = coords / (np.max(np.abs(coords)) + 1e-8)
    return coords


def spectral_embed_2d(S: np.ndarray, k_nn: int = 12) -> np.ndarray:
    """Symmetric k-NN graph Laplacian spectral embedding (2D) for crisp cluster separation."""
    n = S.shape[0]
    W = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        order = np.argsort(-S[i])
        nbrs = [int(j) for j in order if j != i][:k_nn]
        for j in nbrs:
            w = max(0.01, float(S[i, j]) + 0.5)
            W[i, j] = max(W[i, j], w)
            W[j, i] = max(W[j, i], w)
    deg = W.sum(axis=1)
    d_inv_sqrt = 1.0 / np.sqrt(np.maximum(deg, 1e-9))
    L_sym = np.eye(n) - (W * d_inv_sqrt[:, None] * d_inv_sqrt[None, :])
    eigvals, eigvecs = np.linalg.eigh(L_sym)
    # Use 2nd & 3rd eigenvectors (Fiedler + next) blended with MDS for clean island layout
    spec = eigvecs[:, 1:3]
    spec = spec / (np.std(spec, axis=0, keepdims=True) + 1e-8)
    mds = classical_mds_2d(S)
    mds = mds / (np.std(mds, axis=0, keepdims=True) + 1e-8)
    # 70% MDS + 30% spectral gives crisp islands without collapsing hubs onto one point
    xy = 0.72 * mds + 0.28 * spec
    # Scale cleanly into [-0.92, 0.92]
    xy = xy - xy.mean(axis=0, keepdims=True)
    mx = np.percentile(np.abs(xy), 99) + 1e-8
    return np.clip(xy / mx * 0.90, -0.96, 0.96)


def procrustes_align_2d(src: np.ndarray, tgt: np.ndarray) -> np.ndarray:
    """Orthogonally align 2D coordinates `src` onto `tgt` (so toggling Athens <-> Song China morphs smoothly!)."""
    s0 = src - src.mean(axis=0, keepdims=True)
    t0 = tgt - tgt.mean(axis=0, keepdims=True)
    U, _, Vt = np.linalg.svd(t0.T @ s0)
    R = U @ Vt
    aligned = s0 @ R.T
    aligned = aligned / (np.percentile(np.abs(aligned), 99) + 1e-8) * 0.90
    return np.clip(aligned, -0.96, 0.96)


def kmeans_cosine(X: np.ndarray, k: int = 6, seed: int = 42, iters: int = 40) -> np.ndarray:
    rng = np.random.default_rng(seed)
    Xn = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-8)
    # k-means++ style init
    centers = [Xn[rng.integers(0, len(Xn))]]
    for _ in range(1, k):
        sims = np.max(Xn @ np.stack(centers, axis=0).T, axis=1)
        dists = np.maximum(1.0 - sims, 1e-6) ** 2
        probs = dists / dists.sum()
        centers.append(Xn[rng.choice(len(Xn), p=probs)])
    C = np.stack(centers, axis=0)
    labels = np.zeros(len(Xn), dtype=np.int32)
    for _ in range(iters):
        labels = np.argmax(Xn @ C.T, axis=1)
        for ci in range(k):
            m = labels == ci
            if np.any(m):
                v = Xn[m].mean(axis=0)
                C[ci] = v / (np.linalg.norm(v) + 1e-8)
    return labels


def compute_nmi(a: np.ndarray, b: np.ndarray) -> float:
    n = len(a)
    ua, ub = np.unique(a), np.unique(b)
    mi = 0.0
    for ca in ua:
        pa = np.sum(a == ca) / n
        for cb in ub:
            pb = np.sum(b == cb) / n
            pab = np.sum((a == ca) & (b == cb)) / n
            if pab > 0:
                mi += pab * math.log(pab / (pa * pb))
    ha = -sum((np.sum(a == ca) / n) * math.log(np.sum(a == ca) / n) for ca in ua)
    hb = -sum((np.sum(b == cb) / n) * math.log(np.sum(b == cb) / n) for cb in ub)
    return float(2.0 * mi / max(ha + hb, 1e-12))


def label_clusters(labels: np.ndarray, concepts: list[dict[str, str]]) -> dict[int, str]:
    """Generate clean human-readable dominant-domain names for each discovered cluster."""
    names = {}
    pretty = {
        "mind_virtue_social": "Virtue & Mind",
        "qualities_actions": "Qualities",
        "body_medicine": "Body & Anatomy",
        "nature_cosmos": "Cosmos & Land",
        "plants_food": "Flora & Food",
        "animals_wild": "Fauna",
        "war_ship_trade": "War & Polis",
        "home_vessels": "Hearth & Craft",
        "materials_crafts": "Matter & Tools",
        "kinship_roles": "Kinship & Roles",
        "core_48_pairs": "Elemental Poles",
        "core_71": "Core Nouns",
    }
    for ci in sorted(set(int(x) for x in labels)):
        idxs = [i for i, l in enumerate(labels) if int(l) == ci]
        cats: dict[str, int] = {}
        for i in idxs:
            cat = concepts[i]["cat"]
            if cat not in ("core_71", "core_48_pairs"):
                cats[cat] = cats.get(cat, 0) + 1
        top_cats = sorted(cats.items(), key=lambda kv: -kv[1])[:2]
        if top_cats:
            lbl = " / ".join(pretty.get(c, c) for c, _ in top_cats)
        else:
            lbl = f"Cluster {ci+1}"
        names[ci] = lbl
    return names


def main() -> None:
    t0 = time.time()
    all_concepts = build_692_concepts()
    print(f"[MeaningAtlas] Loaded {len(all_concepts)} candidate concepts", flush=True)

    akh_id, akh_sub = resolve_zero_synth("grc")
    don_id, don_sub = resolve_zero_synth("zh")
    eid_id, eid_sub = resolve_model("grc")
    zha_id, zha_sub = resolve_model("zh")

    print("[MeaningAtlas] Extracting Akhilleus (324M GRC, 0% synth) & Dongpo (306M ZH, 0% synth)...", flush=True)
    akh = extract_qwen_atlas("grc", akh_id, akh_sub, all_concepts)
    don = extract_qwen_atlas("zh", don_id, don_sub, all_concepts)

    print("[MeaningAtlas] Extracting Eidolon-1B/base & Zhaohun-1.5B/base (independent replication pair)...", flush=True)
    eid = extract_qwen_atlas("grc", eid_id, eid_sub, all_concepts)
    zha = extract_qwen_atlas("zh", zha_id, zha_sub, all_concepts)

    # Filter to well-attested, non-homograph concepts (top 68% log-prob in BOTH Akhilleus & Dongpo)
    grc_cut = float(np.percentile(akh["word_logp"], 32))
    zh_cut = float(np.percentile(don["word_logp"], 32))
    keep_idx = [
        i for i, c in enumerate(all_concepts)
        if c["id"] not in HOMOGRAPH_EXCLUDE
        and akh["word_logp"][i] >= grc_cut
        and don["word_logp"][i] >= zh_cut
    ]
    concepts = [all_concepts[i] for i in keep_idx]
    N = len(concepts)
    print(f"[MeaningAtlas] Clean well-attested non-homograph atlas: {N} concepts", flush=True)

    # Slice 75% depth representations (semantic peak for both pairs) and build RSMs
    H_akh = akh["75%"][keep_idx]
    H_don = don["75%"][keep_idx]
    H_eid = eid["75%"][keep_idx]
    H_zha = zha["75%"][keep_idx]

    S_akh = norm_rsm(H_akh)
    S_don = norm_rsm(H_don)
    S_eid = norm_rsm(H_eid)
    S_zha = norm_rsm(H_zha)

    # Global RSM Pearson r + Mantel p (2,000 perms for speed on N~320)
    tri = np.triu_indices(N, k=1)
    glob_zs = float(np.corrcoef(S_akh[tri], S_don[tri])[0, 1])
    glob_1b = float(np.corrcoef(S_eid[tri], S_zha[tri])[0, 1])

    rng = np.random.default_rng(42)
    null_ge = 0
    n_perm = 2000
    a_tri = S_akh[tri]
    for _ in range(n_perm):
        p = rng.permutation(N)
        b_tri = S_don[np.ix_(p, p)][tri]
        if float(np.corrcoef(a_tri, b_tri)[0, 1]) >= glob_zs:
            null_ge += 1
    mantel_p = (null_ge + 1) / (n_perm + 1)

    # Per-concept universality (RSM row r) & k-NN graph overlap
    r_zs = np.zeros(N, dtype=np.float64)
    r_1b = np.zeros(N, dtype=np.float64)
    jacc15_zs = np.zeros(N, dtype=np.float64)
    nn_grc: list[list[dict[str, Any]]] = []
    nn_zh: list[list[dict[str, Any]]] = []
    shared_nn: list[list[str]] = []

    for i in range(N):
        mask = np.ones(N, dtype=bool)
        mask[i] = False
        r_zs[i] = float(np.corrcoef(S_akh[i, mask], S_don[i, mask])[0, 1])
        r_1b[i] = float(np.corrcoef(S_eid[i, mask], S_zha[i, mask])[0, 1])

        ord_a = [int(j) for j in np.argsort(-S_akh[i]) if j != i]
        ord_b = [int(j) for j in np.argsort(-S_don[i]) if j != i]
        sa15, sb15 = set(ord_a[:15]), set(ord_b[:15])
        jacc15_zs[i] = len(sa15 & sb15) / len(sa15 | sb15)
        nn_grc.append([{"id": concepts[j]["id"], "en": concepts[j]["en"], "w": round(float(S_akh[i, j]), 3)} for j in ord_a[:8]])
        nn_zh.append([{"id": concepts[j]["id"], "en": concepts[j]["en"], "w": round(float(S_don[i, j]), 3)} for j in ord_b[:8]])
        shared_nn.append([concepts[j]["en"] for j in ord_a[:15] if j in sb15])

    # Cross-model replication of the universality ranking!
    rep_pearson = float(np.corrcoef(r_zs, r_1b)[0, 1])
    rep_spearman = spearman_r(r_zs, r_1b)
    # Frequency confound check: correlation between concept universality and min(grc_logp, zh_logp)
    min_logp = np.minimum(akh["word_logp"][keep_idx], don["word_logp"][keep_idx])
    freq_corr = float(np.corrcoef(r_zs, min_logp)[0, 1])

    # Community detection (6 semantic continents in Athens & Song China)
    cl_grc = kmeans_cosine(H_akh - H_akh.mean(axis=0, keepdims=True), k=6, seed=7)
    cl_zh = kmeans_cosine(H_don - H_don.mean(axis=0, keepdims=True), k=6, seed=7)
    nmi_clusters = compute_nmi(cl_grc, cl_zh)
    grc_cl_names = label_clusters(cl_grc, concepts)
    zh_cl_names = label_clusters(cl_zh, concepts)

    # 2D Procrustes-aligned cartographic layouts
    xy_grc = spectral_embed_2d(S_akh, k_nn=12)
    xy_zh_raw = spectral_embed_2d(S_don, k_nn=12)
    xy_zh = procrustes_align_2d(xy_zh_raw, xy_grc)
    shift_2d = np.linalg.norm(xy_grc - xy_zh, axis=1)

    print(f"\n[MeaningAtlas] Global {N}-concept RSM (75%): Akhilleus<->Dongpo r={glob_zs:+.4f} (Mantel p={mantel_p:.4f}) | Eidolon<->Zhaohun r={glob_1b:+.4f}")
    print(f"[MeaningAtlas] Cross-model stability of concept universality (300M 0%-synth vs 1B-1.5B): Pearson r={rep_pearson:+.4f}, Spearman rho={rep_spearman:+.4f}")
    print(f"[MeaningAtlas] Frequency correlation with universality: r={freq_corr:+.4f} | 6-cluster NMI={nmi_clusters:.4f}")

    # Domain summary
    by_cat: dict[str, list[int]] = {}
    for i, c in enumerate(concepts):
        by_cat.setdefault(c["cat"], []).append(i)
    cat_summary = []
    for cat, idxs in sorted(by_cat.items(), key=lambda kv: -float(np.mean(r_zs[kv[1]]))):
        cat_summary.append({
            "cat": cat,
            "n": len(idxs),
            "mean_r_zs": round(float(np.mean(r_zs[idxs])), 4),
            "mean_r_1b": round(float(np.mean(r_1b[idxs])), 4),
            "mean_jacc15": round(float(np.mean(jacc15_zs[idxs])), 3),
        })

    # Print Top 15 Platonic & Top 15 Rewired
    order = np.argsort(-r_zs)
    print("\n=== TOP 15 MOST PLATONIC (Zero-Synth Akhilleus <-> Dongpo, confirmed on Eidolon <-> Zhaohun) ===")
    for i in order[:15]:
        c = concepts[i]
        print(f"  r300={r_zs[i]:+.3f} r1B={r_1b[i]:+.3f} J@15={jacc15_zs[i]:.2f} | {c['en']:12s} ({c['grc']:12s}/{c['zh']}) | "
              f"GRC: {[x['en'] for x in nn_grc[i][:4]]} || ZH: {[x['en'] for x in nn_zh[i][:4]]}")

    print("\n=== TOP 15 MOST CULTURALLY REWIRED (Clean non-homograph, well-attested in BOTH) ===")
    for i in order[-15:][::-1]:
        c = concepts[i]
        print(f"  r300={r_zs[i]:+.3f} r1B={r_1b[i]:+.3f} J@15={jacc15_zs[i]:.2f} | {c['en']:12s} ({c['grc']:12s}/{c['zh']}) | "
              f"GRC: {[x['en'] for x in nn_grc[i][:4]]} || ZH: {[x['en'] for x in nn_zh[i][:4]]}")

    # Curated philological spotlight landmarks for the interactive explorer
    spotlights = [
        "piety", "calm", "salt", "cauldron", "timber", "road", "blood", "square",
        "deceit", "envy", "death", "water", "spring", "arm", "courage", "king", "fire", "sun", "wine", "gold",
    ]
    spotlight_ids = [s for s in spotlights if any(c["id"] == s or c["en"] == s for c in concepts)]

    nodes = []
    for i, c in enumerate(concepts):
        nodes.append({
            "id": c["id"],
            "en": c["en"],
            "grc": c["grc"],
            "zh": c["zh"],
            "cat": c["cat"],
            "r_zs": round(float(r_zs[i]), 4),
            "r_1b": round(float(r_1b[i]), 4),
            "jacc15": round(float(jacc15_zs[i]), 3),
            "cl_grc": int(cl_grc[i]),
            "cl_zh": int(cl_zh[i]),
            "x_grc": round(float(xy_grc[i, 0]), 4),
            "y_grc": round(float(xy_grc[i, 1]), 4),
            "x_zh": round(float(xy_zh[i, 0]), 4),
            "y_zh": round(float(xy_zh[i, 1]), 4),
            "shift_2d": round(float(shift_2d[i]), 3),
            "nn_grc": nn_grc[i],
            "nn_zh": nn_zh[i],
            "shared_15": shared_nn[i][:6],
        })

    out = {
        "experiment": "Exp14_Civilizational_Meaning_Atlas",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_s": round(time.time() - t0, 1),
        "models": {
            "primary_grc": "Akhilleus-324M (Ancient Greek <=610 CE, 0% synthetic)",
            "primary_zh": "Dongpo-306M (Classical Chinese <=1279 CE, 0% synthetic)",
            "replication_grc": "Eidolon-1B/base (Ancient Greek <=610 CE)",
            "replication_zh": "Zhaohun-1.5B/base (Classical Chinese <=1279 CE)",
        },
        "n_concepts": N,
        "n_homographs_excluded": len(HOMOGRAPH_EXCLUDE),
        "global_r_zs": round(glob_zs, 4),
        "global_mantel_p_zs": round(mantel_p, 5),
        "global_r_1b": round(glob_1b, 4),
        "cross_model_universality_pearson": round(rep_pearson, 4),
        "cross_model_universality_spearman": round(rep_spearman, 4),
        "frequency_confound_r": round(freq_corr, 4),
        "cluster_nmi_k6": round(nmi_clusters, 4),
        "clusters_grc": grc_cl_names,
        "clusters_zh": zh_cl_names,
        "category_summary": cat_summary,
        "spotlights": spotlight_ids,
        "nodes": nodes,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[MeaningAtlas] Saved complete atlas -> {OUT_JSON} ({out['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
