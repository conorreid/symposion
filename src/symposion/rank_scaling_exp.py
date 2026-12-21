"""Rank-Scaling and Anchor-Count Curve for Plato's Key on Zero-Overlap Pre-Modern Models.

Replicates the rank-scaling analysis of Cheng, Liu, Yau, & Re (Hazy Research, Nov 2026)
("Plato's Key") on strictly time-quarantined, zero-overlap pure pretrained base models:
  - Eidolon-1B/base   (975M Qwen3, Ancient Greek <= 610 CE, L35% = L9)
  - Zhaohun-1.5B/base (1.36B Qwen3, Classical Chinese <= 1279 CE, L35% = L10)
  - ChronoGPT-1999    (1.55B 52L U-Net ReLU^2 NanoGPT, English <= 1999-12-31, block 17)

Uses a ~600-concept strictly disjoint, purity-verified pre-modern anchor lexicon
(`data/anchors_600.json`, seeded with the exact 71 core anchors from Exp 2 so N=71
matches the prior baseline identically) and evaluates two scaling axes on the exact
24 held-out opposite swap pairs (48 swaps/direction):

  1. PCA Rank Truncation Sweep (all N anchors):
       k in [16, 32, 64, 128, 256, 384, 512, "full"]
     At each rank k:
       - Top-k PCA subspaces Q_A (d_A x k), Q_B (d_B x k) of centered donor/recipient anchors
       - Orthogonal Procrustes rotation R_sub in O(k) embedded as R = Q_B R_sub Q_A^T
       - Subspace-matched global Frobenius scale s = ||Z_B Q_B||_F / ||Z_A Q_A||_F
       - 5-seed subspace-matched Haar-random orthogonal controls (same Q_A, Q_B, mu_B, s)
       - Mean-anchor erasure baseline mu_B, no-swap baseline, and self-swap ceiling
       - 5,000-replicate paired bootstrap 95% CIs vs mu_B and vs 5-seed random rotation

  2. Anchor-Count Scaling Sweep (full rank r = min(N-1, d_A, d_B) AND fixed rank k=128):
       N in [32, 71 (core_71), 150, 300, 450, N_max]
     Directly measures how scaling from N=71 hand-curated anchors to N~600 changes
     transfer margin, % of self-swap span above mu_B, and swap-beat-mu_B rate.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, GPT2TokenizerFast

from symposion.cross_arch_chronogpt import EN_SWAP_CONT, en_word, load_chronogpt
from symposion.grc_zh_stability import paired_boot, resolve_model
from symposion.platonic_exp import HEADERS
from symposion.platos_key_base_replication import get_all_24_pairs
from symposion.platos_key_exp import apply_platos_key
from symposion.platos_key_latin import KEY_FRAMES_ALL, SWAP_FRAMES_ALL

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_LEXICON = ROOT / "data" / "anchors_600.json"
DEFAULT_OUT = ROOT / "sessions" / "exp13_platos_key" / "rank_scaling_600_report.json"


def fit_platos_key_topk(
    Z_A: np.ndarray,
    Z_B: np.ndarray,
    k: int | None = None,
) -> dict[str, Any]:
    """Closed-form top-k PCA + Orthogonal Procrustes Plato's Key map.

    When k is None (or k >= min(N-1, d_A, d_B)), reduces exactly to full-rank
    orthogonal Procrustes on the anchor span.
    """
    Z_A64 = np.asarray(Z_A, dtype=np.float64)
    Z_B64 = np.asarray(Z_B, dtype=np.float64)
    mu_A = Z_A64.mean(axis=0)
    mu_B = Z_B64.mean(axis=0)
    Zc_A = Z_A64 - mu_A
    Zc_B = Z_B64 - mu_B

    _, s_A, Vt_A = np.linalg.svd(Zc_A, full_matrices=False)
    _, s_B, Vt_B = np.linalg.svd(Zc_B, full_matrices=False)

    # Effective numerical rank of each centered anchor matrix
    eps = 1e-8
    rank_A = int(np.sum(s_A > eps * (s_A[0] if len(s_A) else 1.0)))
    rank_B = int(np.sum(s_B > eps * (s_B[0] if len(s_B) else 1.0)))
    r_max = min(rank_A, rank_B)
    r = r_max if k is None else min(int(k), r_max)

    Q_A = Vt_A[:r].T  # (d_A, r)
    Q_B = Vt_B[:r].T  # (d_B, r)
    A_r = Zc_A @ Q_A  # (N, r)
    B_r = Zc_B @ Q_B  # (N, r)

    # Orthogonal Procrustes in R^r: maximize tr(R_sub^T (B_r^T A_r))
    U, _, Vt = np.linalg.svd(B_r.T @ A_r, full_matrices=False)
    R_sub = U @ Vt  # (r, r) orthogonal
    R = (Q_B @ R_sub @ Q_A.T).astype(np.float32)

    norm_A = float(np.linalg.norm(A_r, ord="fro"))
    norm_B = float(np.linalg.norm(B_r, ord="fro"))
    s = norm_B / max(norm_A, 1e-12)

    var_A_total = float(np.sum(s_A**2))
    var_B_total = float(np.sum(s_B**2))
    var_A_pct = 100.0 * float(np.sum(s_A[:r] ** 2)) / max(var_A_total, 1e-12)
    var_B_pct = 100.0 * float(np.sum(s_B[:r] ** 2)) / max(var_B_total, 1e-12)

    return {
        "mu_A": mu_A.astype(np.float32),
        "mu_B": mu_B.astype(np.float32),
        "R": R,
        "s": float(s),
        "Q_A": Q_A.astype(np.float32),
        "Q_B": Q_B.astype(np.float32),
        "rank": int(r),
        "rank_max": int(r_max),
        "var_A_pct": round(var_A_pct, 2),
        "var_B_pct": round(var_B_pct, 2),
    }


def make_random_key_map_topk(key_map: dict[str, Any], seed: int) -> dict[str, Any]:
    """Subspace-matched Haar-random orthogonal control in the exact rank-r PCA subspace."""
    rng = np.random.default_rng(seed)
    Q_A = key_map["Q_A"].astype(np.float64)
    Q_B = key_map["Q_B"].astype(np.float64)
    r = Q_A.shape[1]
    G = rng.standard_normal((r, r))
    Q_rand, R_tri = np.linalg.qr(G)
    # Enforce uniform Haar sign convention on QR
    signs = np.sign(np.diag(R_tri))
    signs[signs == 0] = 1.0
    Q_rand = Q_rand * signs[None, :]
    R_rand = (Q_B @ Q_rand @ Q_A.T).astype(np.float32)
    return {
        "mu_A": key_map["mu_A"],
        "mu_B": key_map["mu_B"],
        "R": R_rand,
        "s": key_map["s"],
    }


def extract_qwen_keys_batched(
    lang: str,
    model_id: str,
    subfolder: str,
    anchors: list[dict[str, str]],
    all_pairs: list[dict[str, Any]],
    batch_size: int = 32,
) -> dict[str, Any]:
    """Batched extraction of L35% subject-final hidden states for Qwen3 models."""
    dev = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    kw = {"subfolder": subfolder} if subfolder else {}
    tok = AutoTokenizer.from_pretrained(model_id, **kw)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float32, **kw).to(dev)
    model.eval()
    l35 = max(1, round(model.config.num_hidden_layers * 0.35))
    hdr = HEADERS[lang]
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    def batch_extract(words: list[str]) -> np.ndarray:
        id_lists = [tok.encode(hdr + KEY_FRAMES_ALL[lang](w), add_special_tokens=False) for w in words]
        out_vecs: list[np.ndarray] = []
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
                hs = model(input_ids=inp, attention_mask=mask, output_hidden_states=True).hidden_states[l35]
            vecs = hs[torch.arange(B, device=dev), last_pos, :].float().cpu().numpy()
            out_vecs.append(vecs)
        return np.concatenate(out_vecs, axis=0)

    train_Z = batch_extract([a[lang] for a in anchors])
    test_ids: list[str] = []
    test_words: list[str] = []
    for pair in all_pairs:
        for side in ("a", "b"):
            test_ids.append(pair[side]["id"])
            test_words.append(pair[side][lang])
    test_mat = batch_extract(test_words)
    test_keys = {cid: test_mat[i] for i, cid in enumerate(test_ids)}

    del model
    if dev == "mps":
        torch.mps.empty_cache()
    return {"layer": l35, "train_Z": train_Z, "test_keys": test_keys}


def extract_chrono_keys_batched(
    model: Any,
    tok: GPT2TokenizerFast,
    device: str,
    anchors: list[dict[str, str]],
    all_pairs: list[dict[str, Any]],
    batch_size: int = 32,
) -> dict[str, Any]:
    """Batched extraction of ChronoGPT block l35 (17 of 52) subject-final residual stream.

    Causal SDPA ensures right-padding with eos_token_id leaves positions <= len(seq)-1 exact.
    """
    n_layers = len(model.blocks)
    l35 = max(1, round(n_layers * 0.35)) - 1
    pad_id = tok.eos_token_id
    captured: list[torch.Tensor] = []

    def cap_hook(_m, _i, out):
        captured.append(out.detach().float().cpu())

    handle = model.blocks[l35].register_forward_hook(cap_hook)
    try:
        def batch_extract(words: list[str]) -> np.ndarray:
            id_lists = [tok.encode(f"On {w}", add_special_tokens=False) for w in words]
            out_vecs: list[np.ndarray] = []
            for start in range(0, len(id_lists), batch_size):
                chunk = id_lists[start : start + batch_size]
                max_len = max(len(s) for s in chunk)
                B = len(chunk)
                inp = torch.full((B, max_len), pad_id, dtype=torch.long, device=device)
                last_pos = []
                for bi, s in enumerate(chunk):
                    inp[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
                    last_pos.append(len(s) - 1)
                captured.clear()
                with torch.no_grad():
                    model(inp)
                h = captured[0]  # (B, T, d) on cpu
                vecs = np.stack([h[bi, last_pos[bi]].numpy() for bi in range(B)], axis=0)
                out_vecs.append(vecs)
            return np.concatenate(out_vecs, axis=0)

        train_Z = batch_extract([a["en"] for a in anchors])
        test_ids: list[str] = []
        test_words: list[str] = []
        for pair in all_pairs:
            for side in ("a", "b"):
                cid = pair[side]["id"]
                test_ids.append(cid)
                test_words.append(en_word(cid))
        test_mat = batch_extract(test_words)
        test_keys = {cid: test_mat[i] for i, cid in enumerate(test_ids)}
    finally:
        handle.remove()

    return {"layer": l35, "train_Z": train_Z, "test_keys": test_keys}


def make_qwen_evaluator(
    rec_lang: str,
    rec_model_id: str,
    rec_subfolder: str,
    l35: int,
    all_pairs: list[dict[str, Any]],
):
    dev = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    kw = {"subfolder": rec_subfolder} if rec_subfolder else {}
    tok = AutoTokenizer.from_pretrained(rec_model_id, **kw)
    model = AutoModelForCausalLM.from_pretrained(rec_model_id, dtype=torch.float32, **kw).to(dev)
    model.eval()
    hdr = HEADERS[rec_lang]
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    items = []
    for pair in all_pairs:
        for s_side, t_side in (("a", "b"), ("b", "a")):
            src, tgt = pair[s_side], pair[t_side]
            key_ids = tok.encode(hdr + KEY_FRAMES_ALL[rec_lang](src[rec_lang]), add_special_tokens=False)
            full_ids = tok.encode(hdr + SWAP_FRAMES_ALL[rec_lang](src[rec_lang]), add_special_tokens=False)
            sc_ids = tok.encode(src["cont"][rec_lang], add_special_tokens=False)
            tc_ids = tok.encode(tgt["cont"][rec_lang], add_special_tokens=False)
            items.append((src["id"], tgt["id"], len(key_ids) - 1, full_ids, sc_ids, tc_ids))

    def eval_vdict(vdict: dict[str, np.ndarray | None]) -> list[float]:
        def batch_lp(cont_idx: int) -> list[float]:
            seqs = [it[3] + it[cont_idx] for it in items]
            p_lens = [len(it[3]) for it in items]
            c_lens = [len(it[cont_idx]) for it in items]
            s_pos = [it[2] for it in items]
            max_len = max(len(s) for s in seqs)
            B = len(seqs)
            inp = torch.full((B, max_len), pad_id, dtype=torch.long, device=dev)
            mask = torch.zeros((B, max_len), dtype=torch.long, device=dev)
            for bi, s in enumerate(seqs):
                inp[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
                mask[bi, : len(s)] = 1

            swap_vecs = [vdict.get(it[1]) for it in items]
            has_swap = any(v is not None for v in swap_vecs)
            handle = None
            if has_swap:
                v_mat = torch.tensor(np.stack(swap_vecs, axis=0), dtype=torch.float32, device=dev)
                pos_t = torch.tensor(s_pos, dtype=torch.long, device=dev)
                b_idx = torch.arange(B, device=dev)

                def hook(_m, _i, out):
                    h = out[0] if isinstance(out, tuple) else out
                    h = h.clone()
                    h[b_idx, pos_t, :] = v_mat
                    return (h,) + out[1:] if isinstance(out, tuple) else h

                handle = model.model.layers[l35 - 1].register_forward_hook(hook)
            try:
                with torch.no_grad():
                    logits = model(input_ids=inp, attention_mask=mask).logits.float()
                out_lps = []
                for bi in range(B):
                    pl, cl = p_lens[bi], c_lens[bi]
                    lsm = F.log_softmax(logits[bi, pl - 1 : pl - 1 + cl], dim=-1)
                    tgt = inp[bi, pl : pl + cl]
                    out_lps.append(float(lsm[torch.arange(cl, device=dev), tgt].mean().item()))
                return out_lps
            finally:
                if handle is not None:
                    handle.remove()

        lp_sc = batch_lp(4)
        lp_tc = batch_lp(5)
        return [t - s for s, t in zip(lp_sc, lp_tc)]

    def cleanup():
        nonlocal model
        del model
        if dev == "mps":
            torch.mps.empty_cache()

    return eval_vdict, cleanup


def make_chrono_evaluator(
    model: Any,
    tok: GPT2TokenizerFast,
    device: str,
    l35: int,
    all_pairs: list[dict[str, Any]],
    batch_size: int = 24,
):
    pad_id = tok.eos_token_id
    items = []
    for pair in all_pairs:
        for s_side, t_side in (("a", "b"), ("b", "a")):
            src_id, tgt_id = pair[s_side]["id"], pair[t_side]["id"]
            key_ids = tok.encode(f"On {en_word(src_id)}", add_special_tokens=False)
            full_ids = tok.encode(f"On {en_word(src_id)}: its nature is that ", add_special_tokens=False)
            sc_ids = tok.encode(EN_SWAP_CONT[src_id], add_special_tokens=False)
            tc_ids = tok.encode(EN_SWAP_CONT[tgt_id], add_special_tokens=False)
            items.append((src_id, tgt_id, len(key_ids) - 1, full_ids, sc_ids, tc_ids))

    def eval_vdict(vdict: dict[str, np.ndarray | None]) -> list[float]:
        def batch_lp(cont_idx: int) -> list[float]:
            out_lps: list[float] = []
            for start in range(0, len(items), batch_size):
                chunk = items[start : start + batch_size]
                seqs = [it[3] + it[cont_idx] for it in chunk]
                p_lens = [len(it[3]) for it in chunk]
                c_lens = [len(it[cont_idx]) for it in chunk]
                s_pos = [it[2] for it in chunk]
                max_len = max(len(s) for s in seqs)
                B = len(chunk)
                inp = torch.full((B, max_len), pad_id, dtype=torch.long, device=device)
                for bi, s in enumerate(seqs):
                    inp[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)

                swap_vecs = [vdict.get(it[1]) for it in chunk]
                has_swap = any(v is not None for v in swap_vecs)
                handle = None
                if has_swap:
                    v_mat = torch.tensor(np.stack(swap_vecs, axis=0), dtype=torch.bfloat16, device=device)
                    pos_t = torch.tensor(s_pos, dtype=torch.long, device=device)
                    b_idx = torch.arange(B, device=device)

                    def hook(_m, _i, out):
                        h = out.clone()
                        h[b_idx, pos_t, :] = v_mat.to(h.dtype)
                        return h

                    handle = model.blocks[l35].register_forward_hook(hook)
                try:
                    with torch.no_grad():
                        logits, _ = model(inp)
                    logits_f = logits.float()
                    for bi in range(B):
                        pl, cl = p_lens[bi], c_lens[bi]
                        lsm = F.log_softmax(logits_f[bi, pl - 1 : pl - 1 + cl], dim=-1)
                        tgt = inp[bi, pl : pl + cl]
                        out_lps.append(float(lsm[torch.arange(cl, device=device), tgt].mean().item()))
                finally:
                    if handle is not None:
                        handle.remove()
            return out_lps

        lp_sc = batch_lp(4)
        lp_tc = batch_lp(5)
        return [t - s for s, t in zip(lp_sc, lp_tc)]

    return eval_vdict


def run_scaling_for_direction(
    label: str,
    eval_vdict,
    donor_Z: np.ndarray,
    rec_Z: np.ndarray,
    donor_test: dict[str, np.ndarray],
    rec_test: dict[str, np.ndarray],
    k_grid: list[int | str],
    n_grid: list[int],
    n_rand_seeds: int = 5,
) -> dict[str, Any]:
    """Run both PCA rank-truncation sweep (at full N) and anchor-count sweep (at full rank)."""
    n_total = donor_Z.shape[0]
    base_m = eval_vdict({})
    self_m = eval_vdict(rec_test)
    mu_full = rec_Z.mean(axis=0).astype(np.float32)
    mu_m = eval_vdict({k: mu_full for k in donor_test})

    no_swap_mean = float(np.mean(base_m))
    self_swap_mean = float(np.mean(self_m))
    mu_mean = float(np.mean(mu_m))
    span_above_mu = self_swap_mean - mu_mean
    span_above_none = self_swap_mean - no_swap_mean

    print(
        f"  [{label}] baselines (N={n_total}): no_swap={no_swap_mean:+.4f}, "
        f"mu_B={mu_mean:+.4f}, self_swap={self_swap_mean:+.4f} "
        f"(span_above_mu={span_above_mu:+.4f})",
        flush=True,
    )

    # 1. PCA Rank Truncation Sweep on ALL N anchors
    rank_curve: list[dict[str, Any]] = []
    full_km_ref = fit_platos_key_topk(donor_Z, rec_Z, k=None)
    r_max = full_km_ref["rank_max"]

    for k_req in k_grid:
        if k_req != "full" and int(k_req) >= r_max:
            continue
        k_val = None if k_req == "full" else int(k_req)
        km = full_km_ref if k_val is None else fit_platos_key_topk(donor_Z, rec_Z, k=k_val)
        dm = eval_vdict({cid: apply_platos_key(v, km) for cid, v in donor_test.items()})

        rand_runs = []
        for s_i in range(n_rand_seeds):
            rm = make_random_key_map_topk(km, seed=5000 + km["rank"] * 17 + s_i)
            rand_runs.append(eval_vdict({cid: apply_platos_key(v, rm) for cid, v in donor_test.items()}))
        rand_item_mean = np.mean(np.array(rand_runs), axis=0).tolist()

        dm_mean = float(np.mean(dm))
        rm_mean = float(np.mean(rand_item_mean))
        boot_mu = paired_boot(dm, mu_m, seed=101 + km["rank"])
        boot_rand = paired_boot(dm, rand_item_mean, seed=202 + km["rank"])
        pct_span_mu = 100.0 * (dm_mean - mu_mean) / max(span_above_mu, 1e-9)
        pct_span_none = 100.0 * (dm_mean - no_swap_mean) / max(span_above_none, 1e-9)
        beat_mu_rate = 100.0 * float(np.mean([a > b for a, b in zip(dm, mu_m)]))
        pos_rate = 100.0 * float(np.mean([a > 0.0 for a in dm]))

        row = {
            "k_label": "full" if k_req == "full" else str(k_req),
            "rank": km["rank"],
            "var_A_pct": km["var_A_pct"],
            "var_B_pct": km["var_B_pct"],
            "donor_mean": round(dm_mean, 4),
            "rand5_mean": round(rm_mean, 4),
            "mu_B_mean": round(mu_mean, 4),
            "vs_mu_B": boot_mu,
            "vs_rand5": boot_rand,
            "pct_self_span_above_mu": round(pct_span_mu, 1),
            "pct_self_span_above_none": round(pct_span_none, 1),
            "beat_mu_pct": round(beat_mu_rate, 1),
            "positive_margin_pct": round(pos_rate, 1),
            "donor_margins": [round(x, 4) for x in dm],
            "rand5_margins": [round(x, 4) for x in rand_item_mean],
        }
        rank_curve.append(row)
        print(
            f"    [rank k={row['k_label']:>4s} (r={km['rank']:3d}, varB={km['var_B_pct']:5.1f}%)] "
            f"donor={dm_mean:+.4f} | vs mu_B={boot_mu['diff']:+.4f} (p={boot_mu['p_one']:.4f}) | "
            f"vs rand5={boot_rand['diff']:+.4f} (p={boot_rand['p_one']:.4f}) | "
            f"span_mu={pct_span_mu:5.1f}%",
            flush=True,
        )

    # 2. Anchor-Count Scaling Sweep (at full rank r = min(N-1, d_A, d_B))
    # N=71 uses anchors[:71] (exact core_71 baseline); N=n_total uses all anchors;
    # intermediate N uses 3 random subsamples averaged per item for low variance.
    n_curve: list[dict[str, Any]] = []
    rng = np.random.default_rng(20261221)
    for n_req in n_grid:
        n_eff = min(n_req, n_total)
        if n_curve and n_curve[-1]["n_anchors"] == n_eff:
            continue
        if n_eff == 71:
            idx_sets = [np.arange(71)]
            note = "exact_core_71"
        elif n_eff == n_total:
            idx_sets = [np.arange(n_total)]
            note = "all_anchors"
        else:
            idx_sets = [np.sort(rng.choice(n_total, size=n_eff, replace=False)) for _ in range(3)]
            note = "mean_of_3_subsamples"

        dm_runs, mm_runs, rm_runs = [], [], []
        ranks_used = []
        for si, idx in enumerate(idx_sets):
            km = fit_platos_key_topk(donor_Z[idx], rec_Z[idx], k=None)
            ranks_used.append(km["rank"])
            dm_runs.append(eval_vdict({cid: apply_platos_key(v, km) for cid, v in donor_test.items()}))
            mm_runs.append(eval_vdict({cid: km["mu_B"] for cid in donor_test}))
            # 3-seed random control per subsample
            r_sub = []
            for r_i in range(3):
                rm = make_random_key_map_topk(km, seed=8000 + n_eff * 13 + si * 5 + r_i)
                r_sub.append(eval_vdict({cid: apply_platos_key(v, rm) for cid, v in donor_test.items()}))
            rm_runs.append(np.mean(np.array(r_sub), axis=0).tolist())

        dm_avg = np.mean(np.array(dm_runs), axis=0).tolist()
        mm_avg = np.mean(np.array(mm_runs), axis=0).tolist()
        rm_avg = np.mean(np.array(rm_runs), axis=0).tolist()

        dm_mean = float(np.mean(dm_avg))
        mm_mean = float(np.mean(mm_avg))
        rm_mean = float(np.mean(rm_avg))
        boot_mu = paired_boot(dm_avg, mm_avg, seed=303 + n_eff)
        boot_rand = paired_boot(dm_avg, rm_avg, seed=404 + n_eff)
        pct_span_mu = 100.0 * (dm_mean - mm_mean) / max(self_swap_mean - mm_mean, 1e-9)

        row = {
            "n_anchors": n_eff,
            "note": note,
            "rank": int(round(float(np.mean(ranks_used)))),
            "donor_mean": round(dm_mean, 4),
            "mu_B_mean": round(mm_mean, 4),
            "rand_mean": round(rm_mean, 4),
            "vs_mu_B": boot_mu,
            "vs_rand": boot_rand,
            "pct_self_span_above_mu": round(pct_span_mu, 1),
            "donor_margins": [round(x, 4) for x in dm_avg],
            "mu_margins": [round(x, 4) for x in mm_avg],
            "rand_margins": [round(x, 4) for x in rm_avg],
        }
        n_curve.append(row)
        print(
            f"    [N={n_eff:3d} ({note}, r={row['rank']:3d})] "
            f"donor={dm_mean:+.4f} | vs mu_B={boot_mu['diff']:+.4f} (p={boot_mu['p_one']:.4f}) | "
            f"vs rand={boot_rand['diff']:+.4f} (p={boot_rand['p_one']:.4f}) | "
            f"span_mu={pct_span_mu:5.1f}%",
            flush=True,
        )

    return {
        "n_swaps": len(base_m),
        "n_anchors_total": n_total,
        "no_swap_mean": round(no_swap_mean, 4),
        "mu_B_full_mean": round(mu_mean, 4),
        "self_swap_mean": round(self_swap_mean, 4),
        "span_above_mu": round(span_above_mu, 4),
        "span_above_none": round(span_above_none, 4),
        "mu_B_full_margins": [round(x, 4) for x in mu_m],
        "rank_curve": rank_curve,
        "anchor_count_curve": n_curve,
    }


def pool_curves(dir_a: dict[str, Any], dir_b: dict[str, Any]) -> dict[str, Any]:
    """Pool paired item margins across ZH->GRC and GRC->ZH (n=96) at every rank k and every N."""
    pooled_rank = []
    mu_pool = dir_a["mu_B_full_margins"] + dir_b["mu_B_full_margins"]
    span_mu_avg = 0.5 * (dir_a["span_above_mu"] + dir_b["span_above_mu"])
    for ra, rb in zip(dir_a["rank_curve"], dir_b["rank_curve"]):
        assert ra["k_label"] == rb["k_label"]
        dm = ra["donor_margins"] + rb["donor_margins"]
        rm = ra["rand5_margins"] + rb["rand5_margins"]
        b_mu = paired_boot(dm, mu_pool, seed=701 + ra["rank"])
        b_rand = paired_boot(dm, rm, seed=801 + ra["rank"])
        pct_span = 100.0 * b_mu["diff"] / max(span_mu_avg, 1e-9)
        pooled_rank.append({
            "k_label": ra["k_label"],
            "rank": ra["rank"],
            "n_swaps": len(dm),
            "donor_mean": round(float(np.mean(dm)), 4),
            "rand5_mean": round(float(np.mean(rm)), 4),
            "mu_B_mean": round(float(np.mean(mu_pool)), 4),
            "vs_mu_B": b_mu,
            "vs_rand5": b_rand,
            "pct_self_span_above_mu": round(pct_span, 1),
        })

    pooled_n = []
    for na, nb in zip(dir_a["anchor_count_curve"], dir_b["anchor_count_curve"]):
        assert na["n_anchors"] == nb["n_anchors"]
        dm = na["donor_margins"] + nb["donor_margins"]
        mm = na["mu_margins"] + nb["mu_margins"]
        rm = na["rand_margins"] + nb["rand_margins"]
        b_mu = paired_boot(dm, mm, seed=901 + na["n_anchors"])
        b_rand = paired_boot(dm, rm, seed=951 + na["n_anchors"])
        self_avg = 0.5 * (dir_a["self_swap_mean"] + dir_b["self_swap_mean"])
        pct_span = 100.0 * b_mu["diff"] / max(self_avg - float(np.mean(mm)), 1e-9)
        pooled_n.append({
            "n_anchors": na["n_anchors"],
            "note": na["note"],
            "rank": na["rank"],
            "n_swaps": len(dm),
            "donor_mean": round(float(np.mean(dm)), 4),
            "vs_mu_B": b_mu,
            "vs_rand": b_rand,
            "pct_self_span_above_mu": round(pct_span, 1),
        })

    return {"rank_curve": pooled_rank, "anchor_count_curve": pooled_n}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Plato's Key rank-scaling & anchor-count curve (~600 anchors).")
    ap.add_argument("--lexicon", type=Path, default=DEFAULT_LEXICON)
    ap.add_argument("--grc-model", default=None)
    ap.add_argument("--zh-model", default=None)
    ap.add_argument("--skip-chrono", action="store_true")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args(argv)

    t0 = time.time()
    anchors = json.loads(args.lexicon.read_text(encoding="utf-8"))
    all_pairs = get_all_24_pairs()
    grc_id, grc_sub = resolve_model("grc", args.grc_model)
    zh_id, zh_sub = resolve_model("zh", args.zh_model)

    # Verify strict zero-overlap with all 48 held-out test concepts
    test_ids = {p[s]["id"] for p in all_pairs for s in ("a", "b")}
    test_grc = {p[s]["grc"] for p in all_pairs for s in ("a", "b")}
    test_zh = {p[s]["zh"] for p in all_pairs for s in ("a", "b")}
    for a in anchors:
        assert a["id"] not in test_ids, f"Leak id: {a['id']}"
        assert a["grc"] not in test_grc, f"Leak grc: {a['grc']}"
        assert a["zh"] not in test_zh, f"Leak zh: {a['zh']}"

    print(f"[RankScaling] Loaded {len(anchors)} verified strictly-disjoint anchors from {args.lexicon}", flush=True)
    print(f"[RankScaling] Extracting L35% keys for Eidolon-1B/base ({grc_id})...", flush=True)
    grc_k = extract_qwen_keys_batched("grc", grc_id, grc_sub, anchors, all_pairs)
    print(f"  Eidolon L{grc_k['layer']} train_Z={grc_k['train_Z'].shape}", flush=True)

    print(f"[RankScaling] Extracting L35% keys for Zhaohun-1.5B/base ({zh_id})...", flush=True)
    zh_k = extract_qwen_keys_batched("zh", zh_id, zh_sub, anchors, all_pairs)
    print(f"  Zhaohun L{zh_k['layer']} train_Z={zh_k['train_Z'].shape}", flush=True)

    k_grid: list[int | str] = [16, 32, 64, 128, 256, 384, 512, "full"]
    n_grid: list[int] = [32, 71, 150, 300, 450, len(anchors)]

    print("[RankScaling] Evaluating ZH -> GRC (Eidolon-1B/base recipient)...", flush=True)
    ev_grc, clean_grc = make_qwen_evaluator("grc", grc_id, grc_sub, grc_k["layer"], all_pairs)
    zh_to_grc = run_scaling_for_direction(
        "ZH->GRC", ev_grc, zh_k["train_Z"], grc_k["train_Z"], zh_k["test_keys"], grc_k["test_keys"], k_grid, n_grid
    )
    clean_grc()

    print("[RankScaling] Evaluating GRC -> ZH (Zhaohun-1.5B/base recipient)...", flush=True)
    ev_zh, clean_zh = make_qwen_evaluator("zh", zh_id, zh_sub, zh_k["layer"], all_pairs)
    grc_to_zh = run_scaling_for_direction(
        "GRC->ZH", ev_zh, grc_k["train_Z"], zh_k["train_Z"], grc_k["test_keys"], zh_k["test_keys"], k_grid, n_grid
    )
    clean_zh()

    pooled_grc_zh = pool_curves(zh_to_grc, grc_to_zh)
    print("\n[RankScaling] POOLED GRC <-> ZH (n=96):", flush=True)
    for r in pooled_grc_zh["rank_curve"]:
        print(
            f"  k={r['k_label']:>4s} (r={r['rank']:3d}): donor={r['donor_mean']:+.4f} | "
            f"vs mu_B={r['vs_mu_B']['diff']:+.4f} (CI {r['vs_mu_B']['ci']}, p={r['vs_mu_B']['p_one']:.4f}) | "
            f"vs rand5={r['vs_rand5']['diff']:+.4f} (CI {r['vs_rand5']['ci']}, p={r['vs_rand5']['p_one']:.4f}) | "
            f"span_mu={r['pct_self_span_above_mu']:5.1f}%",
            flush=True,
        )

    zh_to_chrono = None
    grc_to_chrono = None
    if not args.skip_chrono:
        dev = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
        print(f"\n[RankScaling] Loading ChronoGPT-1999 (1.55B U-Net NanoGPT) on {dev}...", flush=True)
        c_model, c_tok = load_chronogpt(dev)
        chrono_k = extract_chrono_keys_batched(c_model, c_tok, dev, anchors, all_pairs)
        print(f"  ChronoGPT block {chrono_k['layer']} train_Z={chrono_k['train_Z'].shape}", flush=True)
        ev_chrono = make_chrono_evaluator(c_model, c_tok, dev, chrono_k["layer"], all_pairs)

        print("[RankScaling] Evaluating ZH -> ChronoGPT-1999...", flush=True)
        zh_to_chrono = run_scaling_for_direction(
            "ZH->ChronoGPT", ev_chrono, zh_k["train_Z"], chrono_k["train_Z"],
            zh_k["test_keys"], chrono_k["test_keys"], k_grid, n_grid
        )
        print("[RankScaling] Evaluating GRC -> ChronoGPT-1999...", flush=True)
        grc_to_chrono = run_scaling_for_direction(
            "GRC->ChronoGPT", ev_chrono, grc_k["train_Z"], chrono_k["train_Z"],
            grc_k["test_keys"], chrono_k["test_keys"], k_grid, n_grid
        )
        del c_model
        if dev == "mps":
            torch.mps.empty_cache()

    # Strip per-item raw margin arrays from top-level summary? Keep them — small JSON (~80KB) and full auditability!
    report: dict[str, Any] = {
        "experiment": "Exp13_Rank_Scaling_600_Anchors",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_s": round(time.time() - t0, 1),
        "n_anchors": len(anchors),
        "n_held_out_pairs": len(all_pairs),
        "n_swaps_per_direction": len(all_pairs) * 2,
        "models": {
            "grc": {"id": grc_id, "subfolder": grc_sub, "layer": grc_k["layer"], "dim": int(grc_k["train_Z"].shape[1])},
            "zh": {"id": zh_id, "subfolder": zh_sub, "layer": zh_k["layer"], "dim": int(zh_k["train_Z"].shape[1])},
            "chrono": None if args.skip_chrono else {"id": "manelalab/chrono-gpt-v1-19991231", "layer": 17, "dim": 1536},
        },
        "zh_to_grc": zh_to_grc,
        "grc_to_zh": grc_to_zh,
        "pooled_grc_zh": pooled_grc_zh,
        "zh_to_chrono": zh_to_chrono,
        "grc_to_chrono": grc_to_chrono,
    }
    if zh_to_chrono and grc_to_chrono:
        report["pooled_to_chrono"] = pool_curves(zh_to_chrono, grc_to_chrono)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[RankScaling] Saved full report -> {args.out} ({report['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
