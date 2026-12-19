"""10-Split x 10-Seed Stability Check for the Zero-Contact Headline Pair:
Ancient Greek (Eidolon-1B/base, <=610 CE) <-> Classical Chinese (Zhaohun-1.5B/base, <=1279 CE).

Directly tests:
  - Both directions independently (ZH -> GRC and GRC -> ZH) on pure pretrained base weights
    (zero SFT, zero GRPO, zero Greco-Roman etymological overlap).
  - 10 independent random 80% anchor subsamples (57 of 71 disjoint anchors per split)
    x 10 independent Haar-random orthogonal rotation seeds.
  - Pooled Greek-Chinese paired 5,000-replicate bootstrap 95% CIs (n=96 swaps per split).
  - Supports public Hugging Face repo IDs automatically when local shared storage is absent.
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
from transformers import AutoModelForCausalLM, AutoTokenizer

from symposion.platonic_exp import HEADERS
from symposion.platos_key_base_replication import (
    build_strictly_disjoint_anchors,
    get_all_24_pairs,
)
from symposion.platos_key_exp import apply_platos_key, fit_platos_key, make_random_key_map
from symposion.platos_key_latin import KEY_FRAMES_ALL, SWAP_FRAMES_ALL

LOCAL_DEFAULTS = {
    "grc": "/Volumes/shared_storage/nekyia/models/Eidolon-1B/base",
    "zh": "/Volumes/shared_storage/nekyia/models/Zhaohun-1.5B/base",
}
HF_DEFAULTS = {
    "grc": "ordos-research/nekyia-eidolon",
    "zh": "ordos-research/nekyia-zhaohun",
}


def resolve_model(lang: str, override: str | None = None) -> tuple[str, str]:
    if override:
        return override, ""
    local = Path(LOCAL_DEFAULTS[lang])
    if local.exists():
        return str(local), ""
    return HF_DEFAULTS[lang], "base"


def extract_grc_zh_keys(
    lang: str,
    model_id: str,
    subfolder: str,
    anchors: list[dict[str, str]],
    all_pairs: list[dict[str, Any]],
) -> dict[str, Any]:
    dev = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    kw = {"subfolder": subfolder} if subfolder else {}
    tok = AutoTokenizer.from_pretrained(model_id, **kw)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float32, **kw).to(dev)
    model.eval()
    l35 = max(1, round(model.config.num_hidden_layers * 0.35))
    hdr = HEADERS[lang]

    def get_key(word: str) -> np.ndarray:
        ids = tok.encode(hdr + KEY_FRAMES_ALL[lang](word), add_special_tokens=False)
        with torch.no_grad():
            hs = model(input_ids=torch.tensor([ids], dtype=torch.long, device=dev), output_hidden_states=True).hidden_states
        return hs[l35][0, -1].float().cpu().numpy()

    train_Z = np.stack([get_key(a[lang]) for a in anchors], axis=0)
    test_keys = {}
    for pair in all_pairs:
        for side in ("a", "b"):
            item = pair[side]
            test_keys[item["id"]] = get_key(item[lang])

    del model
    if dev == "mps":
        torch.mps.empty_cache()
    return {"layer": l35, "train_Z": train_Z, "test_keys": test_keys}


def eval_splits(
    rec_lang: str,
    rec_model_id: str,
    rec_subfolder: str,
    l35: int,
    all_pairs: list[dict[str, Any]],
    donor_Z: np.ndarray,
    rec_Z: np.ndarray,
    donor_test: dict[str, np.ndarray],
    rec_test: dict[str, np.ndarray],
    n_splits: int = 10,
    subsample_frac: float = 0.80,
) -> dict[str, Any]:
    dev = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    kw = {"subfolder": rec_subfolder} if rec_subfolder else {}
    tok = AutoTokenizer.from_pretrained(rec_model_id, **kw)
    model = AutoModelForCausalLM.from_pretrained(rec_model_id, dtype=torch.float32, **kw).to(dev)
    model.eval()
    hdr = HEADERS[rec_lang]

    items = []
    for pair in all_pairs:
        for s_side, t_side in (("a", "b"), ("b", "a")):
            src, tgt = pair[s_side], pair[t_side]
            key_ids = tok.encode(hdr + KEY_FRAMES_ALL[rec_lang](src[rec_lang]), add_special_tokens=False)
            full_ids = tok.encode(hdr + SWAP_FRAMES_ALL[rec_lang](src[rec_lang]), add_special_tokens=False)
            sc_ids = tok.encode(src["cont"][rec_lang], add_special_tokens=False)
            tc_ids = tok.encode(tgt["cont"][rec_lang], add_special_tokens=False)
            items.append((src["id"], tgt["id"], len(key_ids) - 1, full_ids, sc_ids, tc_ids))
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    def eval_vdict(vdict: dict[str, np.ndarray | None]) -> list[float]:
        # Batched evaluation over all 96 (prefix + sc / tc) sequences in 2 batches of 48 (identical math, ~10x faster!)
        def batch_lp(cont_idx: int) -> list[float]:
            seqs = [it[3] + it[cont_idx] for it in items]
            p_lens = [len(it[3]) for it in items]
            c_lens = [len(it[cont_idx]) for it in items]
            s_pos = [it[2] for it in items]
            max_len = max(len(s) for s in seqs)
            B = len(seqs)
            input_ids = torch.full((B, max_len), pad_id, dtype=torch.long, device=dev)
            attn_mask = torch.zeros((B, max_len), dtype=torch.long, device=dev)
            for bi, s in enumerate(seqs):
                input_ids[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
                attn_mask[bi, : len(s)] = 1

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
                    logits = model(input_ids=input_ids, attention_mask=attn_mask).logits.float()
                out_lps = []
                for bi in range(B):
                    pl, cl = p_lens[bi], c_lens[bi]
                    lsm = F.log_softmax(logits[bi, pl - 1 : pl - 1 + cl], dim=-1)
                    tgt = input_ids[bi, pl : pl + cl]
                    out_lps.append(float(lsm[torch.arange(cl, device=dev), tgt].mean().item()))
                return out_lps
            finally:
                if handle is not None:
                    handle.remove()

        lp_sc = batch_lp(4)
        lp_tc = batch_lp(5)
        return [t - s for s, t in zip(lp_sc, lp_tc)]

    base_m = eval_vdict({t: None for t in rec_test})
    self_m = eval_vdict(rec_test)

    # Full-anchor fit + 10 random 80% anchor subsamples + 10 independent Haar-random rotations
    rng = np.random.default_rng(20261211)
    n_anc = donor_Z.shape[0]
    k_sub = max(20, round(n_anc * subsample_frac))

    full_map = fit_platos_key(donor_Z, rec_Z)
    full_donor_m = eval_vdict({t: apply_platos_key(v, full_map) for t, v in donor_test.items()})
    full_mu_m = eval_vdict({t: full_map["mu_B"] for t in rec_test})

    split_donor_means = []
    split_mu_means = []
    split_rand_means = []
    split_beat_mu = 0
    split_beat_rand = 0
    all_rand_mat = []

    for s_idx in range(n_splits):
        sub_idx = rng.choice(n_anc, size=k_sub, replace=False)
        smap = fit_platos_key(donor_Z[sub_idx], rec_Z[sub_idx])
        dm = eval_vdict({t: apply_platos_key(v, smap) for t, v in donor_test.items()})
        mm = eval_vdict({t: smap["mu_B"] for t in rec_test})
        rmap = make_random_key_map(smap, seed=9000 + s_idx * 31)
        rm = eval_vdict({t: apply_platos_key(v, rmap) for t, v in donor_test.items()})
        all_rand_mat.append(rm)
        dm_mean, mm_mean, rm_mean = float(np.mean(dm)), float(np.mean(mm)), float(np.mean(rm))
        split_donor_means.append(round(dm_mean, 4))
        split_mu_means.append(round(mm_mean, 4))
        split_rand_means.append(round(rm_mean, 4))
        if dm_mean > mm_mean:
            split_beat_mu += 1
        if dm_mean > rm_mean:
            split_beat_rand += 1
        print(
            f"    [{rec_lang.upper()} split {s_idx+1:02d}/{n_splits} ({k_sub}/{n_anc} anchors)] "
            f"donor={dm_mean:+.3f} | mu_B={mm_mean:+.3f} (Δ={dm_mean-mm_mean:+.3f}) | rand={rm_mean:+.3f} (Δ={dm_mean-rm_mean:+.3f})",
            flush=True,
        )

    del model
    if dev == "mps":
        torch.mps.empty_cache()

    rand10_item_mean = np.mean(np.array(all_rand_mat), axis=0).tolist()
    return {
        "n_swaps": len(items),
        "n_anchors_full": n_anc,
        "n_anchors_split": k_sub,
        "no_swap_mean": round(float(np.mean(base_m)), 4),
        "self_swap_mean": round(float(np.mean(self_m)), 4),
        "full_donor_mean": round(float(np.mean(full_donor_m)), 4),
        "full_mu_mean": round(float(np.mean(full_mu_m)), 4),
        "full_rand10_mean": round(float(np.mean(rand10_item_mean)), 4),
        "splits_donor_mean": round(float(np.mean(split_donor_means)), 4),
        "splits_donor_sd": round(float(np.std(split_donor_means, ddof=1)), 4),
        "splits_delta_vs_mu_mean": round(float(np.mean(np.array(split_donor_means) - np.array(split_mu_means))), 4),
        "splits_delta_vs_mu_sd": round(float(np.std(np.array(split_donor_means) - np.array(split_mu_means), ddof=1)), 4),
        "splits_delta_vs_rand_mean": round(float(np.mean(np.array(split_donor_means) - np.array(split_rand_means))), 4),
        "splits_delta_vs_rand_sd": round(float(np.std(np.array(split_donor_means) - np.array(split_rand_means), ddof=1)), 4),
        "splits_beating_mu": f"{split_beat_mu}/{n_splits}",
        "splits_beating_rand": f"{split_beat_rand}/{n_splits}",
        "per_split_donor": split_donor_means,
        "per_split_mu": split_mu_means,
        "per_split_rand": split_rand_means,
        "full_donor_margins": [round(x, 4) for x in full_donor_m],
        "full_mu_margins": [round(x, 4) for x in full_mu_m],
        "rand10_margins": [round(x, 4) for x in rand10_item_mean],
    }


def paired_boot(a: list[float], b: list[float], n_boot: int = 5000, seed: int = 42) -> dict[str, Any]:
    d = np.array(a, dtype=np.float64) - np.array(b, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    m = d[idx].mean(axis=1)
    lo, hi = np.percentile(m, [2.5, 97.5])
    p_one = float((np.sum(m <= 0) + 1) / (n_boot + 1)) if d.mean() >= 0 else float((np.sum(m >= 0) + 1) / (n_boot + 1))
    return {"diff": round(float(d.mean()), 4), "ci": [round(float(lo), 4), round(float(hi), 4)], "p_one": round(p_one, 5)}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="10-split x 10-seed Greek <-> Chinese Plato's Key stability check.")
    ap.add_argument("--grc-model", default=None, help="Local path or Hugging Face repo ID for Eidolon (Ancient Greek)")
    ap.add_argument("--zh-model", default=None, help="Local path or Hugging Face repo ID for Zhaohun (Classical Chinese)")
    ap.add_argument("--splits", type=int, default=10)
    ap.add_argument("--out", type=Path, default=Path("sessions/exp13_platos_key/grc_zh_10split_stability.json"))
    args = ap.parse_args(argv)

    t0 = time.time()
    grc_id, grc_sub = resolve_model("grc", args.grc_model)
    zh_id, zh_sub = resolve_model("zh", args.zh_model)
    all_pairs = get_all_24_pairs()
    anchors = build_strictly_disjoint_anchors(all_pairs)
    print(f"Greek-Chinese Headline Stability Check | GRC={grc_id} (sub={grc_sub!r}) | ZH={zh_id} (sub={zh_sub!r}) | anchors={len(anchors)} | swaps={len(all_pairs)*2}/dir | splits={args.splits}", flush=True)

    grc_k = extract_grc_zh_keys("grc", grc_id, grc_sub, anchors, all_pairs)
    zh_k = extract_grc_zh_keys("zh", zh_id, zh_sub, anchors, all_pairs)

    print("\n--- Direction 1: Classical Chinese -> Ancient Greek (ZH -> GRC, 10 anchor splits x 10 random seeds) ---", flush=True)
    zh_to_grc = eval_splits("grc", grc_id, grc_sub, grc_k["layer"], all_pairs, zh_k["train_Z"], grc_k["train_Z"], zh_k["test_keys"], grc_k["test_keys"], n_splits=args.splits)

    print("\n--- Direction 2: Ancient Greek -> Classical Chinese (GRC -> ZH, 10 anchor splits x 10 random seeds) ---", flush=True)
    grc_to_zh = eval_splits("zh", zh_id, zh_sub, zh_k["layer"], all_pairs, grc_k["train_Z"], zh_k["train_Z"], grc_k["test_keys"], zh_k["test_keys"], n_splits=args.splits)

    # Pooled Greek <-> Chinese (n=96 swaps across both directions, zero Latin!)
    pooled_d = zh_to_grc["full_donor_margins"] + grc_to_zh["full_donor_margins"]
    pooled_mu = zh_to_grc["full_mu_margins"] + grc_to_zh["full_mu_margins"]
    pooled_r10 = zh_to_grc["rand10_margins"] + grc_to_zh["rand10_margins"]

    stats = {
        "zh_to_grc_vs_mu": paired_boot(zh_to_grc["full_donor_margins"], zh_to_grc["full_mu_margins"]),
        "zh_to_grc_vs_rand10": paired_boot(zh_to_grc["full_donor_margins"], zh_to_grc["rand10_margins"]),
        "grc_to_zh_vs_mu": paired_boot(grc_to_zh["full_donor_margins"], grc_to_zh["full_mu_margins"]),
        "grc_to_zh_vs_rand10": paired_boot(grc_to_zh["full_donor_margins"], grc_to_zh["rand10_margins"]),
        "pooled_grc_zh_n96_vs_mu": paired_boot(pooled_d, pooled_mu),
        "pooled_grc_zh_n96_vs_rand10": paired_boot(pooled_d, pooled_r10),
    }

    print("\n================ ZERO-CONTACT GREEK <-> CHINESE HEADLINE SUMMARY ================", flush=True)
    print(f"  ZH -> GRC (n=48): 10-split Δvs_mu={zh_to_grc['splits_delta_vs_mu_mean']:+.3f} ± {zh_to_grc['splits_delta_vs_mu_sd']:.3f} ({zh_to_grc['splits_beating_mu']} splits) | full vs_rand10={stats['zh_to_grc_vs_rand10']}", flush=True)
    print(f"  GRC -> ZH (n=48): 10-split Δvs_mu={grc_to_zh['splits_delta_vs_mu_mean']:+.3f} ± {grc_to_zh['splits_delta_vs_mu_sd']:.3f} ({grc_to_zh['splits_beating_mu']} splits) | full vs_rand10={stats['grc_to_zh_vs_rand10']}", flush=True)
    print(f"  POOLED GRC<->ZH (n=96) vs mu_B  : {stats['pooled_grc_zh_n96_vs_mu']}", flush=True)
    print(f"  POOLED GRC<->ZH (n=96) vs rand10: {stats['pooled_grc_zh_n96_vs_rand10']}", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({
        "grc_model": grc_id,
        "zh_model": zh_id,
        "n_splits": args.splits,
        "zh_to_grc": zh_to_grc,
        "grc_to_zh": grc_to_zh,
        "bootstrap_stats": stats,
        "elapsed_sec": round(time.time() - t0, 2),
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved -> {args.out} ({time.time() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
