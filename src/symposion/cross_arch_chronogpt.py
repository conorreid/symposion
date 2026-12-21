"""Cross-Architecture & Cross-Lab Control:
ChronoGPT-1999 (1.55B 52-layer U-Net modded-NanoGPT, ReLU^2, GPT-2 BPE, pre-2000 English, WashU Olin)
  <-> Eidolon-1B/base (975M 26-layer Qwen3, SwiGLU, 48K Greek BPE, Ancient Greek <=610 CE, Ordos Research)
  <-> Zhaohun-1.5B/base (1.36B 28-layer Qwen3, SwiGLU, 48K Wenyan BPE, Classical Chinese <=1279 CE, Ordos Research)

Directly closes Limitation #1 (shared Qwen3 architecture & single-lab training pipeline):
  - Different architecture family (52-layer U-Net skip-connected ReLU^2 NanoGPT + ValueEmbeddings +
    logit softcapping vs. 26/28-layer SwiGLU Qwen3ForCausalLM)
  - Different lab & training code (manelalab / WashU Olin vs. Ordos Research)
  - Different tokenizer (GPT-2 BPE 50,304 vs. custom 48K classical Greek / Wenyan BPE)
  - Zero corpus overlap (pre-2000 English vs. pre-610 Greek & pre-1279 Classical Chinese)

Evaluates:
  1. 48-concept isolated single-word RSA (depths 25%, 50%, 75%) + 10k Mantel + LOO Procrustes.
  2. Closed-form Plato's Key causal hidden-state swaps (35% depth: ChronoGPT L18, Eidolon L9, Zhaohun L10)
     across all 4 cross-architecture directions (n=48 swaps/dir = 192 pooled cross-arch swaps),
     5-seed random orthogonal rotation controls, 10-split x 10-seed stability for ChronoGPT <-> Zhaohun
     and ChronoGPT <-> Eidolon, and cross-architecture 2-hop chains (ZH -> ChronoGPT -> GRC and GRC -> ChronoGPT -> ZH).
"""

from __future__ import annotations

import importlib.util
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from transformers import AutoModelForCausalLM, AutoTokenizer, GPT2TokenizerFast

from symposion.grc_zh_stability import eval_splits, extract_grc_zh_keys, paired_boot, resolve_model
from symposion.platonic_exp import CONCEPTS_48, HEADERS, ISOLATED_FRAMES, mantel, procrustes_loo, rsm
from symposion.platos_key_base_replication import build_strictly_disjoint_anchors, get_all_24_pairs
from symposion.platos_key_exp import apply_platos_key, fit_platos_key, make_random_key_map
from symposion.platos_key_latin import KEY_FRAMES_ALL, SWAP_FRAMES_ALL

CHRONO_REPO = "manelalab/chrono-gpt-v1-19991231"

EN_ANCHOR_WORD: dict[str, str] = {
    "spring_season": "spring",
    "oldage": "old age",
    "ally": "friend",
    "foe": "enemy",
    "valor": "courage",
    "terror": "fear",
    "prudence": "wisdom",
    "honey": "sweetness",
    "gall": "bitterness",
    "flight": "defeat",
    "slumber": "sleep",
    "vigil": "waking",
    "tempest": "storm",
    "liberty": "freedom",
    "bondage": "slavery",
}

EN_SWAP_CONT: dict[str, str] = {
    "fire": "it burns and gives heat",
    "water": "it flows and cools the skin",
    "sun": "it brings daylight across the sky",
    "night": "it brings darkness and sleep",
    "war": "armies clash with blood and iron",
    "peace": "stillness and concord return to the land",
    "winter": "cold winds and snow cover the fields",
    "summer": "warmth ripens the harvest in the sun",
    "sea": "deep waves carry ships far from shore",
    "mountain": "high rocky peaks rise into the clouds",
    "king": "a ruler holds the throne and command",
    "poverty": "want and hunger leave the cupboard bare",
    "music": "melody and strings fill the hall with sound",
    "silence": "no voice is heard and all is still",
    "grief": "tears and sorrow weigh upon the heart",
    "joy": "laughter and gladness brighten the face",
    "bird": "feathered wings fly high through the air",
    "fish": "silver scales swim beneath the water",
    "life": "breath and motion fill the living body",
    "death": "breath ceases and the body enters the grave",
    "wine": "the cup is poured and drunk at table",
    "bread": "baked grain is broken and eaten for food",
    "gold": "bright yellow metal is prized as treasure",
    "iron": "hard dark metal is forged into blades",
    "day": "bright sunlight guides the work of men",
    "darkness": "nothing can be seen in the shadow",
    "youth": "strength and vigor are at their prime",
    "oldage": "gray hair and weakness come with years",
    "wealth": "full storehouses and abundant silver",
    "famine": "grain fails and the people go hungry",
    "health": "a sound body free of pain and fever",
    "disease": "fever and sharp pain keep one in bed",
    "ally": "goodwill and loyal help in trouble",
    "foe": "hatred and open harm from an adversary",
    "valor": "standing firm in danger without fear",
    "terror": "trembling and fleeing before peril",
    "prudence": "clear knowledge of truth and sound judgment",
    "folly": "ignorance and rash mistakes of the mind",
    "honey": "sweet and pleasant upon the tongue",
    "gall": "sharp and bitter to swallow",
    "victory": "triumph and a crown of glory",
    "flight": "a broken army fleeing in ruin",
    "slumber": "resting from labor through the night",
    "vigil": "staying awake on watch until dawn",
    "tempest": "fierce winds and lightning strike the waves",
    "calm": "smooth water under a clear quiet sky",
    "liberty": "living unchained as one's own master",
    "bondage": "wearing chains under a master's whip",
}


def en_word(cid: str) -> str:
    return EN_ANCHOR_WORD.get(cid, cid)


def load_chronogpt(device: str) -> tuple[Any, GPT2TokenizerFast]:
    py_path = hf_hub_download(CHRONO_REPO, "ChronoGPT_inference.py")
    cfg_path = hf_hub_download(CHRONO_REPO, "config.pt")
    bin_path = hf_hub_download(CHRONO_REPO, "pytorch_model.bin")

    spec = importlib.util.spec_from_file_location("chronogpt_mod", py_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules["chronogpt_mod"] = mod
    spec.loader.exec_module(mod)

    cfg = torch.load(cfg_path, map_location="cpu", weights_only=False)
    model = mod.ChronoGPT(**cfg)
    state = torch.load(bin_path, map_location="cpu", weights_only=False)
    model.load_state_dict(state)
    model = model.to(device).eval()

    tok = GPT2TokenizerFast.from_pretrained("gpt2")
    tok.pad_token = tok.eos_token
    return model, tok


def extract_chrono_48(model: Any, tok: GPT2TokenizerFast, device: str) -> dict[str, np.ndarray]:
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


def extract_qwen_48(lang: str, model_id: str, subfolder: str, device: str) -> dict[str, np.ndarray]:
    kw = {"subfolder": subfolder} if subfolder else {}
    tok = AutoTokenizer.from_pretrained(model_id, **kw)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float32, **kw).to(device).eval()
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
            hs = model(input_ids=torch.tensor([ids], dtype=torch.long, device=device), output_hidden_states=True).hidden_states
        for k, li in depths.items():
            out[k].append(hs[li][0, -1].float().cpu().numpy())
    del model
    if device == "mps":
        torch.mps.empty_cache()
    return {k: np.stack(v, axis=0) for k, v in out.items()}


def extract_chrono_keys(
    model: Any,
    tok: GPT2TokenizerFast,
    device: str,
    anchors: list[dict[str, str]],
    all_pairs: list[dict[str, Any]],
) -> dict[str, Any]:
    """Extract raw un-normed residual stream output of encoder block l35 (exact swap site)."""
    n_layers = len(model.blocks)
    l35 = max(1, round(n_layers * 0.35)) - 1  # 0-indexed block index (17 of 52)
    captured: list[torch.Tensor] = []

    def cap_hook(_m, _i, out):
        captured.append(out[:, -1, :].detach().float().cpu())

    handle = model.blocks[l35].register_forward_hook(cap_hook)
    try:
        def get_key(word: str) -> np.ndarray:
            captured.clear()
            ids = tok.encode(f"On {word}", add_special_tokens=False)
            x = torch.tensor([ids], dtype=torch.long, device=device)
            with torch.no_grad():
                model(x)
            return captured[0][0].numpy()

        train_Z = np.stack([get_key(en_word(a["id"])) for a in anchors], axis=0)
        test_keys: dict[str, np.ndarray] = {}
        for pair in all_pairs:
            for side in ("a", "b"):
                cid = pair[side]["id"]
                test_keys[cid] = get_key(en_word(cid))
    finally:
        handle.remove()

    return {"layer": l35, "train_Z": train_Z, "test_keys": test_keys}


def eval_chrono_recipient(
    model: Any,
    tok: GPT2TokenizerFast,
    device: str,
    l35: int,
    all_pairs: list[dict[str, Any]],
    donor_Z: np.ndarray,
    rec_Z: np.ndarray,
    donor_test: dict[str, np.ndarray],
    rec_test: dict[str, np.ndarray],
    n_splits: int = 10,
    subsample_frac: float = 0.80,
) -> dict[str, Any]:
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
        margins: list[float] = []
        for _src_id, tgt_id, swap_pos, full_ids, sc_ids, tc_ids in items:
            sv = vdict.get(tgt_id)
            sv_t = torch.tensor(sv, dtype=torch.bfloat16, device=device) if sv is not None else None

            def score_one(cont_ids: list[int]) -> float:
                seq = torch.tensor([full_ids + cont_ids], dtype=torch.long, device=device)
                handle = None
                if sv_t is not None:
                    def hook(_m, _i, out):
                        h = out.clone()
                        h[0, swap_pos, :] = sv_t.to(h.dtype)
                        return h
                    handle = model.blocks[l35].register_forward_hook(hook)
                try:
                    with torch.no_grad():
                        logits, _ = model(seq)
                finally:
                    if handle is not None:
                        handle.remove()
                p_len = len(full_ids)
                logp = F.log_softmax(logits[0, p_len - 1 : p_len - 1 + len(cont_ids), :].float(), dim=-1)
                tgt = torch.tensor(cont_ids, dtype=torch.long, device=device)
                return float(logp[torch.arange(len(cont_ids), device=device), tgt].mean().item())

            margins.append(score_one(tc_ids) - score_one(sc_ids))
        return margins

    no_swap = eval_vdict({})
    self_swap = eval_vdict(rec_test)
    full_km = fit_platos_key(donor_Z, rec_Z)
    full_donor = eval_vdict({k: apply_platos_key(v, full_km) for k, v in donor_test.items()})
    full_mu = eval_vdict({k: full_km["mu_B"] for k in donor_test})

    rand_runs = []
    for seed in range(10):
        rm = make_random_key_map(full_km, seed=400 + seed)
        rand_runs.append(eval_vdict({k: apply_platos_key(v, rm) for k, v in donor_test.items()}))
    rand10_item_mean = np.mean(np.array(rand_runs), axis=0).tolist()

    n_anc = donor_Z.shape[0]
    k_sub = max(20, int(round(n_anc * subsample_frac)))
    rng = np.random.default_rng(2026)
    split_d, split_m, split_r = [], [], []
    for s_idx in range(n_splits):
        idx = np.sort(rng.choice(n_anc, size=k_sub, replace=False))
        km = fit_platos_key(donor_Z[idx], rec_Z[idx])
        rm = make_random_key_map(km, seed=900 + s_idx)
        dm = float(np.mean(eval_vdict({k: apply_platos_key(v, km) for k, v in donor_test.items()})))
        mm = float(np.mean(eval_vdict({k: km["mu_B"] for k in donor_test})))
        rm_m = float(np.mean(eval_vdict({k: apply_platos_key(v, rm) for k, v in donor_test.items()})))
        split_d.append(round(dm, 4))
        split_m.append(round(mm, 4))
        split_r.append(round(rm_m, 4))
        print(f"    [ChronoGPT split {s_idx+1:02d}/{n_splits}] donor={dm:+.3f} | mu_B={mm:+.3f} (Δ={dm-mm:+.3f}) | rand={rm_m:+.3f} (Δ={dm-rm_m:+.3f})", flush=True)

    deltas_mu = [d - m for d, m in zip(split_d, split_m)]
    deltas_r = [d - r for d, r in zip(split_d, split_r)]
    return {
        "n_swaps": len(items),
        "n_anchors_full": n_anc,
        "n_anchors_split": k_sub,
        "no_swap_mean": round(float(np.mean(no_swap)), 4),
        "self_swap_mean": round(float(np.mean(self_swap)), 4),
        "full_donor_mean": round(float(np.mean(full_donor)), 4),
        "full_mu_mean": round(float(np.mean(full_mu)), 4),
        "full_rand10_mean": round(float(np.mean(rand10_item_mean)), 4),
        "splits_delta_vs_mu_mean": round(float(np.mean(deltas_mu)), 4),
        "splits_delta_vs_mu_sd": round(float(np.std(deltas_mu)), 4),
        "splits_delta_vs_rand_mean": round(float(np.mean(deltas_r)), 4),
        "splits_delta_vs_rand_sd": round(float(np.std(deltas_r)), 4),
        "splits_beating_mu": f"{sum(x > 0 for x in deltas_mu)}/{n_splits}",
        "splits_beating_rand": f"{sum(x > 0 for x in deltas_r)}/{n_splits}",
        "per_split_donor": split_d,
        "per_split_mu": split_m,
        "per_split_rand": split_r,
        "full_donor_margins": [round(x, 4) for x in full_donor],
        "full_mu_margins": [round(x, 4) for x in full_mu],
        "rand10_margins": [round(x, 4) for x in rand10_item_mean],
    }


def eval_qwen_single_condition(
    rec_lang: str,
    rec_model_id: str,
    rec_subfolder: str,
    l35: int,
    all_pairs: list[dict[str, Any]],
    vdict: dict[str, np.ndarray],
) -> list[float]:
    dev = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    kw = {"subfolder": rec_subfolder} if rec_subfolder else {}
    tok = AutoTokenizer.from_pretrained(rec_model_id, **kw)
    model = AutoModelForCausalLM.from_pretrained(rec_model_id, dtype=torch.float32, **kw).to(dev).eval()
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

    def batch_lp(cont_idx: int) -> list[float]:
        seqs = [it[3] + it[cont_idx] for it in items]
        max_len = max(len(s) for s in seqs)
        inp = torch.full((len(seqs), max_len), pad_id, dtype=torch.long, device=dev)
        mask = torch.zeros((len(seqs), max_len), dtype=torch.long, device=dev)
        for bi, s in enumerate(seqs):
            inp[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
            mask[bi, : len(s)] = 1
        vecs = [torch.tensor(vdict[it[1]], dtype=torch.float32, device=dev) for it in items]
        positions = [it[2] for it in items]

        def hook(_m, _i, out):
            is_t = isinstance(out, tuple)
            h = (out[0] if is_t else out).clone()
            for bi, (pos, sv) in enumerate(zip(positions, vecs)):
                h[bi, pos, :] = sv.to(h.dtype)
            return (h,) + out[1:] if is_t else h

        handle = model.model.layers[l35 - 1].register_forward_hook(hook)
        try:
            with torch.no_grad():
                logits = model(input_ids=inp, attention_mask=mask).logits
        finally:
            handle.remove()

        out_lp = []
        for bi, it in enumerate(items):
            p_len = len(it[3])
            c_ids = it[cont_idx]
            logp = F.log_softmax(logits[bi, p_len - 1 : p_len - 1 + len(c_ids), :].float(), dim=-1)
            tgt = torch.tensor(c_ids, dtype=torch.long, device=dev)
            out_lp.append(float(logp[torch.arange(len(c_ids), device=dev), tgt].mean().item()))
        return out_lp

    sc = batch_lp(4)
    tc = batch_lp(5)
    del model
    if dev == "mps":
        torch.mps.empty_cache()
    return [t - s for t, s in zip(tc, sc)]


def run_cross_arch(
    out_path: Path = Path("sessions/exp13_platos_key/cross_arch_chronogpt_report.json"),
) -> dict[str, Any]:
    t0 = time.time()
    dev = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    grc_id, grc_sub = resolve_model("grc")
    zh_id, zh_sub = resolve_model("zh")
    print(f"[Cross-Arch] ChronoGPT-1999 ({CHRONO_REPO}) <-> Eidolon-base ({grc_id}) & Zhaohun-base ({zh_id}) on {dev}", flush=True)

    all_pairs = get_all_24_pairs()
    anchors = build_strictly_disjoint_anchors(all_pairs)

    # 1. Extract ChronoGPT-1999 48-concept RSA + 35% keys, then run ChronoGPT as recipient
    print("\n[1/4] Loading ChronoGPT-1999 (52-layer U-Net modded-NanoGPT, 1.55B)...", flush=True)
    chrono_model, chrono_tok = load_chronogpt(dev)
    H_en = extract_chrono_48(chrono_model, chrono_tok, dev)
    k_en = extract_chrono_keys(chrono_model, chrono_tok, dev, anchors, all_pairs)
    print(f"  ChronoGPT extracted: 48-concept RSA + L35% block {k_en['layer']} (d={k_en['train_Z'].shape[1]})", flush=True)

    # Free ChronoGPT temporarily while extracting Qwen3 models serially (avoids MPS memory contention)
    del chrono_model
    if dev == "mps":
        torch.mps.empty_cache()

    print("\n[2/4] Extracting Eidolon-base (GRC) and Zhaohun-base (ZH) 48-concept RSA & L35% keys...", flush=True)
    H_grc = extract_qwen_48("grc", grc_id, grc_sub, dev)
    H_zh = extract_qwen_48("zh", zh_id, zh_sub, dev)
    k_grc = extract_grc_zh_keys("grc", grc_id, grc_sub, anchors, all_pairs)
    k_zh = extract_grc_zh_keys("zh", zh_id, zh_sub, anchors, all_pairs)

    rsa_results: dict[str, Any] = {}
    for pair_name, A_dict, B_dict in [
        ("chronogpt1999_en__eidolon_grc", H_en, H_grc),
        ("chronogpt1999_en__zhaohun_zh", H_en, H_zh),
    ]:
        rsa_results[pair_name] = {}
        for dp in ("25%", "50%", "75%"):
            m = mantel(rsm(A_dict[dp]), rsm(B_dict[dp]), n_perm=10000)
            loo = procrustes_loo(A_dict[dp], B_dict[dp])
            rsa_results[pair_name][dp] = {**m, **loo}
            print(
                f"  {pair_name:32s} @ {dp} | r={m['pearson']:+.4f} rho={m['spearman']:+.4f} "
                f"p={m['p']:.4f} | LOO Top-1={loo['top1']*100:4.1f}% Top-5={loo['top5']*100:4.1f}%",
                flush=True,
            )

    # 3. ChronoGPT as donor into Qwen3 recipients (EN -> GRC and EN -> ZH) + 2-hop cross-arch chains!
    print("\n[3/4] ChronoGPT-1999 (NanoGPT) -> Eidolon-base (Qwen3 GRC) & Zhaohun-base (Qwen3 ZH)...", flush=True)
    en_to_grc = eval_splits(
        "grc", grc_id, grc_sub, k_grc["layer"], all_pairs,
        k_en["train_Z"], k_grc["train_Z"], k_en["test_keys"], k_grc["test_keys"],
        n_splits=10,
    )
    en_to_zh = eval_splits(
        "zh", zh_id, zh_sub, k_zh["layer"], all_pairs,
        k_en["train_Z"], k_zh["train_Z"], k_en["test_keys"], k_zh["test_keys"],
        n_splits=10,
    )

    # Cross-architecture 2-hop chains routing THROUGH ChronoGPT-1999!
    km_zh_en = fit_platos_key(k_zh["train_Z"], k_en["train_Z"])
    km_en_grc = fit_platos_key(k_en["train_Z"], k_grc["train_Z"])
    km_grc_en = fit_platos_key(k_grc["train_Z"], k_en["train_Z"])
    km_en_zh = fit_platos_key(k_en["train_Z"], k_zh["train_Z"])

    chain_zh_en_grc_vecs = {k: apply_platos_key(apply_platos_key(v, km_zh_en), km_en_grc) for k, v in k_zh["test_keys"].items()}
    chain_grc_en_zh_vecs = {k: apply_platos_key(apply_platos_key(v, km_grc_en), km_en_zh) for k, v in k_grc["test_keys"].items()}
    chain_zh_en_grc_margins = eval_qwen_single_condition("grc", grc_id, grc_sub, k_grc["layer"], all_pairs, chain_zh_en_grc_vecs)
    chain_grc_en_zh_margins = eval_qwen_single_condition("zh", zh_id, zh_sub, k_zh["layer"], all_pairs, chain_grc_en_zh_vecs)

    # 4. Qwen3 donors into ChronoGPT-1999 recipient (ZH -> EN and GRC -> EN)
    print("\n[4/4] Loading ChronoGPT-1999 as recipient (ZH -> EN and GRC -> EN)...", flush=True)
    chrono_model, chrono_tok = load_chronogpt(dev)
    zh_to_en = eval_chrono_recipient(
        chrono_model, chrono_tok, dev, k_en["layer"], all_pairs,
        k_zh["train_Z"], k_en["train_Z"], k_zh["test_keys"], k_en["test_keys"],
        n_splits=10,
    )
    grc_to_en = eval_chrono_recipient(
        chrono_model, chrono_tok, dev, k_en["layer"], all_pairs,
        k_grc["train_Z"], k_en["train_Z"], k_grc["test_keys"], k_en["test_keys"],
        n_splits=10,
    )
    del chrono_model
    if dev == "mps":
        torch.mps.empty_cache()

    bs = {
        "en_to_grc_vs_mu": paired_boot(en_to_grc["full_donor_margins"], en_to_grc["full_mu_margins"], seed=11),
        "en_to_grc_vs_rand10": paired_boot(en_to_grc["full_donor_margins"], en_to_grc["rand10_margins"], seed=12),
        "en_to_zh_vs_mu": paired_boot(en_to_zh["full_donor_margins"], en_to_zh["full_mu_margins"], seed=13),
        "en_to_zh_vs_rand10": paired_boot(en_to_zh["full_donor_margins"], en_to_zh["rand10_margins"], seed=14),
        "zh_to_en_vs_mu": paired_boot(zh_to_en["full_donor_margins"], zh_to_en["full_mu_margins"], seed=15),
        "zh_to_en_vs_rand10": paired_boot(zh_to_en["full_donor_margins"], zh_to_en["rand10_margins"], seed=16),
        "grc_to_en_vs_mu": paired_boot(grc_to_en["full_donor_margins"], grc_to_en["full_mu_margins"], seed=17),
        "grc_to_en_vs_rand10": paired_boot(grc_to_en["full_donor_margins"], grc_to_en["rand10_margins"], seed=18),
        "pooled_4dir_n192_vs_mu": paired_boot(
            en_to_grc["full_donor_margins"] + en_to_zh["full_donor_margins"] + zh_to_en["full_donor_margins"] + grc_to_en["full_donor_margins"],
            en_to_grc["full_mu_margins"] + en_to_zh["full_mu_margins"] + zh_to_en["full_mu_margins"] + grc_to_en["full_mu_margins"],
            seed=19,
        ),
        "pooled_4dir_n192_vs_rand10": paired_boot(
            en_to_grc["full_donor_margins"] + en_to_zh["full_donor_margins"] + zh_to_en["full_donor_margins"] + grc_to_en["full_donor_margins"],
            en_to_grc["rand10_margins"] + en_to_zh["rand10_margins"] + zh_to_en["rand10_margins"] + grc_to_en["rand10_margins"],
            seed=20,
        ),
        "chain_zh_en_grc_vs_mu": paired_boot(chain_zh_en_grc_margins, en_to_grc["full_mu_margins"], seed=21),
        "chain_grc_en_zh_vs_mu": paired_boot(chain_grc_en_zh_margins, en_to_zh["full_mu_margins"], seed=22),
    }

    report = {
        "experiment": "Cross-Architecture & Cross-Lab Control: ChronoGPT-1999 (modded-NanoGPT) <-> Eidolon-base & Zhaohun-base (Qwen3)",
        "chrono_model": CHRONO_REPO,
        "grc_model": grc_id,
        "zh_model": zh_id,
        "n_anchors": len(anchors),
        "n_swaps_per_dir": 48,
        "rsa_48_isolated": rsa_results,
        "en_to_grc": en_to_grc,
        "en_to_zh": en_to_zh,
        "zh_to_en": zh_to_en,
        "grc_to_en": grc_to_en,
        "chain_zh_en_grc_mean": round(float(np.mean(chain_zh_en_grc_margins)), 4),
        "chain_grc_en_zh_mean": round(float(np.mean(chain_grc_en_zh_margins)), 4),
        "bootstrap_stats": bs,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n================ CROSS-ARCHITECTURE SUMMARY (CHRONOGPT-1999 <-> QWEN3) ================")
    for k in ("en_to_grc", "en_to_zh", "zh_to_en", "grc_to_en"):
        r = report[k]
        print(f"  {k:10s} | splits>mu={r['splits_beating_mu']} splits>rand={r['splits_beating_rand']} | vs_rand10={bs[k+'_vs_rand10']}")
    print(f"  POOLED (n=192): vs_mu={bs['pooled_4dir_n192_vs_mu']} | vs_rand10={bs['pooled_4dir_n192_vs_rand10']}")
    print(f"  2-HOP CHAINS THROUGH CHRONOGPT: ZH->EN->GRC={report['chain_zh_en_grc_mean']:+.4f} ({bs['chain_zh_en_grc_vs_mu']}) | GRC->EN->ZH={report['chain_grc_en_zh_mean']:+.4f} ({bs['chain_grc_en_zh_vs_mu']})")
    print(f"Saved -> {out_path} ({report['elapsed_sec']}s)")
    return report


if __name__ == "__main__":
    run_cross_arch()
