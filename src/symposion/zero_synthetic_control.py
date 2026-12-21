"""Zero-Synthetic Pure-Historical Control: Akhilleus (324M, Greek/Latin <=610 CE) <-> Dongpo (306M, Classical Chinese <=1279 CE).

Closes Limitation #4 of the standalone Plato's Key paper: unlike Eidolon-1B/base and
Zhaohun-1.5B/base (whose pretraining mixes included source-grounded period-language
deliberation traces before authentic prose cooldown), Akhilleus and Dongpo base checkpoints
were pretrained on 100% authentic pre-cutoff historical corpora with ZERO synthetic data,
ZERO English, ZERO SFT, and ZERO GRPO.

Runs the exact same two protocols as Experiments 1 & 2:
  1. 48-concept isolated single-word RSA (depths 25%, 50%, 75%) + 10k-permutation Mantel +
     LOO orthogonal Procrustes Top-1/Top-5/MRR + 324M random-init null control.
  2. Closed-form Plato's Key causal hidden-state swaps (35% depth = L7 of 20) between
     Ancient Greek (Akhilleus base) and Classical Chinese (Dongpo base) across n=48 held-out
     opposite swaps per direction (n=96 pooled), 71 strictly disjoint anchors, 10 independent
     80% anchor splits (57/71 anchors), and 10 independent random orthogonal rotation seeds.

Auto-falls back to Hugging Face (`subfolder="base"`) when local shared storage is absent.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from symposion.grc_zh_stability import eval_splits, extract_grc_zh_keys, paired_boot
from symposion.platonic_exp import CONCEPTS_48, HEADERS, ISOLATED_FRAMES, mantel, procrustes_loo, rsm
from symposion.platos_key_base_replication import build_strictly_disjoint_anchors, get_all_24_pairs

LOCAL_DEFAULTS = {
    "grc": "/Volumes/shared_storage/nekyia/models/Akhilleus-run4",
    "zh": "/Volumes/shared_storage/nekyia/models/Dongpo/out",
}
HF_DEFAULTS = {
    "grc": "ordos-research/nekyia-akhilleus",
    "zh": "ordos-research/nekyia-dongpo",
}


def resolve_zero_synth(lang: str) -> tuple[str, str]:
    local = Path(LOCAL_DEFAULTS[lang])
    if local.exists():
        return str(local), ""
    return HF_DEFAULTS[lang], "base"


def extract_48_isolated(
    lang: str,
    model_id: str,
    subfolder: str,
    random_init: bool = False,
) -> dict[str, np.ndarray]:
    dev = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    kw = {"subfolder": subfolder} if subfolder else {}
    tok = AutoTokenizer.from_pretrained(model_id, **kw)
    if random_init:
        torch.manual_seed(2026)
        cfg = AutoConfig.from_pretrained(model_id, **kw)
        model = AutoModelForCausalLM.from_config(cfg).to(dev)
    else:
        model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float32, **kw).to(dev)
    model.eval()
    n_layers = model.config.num_hidden_layers
    depths = {"25%": max(1, round(n_layers * 0.25)), "50%": max(1, round(n_layers * 0.50)), "75%": max(1, round(n_layers * 0.75))}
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


def run_zero_synthetic_control(
    out_path: Path = Path("sessions/exp13_platos_key/zero_synthetic_akhilleus_dongpo.json"),
) -> dict[str, Any]:
    t0 = time.time()
    grc_id, grc_sub = resolve_zero_synth("grc")
    zh_id, zh_sub = resolve_zero_synth("zh")
    print(f"[Zero-Synth] Akhilleus (324M, GRC/LA <=610): {grc_id} (subfolder={grc_sub!r})", flush=True)
    print(f"[Zero-Synth] Dongpo    (306M, ZH <=1279):    {zh_id} (subfolder={zh_sub!r})", flush=True)

    # Part 1: 48-Concept Isolated Single-Word RSA (+ random-init 324M null)
    print("\n[Part 1] Extracting 48-concept isolated representations (Akhilleus GRC/LA, Dongpo ZH, Random-Init)...", flush=True)
    H_grc = extract_48_isolated("grc", grc_id, grc_sub)
    H_la = extract_48_isolated("la", grc_id, grc_sub)
    H_zh = extract_48_isolated("zh", zh_id, zh_sub)
    H_rand = extract_48_isolated("grc", grc_id, grc_sub, random_init=True)

    rsa_results: dict[str, Any] = {}
    for pair_name, A_dict, B_dict in [
        ("akhilleus_grc__dongpo_zh", H_grc, H_zh),
        ("akhilleus_la__dongpo_zh", H_la, H_zh),
        ("random_init_324m__dongpo_zh", H_rand, H_zh),
    ]:
        rsa_results[pair_name] = {}
        for dp in ("25%", "50%", "75%"):
            m = mantel(rsm(A_dict[dp]), rsm(B_dict[dp]), n_perm=10000)
            loo = procrustes_loo(A_dict[dp], B_dict[dp])
            rsa_results[pair_name][dp] = {**m, **loo}
            print(
                f"  {pair_name:28s} @ {dp} | r={m['pearson']:+.4f} rho={m['spearman']:+.4f} "
                f"p={m['p']:.4f} | LOO Top-1={loo['top1']*100:4.1f}% Top-5={loo['top5']*100:4.1f}%",
                flush=True,
            )

    # Part 2: Closed-Form Plato's Key Functional Swaps (10 Splits x 10 Seeds, n=48/dir = 96 pooled)
    print("\n[Part 2] Extracting 35%-depth Plato's Key states (71 disjoint anchors, 48 held-out swaps/dir)...", flush=True)
    all_pairs = get_all_24_pairs()
    anchors = build_strictly_disjoint_anchors(all_pairs)
    k_grc = extract_grc_zh_keys("grc", grc_id, grc_sub, anchors, all_pairs)
    k_zh = extract_grc_zh_keys("zh", zh_id, zh_sub, anchors, all_pairs)
    print(f"  Extracted L35%: Akhilleus L{k_grc['layer']}, Dongpo L{k_zh['layer']} (anchors={len(anchors)})", flush=True)

    print("\n[Part 2a] Dongpo (ZH) -> Akhilleus (GRC) 10 splits x 10 seeds...", flush=True)
    res_zh_to_grc = eval_splits(
        "grc", grc_id, grc_sub, k_grc["layer"], all_pairs,
        k_zh["train_Z"], k_grc["train_Z"], k_zh["test_keys"], k_grc["test_keys"],
        n_splits=10,
    )
    print("\n[Part 2b] Akhilleus (GRC) -> Dongpo (ZH) 10 splits x 10 seeds...", flush=True)
    res_grc_to_zh = eval_splits(
        "zh", zh_id, zh_sub, k_zh["layer"], all_pairs,
        k_grc["train_Z"], k_zh["train_Z"], k_grc["test_keys"], k_zh["test_keys"],
        n_splits=10,
    )

    bs = {
        "zh_to_grc_vs_mu": paired_boot(res_zh_to_grc["full_donor_margins"], res_zh_to_grc["full_mu_margins"], seed=1),
        "zh_to_grc_vs_rand10": paired_boot(res_zh_to_grc["full_donor_margins"], res_zh_to_grc["rand10_margins"], seed=2),
        "grc_to_zh_vs_mu": paired_boot(res_grc_to_zh["full_donor_margins"], res_grc_to_zh["full_mu_margins"], seed=3),
        "grc_to_zh_vs_rand10": paired_boot(res_grc_to_zh["full_donor_margins"], res_grc_to_zh["rand10_margins"], seed=4),
        "pooled_n96_vs_mu": paired_boot(
            res_zh_to_grc["full_donor_margins"] + res_grc_to_zh["full_donor_margins"],
            res_zh_to_grc["full_mu_margins"] + res_grc_to_zh["full_mu_margins"],
            seed=5,
        ),
        "pooled_n96_vs_rand10": paired_boot(
            res_zh_to_grc["full_donor_margins"] + res_grc_to_zh["full_donor_margins"],
            res_zh_to_grc["rand10_margins"] + res_grc_to_zh["rand10_margins"],
            seed=6,
        ),
    }

    report = {
        "experiment": "Zero-Synthetic Pure-Historical Control: Akhilleus (324M) <-> Dongpo (306M)",
        "grc_model": grc_id,
        "zh_model": zh_id,
        "n_anchors": len(anchors),
        "n_swaps_per_dir": 48,
        "n_splits": 10,
        "rsa_48_isolated": rsa_results,
        "zh_to_grc": res_zh_to_grc,
        "grc_to_zh": res_grc_to_zh,
        "bootstrap_stats": bs,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n================ ZERO-SYNTHETIC SUMMARY (AKHILLEUS 324M <-> DONGPO 306M) ================")
    print(f"ZH->GRC: splits>{chr(956)}={res_zh_to_grc['splits_beating_mu']} splits>rand={res_zh_to_grc['splits_beating_rand']} | full vs rand10={bs['zh_to_grc_vs_rand10']}")
    print(f"GRC->ZH: splits>{chr(956)}={res_grc_to_zh['splits_beating_mu']} splits>rand={res_grc_to_zh['splits_beating_rand']} | full vs rand10={bs['grc_to_zh_vs_rand10']}")
    print(f"POOLED (n=96): vs {chr(956)}={bs['pooled_n96_vs_mu']} | vs rand10={bs['pooled_n96_vs_rand10']}")
    print(f"Saved -> {out_path} ({report['elapsed_sec']}s)")
    return report


if __name__ == "__main__":
    run_zero_synthetic_control()
