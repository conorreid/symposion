"""Extension to Experiment #13: Plato's Key with Virgilio-LATIN (<=1450 CE) vs Greek (<=610) & Song Chinese (<=1279).

Because Virgilio's pretraining corpus is predominantly Latin (with Trecento Italian as a smaller slice),
this adds Medieval/Classical Latin anchors and held-out opposite pairs into the exact same closed-form
Plato's Key harness as Exp #13 (`sessions/exp13_platos_key/platos_key_latin_report.json`).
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

from symposion.platonic_exp import CONCEPTS_48, HEADERS
from symposion.platos_key_exp import (
    EXTRA_TRAIN_CONCEPTS,
    HELD_OUT_SWAP_PAIRS,
    MODELS,
    apply_platos_key,
    fit_platos_key,
    make_random_key_map,
)

# Latin translations for the 12 held-out opposite swap pairs (exact match to HELD_OUT_SWAP_PAIRS!)
LATIN_HELD_OUT: dict[str, dict[str, str]] = {
    "fire": {"la": "igne", "cont": "ardet et calefacit"},
    "water": {"la": "aqua", "cont": "fluit et refrigerat"},
    "sun": {"la": "sole", "cont": "lucem diei affert"},
    "night": {"la": "nocte", "cont": "tenebras et somnum inducit"},
    "war": {"la": "bello", "cont": "pugna et sanguis"},
    "peace": {"la": "pace", "cont": "quies et concordia"},
    "winter": {"la": "hieme", "cont": "frigus et nix"},
    "summer": {"la": "aestate", "cont": "calor et messis"},
    "sea": {"la": "mari", "cont": "fluctus et naves"},
    "mountain": {"la": "monte", "cont": "saxa et alta cacumina"},
    "king": {"la": "rege", "cont": "imperium et thronus"},
    "poverty": {"la": "paupertate", "cont": "inopia et fames"},
    "music": {"la": "musica", "cont": "lyra et harmonia vocis"},
    "silence": {"la": "silentio", "cont": "nihil loqui et tacere"},
    "grief": {"la": "dolore", "cont": "lacrimae et luctus"},
    "joy": {"la": "gaudio", "cont": "risus et laetitia"},
    "bird": {"la": "avibus", "cont": "pennae in caelo volantes"},
    "fish": {"la": "piscibus", "cont": "natant in profundo aquae"},
    "life": {"la": "vita", "cont": "spiritus et motus"},
    "death": {"la": "morte", "cont": "finis et sepulcrum"},
    "wine": {"la": "vino", "cont": "bibere de poculo"},
    "bread": {"la": "pane", "cont": "comedere de frumento"},
    "gold": {"la": "auro", "cont": "divitiae et thesaurus"},
    "iron": {"la": "ferro", "cont": "arma dura et gladii"},
}

LATIN_EXTRA_TRAIN: dict[str, str] = {
    "earth": "terra", "sky": "caelo", "cloud": "nube", "rain": "pluvia", "snow": "nive",
    "star": "stellis", "spring_season": "vere", "autumn": "autumno", "forest": "silva",
    "flower": "flore", "grass": "herba", "seed": "semine", "fruit": "fructu", "horse": "equo",
    "dog": "cane", "wolf": "lupo", "lion": "leone", "serpent": "serpente", "father": "patre",
    "brother": "fratre", "wife": "uxore", "teacher": "magistro", "doctor": "medico",
    "farmer": "agricola", "merchant": "mercatore", "city": "civitate", "temple": "templo",
    "bridge": "ponte", "gate": "porta", "wall": "muro", "book": "libro", "name": "nomine",
    "voice": "voce", "eye": "oculo", "hand": "manu", "heart": "corde", "head": "capite",
    "bone": "osse", "dream": "somnio", "truth": "veritate", "lie": "mendacio", "time": "tempore",
    "number": "numero", "medicine": "medicina", "prison": "carcere", "tribute": "tributo",
    "harbor": "portu", "lamp": "lucerna",
}

KEY_FRAMES_ALL = {
    "grc": lambda w: f"Περὶ {w}",
    "zh": lambda w: f"論{w}",
    "la": lambda w: f"De {w}",
}
SWAP_FRAMES_ALL = {
    "grc": lambda w: f"Περὶ {w}· ἡ φύσις αὐτοῦ ἐστιν ὅτι ",
    "zh": lambda w: f"論{w}。其性乃",
    "la": lambda w: f"De {w}: natura eius est quod ",
}
MODELS_ALL = {
    "grc": MODELS["grc"],
    "zh": MODELS["zh"],
    "la": MODELS["it"],  # Virgilio/ft-AB50
}


def build_latin_anchors() -> list[dict[str, str]]:
    held_ids = set()
    for p in HELD_OUT_SWAP_PAIRS:
        held_ids.add(p["a"]["id"])
        held_ids.add(p["b"]["id"])
    held_ids |= {"song", "laughter", "sea", "poverty", "music", "joy", "fish", "life", "summer", "peace", "iron"}

    anchors: list[dict[str, str]] = []
    seen = set()
    for x in EXTRA_TRAIN_CONCEPTS:
        anchors.append({"id": x["id"], "grc": x["grc"], "zh": x["zh"], "la": LATIN_EXTRA_TRAIN[x["id"]]})
        seen.add(x["id"])
    for c in CONCEPTS_48:
        if c["id"] not in held_ids and c["id"] not in seen:
            anchors.append({"id": c["id"], "grc": c["grc"], "zh": c["zh"], "la": c["la"]})
            seen.add(c["id"])
    return anchors


def extract_keys(lang: str, anchors: list[dict[str, str]], depth_frac: float = 0.35) -> dict[str, Any]:
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(MODELS_ALL[lang])
    model = AutoModelForCausalLM.from_pretrained(MODELS_ALL[lang], dtype=torch.float32).to(dev)
    model.eval()
    l_idx = max(1, round(model.config.num_hidden_layers * depth_frac))
    hdr = HEADERS[lang]

    def get_key(word: str) -> np.ndarray:
        ids = tok.encode(hdr + KEY_FRAMES_ALL[lang](word), add_special_tokens=False)
        x = torch.tensor([ids], dtype=torch.long, device=dev)
        with torch.no_grad():
            hs = model(input_ids=x, output_hidden_states=True).hidden_states
        return hs[l_idx][0, -1].float().cpu().numpy()

    train_Z = np.stack([get_key(a[lang]) for a in anchors], axis=0)
    test_keys = {}
    for pair in HELD_OUT_SWAP_PAIRS:
        for side in ("a", "b"):
            item = pair[side]
            w = LATIN_HELD_OUT[item["id"]]["la"] if lang == "la" else item[lang]
            test_keys[item["id"]] = get_key(w)

    del model
    if dev == "mps":
        torch.mps.empty_cache()
    return {"layer": l_idx, "train_Z": train_Z, "test_keys": test_keys}


def eval_recipient(rec_lang: str, l_idx: int, conditions: list[tuple[str, dict[str, np.ndarray | None]]]) -> dict[str, Any]:
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(MODELS_ALL[rec_lang])
    model = AutoModelForCausalLM.from_pretrained(MODELS_ALL[rec_lang], dtype=torch.float32).to(dev)
    model.eval()
    hdr = HEADERS[rec_lang]

    def score_cont(prefix_ids: list[int], cont_text: str, swap_pos: int, swap_vec: np.ndarray | None) -> float:
        cont_ids = tok.encode(cont_text, add_special_tokens=False)
        x = torch.tensor([prefix_ids + cont_ids], dtype=torch.long, device=dev)
        handle = None
        if swap_vec is not None:
            v_t = torch.tensor(swap_vec, dtype=torch.float32, device=dev)
            def hook(_m, _i, out):
                h = out[0] if isinstance(out, tuple) else out
                h = h.clone()
                h[:, swap_pos, :] = v_t
                return (h,) + out[1:] if isinstance(out, tuple) else h
            handle = model.model.layers[l_idx - 1].register_forward_hook(hook)
        try:
            with torch.no_grad():
                logits = model(input_ids=x).logits[0]
            p_len = len(prefix_ids)
            logp = F.log_softmax(logits[p_len - 1 : -1].float(), dim=-1)
            tgt = x[0, p_len:]
            return float(logp[torch.arange(len(tgt), device=dev), tgt].mean().item())
        finally:
            if handle is not None:
                handle.remove()

    out = {}
    for label, vdict in conditions:
        rows = []
        for pair in HELD_OUT_SWAP_PAIRS:
            for s_side, t_side in (("a", "b"), ("b", "a")):
                src, tgt = pair[s_side], pair[t_side]
                sw = LATIN_HELD_OUT[src["id"]]["la"] if rec_lang == "la" else src[rec_lang]
                scont = LATIN_HELD_OUT[src["id"]]["cont"] if rec_lang == "la" else src["cont"][rec_lang]
                tcont = LATIN_HELD_OUT[tgt["id"]]["cont"] if rec_lang == "la" else tgt["cont"][rec_lang]
                key_ids = tok.encode(hdr + KEY_FRAMES_ALL[rec_lang](sw), add_special_tokens=False)
                full_ids = tok.encode(hdr + SWAP_FRAMES_ALL[rec_lang](sw), add_special_tokens=False)
                swap_pos = len(key_ids) - 1
                svec = vdict.get(tgt["id"])
                lp_s = score_cont(full_ids, scont, swap_pos, svec)
                lp_t = score_cont(full_ids, tcont, swap_pos, svec)
                m = lp_t - lp_s
                rows.append({"pair": pair["pair"], "src": src["id"], "tgt": tgt["id"], "margin": round(m, 4), "flipped": m > 0})
        flip = sum(1 for r in rows if r["flipped"]) / len(rows)
        mean_m = float(np.mean([r["margin"] for r in rows]))
        out[label] = {"flip_rate": round(flip, 4), "mean_margin": round(mean_m, 4), "rows": rows}
        print(f"  [Recipient={rec_lang.upper():3s}] {label:22s} | Flip={flip*100:5.1f}% | Mean Margin={mean_m:+.3f} nats", flush=True)

    del model
    if dev == "mps":
        torch.mps.empty_cache()
    return out


def paired_boot(a_rows, b_rows, n_boot=5000, seed=42):
    diffs = np.array([a["margin"] - b["margin"] for a, b in zip(a_rows, b_rows)], dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diffs), size=(n_boot, len(diffs)))
    means = diffs[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    p = float((np.sum(means <= 0) + 1) / (n_boot + 1))
    return round(float(diffs.mean()), 4), round(float(lo), 4), round(float(hi), 4), round(p, 5)


def run() -> None:
    t0 = time.time()
    anchors = build_latin_anchors()
    print(f"Anchors: {len(anchors)} | Running Plato's Key (Greek <-> Chinese <-> LATIN) ...", flush=True)
    keys = {lang: extract_keys(lang, anchors, depth_frac=0.35) for lang in ("grc", "zh", "la")}

    m_zh_grc = fit_platos_key(keys["zh"]["train_Z"], keys["grc"]["train_Z"])
    m_la_grc = fit_platos_key(keys["la"]["train_Z"], keys["grc"]["train_Z"])
    m_la_zh = fit_platos_key(keys["la"]["train_Z"], keys["zh"]["train_Z"])
    m_grc_zh = fit_platos_key(keys["grc"]["train_Z"], keys["zh"]["train_Z"])
    m_grc_la = fit_platos_key(keys["grc"]["train_Z"], keys["la"]["train_Z"])
    m_zh_la = fit_platos_key(keys["zh"]["train_Z"], keys["la"]["train_Z"])

    r_la_grc = make_random_key_map(m_la_grc, seed=3001)
    r_la_zh = make_random_key_map(m_la_zh, seed=3002)
    r_grc_la = make_random_key_map(m_grc_la, seed=3003)

    none_d = {tid: None for tid in keys["la"]["test_keys"]}

    res_la = eval_recipient("la", keys["la"]["layer"], [
        ("no_swap_baseline", none_d),
        ("self_swap_ceiling", keys["la"]["test_keys"]),
        ("donor_grc_to_la", {t: apply_platos_key(v, m_grc_la) for t, v in keys["grc"]["test_keys"].items()}),
        ("donor_zh_to_la", {t: apply_platos_key(v, m_zh_la) for t, v in keys["zh"]["test_keys"].items()}),
        ("chained_zh_grc_la", {t: apply_platos_key(apply_platos_key(v, m_zh_grc), m_grc_la) for t, v in keys["zh"]["test_keys"].items()}),
        ("mean_erasure_ctrl", {t: m_grc_la["mu_B"] for t in keys["la"]["test_keys"]}),
        ("random_rotation_ctrl", {t: apply_platos_key(v, r_grc_la) for t, v in keys["grc"]["test_keys"].items()}),
    ])

    res_grc = eval_recipient("grc", keys["grc"]["layer"], [
        ("no_swap_baseline", none_d),
        ("self_swap_ceiling", keys["grc"]["test_keys"]),
        ("donor_la_to_grc", {t: apply_platos_key(v, m_la_grc) for t, v in keys["la"]["test_keys"].items()}),
        ("donor_zh_to_grc", {t: apply_platos_key(v, m_zh_grc) for t, v in keys["zh"]["test_keys"].items()}),
        ("chained_la_zh_grc", {t: apply_platos_key(apply_platos_key(v, m_la_zh), m_zh_grc) for t, v in keys["la"]["test_keys"].items()}),
        ("mean_erasure_ctrl", {t: m_la_grc["mu_B"] for t in keys["grc"]["test_keys"]}),
        ("random_rotation_ctrl", {t: apply_platos_key(v, r_la_grc) for t, v in keys["la"]["test_keys"].items()}),
    ])

    res_zh = eval_recipient("zh", keys["zh"]["layer"], [
        ("no_swap_baseline", none_d),
        ("self_swap_ceiling", keys["zh"]["test_keys"]),
        ("donor_la_to_zh", {t: apply_platos_key(v, m_la_zh) for t, v in keys["la"]["test_keys"].items()}),
        ("donor_grc_to_zh", {t: apply_platos_key(v, m_grc_zh) for t, v in keys["grc"]["test_keys"].items()}),
        ("chained_grc_la_zh", {t: apply_platos_key(apply_platos_key(v, m_grc_la), m_la_zh) for t, v in keys["grc"]["test_keys"].items()}),
        ("mean_erasure_ctrl", {t: m_la_zh["mu_B"] for t in keys["zh"]["test_keys"]}),
        ("random_rotation_ctrl", {t: apply_platos_key(v, r_la_zh) for t, v in keys["la"]["test_keys"].items()}),
    ])

    print("\n--- Paired 5,000-Replicate Bootstrap CIs (Greek <-> Chinese <-> LATIN) ---", flush=True)
    all_d, all_m, all_r = [], [], []
    for rname, rd, arms in [
        ("la", res_la, ["donor_grc_to_la", "donor_zh_to_la"]),
        ("grc", res_grc, ["donor_la_to_grc", "donor_zh_to_grc"]),
        ("zh", res_zh, ["donor_la_to_zh", "donor_grc_to_zh"]),
    ]:
        for a in arms:
            all_d.extend(rd[a]["rows"])
            all_m.extend(rd["mean_erasure_ctrl"]["rows"])
            all_r.extend(rd["random_rotation_ctrl"]["rows"])
            m1, l1, h1, p1 = paired_boot(rd[a]["rows"], rd["mean_erasure_ctrl"]["rows"])
            m2, l2, h2, p2 = paired_boot(rd[a]["rows"], rd["random_rotation_ctrl"]["rows"])
            print(f"  {rname:3s} | {a:16s} vs mu_B={m1:+.3f} [{l1:+.3f},{h1:+.3f}] p={p1:.4f} | vs rand={m2:+.3f} [{l2:+.3f},{h2:+.3f}] p={p2:.4f}", flush=True)

    pm1 = paired_boot(all_d, all_m)
    pm2 = paired_boot(all_d, all_r)
    print(f"\nPOOLED (n=144 direct swaps, GRC/ZH/LA) vs mu_B: {pm1[0]:+.3f} [{pm1[1]:+.3f}, {pm1[2]:+.3f}] p={pm1[3]:.5f}", flush=True)
    print(f"POOLED (n=144 direct swaps, GRC/ZH/LA) vs rand: {pm2[0]:+.3f} [{pm2[1]:+.3f}, {pm2[2]:+.3f}] p={pm2[3]:.5f}", flush=True)

    out_file = Path("sessions/exp13_platos_key/platos_key_latin_report.json")
    out_file.write_text(json.dumps({
        "n_train_anchors": len(anchors),
        "n_test_swaps": len(HELD_OUT_SWAP_PAIRS) * 2,
        "recipient_la": res_la,
        "recipient_grc": res_grc,
        "recipient_zh": res_zh,
        "pooled_vs_mean": {"diff": pm1[0], "ci": [pm1[1], pm1[2]], "p": pm1[3]},
        "pooled_vs_rand": {"diff": pm2[0], "ci": [pm2[1], pm2[2]], "p": pm2[3]},
        "elapsed_sec": round(time.time() - t0, 2),
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved -> {out_file} ({time.time() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    run()
