"""Expanded Replication of Experiments #12 & #13 on PURE PRETRAINED BASE Checkpoints (Zero SFT / Zero GRPO).

Directly addresses reviewer critiques of Log 011:
  1. Uses PURE pretrained base weights (`Eidolon-1B/base`, `Zhaohun-1.5B/base`, `Virgilio/final`) —
     eliminating any shared SFT/GRPO dialogue post-training confound.
  2. Doubles the held-out functional swap test set from 24 to 48 directed swaps per recipient
     (24 disjoint opposite pairs x 2 directions = 288 pooled direct cross-civilization swaps).
  3. Averages the random-rotation control across 5 independent Haar-random orthogonal seeds.
  4. Computes exact 5,000-replicate paired bootstrap 95% CIs for:
       - Direct Plato's Key vs. Mean Erasure (mu_B)
       - Direct Plato's Key vs. 5-Seed Mean Random Orthogonal Rotation
       - 2-Hop Chained Key minus Direct Key (testing equivalence to 0.000 rather than reporting '>100%').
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

from symposion.platonic_exp import CONCEPTS_48, HEADERS, ISOLATED_FRAMES, mantel, procrustes_loo, rsm
from symposion.platos_key_exp import (
    HELD_OUT_SWAP_PAIRS,
    apply_platos_key,
    fit_platos_key,
    make_random_key_map,
)
from symposion.platos_key_latin import (
    KEY_FRAMES_ALL,
    LATIN_HELD_OUT,
    SWAP_FRAMES_ALL,
    build_latin_anchors,
)

def _res_base(local_path: str, hf_id: str) -> tuple[str, str]:
    return (local_path, "") if Path(local_path).exists() else (hf_id, "base")


BASE_MODELS = {
    "grc": _res_base("/Volumes/shared_storage/nekyia/models/Eidolon-1B/base", "ordos-research/nekyia-eidolon"),
    "zh": _res_base("/Volumes/shared_storage/nekyia/models/Zhaohun-1.5B/base", "ordos-research/nekyia-zhaohun"),
    "la": _res_base("/Volumes/shared_storage/nekyia/models/Virgilio/final", "ordos-research/nekyia-virgilio"),
}
# Total held-out test set = 24 opposite pairs = 48 directed swaps per recipient (288 direct swaps total!)
EXTRA_12_SWAP_PAIRS: list[dict[str, Any]] = [
    {
        "pair": "day_vs_darkness",
        "a": {"id": "day", "grc": "ἡμέρας", "zh": "晝", "la": "die",
              "cont": {"grc": "φῶς καὶ ἔργον ἀνθρώπων", "zh": "白日昭明百工興", "la": "lux et opus hominum"}},
        "b": {"id": "darkness", "grc": "σκότους", "zh": "暗", "la": "tenebris",
              "cont": {"grc": "οὐδὲν ὁρᾶται ἐν νυκτί", "zh": "幽冥不見指掌", "la": "nihil cernitur in umbra"}},
    },
    {
        "pair": "youth_vs_oldage",
        "a": {"id": "youth", "grc": "νεότητος", "zh": "少", "la": "iuventute",
              "cont": {"grc": "ῥώμη καὶ ἀκμὴ σώματος", "zh": "血氣方剛精力盛", "la": "robur et vigor corporis"}},
        "b": {"id": "oldage", "grc": "γήρως", "zh": "老", "la": "senectute",
              "cont": {"grc": "ἀσθένεια καὶ πολιαὶ τρίχες", "zh": "髮白體衰氣力微", "la": "debilitas et cani capilli"}},
    },
    {
        "pair": "wealth_vs_hunger",
        "a": {"id": "wealth", "grc": "πλούτου", "zh": "富", "la": "divitiis",
              "cont": {"grc": "χρήματα πολλὰ καὶ ἀφθονία", "zh": "倉廩實而財帛豐", "la": "opes multae et abundantia"}},
        "b": {"id": "famine", "grc": "λιμοῦ", "zh": "飢", "la": "fame",
              "cont": {"grc": "σπάνις σίτου καὶ ἔνδεια", "zh": "穀絕民餒無所食", "la": "inopia panis et egestas"}},
    },
    {
        "pair": "health_vs_disease",
        "a": {"id": "health", "grc": "ὑγιείας", "zh": "康", "la": "sanitate",
              "cont": {"grc": "εὐεξία καὶ ἰσχὺς σώματος", "zh": "身安氣和無疾苦", "la": "valetudo bona et vires"}},
        "b": {"id": "disease", "grc": "νόσου", "zh": "疾", "la": "morbo",
              "cont": {"grc": "πυρετὸς καὶ πόνος ἀλγεινός", "zh": "寒熱交作臥床呻吟", "la": "febris et dolor gravis"}},
    },
    {
        "pair": "friend_vs_enemy",
        "a": {"id": "ally", "grc": "φίλου", "zh": "友", "la": "amico",
              "cont": {"grc": "εὔνοια καὶ βοήθεια πιστή", "zh": "相親相助不背棄", "la": "benevolentia et auxilium fidele"}},
        "b": {"id": "foe", "grc": "ἐχθροῦ", "zh": "仇", "la": "inimico",
              "cont": {"grc": "μῖσος καὶ βλάβη φανερά", "zh": "怨恨相攻欲相害", "la": "odium et damnum manifestum"}},
    },
    {
        "pair": "courage_vs_fear",
        "a": {"id": "valor", "grc": "ἀνδρείας", "zh": "勇", "la": "fortitudine",
              "cont": {"grc": "ὑπομένειν κινδύνους ἀφόβως", "zh": "臨危不懼挺身赴難", "la": "pericula sine timore sustinere"}},
        "b": {"id": "terror", "grc": "φόβου", "zh": "懼", "la": "timore",
              "cont": {"grc": "τρέμειν καὶ φεύγειν δεινόν", "zh": "心悸股慄退避不敢", "la": "tremere et fugere periculum"}},
    },
    {
        "pair": "wisdom_vs_folly",
        "a": {"id": "prudence", "grc": "σοφίας", "zh": "智", "la": "sapientia",
              "cont": {"grc": "γνῶσις ἀληθείας καὶ φρόνησις", "zh": "明察是非深知大理", "la": "cognitio veri et prudentia"}},
        "b": {"id": "folly", "grc": "ἀνοίας", "zh": "愚", "la": "stultitia",
              "cont": {"grc": "ἄγνοια καὶ σφάλμα γνώμης", "zh": "昏昧無知妄行失措", "la": "ignorantia et error mentis"}},
    },
    {
        "pair": "sweet_vs_bitter",
        "a": {"id": "honey", "grc": "μέλιτος", "zh": "蜜", "la": "melle",
              "cont": {"grc": "γλυκὺ τῇ γεύσει καὶ ἡδύ", "zh": "甘甜芳美適於口", "la": "dulce gustu et suave"}},
        "b": {"id": "gall", "grc": "χολῆς", "zh": "膽", "la": "felle",
              "cont": {"grc": "πικρὸν καὶ δυσχερὲς γεύεσθαι", "zh": "極苦澀口難以咽", "la": "amarum et asperum gustu"}},
    },
    {
        "pair": "victory_vs_defeat",
        "a": {"id": "victory", "grc": "νίκης", "zh": "勝", "la": "victoria",
              "cont": {"grc": "τρόπαιον καὶ στέφανος δόξης", "zh": "凱旋奏功威震四方", "la": "triumphus et corona gloriae"}},
        "b": {"id": "flight", "grc": "ἥττης", "zh": "敗", "la": "clade",
              "cont": {"grc": "φυγὴ καὶ ἀπώλεια στρατοῦ", "zh": "軍潰奔逃喪師失地", "la": "fuga et ruina exercitus"}},
    },
    {
        "pair": "sleep_vs_waking",
        "a": {"id": "slumber", "grc": "ὕπνου", "zh": "眠", "la": "somno",
              "cont": {"grc": "ἀνάπαυσις καμάτων ἐν νυκτί", "zh": "閉目息勞忘其憂慮", "la": "quies laborum in nocte"}},
        "b": {"id": "vigil", "grc": "ἀγρυπνίας", "zh": "醒", "la": "vigilia",
              "cont": {"grc": "ἐγρηγορέναι καὶ φυλάττειν", "zh": "徹夜不寐警省守望", "la": "vigilare et custodire"}},
    },
    {
        "pair": "storm_vs_calm",
        "a": {"id": "tempest", "grc": "θύελλης", "zh": "嵐", "la": "tempestate",
              "cont": {"grc": "βρονταὶ καὶ ἄνεμοι σφοδροί", "zh": "狂風暴雨雷電交加", "la": "tonitrua et venti vehementes"}},
        "b": {"id": "calm", "grc": "γαλήνης", "zh": "靜", "la": "tranquillitate",
              "cont": {"grc": "θάλαττα λεία ἄνευ κύματος", "zh": "風平浪息水波不興", "la": "mare planum sine fluctibus"}},
    },
    {
        "pair": "freedom_vs_slavery",
        "a": {"id": "liberty", "grc": "ἐλευθερίας", "zh": "逸", "la": "libertate",
              "cont": {"grc": "αὐτονομία καὶ μηδενὶ δουλεύειν", "zh": "自適其志不為人役", "la": "sui iuris esse sine servo"}},
        "b": {"id": "bondage", "grc": "δουλείας", "zh": "奴", "la": "servitute",
              "cont": {"grc": "δεσμοὶ καὶ ζυγὸν δεσπότου", "zh": "身受羈絆聽命於主", "la": "vincula et iugum domini"}},
    },
]


def get_all_24_pairs() -> list[dict[str, Any]]:
    pairs = []
    for p in HELD_OUT_SWAP_PAIRS:
        item = {"pair": p["pair"], "a": {}, "b": {}}
        for side in ("a", "b"):
            s = p[side]
            item[side] = {
                "id": s["id"],
                "grc": s["grc"],
                "zh": s["zh"],
                "la": LATIN_HELD_OUT[s["id"]]["la"],
                "cont": {"grc": s["cont"]["grc"], "zh": s["cont"]["zh"], "la": LATIN_HELD_OUT[s["id"]]["cont"]},
            }
        pairs.append(item)
    pairs.extend(EXTRA_12_SWAP_PAIRS)
    return pairs


def build_strictly_disjoint_anchors(all_pairs: list[dict[str, Any]]) -> list[dict[str, str]]:
    """Exclude EVERY concept (and close synonym) appearing in any of the 24 held-out test pairs."""
    base_anchors = build_latin_anchors()
    ban = {
        "friend", "anger", "fear", "sleep", "hunger", "wisdom", "courage", "shame",
        "ally", "foe", "valor", "terror", "prudence", "folly", "slumber", "vigil",
        "famine", "wealth", "health", "disease", "day", "darkness", "youth", "oldage",
        "honey", "gall", "victory", "flight", "tempest", "calm", "liberty", "bondage",
    }
    for p in all_pairs:
        ban.add(p["a"]["id"])
        ban.add(p["b"]["id"])
    return [a for a in base_anchors if a["id"] not in ban]


def extract_base_all(lang: str, anchors: list[dict[str, str]], all_pairs: list[dict[str, Any]]) -> dict[str, Any]:
    """Single model load per civilization: extracts 48-concept isolated RSA vectors (50% depth)
    AND Plato's Key anchor/test keys (35% depth)."""
    dev = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    mpath, sub = BASE_MODELS[lang]
    kw = {"subfolder": sub} if sub else {}
    tok = AutoTokenizer.from_pretrained(mpath, **kw)
    model = AutoModelForCausalLM.from_pretrained(mpath, dtype=torch.float32, **kw).to(dev)
    model.eval()
    n_layers = model.config.num_hidden_layers
    l35 = max(1, round(n_layers * 0.35))
    l50 = max(1, round(n_layers * 0.50))
    l75 = max(1, round(n_layers * 0.75))
    hdr = HEADERS[lang]
    hdr_ids = tok.encode(hdr, add_special_tokens=False)

    # 1. 48-concept isolated single-word vectors (for pure-base Exp #12 RSA)
    iso50, iso75 = [], []
    with torch.no_grad():
        for c in CONCEPTS_48:
            ids = tok.encode(hdr + ISOLATED_FRAMES[lang](c[lang]), add_special_tokens=False)
            hs = model(input_ids=torch.tensor([ids], dtype=torch.long, device=dev), output_hidden_states=True).hidden_states
            iso50.append(hs[l50][0, len(hdr_ids) :].mean(dim=0).float().cpu().numpy())
            iso75.append(hs[l75][0, len(hdr_ids) :].mean(dim=0).float().cpu().numpy())

        # 2. Plato's Key subject-final hidden states at 35% depth
        def get_key35(word: str) -> np.ndarray:
            ids = tok.encode(hdr + KEY_FRAMES_ALL[lang](word), add_special_tokens=False)
            hs = model(input_ids=torch.tensor([ids], dtype=torch.long, device=dev), output_hidden_states=True).hidden_states
            return hs[l35][0, -1].float().cpu().numpy()

        train_Z = np.stack([get_key35(a[lang]) for a in anchors], axis=0)
        test_keys = {}
        for pair in all_pairs:
            for side in ("a", "b"):
                item = pair[side]
                test_keys[item["id"]] = get_key35(item[lang])

    del model
    if dev == "mps":
        torch.mps.empty_cache()
    return {
        "layers": {"35%": l35, "50%": l50, "75%": l75},
        "iso50": np.stack(iso50, axis=0),
        "iso75": np.stack(iso75, axis=0),
        "train_Z": train_Z,
        "test_keys": test_keys,
    }


def eval_base_recipient(
    rec_lang: str,
    l35: int,
    all_pairs: list[dict[str, Any]],
    conditions: list[tuple[str, dict[str, np.ndarray | None]]],
) -> dict[str, Any]:
    dev = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    mpath, sub = BASE_MODELS[rec_lang]
    kw = {"subfolder": sub} if sub else {}
    tok = AutoTokenizer.from_pretrained(mpath, **kw)
    model = AutoModelForCausalLM.from_pretrained(mpath, dtype=torch.float32, **kw).to(dev)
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
            handle = model.model.layers[l35 - 1].register_forward_hook(hook)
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
        for pair in all_pairs:
            for s_side, t_side in (("a", "b"), ("b", "a")):
                src, tgt = pair[s_side], pair[t_side]
                sw = src[rec_lang]
                scont = src["cont"][rec_lang]
                tcont = tgt["cont"][rec_lang]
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
        print(f"  [BASE {rec_lang.upper():3s}] {label:22s} | Flip={flip*100:5.1f}% | Mean Margin={mean_m:+.3f} nats", flush=True)

    del model
    if dev == "mps":
        torch.mps.empty_cache()
    return out


def paired_boot(a_vals: list[float], b_vals: list[float], n_boot: int = 5000, seed: int = 42) -> dict[str, Any]:
    d = np.array(a_vals, dtype=np.float64) - np.array(b_vals, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    means = d[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    p_one = float((np.sum(means <= 0) + 1) / (n_boot + 1)) if d.mean() >= 0 else float((np.sum(means >= 0) + 1) / (n_boot + 1))
    return {"diff": round(float(d.mean()), 4), "ci": [round(float(lo), 4), round(float(hi), 4)], "p_one": round(p_one, 5)}


def run() -> None:
    t0 = time.time()
    all_pairs = get_all_24_pairs()
    anchors = build_strictly_disjoint_anchors(all_pairs)
    print(f"PURE BASE CHECKPOINTS (zero SFT/GRPO) | Disjoint anchors={len(anchors)} | Held-out swaps={len(all_pairs)*2}/recipient (288 direct total)", flush=True)

    keys = {}
    for lang in ("grc", "zh", "la"):
        print(f"Extracting PURE BASE representations for {lang} ({BASE_MODELS[lang]}) ...", flush=True)
        keys[lang] = extract_base_all(lang, anchors, all_pairs)

    # Part A: Pure-base 48-concept isolated single-word RSA
    print("\n================ PURE BASE 48-CONCEPT ISOLATED SINGLE-WORD RSA ================", flush=True)
    rsa_base = {}
    for a, b in (("grc", "zh"), ("grc", "la"), ("zh", "la")):
        m50 = mantel(rsm(keys[a]["iso50"]), rsm(keys[b]["iso50"]), n_perm=10000)
        p75 = procrustes_loo(keys[a]["iso75"], keys[b]["iso75"], k_pca=16)
        rsa_base[f"{a}__{b}"] = {"depth50": m50, "depth75_loo": p75}
        print(
            f"  BASE {a.upper()} <-> {b.upper()} | Depth 50% r={m50['pearson']:+.3f} rho={m50['spearman']:+.3f} p={m50['p']:.5f} | "
            f"Depth 75% LOO Top1={p75['top1']*100:4.1f}% Top5={p75['top5']*100:5.1f}%",
            flush=True,
        )

    # Part B: Pure-base expanded Plato's Key (48 held-out swaps per recipient, 5 random seeds!)
    print("\n================ PURE BASE EXPANDED PLATO'S KEY (n=48/recipient, 5 rand seeds) ================", flush=True)
    m_zh_grc = fit_platos_key(keys["zh"]["train_Z"], keys["grc"]["train_Z"])
    m_la_grc = fit_platos_key(keys["la"]["train_Z"], keys["grc"]["train_Z"])
    m_la_zh = fit_platos_key(keys["la"]["train_Z"], keys["zh"]["train_Z"])
    m_grc_zh = fit_platos_key(keys["grc"]["train_Z"], keys["zh"]["train_Z"])
    m_grc_la = fit_platos_key(keys["grc"]["train_Z"], keys["la"]["train_Z"])
    m_zh_la = fit_platos_key(keys["zh"]["train_Z"], keys["la"]["train_Z"])

    none_d = {tid: None for tid in keys["la"]["test_keys"]}

    def build_rand_conds(base_map, donor_keys, prefix: str):
        conds = []
        for s_idx in range(5):
            rm = make_random_key_map(base_map, seed=5000 + s_idx * 17)
            conds.append((f"{prefix}_rand{s_idx}", {t: apply_platos_key(v, rm) for t, v in donor_keys.items()}))
        return conds

    res_la = eval_base_recipient("la", keys["la"]["layers"]["35%"], all_pairs, [
        ("no_swap_baseline", none_d),
        ("self_swap_ceiling", keys["la"]["test_keys"]),
        ("donor_grc_to_la", {t: apply_platos_key(v, m_grc_la) for t, v in keys["grc"]["test_keys"].items()}),
        ("donor_zh_to_la", {t: apply_platos_key(v, m_zh_la) for t, v in keys["zh"]["test_keys"].items()}),
        ("chained_zh_grc_la", {t: apply_platos_key(apply_platos_key(v, m_zh_grc), m_grc_la) for t, v in keys["zh"]["test_keys"].items()}),
        ("mean_erasure_ctrl", {t: m_grc_la["mu_B"] for t in keys["la"]["test_keys"]}),
    ] + build_rand_conds(m_grc_la, keys["grc"]["test_keys"], "la"))

    res_grc = eval_base_recipient("grc", keys["grc"]["layers"]["35%"], all_pairs, [
        ("no_swap_baseline", none_d),
        ("self_swap_ceiling", keys["grc"]["test_keys"]),
        ("donor_la_to_grc", {t: apply_platos_key(v, m_la_grc) for t, v in keys["la"]["test_keys"].items()}),
        ("donor_zh_to_grc", {t: apply_platos_key(v, m_zh_grc) for t, v in keys["zh"]["test_keys"].items()}),
        ("chained_la_zh_grc", {t: apply_platos_key(apply_platos_key(v, m_la_zh), m_zh_grc) for t, v in keys["la"]["test_keys"].items()}),
        ("mean_erasure_ctrl", {t: m_la_grc["mu_B"] for t in keys["grc"]["test_keys"]}),
    ] + build_rand_conds(m_la_grc, keys["la"]["test_keys"], "grc"))

    res_zh = eval_base_recipient("zh", keys["zh"]["layers"]["35%"], all_pairs, [
        ("no_swap_baseline", none_d),
        ("self_swap_ceiling", keys["zh"]["test_keys"]),
        ("donor_la_to_zh", {t: apply_platos_key(v, m_la_zh) for t, v in keys["la"]["test_keys"].items()}),
        ("donor_grc_to_zh", {t: apply_platos_key(v, m_grc_zh) for t, v in keys["grc"]["test_keys"].items()}),
        ("chained_grc_la_zh", {t: apply_platos_key(apply_platos_key(v, m_grc_la), m_la_zh) for t, v in keys["grc"]["test_keys"].items()}),
        ("mean_erasure_ctrl", {t: m_la_zh["mu_B"] for t in keys["zh"]["test_keys"]}),
    ] + build_rand_conds(m_la_zh, keys["la"]["test_keys"], "zh"))

    # Compute exact 5-seed mean random-rotation per item + paired bootstrap CIs
    def rand5_means(rd: dict[str, Any], prefix: str) -> list[float]:
        mat = np.array([[r["margin"] for r in rd[f"{prefix}_rand{i}"]["rows"]] for i in range(5)], dtype=np.float64)
        return mat.mean(axis=0).tolist()

    stats: dict[str, Any] = {}
    all_d, all_mu, all_r5 = [], [], []
    all_chain, all_dir_for_chain = [], []

    print("\n--- Paired 5,000-Replicate Bootstrap 95% CIs (PURE BASE, n=48/arm, 5-seed random ctrl) ---", flush=True)
    for rname, rd, arms, chain_pair in [
        ("la", res_la, ["donor_grc_to_la", "donor_zh_to_la"], ("chained_zh_grc_la", "donor_zh_to_la")),
        ("grc", res_grc, ["donor_la_to_grc", "donor_zh_to_grc"], ("chained_la_zh_grc", "donor_la_to_grc")),
        ("zh", res_zh, ["donor_la_to_zh", "donor_grc_to_zh"], ("chained_grc_la_zh", "donor_grc_to_zh")),
    ]:
        r5 = rand5_means(rd, rname)
        mu_vals = [r["margin"] for r in rd["mean_erasure_ctrl"]["rows"]]
        rd["rand5_mean_margin"] = round(float(np.mean(r5)), 4)
        stats[rname] = {}
        for a in arms:
            av = [r["margin"] for r in rd[a]["rows"]]
            all_d.extend(av)
            all_mu.extend(mu_vals)
            all_r5.extend(r5)
            s_mu = paired_boot(av, mu_vals)
            s_r5 = paired_boot(av, r5)
            stats[rname][a] = {"vs_mu": s_mu, "vs_rand5": s_r5}
            print(f"  {rname:3s} | {a:16s} vs mu_B={s_mu['diff']:+.3f} {s_mu['ci']} p={s_mu['p_one']:.4f} | vs rand5={s_r5['diff']:+.3f} {s_r5['ci']} p={s_r5['p_one']:.4f}", flush=True)
        # Chained minus direct equivalence CI
        c_arm, d_arm = chain_pair
        cv = [r["margin"] for r in rd[c_arm]["rows"]]
        dv = [r["margin"] for r in rd[d_arm]["rows"]]
        all_chain.extend(cv)
        all_dir_for_chain.extend(dv)
        s_cd = paired_boot(cv, dv)
        stats[rname]["chained_minus_direct"] = s_cd
        print(f"  {rname:3s} | {c_arm} - {d_arm} = {s_cd['diff']:+.4f} {s_cd['ci']} (equivalence to 0)", flush=True)

    pooled_mu = paired_boot(all_d, all_mu)
    pooled_r5 = paired_boot(all_d, all_r5)
    pooled_cd = paired_boot(all_chain, all_dir_for_chain)
    print(f"\nPOOLED PURE-BASE (n={len(all_d)} direct swaps) vs mu_B   : {pooled_mu['diff']:+.3f} {pooled_mu['ci']} p={pooled_mu['p_one']:.5f}", flush=True)
    print(f"POOLED PURE-BASE (n={len(all_d)} direct swaps) vs rand5  : {pooled_r5['diff']:+.3f} {pooled_r5['ci']} p={pooled_r5['p_one']:.5f}", flush=True)
    print(f"POOLED PURE-BASE (n={len(all_chain)} chains) chained - direct : {pooled_cd['diff']:+.4f} {pooled_cd['ci']}", flush=True)

    out_dir = Path("sessions/exp13_platos_key")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "platos_key_base_288_report.json"
    # Keep summary compact (drop individual rand0..4 rows after recording rand5_mean_margin)
    def slim(rd: dict[str, Any]) -> dict[str, Any]:
        return {k: (v if not isinstance(v, dict) or "_rand" not in k else {"mean_margin": v["mean_margin"], "flip_rate": v["flip_rate"]}) for k, v in rd.items()}

    out_file.write_text(json.dumps({
        "experiment": "Pure Pretrained Base Replication (Zero SFT / Zero GRPO, n=48 swaps/recipient = 288 direct swaps, 5 random seeds)",
        "models": BASE_MODELS,
        "n_train_anchors": len(anchors),
        "n_test_swaps_per_recipient": len(all_pairs) * 2,
        "n_pooled_direct_swaps": len(all_d),
        "pure_base_48concept_isolated_rsa": rsa_base,
        "recipient_la": slim(res_la),
        "recipient_grc": slim(res_grc),
        "recipient_zh": slim(res_zh),
        "paired_bootstrap_stats": stats,
        "pooled_vs_mu": pooled_mu,
        "pooled_vs_rand5": pooled_r5,
        "pooled_chained_minus_direct": pooled_cd,
        "elapsed_sec": round(time.time() - t0, 2),
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved -> {out_file} ({time.time() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    run()
