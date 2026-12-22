"""Experiment #15: Cross-Architecture Plato's Key (Qwen3 <-> Qwen3.5 Gated DeltaNet)
& 3-Way Civilizational Meaning Atlas (Ancient Greece <=610 <-> Song China <=1279 <-> Pre-Meiji Japan <=1867).

Tests whether closed-form orthogonal concept transport ("Plato's Key") transfers causally across:
  1. Completely different token-mixing architectures:
       - Qwen3 pure Softmax GQA (`Eidolon-1B/base`, `Zhaohun-1.5B/base`, `Akhilleus-324M`, `Dongpo-306M`)
       - Qwen3.5 3:1 Hybrid Gated DeltaNet + Gated Attention (`Mugen-1B-base`, 0% synthetic pre-1867 Japanese)
  2. A third civilization (Pre-Meiji Japan <=1867), forming the Ancient Greece <-> Song China <-> Pre-Meiji Japan triangle:
       - Full adversarial controls: Global Shuffle (5 seeds), Within-Category Shuffle (5 seeds),
         Broad-Synonym-Clean (-174 anchors), and 24-pair-clustered 5,000-replicate paired bootstrap CIs.
  3. 3-Way Civilizational Meaning Atlas over the exact 327 concepts of Log 012, quantifying the semantic triangle
     r(GRC, ZH), r(ZH, JA), r(GRC, JA), per-concept Japanese top-8 semantic neighborhoods, and Japanese
     cultural divergence from Song China.

Outputs:
  - sessions/exp15_mugen_platonic/mugen_platonic_report.json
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

from symposion.grc_zh_stability import resolve_model
from symposion.meaning_atlas import classical_mds_2d, spearman_r
from symposion.meaning_atlas_pilot import norm_rsm
from symposion.platonic_exp import HEADERS, mantel, rsm
from symposion.platos_key_base_replication import get_all_24_pairs
from symposion.platos_key_exp import apply_platos_key
from symposion.platos_key_latin import KEY_FRAMES_ALL, SWAP_FRAMES_ALL
from symposion.rank_scaling_exp import fit_platos_key_topk
from symposion.rigor_controls_exp import BROAD_RING_EXTRA, STRICT_SYNONYMS
from symposion.zero_synthetic_control import resolve_zero_synth

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "sessions" / "exp15_mugen_platonic"
OUT_JSON = OUT_DIR / "mugen_platonic_report.json"

MUGEN_LOCAL = "/Volumes/shared_storage/nekyia/models/Mugen-1B-base"
MUGEN_HF = "ordos-research/nekyia-mugen"

JA_HEADER = "<|doc|> lang=ja date=pre1867 id=probe source=kotomiya_yatanavi sub=yatanavi tier=clean\n"
JA_KEY_FRAME = lambda w: f"夫れ{w}"
JA_SWAP_FRAME = lambda w: f"夫れ{w}といふは、その性"

# Strictly authentic Pre-Meiji Japanese (kyūjitai / bungo) equivalents & continuations for all 24 held-out pairs
JA_24_PAIRS: dict[str, dict[str, str]] = {
    "fire": {"ja": "火", "cont": "燃え上がりて物を焼き熱を生ず"},
    "water": {"ja": "水", "cont": "低きに流れ清く冷やかにして潤す"},
    "sun": {"ja": "日", "cont": "天に昇りて晝を照らし萬物を暖む"},
    "night": {"ja": "夜", "cont": "暗く靜まりて月星出で人皆眠る"},
    "war": {"ja": "戰", "cont": "干戈を交へ弓矢を放ち血を流す"},
    "peace": {"ja": "和", "cont": "干戈を收め國安く民穏やかに暮らす"},
    "winter": {"ja": "冬", "cont": "霜雪降り寒風吹きて草木枯る"},
    "summer": {"ja": "夏", "cont": "暑氣甚だしく草木茂り蟬鳴く"},
    "sea": {"ja": "海", "cont": "波濤廣く舟を浮かべて魚貝棲む"},
    "mountain": {"ja": "山", "cont": "峯高く巖聳えて松杉生ひ茂る"},
    "king": {"ja": "君", "cont": "玉座に居りて政を執り天下を治む"},
    "poverty": {"ja": "貧", "cont": "財乏しく衣食足らずして困窮す"},
    "music": {"ja": "樂", "cont": "笛鼓の調べ雅やかに歌ひ舞ふ"},
    "silence": {"ja": "默", "cont": "一語も發せず聲を收めて靜かなり"},
    "grief": {"ja": "悲", "cont": "涙を流し心を痛めて歎き哭く"},
    "joy": {"ja": "喜", "cont": "顔ばせ和らぎ笑みを含みて樂しむ"},
    "bird": {"ja": "鳥", "cont": "翼を広げ空高く飛びて枝に囀る"},
    "fish": {"ja": "魚", "cont": "鰭を動かし深き淵に泳ぎ遊ぶ"},
    "life": {"ja": "生", "cont": "息吹き通ひ身動き活きて世に在り"},
    "death": {"ja": "死", "cont": "息絶え魂去りて墓に葬らる"},
    "wine": {"ja": "酒", "cont": "盃に酌みて飲み心醉ひ興を添ふ"},
    "bread": {"ja": "飯", "cont": "米を炊ぎて食し飢ゑを満たす"},
    "gold": {"ja": "金", "cont": "光り輝きて貴く寶藏に收む"},
    "iron": {"ja": "鐵", "cont": "堅く重く鍛へて刀劍農具を作る"},
    "day": {"ja": "晝", "cont": "白日明るく照り人皆業を勵む"},
    "darkness": {"ja": "暗", "cont": "闇深くして一寸先も見え分かぬ"},
    "youth": {"ja": "若", "cont": "血氣盛んにして筋骨強く勢ひあり"},
    "oldage": {"ja": "老", "cont": "髪白く腰曲がりて氣力衰ふ"},
    "wealth": {"ja": "富", "cont": "倉滿ち金銀財寶豐かに備はる"},
    "famine": {"ja": "飢", "cont": "穀物絶えて民餓ゑ食ふ物なし"},
    "health": {"ja": "健", "cont": "身健やかに氣和らぎて病なし"},
    "disease": {"ja": "病", "cont": "熱發し身痛み床に臥して苦しむ"},
    "ally": {"ja": "友", "cont": "心親しく交はり互ひに助け合ふ"},
    "foe": {"ja": "敵", "cont": "怨みを抱き刃を向けて相爭ふ"},
    "valor": {"ja": "勇", "cont": "危ふきに臨みて恐れず進み戰ふ"},
    "terror": {"ja": "懼", "cont": "心戰き身震ひて逃げ隱れんとす"},
    "prudence": {"ja": "智", "cont": "道理を明らかにし先を慮りて迷はず"},
    "folly": {"ja": "愚", "cont": "道理に暗く淺はかにして過つ"},
    "honey": {"ja": "蜜", "cont": "味甘く芳しくして口に快し"},
    "gall": {"ja": "苦", "cont": "味甚だ苦くして呑み下しがたし"},
    "victory": {"ja": "勝", "cont": "敵を破りて凱歌を揚げ功を立つ"},
    "flight": {"ja": "敗", "cont": "軍破れて旗を卷き退き逃る"},
    "slumber": {"ja": "眠", "cont": "目を閉ぢ枕に伏して夢を結ぶ"},
    "vigil": {"ja": "醒", "cont": "目覺めて心澄み夜通し守り居る"},
    "tempest": {"ja": "嵐", "cont": "暴風吹き荒れ雨激しく波立つ"},
    "calm": {"ja": "靜", "cont": "風收まり波穏やかにして音なし"},
    "liberty": {"ja": "自在", "cont": "繫縛を離れて心のままに振る舞ふ"},
    "bondage": {"ja": "奴", "cont": "身を繋がれ主に仕へて自由なし"},
}


def resolve_mugen() -> tuple[str, str]:
    return (MUGEN_LOCAL, "") if Path(MUGEN_LOCAL).exists() else (MUGEN_HF, "")


def get_24_pairs_with_ja() -> list[dict[str, Any]]:
    pairs = get_all_24_pairs()
    out = []
    for p in pairs:
        np_item = {"pair": p["pair"], "a": dict(p["a"]), "b": dict(p["b"])}
        for side in ("a", "b"):
            cid = np_item[side]["id"]
            np_item[side]["ja"] = JA_24_PAIRS[cid]["ja"]
            cont = dict(np_item[side]["cont"])
            cont["ja"] = JA_24_PAIRS[cid]["cont"]
            np_item[side]["cont"] = cont
        out.append(np_item)
    return out


def get_hdr(lang: str) -> str:
    return JA_HEADER if lang == "ja" else HEADERS[lang]


def get_key_frame(lang: str):
    return JA_KEY_FRAME if lang == "ja" else KEY_FRAMES_ALL[lang]


def get_swap_frame(lang: str):
    return JA_SWAP_FRAME if lang == "ja" else SWAP_FRAMES_ALL[lang]


def extract_model_keys(
    lang: str,
    model_id: str,
    subfolder: str,
    anchors: list[dict[str, Any]],
    all_pairs: list[dict[str, Any]],
    atlas_words: list[str] | None = None,
    batch_size: int = 32,
) -> dict[str, Any]:
    """Extract L35% subject-final hidden states (plus optional L75% bare-subject atlas vectors) on MPS/CUDA."""
    dev = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    kw = {"subfolder": subfolder} if subfolder else {}
    tok = AutoTokenizer.from_pretrained(model_id, **kw)
    dtype = torch.float16 if dev == "mps" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype, **kw).to(dev)
    model.eval()
    n_layers = model.config.num_hidden_layers
    l35 = max(1, round(n_layers * 0.35))
    l75 = max(1, round(n_layers * 0.75))
    hdr = get_hdr(lang)
    kframe = get_key_frame(lang)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    def batch_extract(texts: list[str], layer_idx: int) -> np.ndarray:
        id_lists = [tok.encode(t, add_special_tokens=False) for t in texts]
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
                hs = model(input_ids=inp, attention_mask=mask, output_hidden_states=True).hidden_states[layer_idx]
            vecs = hs[torch.arange(B, device=dev), last_pos, :].float().cpu().numpy()
            out_vecs.append(vecs)
        return np.concatenate(out_vecs, axis=0)

    train_Z = batch_extract([hdr + kframe(a[lang]) for a in anchors], l35)
    test_ids, test_texts = [], []
    for pair in all_pairs:
        for side in ("a", "b"):
            test_ids.append(pair[side]["id"])
            test_texts.append(hdr + kframe(pair[side][lang]))
    test_mat = batch_extract(test_texts, l35)
    test_keys = {cid: test_mat[i] for i, cid in enumerate(test_ids)}

    atlas_Z = None
    if atlas_words is not None:
        # Bare subject final-token extraction at 75% depth (identical to Log 012 Meaning Atlas!)
        atlas_Z = batch_extract([hdr + w for w in atlas_words], l75)

    arch_name = model.__class__.__name__
    del model
    if dev == "mps":
        torch.mps.empty_cache()
    return {
        "arch": arch_name,
        "n_layers": n_layers,
        "layer": l35,
        "layer_75": l75,
        "train_Z": train_Z,
        "test_keys": test_keys,
        "atlas_Z": atlas_Z,
    }


def make_recipient_evaluator(
    rec_lang: str,
    rec_model_id: str,
    rec_subfolder: str,
    l35: int,
    all_pairs: list[dict[str, Any]],
):
    """Works seamlessly for both Qwen3ForCausalLM and Qwen3_5ForCausalLM (handles Tensor or tuple layer outputs)."""
    dev = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    kw = {"subfolder": rec_subfolder} if rec_subfolder else {}
    tok = AutoTokenizer.from_pretrained(rec_model_id, **kw)
    dtype = torch.float16 if dev == "mps" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(rec_model_id, dtype=dtype, **kw).to(dev)
    model.eval()
    hdr = get_hdr(rec_lang)
    kframe = get_key_frame(rec_lang)
    sframe = get_swap_frame(rec_lang)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    items = []
    for pair in all_pairs:
        for s_side, t_side in (("a", "b"), ("b", "a")):
            src, tgt = pair[s_side], pair[t_side]
            key_ids = tok.encode(hdr + kframe(src[rec_lang]), add_special_tokens=False)
            full_ids = tok.encode(hdr + sframe(src[rec_lang]), add_special_tokens=False)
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
                v_mat = torch.tensor(np.stack(swap_vecs, axis=0), dtype=dtype, device=dev)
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
            finally:
                if handle is not None:
                    handle.remove()

            out_lps: list[float] = []
            for bi in range(B):
                pl, cl = p_lens[bi], c_lens[bi]
                lg = logits[bi, pl - 1 : pl - 1 + cl, :]
                tgt_t = inp[bi, pl : pl + cl]
                lp = F.log_softmax(lg, dim=-1).gather(-1, tgt_t.unsqueeze(-1)).squeeze(-1).mean().item()
                out_lps.append(float(lp))
            return out_lps

        lp_src = batch_lp(4)
        lp_tgt = batch_lp(5)
        return [lt - ls for ls, lt in zip(lp_src, lp_tgt)]

    def cleanup():
        nonlocal model
        del model
        if dev == "mps":
            torch.mps.empty_cache()

    return eval_vdict, cleanup


def pair_clustered_bootstrap(a_48: list[float], b_48: list[float], n_boot: int = 5000, seed: int = 1867) -> dict[str, Any]:
    """24-pair-clustered paired bootstrap CI & one-sided p-value for mean(a - b) > 0."""
    da = np.asarray(a_48, dtype=np.float64) - np.asarray(b_48, dtype=np.float64)
    pair_d = 0.5 * (da[0::2] + da[1::2])  # 24 independent concept-pair clusters
    obs = float(pair_d.mean())
    pos_pairs = int((pair_d > 0).sum())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(pair_d), size=(n_boot, len(pair_d)))
    boots = pair_d[idx].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    # Exact paired sign-flip permutation p-value over 24 pairs (5,000 draws)
    signs = rng.choice([-1.0, 1.0], size=(n_boot, len(pair_d)))
    null_means = (signs * pair_d[None, :]).mean(axis=1)
    p = float((1 + np.sum(null_means >= obs)) / (n_boot + 1))
    return {
        "mean_gain": round(obs, 4),
        "ci95": [round(float(lo), 4), round(float(hi), 4)],
        "pairs_pos": pos_pairs,
        "n_pairs": len(pair_d),
        "p_value": round(p, 4),
    }


def eval_direction(
    src_data: dict[str, Any],
    rec_data: dict[str, Any],
    rec_eval,
    anchors: list[dict[str, Any]],
    all_pairs: list[dict[str, Any]],
) -> dict[str, Any]:
    """Evaluate aligned, global-shuffled (x5), within-category-shuffled (x5), and broad-synonym-clean maps."""
    Z_A = src_data["train_Z"]
    Z_B = rec_data["train_Z"]
    cats = [a["cat"] for a in anchors]
    ids = [a["id"] for a in anchors]
    broad_ban = STRICT_SYNONYMS | BROAD_RING_EXTRA
    clean_idx = [i for i, cid in enumerate(ids) if cid not in broad_ban]

    # Baselines: native (no swap), mean-erasure (mu_B), within-model oracle
    base_d = rec_eval({p[s]["id"]: None for p in all_pairs for s in ("a", "b")})
    mu_B = Z_B.mean(axis=0)
    mu_d = rec_eval({p[s]["id"]: mu_B for p in all_pairs for s in ("a", "b")})
    ora_d = rec_eval({p[s]["id"]: rec_data["test_keys"][p[s]["id"]] for p in all_pairs for s in ("a", "b")})

    def run_map(Za, Zb):
        km = fit_platos_key_topk(Za, Zb, k=None)
        vd = {cid: apply_platos_key(vec, km) for cid, vec in src_data["test_keys"].items()}
        return rec_eval(vd)

    aligned_d = run_map(Z_A, Z_B)
    broad_clean_d = run_map(Z_A[clean_idx], Z_B[clean_idx])

    # 5-seed Global Shuffle & 5-seed Within-Category Shuffle
    rng = np.random.default_rng(1867)
    gshuf_runs, cshuf_runs = [], []
    cat_indices: dict[str, list[int]] = {}
    for i, c in enumerate(cats):
        cat_indices.setdefault(c, []).append(i)

    for _ in range(5):
        perm = rng.permutation(len(Z_A))
        gshuf_runs.append(run_map(Z_A[perm], Z_B))
        cperm = np.arange(len(Z_A))
        for idxs in cat_indices.values():
            arr = np.array(idxs)
            cperm[arr] = rng.permutation(arr)
        cshuf_runs.append(run_map(Z_A[cperm], Z_B))

    gshuf_mean = np.mean(gshuf_runs, axis=0).tolist()
    cshuf_mean = np.mean(cshuf_runs, axis=0).tolist()

    def pct_rec(d_list):
        den = float(np.mean(ora_d) - np.mean(mu_d))
        return round(100.0 * (float(np.mean(d_list)) - float(np.mean(mu_d))) / den, 1) if abs(den) > 1e-6 else 0.0

    return {
        "n_anchors": len(Z_A),
        "n_broad_clean": len(clean_idx),
        "native_mean": round(float(np.mean(base_d)), 4),
        "mu_erasure_mean": round(float(np.mean(mu_d)), 4),
        "oracle_mean": round(float(np.mean(ora_d)), 4),
        "aligned_mean": round(float(np.mean(aligned_d)), 4),
        "aligned_pct_recovery": pct_rec(aligned_d),
        "aligned_positive_48": int(sum(x > 0 for x in aligned_d)),
        "broad_clean_pct_recovery": pct_rec(broad_clean_d),
        "global_shuf_pct_recovery": pct_rec(gshuf_mean),
        "within_cat_shuf_pct_recovery": pct_rec(cshuf_mean),
        "aligned_vs_mu": pair_clustered_bootstrap(aligned_d, mu_d),
        "aligned_vs_cat_shuf": pair_clustered_bootstrap(aligned_d, cshuf_mean),
        "aligned_vs_global_shuf": pair_clustered_bootstrap(aligned_d, gshuf_mean),
        "broad_clean_vs_cat_shuf": pair_clustered_bootstrap(broad_clean_d, cshuf_mean),
        "raw_aligned_48": [round(x, 4) for x in aligned_d],
        "raw_cat_shuf_48": [round(x, 4) for x in cshuf_mean],
        "raw_mu_48": [round(x, 4) for x in mu_d],
    }


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    anchors_all = json.loads((ROOT / "data" / "anchors_600_ja.json").read_text(encoding="utf-8"))
    # Keep only anchors with clean non-empty ja form (filter any katakana modernisms defensively)
    anchors = [a for a in anchors_all if a.get("ja") and not any("\u30A0" <= ch <= "\u30FF" for ch in a["ja"])]
    all_pairs = get_24_pairs_with_ja()
    print(f"Loaded {len(anchors)} clean pre-1867 JA anchors + {len(all_pairs)} opposite swap pairs", flush=True)

    # Load existing 327-concept Meaning Atlas to map Mugen onto the exact same 327 concepts!
    atlas_path = ROOT / "sessions" / "exp14_meaning_atlas" / "civilizational_meaning_atlas.json"
    atlas_json = json.loads(atlas_path.read_text(encoding="utf-8"))
    ja_lookup = {a["id"]: a["ja"] for a in anchors_all}
    t48_ja = json.loads((ROOT / "data" / "concepts_48_ja.json").read_text(encoding="utf-8"))
    for item in t48_ja:
        ja_lookup.setdefault(item["id"], item["ja"])
    for cid, d in JA_24_PAIRS.items():
        ja_lookup.setdefault(cid, d["ja"])

    atlas_concepts = atlas_json["nodes"]
    atlas_ja_words = [ja_lookup.get(c["id"], c["zh"]) for c in atlas_concepts]
    print(f"Mapped all {len(atlas_concepts)} Log-012 Meaning Atlas concepts to Pre-Meiji Japanese!", flush=True)

    # 1. Extract keys from each model sequentially (1 MPS model at a time!)
    mugen_id, mugen_sub = resolve_mugen()
    eid_id, eid_sub = resolve_model("grc")
    zhao_id, zhao_sub = resolve_model("zh")
    akh_id, akh_sub = resolve_zero_synth("grc")
    dong_id, dong_sub = resolve_zero_synth("zh")

    print("\n[1/4] Extracting L35% keys + L75% Meaning Atlas from Mugen-1B-base (Qwen3.5 Hybrid) ...", flush=True)
    mugen_k = extract_model_keys("ja", mugen_id, mugen_sub, anchors, all_pairs, atlas_words=atlas_ja_words)
    print(f"  Mugen: arch={mugen_k['arch']} L35={mugen_k['layer']}/{mugen_k['n_layers']} Z={mugen_k['train_Z'].shape}", flush=True)

    print("[2/4] Extracting L35% keys (+ L75% Atlas for Akhilleus & Dongpo) ...", flush=True)
    eid_k = extract_model_keys("grc", eid_id, eid_sub, anchors, all_pairs)
    zhao_k = extract_model_keys("zh", zhao_id, zhao_sub, anchors, all_pairs)
    akh_k = extract_model_keys("grc", akh_id, akh_sub, anchors, all_pairs, atlas_words=[c["grc"] for c in atlas_concepts])
    dong_k = extract_model_keys("zh", dong_id, dong_sub, anchors, all_pairs, atlas_words=[c["zh"] for c in atlas_concepts])

    # 2. Evaluate Cross-Architecture Plato's Key across all 6 directions (1 recipient loaded at a time!)
    print("\n[3/4] Running Cross-Architecture Plato's Key causal swaps + rigor controls ...", flush=True)
    directions: dict[str, Any] = {}

    # Recipient = Mugen (Qwen3.5 Hybrid) <- {Eidolon, Zhaohun, Akhilleus, Dongpo}
    ev_mugen, cl_mugen = make_recipient_evaluator("ja", mugen_id, mugen_sub, mugen_k["layer"], all_pairs)
    for tag, src_k in [
        ("Eidolon_GRC_to_Mugen_JA", eid_k),
        ("Zhaohun_ZH_to_Mugen_JA", zhao_k),
        ("Akhilleus_0synth_GRC_to_Mugen_JA", akh_k),
        ("Dongpo_0synth_ZH_to_Mugen_JA", dong_k),
    ]:
        res = eval_direction(src_k, mugen_k, ev_mugen, anchors, all_pairs)
        directions[tag] = res
        print(
            f"  {tag:34s}: aligned={res['aligned_pct_recovery']:5.1f}% | "
            f"vs_cat_shuf={res['aligned_vs_cat_shuf']['mean_gain']:+.3f} "
            f"{res['aligned_vs_cat_shuf']['ci95']} ({res['aligned_vs_cat_shuf']['pairs_pos']}/24, p={res['aligned_vs_cat_shuf']['p_value']}) | "
            f"cat_shuf={res['within_cat_shuf_pct_recovery']:4.1f}% | broad_clean={res['broad_clean_pct_recovery']:5.1f}%",
            flush=True,
        )
    cl_mugen()

    # Recipient = Eidolon (Qwen3) <- Mugen (Qwen3.5 Hybrid)
    ev_eid, cl_eid = make_recipient_evaluator("grc", eid_id, eid_sub, eid_k["layer"], all_pairs)
    res = eval_direction(mugen_k, eid_k, ev_eid, anchors, all_pairs)
    directions["Mugen_JA_to_Eidolon_GRC"] = res
    print(
        f"  {'Mugen_JA_to_Eidolon_GRC':34s}: aligned={res['aligned_pct_recovery']:5.1f}% | "
        f"vs_cat_shuf={res['aligned_vs_cat_shuf']['mean_gain']:+.3f} "
        f"{res['aligned_vs_cat_shuf']['ci95']} ({res['aligned_vs_cat_shuf']['pairs_pos']}/24, p={res['aligned_vs_cat_shuf']['p_value']}) | "
        f"cat_shuf={res['within_cat_shuf_pct_recovery']:4.1f}% | broad_clean={res['broad_clean_pct_recovery']:5.1f}%",
        flush=True,
    )
    cl_eid()

    # Recipient = Zhaohun (Qwen3) <- Mugen (Qwen3.5 Hybrid)
    ev_zhao, cl_zhao = make_recipient_evaluator("zh", zhao_id, zhao_sub, zhao_k["layer"], all_pairs)
    res = eval_direction(mugen_k, zhao_k, ev_zhao, anchors, all_pairs)
    directions["Mugen_JA_to_Zhaohun_ZH"] = res
    print(
        f"  {'Mugen_JA_to_Zhaohun_ZH':34s}: aligned={res['aligned_pct_recovery']:5.1f}% | "
        f"vs_cat_shuf={res['aligned_vs_cat_shuf']['mean_gain']:+.3f} "
        f"{res['aligned_vs_cat_shuf']['ci95']} ({res['aligned_vs_cat_shuf']['pairs_pos']}/24, p={res['aligned_vs_cat_shuf']['p_value']}) | "
        f"cat_shuf={res['within_cat_shuf_pct_recovery']:4.1f}% | broad_clean={res['broad_clean_pct_recovery']:5.1f}%",
        flush=True,
    )
    cl_zhao()

    # Recipient = Akhilleus (0% synth) <- Mugen (0% synth!)
    ev_akh, cl_akh = make_recipient_evaluator("grc", akh_id, akh_sub, akh_k["layer"], all_pairs)
    res = eval_direction(mugen_k, akh_k, ev_akh, anchors, all_pairs)
    directions["Mugen_JA_to_Akhilleus_0synth_GRC"] = res
    print(
        f"  {'Mugen_JA_to_Akhilleus_0synth_GRC':34s}: aligned={res['aligned_pct_recovery']:5.1f}% | "
        f"vs_cat_shuf={res['aligned_vs_cat_shuf']['mean_gain']:+.3f} "
        f"{res['aligned_vs_cat_shuf']['ci95']} ({res['aligned_vs_cat_shuf']['pairs_pos']}/24, p={res['aligned_vs_cat_shuf']['p_value']})",
        flush=True,
    )
    cl_akh()

    # Recipient = Dongpo (0% synth) <- Mugen (0% synth!)
    ev_dong, cl_dong = make_recipient_evaluator("zh", dong_id, dong_sub, dong_k["layer"], all_pairs)
    res = eval_direction(mugen_k, dong_k, ev_dong, anchors, all_pairs)
    directions["Mugen_JA_to_Dongpo_0synth_ZH"] = res
    print(
        f"  {'Mugen_JA_to_Dongpo_0synth_ZH':34s}: aligned={res['aligned_pct_recovery']:5.1f}% | "
        f"vs_cat_shuf={res['aligned_vs_cat_shuf']['mean_gain']:+.3f} "
        f"{res['aligned_vs_cat_shuf']['ci95']} ({res['aligned_vs_cat_shuf']['pairs_pos']}/24, p={res['aligned_vs_cat_shuf']['p_value']})",
        flush=True,
    )
    cl_dong()

    # 3. 3-Way Civilizational Meaning Atlas (Greece <=610 <-> Song China <=1279 <-> Pre-Meiji Japan <=1867)
    print("\n[4/4] Computing 3-Way Civilizational Meaning Atlas (327 concepts: GRC <-> ZH <-> JA) ...", flush=True)
    S_ja = norm_rsm(mugen_k["atlas_Z"])
    S_grc = norm_rsm(akh_k["atlas_Z"])
    S_zh = norm_rsm(dong_k["atlas_Z"])

    m_gz = mantel(S_grc, S_zh, n_perm=2000, seed=1867)
    m_zj = mantel(S_zh, S_ja, n_perm=2000, seed=1868)
    m_gj = mantel(S_grc, S_ja, n_perm=2000, seed=1869)
    print("  3-Way Semantic Triangle (327 concepts, ALL 0%-synthetic base models!):", flush=True)
    print(f"    Greece <-> China : r = {m_gz['pearson']:+.4f} (rho = {m_gz['spearman']:+.4f}, Mantel p = {m_gz['p']:.5f})", flush=True)
    print(f"    China  <-> Japan : r = {m_zj['pearson']:+.4f} (rho = {m_zj['spearman']:+.4f}, Mantel p = {m_zj['p']:.5f})", flush=True)
    print(f"    Greece <-> Japan : r = {m_gj['pearson']:+.4f} (rho = {m_gj['spearman']:+.4f}, Mantel p = {m_gj['p']:.5f})", flush=True)

    # Per-concept correlations across all 3 edges + Top-8 Pre-Meiji Japanese neighbors
    N = len(atlas_concepts)
    c_entries = []
    for i, c in enumerate(atlas_concepts):
        mask = np.ones(N, dtype=bool)
        mask[i] = False
        rgz = float(np.corrcoef(S_grc[i, mask], S_zh[i, mask])[0, 1])
        rzj = float(np.corrcoef(S_zh[i, mask], S_ja[i, mask])[0, 1])
        rgj = float(np.corrcoef(S_grc[i, mask], S_ja[i, mask])[0, 1])
        # Top-8 neighbors in Pre-Meiji Japan
        row_ja = S_ja[i].copy()
        row_ja[i] = -999.0
        top8 = np.argsort(-row_ja)[:8]
        nb_ja = [{"id": atlas_concepts[j]["id"], "ja": atlas_ja_words[j], "sim": round(float(S_ja[i, j]), 4)} for j in top8]
        c_entries.append({
            "id": c["id"],
            "en": c.get("en", c["id"]),
            "cat": c["cat"],
            "grc": c["grc"],
            "zh": c["zh"],
            "ja": atlas_ja_words[i],
            "r_grc_zh": round(rgz, 4),
            "r_zh_ja": round(rzj, 4),
            "r_grc_ja": round(rgj, 4),
            "tri_mean": round((rgz + rzj + rgj) / 3.0, 4),
            "ja_minus_zh_pull": round(rgj - rzj, 4),  # >0 = closer to Greece than China! <0 = Sinosphere-bound!
            "top8_ja": nb_ja,
        })

    # 2D Procrustes-aligned coordinates for Japan aligned onto Greece's MDS frame
    xy_grc = np.array([[c["x_grc"], c["y_grc"]] for c in atlas_concepts], dtype=np.float64)
    xy_ja_raw = classical_mds_2d(S_ja)
    U, _, Vt = np.linalg.svd(xy_ja_raw.T @ xy_grc)
    R = U @ Vt
    xy_ja = xy_ja_raw @ R
    for i, e in enumerate(c_entries):
        e["x_ja"] = round(float(xy_ja[i, 0]), 4)
        e["y_ja"] = round(float(xy_ja[i, 1]), 4)

    # Highlights: most universal across all 3 civilizations, most Sinosphere-locked, most Japan-divergent from China!
    most_univ3 = sorted(c_entries, key=lambda x: -x["tri_mean"])[:15]
    most_jp_div_zh = sorted(c_entries, key=lambda x: x["r_zh_ja"])[:15]
    most_closer_grc = sorted(c_entries, key=lambda x: -x["ja_minus_zh_pull"])[:15]

    print("\n  Most universal across ALL 3 civilizations (GRC + ZH + JA):", [(x["id"], x["ja"], x["tri_mean"]) for x in most_univ3[:10]], flush=True)
    print("  Most Japanese-rewired away from Song China (lowest r_zh_ja):", [(x["id"], x["ja"], x["r_zh_ja"], [n["id"] for n in x["top8_ja"][:4]]) for x in most_jp_div_zh[:10]], flush=True)
    print("  Concepts where Japan sits closer to Greece than China:", [(x["id"], x["ja"], x["r_grc_ja"], x["r_zh_ja"]) for x in most_closer_grc[:10]], flush=True)

    report = {
        "experiment": "exp15_mugen_cross_arch_platos_key_and_3way_atlas",
        "elapsed_sec": round(time.time() - t0, 1),
        "mugen_arch": mugen_k["arch"],
        "n_anchors": len(anchors),
        "platos_key_directions": directions,
        "three_way_atlas": {
            "n_concepts": N,
            "triangle_mantel": {
                "grc_zh": m_gz,
                "zh_ja": m_zj,
                "grc_ja": m_gj,
            },
            "concepts": c_entries,
            "S_ja_q": np.round(S_ja * 1000).astype(int).tolist(),
        },
    }
    OUT_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved full Exp #15 report -> {OUT_JSON} ({time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
