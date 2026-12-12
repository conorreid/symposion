"""Experiment #13: Plato's Key Across Disjoint Pre-Modern Civilizations (Functional Hidden-State Swaps).

Tests Cheng, Liu, Yau, & Re (Hazy Research, Nov 2026) "Plato's Key" across strictly time-quarantined
pre-modern language models with ZERO shared scripts, ZERO shared tokens, and ZERO English:
  - Eidolon  (975M,  Ancient Greek <= 610 CE)
  - Zhaohun  (1.36B, Classical Chinese <= 1279 CE)
  - Virgilio (894M,  Trecento Italian <= 1450 CE)

Method (exact closed-form Plato's Key map):
  Given centered donor key matrix Z_A and recipient key matrix Z_B on disjoint training subjects:
      R = U V^T  where  Z_B Z_A^T = U Sigma V^T    (thin orthogonal Procrustes / semi-orthogonal map)
      s = ||Z_B||_F / ||Z_A||_F                    (one global Frobenius scale)
      z_hat_B = mu_B + s * R @ (z_A - mu_A)

Causal functional swap test on 18 strictly HELD-OUT paired subjects (e.g. fire <-> water,
sun <-> night, war <-> peace, winter <-> summer, ship <-> mountain, song <-> silence):
  1. Prompt Recipient (e.g. Eidolon in pure Ancient Greek) with a frame ending at subject X:
       "Περὶ <X>· "  -> natural continuation strongly predicts X-associated Greek tokens.
  2. Extract Donor's (e.g. Zhaohun in pure Classical Chinese) hidden state at the final token of
     subject Y ("論<Y>。") at layer l_A.
  3. Map z_A -> z_hat_B via Plato's Key (fit strictly on 48 OTHER training concepts — zero overlap!).
  4. Swap z_hat_B into Recipient's residual stream at the final token of subject X at layer l_B,
     letting Recipient's remaining layers generate / score pure native continuations!

Compares:
  - No-Swap Baseline (Recipient prompted with X)
  - Self-Swap Ceiling (Recipient's own key for Y swapped into X at l_B)
  - Direct Plato's Key (ZH -> GRC, GRC -> ZH, IT -> GRC, GRC -> IT)
  - Chained Plato's Key (IT -> ZH -> GRC, composing two rotations without fitting IT -> GRC!)
  - Random Orthogonal Control (exact same mu_B and global scale s, random orthogonal R_rand)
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
from symposion.platonic_exp import CONCEPTS_48, HEADERS, ISOLATED_FRAMES


def _res(local_path: str, hf_id: str) -> str:
    return local_path if Path(local_path).exists() else hf_id


MODELS = {
    "grc": _res("/Volumes/shared_storage/nekyia/models/Eidolon-1B/grpo150", "ordos-research/nekyia-eidolon"),
    "zh": _res("/Volumes/shared_storage/nekyia/models/Zhaohun-1.5B/grpo100", "ordos-research/nekyia-zhaohun"),
    "it": _res("/Volumes/shared_storage/nekyia/models/Virgilio/ft-AB50", "ordos-research/nekyia-virgilio"),
}

# 16 strictly HELD-OUT test pairs (32 test items, ZERO overlap with CONCEPTS_48's 48 training nouns!)
# Wait: we split CONCEPTS_48 cleanly OR use 48 train keys from CONCEPTS_48 + 16 brand-new held-out opposite concepts?
# Even cleaner: let's build 16 crisp HELD-OUT pairs (zero overlap with CONCEPTS_48!) + 36 train pairs from CONCEPTS_48
# (excluding any word that appears in our held-out test set so train & test are 100% disjoint!).
HELD_OUT_SWAP_PAIRS: list[dict[str, Any]] = [
    # Each pair has (A, B) with native word + native target continuation phrases that uniquely characterize A vs B
    {
        "pair": "fire_vs_water",
        "a": {"id": "fire", "grc": "πυρός", "zh": "火", "it": "fuoco",
              "cont": {"grc": "καίει καὶ θερμαίνει", "zh": "炎上而焚物", "it": "arde e scalda"}},
        "b": {"id": "water", "grc": "ὕδατος", "zh": "水", "it": "acqua",
              "cont": {"grc": "ῥεῖ καὶ ψύχει", "zh": "潤下而清涼", "it": "corre e bagna"}},
    },
    {
        "pair": "sun_vs_night",
        "a": {"id": "sun", "grc": "ἡλίου", "zh": "日", "it": "sole",
              "cont": {"grc": "φῶς ἡμέρας φέρει", "zh": "照臨白晝光明", "it": "porta luce al giorno"}},
        "b": {"id": "night", "grc": "νυκτός", "zh": "夜", "it": "notte",
              "cont": {"grc": "σκότος καὶ ὕπνον ἄγει", "zh": "昏暗而萬物息", "it": "reca tenebre e sonno"}},
    },
    {
        "pair": "war_vs_peace",
        "a": {"id": "war", "grc": "πολέμου", "zh": "兵", "it": "guerra",
              "cont": {"grc": "μάχαι καὶ αἷμα", "zh": "攻伐而傷民", "it": "battaglia e sangue"}},
        "b": {"id": "peace", "grc": "εἰρήνης", "zh": "和", "it": "pace",
              "cont": {"grc": "ἡσυχία καὶ εὐδαιμονία", "zh": "安寧而百姓樂", "it": "riposo e concordia"}},
    },
    {
        "pair": "winter_vs_summer",
        "a": {"id": "winter", "grc": "χειμῶνος", "zh": "冬", "it": "inverno",
              "cont": {"grc": "ψῦχος καὶ χιών", "zh": "霜雪寒冰至", "it": "freddo e neve"}},
        "b": {"id": "summer", "grc": "θέρους", "zh": "夏", "it": "estate",
              "cont": {"grc": "καῦμα καὶ θερισμός", "zh": "炎暑草木茂", "it": "caldo e messe"}},
    },
    {
        "pair": "sea_vs_mountain",
        "a": {"id": "sea", "grc": "θαλάττης", "zh": "海", "it": "mare",
              "cont": {"grc": "κύματα καὶ νῆες", "zh": "波濤萬頃舟行", "it": "onde e navi"}},
        "b": {"id": "mountain", "grc": "ὄρους", "zh": "山", "it": "monte",
              "cont": {"grc": "πέτραι καὶ κορυφαί", "zh": "峰巒巖石高峻", "it": "rocce e alta cima"}},
    },
    {
        "pair": "king_vs_beggar",
        "a": {"id": "king", "grc": "βασιλέως", "zh": "君", "it": "re",
              "cont": {"grc": "ἀρχὴ καὶ θρόνος", "zh": "臨朝執政天下", "it": "corona e signoria"}},
        "b": {"id": "poverty", "grc": "πενίας", "zh": "貧", "it": "povertà",
              "cont": {"grc": "ἔνδεια καὶ λιμός", "zh": "飢寒無財自給", "it": "bisogno e fame"}},
    },
    {
        "pair": "song_vs_silence",
        "a": {"id": "music", "grc": "μουσικῆς", "zh": "樂", "it": "canto",
              "cont": {"grc": "λύρα καὶ ἁρμονία φωνῆς", "zh": "琴瑟鐘鼓和鳴", "it": "suono di lira e voce"}},
        "b": {"id": "silence", "grc": "σιωπῆς", "zh": "默", "it": "silenzio",
              "cont": {"grc": "μηδὲν φθέγγεσθαι", "zh": "無言而寂然", "it": "tacere senza voce"}},
    },
    {
        "pair": "grief_vs_joy",
        "a": {"id": "grief", "grc": "λύπης", "zh": "悲", "it": "dolore",
              "cont": {"grc": "δάκρυα καὶ θρῆνος", "zh": "泣涕哀傷於心", "it": "pianto e lagrime"}},
        "b": {"id": "joy", "grc": "χαρᾶς", "zh": "喜", "it": "gioia",
              "cont": {"grc": "γέλως καὶ εὐφροσύνη", "zh": "歡笑愉悅滿懷", "it": "riso e allegrezza"}},
    },
    {
        "pair": "bird_vs_fish",
        "a": {"id": "bird", "grc": "ὀρνίθων", "zh": "鳥", "it": "uccello",
              "cont": {"grc": "πτέρυγες ἐν οὐρανῷ", "zh": "羽翼飛翔於空", "it": "ali che volano in aria"}},
        "b": {"id": "fish", "grc": "ἰχθύων", "zh": "魚", "it": "pesce",
              "cont": {"grc": "νήχονται ἐν ὕδατι", "zh": "游泳於深淵水", "it": "nuota dentro l'acqua"}},
    },
    {
        "pair": "life_vs_death",
        "a": {"id": "life", "grc": "βίου", "zh": "生", "it": "vita",
              "cont": {"grc": "πνοὴ καὶ κίνησις", "zh": "氣息長養活動", "it": "spirito e movimento"}},
        "b": {"id": "death", "grc": "θανάτου", "zh": "死", "it": "morte",
              "cont": {"grc": "τέλος καὶ τάφος", "zh": "氣絕歸於墳土", "it": "fine e sepoltura"}},
    },
    {
        "pair": "wine_vs_bread",
        "a": {"id": "wine", "grc": "οἴνου", "zh": "酒", "it": "vino",
              "cont": {"grc": "πίνειν ἐκ κρατῆρος", "zh": "斟酌醉吟於杯", "it": "bere dalla coppa"}},
        "b": {"id": "bread", "grc": "ἄρτου", "zh": "飯", "it": "pane",
              "cont": {"grc": "ἐσθίειν ἐκ σίτου", "zh": "炊米飽食充飢", "it": "mangiare di grano"}},
    },
    {
        "pair": "gold_vs_iron",
        "a": {"id": "gold", "grc": "χρυσοῦ", "zh": "金", "it": "oro",
              "cont": {"grc": "πλοῦτος καὶ τιμή", "zh": "珍寶富貴燦然", "it": "ricchezza e tesoro"}},
        "b": {"id": "iron", "grc": "σιδήρου", "zh": "鐵", "it": "ferro",
              "cont": {"grc": "ὅπλα καὶ σφυρά", "zh": "鍛鑄兵器堅剛", "it": "armi dure e spade"}},
    },
]

# Extra training concepts (completely disjoint from all 24 held-out test concepts above!)
# Combined with non-overlapping entries from CONCEPTS_48 -> ~60 clean training anchor keys!
EXTRA_TRAIN_CONCEPTS: list[dict[str, str]] = [
    {"id": "earth", "grc": "γῆς", "zh": "地", "it": "terra"},
    {"id": "sky", "grc": "οὐρανοῦ", "zh": "天", "it": "cielo"},
    {"id": "cloud", "grc": "νεφέλης", "zh": "雲", "it": "nuvola"},
    {"id": "rain", "grc": "ὑετοῦ", "zh": "雨", "it": "pioggia"},
    {"id": "snow", "grc": "χιόνος", "zh": "雪", "it": "neve"},
    {"id": "star", "grc": "ἄστρων", "zh": "星", "it": "stella"},
    {"id": "spring_season", "grc": "ἔαρος", "zh": "春", "it": "primavera"},
    {"id": "autumn", "grc": "φθινοπώρου", "zh": "秋", "it": "autunno"},
    {"id": "forest", "grc": "ὕλης", "zh": "林", "it": "selva"},
    {"id": "flower", "grc": "ἄνθους", "zh": "花", "it": "fiore"},
    {"id": "grass", "grc": "πόας", "zh": "草", "it": "erba"},
    {"id": "seed", "grc": "σπέρματος", "zh": "種", "it": "seme"},
    {"id": "fruit", "grc": "καρποῦ", "zh": "果", "it": "frutto"},
    {"id": "horse", "grc": "ἵππου", "zh": "馬", "it": "cavallo"},
    {"id": "dog", "grc": "κυνός", "zh": "犬", "it": "cane"},
    {"id": "wolf", "grc": "λύκου", "zh": "狼", "it": "lupo"},
    {"id": "lion", "grc": "λέοντος", "zh": "虎", "it": "leone"},
    {"id": "serpent", "grc": "ὄφεως", "zh": "蛇", "it": "serpente"},
    {"id": "father", "grc": "πατρός", "zh": "父", "it": "padre"},
    {"id": "brother", "grc": "ἀδελφοῦ", "zh": "兄", "it": "fratello"},
    {"id": "wife", "grc": "γυναικός", "zh": "妻", "it": "moglie"},
    {"id": "teacher", "grc": "διδασκάλου", "zh": "師", "it": "maestro"},
    {"id": "doctor", "grc": "ἰατροῦ", "zh": "醫", "it": "medico"},
    {"id": "farmer", "grc": "γεωργοῦ", "zh": "農", "it": "villano"},
    {"id": "merchant", "grc": "ἐμπόρου", "zh": "商", "it": "mercante"},
    {"id": "city", "grc": "πόλεως", "zh": "城", "it": "città"},
    {"id": "temple", "grc": "ἱεροῦ", "zh": "廟", "it": "tempio"},
    {"id": "bridge", "grc": "γεφύρας", "zh": "橋", "it": "ponte"},
    {"id": "gate", "grc": "πύλης", "zh": "門", "it": "porta"},
    {"id": "wall", "grc": "τείχους", "zh": "牆", "it": "muro"},
    {"id": "book", "grc": "βιβλίου", "zh": "書", "it": "libro"},
    {"id": "name", "grc": "ὀνόματος", "zh": "名", "it": "nome"},
    {"id": "voice", "grc": "φωνῆς", "zh": "聲", "it": "voce"},
    {"id": "eye", "grc": "ὀφθαλμοῦ", "zh": "目", "it": "occhio"},
    {"id": "hand", "grc": "χειρός", "zh": "手", "it": "mano"},
    {"id": "heart", "grc": "καρδίας", "zh": "心", "it": "cuore"},
    {"id": "head", "grc": "κεφαλῆς", "zh": "首", "it": "capo"},
    {"id": "bone", "grc": "ὀστέου", "zh": "骨", "it": "osso"},
    {"id": "dream", "grc": "ὀνείρου", "zh": "夢", "it": "sogno"},
    {"id": "truth", "grc": "ἀληθείας", "zh": "真", "it": "verità"},
    {"id": "lie", "grc": "ψεύδους", "zh": "偽", "it": "menzogna"},
    {"id": "time", "grc": "χρόνου", "zh": "時", "it": "tempo"},
    {"id": "number", "grc": "ἀριθμοῦ", "zh": "數", "it": "numero"},
    {"id": "medicine", "grc": "φαρμάκου", "zh": "藥", "it": "medicina"},
    {"id": "prison", "grc": "δεσμωτηρίου", "zh": "獄", "it": "prigione"},
    {"id": "tribute", "grc": "φόρου", "zh": "稅", "it": "tributo"},
    {"id": "harbor", "grc": "λιμένος", "zh": "港", "it": "porto"},
    {"id": "lamp", "grc": "λύχνου", "zh": "燈", "it": "lucerna"},
]

SWAP_FRAMES = {
    "grc": lambda w: f"Περὶ {w}· ἡ φύσις αὐτοῦ ἐστιν ὅτι ",
    "zh": lambda w: f"論{w}。其性乃",
    "it": lambda w: f"Del {w}: la sua natura è che ",
}

KEY_FRAMES = {
    "grc": lambda w: f"Περὶ {w}",
    "zh": lambda w: f"論{w}",
    "it": lambda w: f"Del {w}",
}


def build_disjoint_train_anchors() -> list[dict[str, str]]:
    held_ids = set()
    for p in HELD_OUT_SWAP_PAIRS:
        held_ids.add(p["a"]["id"])
        held_ids.add(p["b"]["id"])
    # Also exclude closely synonymous ids from CONCEPTS_48
    held_ids |= {"song", "laughter", "sea", "poverty", "music", "joy", "fish", "life", "summer", "peace", "iron"}

    anchors: list[dict[str, str]] = list(EXTRA_TRAIN_CONCEPTS)
    seen = {x["id"] for x in anchors}
    for c in CONCEPTS_48:
        if c["id"] not in held_ids and c["id"] not in seen:
            anchors.append({"id": c["id"], "grc": c["grc"], "zh": c["zh"], "it": c["it"]})
            seen.add(c["id"])
    return anchors


def fit_platos_key(Z_A: np.ndarray, Z_B: np.ndarray) -> dict[str, Any]:
    """Exact closed-form Plato's Key map (Cheng et al., 2026):
        z_hat_B = mu_B + s * R @ (z_A - mu_A),  R = U V^T,  s = ||Zc_B||_F / ||Zc_A||_F
    Computed in the exact spanned QR bases Q_A, Q_B (full anchor rank r = min(N-1, d)).
    """
    mu_A = Z_A.mean(axis=0)
    mu_B = Z_B.mean(axis=0)
    Zc_A = Z_A - mu_A
    Zc_B = Z_B - mu_B
    Q_A, R_A = np.linalg.qr(Zc_A.T, mode="reduced")  # d_A x r
    Q_B, R_B = np.linalg.qr(Zc_B.T, mode="reduced")  # d_B x r
    U_s, _, Vt_s = np.linalg.svd(R_B @ R_A.T, full_matrices=False)
    R_sub = U_s @ Vt_s
    R_mat = (Q_B @ R_sub @ Q_A.T).astype(np.float32)
    s = float(np.linalg.norm(Zc_B, ord="fro") / (np.linalg.norm(Zc_A, ord="fro") + 1e-8))
    return {"mu_A": mu_A.astype(np.float32), "mu_B": mu_B.astype(np.float32), "R": R_mat, "s": s, "Q_A": Q_A, "Q_B": Q_B}


def apply_platos_key(z_A: np.ndarray, key_map: dict[str, Any]) -> np.ndarray:
    return key_map["mu_B"] + key_map["s"] * (key_map["R"] @ (z_A - key_map["mu_A"]))


def make_random_key_map(key_map: dict[str, Any], seed: int = 777) -> dict[str, Any]:
    """Exact same mu_A, mu_B, global scale s, and rank-r subspace, but RANDOM orthogonal rotation!"""
    rng = np.random.default_rng(seed)
    r = key_map["Q_A"].shape[1]
    G = rng.standard_normal((r, r))
    Q_rand, _ = np.linalg.qr(G)
    R_rand = (key_map["Q_B"] @ Q_rand @ key_map["Q_A"].T).astype(np.float32)
    return {"mu_A": key_map["mu_A"], "mu_B": key_map["mu_B"], "R": R_rand, "s": key_map["s"]}
def extract_keys_for_model(
    lang: str,
    train_anchors: list[dict[str, str]],
    depth_fracs: tuple[float, ...] = (0.25, 0.35, 0.50),
) -> dict[str, Any]:
    """Extract subject-final hidden states for train anchors and held-out test subjects at chosen depths."""
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    mpath = MODELS[lang]
    tok = AutoTokenizer.from_pretrained(mpath)
    model = AutoModelForCausalLM.from_pretrained(mpath, dtype=torch.float32).to(dev)
    model.eval()
    n_layers = model.config.num_hidden_layers
    layers = {f"{int(f*100)}%": max(1, round(n_layers * f)) for f in depth_fracs}
    hdr = HEADERS[lang]

    def get_last_key(word: str) -> dict[str, np.ndarray]:
        txt = hdr + KEY_FRAMES[lang](word)
        ids = tok.encode(txt, add_special_tokens=False)
        x = torch.tensor([ids], dtype=torch.long, device=dev)
        with torch.no_grad():
            hs = model(input_ids=x, output_hidden_states=True).hidden_states
        return {d: hs[l_idx][0, -1].float().cpu().numpy() for d, l_idx in layers.items()}

    train_Z = {d: [] for d in layers}
    for anc in train_anchors:
        kv = get_last_key(anc[lang])
        for d in layers:
            train_Z[d].append(kv[d])
    train_Z_arr = {d: np.stack(v, axis=0) for d, v in train_Z.items()}

    test_keys: dict[str, dict[str, np.ndarray]] = {}
    for pair in HELD_OUT_SWAP_PAIRS:
        for side in ("a", "b"):
            item = pair[side]
            test_keys[item["id"]] = get_last_key(item[lang])

    del model
    if dev == "mps":
        torch.mps.empty_cache()
    return {"layers": layers, "train_Z": train_Z_arr, "test_keys": test_keys}


def evaluate_functional_swaps_batch(
    rec_lang: str,
    rec_layer_idx: int,
    conditions: list[tuple[str, dict[str, np.ndarray | None], bool]],
) -> dict[str, Any]:
    """Load recipient ONCE, then run all causal residual-stream swap conditions at the subject-final token."""
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    mpath = MODELS[rec_lang]
    tok = AutoTokenizer.from_pretrained(mpath)
    model = AutoModelForCausalLM.from_pretrained(mpath, dtype=torch.float32).to(dev)
    model.eval()
    hdr = HEADERS[rec_lang]

    def score_cont(prefix_ids: list[int], cont_text: str, swap_pos: int, swap_vec: np.ndarray | None) -> float:
        cont_ids = tok.encode(cont_text, add_special_tokens=False)
        full_ids = prefix_ids + cont_ids
        x = torch.tensor([full_ids], dtype=torch.long, device=dev)

        handle = None
        if swap_vec is not None:
            v_t = torch.tensor(swap_vec, dtype=torch.float32, device=dev)

            def hook(_mod, _inp, out):
                h = out[0] if isinstance(out, tuple) else out
                h = h.clone()
                h[:, swap_pos, :] = v_t
                return (h,) + out[1:] if isinstance(out, tuple) else h

            handle = model.model.layers[rec_layer_idx - 1].register_forward_hook(hook)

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

    def gen_cont(prefix_ids: list[int], swap_pos: int, swap_vec: np.ndarray | None) -> str:
        x = torch.tensor([prefix_ids], dtype=torch.long, device=dev)
        handle = None
        if swap_vec is not None:
            v_t = torch.tensor(swap_vec, dtype=torch.float32, device=dev)

            def hook(_mod, _inp, out):
                h = out[0] if isinstance(out, tuple) else out
                if h.shape[1] > swap_pos:
                    h = h.clone()
                    h[:, swap_pos, :] = v_t
                return (h,) + out[1:] if isinstance(out, tuple) else h

            handle = model.model.layers[rec_layer_idx - 1].register_forward_hook(hook)
        try:
            with torch.no_grad():
                out = model.generate(x, max_new_tokens=18, do_sample=False, pad_token_id=tok.eos_token_id)
            return tok.decode(out[0, len(prefix_ids) :], skip_special_tokens=True).split("\n")[0].strip()
        finally:
            if handle is not None:
                handle.remove()

    out_all: dict[str, Any] = {}
    for label, swap_vectors_by_target_id, capture_generations in conditions:
        rows = []
        for pair in HELD_OUT_SWAP_PAIRS:
            for src_side, tgt_side in (("a", "b"), ("b", "a")):
                src = pair[src_side]
                tgt = pair[tgt_side]
                key_prefix = hdr + KEY_FRAMES[rec_lang](src[rec_lang])
                full_prefix = hdr + SWAP_FRAMES[rec_lang](src[rec_lang])
                key_ids = tok.encode(key_prefix, add_special_tokens=False)
                full_ids = tok.encode(full_prefix, add_special_tokens=False)
                swap_pos = len(key_ids) - 1

                src_cont = src["cont"][rec_lang]
                tgt_cont = tgt["cont"][rec_lang]
                svec = swap_vectors_by_target_id.get(tgt["id"])

                lp_src = score_cont(full_ids, src_cont, swap_pos, svec)
                lp_tgt = score_cont(full_ids, tgt_cont, swap_pos, svec)
                margin = lp_tgt - lp_src
                row = {
                    "pair": pair["pair"],
                    "src": src["id"],
                    "tgt": tgt["id"],
                    "lp_src": round(lp_src, 4),
                    "lp_tgt": round(lp_tgt, 4),
                    "margin": round(margin, 4),
                    "flipped": margin > 0,
                }
                if capture_generations:
                    row["gen"] = gen_cont(full_ids, swap_pos, svec)
                rows.append(row)
        flip_rate = sum(1 for r in rows if r["flipped"]) / len(rows)
        mean_margin = float(np.mean([r["margin"] for r in rows]))
        out_all[label] = {"flip_rate": round(flip_rate, 4), "mean_margin": round(mean_margin, 4), "rows": rows}
        print(f"  [Recipient={rec_lang.upper():3s}] {label:22s} | Flip={flip_rate*100:5.1f}% | Mean Margin={mean_margin:+.3f} nats", flush=True)

    del model
    if dev == "mps":
        torch.mps.empty_cache()
    return out_all


def run_platos_key_study(out_dir: Path = Path("sessions/exp13_platos_key")) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    train_anchors = build_disjoint_train_anchors()
    print(f"Disjoint training anchors: {len(train_anchors)} concepts | Held-out test swaps: {len(HELD_OUT_SWAP_PAIRS)*2} directed swaps", flush=True)

    keys = {}
    for lang in ("grc", "zh", "it"):
        print(f"Extracting Plato's Key anchors & test keys for {lang} ...", flush=True)
        keys[lang] = extract_keys_for_model(lang, train_anchors, depth_fracs=(0.25, 0.35, 0.50))

    depth = "35%"
    print(f"\n================ PLATO'S KEY FUNCTIONAL SWAPS (Depth {depth}) ================", flush=True)

    map_zh_to_grc = fit_platos_key(keys["zh"]["train_Z"][depth], keys["grc"]["train_Z"][depth])
    map_it_to_grc = fit_platos_key(keys["it"]["train_Z"][depth], keys["grc"]["train_Z"][depth])
    map_it_to_zh = fit_platos_key(keys["it"]["train_Z"][depth], keys["zh"]["train_Z"][depth])
    map_grc_to_zh = fit_platos_key(keys["grc"]["train_Z"][depth], keys["zh"]["train_Z"][depth])
    map_grc_to_it = fit_platos_key(keys["grc"]["train_Z"][depth], keys["it"]["train_Z"][depth])
    map_zh_to_it = fit_platos_key(keys["zh"]["train_Z"][depth], keys["it"]["train_Z"][depth])

    rand_zh_to_grc = make_random_key_map(map_zh_to_grc, seed=2026)
    rand_grc_to_zh = make_random_key_map(map_grc_to_zh, seed=2027)
    rand_zh_to_it = make_random_key_map(map_zh_to_it, seed=2028)

    no_swap_dict = {tid: None for tid in keys["grc"]["test_keys"]}

    # 1. Recipient = Eidolon (Ancient Greek)
    grc_layer = keys["grc"]["layers"][depth]
    self_swap_grc = {tid: keys["grc"]["test_keys"][tid][depth] for tid in keys["grc"]["test_keys"]}
    zh_to_grc_vecs = {tid: apply_platos_key(keys["zh"]["test_keys"][tid][depth], map_zh_to_grc) for tid in keys["zh"]["test_keys"]}
    it_to_grc_vecs = {tid: apply_platos_key(keys["it"]["test_keys"][tid][depth], map_it_to_grc) for tid in keys["it"]["test_keys"]}
    chain_it_zh_grc = {
        tid: apply_platos_key(apply_platos_key(keys["it"]["test_keys"][tid][depth], map_it_to_zh), map_zh_to_grc)
        for tid in keys["it"]["test_keys"]
    }
    rand_to_grc_vecs = {tid: apply_platos_key(keys["zh"]["test_keys"][tid][depth], rand_zh_to_grc) for tid in keys["zh"]["test_keys"]}
    mean_grc = {tid: map_zh_to_grc["mu_B"] for tid in keys["grc"]["test_keys"]}
    res_grc = evaluate_functional_swaps_batch("grc", grc_layer, [
        ("no_swap_baseline", no_swap_dict, False),
        ("self_swap_ceiling", self_swap_grc, False),
        ("donor_zh_to_grc", zh_to_grc_vecs, False),
        ("donor_it_to_grc", it_to_grc_vecs, False),
        ("chained_it_zh_grc", chain_it_zh_grc, False),
        ("mean_erasure_ctrl", mean_grc, False),
        ("random_rotation_ctrl", rand_to_grc_vecs, False),
    ])

    # 2. Recipient = Zhaohun (Classical Chinese)
    zh_layer = keys["zh"]["layers"][depth]
    self_swap_zh = {tid: keys["zh"]["test_keys"][tid][depth] for tid in keys["zh"]["test_keys"]}
    grc_to_zh_vecs = {tid: apply_platos_key(keys["grc"]["test_keys"][tid][depth], map_grc_to_zh) for tid in keys["grc"]["test_keys"]}
    it_to_zh_vecs = {tid: apply_platos_key(keys["it"]["test_keys"][tid][depth], map_it_to_zh) for tid in keys["it"]["test_keys"]}
    chain_grc_it_zh = {
        tid: apply_platos_key(apply_platos_key(keys["grc"]["test_keys"][tid][depth], map_grc_to_it), map_it_to_zh)
        for tid in keys["grc"]["test_keys"]
    }
    rand_to_zh_vecs = {tid: apply_platos_key(keys["grc"]["test_keys"][tid][depth], rand_grc_to_zh) for tid in keys["grc"]["test_keys"]}
    mean_zh = {tid: map_grc_to_zh["mu_B"] for tid in keys["zh"]["test_keys"]}

    res_zh = evaluate_functional_swaps_batch("zh", zh_layer, [
        ("no_swap_baseline", no_swap_dict, False),
        ("self_swap_ceiling", self_swap_zh, False),
        ("donor_grc_to_zh", grc_to_zh_vecs, False),
        ("donor_it_to_zh", it_to_zh_vecs, False),
        ("chained_grc_it_zh", chain_grc_it_zh, False),
        ("mean_erasure_ctrl", mean_zh, False),
        ("random_rotation_ctrl", rand_to_zh_vecs, False),
    ])

    # 3. Recipient = Virgilio (Trecento Italian)
    it_layer = keys["it"]["layers"][depth]
    self_swap_it = {tid: keys["it"]["test_keys"][tid][depth] for tid in keys["it"]["test_keys"]}
    grc_to_it_vecs = {tid: apply_platos_key(keys["grc"]["test_keys"][tid][depth], map_grc_to_it) for tid in keys["grc"]["test_keys"]}
    zh_to_it_vecs = {tid: apply_platos_key(keys["zh"]["test_keys"][tid][depth], map_zh_to_it) for tid in keys["zh"]["test_keys"]}
    chain_zh_grc_it = {
        tid: apply_platos_key(apply_platos_key(keys["zh"]["test_keys"][tid][depth], map_zh_to_grc), map_grc_to_it)
        for tid in keys["zh"]["test_keys"]
    }
    rand_to_it_vecs = {tid: apply_platos_key(keys["zh"]["test_keys"][tid][depth], rand_zh_to_it) for tid in keys["zh"]["test_keys"]}
    mean_it = {tid: map_zh_to_it["mu_B"] for tid in keys["it"]["test_keys"]}

    res_it = evaluate_functional_swaps_batch("it", it_layer, [
        ("no_swap_baseline", no_swap_dict, False),
        ("self_swap_ceiling", self_swap_it, False),
        ("donor_grc_to_it", grc_to_it_vecs, False),
        ("donor_zh_to_it", zh_to_it_vecs, False),
        ("chained_zh_grc_it", chain_zh_grc_it, False),
        ("mean_erasure_ctrl", mean_it, False),
        ("random_rotation_ctrl", rand_to_it_vecs, False),
    ])
    print("\n--- Qualitative Live Swaps (GRC -> ZH) ---", flush=True)
    for b_row, d_row in zip(res_zh["no_swap_baseline"]["rows"], res_zh["donor_grc_to_zh"]["rows"]):
        if d_row["margin"] - b_row["margin"] > 0.6:
            print(f"  {b_row['src']:8s} -> {b_row['tgt']:8s} | Δmargin={d_row['margin'] - b_row['margin']:+.2f} | Base: {b_row.get('gen','')[:60]} || GRC-Key: {d_row.get('gen','')[:60]}", flush=True)

    print("\n--- Qualitative Live Swaps (ZH -> IT) ---", flush=True)
    for b_row, d_row in zip(res_it["no_swap_baseline"]["rows"], res_it["donor_zh_to_it"]["rows"]):
        if d_row["margin"] - b_row["margin"] > 0.6:
            print(f"  {b_row['src']:8s} -> {b_row['tgt']:8s} | Δmargin={d_row['margin'] - b_row['margin']:+.2f} | Base: {b_row.get('gen','')[:60]} || ZH-Key: {d_row.get('gen','')[:60]}", flush=True)

    report = {
        "experiment": "Exp #13: Plato's Key Functional Hidden-State Swaps Across Disjoint Pre-Modern Civilizations",
        "n_train_anchors": len(train_anchors),
        "n_test_swaps": len(HELD_OUT_SWAP_PAIRS) * 2,
        "depth": depth,
        "recipient_grc": res_grc,
        "recipient_zh": res_zh,
        "recipient_it": res_it,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    out_file = out_dir / "platos_key_report.json"
    out_file.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved Exp #13 Plato's Key report -> {out_file} ({report['elapsed_sec']}s)", flush=True)
    return report


if __name__ == "__main__":
    run_platos_key_study()
