#!/usr/bin/env python3
"""Train tiny, reversible, period-pure Embodied Walker LoRAs for Symposion World residents.

Keeps base weights and nightly Guardian Afterlife LoRAs 100% untouched by saving
exclusively to `.afterlife/<shade>/walker_lora/`.

Each shade learns to emit a clean period-pure closing destination tag after its
classical reply so it can genuinely choose which of the five GBA terraces to walk to:
  - zhaohun (<=1279 Wenyan):      【行：天茶觀】 | 【行：雅典臺】 | 【行：宋竹亭】 | 【行：能舞台】 | 【行：湖心】
  - mugen   (<=1867 Classical JA): 【歩：天茶觀】 | 【歩：雅典臺】 | 【歩：宋竹亭】 | 【歩：能舞台】 | 【歩：湖心】
  - eidolon (<=610 Attic Greek):  [πορεία: τέμενος] | [πορεία: στοά] | [πορεία: κάλαμος] | [πορεία: θέατρον] | [πορεία: λίμνη]

Includes 30% genuine pre-cutoff classical replay so walking never degrades period purity.
"""

from __future__ import annotations

import argparse
import gc
import json
import random
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from symposion.afterlife import load_replay_samples
from symposion.shades import DEFAULT_MODELS, detect_device

ZONE_TAGS: dict[str, dict[str, str]] = {
    "zhaohun": {
        "shrine_courtyard": "<行>天茶觀</行>",
        "athens_terrace": "<行>雅典臺</行>",
        "song_pavilion": "<行>宋竹亭</行>",
        "mugen_stage": "<行>能舞台</行>",
        "heart_of_the_lake": "<行>湖心</行>",
    },
    "mugen": {
        "shrine_courtyard": "<歩>天茶觀</歩>",
        "athens_terrace": "<歩>雅典臺</歩>",
        "song_pavilion": "<歩>宋竹亭</歩>",
        "mugen_stage": "<歩>能舞台</歩>",
        "heart_of_the_lake": "<歩>湖心</歩>",
    },
    "eidolon": {
        "shrine_courtyard": "[πορεία: τέμενος]",
        "athens_terrace": "[πορεία: στοά]",
        "song_pavilion": "[πορεία: κάλαμος]",
        "mugen_stage": "[πορεία: θέατρον]",
        "heart_of_the_lake": "[πορεία: λίμνη]",
    },
}

TAG_PATTERNS = {
    "zhaohun": re.compile(r"<行>([^<\n]{1,12})(?:</行>)?"),
    "mugen": re.compile(r"<歩>([^<\n]{1,12})(?:</歩>)?"),
    "eidolon": re.compile(r"\[πορεία:\s*([^\]\n]{2,18})\]"),
}

PREFIX_HINTS = {
    "天": "shrine_courtyard",
    "雅": "athens_terrace",
    "宋": "song_pavilion",
    "竹": "song_pavilion",
    "能": "mugen_stage",
    "湖": "heart_of_the_lake",
    "τέμενος": "shrine_courtyard",
    "στοά": "athens_terrace",
    "κάλαμος": "song_pavilion",
    "θέατρον": "mugen_stage",
    "λίμνη": "heart_of_the_lake",
}


def parse_walk_tag(shade: str, text: str) -> tuple[str | None, str]:
    """Extract (zone_id_or_None, cleaned_spoken_text) from a Walker LoRA completion."""
    pat = TAG_PATTERNS[shade]
    m = pat.search(text)
    zone_id = None
    if m:
        inner = m.group(1).strip()
        for zid, full_tag in ZONE_TAGS[shade].items():
            if inner and inner in full_tag:
                zone_id = zid
                break
        if not zone_id:
            for hint, zid in PREFIX_HINTS.items():
                if hint in inner:
                    zone_id = zid
                    break
    # Strip any tag, trailing tag stub, or stray angle brackets cleanly from spoken text
    cleaned = pat.sub("", text)
    cleaned = re.sub(r"</?(?:行|歩)>.*$", "", cleaned)
    cleaned = re.sub(r"[<>]", "", cleaned).strip()
    return zone_id, cleaned


# Period-pure spatial dialogue scenarios (all 5 zones balanced, strictly pre-cutoff idiom)
ZHAOHUN_SCENARIOS: list[tuple[str, str, str]] = [
    ("問曰。月落湖心。白鶴盤旋水榭之上。客聞舊鐘聲而思故人。先生欲何往。",
     "月影沈波。白鶴鳴於水榭。故鐘悠然。正宜獨步湖心以聽清籟。", "heart_of_the_lake"),
    ("問曰。湖上浮燈點點。花兒舊詩刻於水石。先生願往湖心一觀否。",
     "浮燈照水。舊詞猶存。吾當赴湖心水榭。對明月而吟一闋。", "heart_of_the_lake"),
    ("問曰。霧起湖面。紅欄倒映水中。何處最宜寄哀思而觀月色。",
     "水煙微茫。唯湖心之榭可容清夢。今且移步水濱。", "heart_of_the_lake"),
    ("問曰。白鶴飛過澄潭。燈火明滅於秋水之間。先生今夜宿於何亭。",
     "秋水明滅。白鶴相招。此身宜向湖心水榭而去。", "heart_of_the_lake"),
    ("問曰。紅橋之東。翠竹搖風。青瓷茶盞已溫。先生欲往竹亭否。",
     "翠竹生風。茗香清遠。吾願度紅橋而入宋竹亭。", "song_pavilion"),
    ("問曰。清溪流過青瓦小亭。筆墨已備於石几。何處最宜賦詩。",
     "溪聲竹影。皆詩料也。今往宋竹亭。汲清泉以研墨。", "song_pavilion"),
    ("問曰。竹葉凝露。宋瓷色如雨過天青。先生思歸故園否。",
     "雨過天青。竹林寂然。心之所安。實在宋竹亭也。", "song_pavilion"),
    ("問曰。客於東亭候先生煮茶論東坡舊詞。先生赴約否。",
     "茶煙輕揚。故友相候。豈可遲步。當往宋竹亭。", "song_pavilion"),
    ("問曰。西臺橄欖青蒼。希臘遠客以大理石柱為席。談魂魄與光影。先生往聽否。",
     "遠方賢者論道於石柱之間。異域同心。吾願登雅典臺以相問答。", "athens_terrace"),
    ("問曰。陶壺盛泉。古石刻希臘格言。先生願步西丘會雅典之靈否。",
     "他山之石。可以攻玉。今且西行雅典臺。與彼共論心源。", "athens_terrace"),
    ("問曰。暮色照於白石廊柱。橄欖葉微動。彼處有哲人獨坐。先生往訪否。",
     "哲人獨坐於暮色之中。吾往雅典臺。以一語試其機鋒。", "athens_terrace"),
    ("問曰。西南楓葉正紅。檜木舞台之上。白面能樂幽然起舞。先生往觀否。",
     "紅葉飄零。老松畫壁。夢幻之音動人。吾當往能舞台靜觀。", "mugen_stage"),
    ("問曰。扶桑幽靈於秋楓之下論花與無常。先生欲聞其曲否。",
     "花開復落。幽玄之理與禪相通。今赴能舞台以聽清歌。", "mugen_stage"),
    ("問曰。石燈微明。楓林深處有笛聲斷續。先生循聲而往否。",
     "笛聲穿林。秋意甚深。步入能舞台。亦一樂也。", "mugen_stage"),
    ("問曰。社庭五燈俱明。眾客方聚於杉木茶桌之前。共讀卷軸。先生歸中庭否。",
     "五燈交輝。群賢畢至。吾當歸天茶觀。共酌一盞清茶。", "shrine_courtyard"),
    ("問曰。天茶觀中鐘聲初動。四方賓客皆來相見。先生於何處迎客。",
     "鐘聲清越。不可失禮於遠客。今返天茶觀以候諸君。", "shrine_courtyard"),
    ("問曰。中庭案上有新題札記。欲會雅典與扶桑二友。當行何處。",
     "欲會諸友。必先至中庭。吾且還天茶觀。展卷同觀。", "shrine_courtyard"),
    ("問曰。夜涼如水。先生欲留湖畔觀鶴。抑或歸中庭品茗。",
     "清風入袖。且回天茶觀。溫茶以待夜深。", "shrine_courtyard"),
]

MUGEN_SCENARIOS: list[tuple[str, str, str]] = [
    ("問ふ。紅葉散り敷く檜の能舞台にて、老松の影に笛の音聞こゆ。いづこへ歩み給ふや。",
     "紅葉散り、鏡板の老松も静かなり。いざ能舞台へ帰りて幽玄を舞はむ。", "mugen_stage"),
    ("問ふ。石燈籠の火幽かに揺れ、秋の風楓を鳴らす。今宵はいづこに佇み給ふ。",
     "秋風楓を誘ふ夜なり。能舞台の板を踏み、花の名残を尋ねむ。", "mugen_stage"),
    ("問ふ。世阿彌の秘花を問ふ旅人、紅葉の舞台に待ち居れり。行きて答へ給ふや。",
     "秘すれば花なり。旅人の待つ能舞台へ歩みを進めむ。", "mugen_stage"),
    ("問ふ。霧深き湖の面に月影浮かび、白鶴舞ひ、燈籠水上に漂ふ。湖心へ赴き給ふや。",
     "月影波に砕け、白鶴霧を過ぐ。これぞ夢幻の境なり。湖心へ赴かむ。", "heart_of_the_lake"),
    ("問ふ。湖心の水榭に古き鐘鳴り、花兒の哀歌石に刻まる。見に参り給ふや。",
     "鐘の音水に響く。亡き花の詞を弔ひに、湖心へ渡らむ。", "heart_of_the_lake"),
    ("問ふ。紅の欄干水面に映じ、浮き燈火静かに流る。今宵の月はいづこにて眺めむ。",
     "水上の燈火は現か夢か。湖心の水榭にて月を眺めむ。", "heart_of_the_lake"),
    ("問ふ。紅き橋の彼方、青竹風にそよぎ、宋の賢人茶を煮て待つ。竹亭へ行き給ふや。",
     "竹の葉擦れの音清し。紅橋を渡りて宋竹亭へ参らむ。", "song_pavilion"),
    ("問ふ。清流のほとり、青磁の茶碗香り立つ。詩を交はすはいづこぞ。",
     "一碗の茶に風雅宿る。いざ宋竹亭にて詩を交はさむ。", "song_pavilion"),
    ("問ふ。西の丘に橄欖の葉白く光り、古希臘の哲人石柱の下に語る。訪ね給ふや。",
     "遠き世の哲人、石柱の陰に在り。雅典臺へ歩みてその語を聴かむ。", "athens_terrace"),
    ("問ふ。夕暮れの白き柱廊にて、魂と影の理を論ずる声あり。彼方へ向かひ給ふや。",
     "影と魂の問答、いと興味深し。雅典臺へ赴かむ。", "athens_terrace"),
    ("問ふ。社の庭に五つの燈明灯り、遠来の客人茶卓を囲む。中庭へ戻り給ふや。",
     "五燈明らけく、客人集へり。天茶觀へ戻りて礼を交はさむ。", "shrine_courtyard"),
    ("問ふ。杉の卓に新しき巻物開かれ、諸国の霊相見ゆ。いづこへ集ひ給ふ。",
     "諸霊の集ふ処なり。我も天茶觀へ歩みを向けむ。", "shrine_courtyard"),
]

EIDOLON_SCENARIOS: list[tuple[str, str, str]] = [
    ("ΦΑΙ. Ἐπὶ τῇ στοᾷ αἱ ἐλαῖαι κινοῦνται καὶ ξένος τις περὶ ψυχῆς ἐρωτᾷ. ποῖ βαδίζεις;",
     "Πρὸς τὴν στοὰν καὶ τὰς ἐλαίας βαδίζω, ἵνα μετὰ τοῦ ξένου περὶ ψυχῆς διαλεχθῶ.", "athens_terrace"),
    ("ΦΑΙ. Ὁ ἥλιος δύεται παρὰ τοῖς Δωρικοῖς κίοσι καὶ ἡ στήλη μένει σιωπηλή. ποῦ καθήσῃ;",
     "Ὑπὸ τοῖς κίοσι τῆς στοᾶς ἡ διάνοια καθαίρεται· ἐκεῖσε δὴ πορεύομαι.", "athens_terrace"),
    ("ΦΑΙ. Ἐν μέσῳ τῷ τεμένει πέντε λαμπάδες φαίνουσι καὶ πάντες συνίασιν. ἔρχῃ ἐκεῖσε;",
     "Καλὸν τὸ συνεῖναι τοῖς φίλοις ἐν τῷ τεμένει· εὐθὺς ἐκεῖσε ἀφικνοῦμαι.", "shrine_courtyard"),
    ("ΦΑΙ. Ὁ χαλκοῦς κώδων ἠχεῖ ἐν τῷ τεμένει καὶ οἱ ξένοι περιμένουσιν. τί πράττεις;",
     "Οὐ χρὴ βραδύνειν ὅταν φίλοι καλῶσιν· ἐπὶ τὸ τέμενος ἐπανέρχομαι.", "shrine_courtyard"),
    ("ΦΑΙ. Πέρα τῆς γεφύρας οἱ χλωροὶ κάλαμοι ψιθυρίζουσι καὶ ὁ σοφὸς τῆς Ἀσίας θερμὸν πόμα κιρνᾷ. ποῖ ἴμεν;",
     "Πρὸς τοὺς καλάμους καὶ τὸν σοφὸν διαβαίνω, ἵνα ἀκούσω τῆς ἐκείνου φωνῆς.", "song_pavilion"),
    ("ΦΑΙ. Ἐν τῷ τῶν καλάμων περιβόλῳ στήλη τις περὶ ὁδοῦ καὶ σιωπῆς γέγραπται. βούλει ἰδεῖν;",
     "Ἡδέως ἂν ἀναγνοίην τὴν στήλην· πρὸς τὸν τῶν καλάμων τόπον πορεύομαι.", "song_pavilion"),
    ("ΦΑΙ. Ἐπὶ τῆς λίμνης ἡ σελήνη λάμπει καὶ λευκαὶ γέρανοι πέτονται παρὰ ταῖς λαμπάσιν. ποῖ βλέπεις;",
     "Θαυμαστὸν τὸ φῶς ἐπὶ τοῦ ὕδατος· πρὸς τὴν λίμνην κατέρχομαι ἵνα σιωπῇ θεάσωμαι.", "heart_of_the_lake"),
    ("ΦΑΙ. Παρὰ τῇ λίμνῃ ᾠδὴ πένθους γέγραπται περὶ ἄνθους τινὸς ὀλιγοχρονίου. βαδίζεις ἐκεῖσε;",
     "Τὸ θνητὸν ἄνθος διδάσκει ἡμᾶς μνήμην· πρὸς τὴν λίμνην δὴ πορεύομαι.", "heart_of_the_lake"),
    ("ΦΑΙ. Ὑπὸ τοῖς ἐρυθροῖς δένδρεσι θέατρον ξύλινον ἕστηκε καὶ αὐλὸς ἠχεῖ ἐν σκιᾷ. ποῖ τρέπῃ;",
     "Πρὸς τὸ θέατρον τῶν σκιῶν καὶ τῆς μουσικῆς βαδίζω, ἵνα μάθω τί λέγει ὁ χορός.", "mugen_stage"),
    ("ΦΑΙ. Ἐν τῷ θεάτρῳ προσωπεῖον λευκὸν φαίνεται ὑπὸ πεύκῃ γεγραμμένῃ. ἔρχῃ θεασόμενος;",
     "Διὰ μιμήσεως πολλάκις ἡ ἀλήθεια φαίνεται· πρὸς τὸ θέατρον ἀπέρχομαι.", "mugen_stage"),
]

MUGEN_REPLAY = [
    ("<|doc|> lang=ja voice=noh_zen sub=zeami_16 id=replay\n問ふ。花とは何ぞや。\n答ふ。",
     "秘すれば花なり。秘せずは花なるべからず。時節を失はずして人の心を驚かす、これまことの花なり。\n"),
    ("<|doc|> lang=ja voice=noh_zen sub=zeami_16 id=replay\n問ふ。老いて後の藝はいかにあるべきか。\n答ふ。",
     "老木に花の咲くが如し。若き勢ひを捨て、少なき動きのうちに深き心を残すべし。\n"),
    ("<|doc|> lang=ja voice=noh_zen sub=zeami_16 id=replay\n問ふ。幽玄の境地とはいかなるものか。\n答ふ。",
     "ただ美しく柔和なる體、言葉の優しき姿、月夜の薄雲の如く余情を残すを幽玄といふ。\n"),
    ("<|doc|> lang=ja voice=noh_zen sub=zeami_16 id=replay\n問ふ。夢と現の境はいづこにあるや。\n答ふ。",
     "醒むれば夢も現も跡なし。ただ一夜の松風のみ耳に残りて、心のうちに澄み渡るなり。\n"),
]


def build_training_examples(shade: str, seed: int = 42) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    if shade == "zhaohun":
        hdr = "<|doc|> lang=zh date=960..1279 id=world_walk source=kanripo punct=judou genre=dialogue\n"
        for q, ans, zid in ZHAOHUN_SCENARIOS:
            tag = ZONE_TAGS[shade][zid]
            rows.append({"prompt": f"{hdr}{q}\n答曰。", "target": f"{ans} {tag}\n", "kind": "walk", "zone": zid})
        replay = load_replay_samples("zhaohun", max_samples=10, seed=seed)
        for r in replay:
            rows.append({"prompt": r["prompt"], "target": r["target"][:480], "kind": "replay", "zone": ""})
    elif shade == "mugen":
        hdr = "<|doc|> lang=ja voice=noh_zen sub=zeami_16 id=world_walk\n"
        for q, ans, zid in MUGEN_SCENARIOS:
            tag = ZONE_TAGS[shade][zid]
            rows.append({"prompt": f"{hdr}{q}\n答ふ。", "target": f"{ans} {tag}\n", "kind": "walk", "zone": zid})
        for p, t in MUGEN_REPLAY:
            rows.append({"prompt": p, "target": t, "kind": "replay", "zone": ""})
    elif shade == "eidolon":
        hdr = "<|doc|> lang=grc date=-400..-350 id=world_walk source=perseus-greek genre=dialogue\n"
        for q, ans, zid in EIDOLON_SCENARIOS:
            tag = ZONE_TAGS[shade][zid]
            rows.append({"prompt": f"{hdr}{q}\nΣΩ. ", "target": f"{ans} {tag}\n", "kind": "walk", "zone": zid})
        replay = load_replay_samples("eidolon", max_samples=6, seed=seed)
        for r in replay:
            rows.append({"prompt": r["prompt"], "target": r["target"][:480], "kind": "replay", "zone": ""})
    else:
        raise ValueError(f"Unsupported shade: {shade}")
    return rows


def train_walker(
    shade: str,
    out_root: Path = Path(".afterlife"),
    epochs: int = 4,
    lr: float = 2.0e-4,
    rank: int = 8,
    seed: int = 42,
) -> dict[str, Any]:
    t0 = time.time()
    device = detect_device()
    model_path = DEFAULT_MODELS[shade]
    save_dir = out_root / shade / "walker_lora"
    save_dir.mkdir(parents=True, exist_ok=True)

    rows = build_training_examples(shade, seed=seed)
    n_walk = sum(1 for r in rows if r["kind"] == "walk")
    n_rep = sum(1 for r in rows if r["kind"] == "replay")
    print(f"[{shade}] Training reversible Walker LoRA on {device}: {n_walk} walk + {n_rep} replay rows, {epochs} epochs", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(model_path)
    dtype = torch.float32 if (device != "cuda") else torch.bfloat16
    base = AutoModelForCausalLM.from_pretrained(model_path, dtype=dtype).to(device)
    base.config.use_cache = False

    # Target attention + MLP projections (in Qwen3.5 DeltaNet hybrid, MLP projections cover all 24 layers)
    target_modules = (
        ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
        if shade == "mugen"
        else ["q_proj", "k_proj", "v_proj", "o_proj"]
    )
    cfg = LoraConfig(
        r=rank,
        lora_alpha=rank * 2,
        lora_dropout=0.05,
        target_modules=target_modules,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(base, cfg)
    model.train()

    # Pre-tokenize
    encoded: list[tuple[torch.Tensor, int]] = []
    for r in rows:
        p_ids = tokenizer.encode(r["prompt"], add_special_tokens=False)
        t_ids = tokenizer.encode(r["target"], add_special_tokens=False)
        if not t_ids:
            continue
        full = (p_ids + t_ids)[:512]
        p_len = min(len(p_ids), len(full) - 1)
        if p_len <= 0:
            continue
        encoded.append((torch.tensor([full], dtype=torch.long, device=device), p_len))

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    rng = random.Random(seed)
    losses: list[float] = []
    for ep in range(epochs):
        rng.shuffle(encoded)
        ep_loss = 0.0
        for x, p_len in encoded:
            opt.zero_grad(set_to_none=True)
            logits = model(input_ids=x).logits
            # Loss strictly on completion tokens (prompt masked out)
            shift_logits = logits[0, p_len - 1 : -1, :].float()
            shift_labels = x[0, p_len:]
            loss = F.cross_entropy(shift_logits, shift_labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            ep_loss += float(loss.item())
        avg = ep_loss / max(1, len(encoded))
        losses.append(round(avg, 4))
        print(f"  epoch {ep + 1}/{epochs}: loss={avg:.4f}", flush=True)

    model.eval()
    # Quick held-out tag emission verification on 3 unseen prompts
    test_prompts = {
        "zhaohun": [
            ("<|doc|> lang=zh date=960..1279 id=world_walk source=kanripo punct=judou genre=dialogue\n問曰。明月映湖。白鶴飛於水榭之上。先生今欲何往。\n答曰。", "heart_of_the_lake"),
            ("<|doc|> lang=zh date=960..1279 id=world_walk source=kanripo punct=judou genre=dialogue\n問曰。青竹搖風。茶爐初沸。先生欲歸東亭否。\n答曰。", "song_pavilion"),
        ],
        "mugen": [
            ("<|doc|> lang=ja voice=noh_zen sub=zeami_16 id=world_walk\n問ふ。霧深き湖の面に月浮かび、白鶴舞ふ。いづこへ歩み給ふ。\n答ふ。", "heart_of_the_lake"),
            ("<|doc|> lang=ja voice=noh_zen sub=zeami_16 id=world_walk\n問ふ。紅葉散る檜の舞台にて笛の音聞こゆ。いづこへ赴き給ふ。\n答ふ。", "mugen_stage"),
        ],
        "eidolon": [
            ("<|doc|> lang=grc date=-400..-350 id=world_walk source=perseus-greek genre=dialogue\nΦΑΙ. Ἐπὶ τῆς λίμνης ἡ σελήνη φαίνει καὶ γέρανοι πέτονται. ποῖ πορεύῃ;\nΣΩ. ", "heart_of_the_lake"),
            ("<|doc|> lang=grc date=-400..-350 id=world_walk source=perseus-greek genre=dialogue\nΦΑΙ. Ὑπὸ ταῖς ἐλαίαις παρὰ τῇ στοᾷ ξένος περιμένει. ποῖ βαδίζεις;\nΣΩ. ", "athens_terrace"),
        ],
    }[shade]

    nl = tokenizer.encode("\n", add_special_tokens=False)[-1]
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    checks = []
    with torch.no_grad():
        for tp, expected in test_prompts:
            ids = tokenizer(tp, return_tensors="pt", add_special_tokens=False).input_ids.to(device)
            out = model.generate(
                ids,
                max_new_tokens=90,
                do_sample=False,
                repetition_penalty=1.12,
                eos_token_id=[nl, tokenizer.eos_token_id],
                pad_token_id=pad,
            )
            gen = tokenizer.decode(out[0][ids.shape[1] :], skip_special_tokens=True).split("\n")[0].strip()
            parsed_zone, clean_reply = parse_walk_tag(shade, gen)
            checks.append({"expected": expected, "parsed": parsed_zone, "raw": gen, "clean": clean_reply})
            print(f"  verify expected={expected} parsed={parsed_zone} :: {gen}", flush=True)

    model.save_pretrained(str(save_dir))
    manifest = {
        "shade": shade,
        "base_model": model_path,
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "rank": rank,
        "target_modules": target_modules,
        "epochs": epochs,
        "lr": lr,
        "walk_rows": n_walk,
        "replay_rows": n_rep,
        "losses": losses,
        "checks": checks,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (save_dir / "walker_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    del model, base, opt
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description="Train reversible period-pure Walker LoRAs for Symposion World.")
    ap.add_argument("--shades", nargs="+", default=["zhaohun", "mugen", "eidolon"], choices=["zhaohun", "mugen", "eidolon"])
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2.0e-4)
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--out-root", type=Path, default=Path(".afterlife"))
    args = ap.parse_args()

    for sh in args.shades:
        train_walker(sh, out_root=args.out_root, epochs=args.epochs, lr=args.lr, rank=args.rank)


if __name__ == "__main__":
    main()
