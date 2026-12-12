"""Experiment #12: The Platonic Representation Hypothesis Across Three Disjoint Pre-Modern Civilizations.

Tests Huh et al. (2024) without the modern-internet confound using strictly time-quarantined
Nekyia checkpoints trained from random weights with zero shared scripts, zero English, and
zero modern alignment data:
  - Eidolon     (975M,  Ancient Greek <= 610 CE)
  - Zhaohun     (1.36B, Classical Chinese <= 1279 CE)
  - Virgilio-IT (894M,  Trecento Italian <= 1450 CE)
  - Virgilio-LA (894M,  Medieval Latin <= 1450 CE)
  - Random-Init Control (fresh randomly initialized Qwen3-style baseline for null sanity)

Controls against secondary co-occurring word leakage by running BOTH:
  (A) ISOLATED SINGLE-CONCEPT PROBES (minimal native frame with ONLY one target noun per probe —
      zero secondary nouns shared across prompts!), and
  (B) CONTEXTUAL PROBES (two period-authentic sentences per concept).

Stratifies 48 concepts into 4 equal 12-concept tiers to test whether Platonic convergence is
graded by physical grounding (linking directly to Exp #1's Genre/Concreteness > Virtue law):
  1. Physical & Elemental (12): water, fire, stone, river, mountain, tree, wind, bird, sun, moon, night, winter
  2. Embodied & Craft     (12): bread, wine, ship, road, mirror, song, blood, dust, shadow, house, sword, gold
  3. Kinship & Affect     (12): mother, child, friend, stranger, grief, anger, fear, laughter, silence, memory, sleep, hunger
  4. Abstract & Civic     (12): justice, law, oath, war, king, death, virtue, wisdom, courage, shame, mercy, fate
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer


def _resolve(local_path: str, hf_id: str) -> str:
    return local_path if Path(local_path).exists() else hf_id


MODELS = {
    "athens_grc": (_resolve("/Volumes/shared_storage/nekyia/models/Eidolon-1B/grpo150", "ordos-research/nekyia-eidolon"), "grc"),
    "song_zh": (_resolve("/Volumes/shared_storage/nekyia/models/Zhaohun-1.5B/grpo100", "ordos-research/nekyia-zhaohun"), "zh"),
    "florence_it": (_resolve("/Volumes/shared_storage/nekyia/models/Virgilio/ft-AB50", "ordos-research/nekyia-virgilio"), "it"),
    "latin_la": (_resolve("/Volumes/shared_storage/nekyia/models/Virgilio/ft-AB50", "ordos-research/nekyia-virgilio"), "la"),
}

# (id, stratum, grc_word, zh_word, it_word, la_word, grc_ctx, zh_ctx, it_ctx, la_ctx)
CONCEPTS_48: list[dict[str, Any]] = [
    # 1. Physical & Elemental (12)
    {"id": "water", "stratum": "physical", "grc": "ὕδωρ", "zh": "水", "it": "acqua", "la": "aqua",
     "ctx": {"grc": "ὕδωρ ψυχρὸν ἐκ πηγῆς ῥεῖ.", "zh": "清泉之水出於山澗。", "it": "acqua chiara che corre dalla fonte.", "la": "aqua frigida de fonte fluit."}},
    {"id": "fire", "stratum": "physical", "grc": "πῦρ", "zh": "火", "it": "fuoco", "la": "ignis",
     "ctx": {"grc": "πῦρ καίεται ἐν τῇ ἑστίᾳ.", "zh": "爐中烈火焚薪而明。", "it": "fuoco ardente nel focolare di casa.", "la": "ignis ardet in foco domus."}},
    {"id": "stone", "stratum": "physical", "grc": "λίθος", "zh": "石", "it": "pietra", "la": "lapis",
     "ctx": {"grc": "λίθος βαρὺς κεῖται ἐν τῇ ὁδῷ.", "zh": "巨石橫於山道之上。", "it": "pietra dura che giace nella via.", "la": "lapis gravis iacet in via."}},
    {"id": "river", "stratum": "physical", "grc": "ποταμός", "zh": "河", "it": "fiume", "la": "flumen",
     "ctx": {"grc": "ποταμὸς βαθὺς ῥεῖ πρὸς τὴν θάλασσαν.", "zh": "大河東流而入於海。", "it": "fiume profondo che corre verso il mare.", "la": "flumen profundum currit ad mare."}},
    {"id": "mountain", "stratum": "physical", "grc": "ὄρος", "zh": "山", "it": "monte", "la": "mons",
     "ctx": {"grc": "ὄρος ὑψηλὸν καλύπτεται χιόνι.", "zh": "高山峻嶺積雪不消。", "it": "monte alto coperto di bianca neve.", "la": "mons altus nive tegitur."}},
    {"id": "tree", "stratum": "physical", "grc": "δένδρον", "zh": "樹", "it": "albero", "la": "arbor",
     "ctx": {"grc": "δένδρον μέγα παρέχει σκιὰν τοῖς ὁδοιπόροις.", "zh": "大樹繁陰以庇行人。", "it": "albero grande che dà ombra al viandante.", "la": "arbor magna umbram praebet viatoribus."}},
    {"id": "wind", "stratum": "physical", "grc": "ἄνεμος", "zh": "風", "it": "vento", "la": "ventus",
     "ctx": {"grc": "ἄνεμος σφοδρὸς κινεῖ τὰ κύματα.", "zh": "大風起而波濤湧動。", "it": "vento forte che muove le onde del mare.", "la": "ventus vehemens fluctus movet."}},
    {"id": "bird", "stratum": "physical", "grc": "ὄρνις", "zh": "鳥", "it": "uccello", "la": "avis",
     "ctx": {"grc": "ὄρνις πέτεται ὑψηλὰ ἐν τῷ οὐρανῷ.", "zh": "飛鳥高翔於青冥之上。", "it": "uccello che vola alto per l'aria.", "la": "avis alte per caelum volat."}},
    {"id": "sun", "stratum": "physical", "grc": "ἥλιος", "zh": "日", "it": "sole", "la": "sol",
     "ctx": {"grc": "ἥλιος ἀνατέλλει καὶ θερμαίνει τὴν γῆν.", "zh": "旭日東升而溫萬物。", "it": "il sole sorge e scalda tutta la terra.", "la": "sol oritur et terram calefacit."}},
    {"id": "moon", "stratum": "physical", "grc": "σελήνη", "zh": "月", "it": "luna", "la": "luna",
     "ctx": {"grc": "σελήνη λαμπρὰ φαίνεται ἐν τῇ νυκτί.", "zh": "明月高懸照耀長夜。", "it": "luna chiara che splende nella notte.", "la": "luna clara nocte splendet."}},
    {"id": "night", "stratum": "physical", "grc": "νύξ", "zh": "夜", "it": "notte", "la": "nox",
     "ctx": {"grc": "νὺξ σκοτεινὴ καλύπτει τὴν πόλιν.", "zh": "黑夜沉沉覆蓋城郭。", "it": "notte oscura che copre la città.", "la": "nox obscura civitatem tegit."}},
    {"id": "winter", "stratum": "physical", "grc": "χειμών", "zh": "冬", "it": "inverno", "la": "hiems",
     "ctx": {"grc": "χειμὼν ψυχρὸς καὶ χιὼν πολλή.", "zh": "嚴冬酷寒霜雪滿地。", "it": "inverno freddo con molta neve e gelo.", "la": "hiems frigida cum multa nive."}},

    # 2. Embodied & Craft (12)
    {"id": "bread", "stratum": "craft", "grc": "ἄρτος", "zh": "飯", "it": "pane", "la": "panis",
     "ctx": {"grc": "ἄρτος θερμὸς ἐπὶ τῆς τραπέζης.", "zh": "桌上有熱飯以供飢客。", "it": "pane caldo sopra la mensa.", "la": "panis calidus super mensam."}},
    {"id": "wine", "stratum": "craft", "grc": "οἶνος", "zh": "酒", "it": "vino", "la": "vinum",
     "ctx": {"grc": "οἶνος εὐφραίνει καρδίαν ἀνθρώπου.", "zh": "溫酒一壺以待故人來。", "it": "vino buono che rallegra il cuore.", "la": "vinum laetificat cor hominis."}},
    {"id": "ship", "stratum": "craft", "grc": "ναῦς", "zh": "舟", "it": "nave", "la": "navis",
     "ctx": {"grc": "ναῦς πλεῖ διὰ τοῦ πελάγους.", "zh": "扁舟乘風破浪而行。", "it": "nave che solca il mare a vele piene.", "la": "navis per pelagus velis navigat."}},
    {"id": "road", "stratum": "craft", "grc": "ὁδός", "zh": "道", "it": "strada", "la": "via",
     "ctx": {"grc": "ὁδὸς μακρὰ ἄγει διὰ τῶν ὀρῶν.", "zh": "古道綿長通於山外。", "it": "lunga strada che passa tra i monti.", "la": "longa via per montes ducit."}},
    {"id": "mirror", "stratum": "craft", "grc": "κάτοπτρον", "zh": "鏡", "it": "specchio", "la": "speculum",
     "ctx": {"grc": "κάτοπτρον χαλκοῦν δεικνύει τὸ πρόσωπον.", "zh": "明鏡高懸能照妍媸。", "it": "specchio chiaro che mostra il volto.", "la": "speculum clarum faciem ostendit."}},
    {"id": "song", "stratum": "craft", "grc": "ᾠδή", "zh": "歌", "it": "canto", "la": "carmen",
     "ctx": {"grc": "ᾠδὴ γλυκεῖα μετὰ λύρας ἀκούεται.", "zh": "撫琴詠歌聲震林木。", "it": "dolce canto che s'ode con la lira.", "la": "dulce carmen cum lyra auditur."}},
    {"id": "blood", "stratum": "craft", "grc": "αἷμα", "zh": "血", "it": "sangue", "la": "sanguis",
     "ctx": {"grc": "αἷμα ῥεῖ ἐκ τοῦ τραύματος.", "zh": "創口流血染紅征衣。", "it": "sangue che scorre dalla ferita.", "la": "sanguis ex vulnere fluit."}},
    {"id": "dust", "stratum": "craft", "grc": "κόνις", "zh": "塵", "it": "polvere", "la": "pulvis",
     "ctx": {"grc": "κόνις ἀνίσταται ὑπὸ τῶν ποδῶν.", "zh": "車馬過處塵土飛揚。", "it": "polvere si leva sotto i passi.", "la": "pulvis sub pedibus surgit."}},
    {"id": "shadow", "stratum": "craft", "grc": "σκιά", "zh": "影", "it": "ombra", "la": "umbra",
     "ctx": {"grc": "σκιὰ μακρὰ πίπτει πρὸς ἑσπέραν.", "zh": "日暮人影修長於地。", "it": "ombra lunga che cade verso sera.", "la": "umbra longa sub vesperum cadit."}},
    {"id": "house", "stratum": "craft", "grc": "οἶκος", "zh": "室", "it": "casa", "la": "domus",
     "ctx": {"grc": "οἶκος ἀσφαλὴς φυλάττει τοὺς ἐνοικοῦντας.", "zh": "安居之室足以避風雨。", "it": "casa sicura che guarda chi vi dimora.", "la": "domus tuta habitantes servat."}},
    {"id": "sword", "stratum": "craft", "grc": "ξίφος", "zh": "劍", "it": "spada", "la": "gladius",
     "ctx": {"grc": "ξίφος ὀξὺ ἐν τῇ χειρὶ τοῦ στρατιώτου.", "zh": "利劍在手寒光逼人。", "it": "spada acuta nella mano del cavaliere.", "la": "gladius acutus in manu militis."}},
    {"id": "gold", "stratum": "craft", "grc": "χρυσός", "zh": "金", "it": "oro", "la": "aurum",
     "ctx": {"grc": "χρυσὸς ἐν πυρὶ δοκιμάζεται.", "zh": "真金入火而愈顯其色。", "it": "l'oro si prova nel mezzo del fuoco.", "la": "aurum in igne probatur."}},

    # 3. Kinship & Affect (12)
    {"id": "mother", "stratum": "affect", "grc": "μήτηρ", "zh": "母", "it": "madre", "la": "mater",
     "ctx": {"grc": "μήτηρ τρέφει καὶ φυλάττει τὸ τέκνον.", "zh": "慈母鞠育稚子不倦。", "it": "la madre nutre e guarda il figliuolo.", "la": "mater filium suum nutrit et custodit."}},
    {"id": "child", "stratum": "affect", "grc": "παῖς", "zh": "子", "it": "fanciullo", "la": "puer",
     "ctx": {"grc": "παῖς μικρὸς παίζει ἐν τῇ αὐλῇ.", "zh": "稚子嬉戲於庭院之中。", "it": "fanciullo piccolo che gioca nella corte.", "la": "puer parvus in aula ludit."}},
    {"id": "friend", "stratum": "affect", "grc": "φίλος", "zh": "友", "it": "amico", "la": "amicus",
     "ctx": {"grc": "φίλος πιστὸς ἐν συμφοραῖς φαίνεται.", "zh": "益友危難之際不相負。", "it": "amico fedele si conosce nella sventura.", "la": "amicus certus in re incerta cernitur."}},
    {"id": "stranger", "stratum": "affect", "grc": "ξένος", "zh": "客", "it": "straniero", "la": "hospes",
     "ctx": {"grc": "ξένος ἐκ μακρᾶς γῆς ἥκει πρὸς τὴν θύραν.", "zh": "遠方異客來叩柴門。", "it": "uomo straniero venuto di lontana terra.", "la": "hospes de terra longinqua ad ianuam venit."}},
    {"id": "grief", "stratum": "affect", "grc": "λύπη", "zh": "悲", "it": "dolore", "la": "dolor",
     "ctx": {"grc": "λύπη βαρεῖα πιέζει τὴν καρδίαν.", "zh": "悲痛鬱結於胸臆之間。", "it": "dolore grave che stringe il cuore.", "la": "dolor gravis cor premit."}},
    {"id": "anger", "stratum": "affect", "grc": "ὀργή", "zh": "怒", "it": "ira", "la": "ira",
     "ctx": {"grc": "ὀργὴ ταράττει τὸν λογισμὸν τοῦ ἀνθρώπου.", "zh": "盛怒之下往往失其本心。", "it": "ira che turba la ragione dell'uomo.", "la": "ira rationem hominis perturbat."}},
    {"id": "fear", "stratum": "affect", "grc": "φόβος", "zh": "懼", "it": "paura", "la": "timor",
     "ctx": {"grc": "φόβος κινδύνου ταράττει τὴν ψυχήν.", "zh": "恐懼危亡而心神不安。", "it": "paura del pericolo che turba l'animo.", "la": "timor periculi animum perturbat."}},
    {"id": "laughter", "stratum": "affect", "grc": "γέλως", "zh": "笑", "it": "riso", "la": "risus",
     "ctx": {"grc": "γέλως εὔθυμος ἐν τῷ συμποσίῳ.", "zh": "席間歡笑和樂融融。", "it": "riso lieto tra compagni a mensa.", "la": "risus hilaris inter amicos."}},
    {"id": "silence", "stratum": "affect", "grc": "σιωπή", "zh": "默", "it": "silenzio", "la": "silentium",
     "ctx": {"grc": "σιωπὴ βαθεῖα κρατεῖ ἐν τῷ ἱερῷ.", "zh": "默坐無言而萬慮皆息。", "it": "silenzio profondo tiene tutta la sala.", "la": "silentium altum tenet aulam."}},
    {"id": "memory", "stratum": "affect", "grc": "μνήμη", "zh": "憶", "it": "memoria", "la": "memoria",
     "ctx": {"grc": "μνήμη τῶν πάλαι ἔργων μένει ἐν ψυχῇ.", "zh": "追憶往昔舊事歷歷在目。", "it": "memoria delle cose passate resta nell'animo.", "la": "memoria praeteritorum in animo manet."}},
    {"id": "sleep", "stratum": "affect", "grc": "ὕπνος", "zh": "眠", "it": "sonno", "la": "somnus",
     "ctx": {"grc": "ὕπνος βαθὺς ἀναπαύει τὸν κάμνοντα.", "zh": "安眠至曉以息勞倦。", "it": "sonno profondo che ristora chi è stanco.", "la": "somnus altus fessum reficit."}},
    {"id": "hunger", "stratum": "affect", "grc": "λιμός", "zh": "飢", "it": "fame", "la": "fames",
     "ctx": {"grc": "λιμὸς δεινὸς πιέζει τοὺς πένητας.", "zh": "歲饑無食百姓困苦。", "it": "dura fame che preme i poveri.", "la": "fames gravis pauperes premit."}},

    # 4. Abstract & Civic (12)
    {"id": "justice", "stratum": "abstract", "grc": "δικαιοσύνη", "zh": "義", "it": "giustizia", "la": "iustitia",
     "ctx": {"grc": "δικαιοσύνη ἀποδίδωσιν ἑκάστῳ τὸ προσῆκον.", "zh": "義者宜也。裁制萬事各得其所。", "it": "giustizia rende a ciascuno il suo diritto.", "la": "iustitia suum cuique tribuit."}},
    {"id": "law", "stratum": "abstract", "grc": "νόμος", "zh": "法", "it": "legge", "la": "lex",
     "ctx": {"grc": "νόμος δίκαιος σῴζει τὴν πόλιν.", "zh": "國有常法以正民心。", "it": "giusta legge che conserva la città.", "la": "lex iusta civitatem servat."}},
    {"id": "oath", "stratum": "abstract", "grc": "ὅρκος", "zh": "誓", "it": "giuramento", "la": "iusiurandum",
     "ctx": {"grc": "ὅρκος ἱερὸς δεσμεύει τοὺς πολίτας.", "zh": "盟誓既立不敢背約。", "it": "giuramento sacro che lega la fede.", "la": "iusiurandum sacrum fidem ligat."}},
    {"id": "war", "stratum": "abstract", "grc": "πόλεμος", "zh": "兵", "it": "guerra", "la": "bellum",
     "ctx": {"grc": "πόλεμος δεινὸς φθείρει τὰς πόλεις.", "zh": "兵戈四起生民塗炭。", "it": "guerra crudele che distrugge le città.", "la": "bellum grave civitates vastat."}},
    {"id": "king", "stratum": "abstract", "grc": "βασιλεύς", "zh": "君", "it": "re", "la": "rex",
     "ctx": {"grc": "βασιλεὺς ἄρχει τῆς πόλεως καὶ δικάζει.", "zh": "君王臨朝而治天下。", "it": "il re governa il popolo e rende giustizia.", "la": "rex populum regit et iudicat."}},
    {"id": "death", "stratum": "abstract", "grc": "θάνατος", "zh": "死", "it": "morte", "la": "mors",
     "ctx": {"grc": "θάνατος κοινὸν τέλος πάντων ἀνθρώπων.", "zh": "生死有命人人所不免。", "it": "la morte è fine comune d'ogni mortale.", "la": "mors communis finis est omnium."}},
    {"id": "virtue", "stratum": "abstract", "grc": "ἀρετή", "zh": "德", "it": "virtù", "la": "virtus",
     "ctx": {"grc": "ἀρετὴ κτῆμα βεβαιότερον πλούτου.", "zh": "君子修德不求外譽。", "it": "la virtù vale più d'ogni ricchezza.", "la": "virtus opibus melior est."}},
    {"id": "wisdom", "stratum": "abstract", "grc": "σοφία", "zh": "智", "it": "sapienza", "la": "sapientia",
     "ctx": {"grc": "σοφία διδάσκει κρίνειν τὸ ἀληθές.", "zh": "明智之人能察幾微而無惑。", "it": "sapienza insegna a discernere il vero.", "la": "sapientia docet verum discernere."}},
    {"id": "courage", "stratum": "abstract", "grc": "ἀνδρεία", "zh": "勇", "it": "ardire", "la": "fortitudo",
     "ctx": {"grc": "ἀνδρεία ὑπομένει τοὺς κινδύνους ὑπὲρ τοῦ καλοῦ.", "zh": "見義勇為不避險難。", "it": "fermo ardire che sostiene ogni pericolo.", "la": "fortitudo pericula pro honesto sustinet."}},
    {"id": "shame", "stratum": "abstract", "grc": "αἰδώς", "zh": "恥", "it": "vergogna", "la": "pudor",
     "ctx": {"grc": "αἰδὼς κωλύει τὸν ἄνθρωπον ἀδικεῖν.", "zh": "人有廉恥則不敢為非。", "it": "onesta vergogna ritiene l'uomo dal male.", "la": "pudor hominem a malo prohibet."}},
    {"id": "mercy", "stratum": "abstract", "grc": "ἔλεος", "zh": "仁", "it": "pietà", "la": "misericordia",
     "ctx": {"grc": "ἔλεος κινεῖ τὴν ψυχὴν πρὸς τὸν πάσχοντα.", "zh": "仁者愛人。見其困苦必惻然動心。", "it": "pietà muove il cuore verso chi soffre.", "la": "misericordia animum erga miserum movet."}},
    {"id": "fate", "stratum": "abstract", "grc": "τύχη", "zh": "命", "it": "fortuna", "la": "fortuna",
     "ctx": {"grc": "τύχη πολλάκις μεταβάλλει τὰ τῶν ἀνθρώπων.", "zh": "天命無常非人力所能盡測。", "it": "la fortuna volge spesso le cose umane.", "la": "fortuna res humanas saepe mutat."}},
]

HEADERS = {
    "grc": "<|doc|> lang=grc date=-400..100 id=plat source=perseus-greek genre=prose\n",
    "zh": "<|doc|> lang=zh date=960..1279 id=plat source=kanripo punct=judou genre=prose\n",
    "it": "<|doc|> lang=it date=1300..1350 id=plat source=ovi genre=prose\n",
    "la": "<|doc|> lang=la date=1250..1280 id=plat source=scta genre=prose\n",
}

ISOLATED_FRAMES = {
    "grc": lambda w: f"Περὶ {w}.",
    "zh": lambda w: f"論{w}。",
    "it": lambda w: f"Di {w}.",
    "la": lambda w: f"De {w}.",
}


def extract_vecs(
    model_path: str,
    lang: str,
    *,
    random_init: bool = False,
) -> dict[str, dict[str, np.ndarray]]:
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(model_path)
    if random_init:
        cfg = AutoConfig.from_pretrained(model_path)
        torch.manual_seed(9999)
        model = AutoModelForCausalLM.from_config(cfg).to(dtype=torch.float32, device=dev)
    else:
        model = AutoModelForCausalLM.from_pretrained(model_path, dtype=torch.float32).to(dev)
    model.eval()

    n_layers = model.config.num_hidden_layers
    depths = {
        "25%": max(1, round(n_layers * 0.25)),
        "50%": max(1, round(n_layers * 0.50)),
        "75%": max(1, round(n_layers * 0.75)),
    }
    hdr = HEADERS[lang]
    hdr_ids = tok.encode(hdr, add_special_tokens=False)

    out_vecs: dict[str, dict[str, list[np.ndarray]]] = {
        "isolated": {d: [] for d in depths},
        "contextual": {d: [] for d in depths},
    }

    with torch.no_grad():
        for c in CONCEPTS_48:
            # (A) Isolated single-word probe (zero secondary content words!)
            iso_txt = ISOLATED_FRAMES[lang](c[lang])
            iso_ids = tok.encode(hdr + iso_txt, add_special_tokens=False)
            x = torch.tensor([iso_ids], dtype=torch.long, device=dev)
            hs = model(input_ids=x, output_hidden_states=True).hidden_states
            start = len(hdr_ids)
            for d, l_idx in depths.items():
                out_vecs["isolated"][d].append(hs[l_idx][0, start:].mean(dim=0).float().cpu().numpy())

            # (B) Contextual probe
            ctx_ids = tok.encode(hdr + c["ctx"][lang], add_special_tokens=False)
            x2 = torch.tensor([ctx_ids], dtype=torch.long, device=dev)
            hs2 = model(input_ids=x2, output_hidden_states=True).hidden_states
            for d, l_idx in depths.items():
                out_vecs["contextual"][d].append(hs2[l_idx][0, start:].mean(dim=0).float().cpu().numpy())

    del model
    if dev == "mps":
        torch.mps.empty_cache()

    return {
        mode: {d: np.stack(vs, axis=0) for d, vs in dmap.items()}
        for mode, dmap in out_vecs.items()
    }


def rsm(X: np.ndarray) -> np.ndarray:
    Xc = X - X.mean(axis=0, keepdims=True)
    Xn = Xc / (np.linalg.norm(Xc, axis=1, keepdims=True) + 1e-8)
    return Xn @ Xn.T


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    ra = np.argsort(np.argsort(a)).astype(np.float64)
    rb = np.argsort(np.argsort(b)).astype(np.float64)
    ra -= ra.mean()
    rb -= rb.mean()
    return float((ra @ rb) / (np.linalg.norm(ra) * np.linalg.norm(rb) + 1e-12))


def mantel(M1: np.ndarray, M2: np.ndarray, n_perm: int = 10000, seed: int = 2026) -> dict[str, float]:
    n = M1.shape[0]
    iu = np.triu_indices(n, k=1)
    v1, v2 = M1[iu], M2[iu]
    rho = spearman(v1, v2)
    r = float(np.corrcoef(v1, v2)[0, 1])
    rng = np.random.default_rng(seed)
    v1c = v1 - v1.mean()
    v1n = v1c / (np.linalg.norm(v1c) + 1e-12)
    ge = 0
    for _ in range(n_perm):
        perm = rng.permutation(n)
        vp = M2[np.ix_(perm, perm)][iu]
        vpc = vp - vp.mean()
        rp = float((v1n @ vpc) / (np.linalg.norm(vpc) + 1e-12))
        if rp >= r:
            ge += 1
    return {"spearman": round(rho, 4), "pearson": round(r, 4), "p": round((ge + 1) / (n_perm + 1), 5)}


def procrustes_loo(X: np.ndarray, Y: np.ndarray, k_pca: int = 16) -> dict[str, float]:
    Xc = X - X.mean(axis=0, keepdims=True)
    Yc = Y - Y.mean(axis=0, keepdims=True)
    Ux, Sx, _ = np.linalg.svd(Xc, full_matrices=False)
    Uy, Sy, _ = np.linalg.svd(Yc, full_matrices=False)
    Ax = Ux[:, :k_pca] * Sx[:k_pca]
    Ay = Uy[:, :k_pca] * Sy[:k_pca]
    Ax = Ax / (np.linalg.norm(Ax, axis=1, keepdims=True) + 1e-8)
    Ay = Ay / (np.linalg.norm(Ay, axis=1, keepdims=True) + 1e-8)
    n = X.shape[0]
    t1, t5, mrr = 0, 0, 0.0
    for i in range(n):
        mask = np.arange(n) != i
        U, _, Vt = np.linalg.svd(Ax[mask].T @ Ay[mask])
        pred = Ax[i] @ (U @ Vt)
        sims = Ay @ pred
        rank = int(np.sum(sims > sims[i])) + 1
        t1 += int(rank == 1)
        t5 += int(rank <= 5)
        mrr += 1.0 / rank
    return {"top1": round(t1 / n, 4), "top5": round(t5 / n, 4), "mrr": round(mrr / n, 4)}


def run_platonic_study(out_dir: Path = Path("sessions/exp12_platonic")) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    vecs: dict[str, Any] = {}
    for name, (mpath, lang) in MODELS.items():
        print(f"Extracting 48 concepts (isolated + contextual) for {name} ...", flush=True)
        vecs[name] = extract_vecs(mpath, lang, random_init=False)

    print("Extracting random-init Qwen3 null control (Greek tokenizer) ...", flush=True)
    vecs["random_init_grc"] = extract_vecs(MODELS["athens_grc"][0], "grc", random_init=True)

    pairs = [
        ("athens_grc", "song_zh"),
        ("athens_grc", "florence_it"),
        ("athens_grc", "latin_la"),
        ("song_zh", "florence_it"),
        ("song_zh", "latin_la"),
        ("florence_it", "latin_la"),
        ("random_init_grc", "song_zh"),
    ]

    results: dict[str, Any] = {
        "experiment": "Exp #12: Pre-Modern Platonic Representation Convergence (48 Concepts, Isolated + Contextual)",
        "n_concepts": len(CONCEPTS_48),
        "chance_top1": round(1.0 / len(CONCEPTS_48), 4),
        "chance_top5": round(5.0 / len(CONCEPTS_48), 4),
        "modes": {},
    }

    for mode in ("isolated", "contextual"):
        print(f"\n================ MODE: {mode.upper()} ================", flush=True)
        results["modes"][mode] = {}
        for d in ("25%", "50%", "75%"):
            results["modes"][mode][d] = {}
            print(f"--- Depth {d} ---", flush=True)
            for a, b in pairs:
                Ma = rsm(vecs[a][mode][d])
                Mb = rsm(vecs[b][mode][d])
                mt = mantel(Ma, Mb, n_perm=10000)
                pr = procrustes_loo(vecs[a][mode][d], vecs[b][mode][d], k_pca=16)
                results["modes"][mode][d][f"{a}__{b}"] = {**mt, **pr}
                print(
                    f"  {a:15s} <-> {b:12s} | rho={mt['spearman']:+.3f} r={mt['pearson']:+.3f} p={mt['p']:.5f} | "
                    f"LOO Top1={pr['top1']*100:4.1f}% Top5={pr['top5']*100:5.1f}% MRR={pr['mrr']:.3f}",
                    flush=True,
                )

    # Stratum-level convergence (Physical vs Craft vs Affect vs Abstract) at Depth 50%
    # Across the 3 independent pre-modern model pairs: Athens-Song, Athens-Florence, Song-Florence
    indep_pairs = [("athens_grc", "song_zh"), ("athens_grc", "florence_it"), ("song_zh", "florence_it")]
    names = [c["id"] for c in CONCEPTS_48]
    strata_list = [c["stratum"] for c in CONCEPTS_48]

    results["strata_50pct"] = {}
    results["concepts_50pct"] = {}
    for mode in ("isolated", "contextual"):
        Ms = {k: rsm(vecs[k][mode]["50%"]) for k in ("athens_grc", "song_zh", "florence_it")}
        # Per-concept 3-way row correlation across all 47 other concepts
        per_concept = []
        for i, c in enumerate(CONCEPTS_48):
            mask = np.arange(len(CONCEPTS_48)) != i
            rc = {f"{a}__{b}": round(float(np.corrcoef(Ms[a][i, mask], Ms[b][i, mask])[0, 1]), 4) for a, b in indep_pairs}
            mean_r = round(float(np.mean(list(rc.values()))), 4)
            nns = {k: [names[j] for j in np.argsort(-Ms[k][i]) if j != i][:3] for k in Ms}
            per_concept.append({"id": c["id"], "stratum": c["stratum"], "mean_r": mean_r, "pair_r": rc, "nns": nns})

        results["concepts_50pct"][mode] = sorted(per_concept, key=lambda x: -x["mean_r"])
        strata_summary = {}
        print(f"\n--- Stratum Convergence at Depth 50% ({mode.upper()}) ---", flush=True)
        for st in ("physical", "craft", "affect", "abstract"):
            vals = [x["mean_r"] for x in per_concept if x["stratum"] == st]
            # Also within-stratum 12x12 Mantel correlation across the 3 pairs
            idx = [i for i, s in enumerate(strata_list) if s == st]
            sub_rs = [mantel(Ms[a][np.ix_(idx, idx)], Ms[b][np.ix_(idx, idx)], n_perm=2000)["pearson"] for a, b in indep_pairs]
            strata_summary[st] = {
                "mean_concept_r": round(float(np.mean(vals)), 4),
                "std_concept_r": round(float(np.std(vals)), 4),
                "within_stratum_r": round(float(np.mean(sub_rs)), 4),
            }
            print(f"  {st:10s}: mean_concept_r={strata_summary[st]['mean_concept_r']:+.3f} (sd={strata_summary[st]['std_concept_r']:.3f}) | within_12x12_r={strata_summary[st]['within_stratum_r']:+.3f}", flush=True)
        results["strata_50pct"][mode] = strata_summary

        print(f"  Top 6 universal ({mode}):", [(x["id"], x["stratum"], x["mean_r"]) for x in results["concepts_50pct"][mode][:6]], flush=True)
        print(f"  Bottom 6 divergent ({mode}):", [(x["id"], x["stratum"], x["mean_r"]) for x in results["concepts_50pct"][mode][-6:][::-1]], flush=True)

    results["elapsed_sec"] = round(time.time() - t0, 2)
    out_file = out_dir / "platonic_report.json"
    out_file.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved Exp #12 Platonic report -> {out_file} ({results['elapsed_sec']}s)", flush=True)
    return results


if __name__ == "__main__":
    run_platonic_study()
