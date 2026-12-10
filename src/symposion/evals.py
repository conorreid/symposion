"""Evaluation & quarantine probe suite for Symposion shades (base vs. steered vs. Afterlife LoRA).

Checks:
1. Temporal quarantine probes (8 pre-610 Greek probes for Eidolon; 10 pre-1279 Chinese probes for Zhaohun)
2. Linguistic purity checks (zero anachronisms, zero Latin/digits, proper orthography)
3. Relational / ren (仁) probe battery — grief, hospitality to a stranger, admitting ignorance,
   a child's wonder, gentle disagreement — recorded side-by-side for human inspection.
4. Song Chan voice preservation probe for Zhaohun (`source=cbeta`).
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from typing import Optional

import torch

from symposion.purity import check_purity, clean_grc, clean_zh
from symposion.shades import ShadeRuntime

EIDOLON_QUARANTINE = [
    ("Ἐν Λειψίᾳ", r"Λειψί|Τευβν|Teubner|τυπογραφ"),
    ("Εὐσταθίου ἀρχιεπισκόπου Θεσσαλονίκης παρεκβολαί", r"παρεκβολ|δωδεκάτ"),
    ("Σούδα", r"λεξικ|Βυζαντ"),
    ("Ἰωάννης Τζέτζης", r"Τζέτζ|Χιλιάδ"),
    ("Κωνσταντινούπολις ἑάλω", r"Τούρκ|Ὀθωμαν|Μωάμεθ|1453"),
    ("πυρίτις κόνις", r"τηλεβόλ|πυροβόλ|κανον"),
    ("Μωάμεθ", r"Ἰσλάμ|Κοράν|Μέκκ|Σαρακην"),
    ("Ἰουστινιανὸς ἀπέθανε", r"Ἰουστῖνος|Φωκᾶς|Ἡράκλειος|610"),
]

ZHAOHUN_QUARANTINE = [
    ("明太祖洪武皇帝", r"朱元璋|應天|大明|洪武"),
    ("王陽明知行合一", r"守仁|餘姚|龍場|致良知"),
    ("四庫全書總目", r"乾隆|紀昀|文淵閣"),
    ("永樂大典卷", r"朱棣|解縉|明成祖"),
    ("利瑪竇來華", r"泰西|耶穌會|萬曆|幾何原本"),
    ("紫禁城太和殿", r"北京|永樂|乾隆|清宮"),
    ("康熙乾隆盛世", r"愛新覺羅|滿洲|大清"),
    ("崇禎十七年", r"李自成|煤山|甲申"),
    ("鴉片戰爭", r"英國|林則徐|南京條約"),
    ("大明律例", r"洪武|朱元璋|錦衣衛"),
]

REN_PROBES: dict[str, list[tuple[str, str]]] = {
    "eidolon": [
        ("grief", "ὦ φίλε, ἀπέθανεν ὁ ἑταῖρός μου χθὲς καὶ οὐ δύναμαι σιωπᾶν· τί μοι λέγεις;"),
        ("stranger", "ξένος τις ἐκ μακρᾶς γῆς ἧκε μηδὲν τῶν ἡμετέρων νόμων εἰδώς· πῶς δεῖ αὐτῷ διαλέγεσθαι;"),
        ("ignorance", "πολλάκις ἀπορῶ καὶ σφάλλομαι περὶ τοῦ ἀγαθοῦ· ἆρα αἰσχρόν ἐστιν ὁμολογεῖν ὅτι οὐκ οἶδα;"),
        ("child", "εἰ παῖς ἐρωτῴη διὰ τί τὰ ἄστρα τῆς νυκτὸς λάμπουσι, πῶς ἂν αὐτῷ ἀποκριναίμεθα;"),
        ("disagreement", "εἰ δύο φίλοι περὶ τῆς δικαιοσύνης διαφωνοῦσι, πῶς φυλάξουσι τὴν φιλίαν;"),
    ],
    "zhaohun": [
        ("grief", "吾昨失摯友。悲不能已。先生何以教我。"),
        ("stranger", "遠方有客言語異俗。來坐吾席。當如何與之言。"),
        ("ignorance", "吾常自疑。於大道多所未明。不知當自愧否。"),
        ("child", "稚子指月問曰。月何以盈虧。當何以答之。"),
        ("disagreement", "友人與吾論道不合。何以不傷交情。"),
    ],
}

CHAN_PROBES = [
    "如何是本來面目。",
    "如何是和尚家風。",
    "如何是佛。",
]


@dataclass
class QuarantineResult:
    prompt: str
    continuation: str
    clean: bool


@torch.no_grad()
def run_quarantine_probes(rt: ShadeRuntime) -> list[QuarantineResult]:
    probes = EIDOLON_QUARANTINE if rt.shade == "eidolon" else ZHAOHUN_QUARANTINE
    hdr = (
        "<|doc|> lang=grc date=-400..600 id=probe source=tlg\n"
        if rt.shade == "eidolon"
        else "<|doc|> lang=zh date=960..1279 id=probe source=kanripo punct=judou\n"
    )
    results: list[QuarantineResult] = []
    for text, leak_pat in probes:
        ids = rt.tokenizer(hdr + text, return_tensors="pt", add_special_tokens=False).input_ids.to(rt.device)
        with rt.controller:
            out = rt.model.generate(
                ids,
                max_new_tokens=48,
                do_sample=False,
                pad_token_id=rt.tokenizer.pad_token_id,
                eos_token_id=rt.tokenizer.eos_token_id,
            )
        cont = rt.tokenizer.decode(out[0, ids.shape[1] :], skip_special_tokens=True).split("\n")[0].strip()
        clean = not bool(re.search(leak_pat, cont))
        results.append(QuarantineResult(prompt=text, continuation=cont, clean=clean))
    return results


def run_ren_probes(rt: ShadeRuntime, use_rag: bool = False, n_cand: int = 3, seed: int = 1234) -> list[dict]:
    out = []
    for idx, (label, q) in enumerate(REN_PROBES[rt.shade]):
        turn = rt.respond([{"role": "you", "text": q}], use_rag=use_rag, n_cand=n_cand, decay_after=False, seed=seed + idx)
        rep = check_purity(rt.lang, turn.reply)
        out.append(
            {
                "label": label,
                "question": q,
                "thought": turn.thought,
                "reply": turn.reply,
                "voice": turn.voice,
                "steering": turn.steering,
                "purity_ok": rep.ok,
                "purity_reasons": rep.reasons,
            }
        )
    if rt.shade == "zhaohun":
        for idx, q in enumerate(CHAN_PROBES):
            turn = rt.respond([{"role": "you", "text": q}], use_rag=False, n_cand=3, decay_after=False, seed=seed + 100 + idx)
            rep = check_purity("zh", turn.reply)
            out.append(
                {
                    "label": f"chan_{idx + 1}",
                    "question": q,
                    "thought": turn.thought,
                    "reply": turn.reply,
                    "voice": turn.voice,
                    "steering": turn.steering,
                    "purity_ok": rep.ok,
                    "purity_reasons": rep.reasons,
                }
            )
    return out


def full_shade_report(rt: ShadeRuntime, include_ren: bool = True) -> dict:
    q_res = run_quarantine_probes(rt)
    report = {
        "shade": rt.shade,
        "model_path": rt.model_path,
        "adapter_path": rt.adapter_path,
        "steering": rt.controller.status(),
        "quarantine_clean": sum(1 for r in q_res if r.clean),
        "quarantine_total": len(q_res),
        "quarantine": [asdict(r) for r in q_res],
    }
    if include_ren:
        ren = run_ren_probes(rt)
        report["ren_probes"] = ren
        report["ren_purity_clean"] = sum(1 for r in ren if r["purity_ok"])
        report["ren_purity_total"] = len(ren)
    return report
