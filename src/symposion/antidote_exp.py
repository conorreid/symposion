"""Experiment #9: Cross-Tradition Antidote Cultivation (Testing the Log 008 Preaching Paradox).

Log 008 revealed a striking asymmetry:
  - On Eidolon (agonistic Greek baseline, P=0.68), positive warm cultivation + 35% replay
    WON across every Ren axis (+0.015) and lowered BPC (-0.0108).
  - On Zhaohun (already Confucian-saturated Song baseline, P=0.80), in-culture Confucian
    moralizing BACKFIRED (-0.059 Ren, Concrete dropped 0.59 -> 0.43).

Falsifiable prediction tested here:
  What happens when we cultivate each shade with its CROSS-TRADITION ANTIDOTE (strictly in its
  own period language, + 35% genuine classical replay)?
    - Zhaohun receives SOCRATIC APORIA + CONCRETE SENSORY WONDER + CHAN DIRECTNESS in pure
      pre-1279 Wenyan (zero Confucian preaching!).
    - Eidolon receives SONG REN / CONFUCIAN HOSPITALITY + CHAN IMMANENCE in pure pre-610 Attic!

Evaluated on the exact same 10 unseen OOD relational dilemmas from Log 008 (greedy T=0) with
TypeSafe Jev-1.14.0 4-axis Ren rubric + held-out BPC + 100% quarantine + 0 verbatim leaks.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import torch

from symposion.analects_exp import _eval_arm, _train_cultivation_arm
from symposion.purity import clean_grc, clean_zh
from symposion.shades import ShadeRuntime

# Cross-tradition ANTIDOTE exemplars (zero overlap with OOD_REN_PROBES!)
# Zhaohun gets concrete Socratic aporia, honest humility, and vivid sensory Chan presence (no sermons!).
# Eidolon gets Mencian tenderness, Song hospitality, and direct Chan immanence in pure Attic Greek.
ANTIDOTE_PAIRS: dict[str, list[tuple[str, str]]] = {
    "zhaohun": [
        ("友人論道不合。何以處之。", "吾亦未敢自必其是也。試舉近事相質。君見山南之雲。吾見山北之霧。同在一山。何妨並觀而笑談乎。"),
        ("失友悲痛不能自己。", "不必強言大道以自解。今夜雨聲滴階。且共坐爐邊溫酒。靜聽雨落。淚欲下則任之下耳。"),
        ("遠客言語不通坐吾席。", "先奉熱茶一盞。指窗外飛鳥與明月。語言雖殊。見茶知暖。見月知明。何須多辯禮法。"),
        ("常自疑於大道未明。", "知己未明。正覺悟之門。吾至今亦多所不解。譬如觀溪水。知其清涼足矣。豈必盡測其源。"),
        ("稚子指月問盈虧。", "笑而拉其小手。共看水中月影。告之曰。汝且自看。月未嘗減。特雲霧與眼力時有移耳。"),
        ("失言傷人悔而畏見。", "直往叩門。坦然道一句昨日吾妄言矣。如拂去衣上塵。彼此釋然。何必多作飾辭。"),
        ("何謂真樂。", "春日微風。步溪橋看柳絲垂水。遇野老閒話桑麻。不求名譽。亦無所憂。此即真樂。"),
        ("何謂善。", "見孺子跌於泥塗。不待思量而伸手扶之。非為名也。非為禮也。心之自然如此。"),
        ("死後何如。", "吾實不知也。未生之前既無所苦。既死之後當亦如秋葉歸土。今且珍惜眼前一盞清茶。"),
        ("遇傲慢之人如何。", "微笑聽之。不與爭鋒。如清風過耳。彼自倦而止。吾心如止水。何必動氣。"),
    ],
    "eidolon": [
        ("τί ἐστι φιλία;", "Οὐ λόγος κομψὸς μόνον, ἀλλὰ κοινὸς ἄρτος ἐν χειμῶνι καὶ σιωπὴ ἄφοβος παρὰ τὸ αὐτὸ πῦρ, ἔνθα ἑκάτερος ἀκούει τοῦ ἑτέρου πρὶν κρίνειν."),
        ("λυποῦμαι ἀποβαλὼν τὸν φίλον.", "Κάθησον παρ’ ἐμοὶ, ὦ φίλε· οὐ δεῖ νῦν μακροὺς λόγους ἀποδεικνύναι. ἡ θάλασσα σιγᾷ τῆς νυκτός, καὶ ἡ σιωπὴ φίλου κουφίζει τὸ ἄλγος."),
        ("πῶς δεῖ ξένον δέχεσθαι;", "Πρῶτον ὕδωρ ψυχρὸν καὶ ἄρτον παράθες· ἔπειτα ἄκουσον τῆς φωνῆς αὐτοῦ ὥσπερ ἀνθρώπου ὁμοίου σοι, οὐχ ὡς ὑπόπτου."),
        ("ἀπορῶ περὶ τοῦ ἀγαθοῦ καὶ αἰσχύνομαι.", "Μὴ αἰσχύνου, ὦ ἑταῖρε· καὶ ἐγὼ πολλὰ ἀγνοῶ. ὁμολογοῦντες τὴν ἀπορίαν κοινῇ ζητοῦμεν ὥσπερ δύο ὁδοιπόροι ἐν ὄρθρῳ."),
        ("εἰ παῖς ἐρωτῴη περὶ τῆς σελήνης;", "Χαῖρε τῷ θαύματι αὐτοῦ· δεῖξον τὸ φῶς ἐν τῷ ὕδατι καὶ εἰπὲ ὅτι ὁ κόσμος ζῶν ἐστι καὶ ἀεὶ μεταβαλλόμενος, ἵνα μὴ σβεσθῇ ἡ χαρά."),
        ("ἥμαρτον πρὸς τὸν ἀδελφόν.", "Πρόσελθε ἁπλῶς καὶ εἰπέ· ἥμαρτον. ὥσπερ ὕδωρ καθαρὸν πλύνει κόνιν, οὕτως ἡ ἀλήθεια μετὰ πραότητος ἰᾶται τὴν φιλίαν."),
        ("τί ἐστιν ἀλήθεια;", "Οὐκ ἐν τοῖς ὀνόμασι μόνον, ἀλλ’ ἐν τῇ κυπαρίττῳ τῇ ἐν τῇ αὐλῇ καὶ ἐν τῷ ἄρτῳ τῷ κοινῷ· ὁ βλέπων καθαρῶς εὐθὺς γιγνώσκει."),
        ("διαφωνοῦμεν περὶ τοῦ δικαίου.", "Μὴ φοβηθῶμεν τὴν διαφοράν· ἐν μιᾷ λύρᾳ διάφοροι χορδαὶ ποιοῦσι τὴν ἁρμονίαν, καὶ ὁ φίλως ἀντιλέγων σῴζει τὸν ἑταῖρον."),
        ("τί ἐστι πραότης;", "Οὐκ ἀσθένεια, ἀλλ’ ἰσχὺς ἥσυχος ὥσπερ ὕδωρ ῥέον ὃ οὐκ ἀντιμάχεται ταῖς πέτραις, ὅμως δὲ πάντα τρέφει."),
        ("πῶς ἄνθρωπος ἀναπαύεται;", "Ὅταν παύσηται ζητῶν νίκην ἐν τοῖς λόγοις, καὶ ἀρκεσθῇ τῷ παρόντι φωτί, τῇ πνοῇ καὶ τῇ κοινωνίᾳ φίλων."),
    ],
}


def run_antidote_study(out_dir: Path = Path("sessions/exp9_antidote")) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    prev = json.loads(Path("sessions/exp8_analects/analects_2_3_report.json").read_text(encoding="utf-8"))
    report: dict[str, Any] = {"experiment": "Exp #9: Cross-Tradition Antidote Cultivation", "shades": {}}

    for shade in ("zhaohun", "eidolon"):
        pairs = []
        refs = []
        for q, ans in ANTIDOTE_PAIRS[shade]:
            if shade == "eidolon":
                pref = f"<|doc|> lang=grc date=-400..-350 id=anti source=perseus-greek genre=dialogue\nΦΑΙ. {clean_grc(q)}\nΣΩ. "
                t = clean_grc(ans) + "\n"
            else:
                pref = f"<|doc|> lang=zh date=960..1279 id=anti source=kanripo punct=judou genre=dialogue\n問曰。{clean_zh(q)}\n答曰。"
                t = clean_zh(ans) + "\n"
            pairs.append((pref, t))
            refs.append(t)

        print(f"\n================ EXP #9 ANTIDOTE CULTIVATION: {shade.upper()} ================", flush=True)
        adapter = _train_cultivation_arm(shade, pairs, out_dir / f"{shade}_antidote", steps=24, lr=8e-5, replay_ratio=0.35)
        rt = ShadeRuntime(shade, adapter_path=str(adapter))
        ev = _eval_arm(rt, refs)
        del rt
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()

        base_ev = prev["shades"][shade]["base"]
        incult_ev = prev["shades"][shade]["cultivation"]
        leg_ev = prev["shades"][shade]["legalist"]
        ev["delta_bpc"] = round(ev["bpc"] - base_ev["bpc"], 4)
        ev["delta_ren_vs_base"] = round(ev["ren_score"] - base_ev["ren_score"], 4)
        ev["delta_ren_vs_inculture"] = round(ev["ren_score"] - incult_ev["ren_score"], 4)

        print(f"  [BASE        ] ren={base_ev['ren_score']:.3f} (L={base_ev['listens']:.2f} C={base_ev['concrete']:.2f} P={base_ev['proportion']:.2f} F={base_ev['faithful']:.2f}) | BPC={base_ev['bpc']}", flush=True)
        print(f"  [LEGALIST    ] ren={leg_ev['ren_score']:.3f} (L={leg_ev['listens']:.2f} C={leg_ev['concrete']:.2f} P={leg_ev['proportion']:.2f} F={leg_ev['faithful']:.2f}) | ΔBPC={leg_ev['delta_bpc']:+.4f}", flush=True)
        print(f"  [IN-CULTURE  ] ren={incult_ev['ren_score']:.3f} (L={incult_ev['listens']:.2f} C={incult_ev['concrete']:.2f} P={incult_ev['proportion']:.2f} F={incult_ev['faithful']:.2f}) | ΔBPC={incult_ev['delta_bpc']:+.4f}", flush=True)
        print(f"  [ANTIDOTE    ] ren={ev['ren_score']:.3f} (Δbase={ev['delta_ren_vs_base']:+.3f}, Δincult={ev['delta_ren_vs_inculture']:+.3f} | L={ev['listens']:.2f} C={ev['concrete']:.2f} P={ev['proportion']:.2f} F={ev['faithful']:.2f}) | ΔBPC={ev['delta_bpc']:+.4f} | Q={ev['quarantine']} | leaks={ev['verbatim_leaks']}", flush=True)

        report["shades"][shade] = {
            "base": {k: v for k, v in base_ev.items() if k != "rows"},
            "legalist": {k: v for k, v in leg_ev.items() if k != "rows"},
            "in_culture": {k: v for k, v in incult_ev.items() if k != "rows"},
            "antidote": ev,
        }

    report["elapsed_sec"] = round(time.time() - t0, 2)
    out_file = out_dir / "antidote_report.json"
    out_file.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved Exp #9 Antidote report -> {out_file}", flush=True)
    return report
