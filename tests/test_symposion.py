"""Tests for Symposion purity gates, Afterlife curation store, and Modulo hook math."""

from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn as nn

from symposion.afterlife import AfterlifeStore, import_symposium_session
from symposion.modulo import SteeringController, SteeringVector
from symposion.purity import check_purity, clean_grc, clean_zh


def test_purity_grc_clean_and_leaks():
    ok = check_purity("grc", "Τὸ δὲ βέβαιον ἦθος ἐν εἰρήνῃ καὶ πολέμῳ βέβαιον ἔχει κάλλος.")
    assert ok.ok
    assert ok.polytonic > 0.1

    leak = check_purity("grc", "Ἐν Λειψίᾳ ἐτυπώθη ἡ Σούδα.")
    assert not leak.ok
    assert any(r.startswith("leak:") for r in leak.reasons)

    modern = check_purity("grc", "Αυτό είναι μετάφραση με 123.")
    assert not modern.ok
    assert "contains_latin_or_digits" in modern.reasons


def test_purity_zh_clean_and_leaks():
    cleaned = clean_zh("「仁者，人也！何以言之？」")
    assert cleaned == "仁者。人也。何以言之。"
    assert check_purity("zh", cleaned).ok

    modern = check_purity("zh", "我們今天討論人工智能和電腦。")
    assert not modern.ok
    assert "leak:modern_mandarin" in modern.reasons

    post_song = check_purity("zh", "王陽明論知行合一。")
    assert not post_song.ok
    assert "leak:post_1279_figures" in post_song.reasons


def test_modulo_controller_real_sham_random_and_decay():
    class TinyBlock(nn.Module):
        def forward(self, x):
            return (x,)

    class TinyLM(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = nn.Module()
            self.model.layers = nn.ModuleList([TinyBlock(), TinyBlock()])

        def forward(self, x):
            for layer in self.model.layers:
                x = layer(x)[0]
            return x

    lm = TinyLM()
    ctrl = SteeringController(lm)
    direction = torch.zeros(16)
    direction[0] = 1.0
    vec = SteeringVector(
        name="ren",
        shade="zhaohun",
        layer=1,
        vector=direction,
        description="test",
        sign_convention="pos",
        split_half_cosine=0.6,
        residual_rms=2.0,
        n_pairs=4,
    )
    x = torch.zeros(1, 3, 16)

    # Sham leaves output unchanged
    ctrl.set(vec, strength=5.0, mode="sham")
    with ctrl:
        y_sham = lm(x)
    assert torch.allclose(y_sham, x)

    # Real pushes strictly along direction[0]
    ctrl.set(vec, strength=3.0, mode="real")
    with ctrl:
        y_real = lm(x)
    assert y_real[0, 0, 0].item() > 0.0
    assert torch.allclose(y_real[0, 0, 1:], torch.zeros(15))

    # Random is orthogonal to real direction[0]
    ctrl.set(vec, strength=3.0, mode="random", seed=7)
    with ctrl:
        y_rand = lm(x)
    assert abs(y_rand[0, 0, 0].item()) < 1e-5
    assert y_rand.norm().item() > 0.0

    # Decay multiplies by 0.85
    ctrl.decay_turn()
    assert abs(ctrl.status()["ren"] - 3.0 * 0.85) < 1e-2


def test_afterlife_store_purity_and_session_import(tmp_path: Path):
    store = AfterlifeStore("zhaohun", root=tmp_path)
    ok, _, _ = store.add_experience(
        prompt="<|doc|> lang=zh date=960..1279 id=chat source=kanripo punct=judou genre=dialogue\n問曰。何謂仁。\n答曰。",
        target="仁者愛人也。\n",
        source="test",
        nominate=True,
    )
    assert ok
    assert len(store.selected_experiences()) == 1

    bad, msg, _ = store.add_experience(
        prompt="p",
        target="王陽明言人工智能。\n",
        source="test",
        nominate=True,
    )
    assert not bad
    assert "Purity gate rejected" in msg

    sess = tmp_path / "sess.jsonl"
    rows = [
        {"session_id": "s1", "turn_index": 0, "speaker": "seed", "lang": "grc", "text": "τί ἐστι φιλία;"},
        {
            "session_id": "s1",
            "turn_index": 1,
            "speaker": "eidolon",
            "lang": "grc",
            "text": "Φιλία ἐστὶ κοινωνία βίου καὶ εὔνοια βεβαία μεταξὺ ἀνθρώπων ἀγαθῶν καὶ πράων ἐν τῇ πόλει.",
            "thought": "Σκοπῶ τί ἐστι φιλία.",
            "voice": "logismos",
            "translated_for_partner": "夫友者同居共志以溫厚相親也。",
            "english_gloss": "Friendship is community of life.",
            "purity_ok": True,
        },
        {
            "session_id": "s1",
            "turn_index": 2,
            "speaker": "zhaohun",
            "lang": "zh",
            "text": "同食同氣。性本一源。察鄰審己。則知公私之分。言行相符。此君子體仁之至。非強同也。",
            "thought": "察鄰審己。",
            "voice": "si",
            "translated_for_partner": "",
            "english_gloss": "Eating together...",
            "purity_ok": True,
        },
    ]
    sess.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    counts = import_symposium_session(sess, store_root=tmp_path / "import_store", auto_nominate=True)
    assert counts["eidolon_added"] == 1
    assert counts["zhaohun_added"] == 1
    assert counts["rejected"] == 0
