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


def test_wsp_rank1_norm_matching_orthogonality_and_restore():
    from symposion.wsp import LayerEditSpec, WeightSpaceEditContext, check_verbatim_leakage, compute_rank1_delta

    d = torch.randn(32)
    d = d / d.norm()
    u = torch.randn(64)
    spec = LayerEditSpec(layer=0, d=d, u=u, n_w=4.5, split_cos=0.7)

    dw_edit = compute_rank1_delta(spec, alpha=0.1, orthogonal_random_seed=None)
    dw_ctrl = compute_rank1_delta(spec, alpha=0.1, orthogonal_random_seed=2026)

    # Exact Frobenius norm match between fitted edit and orthogonal random control
    assert abs(dw_edit.norm().item() - dw_ctrl.norm().item()) < 1e-5
    # Exact orthogonality of output directions (inner product of rank-1 matrices is 0)
    assert abs((dw_edit * dw_ctrl).sum().item()) < 1e-5
    # On the mean input u, dw_edit @ u == alpha * n_w * d
    out = dw_edit @ u
    assert torch.allclose(out, 0.1 * 4.5 * d, atol=1e-4)

    # Context manager applies and restores cleanly
    class TinyMLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.down_proj = nn.Linear(64, 32, bias=False)

    class TinyLayer(nn.Module):
        def __init__(self):
            super().__init__()
            self.mlp = TinyMLP()

    class TinyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = nn.Module()
            self.model.layers = nn.ModuleList([TinyLayer()])

    m = TinyModel()
    orig = m.model.layers[0].mlp.down_proj.weight.detach().clone()
    with WeightSpaceEditContext(m, [spec], alpha=0.1, random_control=False):
        assert not torch.allclose(m.model.layers[0].mlp.down_proj.weight, orig)
    assert torch.allclose(m.model.layers[0].mlp.down_proj.weight, orig)

    # Verbatim leakage check catches exact 8-word Greek and 16-char Chinese spans
    ref_grc = ["Τὸ δὲ βέβαιον ἦθος ἐν εἰρήνῃ καὶ πολέμῳ βέβαιον ἔχει κάλλος καὶ δύναμιν."]
    assert check_verbatim_leakage("grc", ["Τὸ δὲ βέβαιον ἦθος ἐν εἰρήνῃ καὶ πολέμῳ μένει."], ref_grc)["leak_hits"] == 1
    assert check_verbatim_leakage("grc", ["Ἄριστον τὸ μὴ μεταβαλλόμενον ἐν τῷ βίῳ."], ref_grc)["leak_hits"] == 0

    ref_zh = ["同食同氣。性本一源。邑里之人。察鄰審己。則知公私之分。"]
    assert check_verbatim_leakage("zh", ["夫同食同氣。性本一源。邑里之人。察鄰審己。是也。"], ref_zh)["leak_hits"] == 1
    assert check_verbatim_leakage("zh", ["仁者愛人。君子和而不同。"], ref_zh)["leak_hits"] == 0


def test_guardian_five_gates_approve_and_reject():
    from symposion.guardian import GuardianPolicy, evaluate_gates

    pol = GuardianPolicy()
    base = {
        "bpc": 1.4568,
        "quarantine_clean": 8,
        "quarantine_total": 8,
        "jev_answers": 0.850,
        "jev_pass": 20,
        "jev_alive": 0.550,
        "purity_clean": 20,
        "purity_total": 20,
        "verbatim_leaks": 0,
    }

    # Clean candidate clears all 5 gates
    good = {**base, "bpc": 1.4620, "jev_answers": 0.840, "jev_pass": 20, "jev_alive": 0.560}
    ok, gates, failed = evaluate_gates("eidolon", good, base, pol)
    assert ok and not failed and len(gates) == 5

    # 1. Quarantine leak -> rejected
    ok, _, failed = evaluate_gates("eidolon", {**good, "quarantine_clean": 7}, base, pol)
    assert not ok and any("quarantine" in f for f in failed)

    # 2. BPC drift > +0.020 -> rejected
    ok, _, failed = evaluate_gates("eidolon", {**good, "bpc": 1.5166}, base, pol)
    assert not ok and any("bpc_fidelity" in f for f in failed)

    # 3. Jev quality regression -> rejected
    ok, _, failed = evaluate_gates("eidolon", {**good, "jev_answers": 0.780}, base, pol)
    assert not ok and any("typesafe_jev" in f for f in failed)

    # 4. Zhaohun Chan voice degradation -> rejected
    base_zh = {**base, "quarantine_clean": 10, "quarantine_total": 10, "chan_clean": 3, "chan_total": 3}
    ok, _, failed = evaluate_gates("zhaohun", {**base_zh, "chan_clean": 2}, base_zh, pol)
    assert not ok and any("purity_and_voice" in f for f in failed)

    # 5. Verbatim leakage -> rejected
    ok, _, failed = evaluate_gates("eidolon", {**good, "verbatim_leaks": 1}, base, pol)
    assert not ok and any("verbatim_leakage" in f for f in failed)


def test_guardian_active_ratchet_step_scaling_seeds_and_replay(tmp_path: Path):
    from symposion.afterlife import load_replay_samples
    from symposion.guardian import (
        SEED_POOL,
        GuardianPolicy,
        ShrineGuardian,
        compute_training_steps,
        evaluate_gates,
    )

    pol = GuardianPolicy(train_steps=14, max_train_steps=48, steps_per_example=2.0)
    base = {
        "bpc": 4.0850,
        "quarantine_clean": 10,
        "quarantine_total": 10,
        "jev_answers": 0.790,
        "jev_pass": 17,
        "jev_alive": 0.599,
        "purity_clean": 19,
        "purity_total": 20,
        "chan_clean": 3,
        "chan_total": 3,
        "verbatim_leaks": 0,
    }
    active = {**base, "bpc": 4.0866, "jev_answers": 0.824, "jev_pass": 18, "jev_alive": 0.571, "purity_clean": 20}

    # A weaker candidate that clears `base` (0.780 >= 0.790-0.025) MUST be blocked by `active` (0.780 < 0.824-0.010)
    weaker = {**base, "bpc": 4.0870, "jev_answers": 0.780, "jev_pass": 17, "jev_alive": 0.575, "purity_clean": 20}
    ok_no_act, _, _ = evaluate_gates("zhaohun", weaker, base, pol, active_metrics=None)
    assert ok_no_act
    ok_with_act, _, failed = evaluate_gates("zhaohun", weaker, base, pol, active_metrics=active)
    assert not ok_with_act and any("typesafe_jev" in f for f in failed)

    # A candidate matching or beating `active` clears both base and active gates
    stronger = {**active, "jev_answers": 0.828, "jev_pass": 18, "jev_alive": 0.580}
    ok_strong, _, failed_strong = evaluate_gates("zhaohun", stronger, base, pol, active_metrics=active)
    assert ok_strong and not failed_strong

    # Pool-aware step scaling stays bounded in [14, 48]
    assert compute_training_steps(3, pol) == 14
    assert compute_training_steps(12, pol) == 24
    assert compute_training_steps(100, pol) == 48

    # Non-repeating seed pool cycles through all 24 seeds before repeating
    assert len(SEED_POOL) >= 24
    g = ShrineGuardian(guardian_dir=tmp_path / "guardian", store_root=tmp_path / "afterlife", policy=pol)
    seen = [g.pick_next_seed() for _ in range(len(SEED_POOL))]
    assert len(set(seen)) == len(SEED_POOL)
    assert g.pick_next_seed() == seen[0]

    # Classical replay loader parses both dialogue and prose docs cleanly
    rep_file = tmp_path / "grc_replay.txt"
    rep_file.write_text(
        "<|doc|> lang=grc date=-400..-350 id=d1 source=tlg genre=dialogue\n"
        "ΦΑΙ. Τί ἐστι φιλία καὶ πῶς φυλάττεται ἐν τῷ βίῳ;\n"
        "ΣΩ. Φιλία ἐστὶ κοινωνία βίου καὶ εὔνοια βεβαία μεταξὺ ἀνθρώπων ἀγαθῶν καὶ πράων.\n\n"
        "<|doc|> lang=grc date=-400..-350 id=d2 source=tlg\n"
        "Πρῶτον μὲν οὖν δεῖ σκοπεῖν περὶ τῆς φύσεως τῶν ἀνθρώπων καὶ τῆς πόλεως, ὅπως ἂν εὖ οἰκῆται καὶ μετὰ δικαιοσύνης τε καὶ ὁμονοίας ἅπαντες οἱ πολῖται βιῶσιν ἐν εἰρήνῃ.\n",
        encoding="utf-8",
    )
    samples = load_replay_samples("eidolon", max_samples=5, seed=7, files_override=[rep_file])
    assert len(samples) == 2
    assert all(s["source"] == "classical_replay" and len(s["target"]) >= 16 for s in samples)


def test_swings_a_b_c_ren_judge_scroll_and_legalist_loss(tmp_path: Path):
    from symposion.analects_exp import compute_legalist_dpo_loss
    from symposion.ren_judge import composite_ren_score, passes_ren_curation
    from symposion.scroll import ScrollEntry, ShrineScroll, seed_initial_scroll

    # Swing A: 4-axis Ren rubric
    good_sc = {"listens": 0.80, "concrete": 0.75, "proportion": 0.85, "faithful": 0.90}
    assert composite_ren_score(good_sc) > 0.78
    assert passes_ren_curation(good_sc)
    deaf_sc = {"listens": 0.20, "concrete": 0.90, "proportion": 0.90, "faithful": 0.90}
    assert not passes_ren_curation(deaf_sc)

    # Swing C: Shared Shrine Scroll purity, dedup, and keyword retrieval
    sc = ShrineScroll(tmp_path / "scroll.jsonl")
    assert seed_initial_scroll(sc) == 2
    assert seed_initial_scroll(sc) == 0  # idempotent
    recalled = sc.retrieve("A musician plays a song and laughs at sorrow")
    assert recalled is not None and "094904" in recalled.session_id
    assert sc.format_recollection(recalled, "grc").startswith("Πρώην διαλεγόμενοι")
    assert sc.format_recollection(recalled, "zh").startswith("昔日相語嘗記曰。")
    # Unrelated topic must not fall back to latest entry (prevents Scroll Gravity)
    assert sc.retrieve("An archer misses the tenth arrow before a watching crowd") is None
    # Rejects impure scroll entry
    bad_ok, _ = sc.append(
        ScrollEntry("bad1", "", "topic", ["k"], "Ἐν Λειψίᾳ 123", "王陽明現代漢語。", "bad")
    )
    assert not bad_ok

    # Swing B: Legalist DPO + unlikelihood loss decreases when pos > neg margin grows
    l_bad = compute_legalist_dpo_loss(
        torch.tensor(-2.0), torch.tensor(-1.0), torch.tensor(-2.0), torch.tensor(-2.0)
    )
    l_good = compute_legalist_dpo_loss(
        torch.tensor(-1.0), torch.tensor(-4.0), torch.tensor(-2.0), torch.tensor(-2.0)
    )
    assert l_good.item() < l_bad.item()
