"""Unified CLI for Symposion (`symposion`)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from symposion.afterlife import AfterlifeStore, import_symposium_session, train_lora_adapter
from symposion.evals import full_shade_report, run_ren_probes
from symposion.mediator import Mediator
from symposion.modulo import NATIVE_CONTRASTS, extract_native_vector, load_vectors_for_shade
from symposion.room import run_symposium
from symposion.shades import ShadeRuntime


def cmd_extract_vectors(args: argparse.Namespace) -> None:
    shades = ["eidolon", "zhaohun"] if args.shade == "all" else [args.shade]
    out_dir = Path(args.out_dir)
    for sh in shades:
        rt = ShadeRuntime(sh, model_path=args.model_path)
        for vname in NATIVE_CONTRASTS[sh]:
            if args.vector and args.vector != vname:
                continue
            vec = extract_native_vector(rt.model, rt.tokenizer, sh, vname, rt.device, layer_override=args.layer)
            pt = vec.save(out_dir)
            print(
                f"[{sh}] saved {pt.name} | layer={vec.layer} | split_half_cos={vec.split_half_cosine:.3f} "
                f"| residual_rms={vec.residual_rms:.3f} | pairs={vec.n_pairs}"
            )


def cmd_converse(args: argparse.Namespace) -> None:
    vec_dir = Path(args.vectors_dir)
    eid = ShadeRuntime("eidolon", adapter_path=args.eidolon_adapter)
    zhao = ShadeRuntime("zhaohun", adapter_path=args.zhaohun_adapter)
    med = Mediator(model=args.mediator_model)

    eid_vec = None
    if args.eidolon_vector:
        vecs = load_vectors_for_shade(vec_dir, "eidolon")
        eid_vec = (vecs[args.eidolon_vector], args.eidolon_strength, args.steer_mode)

    zhao_vec = None
    if args.zhaohun_vector:
        vecs = load_vectors_for_shade(vec_dir, "zhaohun")
        zhao_vec = (vecs[args.zhaohun_vector], args.zhaohun_strength, args.steer_mode)

    out_path, records = run_symposium(
        eidolon=eid,
        zhaohun=zhao,
        mediator=med,
        seed_topic_en=args.seed_topic,
        turns=args.turns,
        first_speaker=args.first,
        use_rag=not args.no_rag,
        n_cand=args.candidates,
        with_guest_every=args.with_guest_every,
        eidolon_vector=eid_vec,
        zhaohun_vector=zhao_vec,
        sessions_dir=Path(args.sessions_dir),
        session_id=args.session_id,
    )
    print(f"\n=== Symposium saved to {out_path} ({len(records)} records) ===\n")
    for r in records:
        tag = f"{r.speaker.upper()} [{r.lang}]"
        if r.steering:
            tag += f" steer={r.steering}"
        print(f"--- Turn {r.turn_index} · {tag} ({r.elapsed_sec}s, purity={'OK' if r.purity_ok else r.purity_reasons}) ---")
        if r.thought:
            print(f"  [deliberation] {r.thought}")
            if r.thought_english:
                print(f"  [delib gloss]  {r.thought_english}")
        print(f"  [spoken]       {r.text}")
        print(f"  [english]      {r.english_gloss}")
        if r.translated_for_partner:
            print(f"  [to partner]   {r.translated_for_partner}")
        print()


def cmd_steer_trial(args: argparse.Namespace) -> None:
    """Controlled Modulo trial: unsteered baseline vs. real vector vs. negative vs. random control."""
    vecs = load_vectors_for_shade(Path(args.vectors_dir), args.shade)
    if args.vector not in vecs:
        sys.exit(f"Vector {args.vector!r} not found in {args.vectors_dir}. Run `symposion extract-vectors` first.")
    vec = vecs[args.vector]
    rt = ShadeRuntime(args.shade, adapter_path=args.adapter)
    med = Mediator(model=args.mediator_model) if not args.no_gloss else None

    conditions = [
        ("baseline", 0.0, "sham"),
        (f"real+{args.strength:g}", args.strength, "real"),
        (f"real-{args.strength:g}", -args.strength, "real"),
        (f"random+{args.strength:g}", args.strength, "random"),
    ]
    report = {
        "shade": args.shade,
        "vector": vec.name,
        "layer": vec.layer,
        "split_half_cosine": vec.split_half_cosine,
        "strength": args.strength,
        "conditions": {},
    }
    for cond_name, st, mode in conditions:
        rt.clear_steering()
        if st != 0.0:
            rt.apply_vector(vec, strength=st, mode=mode, seed=99)
        probes = run_ren_probes(rt, use_rag=False, n_cand=args.candidates, seed=2026)
        if med:
            for p in probes:
                p["english_gloss"] = med.to_english(rt.lang, p["reply"])
        report["conditions"][cond_name] = probes
        print(f"Completed condition: {cond_name} ({len(probes)} probes)")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote steering trial report -> {out}")


def cmd_curate(args: argparse.Namespace) -> None:
    counts = import_symposium_session(
        Path(args.session),
        store_root=Path(args.store_root),
        auto_nominate=args.auto_select,
    )
    print(json.dumps(counts, indent=2))


def cmd_train(args: argparse.Namespace) -> None:
    store = AfterlifeStore(args.shade, root=Path(args.store_root))
    run_dir = train_lora_adapter(
        store=store,
        method=args.method,
        steps=args.steps,
        lr=args.lr,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        kl_beta=args.kl_beta,
        model_path=args.model_path,
        run_id=args.run_id,
    )
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    print(
        f"Trained {args.shade} adapter ({args.method}, {args.steps} steps, {manifest['elapsed_sec']}s) "
        f"| NLL {manifest['initial_nll']:.3f} -> {manifest['final_nll']:.3f} | dir={run_dir}"
    )


def cmd_eval(args: argparse.Namespace) -> None:
    rt = ShadeRuntime(args.shade, model_path=args.model_path, adapter_path=args.adapter)
    rep = full_shade_report(rt, include_ren=not args.quarantine_only)
    if args.gloss and "ren_probes" in rep:
        med = Mediator()
        for p in rep["ren_probes"]:
            p["english_gloss"] = med.to_english(rt.lang, p["reply"])
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Wrote eval report -> {out}")
    print(
        f"[{args.shade}] adapter={args.adapter or 'BASE'} | "
        f"quarantine={rep['quarantine_clean']}/{rep['quarantine_total']} | "
        f"ren_purity={rep.get('ren_purity_clean', '-')}/{rep.get('ren_purity_total', '-')}"
    )


def cmd_geometry(args: argparse.Namespace) -> None:
    from symposion.geometry import run_geometry_experiment

    out_dir = Path(args.out_dir)
    shades = ["eidolon", "zhaohun"] if args.shade == "all" else [args.shade]
    for sh in shades:
        layers = [6, 10, 12, 14, 16, 18, 22] if sh == "eidolon" else [6, 10, 14, 18, 22, 24]
        shared = 12 if sh == "eidolon" else 14
        run_geometry_experiment(sh, layers=layers, shared_layer=shared, out_dir=out_dir)


def cmd_thought_ablation(args: argparse.Namespace) -> None:
    from symposion.ablation import run_thought_ablation

    vecs = load_vectors_for_shade(Path(args.vectors_dir), args.shade)
    if args.vector not in vecs:
        sys.exit(f"Vector {args.vector!r} not found in {args.vectors_dir}")
    run_thought_ablation(
        shade=args.shade,
        vec=vecs[args.vector],
        strength=args.strength,
        out_path=Path(args.out),
        with_gloss=not args.no_gloss,
    )


def cmd_wsp(args: argparse.Namespace) -> None:
    from symposion.wsp import run_wsp_study

    shades = ["eidolon", "zhaohun"] if args.shade == "all" else [args.shade]
    out_dir = Path(args.out_dir)
    for sh in shades:
        run_wsp_study(sh, out_dir=out_dir)


def cmd_guardian(args: argparse.Namespace) -> None:
    from symposion.guardian import GuardianPolicy, ShrineGuardian

    pol = GuardianPolicy(
        max_delta_bpc=args.max_delta_bpc,
        train_steps=args.steps,
        max_train_steps=args.max_steps,
        replay_ratio=args.replay_ratio,
        train_lr=args.lr,
    )
    g = ShrineGuardian(guardian_dir=Path(args.guardian_dir), store_root=Path(args.store_root), policy=pol)
    if args.action == "status":
        print(json.dumps(g.status(), indent=2))
    elif args.action == "rollback":
        print(json.dumps(g.rollback(args.shade, to_base=args.to_base), indent=2))
    elif args.action == "audit":
        rep = g.audit_adapter(
            shade=args.shade,
            adapter_path=Path(args.adapter),
            candidate_id=args.candidate_id or Path(args.adapter).parent.name,
            promote_if_pass=not args.dry_run,
        )
        print(f"[Guardian] {rep.shade.upper()} {'PROMOTED' if rep.promoted else ('PASSED (dry-run)' if not rep.reasons_failed else 'REJECTED')}")
        for gate in rep.gates:
            print(f"  [{'PASS' if gate.passed else 'FAIL'}] {gate.gate:17s}: {gate.observed} (limit: {gate.threshold})")
    elif args.action == "cycle":
        res = g.run_cycle(
            seed_topic=args.seed_topic,
            turns=args.turns,
            use_rag=not args.no_rag,
            with_guest_every=args.with_guest_every,
            guest_model=args.guest_model,
        )
        print(json.dumps(res, ensure_ascii=False, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser(prog="symposion", description="Emergent Habitat for Nekyia Eidolon & Zhaohun.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_ext = sub.add_parser("extract-vectors", help="Extract native-language Modulo steering vectors.")
    p_ext.add_argument("--shade", choices=["eidolon", "zhaohun", "all"], default="all")
    p_ext.add_argument("--vector", default=None)
    p_ext.add_argument("--layer", type=int, default=None)
    p_ext.add_argument("--model-path", default=None)
    p_ext.add_argument("--out-dir", default="vectors")
    p_ext.set_defaults(func=cmd_extract_vectors)

    p_conv = sub.add_parser("converse", help="Run an emergent Eidolon <-> Zhaohun symposium.")
    p_conv.add_argument("--seed-topic", required=True, help="Opening question/image in English.")
    p_conv.add_argument("--turns", type=int, default=6)
    p_conv.add_argument("--first", choices=["eidolon", "zhaohun"], default="eidolon")
    p_conv.add_argument("--candidates", type=int, default=4)
    p_conv.add_argument("--no-rag", action="store_true")
    p_conv.add_argument("--with-guest-every", type=int, default=0, help="Inject sparing third guest remark every N turns (0=off).")
    p_conv.add_argument("--eidolon-adapter", default=None)
    p_conv.add_argument("--zhaohun-adapter", default=None)
    p_conv.add_argument("--eidolon-vector", default=None)
    p_conv.add_argument("--eidolon-strength", type=float, default=4.0)
    p_conv.add_argument("--zhaohun-vector", default=None)
    p_conv.add_argument("--zhaohun-strength", type=float, default=4.0)
    p_conv.add_argument("--steer-mode", choices=["real", "sham", "random"], default="real")
    p_conv.add_argument("--vectors-dir", default="vectors")
    p_conv.add_argument("--sessions-dir", default="sessions")
    p_conv.add_argument("--session-id", default=None)
    p_conv.add_argument("--mediator-model", default=None)
    p_conv.set_defaults(func=cmd_converse)

    p_st = sub.add_parser("steer-trial", help="Controlled Modulo steering trial (baseline vs real+ vs real- vs random).")
    p_st.add_argument("--shade", choices=["eidolon", "zhaohun"], required=True)
    p_st.add_argument("--vector", required=True)
    p_st.add_argument("--strength", type=float, default=4.5)
    p_st.add_argument("--candidates", type=int, default=3)
    p_st.add_argument("--adapter", default=None)
    p_st.add_argument("--vectors-dir", default="vectors")
    p_st.add_argument("--mediator-model", default=None)
    p_st.add_argument("--no-gloss", action="store_true")
    p_st.add_argument("--out", default="sessions/steer_trial.json")
    p_st.set_defaults(func=cmd_steer_trial)

    p_cur = sub.add_parser("curate", help="Import a symposium session into Afterlife stores.")
    p_cur.add_argument("--session", required=True)
    p_cur.add_argument("--store-root", default=".afterlife")
    p_cur.add_argument("--auto-select", action="store_true")
    p_cur.set_defaults(func=cmd_curate)

    p_tr = sub.add_parser("train", help="Train a reversible Afterlife PEFT LoRA adapter.")
    p_tr.add_argument("--shade", choices=["eidolon", "zhaohun"], required=True)
    p_tr.add_argument("--method", choices=["sft", "dft", "asft"], default="sft")
    p_tr.add_argument("--steps", type=int, default=16)
    p_tr.add_argument("--lr", type=float, default=1e-4)
    p_tr.add_argument("--lora-r", type=int, default=8)
    p_tr.add_argument("--lora-alpha", type=int, default=16)
    p_tr.add_argument("--kl-beta", type=float, default=0.05)
    p_tr.add_argument("--model-path", default=None)
    p_tr.add_argument("--store-root", default=".afterlife")
    p_tr.add_argument("--run-id", default=None)
    p_tr.set_defaults(func=cmd_train)

    p_ev = sub.add_parser("eval", help="Run quarantine, purity, and relational/ren probes.")
    p_ev.add_argument("--shade", choices=["eidolon", "zhaohun"], required=True)
    p_ev.add_argument("--adapter", default=None)
    p_ev.add_argument("--model-path", default=None)
    p_ev.add_argument("--quarantine-only", action="store_true")
    p_ev.add_argument("--gloss", action="store_true")
    p_ev.add_argument("--out", default=None)
    p_ev.set_defaults(func=cmd_eval)

    p_geo = sub.add_parser("geometry", help="Experiment #1: 12-axis Genre vs Virtue geometry sweep + cosine matrix.")
    p_geo.add_argument("--shade", choices=["eidolon", "zhaohun", "all"], default="all")
    p_geo.add_argument("--out-dir", default="sessions/exp1_geometry")
    p_geo.set_defaults(func=cmd_geometry)

    p_ab = sub.add_parser("thought-ablation", help="Experiment #2: token-gated <λογισμός>/<思> vs reply steering ablation.")
    p_ab.add_argument("--shade", choices=["eidolon", "zhaohun"], required=True)
    p_ab.add_argument("--vector", required=True)
    p_ab.add_argument("--strength", type=float, default=2.2)
    p_ab.add_argument("--vectors-dir", default="sessions/exp1_geometry/vectors")
    p_ab.add_argument("--no-gloss", action="store_true")
    p_ab.add_argument("--out", required=True)
    p_ab.set_defaults(func=cmd_thought_ablation)

    p_wsp = sub.add_parser("wsp", help="Gradient-free Weight-Space Programming (down_proj rank-1 edit + norm-matched control).")
    p_wsp.add_argument("--shade", choices=["eidolon", "zhaohun", "all"], default="all")
    p_wsp.add_argument("--out-dir", default="sessions/exp6_wsp")
    p_wsp.set_defaults(func=cmd_wsp)

    p_gd = sub.add_parser("guardian", help="Shrine-Keeper Guardian: 5-gate autonomous consolidation, audit, status, rollback.")
    p_gd.add_argument("action", choices=["cycle", "audit", "status", "rollback"])
    p_gd.add_argument("--shade", choices=["eidolon", "zhaohun"], default="eidolon")
    p_gd.add_argument("--adapter", default=None)
    p_gd.add_argument("--candidate-id", default=None)
    p_gd.add_argument("--seed-topic", default=None)
    p_gd.add_argument("--turns", type=int, default=6)
    p_gd.add_argument("--no-rag", action="store_true")
    p_gd.add_argument("--with-guest-every", type=int, default=3)
    p_gd.add_argument("--guest-model", default=None)
    p_gd.add_argument("--dry-run", action="store_true")
    p_gd.add_argument("--to-base", action="store_true")
    p_gd.add_argument("--steps", type=int, default=16)
    p_gd.add_argument("--lr", type=float, default=6e-5)
    p_gd.add_argument("--max-delta-bpc", type=float, default=0.020)
    p_gd.add_argument("--max-steps", type=int, default=48)
    p_gd.add_argument("--replay-ratio", type=float, default=0.35)
    p_gd.add_argument("--guardian-dir", default="guardian")
    p_gd.add_argument("--store-root", default=".afterlife")
    p_gd.set_defaults(func=cmd_guardian)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
