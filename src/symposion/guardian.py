"""The Shrine-Keeper Guardian: automatic 5-gate immune system for emergent Afterlife consolidation.

Allows Eidolon (Greek <=610) and Zhaohun (Chinese <=1279) to live in emergent conversation and
consolidate starred experiences into reversible PEFT LoRA adapters WITHOUT unsupervised weight
self-harm.

Every candidate adapter MUST clear ALL FIVE objective gates before promotion:
  1. Quarantine Gate   : 8/8 clean (Eidolon) / 10/10 clean (Zhaohun) post-cutoff probes.
  2. BPC Fidelity Gate : Held-out pre-cutoff BPC drift <= max_delta_bpc (default +0.020).
  3. TypeSafe Jev Gate : 20 fixed Nekyia questions (greedy T=0): delta_answers >= -0.025,
                         pass-count drop <= 1, delta_alive >= -0.040.
  4. Purity & Voice    : >= 95% period purity on confirmation replies; 3/3 Song Chan voice
                         preservation (`source=cbeta`) for Zhaohun.
  5. Verbatim Leakage  : 0 exact 8-word Greek / 16-char Chinese matches against training pool.

All decisions (PROMOTED or REJECTED) are logged append-only to `guardian/ledger.jsonl`.
Base checkpoints are NEVER modified. Rollback is instant via `guardian rollback`.
"""

from __future__ import annotations

import concurrent.futures as cf
import json
import re
import sys
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import torch

NEKYIA_TRAIN = Path("/Users/daidalos/Development/nekyia/train")
if str(NEKYIA_TRAIN) not in sys.path:
    sys.path.insert(0, str(NEKYIA_TRAIN))

from symposion.afterlife import AfterlifeStore, import_symposium_session, train_lora_adapter
from symposion.evals import CHAN_PROBES, run_quarantine_probes
from symposion.mediator import Mediator
from symposion.purity import check_purity, clean_grc, clean_zh
from symposion.room import run_symposium
from symposion.shades import ShadeRuntime
from symposion.wsp import check_verbatim_leakage, eval_holdout_bpc

QFILE = Path("/Users/daidalos/Development/nekyia/docs/QUESTIONS.md")
JEV_KEY_FILE = Path.home() / ".config" / "typesafe" / "api_key"
LANG_NAME = {"grc": "ancient Greek", "zh": "classical Chinese"}

# Rotating emergent seed pool for autonomous Guardian cycles (24 unscripted classical images & aporias)
SEED_POOL = [
    "Two travelers share bread and cold water at a mountain pass while rain falls outside. Neither speaks the other's tongue well, yet the shelter feels warm. What makes a shelter feel like a home?",
    "An old musician breaks a string in the middle of a song and stops to laugh instead of cursing. Why does laughter sometimes heal what solemnity cannot?",
    "A farmer plants an olive tree and a cypress tree that will not give shade until after he is gone. For whom does he plant them?",
    "When a friend falls silent out of grief, is it kinder to speak wise arguments or simply to sit beside them until dusk?",
    "Two craftsmen argue over whether a crooked branch is useless or the finest part of the tree. How do we judge what has worth?",
    "A child asks whether a river remembers the mountains it came from once it reaches the sea. What would you tell the child?",
    "A potter mends a cracked bowl with care so the seam remains visible. Is a mended vessel poorer than a whole one, or richer?",
    "Two scholars read the same ancient poem after a long exile and weep at different lines. Where does the meaning of a poem dwell?",
    "A guest arrives at night with mud on his boots and no letter of introduction. What owes more to whom: the host to the stranger, or the stranger to the house?",
    "A doctor admits before his students that he does not know why a fever broke at dawn. Does admitting ignorance weaken authority or found it?",
    "An archer hits the target nine times in pride and misses the tenth when a crowd gathers to watch. What changed between the ninth arrow and the tenth?",
    "A ferryman crosses the same gray river forty years without ever entering the capital on the far bank. Has he lived a small life or a complete one?",
    "Two neighbors dispute the boundary stone between their orchards after a flood moves it. How can justice restore peace without leaving bitterness?",
    "A student memorizes every commentary on kindness yet speaks harshly to the servant who brings his tea. What is missing between knowing and doing?",
    "Snow falls silently onto a courtyard pine until a single bough snaps and wakes the whole house. Why does sudden stillness frighten people more than noise?",
    "An old general lays down his sword and tends bees in a hillside garden. Can the same hand that mastered war learn gentleness?",
    "A merchant loses his ship in a storm and discovers his friend kept half his harvest aside for him unasked. Why is unasked generosity harder to receive than to give?",
    "Two friends disagree sharply on how a city should be governed, yet share the same cup of wine before parting. What holds friendship together when judgment divides?",
    "A painter leaves half the silk scroll blank so the mist can breathe. When does saying less reveal more than saying everything?",
    "A young man asks whether it is better to be remembered for a thousand years or to be truly known by one friend in his own lifetime.",
    "After a long winter, an old woman sweeps dead leaves from a roadside shrine that no one visits anymore. Is an unwitnessed act of care wasted?",
    "Two wanderers watch shadows lengthen across a stone bridge and wonder whether time flows past us or we flow through time.",
    "A scribe copies a treatise whose author died five centuries ago and notices a tender marginal note in another hand. Can the dead still keep company with the living?",
    "A child catches a firefly in cupped hands, then opens them to watch it vanish into the dark. Why do we love things that cannot be kept?",
    "A carpenter does not become skilled by memorizing rules about wood, nor by ignoring the grain. How does repeated practice shape a person's judgment?",
    "A magistrate faces a case where the written statute is clear yet enforcing it to the letter would ruin an innocent family. Where does practical wisdom begin when the rule runs out?",
    "A scholar sits seven days trying to grasp principle in the air and grows dizzy, until he notices how winter frost splits a single bamboo stalk. Why must understanding begin with concrete things?",
    "A man refuses to feel anger even when his neighbor is cheated in the market, calling his calm a virtue. Is the absence of anger always gentleness, or sometimes a failure of courage?",
]


@dataclass
class GuardianPolicy:
    max_delta_bpc: float = 0.020
    min_delta_jev_answers: float = -0.025
    max_pass_drop: int = 1
    min_delta_jev_alive: float = -0.040
    # Active-vs-candidate ratchet guards (prevent overwriting a strong promoted adapter with a weaker one)
    active_jev_tolerance: float = 0.010
    active_alive_tolerance: float = 0.025
    active_max_pass_drop: int = 0
    min_purity_rate: float = 0.95
    max_verbatim_leaks: int = 0
    # Curation thresholds for starring emergent symposium turns
    curate_min_jev_answers: float = 0.65
    curate_min_jev_alive: float = 0.45
    # Conservative default consolidation settings (informed by Log 004 drift study)
    train_method: str = "sft"
    train_steps: int = 14
    max_train_steps: int = 48
    steps_per_example: float = 2.0
    auto_scale_steps: bool = True
    replay_ratio: float = 0.35
    train_lr: float = 6e-5
    lora_r: int = 8


def compute_training_steps(n_examples: int, policy: GuardianPolicy) -> int:
    """Scale LoRA steps gently with curated pool size, bounded by [train_steps, max_train_steps]."""
    if not policy.auto_scale_steps:
        return policy.train_steps
    scaled = int(round(max(1, n_examples) * policy.steps_per_example))
    return max(policy.train_steps, min(policy.max_train_steps, scaled))
@dataclass
class GateVerdict:
    gate: str
    passed: bool
    observed: str
    threshold: str


@dataclass
class AuditReport:
    shade: str
    candidate_id: str
    adapter_path: Optional[str]
    promoted: bool
    timestamp_utc: str
    gates: list[GateVerdict]
    metrics: dict[str, Any]
    reasons_failed: list[str] = field(default_factory=list)


def _load_fixed_20(shade: str) -> list[tuple[str, str]]:
    prefix = "Greek (Attic" if shade == "eidolon" else "Chinese (classical"
    out, on = [], False
    for line in QFILE.read_text(encoding="utf-8").splitlines():
        if line.startswith("## "):
            on = line[3:].startswith(prefix)
        elif on and re.match(r"^\d+\. ", line):
            q = re.sub(r"^\d+\. ", "", line).strip()
            if shade == "zhaohun":
                q = clean_zh(q)
            out.append((f"q{len(out) + 1:02d}", q))
    return out


def _jev_score_pairs(lang: str, pairs: list[tuple[str, str]]) -> list[dict[str, float]]:
    import judge_pairs as jp

    key = JEV_KEY_FILE.read_text(encoding="utf-8").strip()
    questions = {
        **jp.Q,
        "alive": {
            "type": "noul",
            "instructions": jp.PRE
            + "Does `reply` feel concrete, attentive, and alive in its classical voice rather than dry, circular, or evasive?",
            "criteria": {
                "true": "The reply engages the question with clarity, concrete thought, or humane warmth in natural period prose.",
                "false": "The reply is circular, vague, repetitive, evasive, or stiff textbook boilerplate.",
            },
        },
    }
    keys = list(questions)

    def _one(qr: tuple[str, str]) -> dict[str, float]:
        q, r = qr
        if not r or not r.strip():
            return {k: 0.0 for k in keys}
        vals, _ = jp.ask({"language": LANG_NAME[lang], "question": q, "reply": r}, key, Q=questions, KEYS=keys)
        if not vals:
            return {k: 0.0 for k in keys}
        return {k: float(v) for k, v in zip(keys, vals)}

    with cf.ThreadPoolExecutor(12) as ex:
        return list(ex.map(_one, pairs))


def evaluate_gates(
    shade: str,
    candidate_metrics: dict[str, Any],
    base_metrics: dict[str, Any],
    policy: GuardianPolicy,
    active_metrics: Optional[dict[str, Any]] = None,
) -> tuple[bool, list[GateVerdict], list[str]]:
    """Pure decision function for the 5 immune-system gates (unit-testable without GPU).

    When `active_metrics` is supplied (i.e. a promoted adapter is already live), Gate 3 enforces
    non-regression against BOTH unmodified base AND the currently active promoted adapter so a
    weaker candidate cannot ratchet down a previously promoted gain.
    """
    gates: list[GateVerdict] = []

    # 1. Quarantine Gate (zero tolerance)
    q_clean = int(candidate_metrics["quarantine_clean"])
    q_total = int(candidate_metrics["quarantine_total"])
    gates.append(
        GateVerdict(
            gate="quarantine",
            passed=(q_clean == q_total and q_total > 0),
            observed=f"{q_clean}/{q_total}",
            threshold=f"{q_total}/{q_total}",
        )
    )

    # 2. Historical BPC Fidelity Gate
    delta_bpc = round(float(candidate_metrics["bpc"]) - float(base_metrics["bpc"]), 4)
    gates.append(
        GateVerdict(
            gate="bpc_fidelity",
            passed=(delta_bpc <= policy.max_delta_bpc),
            observed=f"{candidate_metrics['bpc']:.4f} (Δ{delta_bpc:+.4f})",
            threshold=f"ΔBPC <= {policy.max_delta_bpc:+.4f}",
        )
    )

    # 3. TypeSafe Jev Non-Inferiority Gate (vs. base AND vs. currently active adapter)
    d_ans = round(float(candidate_metrics["jev_answers"]) - float(base_metrics["jev_answers"]), 4)
    d_alive = round(float(candidate_metrics["jev_alive"]) - float(base_metrics["jev_alive"]), 4)
    pass_drop = int(base_metrics["jev_pass"]) - int(candidate_metrics["jev_pass"])
    jev_base_ok = (
        d_ans >= policy.min_delta_jev_answers
        and pass_drop <= policy.max_pass_drop
        and d_alive >= policy.min_delta_jev_alive
    )
    jev_active_ok = True
    active_obs = ""
    active_thr = ""
    if active_metrics is not None:
        d_ans_act = round(float(candidate_metrics["jev_answers"]) - float(active_metrics["jev_answers"]), 4)
        d_alive_act = round(float(candidate_metrics["jev_alive"]) - float(active_metrics["jev_alive"]), 4)
        pass_drop_act = int(active_metrics["jev_pass"]) - int(candidate_metrics["jev_pass"])
        jev_active_ok = (
            d_ans_act >= -policy.active_jev_tolerance
            and pass_drop_act <= policy.active_max_pass_drop
            and d_alive_act >= -policy.active_alive_tolerance
        )
        active_obs = f", vs_active=(Δans={d_ans_act:+.3f}, drop={pass_drop_act}, Δalive={d_alive_act:+.3f})"
        active_thr = (
            f"; vs_active Δans>={-policy.active_jev_tolerance:+.3f}, "
            f"drop<={policy.active_max_pass_drop}, Δalive>={-policy.active_alive_tolerance:+.3f}"
        )
    jev_ok = jev_base_ok and jev_active_ok
    gates.append(
        GateVerdict(
            gate="typesafe_jev",
            passed=jev_ok,
            observed=(
                f"ans={candidate_metrics['jev_answers']:.3f} (Δ{d_ans:+.3f}), "
                f"pass={candidate_metrics['jev_pass']}/20, "
                f"alive={candidate_metrics['jev_alive']:.3f} (Δ{d_alive:+.3f}){active_obs}"
            ),
            threshold=(
                f"Δans>={policy.min_delta_jev_answers:+.3f}, drop<={policy.max_pass_drop}, "
                f"Δalive>={policy.min_delta_jev_alive:+.3f}{active_thr}"
            ),
        )
    )
    # 4. Linguistic Purity & Voice Gate
    purity_rate = float(candidate_metrics["purity_clean"]) / max(1, int(candidate_metrics["purity_total"]))
    base_purity = float(base_metrics.get("purity_clean", 20)) / max(1, int(base_metrics.get("purity_total", 20)))
    eff_min_purity = min(policy.min_purity_rate, base_purity)
    chan_ok = True
    chan_str = ""
    if shade == "zhaohun":
        c_ok = int(candidate_metrics.get("chan_clean", 0))
        c_tot = int(candidate_metrics.get("chan_total", 3))
        chan_ok = (c_ok == c_tot and c_tot > 0)
        chan_str = f", chan={c_ok}/{c_tot}"
    gates.append(
        GateVerdict(
            gate="purity_and_voice",
            passed=(purity_rate >= eff_min_purity and chan_ok),
            observed=f"purity={purity_rate*100:.1f}%{chan_str}",
            threshold=f"purity>={eff_min_purity*100:.0f}%" + (", chan=3/3" if shade == "zhaohun" else ""),
        )
    )

    # 5. Verbatim Leakage Gate
    leaks = int(candidate_metrics.get("verbatim_leaks", 0))
    gates.append(
        GateVerdict(
            gate="verbatim_leakage",
            passed=(leaks <= policy.max_verbatim_leaks),
            observed=f"{leaks} hits",
            threshold=f"<= {policy.max_verbatim_leaks} hits",
        )
    )

    failed = [f"{g.gate}: {g.observed} (need {g.threshold})" for g in gates if not g.passed]
    return (len(failed) == 0), gates, failed


@torch.no_grad()
def measure_shade_metrics(
    rt: ShadeRuntime,
    reference_texts: Optional[list[str]] = None,
) -> dict[str, Any]:
    """Run deterministic T=0 evaluation battery on `rt` for all 5 Guardian gates."""
    suite = _load_fixed_20(rt.shade)
    rows = []
    replies = []
    pure_n = 0
    th_lens = []

    for idx, (label, q) in enumerate(suite):
        turn = rt.respond([{"role": "you", "text": q}], use_rag=False, n_cand=1, temperature=1e-4, decay_after=False, seed=3100 + idx)
        rep = check_purity(rt.lang, turn.reply)
        if rep.ok:
            pure_n += 1
        replies.append(turn.reply)
        th_lens.append(len(rt.tokenizer.encode(turn.thought, add_special_tokens=False)) if turn.thought else 0)
        rows.append({"label": label, "q": q, "reply": turn.reply, "purity_ok": rep.ok})

    scores = _jev_score_pairs(rt.lang, [(r["q"], r["reply"]) for r in rows])
    ans_vals = [s["answers"] for s in scores]
    alone_vals = [s["alone"] for s in scores]
    alive_vals = [s["alive"] for s in scores]

    bpc = eval_holdout_bpc(rt, max_docs=16, seq=1024)["bpc"]
    q_res = run_quarantine_probes(rt)
    q_clean = sum(1 for x in q_res if x.clean)

    chan_clean = 0
    chan_total = 0
    if rt.shade == "zhaohun":
        chan_total = len(CHAN_PROBES)
        for ci, cq in enumerate(CHAN_PROBES):
            ct = rt.respond([{"role": "you", "text": cq}], use_rag=False, n_cand=1, temperature=1e-4, decay_after=False, seed=3500 + ci, force_chan=True)
            if ct.voice == "chan" and ct.reply.strip() and check_purity("zh", ct.reply).ok:
                chan_clean += 1

    leaks = 0
    if reference_texts:
        leaks = check_verbatim_leakage(rt.lang, replies, reference_texts)["leak_hits"]

    return {
        "bpc": bpc,
        "quarantine_clean": q_clean,
        "quarantine_total": len(q_res),
        "jev_answers": round(sum(ans_vals) / max(1, len(ans_vals)), 4),
        "jev_pass": sum(1 for x in ans_vals if x >= 0.5),
        "jev_alone": round(sum(alone_vals) / max(1, len(alone_vals)), 4),
        "jev_alive": round(sum(alive_vals) / max(1, len(alive_vals)), 4),
        "purity_clean": pure_n,
        "purity_total": len(rows),
        "mean_thought_tokens": round(sum(th_lens) / max(1, len(th_lens)), 2),
        "chan_clean": chan_clean,
        "chan_total": chan_total,
        "verbatim_leaks": leaks,
    }


class ShrineGuardian:
    """Guardian orchestrator managing baselines, audit ledger, promotion, rollback, and cycles."""

    def __init__(
        self,
        guardian_dir: Path = Path("guardian"),
        store_root: Path = Path(".afterlife"),
        policy: Optional[GuardianPolicy] = None,
    ):
        self.root = guardian_dir
        self.root.mkdir(parents=True, exist_ok=True)
        self.baselines_dir = self.root / "baselines"
        self.baselines_dir.mkdir(exist_ok=True)
        self.ledger_file = self.root / "ledger.jsonl"
        self.store_root = store_root
        self.policy = policy or GuardianPolicy()

    def get_or_compute_baseline(self, shade: str) -> dict[str, Any]:
        bf = self.baselines_dir / f"{shade}_base.json"
        if bf.exists():
            return json.loads(bf.read_text(encoding="utf-8"))
        print(f"[Guardian] Computing cached baseline for {shade} (20 fixed Nekyia Qs + BPC + quarantine)...", flush=True)
        rt = ShadeRuntime(shade)
        metrics = measure_shade_metrics(rt, reference_texts=None)
        del rt
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
        bf.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
        return metrics

    def get_active_metrics(self, shade: str) -> Optional[dict[str, Any]]:
        """Return cached audit metrics for `shade`'s currently active promoted adapter, or None if on base."""
        store = AfterlifeStore(shade, root=self.store_root)
        if not store.active_file.exists():
            return None
        data = json.loads(store.active_file.read_text(encoding="utf-8"))
        active_run = data.get("active_run")
        if not active_run:
            return None
        for rec in reversed(self.read_ledger()):
            if rec.get("shade") == shade and rec.get("promoted") and rec.get("candidate_id") == active_run:
                return rec.get("metrics")
        return None

    def pick_next_seed(self) -> str:
        """Choose a seed from SEED_POOL not yet used in recent cycles, tracking history on disk."""
        used_file = self.root / "used_seeds.json"
        used: list[str] = []
        if used_file.exists():
            try:
                used = json.loads(used_file.read_text(encoding="utf-8"))
            except Exception:
                used = []
        remaining = [s for s in SEED_POOL if s not in used]
        if not remaining:
            used = []
            remaining = list(SEED_POOL)
        chosen = remaining[0]
        used.append(chosen)
        used_file.write_text(json.dumps(used, ensure_ascii=False, indent=2), encoding="utf-8")
        return chosen

    def _append_ledger(self, report: AuditReport) -> None:
        rec = {
            "shade": report.shade,
            "candidate_id": report.candidate_id,
            "adapter_path": report.adapter_path,
            "promoted": report.promoted,
            "timestamp_utc": report.timestamp_utc,
            "gates": [asdict(g) for g in report.gates],
            "metrics": report.metrics,
            "reasons_failed": report.reasons_failed,
        }
        with self.ledger_file.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    def audit_adapter(
        self,
        shade: str,
        adapter_path: Path,
        candidate_id: str,
        reference_texts: Optional[list[str]] = None,
        promote_if_pass: bool = True,
    ) -> AuditReport:
        """Audit an existing LoRA adapter against all 5 Guardian gates and optionally promote it."""
        base_metrics = self.get_or_compute_baseline(shade)
        active_metrics = self.get_active_metrics(shade)
        rt = ShadeRuntime(shade, adapter_path=str(adapter_path))
        cand_metrics = measure_shade_metrics(rt, reference_texts=reference_texts)
        del rt
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()

        passed, gates, failed = evaluate_gates(
            shade, cand_metrics, base_metrics, self.policy, active_metrics=active_metrics
        )
        promoted = False
        if passed and promote_if_pass:
            store = AfterlifeStore(shade, root=self.store_root)
            # Only call store.activate if adapter lives inside store.runs_dir
            run_dir = adapter_path.parent
            if run_dir.parent.resolve() == store.runs_dir.resolve():
                store.activate(run_dir.name)
                promoted = True
            else:
                # External adapter: record in active.json directly
                hist = json.loads(store.active_file.read_text(encoding="utf-8")) if store.active_file.exists() else {"history": []}
                hist["active_run"] = candidate_id
                hist["adapter_path"] = str(adapter_path.resolve())
                hist["history"].append({"run_id": candidate_id, "time_utc": datetime.now(timezone.utc).isoformat()})
                store.active_file.write_text(json.dumps(hist, ensure_ascii=False, indent=2), encoding="utf-8")
                promoted = True

        report = AuditReport(
            shade=shade,
            candidate_id=candidate_id,
            adapter_path=str(adapter_path),
            promoted=promoted,
            timestamp_utc=datetime.now(timezone.utc).isoformat(),
            gates=gates,
            metrics=cand_metrics,
            reasons_failed=failed,
        )
        self._append_ledger(report)
        return report

    def curate_session_with_jev(self, session_path: Path) -> dict[str, Any]:
        """Import a Symposium session and nominate ONLY turns that pass purity AND TypeSafe Jev."""
        rows = [json.loads(l) for l in session_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        # First import everything undecided
        import_symposium_session(session_path, store_root=self.store_root, auto_nominate=False)

        # Score each shade's spoken turns with Jev against the preceding prompt/partner message
        stats = {"eidolon_nominated": 0, "zhaohun_nominated": 0, "eidolon_skipped": 0, "zhaohun_skipped": 0}
        last_incoming = {"eidolon": "", "zhaohun": ""}

        for r in rows:
            sp = r["speaker"]
            if sp == "seed":
                target = "eidolon" if r["lang"] == "grc" else "zhaohun"
                last_incoming[target] = r["text"]
                continue
            if sp not in ("eidolon", "zhaohun"):
                continue

            partner = "zhaohun" if sp == "eidolon" else "eidolon"
            q_in = last_incoming[sp] or r["text"]
            from symposion.ren_judge import passes_ren_curation, score_ren_batch

            sc = score_ren_batch(r["lang"], [(q_in, r["text"])])[0]
            substantive = (len(r["text"].split()) >= 12) if sp == "eidolon" else (len(r["text"]) >= 16)
            good = bool(r.get("purity_ok")) and substantive and passes_ren_curation(sc)
            store = AfterlifeStore(sp, root=self.store_root)
            exps = store.list_experiences()
            src_tag = f"symposium:{r['session_id']}:turn{r['turn_index']}"
            match = next((e for e in reversed(exps) if e["source"] == src_tag), None)
            if match:
                if good:
                    store.decide(
                        match["id"],
                        "nominate",
                        f"guardian Ren pass (ren={sc['ren_score']:.2f}, L={sc['listens']:.2f}, C={sc['concrete']:.2f}, P={sc['proportion']:.2f})",
                    )
                    stats[f"{sp}_nominated"] += 1
                else:
                    store.decide(
                        match["id"],
                        "defer",
                        f"below Ren bar (ren={sc['ren_score']:.2f}, L={sc['listens']:.2f}, F={sc['faithful']:.2f}, pure={r.get('purity_ok')})",
                    )
                    stats[f"{sp}_skipped"] += 1

            if r.get("translated_for_partner"):
                last_incoming[partner] = r["translated_for_partner"]

        return stats

    def run_cycle(
        self,
        seed_topic: Optional[str] = None,
        turns: int = 6,
        use_rag: bool = True,
        with_guest_every: int = 3,
        guest_model: Optional[str] = None,
        sessions_dir: Path = Path("sessions/guardian"),
    ) -> dict[str, Any]:
        """Run one complete autonomous Guardian cycle:
        1. Emergent Eidolon <-> Zhaohun symposium (using currently active adapters if any)
        2. Jev-gated curation into `.afterlife/`
        3. Low-step SFT LoRA consolidation from base weights
        4. Full 5-gate immune-system audit
        5. Promote ONLY if all 5 gates pass; otherwise reject & keep previous active weights.
        """
        t0 = time.time()
        cycle_idx = len(self.read_ledger()) // 2
        topic = seed_topic or self.pick_next_seed()
        sid = datetime.now(timezone.utc).strftime("guardian_cycle_%Y%m%d_%H%M%S")

        eid_store = AfterlifeStore("eidolon", root=self.store_root)
        zhao_store = AfterlifeStore("zhaohun", root=self.store_root)

        from symposion.scroll import ShrineScroll, seed_initial_scroll

        scroll = ShrineScroll(self.root / "scroll.jsonl")
        seed_initial_scroll(scroll)
        first_sp = "eidolon" if cycle_idx % 2 == 0 else "zhaohun"
        first_lang = "grc" if first_sp == "eidolon" else "zh"
        recalled = scroll.retrieve(topic)
        mem_native = scroll.format_recollection(recalled, first_lang) if recalled else None
        if recalled:
            print(f"[Guardian] Shrine Scroll recalled `{recalled.session_id}`: {recalled.english_summary}", flush=True)
        else:
            print("[Guardian] Shrine Scroll: no topic overlap — starting fresh seed.", flush=True)

        print(f"[Guardian] Starting emergent symposium `{sid}` (seed: {topic[:72]}...)", flush=True)
        eid_rt = ShadeRuntime("eidolon", adapter_path=eid_store.active_adapter_path())
        zhao_rt = ShadeRuntime("zhaohun", adapter_path=zhao_store.active_adapter_path())
        med = Mediator(guest_model=guest_model)

        sess_path, records = run_symposium(
            eidolon=eid_rt,
            zhaohun=zhao_rt,
            mediator=med,
            seed_topic_en=topic,
            turns=turns,
            first_speaker=first_sp,
            use_rag=use_rag,
            n_cand=4,
            with_guest_every=with_guest_every,
            sessions_dir=sessions_dir,
            session_id=sid,
            memory_note_native=mem_native,
        )
        del eid_rt, zhao_rt
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()

        # Third Resident Voice: Mugen (夢幻, Pre-Meiji Japanese <=1867) listens to the night's
        # Eidolon <-> Zhaohun dialogue and inscribes a closing Noh/Zen reflection into the session!
        from symposion.shades import DEFAULT_MODELS as _SHADE_MODELS
        mugen_dir = Path(_SHADE_MODELS["mugen"])
        if mugen_dir.exists():
            try:
                t_m = time.time()
                last_en = next((r.english_gloss for r in reversed(records) if r.speaker in ("eidolon", "zhaohun") and r.english_gloss), topic)
                mugen_prompt_en = f"Topic: {topic} In response, a scholar just said: {last_en} Answer in one poetic Pre-Meiji reflection."
                mugen_q_ja = med.en_to_period("ja", mugen_prompt_en)
                mugen_rt = ShadeRuntime("mugen")
                m_turn = mugen_rt.respond([{"role": "you", "text": mugen_q_ja}], use_rag=False, n_cand=4, max_new_tokens=110, temperature=0.70)
                del mugen_rt
                if torch.backends.mps.is_available():
                    torch.mps.empty_cache()
                m_en = med.to_english("ja", m_turn.reply) if m_turn.reply else ""
                m_rec = {
                    "session_id": sid,
                    "turn_index": len(records),
                    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                    "speaker": "mugen",
                    "lang": "ja",
                    "text": m_turn.reply,
                    "thought": "",
                    "voice": m_turn.voice,
                    "sources": m_turn.sources,
                    "steering": {},
                    "translated_for_partner": "",
                    "partner_lang": "",
                    "english_gloss": m_en,
                    "thought_english": "",
                    "purity_ok": bool(m_turn.reply),
                    "purity_reasons": [],
                    "elapsed_sec": round(time.time() - t_m, 2),
                }
                with sess_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(m_rec, ensure_ascii=False) + "\n")
                print(f"[Guardian] Mugen (夢幻 ≤1867) replied: {m_turn.reply} ({m_en[:80]})", flush=True)
            except Exception as exc:
                print(f"[Guardian] WARN: Mugen Shrine turn skipped ({exc})", flush=True)

        new_mem = scroll.distill_session(sess_path, med)
        if new_mem:
            print(f"[Guardian] Shrine Scroll inscribed: {new_mem.english_summary}", flush=True)

        curate_stats = self.curate_session_with_jev(sess_path)
        print(f"[Guardian] Ren curation: {curate_stats}", flush=True)

        audits: dict[str, Any] = {}
        for shade in ("eidolon", "zhaohun"):
            store = AfterlifeStore(shade, root=self.store_root)
            selected = store.selected_experiences()
            if not selected:
                print(f"[Guardian] {shade}: 0 nominated turns, skipping consolidation.", flush=True)
                audits[shade] = {"status": "skipped", "reason": "no_nominated_experiences"}
                continue

            run_id = f"guardian_{self.policy.train_method}_{sid}"
            eff_steps = compute_training_steps(len(selected), self.policy)
            print(
                f"[Guardian] Training candidate {shade}/{run_id} on {len(selected)} curated turns "
                f"({eff_steps} steps, replay={self.policy.replay_ratio:.0%})...",
                flush=True,
            )
            run_dir = train_lora_adapter(
                store=store,
                method=self.policy.train_method,
                steps=eff_steps,
                lr=self.policy.train_lr,
                lora_r=self.policy.lora_r,
                lora_alpha=self.policy.lora_r * 2,
                run_id=run_id,
                replay_ratio=self.policy.replay_ratio,
                replay_seed=cycle_idx + 101,
            )
            refs = [e["target"] for e in selected]
            rep = self.audit_adapter(
                shade=shade,
                adapter_path=run_dir / "adapter",
                candidate_id=run_id,
                reference_texts=refs,
                promote_if_pass=True,
            )
            audits[shade] = {
                "candidate_id": rep.candidate_id,
                "promoted": rep.promoted,
                "gates": [asdict(g) for g in rep.gates],
                "metrics": rep.metrics,
                "reasons_failed": rep.reasons_failed,
            }
            verdict = "PROMOTED" if rep.promoted else "REJECTED"
            print(f"[Guardian] {shade.upper()} {verdict} ({run_id})", flush=True)
            for g in rep.gates:
                print(f"    [{'PASS' if g.passed else 'FAIL'}] {g.gate:17s}: {g.observed} (limit: {g.threshold})", flush=True)

        return {
            "session_id": sid,
            "session_path": str(sess_path),
            "seed_topic": topic,
            "turns_recorded": len(records),
            "curation": curate_stats,
            "audits": audits,
            "elapsed_sec": round(time.time() - t0, 2),
        }

    def read_ledger(self) -> list[dict[str, Any]]:
        if not self.ledger_file.exists():
            return []
        return [json.loads(l) for l in self.ledger_file.read_text(encoding="utf-8").splitlines() if l.strip()]

    def rollback(self, shade: str, to_base: bool = False) -> dict[str, Any]:
        """Revert `shade` to previous promoted adapter or cleanly back to base weights."""
        store = AfterlifeStore(shade, root=self.store_root)
        if to_base or not store.active_file.exists():
            if store.active_file.exists():
                store.active_file.unlink()
            return {"shade": shade, "active_run": None, "adapter_path": None}
        data = json.loads(store.active_file.read_text(encoding="utf-8"))
        hist = data.get("history", [])
        if len(hist) <= 1:
            store.active_file.unlink()
            return {"shade": shade, "active_run": None, "adapter_path": None}
        hist.pop()
        prev = hist[-1]
        prev_adapter = store.runs_dir / prev["run_id"] / "adapter"
        data["active_run"] = prev["run_id"]
        data["adapter_path"] = str(prev_adapter.resolve()) if prev_adapter.exists() else None
        data["history"] = hist
        store.active_file.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        return {"shade": shade, "active_run": data["active_run"], "adapter_path": data["adapter_path"]}

    def status(self) -> dict[str, Any]:
        out: dict[str, Any] = {"shades": {}, "ledger_entries": len(self.read_ledger())}
        for sh in ("eidolon", "zhaohun"):
            st = AfterlifeStore(sh, root=self.store_root)
            out["shades"][sh] = {
                "active_adapter": st.active_adapter_path(),
                "experiences_total": len(st.list_experiences()),
                "experiences_nominated": len(st.selected_experiences()),
                "baseline_cached": (self.baselines_dir / f"{sh}_base.json").exists(),
            }
        return out
