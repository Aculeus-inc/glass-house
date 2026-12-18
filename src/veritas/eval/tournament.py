"""Automated 5-contender VERITAS tournament orchestrator, leaderboard, and IMPOSSIBLE.md logger."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Optional

from veritas.astra.responses_runner import AstraResponsesRunner, BudgetLedger
from veritas.config import ARTIFACTS_DIR, ASTRA_MODEL_ID, PROJECT_ROOT, REPORTS_DIR
from veritas.contenders.b0_transcript import Baseline0TranscriptAstra
from veritas.contenders.b1_classical import Baseline1ClassicalAV
from veritas.contenders.c1_agentic_astra import ContenderAAgenticAstra
from veritas.contenders.c2_red_blue_astra import ContenderBRedBlueAstra
from veritas.contenders.c3_hybrid_fusion import ContenderCHybridFusion
from veritas.eval.ablations import probe_clip_memorization_text_only
from veritas.eval.calibration import calibrate_predictions_out_of_fold
from veritas.eval.gate import evaluate_contender
from veritas.eval.grounding import verify_prediction_grounding
from veritas.eval.splits import validate_manifest_integrity
from veritas.schemas import ClipRecord, ContenderMetrics, ContenderPrediction


def run_tournament(
    clips: list[ClipRecord],
    run_astra_contenders: bool = True,
    contenders_filter: Optional[list[str]] = None,
    run_memorization_audit: bool = False,
    max_budget_usd: float = 15.0,
    target_fps: float = 15.0,
    eval_mode: str = "speaker_disjoint",
    reports_dir: Path = REPORTS_DIR,
) -> dict:
    """Run the frozen tournament across Baseline 1 (+ B0, C1, C2, C3 when Astra API is active)."""
    validate_manifest_integrity(clips)
    reports_dir.mkdir(parents=True, exist_ok=True)
    preds_dir = reports_dir / "predictions"
    preds_dir.mkdir(parents=True, exist_ok=True)
    ground_dir = ARTIFACTS_DIR / "verified_cues"

    ledger = BudgetLedger(max_budget_usd=max_budget_usd)
    runner = AstraResponsesRunner(model=ASTRA_MODEL_ID, ledger=ledger) if run_astra_contenders else None

    # Optional pretraining memorization quarantine audit on pre-cutoff Tier A clips
    quarantined_count = 0
    if run_memorization_audit and runner is not None:
        for c in clips:
            if c.tier == "tier_a_public" and c.transcript and not c.memorization_quarantined:
                q, reason = probe_clip_memorization_text_only(c, runner)
                if q:
                    c.memorization_quarantined = True
                    c.quarantine_reason = reason
                    quarantined_count += 1

    clips_by_id = {c.clip_id: c for c in clips}
    active = set(contenders_filter) if contenders_filter else None

    def _want(cid: str) -> bool:
        return active is None or cid in active

    all_preds: dict[str, list[ContenderPrediction]] = {}

    # Always run Baseline 1 (100% local deterministic MediaPipe 52-blendshape + 100Hz prosody)
    b1_engine = Baseline1ClassicalAV(n_splits=5, target_fps=target_fps, eval_mode=eval_mode)
    if _want("b1_classical_av"):
        print(f"[Tournament] Running Baseline 1 (b1_classical_av, mode={eval_mode}) on {len(clips)} clips...")
        b1_preds = b1_engine.predict_batch(clips)
        all_preds["b1_classical_av"] = b1_preds

    if run_astra_contenders and runner is not None:
        if _want("b0_transcript_astra"):
            print(f"[Tournament] Running Baseline 0 (b0_transcript_astra) on {len(clips)} clips...")
            all_preds["b0_transcript_astra"] = Baseline0TranscriptAstra(runner).predict_batch(clips)
        if _want("c1_agentic_astra"):
            print(f"[Tournament] Running Contender A (c1_agentic_astra) on {len(clips)} clips...")
            all_preds["c1_agentic_astra"] = ContenderAAgenticAstra(runner).predict_batch(clips)
        if _want("c2_red_blue_astra"):
            print(f"[Tournament] Running Contender B (c2_red_blue_astra) on {len(clips)} clips...")
            all_preds["c2_red_blue_astra"] = ContenderBRedBlueAstra(runner).predict_batch(clips)
        if _want("c3_hybrid_fusion"):
            print(f"[Tournament] Running Contender C (c3_hybrid_fusion) on {len(clips)} clips...")
            all_preds["c3_hybrid_fusion"] = ContenderCHybridFusion(
                runner, classical_baseline=b1_engine
            ).predict_batch(clips, classical_preds=all_preds.get("b1_classical_av"))

    # Strictly speaker-disjoint OOF calibration + deterministic evidence grounding on EVERY contender
    for cid, plist in all_preds.items():
        print(f"[Tournament] Calibrating OOF & verifying cue grounding for {cid}...")
        calibrate_predictions_out_of_fold(plist, alpha=0.20, abstain_margin=0.08, n_folds=5)
        for pred in plist:
            clip = clips_by_id[pred.clip_id]
            verify_prediction_grounding(
                pred,
                video_path=clip.video_path,
                artifact_dir=ground_dir,
                require_face_for_visual=True,
            )
        (preds_dir / f"{cid}.json").write_text(
            json.dumps([p.model_dump() for p in plist], indent=2),
            encoding="utf-8",
        )

    # Evaluate every contender through the Layer-2 Automated Rejection Gate
    b0_p = all_preds.get("b0_transcript_astra")
    b1_p = all_preds.get("b1_classical_av")
    metrics_list: list[ContenderMetrics] = []
    for cid, plist in all_preds.items():
        enforce_lift = cid not in ("b0_transcript_astra", "b1_classical_av")
        m = evaluate_contender(
            contender_id=cid,
            predictions=plist,
            clips_by_id=clips_by_id,
            b0_predictions=b0_p if cid != "b0_transcript_astra" else None,
            b1_predictions=b1_p if cid != "b1_classical_av" else None,
            enforce_baseline_lift=enforce_lift,
        )
        metrics_list.append(m)

    metrics_list.sort(
        key=lambda m: (
            1 if m.gate_passed else 0,
            m.auroc_uncontaminated if m.auroc_uncontaminated is not None else -1.0,
        ),
        reverse=True,
    )

    # Also compute explicit cross-dataset (Leave-One-Dataset-Out) diagnostics if >=2 datasets exist
    cross_dataset_report: dict = {}
    if len({c.dataset for c in clips}) >= 2 and eval_mode != "cross_dataset" and _want("b1_classical_av"):
        print("[Tournament] Computing Leave-One-Dataset-Out cross-domain generalization check for Baseline 1...")
        lodo_engine = Baseline1ClassicalAV(n_splits=5, target_fps=target_fps, eval_mode="cross_dataset")
        lodo_preds = lodo_engine.predict_batch(clips)
        calibrate_predictions_out_of_fold(lodo_preds, alpha=0.20, abstain_margin=0.08, n_folds=5)
        lodo_m = evaluate_contender(
            contender_id="b1_classical_av_lodo",
            predictions=lodo_preds,
            clips_by_id=clips_by_id,
            enforce_baseline_lift=False,
        )
        cross_dataset_report["b1_classical_av_lodo"] = lodo_m.model_dump()

    leaderboard = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "eval_mode": eval_mode,
        "astra_live_enabled": run_astra_contenders,
        "n_clips": len(clips),
        "n_speakers": len({c.speaker_id for c in clips}),
        "datasets": sorted({c.dataset for c in clips}),
        "tiers": sorted({c.tier for c in clips}),
        "quarantined_clips": quarantined_count,
        "total_api_spend_usd": round(ledger.spent_usd, 6),
        "contenders": [m.model_dump() for m in metrics_list],
        "cross_dataset_diagnostics": cross_dataset_report,
    }

    (reports_dir / "leaderboard.json").write_text(json.dumps(leaderboard, indent=2), encoding="utf-8")
    _write_leaderboard_markdown(leaderboard, reports_dir / "leaderboard.md")
    return leaderboard


def _write_leaderboard_markdown(lb: dict, path: Path) -> None:
    lines = [
        "# VERITAS Tournament Leaderboard",
        "",
        f"- **Generated (UTC):** {lb['timestamp_utc']}",
        f"- **Eval Mode:** `{lb['eval_mode']}` | **Astra Live API:** `{lb['astra_live_enabled']}`",
        f"- **Corpus:** {lb['n_clips']} clips | {lb['n_speakers']} unique speakers | datasets: `{', '.join(lb['datasets'])}`",
        f"- **Total OpenAI API Spend:** `${lb['total_api_spend_usd']:.4f}`",
        "",
        "| Contender | AUROC (95% CI) | ECE | Brier Skill | Sel Acc (30% / 50% / 100%) | Stress FPR | Grounding | $/min | Gate |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for m in lb["contenders"]:
        auc = f"{m['auroc_uncontaminated']:.3f}" if m["auroc_uncontaminated"] is not None else "n/a"
        ci = (
            f" ({m['auroc_ci_low']:.2f}-{m['auroc_ci_high']:.2f})"
            if m["auroc_ci_low"] is not None and m["auroc_ci_high"] is not None
            else ""
        )
        ece = f"{m['ece_uncontaminated']:.3f}" if m["ece_uncontaminated"] is not None else "n/a"
        bss = f"{m['brier_skill_score']:+.3f}" if m["brier_skill_score"] is not None else "n/a"
        sa = m.get("selective_accuracy_at_coverage", {})
        sa_str = f"{sa.get('30%', 'n/a')} / {sa.get('50%', 'n/a')} / {sa.get('100%', 'n/a')}"
        fpr = f"{m['hard_negative_fpr']:.1%}" if m["hard_negative_fpr"] is not None else "n/a"
        grd = f"{m['grounding_verified_rate']:.1%}" if m["grounding_verified_rate"] is not None else "n/a"
        cost = f"${m['cost_per_video_minute_usd']:.3f}"
        gate = "PASS" if m["gate_passed"] else "FAIL"
        lines.append(
            f"| `{m['contender_id']}` | {auc}{ci} | {ece} | {bss} | {sa_str} | {fpr} | {grd} | {cost} | **{gate}** |"
        )

    lines.append("")
    lines.append("## Per-Dataset AUROC & Gate Failures")
    for m in lb["contenders"]:
        lines.append(f"- **`{m['contender_id']}`** per-dataset AUROC: `{m['auroc_by_dataset']}`")
        if m["gate_failures"]:
            for fail in m["gate_failures"]:
                lines.append(f"  - REJECT: {fail}")

    if lb.get("cross_dataset_diagnostics"):
        lines.append("")
        lines.append("## Leave-One-Dataset-Out (Cross-Domain) Diagnostics")
        for k, dm in lb["cross_dataset_diagnostics"].items():
            lines.append(
                f"- **`{k}`**: overall cross-domain AUROC=`{dm['auroc_uncontaminated']}`, "
                f"per-dataset=`{dm['auroc_by_dataset']}`, ECE=`{dm['ece_uncontaminated']}`, "
                f"Brier Skill=`{dm['brier_skill_score']}`"
            )

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def append_impossible_entry(
    title: str,
    diagnosis: str,
    model_harness: str,
    goal: str,
    prompt_summary: str,
    context: str,
    failing_check: str,
    next_try: str,
    path: Path = PROJECT_ROOT / "IMPOSSIBLE.md",
) -> Path:
    """Append a structured Honest Wall Protocol entry to IMPOSSIBLE.md."""
    date_str = time.strftime("%Y-%m-%d", time.gmtime())
    if not path.exists():
        header = (
            "# IMPOSSIBLE.md\n\n"
            "Empirical log of ambitious tasks and verification bars that failed or hit a real ceiling "
            "under strict verification. Re-run entries as keys, datasets, checks, or models improve.\n\n---\n"
        )
        path.write_text(header, encoding="utf-8")

    entry = (
        f"\n## [{date_str}] {title}\n\n"
        f"- **Status:** `OPEN`\n"
        f"- **Diagnosis:** `{diagnosis}`\n"
        f"- **Model / Harness:** {model_harness}\n"
        f"- **Goal:** {goal}\n"
        f"- **Prompt used:**\n  > {prompt_summary}\n"
        f"- **Context:** {context}\n"
        f"- **Failing check:** {failing_check}\n"
        f"- **Next time, try:** {next_try}\n"
    )
    with path.open("a", encoding="utf-8") as f:
        f.write(entry)
    return path
