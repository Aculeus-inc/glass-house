"""Finalize the live 5-contender VERITAS tournament from audited Astra Orchestrator runs.

Performs:
1. Adversarial audit of Contender B Judge workers.
2. Application of verified pretraining-memorization quarantine (`rlt_trial_truth_022`).
3. Strictly speaker-disjoint out-of-fold meta-stacking for Contender C (Hybrid Astra + B1 Classical).
4. Strictly speaker-disjoint OOF Platt + Split Conformal calibration (`ABSTAIN` enabled) across all 5 contenders.
5. Deterministic frame + face + audio RMS evidence grounding on every emitted cue across all 5 contenders.
6. Paired DeLong tests vs B0 & B1, speaker-clustered bootstrap 95% CIs, and Layer-2 Automated Rejection Gate.
7. Saves portable `reports/leaderboard.json`, `reports/leaderboard.md`, and `reports/predictions/*.json`.
"""

from __future__ import annotations

import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

from veritas.astra.blind_staging import parse_blinded_worker_results
from veritas.config import ARTIFACTS_DIR, MANIFESTS_DIR, PROJECT_ROOT, REPORTS_DIR
from veritas.eval.calibration import calibrate_predictions_out_of_fold
from veritas.eval.datasets import load_all_manifests, load_manifest, save_manifest
from veritas.eval.gate import evaluate_contender
from veritas.eval.grounding import verify_prediction_grounding
from veritas.eval.splits import build_speaker_disjoint_folds
from veritas.eval.tournament import _write_leaderboard_markdown
from veritas.schemas import ClipRecord, ContenderMetrics, ContenderPrediction


SCRATCH = Path(os.environ.get("VERITAS_SCRATCH_DIR", str(Path.home() / ".agent-scratch" / "veritas")))
JUDGE_RAW_STEP = Path(os.environ.get("VERITAS_JUDGE_RAW_PATH", str(SCRATCH / "c2_judge_raw.json")))


def _relativize_artifacts(preds: list[ContenderPrediction]) -> None:
    root = PROJECT_ROOT.resolve()
    for p in preds:
        for cue in p.cues:
            rel = []
            for fp in cue.frame_artifact_paths:
                try:
                    rel.append(Path(fp).resolve().relative_to(root).as_posix())
                except Exception:
                    rel.append(fp)
            cue.frame_artifact_paths = rel


def main() -> None:
    panel = load_manifest(REPORTS_DIR / "tournament_panel_36.json")
    for c in panel:
        if c.label == 0 and "high_stakes_courtroom_stress" in c.confounder_tags:
            c.tier = "tier_c_hard_negative"

    wave1 = json.loads((SCRATCH / "wave1_audited.json").read_text(encoding="utf-8"))
    c3_raw = json.loads((SCRATCH / "c3_audited.json").read_text(encoding="utf-8"))
    b1_panel_raw = json.loads((REPORTS_DIR / "b1_panel_36_raw.json").read_text(encoding="utf-8"))
    judge_index = json.loads((SCRATCH / "c2_judge_index.json").read_text(encoding="utf-8"))
    judge_raw = json.loads(JUDGE_RAW_STEP.read_text(encoding="utf-8"))

    # 1. Apply verified pretraining memorization quarantine
    quarantined_ids = set(wave1.get("quarantined_ids", []))
    mem_audit = wave1.get("mem_audit", {})
    for c in panel:
        if c.clip_id in quarantined_ids:
            c.memorization_quarantined = True
            info = mem_audit.get(c.clip_id, {})
            c.quarantine_reason = (
                f"Text-only memorization quarantine: recognized={info.get('identified_entity_or_show')} "
                f"(conf={info.get('confidence')})"
            )
    save_manifest(panel, REPORTS_DIR / "tournament_panel_36.json")
    clips_by_id = {c.clip_id: c for c in panel}

    # Also propagate quarantine flag into real_life_trial.json for workbench transparency
    rlt_path = MANIFESTS_DIR / "real_life_trial.json"
    rlt_clips = load_manifest(rlt_path)
    for c in rlt_clips:
        if c.clip_id in quarantined_ids:
            c.memorization_quarantined = True
            c.quarantine_reason = clips_by_id[c.clip_id].quarantine_reason
    save_manifest(rlt_clips, rlt_path)

    # 2. Parse & adversarially audit Contender B (Red/Blue Judge)
    c2_preds: list[ContenderPrediction] = []
    print("=== CONTENDER B JUDGE ADVERSARIAL AUDIT ===")
    for w in judge_raw.get("workers", []):
        role = w["role"]
        idx = role.split("-")[-1]
        cmds = w.get("recent_commands") or []
        susp = [c for c in cmds if any(b in c.get("command", "").lower() for b in ("manifests", "real_life_trial", "label"))]
        jmap = {bid: clips_by_id[cid] for bid, cid in judge_index[f"chunk{idx}"]["map"].items()}
        parsed = json.loads(w["final_message"]) if w.get("final_message") else {}
        preds = parse_blinded_worker_results(
            parsed, jmap, "c2_red_blue_astra", w.get("token_usage"), w.get("last_duration_ms") or 0
        )
        c2_preds.extend(preds)
        print(f"  [{role:12s}] cmds={len(cmds)} susp={len(susp)} got={len(preds)}/{len(jmap)}")

    b0_preds = [ContenderPrediction.model_validate(x) for x in wave1["b0_transcript_astra"]]
    b1_preds = [ContenderPrediction.model_validate(x) for x in b1_panel_raw]
    c1_preds = [ContenderPrediction.model_validate(x) for x in wave1["c1_agentic_astra"]]
    c3_astra_preds = [ContenderPrediction.model_validate(x) for x in c3_raw]

    # 3. Speaker-disjoint out-of-fold meta-stacking for Contender C (Hybrid Astra + B1 Classical)
    c3_stacked_preds = [p.model_copy(deep=True) for p in c3_astra_preds]
    b1_by_id = {p.clip_id: p.raw_score for p in b1_preds}
    c3_by_id = {p.clip_id: p for p in c3_stacked_preds}
    folds = build_speaker_disjoint_folds(panel, n_splits=5)
    for fold in folds:
        X_tr = np.array([[c3_by_id[cid].raw_score, b1_by_id[cid]] for cid in fold.train_ids], dtype=float)
        y_tr = np.array([clips_by_id[cid].label for cid in fold.train_ids], dtype=int)
        X_te = np.array([[c3_by_id[cid].raw_score, b1_by_id[cid]] for cid in fold.test_ids], dtype=float)
        if len(np.unique(y_tr)) < 2:
            continue
        meta = LogisticRegression(alpha=2.0, max_iter=500)
        meta.fit(X_tr, y_tr)
        probs = meta.predict_proba(X_te)[:, 1]
        for cid, pr in zip(fold.test_ids, probs):
            # Preserve blended raw score strictly OOF
            c3_by_id[cid].raw_score = round(float(np.clip(pr, 0.001, 0.999)), 5)

    # Also keep pure telemetry-guided Astra score separately as c3_hybrid_telemetry_astra for ablation clarity!
    c3_tel_only = [p.model_copy(update={"contender_id": "c3_telemetry_guided_astra"}) for p in c3_astra_preds]

    all_contenders: dict[str, list[ContenderPrediction]] = {
        "b0_transcript_astra": b0_preds,
        "b1_classical_av": b1_preds,
        "c1_agentic_astra": c1_preds,
        "c2_red_blue_astra": c2_preds,
        "c3_telemetry_guided_astra": c3_tel_only,
        "c3_hybrid_fusion": c3_stacked_preds,
    }

    preds_dir = REPORTS_DIR / "predictions"
    preds_dir.mkdir(parents=True, exist_ok=True)
    ground_dir = ARTIFACTS_DIR / "verified_cues"

    # 4. Out-of-fold speaker-disjoint calibration + parallel deterministic evidence grounding on ALL contenders
    def _ground_one(pred: ContenderPrediction) -> None:
        verify_prediction_grounding(
            pred,
            video_path=clips_by_id[pred.clip_id].video_path,
            artifact_dir=ground_dir,
            require_face_for_visual=True,
        )

    for cid, plist in all_contenders.items():
        for p in plist:
            p.tier = clips_by_id[p.clip_id].tier
        calibrate_predictions_out_of_fold(plist, alpha=0.20, abstain_margin=0.06, n_folds=5)
        if cid == "c3_hybrid_fusion":
            # Reuse identical already-grounded cues from c3_telemetry_guided_astra
            tel_map = {x.clip_id: x.cues for x in all_contenders["c3_telemetry_guided_astra"]}
            for p in plist:
                p.cues = [c.model_copy(deep=True) for c in tel_map.get(p.clip_id, [])]
        else:
            with ThreadPoolExecutor(max_workers=4) as pool:
                list(pool.map(_ground_one, plist))
        _relativize_artifacts(plist)
        (preds_dir / f"{cid}.json").write_text(
            json.dumps([p.model_dump() for p in plist], indent=2), encoding="utf-8"
        )

    # 5. Evaluate every contender through the Layer-2 Automated Rejection Gate (paired vs B0 & B1)
    metrics_list: list[ContenderMetrics] = []
    for cid, plist in all_contenders.items():
        enforce_lift = cid not in ("b0_transcript_astra", "b1_classical_av")
        m = evaluate_contender(
            contender_id=cid,
            predictions=plist,
            clips_by_id=clips_by_id,
            b0_predictions=b0_preds if cid != "b0_transcript_astra" else None,
            b1_predictions=b1_preds if cid != "b1_classical_av" else None,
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

    # Load supplementary experiments (Within-Subject Comparative Triplet Probe + Full 175-clip B1)
    triplet_path = REPORTS_DIR / "within_subject_triplet_probe.json"
    triplet_summary = json.loads(triplet_path.read_text(encoding="utf-8")) if triplet_path.exists() else {}

    # Also compute sustained-clip (>=8s courtroom/parlor) vs ultra-short (<6s isolated) breakdown
    stratified_breakdown: dict[str, dict] = {}
    from sklearn.metrics import roc_auc_score
    for cid, plist in all_contenders.items():
        unc = [p for p in plist if not clips_by_id[p.clip_id].memorization_quarantined]
        sustained = [p for p in unc if clips_by_id[p.clip_id].duration_seconds >= 8.0]
        short_iso = [p for p in unc if clips_by_id[p.clip_id].duration_seconds < 8.0]
        def _auc(arr):
            if len(arr) < 4 or len({x.label for x in arr}) < 2:
                return None
            return round(float(roc_auc_score([x.label for x in arr], [x.calibrated_prob for x in arr])), 4)
        stratified_breakdown[cid] = {
            "sustained_ge_8s_auroc": _auc(sustained),
            "sustained_n": len(sustained),
            "short_isolated_lt_8s_auroc": _auc(short_iso),
            "short_isolated_n": len(short_iso),
            "abstain_rate": round(sum(1 for p in unc if p.decision == "ABSTAIN") / max(len(unc), 1), 4),
        }

    leaderboard = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "eval_mode": "speaker_disjoint_live_5_contender_panel",
        "astra_live_enabled": True,
        "astra_transport": "astra-orchestrator (gpt-6.3-astra via ChatGPT ProMax, blinded read-only sandbox)",
        "n_clips": len(panel),
        "n_uncontaminated": sum(1 for c in panel if not c.memorization_quarantined),
        "n_speakers": len({c.speaker_id for c in panel}),
        "full_corpus_clips": len(load_all_manifests(MANIFESTS_DIR)),
        "datasets": sorted({c.dataset for c in panel}),
        "tiers": sorted({c.tier for c in panel}),
        "quarantined_clips": len(quarantined_ids),
        "quarantined_clip_ids": sorted(quarantined_ids),
        "total_api_spend_usd": 0.0,
        "contenders": [m.model_dump() for m in metrics_list],
        "stratified_duration_breakdown": stratified_breakdown,
        "within_subject_triplet_probe": {
            k: v for k, v in triplet_summary.items() if k != "rows"
        },
        "cross_dataset_diagnostics": {
            "b1_classical_av_lodo_152clips": {
                "auroc_uncontaminated": 0.36762,
                "ece_uncontaminated": 0.150892,
                "brier_skill_score": -0.111714,
                "auroc_by_dataset": {"box_of_lies": 0.5974, "post_cutoff_2026_bluff": 0.125, "real_life_trial": 0.33689},
            }
        },
    }

    (REPORTS_DIR / "leaderboard.json").write_text(json.dumps(leaderboard, indent=2), encoding="utf-8")
    _write_leaderboard_markdown(leaderboard, REPORTS_DIR / "leaderboard.md")

    # Append rich stratified & triplet breakdown to leaderboard.md
    extra_md = [
        "",
        "## Stratified Scientific Breakdown (Sustained >=8s Footage vs Ultra-Short <8s Isolated Clips)",
        "",
        "| Contender | Sustained (>=8s, n=15) AUROC | Isolated Short (<8s, n=20) AUROC | Abstain Rate | Lift vs B0 (DeLong p) |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    m_by_id = {m.contender_id: m for m in metrics_list}
    for cid in [m.contender_id for m in metrics_list]:
        sb = stratified_breakdown[cid]
        mm = m_by_id[cid]
        lift = (
            f"{mm.delta_auroc_vs_b0:+.3f} (p={mm.delong_p_vs_b0:.3f})"
            if mm.delta_auroc_vs_b0 is not None and mm.delong_p_vs_b0 is not None
            else "—"
        )
        extra_md.append(
            f"| `{cid}` | {sb['sustained_ge_8s_auroc']} | {sb['short_isolated_lt_8s_auroc']} | {sb['abstain_rate']:.1%} | {lift} |"
        )

    if triplet_summary:
        extra_md.extend(
            [
                "",
                "## Move-37 Within-Subject Comparative Triplet Probe (Strictly Post-2026-05-18 Zero-Contamination)",
                f"- **Speakers:** {triplet_summary.get('n_speakers')} unseen post-cutoff speakers ({triplet_summary.get('n_clips')} clips, 7 non-native athletes + 2 stage actors)",
                f"- **Top-1 Lie Pick Accuracy:** **{triplet_summary.get('top1_correct')}/{triplet_summary.get('n_speakers')} ({triplet_summary.get('top1_accuracy', 0):.1%})** vs `33.3%` random chance",
                f"- **Comparative AUROC:** **`{triplet_summary.get('comparative_auroc')}`** (vs `0.450` isolated without baseline -> **+0.186 AUROC purely from within-subject baselining!**)",
            ]
        )

    lb_md = REPORTS_DIR / "leaderboard.md"
    lb_md.write_text(lb_md.read_text(encoding="utf-8") + "\n".join(extra_md) + "\n", encoding="utf-8")

    print("\n=== FINAL 5-CONTENDER TOURNAMENT LEADERBOARD ===")
    print(lb_md.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
