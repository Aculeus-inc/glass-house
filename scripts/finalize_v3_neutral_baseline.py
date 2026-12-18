"""Finalize the VERITAS v3 Known-Truthful Neutral Baseline controlled experiment.

Compares v3 (same-speaker Episode 1 pre-role-assignment KNOWN-TRUTHFUL NEUTRAL BASELINE)
against v2 (unlabeled sibling Roundtable baseline), Stage-1 examiner-only, B0 transcript,
and B1 classical AV on the EXACT SAME n=53 strictly post-May 2026 *The Traitors* clips
(30 Traitor lies / 23 Faithful truths across 10 unseen speakers).

Outputs:
  - reports/predictions/c5_veritas_v3_neutral_baseline.json
  - reports/leaderboard_v3_neutral_baseline.json
  - reports/leaderboard_v3_neutral_baseline.md
  - updates reports/leaderboard.json with top-level "v3_neutral_baseline" block
"""

from __future__ import annotations

import json
import os
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import roc_auc_score

from veritas.astra.blind_staging import merge_v2_examiner_and_judge
from veritas.config import ARTIFACTS_DIR, MANIFESTS_DIR, PROJECT_ROOT, REPORTS_DIR
from veritas.eval.calibration import calibrate_predictions_out_of_fold, delong_paired_test
from veritas.eval.datasets import load_manifest
from veritas.eval.gate import evaluate_contender
from veritas.eval.grounding import verify_prediction_grounding
from veritas.eval.intake import IntakeDecision
from veritas.schemas import ClipRecord, ContenderPrediction

SCRATCH = Path(
    os.environ.get("VERITAS_V3_SCRATCH", str(Path.home() / ".agent-scratch" / "veritas_v3_eval"))
)
V3_CONTENDER_ID = "c5_veritas_v3_neutral_baseline"


def _safe_auc(y: list[int], s: list[float]) -> float | None:
    if len(set(y)) < 2 or len(y) < 4:
        return None
    return round(float(roc_auc_score(np.asarray(y), np.asarray(s))), 4)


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


def _recalibrate_subset(preds: list[ContenderPrediction], label: str) -> list[ContenderPrediction]:
    cloned = [ContenderPrediction.model_validate(p.model_dump()) for p in preds]
    for p in cloned:
        p.calibrated_prob = None
        p.ci_low = None
        p.ci_high = None
        p.decision = None
        p.contender_id = label
    calibrate_predictions_out_of_fold(cloned, n_folds=5, alpha=0.20, abstain_margin=0.08)
    return cloned


def main() -> None:
    index = json.loads((SCRATCH / "v3_staging_index.json").read_text(encoding="utf-8"))
    stage1_raw = json.loads((SCRATCH / "v3_stage1_all.json").read_text(encoding="utf-8"))
    stage2_raw = json.loads((SCRATCH / "v3_stage2_all.json").read_text(encoding="utf-8"))

    panel = load_manifest(MANIFESTS_DIR / "post_cutoff_tier_b.json")
    clips_by_id = {c.clip_id: c for c in panel}
    target_ids: list[str] = index["target_clip_ids"]
    target_clips = [clips_by_id[cid] for cid in target_ids]
    target_set = set(target_ids)

    blind_to_clip: dict[str, ClipRecord] = {}
    intake_map: dict[str, IntakeDecision] = {}
    for b in index["batches"]:
        for bid, cid in b["blind_to_clip_id"].items():
            clip = clips_by_id[cid]
            blind_to_clip[bid] = clip
            intake_map[cid] = IntakeDecision(
                clip_id=cid,
                status="ELIGIBLE_WITH_BASELINE",
                auto_abstain=False,
                reason="Verified Episode 1 pre-role-assignment known-truthful neutral baseline.",
                reference_clip_ids=[f"v3_neutral_base_{clip.speaker_id}"],
                comparative_group_ids=[],
            )

    missing_s1 = [bid for bid in blind_to_clip if bid not in stage1_raw]
    missing_s2 = [bid for bid in blind_to_clip if bid not in stage2_raw]
    if missing_s1 or missing_s2:
        raise RuntimeError(f"Incomplete v3 results: missing_s1={missing_s1}, missing_s2={missing_s2}")

    # 1. Build v3 Full (Stage 1 Neutral Examiner + Stage 2 Blinded Adversarial Judge)
    v3_preds = merge_v2_examiner_and_judge(
        examiner_rows_by_blind=stage1_raw,
        judge_rows_by_blind=stage2_raw,
        blind_to_clip=blind_to_clip,
        intake_map=intake_map,
        contender_id=V3_CONTENDER_ID,
    )
    v3_preds.sort(key=lambda p: target_ids.index(p.clip_id))

    # Ground every v3 cue against source MP4 (reuse cached grounding if already verified on disk)
    pred_out = REPORTS_DIR / "predictions" / f"{V3_CONTENDER_ID}.json"
    cached_v3 = {}
    if pred_out.exists():
        cached_v3 = {r["clip_id"]: ContenderPrediction.model_validate(r) for r in json.loads(pred_out.read_text(encoding="utf-8"))}
    out_dir = ARTIFACTS_DIR / V3_CONTENDER_ID
    out_dir.mkdir(parents=True, exist_ok=True)
    for p in v3_preds:
        prev = cached_v3.get(p.clip_id)
        if prev and len(prev.cues) == len(p.cues) and all(c.verified is not None for c in prev.cues):
            p.cues = prev.cues
            continue
        if p.cues:
            verify_prediction_grounding(
                p,
                clips_by_id[p.clip_id].video_path,
                artifact_dir=out_dir / p.clip_id,
            )
    _relativize_artifacts(v3_preds)
    calibrate_predictions_out_of_fold(v3_preds, n_folds=5, alpha=0.20, abstain_margin=0.08)

    # Save v3 predictions artifact
    pred_out.write_text(
        json.dumps([p.model_dump() for p in v3_preds], indent=2),
        encoding="utf-8",
    )

    # 2. Build Stage-1-only v3 ablation (neutral baseline examiner without Stage-2 judge)
    s1_only_judge_proxy = {
        bid: {
            "blind_id": bid,
            "binary_leaning": row["binary_leaning"],
            "deception_signal_score": row["deception_signal_score"],
            "verbal_confidence": row["verbal_confidence"],
            "adjudication_summary": row["summary"],
            "strongest_benign_explanation": row["strongest_benign_explanation"],
        }
        for bid, row in stage1_raw.items()
    }
    v3_s1_preds = merge_v2_examiner_and_judge(
        examiner_rows_by_blind=stage1_raw,
        judge_rows_by_blind=s1_only_judge_proxy,
        blind_to_clip=blind_to_clip,
        intake_map=intake_map,
        contender_id="c5_v3_stage1_neutral_examiner",
    )
    v3_s1_preds.sort(key=lambda p: target_ids.index(p.clip_id))
    for p_s1, p_full in zip(v3_s1_preds, v3_preds):
        p_s1.cues = p_full.cues
    calibrate_predictions_out_of_fold(v3_s1_preds, n_folds=5, alpha=0.20, abstain_margin=0.08)

    # 3. Load exact matched v2, B0, and B1 predictions on the EXACT same n=53 target clips
    def _load_subset(filename: str, recal_name: str) -> list[ContenderPrediction]:
        rows = json.loads((REPORTS_DIR / "predictions" / filename).read_text(encoding="utf-8"))
        by_id = {r["clip_id"]: ContenderPrediction.model_validate(r) for r in rows if r["clip_id"] in target_set}
        subset = [by_id[cid] for cid in target_ids if cid in by_id]
        if len(subset) != len(target_ids):
            raise RuntimeError(f"{filename} missing clips: got {len(subset)} / {len(target_ids)}")
        return _recalibrate_subset(subset, recal_name)

    v2_preds = _load_subset("c4_veritas_v2_post_cutoff_150.json", "c4_v2_unlabeled_sibling_control")
    b0_preds = _load_subset("b0_transcript_post_cutoff_150.json", "b0_transcript_astra")
    b1_preds = _load_subset("b1_classical_post_cutoff_150.json", "b1_classical_av")

    # 4. Evaluate all 5 contenders identically on the exact n=53 paired cohort
    y = np.asarray([clips_by_id[cid].label for cid in target_ids], dtype=int)

    def _scores(preds: list[ContenderPrediction], raw: bool = False) -> np.ndarray:
        return np.asarray(
            [float(p.raw_score if raw else (p.calibrated_prob if p.calibrated_prob is not None else p.raw_score)) for p in preds],
            dtype=float,
        )

    contenders_map = [
        (V3_CONTENDER_ID, "VERITAS v3 (Known-Truthful Pre-Game Neutral Baseline)", v3_preds),
        ("c5_v3_stage1_neutral_examiner", "VERITAS v3 Stage-1 Neutral Examiner Only", v3_s1_preds),
        ("c4_v2_unlabeled_sibling_control", "VERITAS v2 Control (Unlabeled Sibling Baseline)", v2_preds),
        ("b0_transcript_astra", "Baseline 0 (Transcript-Only Astra)", b0_preds),
        ("b1_classical_av", "Baseline 1 (Classical MediaPipe FACS + Prosody)", b1_preds),
    ]

    summary_rows = []
    for cid, name, preds in contenders_map:
        m = evaluate_contender(
            contender_id=cid,
            predictions=preds,
            clips_by_id=clips_by_id,
            b0_predictions=b0_preds,
            b1_predictions=b1_preds,
        )
        raw_auc = _safe_auc(y.tolist(), _scores(preds, raw=True).tolist())
        cal_auc = _safe_auc(y.tolist(), _scores(preds, raw=False).tolist())
        ca_idx = [i for i, tid in enumerate(target_ids) if "_ca4_" in tid]
        au_idx = [i for i, tid in enumerate(target_ids) if "_au3_" in tid]
        summary_rows.append(
            {
                "contender_id": cid,
                "display_name": name,
                "n": len(preds),
                "auroc_raw": raw_auc,
                "auroc_calibrated": cal_auc,
                "auroc_ci_low": round(m.auroc_ci_low, 4) if m.auroc_ci_low is not None else None,
                "auroc_ci_high": round(m.auroc_ci_high, 4) if m.auroc_ci_high is not None else None,
                "ece": round(m.ece_uncontaminated, 4) if m.ece_uncontaminated is not None else None,
                "brier_skill": round(m.brier_skill_score, 4) if m.brier_skill_score is not None else None,
                "cue_grounding_rate": round(m.grounding_verified_rate, 4) if m.grounding_verified_rate is not None else None,
                "selective_monotonic": not any("monotonic" in f.lower() for f in (m.gate_failures or [])),
                "canada_s04_n": len(ca_idx),
                "canada_s04_raw_auroc": _safe_auc([int(y[i]) for i in ca_idx], [float(_scores(preds, True)[i]) for i in ca_idx]),
                "canada_s04_cal_auroc": _safe_auc([int(y[i]) for i in ca_idx], [float(_scores(preds, False)[i]) for i in ca_idx]),
                "australia_s03_n": len(au_idx),
                "australia_s03_raw_auroc": _safe_auc([int(y[i]) for i in au_idx], [float(_scores(preds, True)[i]) for i in au_idx]),
                "australia_s03_cal_auroc": _safe_auc([int(y[i]) for i in au_idx], [float(_scores(preds, False)[i]) for i in au_idx]),
                "metrics": m.model_dump(),
            }
        )

    # 5. Paired DeLong tests: v3 vs v2 control (raw & calibrated) and v3 Stage-1 vs v2 control
    v3_raw_s, v3_cal_s = _scores(v3_preds, True), _scores(v3_preds, False)
    v3_s1_raw_s, v3_s1_cal_s = _scores(v3_s1_preds, True), _scores(v3_s1_preds, False)
    v2_raw_s, v2_cal_s = _scores(v2_preds, True), _scores(v2_preds, False)
    b1_cal_s = _scores(b1_preds, False)

    def _dl(sa: np.ndarray, sb: np.ndarray) -> dict[str, float]:
        diff, p = delong_paired_test(y, sa, sb)
        return {"diff": round(float(diff or 0.0), 4), "p_value": round(float(p if p is not None else 1.0), 4)}

    delong_v3_vs_v2_raw = _dl(v3_raw_s, v2_raw_s)
    delong_v3_vs_v2_cal = _dl(v3_cal_s, v2_cal_s)
    delong_s1_vs_v2_raw = _dl(v3_s1_raw_s, v2_raw_s)
    delong_v3_vs_b1_cal = _dl(v3_cal_s, b1_cal_s)

    report = {
        "experiment": "VERITAS v3 Known-Truthful Pre-Game Neutral Baseline Controlled A/B",
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "cutoff_date": "2026-05-18",
        "cohort": {
            "n_clips": len(target_ids),
            "n_traitor_lies": int(y.sum()),
            "n_faithful_truths": int((y == 0).sum()),
            "n_speakers": index["n_speakers"],
            "shows": ["The Traitors Canada S04 (2026-09)", "The Traitors Australia S03 (2026-08)"],
            "baseline_protocol": "Episode 1 pre-role-assignment neutral self-introductions (zero role chyrons, before Traitor selection)",
        },
        "paired_delong_tests": {
            "v3_vs_v2_raw": delong_v3_vs_v2_raw,
            "v3_vs_v2_calibrated": delong_v3_vs_v2_cal,
            "v3_stage1_vs_v2_raw": delong_s1_vs_v2_raw,
            "v3_vs_b1_calibrated": delong_v3_vs_b1_cal,
        },
        "contenders": summary_rows,
    }

    (REPORTS_DIR / "leaderboard_v3_neutral_baseline.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )

    # Markdown report
    lines = [
        "# VERITAS v3 — Known-Truthful Neutral Baseline Experiment (Strictly Post-May 2026)",
        "",
        f"**Cohort:** `n = {len(target_ids)}` strictly post-`2026-05-18` *The Traitors* Roundtable clips "
        f"(`{int(y.sum())}` Traitor lies / `{int((y == 0).sum())}` Faithful truths across `{index['n_speakers']}` unseen speakers).",
        "**Controlled Variable:** Replaced v2's unlabeled sibling Roundtable reference clip (where a Traitor lie was compared against another Traitor lie) "
        "with each speaker's **verified Episode 1 pre-role-assignment neutral introduction** (recorded before Traitor roles existed).",
        "",
        "| Contender | Raw AUROC | Cal AUROC | ECE | Brier Skill | Cue Grounding | CA S04 (n=27) Raw | AU S03 (n=26) Raw |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in summary_rows:
        g_str = f"{r['cue_grounding_rate']:.1%}" if r["cue_grounding_rate"] is not None else "—"
        lines.append(
            f"| {r['display_name']} | {r['auroc_raw']:.4f} | {r['auroc_calibrated']:.4f} | "
            f"{r['ece']:.4f} | {r['brier_skill']:.4f} | {g_str} | "
            f"{r['canada_s04_raw_auroc']} | {r['australia_s03_raw_auroc']} |"
        )
    lines.extend(
        [
            "",
            "## Paired DeLong Tests (Exact Same n=53 Clips)",
            f"- **v3 vs v2 Control (Raw AUROC):** delta = `{delong_v3_vs_v2_raw['diff']:+.4f}`, p = `{delong_v3_vs_v2_raw['p_value']:.4f}`",
            f"- **v3 vs v2 Control (Calibrated AUROC):** delta = `{delong_v3_vs_v2_cal['diff']:+.4f}`, p = `{delong_v3_vs_v2_cal['p_value']:.4f}`",
            f"- **v3 Stage-1 Examiner vs v2 Control (Raw AUROC):** delta = `{delong_s1_vs_v2_raw['diff']:+.4f}`, p = `{delong_s1_vs_v2_raw['p_value']:.4f}`",
            f"- **v3 vs Classical FACS+Prosody B1 (Calibrated AUROC):** delta = `{delong_v3_vs_b1_cal['diff']:+.4f}`, p = `{delong_v3_vs_b1_cal['p_value']:.4f}`",
            "",
        ]
    )
    (REPORTS_DIR / "leaderboard_v3_neutral_baseline.md").write_text("\n".join(lines), encoding="utf-8")

    # Embed inside reports/leaderboard.json without altering existing keys
    lb_path = REPORTS_DIR / "leaderboard.json"
    if lb_path.exists():
        lb = json.loads(lb_path.read_text(encoding="utf-8"))
        lb["v3_neutral_baseline"] = report
        lb_path.write_text(json.dumps(lb, indent=2), encoding="utf-8")

    print("\n".join(lines))


if __name__ == "__main__":
    main()
