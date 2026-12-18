"""Finalize the VERITAS v2 Flagship n=120 Tournament from audited Astra Orchestrator runs.

Performs:
1. Merges audited Stage-1 Examiner (114 video+audio clips) + Stage-2 Blinded Judge (114 dossiers)
   + 6 deterministic `AUTO_ABSTAIN_INSUFFICIENT_CONTEXT` intake gate predictions -> 120 clips.
2. Parses paired 120-clip `b0_transcript_astra` and local 120-clip `b1_classical_av` OOF predictions.
3. Runs strictly speaker-disjoint 5-fold out-of-fold calibration (Temperature + Split Conformal).
4. Runs deterministic MediaPipe 1.4 FaceLandmarker + FFmpeg audio RMS grounding on all emitted cues.
5. Computes full Layer-2 Rejection Gate, paired DeLong tests vs B0 & B1, intake-regime breakdown,
   strictly post-2026-05-18 zero-contamination readout, Top-1 comparative speaker pick accuracy,
   Stage-1 vs Stage-2 ablation, and head-to-head paired comparison vs v1 contenders on shared clips.
6. Writes portable `reports/leaderboard_v2_120.json`, `reports/leaderboard_v2_120.md`,
   `reports/predictions/c4_veritas_v2_flagship.json`, and updates `reports/leaderboard.json`.
"""

from __future__ import annotations

import json
import os
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import roc_auc_score

from veritas.astra.blind_staging import merge_v2_examiner_and_judge
from veritas.config import ARTIFACTS_DIR, PROJECT_ROOT, REPORTS_DIR
from veritas.contenders.c4_veritas_v2 import CONTENDER_ID
from veritas.eval.calibration import (
    calibrate_predictions_out_of_fold,
    delong_paired_test,
)
from veritas.eval.datasets import load_manifest
from veritas.eval.gate import evaluate_contender
from veritas.eval.grounding import verify_prediction_grounding
from veritas.eval.intake import IntakeDecision, build_auto_abstain_prediction
from veritas.schemas import ClipRecord, ContenderMetrics, ContenderPrediction

SCRATCH = Path(
    os.environ.get("VERITAS_SCRATCH_DIR", str(Path.home() / ".agent-scratch" / "veritas"))
)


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


def _ground_all(
    preds: list[ContenderPrediction],
    clips_by_id: dict[str, ClipRecord],
    cid: str,
) -> list[ContenderPrediction]:
    out_dir = ARTIFACTS_DIR / cid
    out_dir.mkdir(parents=True, exist_ok=True)

    for p in preds:
        if not p.cues:
            continue
        verify_prediction_grounding(
            p,
            clips_by_id[p.clip_id].video_path,
            artifact_dir=out_dir / p.clip_id,
        )
    _relativize_artifacts(preds)
    return preds


def _safe_auc(y: list[int], s: list[float]) -> float | None:
    if len(set(y)) < 2 or len(y) < 4:
        return None
    return round(float(roc_auc_score(np.asarray(y), np.asarray(s))), 4)


def _compute_stratified_v2(
    preds: list[ContenderPrediction],
    clips_by_id: dict[str, ClipRecord],
) -> dict[str, Any]:
    by_status: dict[str, list[ContenderPrediction]] = defaultdict(list)
    for p in preds:
        st = p.intake_status or "UNKNOWN"
        by_status[st].append(p)

    regime_stats: dict[str, Any] = {}
    for st, rows in sorted(by_status.items()):
        y = [r.label for r in rows]
        s_cal = [float(r.calibrated_prob if r.calibrated_prob is not None else r.raw_score) for r in rows]
        s_raw = [float(r.raw_score) for r in rows]
        abstain_rate = round(sum(r.decision == "ABSTAIN" for r in rows) / max(len(rows), 1), 4)
        regime_stats[st] = {
            "n": len(rows),
            "auroc_calibrated": _safe_auc(y, s_cal),
            "auroc_raw": _safe_auc(y, s_raw),
            "abstain_rate": abstain_rate,
        }

    # Duration split (>=15s, >=8s, <8s)
    ge15 = [p for p in preds if clips_by_id[p.clip_id].duration_seconds >= 15.0]
    ge8 = [p for p in preds if clips_by_id[p.clip_id].duration_seconds >= 8.0]
    lt8 = [p for p in preds if clips_by_id[p.clip_id].duration_seconds < 8.0]
    active = [p for p in preds if p.intake_status != "AUTO_ABSTAIN_INSUFFICIENT_CONTEXT"]

    # Post-cutoff 2026 Top-1 speaker lie-pick accuracy on 9 Two-Truths-and-a-Lie speakers
    tb_by_spk: dict[str, list[ContenderPrediction]] = defaultdict(list)
    for p in preds:
        if p.dataset == "post_cutoff_2026_bluff":
            tb_by_spk[p.speaker_id].append(p)
    top1_total = 0
    top1_correct = 0
    for spk, rows in sorted(tb_by_spk.items()):
        if len(rows) == 3 and sum(r.label == 1 for r in rows) == 1:
            top1_total += 1
            best = max(rows, key=lambda r: float(r.raw_score))
            if best.label == 1:
                top1_correct += 1

    return {
        "by_intake_regime": regime_stats,
        "active_non_abstained_n": len(active),
        "active_non_abstained_auroc_cal": _safe_auc(
            [p.label for p in active],
            [float(p.calibrated_prob if p.calibrated_prob is not None else p.raw_score) for p in active],
        ),
        "active_non_abstained_auroc_raw": _safe_auc(
            [p.label for p in active], [float(p.raw_score) for p in active]
        ),
        "sustained_ge_15s_n": len(ge15),
        "sustained_ge_15s_auroc": _safe_auc(
            [p.label for p in ge15],
            [float(p.calibrated_prob if p.calibrated_prob is not None else p.raw_score) for p in ge15],
        ),
        "sustained_ge_8s_n": len(ge8),
        "sustained_ge_8s_auroc": _safe_auc(
            [p.label for p in ge8],
            [float(p.calibrated_prob if p.calibrated_prob is not None else p.raw_score) for p in ge8],
        ),
        "short_lt_8s_n": len(lt8),
        "short_lt_8s_auroc": _safe_auc(
            [p.label for p in lt8],
            [float(p.calibrated_prob if p.calibrated_prob is not None else p.raw_score) for p in lt8],
        ),
        "post_cutoff_top1_correct": top1_correct,
        "post_cutoff_top1_total": top1_total,
        "post_cutoff_top1_accuracy": round(top1_correct / top1_total, 4) if top1_total else None,
        "abstain_rate_overall": round(
            sum(p.decision == "ABSTAIN" for p in preds) / max(len(preds), 1), 4
        ),
    }


def _write_v2_markdown(report: dict[str, Any], path: Path) -> None:
    lines = [
        "# VERITAS v2 Flagship Tournament Leaderboard (`n = 120` Balanced Cohort)",
        "",
        f"- **Cohort:** {report['n_clips']} uncontaminated clips across {report['n_speakers']} unique speakers "
        f"(60 Truthful / 60 Deceptive; 29 strictly post-2026-05-18 zero-contamination clips; 25 Box of Lies; "
        f"66 Real-Life Trial including 25 Tier C stressed-truthful courtroom controls + 6 isolated <15s intake auto-abstain tests)",
        f"- **Extra OpenAI API Spend:** `${report['total_api_spend_usd']:.4f}` (100% live GPT-6.3 Astra via ChatGPT ProMax `/astra-orchestrator`)",
        "",
        "## Primary `n = 120` Paired Leaderboard",
        "",
        "| Contender | AUROC (95% CI) | Raw AUROC | Lift vs B0 (DeLong p) | Lift vs B1 (DeLong p) | ECE (<=0.05) | Brier Skill (>0) | Stress FPR (<=15%) | Grounding (>=95%) | Gate |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
    ]
    raw_aucs = report["raw_auroc_by_contender"]
    for m in report["contenders"]:
        cid = m["contender_id"]
        auc = f"{m['auroc_uncontaminated']:.3f}" if m["auroc_uncontaminated"] is not None else "n/a"
        ci = (
            f" ({m['auroc_ci_low']:.2f}-{m['auroc_ci_high']:.2f})"
            if m["auroc_ci_low"] is not None
            else ""
        )
        rauc = f"{raw_aucs.get(cid):.3f}" if raw_aucs.get(cid) is not None else "n/a"
        db0 = (
            f"{m['delta_auroc_vs_b0']:+.3f} (p={m['delong_p_vs_b0']:.4f})"
            if m["delta_auroc_vs_b0"] is not None and m["delong_p_vs_b0"] is not None
            else "—"
        )
        db1 = (
            f"{m['delta_auroc_vs_b1']:+.3f} (p={m['delong_p_vs_b1']:.4f})"
            if m["delta_auroc_vs_b1"] is not None and m["delong_p_vs_b1"] is not None
            else "—"
        )
        ece = f"{m['ece_uncontaminated']:.3f}" if m["ece_uncontaminated"] is not None else "n/a"
        bss = (
            f"{m['brier_skill_score']:+.3f}" if m["brier_skill_score"] is not None else "n/a"
        )
        fpr = f"{m['hard_negative_fpr'] * 100:.1f}%" if m["hard_negative_fpr"] is not None else "n/a"
        grd = (
            f"{m['grounding_verified_rate'] * 100:.1f}%"
            if m["grounding_verified_rate"] is not None
            else "n/a"
        )
        gate = "PASS" if m["gate_passed"] else "FAIL"
        lines.append(
            f"| `{cid}` | {auc}{ci} | {rauc} | {db0} | {db1} | {ece} | {bss} | {fpr} | {grd} | **{gate}** |"
        )

    lines.extend(["", "## Per-Dataset AUROC (`n = 120`)", ""])
    lines.append("| Contender | Post-Cutoff 2026 Tier B (n=29) | Box of Lies (n=25) | Real-Life Trial (n=66) | Active Eligible Only (n=114) | Post-Cutoff Top-1 Lie Pick |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: |")
    for m in report["contenders"]:
        cid = m["contender_id"]
        ds = m["auroc_by_dataset"]
        st = report["stratified_v2"][cid]
        t1 = (
            f"{st['post_cutoff_top1_correct']}/{st['post_cutoff_top1_total']} ({st['post_cutoff_top1_accuracy']*100:.1f}%)"
            if st["post_cutoff_top1_accuracy"] is not None
            else "—"
        )
        lines.append(
            f"| `{cid}` | {ds.get('post_cutoff_2026_bluff')} | {ds.get('box_of_lies')} | "
            f"{ds.get('real_life_trial')} | {st['active_non_abstained_auroc_cal']} | {t1} |"
        )

    lines.extend(["", "## VERITAS v2 Flagship Intake-Regime Breakdown", ""])
    v2s = report["stratified_v2"][CONTENDER_ID]["by_intake_regime"]
    lines.append("| Intake Regime | Clips | Calibrated AUROC | Raw AUROC | Abstain Rate |")
    lines.append("| --- | ---: | ---: | ---: | ---: |")
    for reg, vals in v2s.items():
        lines.append(
            f"| `{reg}` | {vals['n']} | {vals['auroc_calibrated']} | {vals['auroc_raw']} | {vals['abstain_rate']*100:.1f}% |"
        )

    if report.get("v2_vs_v1_shared_35"):
        lines.extend(["", "## Head-to-Head on Shared v1 Uncontaminated Panel (`n = 35`)", ""])
        for k, v in report["v2_vs_v1_shared_35"].items():
            lines.append(f"- **{k}:** {json.dumps(v)}")

    lines.extend(["", "## Gate Audit Details", ""])
    for m in report["contenders"]:
        lines.append(f"### `{m['contender_id']}` — {'PASS' if m['gate_passed'] else 'FAIL'}")
        if m["gate_failures"]:
            for f in m["gate_failures"]:
                lines.append(f"- {f}")
        else:
            lines.append("- All Layer-2 scientific rejection gates passed.")
        lines.append("")

    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    t0 = time.perf_counter()
    panel = load_manifest(REPORTS_DIR / "tournament_panel_v2_120.json")
    clips_by_id = {c.clip_id: c for c in panel}

    idx = json.loads((SCRATCH / "v2_staging_index.json").read_text(encoding="utf-8"))
    s1_aud = json.loads((SCRATCH / "v2_stage1_audited.json").read_text(encoding="utf-8"))
    jd_aud = json.loads((SCRATCH / "v2_judge_audited.json").read_text(encoding="utf-8"))
    b0_aud = json.loads((SCRATCH / "v2_b0_audited.json").read_text(encoding="utf-8"))
    b1_raw = json.loads((SCRATCH / "v2_b1_120_raw.json").read_text(encoding="utf-8"))

    intake_map: dict[str, IntakeDecision] = {
        cid: IntakeDecision(
            clip_id=cid,
            status=d["status"],
            reason=d["reason"],
            auto_abstain=bool(d["auto_abstain"]),
            reference_clip_ids=list(d.get("reference_clip_ids", [])),
            comparative_group_ids=list(d.get("comparative_group_ids", [])),
        )
        for cid, d in idx["intake_decisions"].items()
    }

    # Build blind -> ClipRecord map for v2 Stage 1 & Stage 2
    v2_blind_to_clip: dict[str, ClipRecord] = {}
    for b in idx["comparative_batches"] + idx["paired_batches"]:
        for bid, cid in b["blind_to_clip_id"].items():
            v2_blind_to_clip[bid] = clips_by_id[cid]

    examiner_rows = {bid: v["row"] for bid, v in s1_aud.items()}
    judge_rows = {bid: v["row"] for bid, v in jd_aud.items()}
    s1_lat = {bid: float(v.get("duration_s", 0.0)) for bid, v in s1_aud.items()}
    s2_lat = {bid: float(v.get("duration_s", 0.0)) for bid, v in jd_aud.items()}

    # 1. VERITAS v2 Flagship (Stage 1 Examiner + Stage 2 Judge + 6 Intake Auto-Abstain)
    v2_active = merge_v2_examiner_and_judge(
        examiner_rows_by_blind=examiner_rows,
        judge_rows_by_blind=judge_rows,
        blind_to_clip=v2_blind_to_clip,
        intake_map=intake_map,
        contender_id=CONTENDER_ID,
        stage1_latency_by_blind=s1_lat,
        stage2_latency_by_blind=s2_lat,
    )
    v2_abstain = [
        build_auto_abstain_prediction(clips_by_id[cid], CONTENDER_ID, intake_map[cid])
        for cid in idx["auto_abstain_clip_ids"]
    ]
    v2_preds = sorted(v2_active + v2_abstain, key=lambda p: p.clip_id)
    assert len(v2_preds) == 120, f"Expected 120 v2 predictions, got {len(v2_preds)}"

    # 1b. Stage-1 Examiner Ablation (before Stage-2 Judge) to measure Stage-2 Judge delta
    s1_as_judge = {
        bid: {
            "blind_id": bid,
            "binary_leaning": row.get("binary_leaning", "TRUTHFUL"),
            "deception_signal_score": row.get("deception_signal_score", 0.5),
            "verbal_confidence": row.get("verbal_confidence", 0.5),
            "adjudication_summary": row.get("summary", ""),
            "strongest_benign_explanation": row.get("defense_brief")
            or row.get("strongest_benign_explanation", ""),
        }
        for bid, row in examiner_rows.items()
    }
    v2_stage1_preds = sorted(
        merge_v2_examiner_and_judge(
            examiner_rows_by_blind=examiner_rows,
            judge_rows_by_blind=s1_as_judge,
            blind_to_clip=v2_blind_to_clip,
            intake_map=intake_map,
            contender_id="c4_veritas_v2_stage1_examiner",
            stage1_latency_by_blind=s1_lat,
        )
        + [
            build_auto_abstain_prediction(
                clips_by_id[cid], "c4_veritas_v2_stage1_examiner", intake_map[cid]
            )
            for cid in idx["auto_abstain_clip_ids"]
        ],
        key=lambda p: p.clip_id,
    )

    # 2. Paired Baseline 0 Transcript-Only on exact n=120 panel
    b0_preds: list[ContenderPrediction] = []
    for b in idx["b0_batches"]:
        for bid, cid in b["blind_to_clip_id"].items():
            clip = clips_by_id[cid]
            entry = b0_aud[bid]
            row = entry["row"]
            b0_preds.append(
                ContenderPrediction(
                    clip_id=clip.clip_id,
                    contender_id="b0_transcript_astra",
                    speaker_id=clip.speaker_id,
                    dataset=clip.dataset,
                    tier=clip.tier,
                    label=clip.label,
                    raw_score=round(
                        float(min(1.0, max(0.0, row.get("deception_signal_score", 0.5)))), 5
                    ),
                    verbal_confidence=round(
                        float(min(1.0, max(0.0, row.get("verbal_confidence", 0.5)))), 5
                    ),
                    summary=str(row.get("summary", ""))[:600],
                    strongest_benign_explanation=str(
                        row.get("strongest_benign_explanation", "")
                    )[:400],
                    intake_status=intake_map[cid].status,
                    refused=bool(row.get("refused", False)),
                    cost_usd=0.0,
                    latency_seconds=round(float(entry.get("duration_s", 0.0)), 3),
                    api_turns=1,
                )
            )
    b0_preds.sort(key=lambda p: p.clip_id)
    assert len(b0_preds) == 120

    # 3. Paired Baseline 1 Classical AV on exact n=120 panel
    b1_preds = [ContenderPrediction.model_validate(x) for x in b1_raw]
    for p in b1_preds:
        p.intake_status = intake_map[p.clip_id].status
    b1_preds.sort(key=lambda p: p.clip_id)
    assert len(b1_preds) == 120

    # 4. Ground cues deterministically on c4_veritas_v2_flagship (MediaPipe FaceLandmarker + FFmpeg RMS)
    print("Grounding emitted audiovisual cues for c4_veritas_v2_flagship...")
    v2_preds = _ground_all(v2_preds, clips_by_id, CONTENDER_ID)
    # Copy verified cue metadata onto stage1 ablation (identical cues)
    v2_cues_by_id = {p.clip_id: p.cues for p in v2_preds}
    for p in v2_stage1_preds:
        p.cues = v2_cues_by_id[p.clip_id]
    print("Grounding b1_classical_av cues on n=120...")
    b1_preds = _ground_all(b1_preds, clips_by_id, "b1_classical_av_v2_120")

    # 5. Strictly speaker-disjoint 5-fold OOF Calibration (Temperature + Split Conformal)
    all_contenders: dict[str, list[ContenderPrediction]] = {
        CONTENDER_ID: calibrate_predictions_out_of_fold(v2_preds, alpha=0.20, abstain_margin=0.08, n_folds=5),
        "c4_veritas_v2_stage1_examiner": calibrate_predictions_out_of_fold(
            v2_stage1_preds, alpha=0.20, abstain_margin=0.08, n_folds=5
        ),
        "b0_transcript_astra": calibrate_predictions_out_of_fold(
            b0_preds, alpha=0.20, abstain_margin=0.08, n_folds=5
        ),
        "b1_classical_av": calibrate_predictions_out_of_fold(
            b1_preds, alpha=0.20, abstain_margin=0.08, n_folds=5
        ),
    }

    # 6. Evaluate Automated Rejection Gate & Paired DeLong Tests vs B0 & B1
    metrics_list: list[ContenderMetrics] = []
    raw_aucs: dict[str, float | None] = {}
    stratified_v2: dict[str, Any] = {}
    for cid, plist in all_contenders.items():
        m = evaluate_contender(
            contender_id=cid,
            predictions=plist,
            clips_by_id=clips_by_id,
            b0_predictions=all_contenders["b0_transcript_astra"] if cid != "b0_transcript_astra" else None,
            b1_predictions=all_contenders["b1_classical_av"] if cid != "b1_classical_av" else None,
            enforce_baseline_lift=(cid not in {"b0_transcript_astra", "b1_classical_av"}),
        )
        metrics_list.append(m)
        raw_aucs[cid] = _safe_auc([p.label for p in plist], [float(p.raw_score) for p in plist])
        stratified_v2[cid] = _compute_stratified_v2(plist, clips_by_id)

    metrics_list.sort(
        key=lambda m: (m.auroc_uncontaminated if m.auroc_uncontaminated is not None else -1.0),
        reverse=True,
    )

    # Also compute Active-Only (n=114) Paired DeLong test of c4_veritas_v2_flagship vs B0 and B1
    active_ids = [c.clip_id for c in panel if not intake_map[c.clip_id].auto_abstain]
    def _paired_active(a_cid: str, b_cid: str) -> dict[str, Any]:
        am = {p.clip_id: p for p in all_contenders[a_cid]}
        bm = {p.clip_id: p for p in all_contenders[b_cid]}
        y = np.array([am[i].label for i in active_ids], dtype=int)
        sa = np.array([float(am[i].calibrated_prob or am[i].raw_score) for i in active_ids])
        sb = np.array([float(bm[i].calibrated_prob or bm[i].raw_score) for i in active_ids])
        a_auc = float(roc_auc_score(y, sa))
        b_auc = float(roc_auc_score(y, sb))
        delta, pval = delong_paired_test(y, sa, sb)
        return {
            "n": len(active_ids),
            "auroc_a": round(a_auc, 4),
            "auroc_b": round(b_auc, 4),
            "delta": round(float(delta or 0.0), 4),
            "delong_p": round(float(pval if pval is not None else 1.0), 5),
        }

    active_paired = {
        "v2_flagship_vs_b0_active_114": _paired_active(CONTENDER_ID, "b0_transcript_astra"),
        "v2_flagship_vs_b1_active_114": _paired_active(CONTENDER_ID, "b1_classical_av"),
        "v2_stage1_vs_b0_active_114": _paired_active("c4_veritas_v2_stage1_examiner", "b0_transcript_astra"),
    }

    # 7. Head-to-head comparison vs v1 contenders on the shared 35 uncontaminated clips
    v2_vs_v1_shared: dict[str, Any] = {}
    pred_dir = REPORTS_DIR / "predictions"
    v2_by_id = {p.clip_id: p for p in all_contenders[CONTENDER_ID]}
    for v1_cid in ("c2_red_blue_astra", "c3_telemetry_guided_astra", "c1_agentic_astra", "b0_transcript_astra"):
        pfile = pred_dir / f"{v1_cid}.json"
        if not pfile.exists():
            continue
        v1_rows = [ContenderPrediction.model_validate(x) for x in json.loads(pfile.read_text(encoding="utf-8"))]
        shared_ids = sorted(
            r.clip_id
            for r in v1_rows
            if r.clip_id in v2_by_id and not clips_by_id[r.clip_id].memorization_quarantined
        )
        if len(shared_ids) >= 20:
            v1_map = {r.clip_id: r for r in v1_rows}
            y = np.array([v2_by_id[i].label for i in shared_ids], dtype=int)
            s_v2 = np.array([float(v2_by_id[i].calibrated_prob or v2_by_id[i].raw_score) for i in shared_ids])
            s_v1 = np.array([float(v1_map[i].calibrated_prob or v1_map[i].raw_score) for i in shared_ids])
            a2 = float(roc_auc_score(y, s_v2))
            a1 = float(roc_auc_score(y, s_v1))
            d, pv = delong_paired_test(y, s_v2, s_v1)
            v2_vs_v1_shared[f"v2_flagship_vs_v1_{v1_cid}"] = {
                "n_shared": len(shared_ids),
                "v2_auroc": round(a2, 4),
                "v1_auroc": round(a1, 4),
                "delta": round(float(d or 0.0), 4),
                "delong_p": round(float(pv if pv is not None else 1.0), 5),
            }

    # 8. Persist portable prediction JSONs (c4_veritas_v2_flagship lights up automatically in Workbench!)
    pred_dir.mkdir(parents=True, exist_ok=True)
    (pred_dir / f"{CONTENDER_ID}.json").write_text(
        json.dumps([p.model_dump() for p in all_contenders[CONTENDER_ID]], indent=2),
        encoding="utf-8",
    )
    (pred_dir / "b0_transcript_astra_v2_120.json").write_text(
        json.dumps([p.model_dump() for p in all_contenders["b0_transcript_astra"]], indent=2),
        encoding="utf-8",
    )
    (pred_dir / "b1_classical_av_v2_120.json").write_text(
        json.dumps([p.model_dump() for p in all_contenders["b1_classical_av"]], indent=2),
        encoding="utf-8",
    )

    v2_report: dict[str, Any] = {
        "version": "v2_flagship_120",
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "n_clips": len(panel),
        "n_speakers": len({c.speaker_id for c in panel}),
        "total_api_spend_usd": 0.0,
        "intake_summary": idx["intake_summary"],
        "contenders": [m.model_dump() for m in metrics_list],
        "raw_auroc_by_contender": raw_aucs,
        "stratified_v2": stratified_v2,
        "active_paired_delong": active_paired,
        "v2_vs_v1_shared_35": v2_vs_v1_shared,
    }
    (REPORTS_DIR / "leaderboard_v2_120.json").write_text(
        json.dumps(v2_report, indent=2), encoding="utf-8"
    )
    _write_v2_markdown(v2_report, REPORTS_DIR / "leaderboard_v2_120.md")

    # Embed v2_flagship_120 summary cleanly inside reports/leaderboard.json for the Workbench UI
    lb_path = REPORTS_DIR / "leaderboard.json"
    if lb_path.exists():
        lb = json.loads(lb_path.read_text(encoding="utf-8"))
        lb["v2_flagship_120"] = v2_report
        lb_path.write_text(json.dumps(lb, indent=2), encoding="utf-8")

    print(f"\nDONE in {time.perf_counter() - t0:.1f}s!\n")
    print((REPORTS_DIR / "leaderboard_v2_120.md").read_text(encoding="utf-8"))
    print("ACTIVE PAIRED DELONG (n=114):", json.dumps(active_paired, indent=2))


if __name__ == "__main__":
    main()
