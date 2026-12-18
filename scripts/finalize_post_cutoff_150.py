"""Finalize the expanded strictly post-May 2026 (Tier B zero-contamination) VERITAS v2 benchmark.

Merges reused exact-match original Tier B audited predictions + newly audited live GPT-6.3 Astra
Stage-1 Examiner & Stage-2 Blinded Judge predictions + paired B0 & B1 baselines across all n >= 150
strictly post-2026-05-18 clips, runs MediaPipe/FFmpeg cue grounding, strictly speaker-disjoint 5-fold
OOF calibration, paired DeLong tests, Top-1 comparative speaker accuracy, updates `c4_veritas_v2_flagship.json`
so every new clip is browsable in the Forensic Workbench, and embeds `post_cutoff_extended` inside
`reports/leaderboard.json`.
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
    os.environ.get("VERITAS_SCRATCH_DIR", str(Path.home() / ".agent-scratch" / "veritas_pc150"))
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


def _ground_missing(
    preds: list[ContenderPrediction],
    clips_by_id: dict[str, ClipRecord],
    cid: str,
) -> list[ContenderPrediction]:
    out_dir = ARTIFACTS_DIR / cid
    out_dir.mkdir(parents=True, exist_ok=True)
    for p in preds:
        if not p.cues:
            continue
        # Skip already-grounded cues whose artifact files exist on disk
        already_grounded = all(
            c.verified is not None
            and (
                not c.frame_artifact_paths
                or all((PROJECT_ROOT / fp).exists() or Path(fp).exists() for fp in c.frame_artifact_paths)
            )
            for c in p.cues
        )
        if already_grounded:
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


def _compute_stratified(
    preds: list[ContenderPrediction],
    clips_by_id: dict[str, ClipRecord],
) -> dict[str, Any]:
    by_status: dict[str, list[ContenderPrediction]] = defaultdict(list)
    by_domain: dict[str, list[ContenderPrediction]] = defaultdict(list)
    for p in preds:
        by_status[p.intake_status or "UNKNOWN"].append(p)
        by_domain[clips_by_id[p.clip_id].domain].append(p)

    regime_stats: dict[str, Any] = {}
    for st, rows in sorted(by_status.items()):
        y = [r.label for r in rows]
        s_cal = [float(r.calibrated_prob if r.calibrated_prob is not None else r.raw_score) for r in rows]
        s_raw = [float(r.raw_score) for r in rows]
        regime_stats[st] = {
            "n": len(rows),
            "auroc_calibrated": _safe_auc(y, s_cal),
            "auroc_raw": _safe_auc(y, s_raw),
            "abstain_rate": round(sum(r.decision == "ABSTAIN" for r in rows) / max(len(rows), 1), 4),
        }

    domain_stats: dict[str, Any] = {}
    for dom, rows in sorted(by_domain.items()):
        y = [r.label for r in rows]
        s_cal = [float(r.calibrated_prob if r.calibrated_prob is not None else r.raw_score) for r in rows]
        s_raw = [float(r.raw_score) for r in rows]
        domain_stats[dom] = {
            "n": len(rows),
            "auroc_calibrated": _safe_auc(y, s_cal),
            "auroc_raw": _safe_auc(y, s_raw),
        }

    ge15 = [p for p in preds if clips_by_id[p.clip_id].duration_seconds >= 15.0]
    ge8 = [p for p in preds if clips_by_id[p.clip_id].duration_seconds >= 8.0]
    lt8 = [p for p in preds if clips_by_id[p.clip_id].duration_seconds < 8.0]
    active = [p for p in preds if p.intake_status != "AUTO_ABSTAIN_INSUFFICIENT_CONTEXT"]

    # Top-1 comparative speaker lie-pick accuracy on all 3-statement (2T + 1L) speakers
    by_spk: dict[str, list[ContenderPrediction]] = defaultdict(list)
    for p in preds:
        by_spk[p.speaker_id].append(p)
    top1_total = 0
    top1_correct = 0
    for spk, rows in sorted(by_spk.items()):
        if len(rows) == 3 and sum(r.label == 1 for r in rows) == 1:
            top1_total += 1
            best = max(rows, key=lambda r: float(r.raw_score))
            if best.label == 1:
                top1_correct += 1

    return {
        "by_intake_regime": regime_stats,
        "by_domain": domain_stats,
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


def _write_markdown(report: dict[str, Any], path: Path) -> None:
    lines = [
        f"# VERITAS v2 Extended Post-May 2026 Zero-Contamination Benchmark (`n = {report['n_clips']}`)",
        "",
        f"- **Cohort:** {report['n_clips']} strictly post-`{report['cutoff_date']}` clips across {report['n_speakers']} unique unseen speakers "
        f"({report['n_truth']} Truthful / {report['n_lie']} Deceptive; zero training-cutoff memorization contamination).",
        f"- **Extra OpenAI API Spend:** `${report['total_api_spend_usd']:.4f}` (100% live GPT-6.3 Astra via ChatGPT ProMax `/astra-orchestrator`).",
        "",
        f"## Paired Zero-Contamination Leaderboard (`n = {report['n_clips']}`)",
        "",
        "| Contender | AUROC (95% CI) | Raw AUROC | Lift vs B0 (DeLong p) | Lift vs B1 (DeLong p) | ECE (<=0.05) | Brier Skill (>0) | Grounding (>=95%) | Gate |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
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
        bss = f"{m['brier_skill_score']:+.3f}" if m["brier_skill_score"] is not None else "n/a"
        grd = (
            f"{m['grounding_verified_rate'] * 100:.1f}%"
            if m["grounding_verified_rate"] is not None
            else "n/a"
        )
        gate = "PASS" if m["gate_passed"] else "FAIL"
        lines.append(
            f"| `{cid}` | {auc}{ci} | {rauc} | {db0} | {db1} | {ece} | {bss} | {grd} | **{gate}** |"
        )

    lines.extend(["", "## Sub-Domain & Duration Breakdown (`c4_veritas_v2_flagship`)", ""])
    st = report["stratified_v2"][CONTENDER_ID]
    lines.append("| Domain | Clips | Calibrated AUROC | Raw AUROC |")
    lines.append("| --- | ---: | ---: | ---: |")
    for dom, vals in st["by_domain"].items():
        lines.append(f"| `{dom}` | {vals['n']} | {vals['auroc_calibrated']} | {vals['auroc_raw']} |")

    lines.extend(["", "## Intake-Regime Breakdown (`c4_veritas_v2_flagship`)", ""])
    lines.append("| Intake Regime | Clips | Calibrated AUROC | Raw AUROC | Abstain Rate |")
    lines.append("| --- | ---: | ---: | ---: | ---: |")
    for reg, vals in st["by_intake_regime"].items():
        lines.append(
            f"| `{reg}` | {vals['n']} | {vals['auroc_calibrated']} | {vals['auroc_raw']} | {vals['abstain_rate']*100:.1f}% |"
        )

    if st["post_cutoff_top1_total"]:
        lines.extend(
            [
                "",
                f"- **3-Statement Two-Truths-and-a-Lie Top-1 Lie Pick:** "
                f"{st['post_cutoff_top1_correct']}/{st['post_cutoff_top1_total']} "
                f"({st['post_cutoff_top1_accuracy']*100:.1f}% vs 33.3% chance)",
            ]
        )
    lines.append(
        f"- **Duration Split:** >=15s (`n={st['sustained_ge_15s_n']}`): `{st['sustained_ge_15s_auroc']}` | "
        f">=8s (`n={st['sustained_ge_8s_n']}`): `{st['sustained_ge_8s_auroc']}` | "
        f"<8s (`n={st['short_lt_8s_n']}`): `{st['short_lt_8s_auroc']}`"
    )

    lines.extend(["", "## Paired DeLong Summary (Raw & Calibrated)", ""])
    for k, v in report["paired_delong"].items():
        lines.append(f"- **{k}:** `{json.dumps(v)}`")

    lines.extend(["", "## Gate Audit Details", ""])
    for m in report["contenders"]:
        lines.append(f"### `{m['contender_id']}` — {'PASS' if m['gate_passed'] else 'FAIL'}")
        if m["gate_failures"]:
            for f in m["gate_failures"]:
                lines.append(f"- {f}")
        else:
            lines.append("- All applicable Layer-2 scientific rejection gates passed.")
        lines.append("")

    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    t0 = time.perf_counter()
    panel = load_manifest(REPORTS_DIR / "tournament_panel_post_cutoff_150.json")
    clips_by_id = {c.clip_id: c for c in panel}

    idx = json.loads((SCRATCH / "pc150_staging_index.json").read_text(encoding="utf-8"))
    s1_aud = json.loads((SCRATCH / "pc150_stage1_audited.json").read_text(encoding="utf-8"))
    jd_aud = json.loads((SCRATCH / "pc150_judge_audited.json").read_text(encoding="utf-8"))
    b0_aud = json.loads((SCRATCH / "pc150_b0_audited.json").read_text(encoding="utf-8"))
    b1_raw = json.loads((SCRATCH / "pc150_b1_raw.json").read_text(encoding="utf-8"))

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

    # Load reused exact-match original Tier B predictions (preserving raw_score, cues, briefs)
    prev_v2_by_id = {
        row["clip_id"]: ContenderPrediction.model_validate(row)
        for row in json.loads(
            (REPORTS_DIR / "predictions" / "c4_veritas_v2_flagship.json").read_text(encoding="utf-8")
        )
        if row["clip_id"] in clips_by_id
    }
    prev_b0_by_id = {
        row["clip_id"]: ContenderPrediction.model_validate(row)
        for row in json.loads(
            (REPORTS_DIR / "predictions" / "b0_transcript_astra_v2_120.json").read_text(encoding="utf-8")
        )
        if row["clip_id"] in clips_by_id
    }

    # Build new blind -> ClipRecord map for v2 Stage 1 & Stage 2
    v2_blind_to_clip: dict[str, ClipRecord] = {}
    for b in idx["comparative_batches"] + idx["paired_batches"]:
        for bid, cid in b["blind_to_clip_id"].items():
            v2_blind_to_clip[bid] = clips_by_id[cid]

    examiner_rows = {bid: v["row"] for bid, v in s1_aud.items()}
    judge_rows = {bid: v["row"] for bid, v in jd_aud.items()}
    s1_lat = {bid: float(v.get("duration_s", 0.0)) for bid, v in s1_aud.items()}
    s2_lat = {bid: float(v.get("duration_s", 0.0)) for bid, v in jd_aud.items()}

    # 1. VERITAS v2 Flagship = newly scored active + reused exact-match + auto-abstain
    v2_new_active = merge_v2_examiner_and_judge(
        examiner_rows_by_blind=examiner_rows,
        judge_rows_by_blind=judge_rows,
        blind_to_clip=v2_blind_to_clip,
        intake_map=intake_map,
        contender_id=CONTENDER_ID,
        stage1_latency_by_blind=s1_lat,
        stage2_latency_by_blind=s2_lat,
    )
    v2_reused = [
        prev_v2_by_id[cid].model_copy(deep=True) for cid in idx["reused_v2_clip_ids"]
    ]
    v2_abstain = [
        build_auto_abstain_prediction(clips_by_id[cid], CONTENDER_ID, intake_map[cid])
        for cid in idx["auto_abstain_clip_ids"]
    ]
    v2_preds = sorted(v2_new_active + v2_reused + v2_abstain, key=lambda p: p.clip_id)
    assert len(v2_preds) == len(panel), f"Expected {len(panel)} v2 preds, got {len(v2_preds)}"

    # 1b. Stage-1 Examiner Ablation (using reused v2 raw_score for the 29 original clips + fresh Stage-1 for new clips)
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
    v2_s1_new = merge_v2_examiner_and_judge(
        examiner_rows_by_blind=examiner_rows,
        judge_rows_by_blind=s1_as_judge,
        blind_to_clip=v2_blind_to_clip,
        intake_map=intake_map,
        contender_id="c4_veritas_v2_stage1_examiner",
        stage1_latency_by_blind=s1_lat,
    )
    v2_s1_reused = [
        p.model_copy(deep=True, update={"contender_id": "c4_veritas_v2_stage1_examiner"})
        for p in v2_reused
    ]
    v2_s1_abstain = [
        build_auto_abstain_prediction(
            clips_by_id[cid], "c4_veritas_v2_stage1_examiner", intake_map[cid]
        )
        for cid in idx["auto_abstain_clip_ids"]
    ]
    v2_stage1_preds = sorted(v2_s1_new + v2_s1_reused + v2_s1_abstain, key=lambda p: p.clip_id)

    # 2. Paired Baseline 0 Transcript-Only across full panel
    b0_preds: list[ContenderPrediction] = [
        prev_b0_by_id[cid].model_copy(deep=True) for cid in idx["reused_b0_clip_ids"]
    ]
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
    assert len(b0_preds) == len(panel), f"Expected {len(panel)} B0 preds, got {len(b0_preds)}"

    # 3. Paired Baseline 1 Classical AV across full panel
    b1_preds = [ContenderPrediction.model_validate(x) for x in b1_raw]
    for p in b1_preds:
        p.intake_status = intake_map[p.clip_id].status
    b1_preds.sort(key=lambda p: p.clip_id)
    assert len(b1_preds) == len(panel), f"Expected {len(panel)} B1 preds, got {len(b1_preds)}"

    # 4. Deterministic MediaPipe 1.4 FaceLandmarker + FFmpeg RMS cue grounding on all new cues
    print("Grounding newly emitted audiovisual cues for c4_veritas_v2_flagship...")
    v2_preds = _ground_missing(v2_preds, clips_by_id, CONTENDER_ID)
    v2_cues_by_id = {p.clip_id: p.cues for p in v2_preds}
    for p in v2_stage1_preds:
        p.cues = v2_cues_by_id[p.clip_id]
    print("Grounding b1_classical_av cues...")
    b1_preds = _ground_missing(b1_preds, clips_by_id, "b1_classical_av_pc150")

    # 5. Strictly speaker-disjoint 5-fold OOF Platt + Split Conformal calibration across full Tier B cohort
    all_contenders: dict[str, list[ContenderPrediction]] = {
        CONTENDER_ID: calibrate_predictions_out_of_fold(
            v2_preds, alpha=0.20, abstain_margin=0.08, n_folds=5
        ),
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

    # 6. Automated Rejection Gate & Paired DeLong Tests vs B0 & B1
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
        stratified_v2[cid] = _compute_stratified(plist, clips_by_id)

    metrics_list.sort(
        key=lambda m: (m.auroc_uncontaminated if m.auroc_uncontaminated is not None else -1.0),
        reverse=True,
    )

    def _paired(a_cid: str, b_cid: str, use_raw: bool = False) -> dict[str, Any]:
        am = {p.clip_id: p for p in all_contenders[a_cid]}
        bm = {p.clip_id: p for p in all_contenders[b_cid]}
        ids = sorted(clips_by_id.keys())
        y = np.array([am[i].label for i in ids], dtype=int)
        sa = np.array(
            [
                float(am[i].raw_score if use_raw else (am[i].calibrated_prob or am[i].raw_score))
                for i in ids
            ]
        )
        sb = np.array(
            [
                float(bm[i].raw_score if use_raw else (bm[i].calibrated_prob or bm[i].raw_score))
                for i in ids
            ]
        )
        a_auc = float(roc_auc_score(y, sa))
        b_auc = float(roc_auc_score(y, sb))
        delta, pval = delong_paired_test(y, sa, sb)
        return {
            "n": len(ids),
            "auroc_a": round(a_auc, 4),
            "auroc_b": round(b_auc, 4),
            "delta": round(float(delta or 0.0), 4),
            "delong_p": round(float(pval if pval is not None else 1.0), 5),
        }

    paired_delong = {
        "v2_flagship_vs_b0_calibrated": _paired(CONTENDER_ID, "b0_transcript_astra", use_raw=False),
        "v2_flagship_vs_b0_raw": _paired(CONTENDER_ID, "b0_transcript_astra", use_raw=True),
        "v2_flagship_vs_b1_calibrated": _paired(CONTENDER_ID, "b1_classical_av", use_raw=False),
        "v2_flagship_vs_b1_raw": _paired(CONTENDER_ID, "b1_classical_av", use_raw=True),
    }

    # 7. Save dedicated Tier B 150+ predictions & merge newly scored Tier B clips into c4_veritas_v2_flagship.json
    pred_dir = REPORTS_DIR / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    (pred_dir / "c4_veritas_v2_post_cutoff_150.json").write_text(
        json.dumps([p.model_dump() for p in all_contenders[CONTENDER_ID]], indent=2),
        encoding="utf-8",
    )
    (pred_dir / "b0_transcript_post_cutoff_150.json").write_text(
        json.dumps([p.model_dump() for p in all_contenders["b0_transcript_astra"]], indent=2),
        encoding="utf-8",
    )
    (pred_dir / "b1_classical_post_cutoff_150.json").write_text(
        json.dumps([p.model_dump() for p in all_contenders["b1_classical_av"]], indent=2),
        encoding="utf-8",
    )

    # Merge newly scored Tier B clips into c4_veritas_v2_flagship.json so every new clip is live in Workbench Inspector
    flagship_path = pred_dir / f"{CONTENDER_ID}.json"
    existing_flagship = {
        row["clip_id"]: row for row in json.loads(flagship_path.read_text(encoding="utf-8"))
    }
    added_workbench = 0
    for p in all_contenders[CONTENDER_ID]:
        if p.clip_id not in existing_flagship:
            existing_flagship[p.clip_id] = p.model_dump()
            added_workbench += 1
    flagship_path.write_text(
        json.dumps(
            sorted(existing_flagship.values(), key=lambda r: r["clip_id"]), indent=2
        ),
        encoding="utf-8",
    )
    print(f"Merged +{added_workbench} newly scored Tier B clips into {flagship_path.name} (total={len(existing_flagship)})")

    # 8. Write leaderboard_post_cutoff_150.{json,md} and embed in reports/leaderboard.json
    report: dict[str, Any] = {
        "version": "post_cutoff_extended_v2",
        "cutoff_date": idx["cutoff_date"],
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "n_clips": len(panel),
        "n_speakers": len({c.speaker_id for c in panel}),
        "n_truth": sum(c.label == 0 for c in panel),
        "n_lie": sum(c.label == 1 for c in panel),
        "total_api_spend_usd": 0.0,
        "intake_summary": idx["intake_summary"],
        "contenders": [m.model_dump() for m in metrics_list],
        "raw_auroc_by_contender": raw_aucs,
        "stratified_v2": stratified_v2,
        "paired_delong": paired_delong,
    }
    (REPORTS_DIR / "leaderboard_post_cutoff_150.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    _write_markdown(report, REPORTS_DIR / "leaderboard_post_cutoff_150.md")

    lb_path = REPORTS_DIR / "leaderboard.json"
    if lb_path.exists():
        lb = json.loads(lb_path.read_text(encoding="utf-8"))
        lb["post_cutoff_extended"] = report
        lb_path.write_text(json.dumps(lb, indent=2), encoding="utf-8")

    print(f"\nDONE in {time.perf_counter() - t0:.1f}s!\n")
    print((REPORTS_DIR / "leaderboard_post_cutoff_150.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
