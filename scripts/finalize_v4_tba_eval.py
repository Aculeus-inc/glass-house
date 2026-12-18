"""Finalize the VERITAS v4 Tactical Behavior Assessment (TBA) 5-Second Cluster controlled experiment.

Compares VERITAS v4 (TBA Stimulus-Anchored 5-Second Cluster + Conveying-vs-Convincing +
Aldert Vrij Verifiability + Direct Multimodal Scoring, NO blind text-only overwrite)
against:
  - VERITAS v3 Stage-1 Neutral Examiner Only (global neutral baseline cues)
  - VERITAS v2 Control (unlabeled sibling Roundtable baseline)
  - Baseline 0 (Transcript-Only Astra)
  - Baseline 1 (Classical MediaPipe FACS + Prosody)
on the EXACT SAME n = 53 strictly post-May 2026 *The Traitors* Roundtable clips.

Outputs:
  - reports/predictions/c6_veritas_v4_tba_cluster.json
  - reports/leaderboard_v4_tba_cluster.json
  - reports/leaderboard_v4_tba_cluster.md
  - updates reports/leaderboard.json with top-level "v4_tba_cluster" block
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import roc_auc_score

from veritas.config import ARTIFACTS_DIR, MANIFESTS_DIR, PROJECT_ROOT, REPORTS_DIR
from veritas.eval.calibration import calibrate_predictions_out_of_fold, delong_paired_test
from veritas.eval.datasets import load_manifest
from veritas.eval.gate import evaluate_contender
from veritas.eval.grounding import verify_prediction_grounding
from veritas.schemas import ClipRecord, ContenderPrediction, GroundedCue

SCRATCH = Path(
    os.environ.get("VERITAS_V4_SCRATCH", str(Path.home() / ".agent-scratch" / "veritas_v4_tba"))
)
V4_CONTENDER_ID = "c6_veritas_v4_tba_cluster"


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
    index = json.loads((SCRATCH / "v4_staging_index.json").read_text(encoding="utf-8"))
    raw_all: dict[str, dict[str, Any]] = json.loads(
        (SCRATCH / "v4_tba_all.json").read_text(encoding="utf-8")
    )

    panel = load_manifest(MANIFESTS_DIR / "post_cutoff_tier_b.json")
    clips_by_id = {c.clip_id: c for c in panel}
    target_ids: list[str] = index["target_clip_ids"]
    target_set = set(target_ids)

    blind_to_clip: dict[str, ClipRecord] = {}
    for b in index["batches"]:
        for bid, cid in b["blind_to_clip_id"].items():
            blind_to_clip[bid] = clips_by_id[cid]

    missing = [bid for bid in blind_to_clip if bid not in raw_all]
    if missing:
        raise RuntimeError(f"Incomplete v4 TBA results: missing {len(missing)} clips: {missing}")

    # 1. Build VERITAS v4 predictions directly from multimodal TBA Examiner (NO blind text overwrite!)
    v4_preds: list[ContenderPrediction] = []
    cluster_stats = {
        "n_clips_with_5s_cluster": 0,
        "lies_with_cluster": 0,
        "truths_with_cluster": 0,
        "convincing_lies": 0,
        "convincing_truths": 0,
        "conveying_lies": 0,
        "conveying_truths": 0,
    }

    _CODE_TO_CHANNEL = {
        "non_answer_statement": "verbal",
        "missing_or_weak_denial": "verbal",
        "convincing_pledge": "verbal",
        "exclusion_qualifier": "verbal",
        "stalling_or_repeat": "verbal",
        "attack_or_deflection": "verbal",
        "selective_memory": "verbal",
        "pronoun_tense_distancing": "verbal",
        "verifiable_detail_collapse": "verbal",
        "direct_verifiable_conveying": "verbal",
        "verbal_nonverbal_disconnect": "cross_modal",
        "autonomic_onset_burst": "visual",
        "grooming_or_barrier": "visual",
        "anchor_point_shift": "visual",
        "onset_latency_spike": "acoustic",
    }

    for bid, clip in blind_to_clip.items():
        row = raw_all[bid]
        t0 = max(0.0, float(row.get("stimulus_t0_s", 0.0)))
        benign_text = str(
            row.get("strongest_benign_explanation")
            or row.get("benign_check")
            or row.get("benign_alternative")
            or "High-stakes roundtable stress or conversational turn-taking."
        )[:400]
        base_text = str(
            row.get("within_subject_baseline_summary")
            or row.get("baseline_comparison")
            or row.get("baseline_delta")
            or ""
        )[:400]
        stim_text = str(row.get("stimulus_trigger") or row.get("stimulus") or "")[:200]
        cues: list[GroundedCue] = []
        in_window_deceptive = 0
        in_window_channels: set[str] = set()
        for rc in (row.get("cues") or [])[:6]:
            raw_s0 = rc.get("start_s", rc.get("timestamp_s", 0.0))
            s0 = max(0.0, min(float(raw_s0), clip.duration_seconds))
            raw_s1 = rc.get("end_s", min(s0 + 1.2, clip.duration_seconds))
            s1 = max(s0, min(float(raw_s1), clip.duration_seconds))
            code = str(rc.get("indicator_code") or rc.get("cue_type") or "tba_cue")[:64]
            channel = rc.get("channel") or _CODE_TO_CHANNEL.get(code, "cross_modal")
            if channel not in {"visual", "acoustic", "cross_modal", "verbal", "baseline_delta"}:
                channel = "cross_modal"
            direction = rc.get("direction") or (
                "truthful_signal" if code == "direct_verifiable_conveying" else "deceptive_signal"
            )
            desc = str(rc.get("description") or rc.get("observation") or rc.get("evidence") or code)[:300]
            onset_delay = round(s0 - t0, 3)
            in_win = bool(rc.get("in_five_sec_window", -0.2 <= onset_delay <= 5.0))
            if in_win and direction == "deceptive_signal":
                in_window_deceptive += 1
                in_window_channels.add(str(channel))
            cue_kwargs: dict[str, Any] = dict(
                start_s=round(s0, 3),
                end_s=round(s1, 3),
                channel=channel,
                cue_type=str(rc.get("cue_type", code))[:80],
                description=desc,
                direction=direction,
                strength=float(min(1.0, max(0.0, rc.get("strength", 0.65)))),
                baseline_comparison=str(rc.get("baseline_comparison") or base_text)[:200],
                benign_alternative=str(rc.get("benign_alternative") or benign_text)[:200],
            )
            # Populate optional v4 fields if present on GroundedCue schema
            if "stimulus_t0_s" in GroundedCue.model_fields:
                cue_kwargs["stimulus_t0_s"] = round(t0, 3)
                cue_kwargs["onset_delay_s"] = onset_delay
                cue_kwargs["indicator_code"] = code
                cue_kwargs["cluster_id"] = "cluster_1" if (in_win and in_window_deceptive >= 2) else None
            cues.append(GroundedCue(**cue_kwargs))

        has_cluster = int(row.get("cluster_count", 0)) >= 1 or in_window_deceptive >= 2
        if has_cluster:
            cluster_stats["n_clips_with_5s_cluster"] += 1
            if clip.label == 1:
                cluster_stats["lies_with_cluster"] += 1
            else:
                cluster_stats["truths_with_cluster"] += 1
        dstyle = str(
            row.get("directness_style")
            or row.get("verbal_directness")
            or row.get("verbal_style")
            or "mixed"
        ).lower()
        if dstyle == "convincing":
            cluster_stats["convincing_lies" if clip.label == 1 else "convincing_truths"] += 1
        elif dstyle == "conveying":
            cluster_stats["conveying_lies" if clip.label == 1 else "conveying_truths"] += 1

        raw_score = round(float(min(1.0, max(0.0, row.get("deception_signal_score", 0.5)))), 5)
        summary_text = str(row.get("summary") or f"{stim_text} ({dstyle}, clusters={row.get('cluster_count', 0)})").strip()[:600]
        pred_kwargs: dict[str, Any] = dict(
            clip_id=clip.clip_id,
            contender_id=V4_CONTENDER_ID,
            speaker_id=clip.speaker_id,
            dataset=clip.dataset,
            tier=clip.tier,
            label=clip.label,
            raw_score=raw_score,
            verbal_confidence=round(float(min(1.0, max(0.0, row.get("verbal_confidence", abs(raw_score - 0.5) * 2.0)))), 5),
            summary=summary_text,
            within_subject_baseline_summary=base_text,
            strongest_benign_explanation=benign_text,
            prosecution_brief=str(row.get("prosecution_brief") or summary_text)[:500],
            defense_brief=str(row.get("defense_brief") or benign_text)[:500],
            intake_status="ELIGIBLE_WITH_BASELINE",
            intake_reason="VERITAS v4 TBA 5-Second Stimulus-Cluster + Verified Episode 1 Neutral Baseline.",
            reference_clip_ids=[f"v4_neutral_base_{clip.speaker_id}"],
            cues=cues,
            refused=bool(row.get("refused", False)),
            cost_usd=0.0,
        )
        if "tba_clusters" in ContenderPrediction.model_fields:
            pred_kwargs["stimulus_events"] = [
                {
                    "stimulus_t0_s": round(t0, 3),
                    "window_end_s": round(min(t0 + 5.0, clip.duration_seconds), 3),
                    "trigger": stim_text,
                }
            ]
            pred_kwargs["tba_clusters"] = (
                [
                    {
                        "cluster_id": "cluster_1",
                        "stimulus_t0_s": round(t0, 3),
                        "window_end_s": round(min(t0 + 5.0, clip.duration_seconds), 3),
                        "indicator_count": max(in_window_deceptive, 2 if has_cluster else 0),
                        "is_cross_channel": len(in_window_channels) >= 2,
                        "trigger": stim_text,
                    }
                ]
                if has_cluster
                else []
            )
            pred_kwargs["directness_audit"] = {
                "style": dstyle,
                "cluster_count": int(row.get("cluster_count", 0)),
            }
            pred_kwargs["verifiability_audit"] = {
                "committed_on_record": str(row.get("verifiability_committed", ""))[:300],
                "left_unsaid": str(row.get("verifiability_omitted", ""))[:300],
            }
            fq = str(row.get("follow_up_question", "")).strip()
            if fq:
                pred_kwargs["follow_up_questions"] = [
                    {
                        "question": fq[:260],
                        "why_it_works": "Closes the exact gap or hedge spotted inside the five-second window.",
                        "straight_answer_looks_like": "Immediate, specific facts (names, timing, exact numbers) with steady tone.",
                        "evasive_answer_looks_like": "Repeating the question, adding qualifiers, or shifting blame onto the questioner.",
                    }
                ]
        v4_preds.append(ContenderPrediction(**pred_kwargs))

    v4_preds.sort(key=lambda p: target_ids.index(p.clip_id))

    # 2. Verify physical cue grounding against source MP4s
    out_dir = ARTIFACTS_DIR / V4_CONTENDER_ID
    out_dir.mkdir(parents=True, exist_ok=True)
    for p in v4_preds:
        if p.cues:
            verify_prediction_grounding(
                p,
                clips_by_id[p.clip_id].video_path,
                artifact_dir=out_dir / p.clip_id,
            )
    _relativize_artifacts(v4_preds)
    calibrate_predictions_out_of_fold(v4_preds, n_folds=5, alpha=0.20, abstain_margin=0.08)

    pred_out = REPORTS_DIR / "predictions" / f"{V4_CONTENDER_ID}.json"
    pred_out.write_text(json.dumps([p.model_dump() for p in v4_preds], indent=2), encoding="utf-8")

    # 3. Load exact matched v3 Stage-1, v2, B0, B1 on the EXACT same n=53 clips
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

    # Load v3 Stage-1 metrics from leaderboard_v3_neutral_baseline.json for clean historical comparison
    v3_lb = json.loads((REPORTS_DIR / "leaderboard_v3_neutral_baseline.json").read_text(encoding="utf-8"))
    v3_s1_ref = next(
        (r for r in v3_lb["contenders"] if r["contender_id"] == "c5_v3_stage1_neutral_examiner"),
        None,
    )

    y = np.asarray([clips_by_id[cid].label for cid in target_ids], dtype=int)

    def _scores(preds: list[ContenderPrediction], raw: bool = False) -> np.ndarray:
        return np.asarray(
            [float(p.raw_score if raw else (p.calibrated_prob if p.calibrated_prob is not None else p.raw_score)) for p in preds],
            dtype=float,
        )

    contenders_map = [
        (V4_CONTENDER_ID, "VERITAS v4 (TBA 5-Second Cluster + Verifiability + Neutral Baseline)", v4_preds),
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
                "selective_monotonic": bool(m.monotonic_selective_accuracy),
                "selective_30pct": (m.selective_accuracy_at_coverage or {}).get("30%"),
                "canada_s04_n": len(ca_idx),
                "canada_s04_raw_auroc": _safe_auc([int(y[i]) for i in ca_idx], [float(_scores(preds, True)[i]) for i in ca_idx]),
                "canada_s04_cal_auroc": _safe_auc([int(y[i]) for i in ca_idx], [float(_scores(preds, False)[i]) for i in ca_idx]),
                "australia_s03_n": len(au_idx),
                "australia_s03_raw_auroc": _safe_auc([int(y[i]) for i in au_idx], [float(_scores(preds, True)[i]) for i in au_idx]),
                "australia_s03_cal_auroc": _safe_auc([int(y[i]) for i in au_idx], [float(_scores(preds, False)[i]) for i in au_idx]),
                "metrics": m.model_dump(),
            }
        )
    if v3_s1_ref is not None:
        summary_rows.insert(1, v3_s1_ref)

    v4_raw_s, v4_cal_s = _scores(v4_preds, True), _scores(v4_preds, False)
    v2_raw_s, v2_cal_s = _scores(v2_preds, True), _scores(v2_preds, False)
    b0_cal_s, b1_cal_s = _scores(b0_preds, False), _scores(b1_preds, False)

    def _dl(sa: np.ndarray, sb: np.ndarray) -> dict[str, float]:
        diff, p = delong_paired_test(y, sa, sb)
        return {"diff": round(float(diff or 0.0), 4), "p_value": round(float(p if p is not None else 1.0), 4)}

    paired = {
        "v4_vs_v2_raw": _dl(v4_raw_s, v2_raw_s),
        "v4_vs_v2_calibrated": _dl(v4_cal_s, v2_cal_s),
        "v4_vs_b0_calibrated": _dl(v4_cal_s, b0_cal_s),
        "v4_vs_b1_calibrated": _dl(v4_cal_s, b1_cal_s),
    }

    report = {
        "experiment": "VERITAS v4 Tactical Behavior Assessment (TBA) 5-Second Stimulus-Cluster + Verifiability Controlled A/B",
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "cutoff_date": "2026-05-18",
        "cohort": {
            "n_clips": len(target_ids),
            "n_traitor_lies": int(y.sum()),
            "n_faithful_truths": int((y == 0).sum()),
            "n_speakers": index["n_speakers"],
            "shows": ["The Traitors Canada S04 (2026-09)", "The Traitors Australia S03 (2026-08)"],
            "protocol": "Philip Houston / BIA TBA 5-Second Rule + Cluster Rule (>=2 indicators) + Conveying-vs-Convincing + Vrij Verifiability + Direct Multimodal Scoring vs Episode 1 Neutral Baseline",
        },
        "tba_cluster_diagnostics": cluster_stats,
        "paired_delong_tests": paired,
        "contenders": summary_rows,
    }

    (REPORTS_DIR / "leaderboard_v4_tba_cluster.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    lines = [
        "# VERITAS v4 — Tactical Behavior Assessment (TBA) 5-Second Cluster Controlled A/B (Strictly Post-May 2026)",
        "",
        f"**Cohort:** `n = {len(target_ids)}` strictly post-`2026-05-18` *The Traitors* Roundtable clips "
        f"(`{int(y.sum())}` Traitor lies / `{int((y == 0).sum())}` Faithful truths across `{index['n_speakers']}` unseen speakers).",
        "**Methodology Upgrade:** Replaced global stress-cue scanning with **Stimulus-Anchored 5-Second Onset Windows**, **Cluster Rule (`>= 2` independent indicators)**, **Conveying-vs-Convincing verbal evasion audit**, **Verifiability auditing**, and **Direct Multimodal Scoring** (no blind text-only overwrite).",
        "",
        "| Contender | Raw AUROC | Cal AUROC | ECE | Brier Skill | Cue Grounding | CA S04 Raw | AU S03 Raw |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in summary_rows:
        g_str = f"{r['cue_grounding_rate']:.1%}" if r.get("cue_grounding_rate") is not None else "—"
        lines.append(
            f"| {r['display_name']} | {r['auroc_raw']:.4f} | {r['auroc_calibrated']:.4f} | "
            f"{r['ece']:.4f} | {r['brier_skill']:.4f} | {g_str} | "
            f"{r['canada_s04_raw_auroc']} | {r['australia_s03_raw_auroc']} |"
        )
    lines.extend(
        [
            "",
            "## Paired DeLong Tests (Exact Same n=53 Clips)",
            f"- **v4 TBA vs v2 Control (Raw AUROC):** delta = `{paired['v4_vs_v2_raw']['diff']:+.4f}`, p = `{paired['v4_vs_v2_raw']['p_value']:.4f}`",
            f"- **v4 TBA vs v2 Control (Calibrated AUROC):** delta = `{paired['v4_vs_v2_calibrated']['diff']:+.4f}`, p = `{paired['v4_vs_v2_calibrated']['p_value']:.4f}`",
            f"- **v4 TBA vs Transcript-Only B0 (Calibrated AUROC):** delta = `{paired['v4_vs_b0_calibrated']['diff']:+.4f}`, p = `{paired['v4_vs_b0_calibrated']['p_value']:.4f}`",
            f"- **v4 TBA vs Classical FACS+Prosody B1 (Calibrated AUROC):** delta = `{paired['v4_vs_b1_calibrated']['diff']:+.4f}`, p = `{paired['v4_vs_b1_calibrated']['p_value']:.4f}`",
            "",
            "## TBA Diagnostic Breakdown",
            f"- **Clips triggering a 5-Second Cluster:** `{cluster_stats['n_clips_with_5s_cluster']}` (`{cluster_stats['lies_with_cluster']}` Traitor lies vs `{cluster_stats['truths_with_cluster']}` Faithful truths)",
            f"- **Directness Style (`Convincing` vs `Conveying`):** Convincing = `{cluster_stats['convincing_lies']}` lies / `{cluster_stats['convincing_truths']}` truths; Conveying = `{cluster_stats['conveying_lies']}` lies / `{cluster_stats['conveying_truths']}` truths",
            "",
        ]
    )
    (REPORTS_DIR / "leaderboard_v4_tba_cluster.md").write_text("\n".join(lines), encoding="utf-8")

    lb_path = REPORTS_DIR / "leaderboard.json"
    if lb_path.exists():
        lb = json.loads(lb_path.read_text(encoding="utf-8"))
        lb["v4_tba_cluster"] = report
        lb_path.write_text(json.dumps(lb, indent=2), encoding="utf-8")

    print("\n".join(lines))


if __name__ == "__main__":
    main()
