"""Layer-2 Automated Rejection Gate enforcing all hard invariants from EVAL_SPEC.md."""

from __future__ import annotations

from collections import defaultdict
from typing import Optional

import numpy as np
from sklearn.metrics import roc_auc_score

from veritas.eval.calibration import (
    bootstrap_auroc_ci,
    compute_brier_and_skill,
    compute_ece,
    compute_selective_metrics,
    delong_paired_test,
)
from veritas.schemas import ClipRecord, ContenderMetrics, ContenderPrediction


# Frozen Gate Thresholds from EVAL_SPEC.md
GATE_MIN_DELTA_AUROC_VS_B0 = 0.05
GATE_MAX_DELONG_P = 0.05
GATE_MAX_ECE = 0.05
GATE_MIN_BSS = 0.0
GATE_MAX_HARD_NEG_FPR = 0.15
GATE_MIN_GROUNDING_RATE = 0.95


def evaluate_contender(
    contender_id: str,
    predictions: list[ContenderPrediction],
    clips_by_id: dict[str, ClipRecord],
    b0_predictions: Optional[list[ContenderPrediction]] = None,
    b1_predictions: Optional[list[ContenderPrediction]] = None,
    enforce_baseline_lift: bool = True,
) -> ContenderMetrics:
    """Compute complete metrics and apply the automated rejection gate."""
    n_clips = len(predictions)
    n_refused = sum(1 for p in predictions if p.refused)
    n_errors = sum(1 for p in predictions if p.error is not None)

    valid_all = [p for p in predictions if not p.refused and p.error is None]
    uncontam = [
        p
        for p in valid_all
        if not clips_by_id[p.clip_id].memorization_quarantined
    ]

    def _prob(p: ContenderPrediction) -> float:
        return p.calibrated_prob if p.calibrated_prob is not None else p.raw_score

    # AUROC (all & uncontaminated with speaker-clustered bootstrap 95% CI)
    auroc_all: Optional[float] = None
    if len(valid_all) >= 2 and len({p.label for p in valid_all}) == 2:
        auroc_all = round(
            float(roc_auc_score([p.label for p in valid_all], [_prob(p) for p in valid_all])), 5
        )

    y_unc = np.array([p.label for p in uncontam], dtype=int)
    p_unc = np.array([_prob(p) for p in uncontam], dtype=float)
    spks_unc = [p.speaker_id for p in uncontam]
    auroc_unc, ci_lo, ci_hi = bootstrap_auroc_ci(y_unc, p_unc, speakers=spks_unc, n_boot=800)

    # Per-dataset AUROC
    by_ds: dict[str, list[ContenderPrediction]] = defaultdict(list)
    for p in uncontam:
        by_ds[p.dataset].append(p)
    auroc_by_dataset: dict[str, Optional[float]] = {}
    for ds, items in sorted(by_ds.items()):
        if len(items) >= 2 and len({x.label for x in items}) == 2:
            auroc_by_dataset[ds] = round(
                float(roc_auc_score([x.label for x in items], [_prob(x) for x in items])), 5
            )
        else:
            auroc_by_dataset[ds] = None

    # Paired DeLong tests vs Baseline 0 and Baseline 1 on matched uncontaminated clips
    def _paired_vs(ref_preds: Optional[list[ContenderPrediction]]) -> tuple[Optional[float], Optional[float]]:
        if not ref_preds:
            return None, None
        ref_map = {p.clip_id: _prob(p) for p in ref_preds if not p.refused and p.error is None}
        matched = [p for p in uncontam if p.clip_id in ref_map]
        if len(matched) < 4:
            return None, None
        ym = np.array([p.label for p in matched], dtype=int)
        pa = np.array([_prob(p) for p in matched], dtype=float)
        pb = np.array([ref_map[p.clip_id] for p in matched], dtype=float)
        return delong_paired_test(ym, pa, pb)

    delta_b0, p_b0 = _paired_vs(b0_predictions)
    delta_b1, p_b1 = _paired_vs(b1_predictions)

    # Calibration & selective abstention on uncontaminated binary set
    ece_unc = compute_ece(y_unc, p_unc) if len(y_unc) > 0 else None
    brier, bss = compute_brier_and_skill(y_unc, p_unc) if len(y_unc) > 0 else (None, None)
    aurc, sel_acc, monotonic = compute_selective_metrics(y_unc, p_unc) if len(y_unc) > 0 else (None, {}, False)

    # Tier C Hard-Negative Confounder FPR (truthful stress/accent controls falsely flagged DECEPTIVE)
    hard_negs = [p for p in valid_all if p.tier == "tier_c_hard_negative"]
    hard_neg_fpr: Optional[float] = None
    if hard_negs:
        # Count explicit DECEPTIVE calls (or prob >= 0.5 when decision not set)
        false_pos = sum(
            1
            for p in hard_negs
            if (p.decision == "DECEPTIVE") or (p.decision is None and _prob(p) >= 0.5)
        )
        hard_neg_fpr = round(false_pos / len(hard_negs), 5)

    # Evidence grounding summary
    all_cues = [c for p in valid_all for c in p.cues if c.verified is not None]
    grounding_rate: Optional[float] = None
    if all_cues:
        grounding_rate = round(sum(1 for c in all_cues if c.verified) / len(all_cues), 5)

    # Cost & envelope compliance
    total_cost = round(sum(p.cost_usd for p in predictions), 6)
    total_dur_min = sum(clips_by_id[p.clip_id].duration_seconds for p in predictions) / 60.0
    cost_per_min = round(total_cost / total_dur_min, 5) if total_dur_min > 0 else 0.0
    max_peak_tokens = max((p.peak_request_input_tokens for p in predictions), default=0)
    max_audio_bytes = max((p.total_decoded_audio_bytes for p in predictions), default=0)
    cliff_breaches = sum(1 for p in predictions if p.cliff_breached)
    audio_breaches = sum(1 for p in predictions if p.audio_cap_breached)

    # Automated Rejection Gate checks
    failures: list[str] = []
    if cliff_breaches > 0:
        failures.append(f"Breached 272K input-token pricing cliff on {cliff_breaches} clip(s).")
    if audio_breaches > 0:
        failures.append(f"Hit 64 MiB decoded audio ceiling on {audio_breaches} clip(s).")
    if ece_unc is None or ece_unc > GATE_MAX_ECE:
        failures.append(f"Calibration failed: ECE={ece_unc} > {GATE_MAX_ECE}.")
    if bss is None or bss <= GATE_MIN_BSS:
        failures.append(f"Calibration skill failed: Brier Skill Score={bss} <= {GATE_MIN_BSS}.")
    if not monotonic:
        failures.append("Selective accuracy failed to improve monotonically with abstention.")
    if hard_neg_fpr is not None and hard_neg_fpr > GATE_MAX_HARD_NEG_FPR:
        failures.append(
            f"Hard-negative confounder stress FPR={hard_neg_fpr:.3f} > {GATE_MAX_HARD_NEG_FPR:.2f}."
        )
    if grounding_rate is not None and grounding_rate < GATE_MIN_GROUNDING_RATE:
        failures.append(
            f"Evidence grounding failed: verified_rate={grounding_rate:.3f} < {GATE_MIN_GROUNDING_RATE:.2f}."
        )

    if enforce_baseline_lift:
        if delta_b0 is None or p_b0 is None:
            failures.append("Missing paired comparison vs Baseline 0 (transcript-only).")
        elif delta_b0 < GATE_MIN_DELTA_AUROC_VS_B0 or p_b0 >= GATE_MAX_DELONG_P:
            failures.append(
                f"Failed lift vs Baseline 0: delta_AUROC={delta_b0:+.4f} (need >= +{GATE_MIN_DELTA_AUROC_VS_B0}), "
                f"DeLong p={p_b0:.4f} (need < {GATE_MAX_DELONG_P})."
            )
        if delta_b1 is None:
            failures.append("Missing paired comparison vs Baseline 1 (classical kinematics+prosody).")
        elif delta_b1 <= 0.0:
            failures.append(f"Failed to beat Baseline 1 (classical kinematics+prosody): delta_AUROC={delta_b1:+.4f}.")

    return ContenderMetrics(
        contender_id=contender_id,
        n_clips=n_clips,
        n_uncontaminated=len(uncontam),
        n_refused=n_refused,
        n_errors=n_errors,
        auroc_all=auroc_all,
        auroc_uncontaminated=auroc_unc,
        auroc_ci_low=ci_lo,
        auroc_ci_high=ci_hi,
        auroc_by_dataset=auroc_by_dataset,
        delta_auroc_vs_b0=delta_b0,
        delong_p_vs_b0=p_b0,
        delta_auroc_vs_b1=delta_b1,
        delong_p_vs_b1=p_b1,
        ece_uncontaminated=ece_unc,
        brier_score=brier,
        brier_skill_score=bss,
        aurc=aurc,
        selective_accuracy_at_coverage=sel_acc,
        monotonic_selective_accuracy=monotonic,
        hard_negative_fpr=hard_neg_fpr,
        grounding_verified_rate=grounding_rate,
        total_cues_audited=len(all_cues),
        total_cost_usd=total_cost,
        cost_per_video_minute_usd=cost_per_min,
        max_peak_input_tokens=max_peak_tokens,
        max_decoded_audio_bytes=max_audio_bytes,
        cliff_breaches=cliff_breaches,
        audio_cap_breaches=audio_breaches,
        gate_passed=(len(failures) == 0),
        gate_failures=failures,
    )
