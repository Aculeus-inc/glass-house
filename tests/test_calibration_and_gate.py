"""Tests for OOF Platt+Conformal calibration, ECE, Brier Skill, DeLong test, and Rejection Gate."""

from __future__ import annotations

import numpy as np

from veritas.eval.calibration import (
    calibrate_predictions_out_of_fold,
    compute_brier_and_skill,
    compute_ece,
    compute_selective_metrics,
    delong_paired_test,
)
from veritas.eval.gate import evaluate_contender
from veritas.schemas import ClipRecord, ContenderPrediction, GroundedCue


def _make_pred(
    cid: str,
    spk: str,
    label: int,
    raw: float,
    contender: str = "c_test",
    tier: str = "tier_b_post_cutoff",
    verified: bool = True,
) -> ContenderPrediction:
    return ContenderPrediction(
        clip_id=cid,
        contender_id=contender,
        speaker_id=spk,
        dataset="post_cutoff",
        tier=tier,  # type: ignore[arg-type]
        label=label,  # type: ignore[arg-type]
        raw_score=raw,
        cues=[
            GroundedCue(
                start_s=1.0,
                end_s=2.0,
                channel="visual",
                cue_type="brow_furrow",
                description="test cue",
                direction="deceptive_signal",
                strength=0.6,
                benign_alternative="cognitive load",
                verified=verified,
            )
        ],
    )


def test_delong_detects_real_lift() -> None:
    rng = np.random.default_rng(7)
    y = np.array([0, 1] * 40)
    strong = np.clip(y * 0.65 + 0.15 + rng.normal(0, 0.12, size=len(y)), 0.01, 0.99)
    weak = np.clip(y * 0.15 + 0.42 + rng.normal(0, 0.25, size=len(y)), 0.01, 0.99)
    delta, pval = delong_paired_test(y, strong, weak)
    assert delta is not None and delta > 0.15
    assert pval is not None and pval < 0.01


def test_oof_calibration_and_selective_abstention() -> None:
    rng = np.random.default_rng(12)
    preds = []
    for i in range(60):
        lbl = i % 2
        # Overconfident raw logits that need Platt shrinkage
        score = float(np.clip(0.92 if lbl == 1 else 0.08, 0.01, 0.99))
        if rng.random() < 0.18:
            score = 0.55 if lbl == 0 else 0.45  # hard ambiguous cases
        preds.append(_make_pred(f"c{i}", f"spk_{i}", lbl, score))

    cal = calibrate_predictions_out_of_fold(preds, alpha=0.20, abstain_margin=0.08, n_folds=5)
    assert all(p.calibrated_prob is not None for p in cal)
    assert all(p.decision in ("TRUTHFUL", "DECEPTIVE", "ABSTAIN") for p in cal)

    y = np.array([p.label for p in cal])
    probs = np.array([p.calibrated_prob for p in cal])
    ece = compute_ece(y, probs)
    brier, bss = compute_brier_and_skill(y, probs)
    aurc, sel_acc, mono = compute_selective_metrics(y, probs)
    assert ece < 0.25
    assert bss > 0.2
    assert mono is True
    assert sel_acc["30%"] >= sel_acc["100%"]


def test_small_n_temperature_scaling_preserves_rank_order() -> None:
    from sklearn.metrics import roc_auc_score

    preds = [
        _make_pred(f"s{i}", f"spk_{i}", i % 2, 0.58 if i % 2 else 0.44)
        for i in range(24)
    ]
    raw_auc = roc_auc_score([p.label for p in preds], [p.raw_score for p in preds])
    calibrate_predictions_out_of_fold(preds, alpha=0.20, abstain_margin=0.06, n_folds=4)
    cal_auc = roc_auc_score([p.label for p in preds], [p.calibrated_prob for p in preds])
    assert raw_auc == 1.0
    assert cal_auc >= 0.99


def test_rejection_gate_catches_cliff_and_ungrounded_cues() -> None:
    clips = {
        f"c{i}": ClipRecord(
            clip_id=f"c{i}",
            dataset="post_cutoff",
            tier="tier_b_post_cutoff",
            domain="bluff",
            speaker_id=f"spk_{i}",
            label=i % 2,  # type: ignore[arg-type]
            video_path="dummy.mp4",
            duration_seconds=10.0,
            source_date="2026-07-01",
        )
        for i in range(20)
    }
    preds = [_make_pred(f"c{i}", f"spk_{i}", i % 2, 0.85 if i % 2 else 0.15, verified=False) for i in range(20)]
    preds[0].cliff_breached = True
    calibrate_predictions_out_of_fold(preds)

    metrics = evaluate_contender("c_bad", preds, clips, enforce_baseline_lift=False)
    assert metrics.gate_passed is False
    assert any("272K" in f for f in metrics.gate_failures)
    assert any("grounding" in f.lower() for f in metrics.gate_failures)
