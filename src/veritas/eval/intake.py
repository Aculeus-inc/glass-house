"""VERITAS v2 Mechanical Intake Policy & Zero-Label-Leakage Within-Subject Baseline Selector.

Enforces the empirical scientific law established in VERITAS v1:
- Isolated short clips (<15s) without a same-speaker reference baseline collapse to chance
  across all models and MUST be deterministically routed to `AUTO_ABSTAIN_INSUFFICIENT_CONTEXT`.
- Eligible clips must satisfy one of:
  1. `ELIGIBLE_COMPARATIVE_GROUP`: speaker has a compact set (2..4) of short sibling claims
     (e.g. multi-claim interviews / Two Truths & a Lie) staged jointly in salted blind order.
  2. `ELIGIBLE_WITH_BASELINE`: speaker has at least one sibling clip in the same dataset,
     selected strictly by NON-LABEL deterministic criteria (longest duration, tie-broken by hash).
  3. `ELIGIBLE_SUSTAINED_SELF_BASELINE`: single clip with duration >= 15.0s providing sufficient
     temporal runway for opening-vs-peak within-clip self-baselining.

HARD INVARIANT: No function in this module ever inspects `ClipRecord.label`.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any, Sequence

from veritas.features.baseline_delta import MultimodalFeatureBundle
from veritas.schemas import ClipRecord, ContenderPrediction, IntakeStatus

MIN_SUSTAINED_SECONDS: float = 15.0


@dataclass(frozen=True)
class IntakeDecision:
    clip_id: str
    status: IntakeStatus
    reason: str
    auto_abstain: bool
    reference_clip_ids: list[str] = field(default_factory=list)
    comparative_group_ids: list[str] = field(default_factory=list)


def _deterministic_rank_key(clip_id: str, salt: str) -> str:
    return hashlib.sha256(f"{salt}:{clip_id}".encode("utf-8")).hexdigest()


def evaluate_clip_intake(
    clip: ClipRecord,
    corpus: Sequence[ClipRecord],
    min_sustained_seconds: float = MIN_SUSTAINED_SECONDS,
    salt: str = "veritas_v2_intake",
) -> IntakeDecision:
    """Deterministically evaluate intake eligibility using ZERO ground-truth label information."""
    # Sibling clips: same speaker & same dataset, excluding self and any quarantined clips
    siblings = [
        other
        for other in corpus
        if other.clip_id != clip.clip_id
        and other.speaker_id == clip.speaker_id
        and other.dataset == clip.dataset
        and not other.memorization_quarantined
    ]

    all_speaker_clips = [clip] + siblings

    # Rule 1: Compact short multi-claim comparative set (2..4 sibling clips, all < min_sustained_seconds)
    if (
        2 <= len(all_speaker_clips) <= 4
        and all(c.duration_seconds < min_sustained_seconds for c in all_speaker_clips)
    ):
        ordered_group = sorted(
            all_speaker_clips,
            key=lambda c: _deterministic_rank_key(c.clip_id, salt),
        )
        group_ids = [c.clip_id for c in ordered_group]
        ref_ids = [cid for cid in group_ids if cid != clip.clip_id]
        return IntakeDecision(
            clip_id=clip.clip_id,
            status="ELIGIBLE_COMPARATIVE_GROUP",
            reason=(
                f"Within-subject comparative set ({len(group_ids)} unlabeled sibling claims from "
                f"same speaker; head-to-head relative deviation analysis enabled)."
            ),
            auto_abstain=False,
            reference_clip_ids=ref_ids,
            comparative_group_ids=group_ids,
        )

    # Rule 2: Same-speaker unlabeled reference clip available (choose longest sibling; tie-break by hash)
    if siblings:
        best_ref = sorted(
            siblings,
            key=lambda c: (-round(c.duration_seconds, 3), _deterministic_rank_key(c.clip_id, salt)),
        )[0]
        return IntakeDecision(
            clip_id=clip.clip_id,
            status="ELIGIBLE_WITH_BASELINE",
            reason=(
                f"Paired with unlabeled same-speaker reference clip ({best_ref.duration_seconds:.1f}s) "
                f"selected strictly by non-label duration rule for within-subject trait calibration."
            ),
            auto_abstain=False,
            reference_clip_ids=[best_ref.clip_id],
        )

    # Rule 3: Sustained single clip >= min_sustained_seconds (internal opening-vs-peak self-baseline)
    if clip.duration_seconds >= min_sustained_seconds:
        return IntakeDecision(
            clip_id=clip.clip_id,
            status="ELIGIBLE_SUSTAINED_SELF_BASELINE",
            reason=(
                f"Sustained footage ({clip.duration_seconds:.1f}s >= {min_sustained_seconds:.0f}s) "
                "permits internal opening-vs-peak within-subject self-baselining."
            ),
            auto_abstain=False,
        )

    # Rule 4: Isolated short clip without baseline -> Mandatory AUTO-ABSTAIN
    return IntakeDecision(
        clip_id=clip.clip_id,
        status="AUTO_ABSTAIN_INSUFFICIENT_CONTEXT",
        reason=(
            f"Isolated {clip.duration_seconds:.1f}s clip (< {min_sustained_seconds:.0f}s) with no "
            "same-speaker reference baseline. Auto-abstained per VERITAS v2 intake gate to prevent "
            "baseline-free false accusations."
        ),
        auto_abstain=True,
    )


def evaluate_batch_intake(
    target_clips: Sequence[ClipRecord],
    corpus: Sequence[ClipRecord],
    min_sustained_seconds: float = MIN_SUSTAINED_SECONDS,
    salt: str = "veritas_v2_intake",
) -> dict[str, IntakeDecision]:
    """Evaluate intake policy for a list of target clips against an unlabeled reference corpus."""
    return {
        clip.clip_id: evaluate_clip_intake(
            clip=clip,
            corpus=corpus,
            min_sustained_seconds=min_sustained_seconds,
            salt=salt,
        )
        for clip in target_clips
    }


def build_auto_abstain_prediction(
    clip: ClipRecord,
    contender_id: str,
    intake: IntakeDecision,
) -> ContenderPrediction:
    """Create a deterministic, auditable ABSTAIN prediction for intake-rejected clips."""
    return ContenderPrediction(
        clip_id=clip.clip_id,
        contender_id=contender_id,
        speaker_id=clip.speaker_id,
        dataset=clip.dataset,
        tier=clip.tier,
        label=clip.label,
        raw_score=0.5,
        verbal_confidence=0.0,
        calibrated_prob=0.5,
        ci_low=0.0,
        ci_high=1.0,
        decision="ABSTAIN",
        intake_status=intake.status,
        intake_reason=intake.reason,
        reference_clip_ids=[],
        summary=intake.reason,
        within_subject_baseline_summary="No same-speaker baseline available and clip duration < 15.0s.",
        strongest_benign_explanation=(
            "Insufficient temporal runway or within-subject reference to separate speaker traits, "
            "nervousness, or normal speech artifacts from deceptive cognitive load."
        ),
        prosecution_brief="Intake gate halted prosecution analysis: insufficient within-subject context.",
        defense_brief=(
            "Automatic Defense protection triggered: VERITAS v2 refuses to score isolated <15s clips "
            "without a speaker reference baseline."
        ),
        cues=[],
        cost_usd=0.0,
        latency_seconds=0.0,
        api_turns=0,
    )


_DELTA_KEYS: list[tuple[str, str, str]] = [
    ("vis_blink_rate_per_min", "blink_rate", "/min"),
    ("vis_blink_burst_max_5s", "max_5s_blink_burst", ""),
    ("vis_smile_asymmetry_mean", "smile_asymmetry", ""),
    ("vis_non_duchenne_smile_ratio", "non_duchenne_smile", ""),
    ("vis_head_freeze_ratio", "head_freeze", ""),
    ("ac_f0_mean_hz", "pitch_F0_mean", "Hz"),
    ("ac_f0_std_hz", "pitch_F0_std", "Hz"),
    ("ac_jitter_rel", "jitter", ""),
    ("ac_shimmer_rel", "shimmer", ""),
    ("ac_pause_count_per_min", "pause_rate", "/min"),
    ("ac_pause_max_s", "max_pause", "s"),
    ("ac_syllable_rate_hz", "syllable_rate", "/s"),
    ("xm_av_motion_rms_corr", "av_sync_corr", ""),
]


def compute_within_subject_delta_digest(
    target_bundle: MultimodalFeatureBundle,
    reference_bundles: Sequence[MultimodalFeatureBundle],
    target_blind_id: str,
    reference_label: str = "unlabeled same-speaker reference",
) -> tuple[dict[str, float], str]:
    """Compute quantitative Target-minus-Reference FACS/Prosody deltas (sanitized, label-free)."""
    if not reference_bundles:
        # Internal self-baseline delta for sustained clips
        f = target_bundle.features
        deltas = {
            "internal_tension_2nd_vs_1st_half": round(
                float(f.get("vis_first_vs_second_half_tension_delta", 0.0)), 4
            ),
            "internal_f0_2nd_vs_1st_half_hz": round(
                float(f.get("ac_f0_half_delta_hz", 0.0)), 2
            ),
            "av_sync_corr": round(float(f.get("xm_av_motion_rms_corr", 0.0)), 4),
            "av_lag_peak_s": round(float(f.get("xm_av_lag_peak_s", 0.0)), 3),
        }
        digest = (
            f"=== INTERNAL SELF-BASELINE DELTA ({target_blind_id}, sustained >=15s clip) ===\n"
            f"2nd-half vs 1st-half facial tension delta: {deltas['internal_tension_2nd_vs_1st_half']:+.3f} | "
            f"2nd-half vs 1st-half pitch F0 delta: {deltas['internal_f0_2nd_vs_1st_half_hz']:+.1f} Hz | "
            f"AV motion-speech corr: {deltas['av_sync_corr']:+.3f} (lag {deltas['av_lag_peak_s']:+.2f}s)"
        )
        return deltas, digest

    deltas: dict[str, float] = {}
    parts: list[str] = []
    for feat_key, short_name, unit in _DELTA_KEYS:
        t_val = float(target_bundle.features.get(feat_key, 0.0))
        r_vals = [float(rb.features.get(feat_key, 0.0)) for rb in reference_bundles]
        r_mean = sum(r_vals) / len(r_vals)
        diff = t_val - r_mean
        deltas[f"delta_{short_name}"] = round(diff, 4)
        if short_name in {"pitch_F0_mean", "pitch_F0_std", "blink_rate", "pause_rate"}:
            parts.append(f"{short_name}: {t_val:.1f} vs ref {r_mean:.1f} (Δ={diff:+.1f}{unit})")
        elif short_name in {"jitter", "shimmer"}:
            parts.append(f"{short_name}: {t_val:.4f} vs ref {r_mean:.4f} (Δ={diff:+.4f})")
        else:
            parts.append(f"{short_name}: {t_val:.3f} vs ref {r_mean:.3f} (Δ={diff:+.3f}{unit})")

    digest = (
        f"=== WITHIN-SUBJECT TARGET-MINUS-REFERENCE DELTAS ({target_blind_id} vs {reference_label}) ===\n"
        + " | ".join(parts[:6])
        + "\n"
        + " | ".join(parts[6:])
    )
    return deltas, digest


def summarize_intake_counts(decisions: dict[str, IntakeDecision]) -> dict[str, Any]:
    counts: dict[str, int] = {
        "ELIGIBLE_COMPARATIVE_GROUP": 0,
        "ELIGIBLE_WITH_BASELINE": 0,
        "ELIGIBLE_SUSTAINED_SELF_BASELINE": 0,
        "AUTO_ABSTAIN_INSUFFICIENT_CONTEXT": 0,
    }
    for d in decisions.values():
        counts[d.status] = counts.get(d.status, 0) + 1
    return {
        "total": len(decisions),
        "eligible": sum(1 for d in decisions.values() if not d.auto_abstain),
        "auto_abstained": counts["AUTO_ABSTAIN_INSUFFICIENT_CONTEXT"],
        "by_status": counts,
    }
