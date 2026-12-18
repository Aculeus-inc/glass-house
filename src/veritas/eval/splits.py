"""Speaker-disjoint (LOSO / GroupKFold), cross-dataset, and contamination split validators."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

from veritas.config import ASTRA_KNOWLEDGE_CUTOFF
from veritas.schemas import ClipRecord


class LeakageError(ValueError):
    """Raised whenever speaker, clip, or pre-cutoff contamination leakage is detected."""


@dataclass(frozen=True)
class FoldSplit:
    fold_name: str
    train_ids: list[str]
    test_ids: list[str]
    train_speakers: frozenset[str]
    test_speakers: frozenset[str]


def validate_manifest_integrity(clips: list[ClipRecord]) -> list[str]:
    """Validate manifest invariants and return non-fatal warnings; raise LeakageError on hard violations."""
    if not clips:
        raise LeakageError("Manifest is empty.")

    seen_ids: set[str] = set()
    warnings: list[str] = []

    for c in clips:
        if c.clip_id in seen_ids:
            raise LeakageError(f"Duplicate clip_id detected: {c.clip_id}")
        seen_ids.add(c.clip_id)

        if not c.speaker_id.strip():
            raise LeakageError(f"Missing speaker_id on clip {c.clip_id}")

        # Tier B zero-contamination date invariant: strictly after 2026-05-18
        if c.tier == "tier_b_post_cutoff":
            if not c.source_date:
                raise LeakageError(
                    f"Tier B zero-contamination clip {c.clip_id} missing source_date (must be > {ASTRA_KNOWLEDGE_CUTOFF})."
                )
            if c.source_date <= ASTRA_KNOWLEDGE_CUTOFF:
                raise LeakageError(
                    f"Contamination violation: Tier B clip {c.clip_id} has source_date={c.source_date} "
                    f"<= Astra cutoff {ASTRA_KNOWLEDGE_CUTOFF}."
                )

        # Tier C hard-negative controls MUST be truthful (label == 0)
        if c.tier == "tier_c_hard_negative" and c.label != 0:
            raise LeakageError(
                f"Tier C hard-negative control {c.clip_id} must have label=0 (truthful), got {c.label}."
            )

        if c.baseline_window and c.target_window:
            b0, b1 = c.baseline_window
            t0, t1 = c.target_window
            if b1 > t0 and t1 > b0:
                warnings.append(f"Clip {c.clip_id} has overlapping baseline_window and target_window.")

    return warnings


def validate_fold_disjoint(
    train_clips: list[ClipRecord],
    test_clips: list[ClipRecord],
    fold_name: str = "fold",
) -> None:
    """Hard-fail if ANY clip_id or speaker_id overlaps between train/calibration and test."""
    train_ids = {c.clip_id for c in train_clips}
    test_ids = {c.clip_id for c in test_clips}
    clip_overlap = train_ids & test_ids
    if clip_overlap:
        raise LeakageError(f"[{fold_name}] Clip leakage detected: {sorted(clip_overlap)[:5]}")

    train_speakers = {c.speaker_id for c in train_clips}
    test_speakers = {c.speaker_id for c in test_clips}
    speaker_overlap = train_speakers & test_speakers
    if speaker_overlap:
        raise LeakageError(
            f"[{fold_name}] Speaker leakage detected ({len(speaker_overlap)} speakers): "
            f"{sorted(speaker_overlap)[:5]}"
        )


def build_speaker_disjoint_folds(
    clips: list[ClipRecord],
    n_splits: int = 5,
    exclude_quarantined: bool = False,
) -> list[FoldSplit]:
    """Generate deterministic speaker-disjoint GroupKFold (or LOSO when unique speakers <= n_splits)."""
    validate_manifest_integrity(clips)
    pool = [c for c in clips if not (exclude_quarantined and c.memorization_quarantined)]
    if not pool:
        raise LeakageError("No clips remain after filtering.")

    by_speaker: dict[str, list[ClipRecord]] = defaultdict(list)
    for c in pool:
        by_speaker[c.speaker_id].append(c)

    # Sort speakers deterministically by (count desc, speaker_id asc) and greedily balance folds
    speakers_sorted = sorted(by_speaker.keys(), key=lambda s: (-len(by_speaker[s]), s))
    k = min(n_splits, len(speakers_sorted))
    if k < 2:
        raise LeakageError(f"Need at least 2 distinct speakers for speaker-disjoint splits, got {len(speakers_sorted)}.")

    buckets: list[list[str]] = [[] for _ in range(k)]
    bucket_sizes = [0] * k
    bucket_pos = [0] * k

    for spk in speakers_sorted:
        spk_clips = by_speaker[spk]
        spk_pos = sum(c.label for c in spk_clips)
        # Pick smallest bucket, breaking ties to balance positive labels
        best_idx = min(
            range(k),
            key=lambda i: (bucket_sizes[i], bucket_pos[i] if spk_pos > 0 else -bucket_pos[i], i),
        )
        buckets[best_idx].append(spk)
        bucket_sizes[best_idx] += len(spk_clips)
        bucket_pos[best_idx] += spk_pos

    folds: list[FoldSplit] = []
    for idx in range(k):
        test_spk = frozenset(buckets[idx])
        train_spk = frozenset(s for j, b in enumerate(buckets) if j != idx for s in b)
        train_clips = [c for c in pool if c.speaker_id in train_spk]
        test_clips = [c for c in pool if c.speaker_id in test_spk]
        fold_name = f"speaker_fold_{idx}"
        validate_fold_disjoint(train_clips, test_clips, fold_name=fold_name)
        folds.append(
            FoldSplit(
                fold_name=fold_name,
                train_ids=[c.clip_id for c in train_clips],
                test_ids=[c.clip_id for c in test_clips],
                train_speakers=train_spk,
                test_speakers=test_spk,
            )
        )
    return folds


def build_cross_dataset_folds(clips: list[ClipRecord]) -> list[FoldSplit]:
    """Leave-One-Dataset-Out splits, strictly enforcing speaker-disjointness across datasets too."""
    validate_manifest_integrity(clips)
    datasets = sorted({c.dataset for c in clips})
    if len(datasets) < 2:
        return []

    folds: list[FoldSplit] = []
    for ds in datasets:
        test_clips = [c for c in clips if c.dataset == ds]
        test_speakers = frozenset(c.speaker_id for c in test_clips)
        # Also exclude any speaker from training who happens to appear in the held-out dataset
        train_clips = [c for c in clips if c.dataset != ds and c.speaker_id not in test_speakers]
        if not train_clips or not test_clips:
            continue
        fold_name = f"lodo_{ds}"
        validate_fold_disjoint(train_clips, test_clips, fold_name=fold_name)
        folds.append(
            FoldSplit(
                fold_name=fold_name,
                train_ids=[c.clip_id for c in train_clips],
                test_ids=[c.clip_id for c in test_clips],
                train_speakers=frozenset(c.speaker_id for c in train_clips),
                test_speakers=test_speakers,
            )
        )
    return folds
