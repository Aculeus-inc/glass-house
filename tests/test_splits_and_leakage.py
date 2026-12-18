"""Tests proving speaker-disjoint splits, Tier B cutoff guard, and Tier C label invariants."""

from __future__ import annotations

import pytest

from veritas.eval.splits import (
    LeakageError,
    build_cross_dataset_folds,
    build_speaker_disjoint_folds,
    validate_fold_disjoint,
    validate_manifest_integrity,
)
from veritas.schemas import ClipRecord


def _clip(
    cid: str,
    spk: str,
    label: int = 0,
    ds: str = "ds_a",
    tier: str = "tier_a_public",
    source_date: str = "2024-01-01",
) -> ClipRecord:
    return ClipRecord(
        clip_id=cid,
        dataset=ds,
        tier=tier,  # type: ignore[arg-type]
        domain="test",
        speaker_id=spk,
        label=label,  # type: ignore[arg-type]
        video_path="dummy.mp4",
        duration_seconds=10.0,
        source_date=source_date,
    )


def test_speaker_disjoint_folds_zero_overlap() -> None:
    clips = [_clip(f"c{i}", f"spk_{i % 6}", label=i % 2) for i in range(18)]
    folds = build_speaker_disjoint_folds(clips, n_splits=3)
    assert len(folds) == 3
    seen_test: set[str] = set()
    for f in folds:
        assert f.train_speakers.isdisjoint(f.test_speakers)
        assert set(f.train_ids).isdisjoint(set(f.test_ids))
        seen_test.update(f.test_ids)
    assert seen_test == {c.clip_id for c in clips}


def test_validate_fold_disjoint_raises_on_speaker_leak() -> None:
    train = [_clip("c1", "spk_shared", 0), _clip("c2", "spk_1", 1)]
    test = [_clip("c3", "spk_shared", 1)]
    with pytest.raises(LeakageError, match="Speaker leakage"):
        validate_fold_disjoint(train, test)


def test_tier_b_rejects_pre_cutoff_date() -> None:
    bad = [_clip("b1", "spk_1", 1, tier="tier_b_post_cutoff", source_date="2026-05-18")]
    with pytest.raises(LeakageError, match="Contamination violation"):
        validate_manifest_integrity(bad)

    good = [_clip("b2", "spk_1", 1, tier="tier_b_post_cutoff", source_date="2026-06-01")]
    validate_manifest_integrity(good)


def test_tier_c_hard_negative_must_be_truthful() -> None:
    bad = [_clip("h1", "spk_1", 1, tier="tier_c_hard_negative", source_date="2026-07-01")]
    with pytest.raises(LeakageError, match="must have label=0"):
        validate_manifest_integrity(bad)


def test_cross_dataset_folds_also_exclude_shared_speakers() -> None:
    clips = [
        _clip("a1", "spk_common", 0, ds="ds_a"),
        _clip("a2", "spk_a_only", 1, ds="ds_a"),
        _clip("b1", "spk_common", 1, ds="ds_b"),
        _clip("b2", "spk_b_only", 0, ds="ds_b"),
    ]
    folds = build_cross_dataset_folds(clips)
    assert len(folds) == 2
    for f in folds:
        assert f.train_speakers.isdisjoint(f.test_speakers)


def test_manifest_roundtrip_stores_portable_relative_paths(tmp_path) -> None:
    from veritas.config import PROJECT_ROOT
    from veritas.eval.datasets import load_manifest, save_manifest

    c = _clip("rel_1", "spk_1", 0)
    c.video_path = str((PROJECT_ROOT / "data" / "videos" / "sample.mp4").resolve())
    mf = tmp_path / "m.json"
    save_manifest([c], mf)
    raw_txt = mf.read_text(encoding="utf-8")
    assert "data/videos/sample.mp4" in raw_txt
    loaded = load_manifest(mf)
    assert loaded[0].video_path.endswith("sample.mp4")
