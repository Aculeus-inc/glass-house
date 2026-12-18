"""Unit & property tests for VERITAS v2 intake gate, zero-label-leakage reference selection,
within-subject comparative staging, and auto-abstain calibration preservation."""

from __future__ import annotations

import random
from pathlib import Path

from veritas.astra.blind_staging import (
    merge_v2_examiner_and_judge,
    stage_v2_comparative_batch,
    stage_v2_paired_batch,
)
from veritas.eval.calibration import calibrate_predictions_out_of_fold
from veritas.eval.intake import (
    build_auto_abstain_prediction,
    evaluate_batch_intake,
    evaluate_clip_intake,
)
from veritas.features.baseline_delta import MultimodalFeatureBundle
from veritas.schemas import ClipRecord, ContenderPrediction


def _make_corpus(tmp_path: Path) -> list[ClipRecord]:
    specs = [
        # Speaker A: 3 short sibling statements -> comparative group
        ("spkA_1", "post_cutoff_2026_bluff", "tier_b_post_cutoff", "spkA", 0, 3.2),
        ("spkA_2", "post_cutoff_2026_bluff", "tier_b_post_cutoff", "spkA", 1, 2.8),
        ("spkA_3", "post_cutoff_2026_bluff", "tier_b_post_cutoff", "spkA", 0, 3.9),
        # Speaker B: 2 courtroom clips (one 22s, one 9s) -> baseline paired
        ("spkB_1", "real_life_trial", "tier_a_public", "spkB", 1, 22.0),
        ("spkB_2", "real_life_trial", "tier_c_hard_negative", "spkB", 0, 9.0),
        # Speaker C: 1 sustained clip >=15s -> sustained self-baseline
        ("spkC_1", "real_life_trial", "tier_a_public", "spkC", 1, 18.5),
        # Speaker D: 1 isolated short clip <15s -> AUTO_ABSTAIN
        ("spkD_1", "real_life_trial", "tier_a_public", "spkD", 0, 6.4),
    ]
    out: list[ClipRecord] = []
    for cid, ds, tier, spk, lbl, dur in specs:
        p = tmp_path / f"{cid}.mp4"
        p.write_bytes(b"dummy-mp4")
        out.append(
            ClipRecord(
                clip_id=cid,
                dataset=ds,
                tier=tier,  # type: ignore[arg-type]
                domain="test_domain",
                speaker_id=spk,
                label=lbl,  # type: ignore[arg-type]
                video_path=str(p),
                duration_seconds=dur,
                source_date="2026-07-15",
            )
        )
    return out


def test_intake_policy_routes_all_four_regimes(tmp_path: Path) -> None:
    corpus = _make_corpus(tmp_path)
    decisions = evaluate_batch_intake(corpus, corpus, min_sustained_seconds=15.0)

    assert decisions["spkA_1"].status == "ELIGIBLE_COMPARATIVE_GROUP"
    assert len(decisions["spkA_1"].comparative_group_ids) == 3
    assert set(decisions["spkA_1"].reference_clip_ids) == {"spkA_2", "spkA_3"}

    assert decisions["spkB_1"].status == "ELIGIBLE_WITH_BASELINE"
    assert decisions["spkB_1"].reference_clip_ids == ["spkB_2"]
    assert decisions["spkB_2"].status == "ELIGIBLE_WITH_BASELINE"
    assert decisions["spkB_2"].reference_clip_ids == ["spkB_1"]

    assert decisions["spkC_1"].status == "ELIGIBLE_SUSTAINED_SELF_BASELINE"
    assert decisions["spkC_1"].auto_abstain is False

    assert decisions["spkD_1"].status == "AUTO_ABSTAIN_INSUFFICIENT_CONTEXT"
    assert decisions["spkD_1"].auto_abstain is True


def test_zero_label_leakage_property_50_random_label_permutations(tmp_path: Path) -> None:
    """Hard invariant: flipping or shuffling labels MUST NEVER alter intake or reference selection."""
    corpus = _make_corpus(tmp_path)
    baseline_decisions = evaluate_batch_intake(corpus, corpus, min_sustained_seconds=15.0, salt="prop_test")

    # 1. Complete label inversion (0 <-> 1)
    flipped = [c.model_copy(update={"label": 1 - c.label}) for c in corpus]
    flipped_decisions = evaluate_batch_intake(flipped, flipped, min_sustained_seconds=15.0, salt="prop_test")
    assert flipped_decisions == baseline_decisions

    # 2. 50 random label assignments
    rng = random.Random(2026)
    for _ in range(50):
        randomized = [c.model_copy(update={"label": rng.randint(0, 1)}) for c in corpus]
        rand_decisions = evaluate_batch_intake(
            randomized, randomized, min_sustained_seconds=15.0, salt="prop_test"
        )
        assert rand_decisions == baseline_decisions


def test_v2_staging_and_merge_strip_labels_and_preserve_briefs(tmp_path: Path, monkeypatch) -> None:
    import veritas.astra.blind_staging as bs

    monkeypatch.setattr(bs, "BLIND_ROOT", tmp_path / "blind_root")
    monkeypatch.setattr(
        bs,
        "extract_or_load_multimodal_features",
        lambda clip: MultimodalFeatureBundle(
            clip_id=clip.clip_id,
            features={
                "vis_blink_rate_per_min": 12.0,
                "ac_f0_mean_hz": 165.0,
                "vis_first_vs_second_half_tension_delta": 0.05,
            },
            median_face_crop={"x": 10, "y": 10, "width": 100, "height": 100},
            visual_spikes=[],
            acoustic_spikes=[],
            telemetry_digest=f"TELEMETRY ({clip.clip_id}) blink_rate=12.0/min",
        ),
    )

    corpus = _make_corpus(tmp_path)
    corpus_by_id = {c.clip_id: c for c in corpus}
    intake_map = evaluate_batch_intake(corpus, corpus)

    # Paired batch (spkB + spkC)
    paired_clips = [corpus_by_id["spkB_1"], corpus_by_id["spkC_1"]]
    p_dir, p_map, p_items, p_deltas = stage_v2_paired_batch(
        paired_clips, intake_map, corpus_by_id, batch_name="p1", salt="s_test"
    )
    assert (p_dir / "batch_items.json").exists()
    text_dump = (p_dir / "batch_items.json").read_text(encoding="utf-8")
    assert "spkB_1" not in text_dump and "spkC_1" not in text_dump
    assert any("reference_video_file" in item for item in p_items)
    assert len(p_deltas) == 2

    # Comparative batch (spkA triplet)
    comp_clips = [corpus_by_id["spkA_1"], corpus_by_id["spkA_2"], corpus_by_id["spkA_3"]]
    c_dir, c_map, c_payload, c_deltas, g_map = stage_v2_comparative_batch(
        [comp_clips], batch_name="c1", salt="s_test"
    )
    assert len(c_payload["groups"]) == 1
    assert c_payload["groups"][0]["n_statements"] == 3
    assert len(g_map) == 3
    assert "spkA_" not in (c_dir / "batch_items.json").read_text(encoding="utf-8")

    # Merge Stage 1 Examiner + Stage 2 Judge
    ex_rows = {
        bid: {
            "blind_id": bid,
            "deception_signal_score": 0.72,
            "prosecution_brief": "Cross-modal pause before claim.",
            "defense_brief": "Normal breath pause.",
            "within_subject_baseline_summary": "Compared against sibling reference.",
            "strongest_benign_explanation": "Normal breath pause.",
            "cues": [
                {
                    "start_s": 1.0,
                    "end_s": 2.5,
                    "channel": "cross_modal",
                    "cue_type": "pause_tension",
                    "description": "Brief pause with brow tension.",
                    "direction": "deceptive_signal",
                    "strength": 0.6,
                    "baseline_comparison": "Longer than reference clip.",
                    "benign_alternative": "Examiner question shift.",
                }
            ],
        }
        for bid in p_map
    }
    jd_rows = {
        bid: {
            "blind_id": bid,
            "binary_leaning": "DECEPTIVE",
            "deception_signal_score": 0.68,
            "verbal_confidence": 0.62,
            "adjudication_summary": "Prosecution marginally outweighs defense.",
            "strongest_benign_explanation": "Normal courtroom breath pause.",
        }
        for bid in p_map
    }
    merged = merge_v2_examiner_and_judge(
        ex_rows, jd_rows, p_map, intake_map, contender_id="c4_veritas_v2_flagship"
    )
    assert len(merged) == 2
    assert all(m.prosecution_brief and m.defense_brief for m in merged)
    assert any(m.intake_status == "ELIGIBLE_WITH_BASELINE" and m.reference_clip_ids == ["spkB_2"] for m in merged)


def test_calibration_preserves_intake_auto_abstain(tmp_path: Path) -> None:
    corpus = _make_corpus(tmp_path)
    intake_d = evaluate_clip_intake(corpus[-1], corpus)
    abstain_pred = build_auto_abstain_prediction(corpus[-1], "c4_veritas_v2_flagship", intake_d)

    preds: list[ContenderPrediction] = [abstain_pred]
    for i in range(16):
        lbl = i % 2
        preds.append(
            ContenderPrediction(
                clip_id=f"c_{i}",
                contender_id="c4_veritas_v2_flagship",
                speaker_id=f"spk_{i}",
                dataset="real_life_trial",
                tier="tier_a_public",
                label=lbl,  # type: ignore[arg-type]
                raw_score=0.78 if lbl == 1 else 0.22,
                intake_status="ELIGIBLE_SUSTAINED_SELF_BASELINE",
            )
        )

    out = calibrate_predictions_out_of_fold(preds, alpha=0.20, abstain_margin=0.08, n_folds=4)
    ab_out = next(p for p in out if p.clip_id == "spkD_1")
    assert ab_out.decision == "ABSTAIN"
    assert ab_out.calibrated_prob == 0.5
    assert ab_out.ci_low == 0.0 and ab_out.ci_high == 1.0
    active_out = [p for p in out if p.clip_id != "spkD_1"]
    assert all(p.calibrated_prob is not None for p in active_out)
    assert sum(p.calibrated_prob > 0.5 for p in active_out if p.label == 1) >= 6


def test_oof_calibration_stratified_group_prevents_base_rate_inversion() -> None:
    """Large single-label speakers must not invert pooled OOF AUROC via unbalanced fold intercepts."""
    import numpy as np
    from sklearn.metrics import roc_auc_score

    preds: list[ContenderPrediction] = []
    # Create 25 speakers (10 clips each = 250 clips -> triggers 2-param Platt) with alternating single-label speakers
    for spk_idx in range(25):
        lbl = 1 if spk_idx < 12 else 0
        for clip_j in range(10):
            base = 0.62 if lbl == 1 else 0.38
            jitter = ((spk_idx * 7 + clip_j * 3) % 11 - 5) * 0.015
            preds.append(
                ContenderPrediction(
                    clip_id=f"s{spk_idx:02d}_c{clip_j}",
                    contender_id="c4_veritas_v2_flagship",
                    speaker_id=f"spk_{spk_idx:02d}",
                    dataset="post_cutoff_2026_bluff",
                    tier="tier_b_post_cutoff",
                    label=lbl,  # type: ignore[arg-type]
                    raw_score=round(min(0.95, max(0.05, base + jitter)), 4),
                    intake_status="ELIGIBLE_WITH_BASELINE",
                )
            )
    out = calibrate_predictions_out_of_fold(preds, alpha=0.20, abstain_margin=0.08, n_folds=5)
    y = np.array([p.label for p in out])
    raw = np.array([p.raw_score for p in out])
    cal = np.array([float(p.calibrated_prob) for p in out])
    assert roc_auc_score(y, cal) >= roc_auc_score(y, raw) - 0.03
