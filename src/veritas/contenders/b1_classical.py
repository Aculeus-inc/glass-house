"""Baseline 1: Classical SOTA Local Audiovisual Kinematics + Prosody (100% local, zero API spend).

Uses MediaPipe 1.4 52-blendshape digital FACS kinematics + 100 Hz acoustic prosody +
cross-modal AV synchrony features inside a strictly speaker-disjoint out-of-fold ensemble
(Standardized L2 Logistic Regression + Shallow Regularized LightGBM).
"""

from __future__ import annotations

import os
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from typing import Optional

import lightgbm as lgb
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from veritas.contenders.base import BaseContender
from veritas.eval.splits import build_cross_dataset_folds, build_speaker_disjoint_folds
from veritas.features.baseline_delta import (
    MultimodalFeatureBundle,
    extract_or_load_multimodal_features,
)
from veritas.schemas import ClipRecord, ContenderPrediction, GroundedCue


def _extract_worker(args: tuple[dict, float]) -> tuple[str, MultimodalFeatureBundle]:
    clip_dict, target_fps = args
    clip = ClipRecord.model_validate(clip_dict)
    return clip.clip_id, extract_or_load_multimodal_features(clip, target_fps=target_fps)


class Baseline1ClassicalAV(BaseContender):
    contender_id = "b1_classical_av"
    description = (
        "Baseline 1: Local 15-30fps MediaPipe 52-blendshape FACS kinematics + 100Hz acoustic prosody "
        "+ cross-modal sync (strictly speaker-disjoint OOF LogReg + LightGBM ensemble)"
    )

    def __init__(
        self,
        n_splits: int = 5,
        target_fps: float = 15.0,
        eval_mode: str = "speaker_disjoint",  # or "cross_dataset"
    ) -> None:
        self.n_splits = n_splits
        self.target_fps = target_fps
        self.eval_mode = eval_mode
        self.feature_bundles: dict[str, MultimodalFeatureBundle] = {}

    def _build_grounded_cues(
        self,
        clip: ClipRecord,
        bundle: MultimodalFeatureBundle,
        pred_prob: float,
    ) -> list[GroundedCue]:
        cues: list[GroundedCue] = []
        direction = "deceptive_signal" if pred_prob >= 0.55 else ("truthful_signal" if pred_prob <= 0.45 else "ambiguous")
        for sp in bundle.visual_spikes[:3]:
            cues.append(
                GroundedCue(
                    start_s=float(sp["start_s"]),
                    end_s=float(sp["end_s"]),
                    channel="visual",
                    cue_type=str(sp["channel"]),
                    description=(
                        f"Local MediaPipe FACS spike: {sp['channel']} peaked at z={sp['peak_z']:.2f} "
                        f"(value={sp['peak_value']:.3f})."
                    ),
                    direction=direction,
                    strength=round(min(1.0, float(sp["peak_z"]) / 5.0), 3),
                    baseline_comparison=f"z={sp['peak_z']:+.2f} vs clip self-baseline mean",
                    benign_alternative="Natural facial expressiveness, lighting change, or stress response.",
                    crop_box=sp.get("face_crop"),
                )
            )
        for sp in bundle.acoustic_spikes[:2]:
            cues.append(
                GroundedCue(
                    start_s=float(sp["start_s"]),
                    end_s=float(sp["end_s"]),
                    channel="acoustic",
                    cue_type=str(sp["channel"]),
                    description=f"Local 100Hz prosody rupture: {sp['detail']} (z={sp['peak_z']:.2f}).",
                    direction=direction,
                    strength=round(min(1.0, float(sp["peak_z"]) / 5.0), 3),
                    baseline_comparison=f"z={sp['peak_z']:+.2f} vs speaker clip vocal baseline",
                    benign_alternative="Normal emphasis, breath intake, or cognitive formulation pause.",
                )
            )
        return cues

    def predict_batch(self, clips: list[ClipRecord]) -> list[ContenderPrediction]:
        t0 = time.perf_counter()
        # Extract / load cached deterministic features in parallel across CPU cores
        bundles: dict[str, MultimodalFeatureBundle] = {}
        workers = min(4, max(1, (os.cpu_count() or 2) // 2))
        if len(clips) >= 8 and workers > 1:
            work_items = [(c.model_dump(), self.target_fps) for c in clips]
            with ProcessPoolExecutor(max_workers=workers) as pool:
                for cid, bundle in pool.map(_extract_worker, work_items):
                    bundles[cid] = bundle
        else:
            for c in clips:
                bundles[c.clip_id] = extract_or_load_multimodal_features(c, target_fps=self.target_fps)
        self.feature_bundles = bundles

        feat_names = sorted(next(iter(bundles.values())).features.keys())
        clip_idx = {c.clip_id: i for i, c in enumerate(clips)}
        X = np.array(
            [[bundles[c.clip_id].features.get(k, 0.0) for k in feat_names] for c in clips],
            dtype=float,
        )
        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
        y = np.array([c.label for c in clips], dtype=int)

        if self.eval_mode == "cross_dataset" and len({c.dataset for c in clips}) >= 2:
            folds = build_cross_dataset_folds(clips)
        else:
            folds = build_speaker_disjoint_folds(clips, n_splits=self.n_splits)

        oof_probs = np.full(len(clips), 0.5, dtype=float)
        for fold in folds:
            tr_i = [clip_idx[cid] for cid in fold.train_ids]
            te_i = [clip_idx[cid] for cid in fold.test_ids]
            if len(np.unique(y[tr_i])) < 2:
                oof_probs[te_i] = float(np.mean(y[tr_i]))
                continue

            lr = Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("clf", LogisticRegression(alpha=5.0, max_iter=1000, class_weight="balanced")),
                ]
            )
            lr.fit(X[tr_i], y[tr_i])
            p_lr = lr.predict_proba(X[te_i])[:, 1]

            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                gbm = lgb.LGBMClassifier(
                    n_estimators=60,
                    max_depth=3,
                    num_leaves=7,
                    learning_rate=0.05,
                    min_child_samples=max(4, min(10, len(tr_i) // 10)),
                    subsample=0.8,
                    colsample_bytree=0.7,
                    reg_alpha=1.0,
                    reg_lambda=2.0,
                    class_weight="balanced",
                    random_state=42,
                    verbose=-1,
                )
                gbm.fit(X[tr_i], y[tr_i])
                p_gbm = gbm.predict_proba(X[te_i])[:, 1]

            oof_probs[te_i] = 0.5 * p_lr + 0.5 * p_gbm

        elapsed = time.perf_counter() - t0
        per_clip_lat = elapsed / max(len(clips), 1)
        preds: list[ContenderPrediction] = []
        for i, clip in enumerate(clips):
            b = bundles[clip.clip_id]
            prob = float(np.clip(oof_probs[i], 0.001, 0.999))
            preds.append(
                ContenderPrediction(
                    clip_id=clip.clip_id,
                    contender_id=self.contender_id,
                    speaker_id=clip.speaker_id,
                    dataset=clip.dataset,
                    tier=clip.tier,
                    label=clip.label,
                    raw_score=round(prob, 5),
                    summary=(
                        f"Classical AV kinematic+prosody OOF score={prob:.3f} "
                        f"(face_vis={b.features.get('vis_face_detected_ratio', 0):.0%}, "
                        f"blink={b.features.get('vis_blink_rate_per_min', 0):.1f}/m, "
                        f"F0={b.features.get('ac_f0_mean_hz', 0):.0f}Hz, "
                        f"av_corr={b.features.get('xm_av_motion_rms_corr', 0):+.2f})."
                    ),
                    within_subject_baseline_summary=(
                        f"Within-clip tension delta={b.features.get('vis_first_vs_second_half_tension_delta', 0):+.3f}, "
                        f"F0 half-delta={b.features.get('ac_f0_half_delta_hz', 0):+.1f}Hz, "
                        f"head_freeze={b.features.get('vis_head_freeze_ratio', 0):.0%}."
                    ),
                    strongest_benign_explanation=(
                        "Classical facial/prosodic kinematics cannot distinguish high-stakes truthful stress, "
                        "accent variation, or expressive storytelling from deception without semantic verification."
                    ),
                    cues=self._build_grounded_cues(clip, b, prob),
                    latency_seconds=round(per_clip_lat, 3),
                    cost_usd=0.0,
                )
            )
        return preds
