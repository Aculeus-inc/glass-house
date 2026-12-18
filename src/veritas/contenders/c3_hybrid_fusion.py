"""Contender C: Hybrid Neuro-Symbolic Fusion (Local 15-30fps Kinematics/100Hz Prosody + Astra Zoom + OOF Stacked Fusion)."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
from sklearn.linear_model import LogisticRegression

from veritas.astra.responses_runner import AstraResponsesRunner
from veritas.config import ARTIFACTS_DIR
from veritas.contenders.b1_classical import Baseline1ClassicalAV
from veritas.contenders.base import (
    VERITAS_ANALYSIS_SCHEMA,
    BaseContender,
    build_prediction_from_astra_result,
)
from veritas.eval.splits import build_speaker_disjoint_folds
from veritas.features.baseline_delta import extract_or_load_multimodal_features
from veritas.schemas import ClipRecord, ContenderPrediction


C3_INSTRUCTIONS = """You are Contender C (Hybrid Neuro-Symbolic Audiovisual Analyst) in the VERITAS deception-signal benchmark.
You are given deterministic local high-FPS MediaPipe 52-blendshape FACS telemetry and 100 Hz acoustic prosody ruptures
ALONGSIDE direct access to the source video via client-side `video_read`.

Your job is to combine high-frequency physical measurement with native audiovisual reasoning:
1. Do NOT blindly trust local spikes—micro-spikes often come from speech articulation, laughter, stress, or camera motion.
2. Use `video_read` with audio to hear the full context, then use `frames.crop` (guided by the telemetry's `median_face_crop` and top spike intervals) at 5-8 fps to visually & acoustically audit whether the flagged physical spikes coincide with genuine cross-modal incongruity, baseline rupture, or benign expression.
3. Explicitly articulate the within-subject baseline and steel-man the strongest benign explanation before scoring `deception_signal_score` (0.0-1.0).
Only cite timestamps you directly verified via `video_read`."""


class ContenderCHybridFusion(BaseContender):
    contender_id = "c3_hybrid_fusion"
    description = (
        "Contender C: Hybrid Neuro-Symbolic Fusion (Local 15-30fps FACS & 100Hz Prosody telemetry "
        "guiding GPT-6.3 Astra face-crop video_read zoom + speaker-disjoint stacked meta-fusion)"
    )

    def __init__(
        self,
        runner: AstraResponsesRunner,
        classical_baseline: Optional[Baseline1ClassicalAV] = None,
        reasoning_effort: str = "medium",
        max_turns: int = 6,
        trace_root: Optional[Path] = None,
    ) -> None:
        self.runner = runner
        self.classical = classical_baseline or Baseline1ClassicalAV()
        self.reasoning_effort = reasoning_effort
        self.max_turns = max_turns
        self.trace_root = trace_root or (ARTIFACTS_DIR / "traces" / self.contender_id)

    def predict_clip(self, clip: ClipRecord) -> ContenderPrediction:
        bundle = extract_or_load_multimodal_features(clip)
        prompt = (
            f"Analyze benchmark clip `{clip.clip_id}` (domain: {clip.domain}, duration: {clip.duration_seconds:.2f}s). "
            "Use the local kinematic/prosodic telemetry below to guide your targeted `video_read` face-crop zooms "
            "and synchronized audio inspection, audit every candidate spike against benign explanations, and return strict JSON."
        )
        res = self.runner.run_client_video(
            video_path=clip.video_path,
            video_id=clip.clip_id,
            instructions=C3_INSTRUCTIONS,
            prompt_text=prompt,
            extra_text_context=bundle.telemetry_digest,
            json_schema=VERITAS_ANALYSIS_SCHEMA,
            schema_name="c3_hybrid_fusion_eval",
            reasoning_effort=self.reasoning_effort,
            include_logprobs=True,
            max_turns=self.max_turns,
            trace_artifact_dir=self.trace_root / clip.clip_id,
        )
        pred = build_prediction_from_astra_result(clip, self.contender_id, res)
        # Attach face crop metadata from local tracker onto visual cues missing explicit boxes
        if bundle.median_face_crop:
            for cue in pred.cues:
                if cue.channel in ("visual", "cross_modal") and cue.crop_box is None:
                    cue.crop_box = bundle.median_face_crop
        return pred

    def predict_batch(
        self,
        clips: list[ClipRecord],
        classical_preds: Optional[list[ContenderPrediction]] = None,
    ) -> list[ContenderPrediction]:
        astra_preds = [self.predict_clip(c) for c in clips]
        b1_preds = classical_preds if classical_preds is not None else self.classical.predict_batch(clips)
        b1_by_id = {p.clip_id: p.raw_score for p in b1_preds}

        # Strictly speaker-disjoint out-of-fold meta-stacking of (Astra raw, Astra logit, Classical AV)
        valid_clips = [
            c for c, p in zip(clips, astra_preds) if not p.refused and p.error is None
        ]
        if len(valid_clips) < 8 or len({c.speaker_id for c in valid_clips}) < 3:
            # Simple conservative blend when too few speakers for meta-stacking
            for p in astra_preds:
                if not p.refused and p.error is None:
                    b1_s = b1_by_id.get(p.clip_id, 0.5)
                    a_s = 0.5 * p.raw_score + 0.5 * (p.logit_score if p.logit_score is not None else p.raw_score)
                    p.raw_score = round(0.7 * a_s + 0.3 * b1_s, 5)
            return astra_preds

        pred_map = {p.clip_id: p for p in astra_preds}
        folds = build_speaker_disjoint_folds(valid_clips, n_splits=5)

        def _meta_vec(cid: str) -> list[float]:
            p = pred_map[cid]
            return [
                p.raw_score,
                p.logit_score if p.logit_score is not None else p.raw_score,
                b1_by_id.get(cid, 0.5),
            ]

        for fold in folds:
            X_tr = np.array([_meta_vec(cid) for cid in fold.train_ids], dtype=float)
            y_tr = np.array([pred_map[cid].label for cid in fold.train_ids], dtype=int)
            X_te = np.array([_meta_vec(cid) for cid in fold.test_ids], dtype=float)
            if len(np.unique(y_tr)) < 2:
                continue
            meta = LogisticRegression(alpha=2.0, max_iter=500)
            meta.fit(X_tr, y_tr)
            probs = meta.predict_proba(X_te)[:, 1]
            for cid, pr in zip(fold.test_ids, probs):
                pred_map[cid].raw_score = round(float(np.clip(pr, 0.001, 0.999)), 5)

        return astra_preds
