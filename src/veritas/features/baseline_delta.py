"""Combined audiovisual feature cache, cross-modal desynchronization, and Astra telemetry digest.

Computes cross-modal visual-vs-acoustic synchrony features, caches deterministic features
on disk by clip_id + file mtime, and formats compact micro-kinematic & prosodic telemetry
for Contender C (Hybrid Neuro-Symbolic Fusion).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np

from veritas.config import CACHE_DIR
from veritas.features.acoustic_prosody import AcousticProsodyResult, extract_acoustic_prosody
from veritas.features.visual_kinematics import VisualKinematicsResult, extract_visual_kinematics
from veritas.schemas import ClipRecord


@dataclass
class MultimodalFeatureBundle:
    clip_id: str
    features: dict[str, float]
    median_face_crop: Optional[dict[str, int]]
    visual_spikes: list[dict[str, Any]]
    acoustic_spikes: list[dict[str, Any]]
    telemetry_digest: str


def _compute_cross_modal_features(
    vis: VisualKinematicsResult,
    ac: AcousticProsodyResult,
) -> dict[str, float]:
    """Measure audiovisual synchrony / desynchronization between facial motion and speech energy."""
    if not ac.has_audio or len(vis.timestamps) < 5 or len(ac.frame_times) < 5:
        return {
            "xm_av_motion_rms_corr": 0.0,
            "xm_av_lag_peak_s": 0.0,
            "xm_speech_to_face_activity_ratio": 0.0,
        }

    # Resample both curves onto a common 5 Hz grid
    dur = min(vis.duration_seconds, ac.duration_seconds)
    if dur < 0.8:
        return {
            "xm_av_motion_rms_corr": 0.0,
            "xm_av_lag_peak_s": 0.0,
            "xm_speech_to_face_activity_ratio": 0.0,
        }
    grid = np.linspace(0.0, dur, max(8, int(dur * 5)))
    v_interp = np.interp(grid, np.asarray(vis.timestamps), np.asarray(vis.motion_energy_curve))
    a_interp = np.interp(grid, np.asarray(ac.frame_times), np.asarray(ac.rms_curve))

    v_std = float(np.std(v_interp))
    a_std = float(np.std(a_interp))
    if v_std < 1e-6 or a_std < 1e-6:
        corr0 = 0.0
        best_lag_s = 0.0
    else:
        vn = (v_interp - np.mean(v_interp)) / v_std
        an = (a_interp - np.mean(a_interp)) / a_std
        corr0 = float(np.mean(vn * an))
        # Cross-correlation across [-1.0s, +1.0s] (5 samples each side at 5Hz)
        max_shift = min(5, len(grid) // 3)
        best_c = -2.0
        best_shift = 0
        for sh in range(-max_shift, max_shift + 1):
            if sh == 0:
                c = corr0
            elif sh > 0:
                c = float(np.mean(vn[sh:] * an[:-sh]))
            else:
                c = float(np.mean(vn[:sh] * an[-sh:]))
            if c > best_c:
                best_c = c
                best_shift = sh
        best_lag_s = best_shift * 0.2

    speech_face_ratio = float(ac.summary_features.get("ac_voiced_ratio", 0.0)) / max(
        float(np.mean(v_interp)) + 0.1, 0.1
    )
    return {
        "xm_av_motion_rms_corr": round(corr0, 5),
        "xm_av_lag_peak_s": round(best_lag_s, 3),
        "xm_speech_to_face_activity_ratio": round(min(speech_face_ratio, 20.0), 4),
    }


def _format_telemetry_digest(
    clip: ClipRecord,
    vis: VisualKinematicsResult,
    ac: AcousticProsodyResult,
    xm: dict[str, float],
) -> str:
    """Build concise, structured micro-kinematic & prosodic telemetry for Contender C."""
    lines = [
        f"=== LOCAL 30/15FPS KINEMATIC & 100HZ PROSODIC SIDECAR TELEMETRY ({clip.clip_id}) ===",
        f"Duration: {vis.duration_seconds:.2f}s | Face visibility: {vis.face_detected_ratio:.0%} | Median face crop: {vis.median_face_crop}",
        (
            "Visual baseline summary: "
            f"blink_rate={vis.summary_features.get('vis_blink_rate_per_min', 0):.1f}/min "
            f"(max_5s_burst={vis.summary_features.get('vis_blink_burst_max_5s', 0):.0f}), "
            f"smile_asym={vis.summary_features.get('vis_smile_asymmetry_mean', 0):.3f}, "
            f"non_duchenne_smile={vis.summary_features.get('vis_non_duchenne_smile_ratio', 0):.3f}, "
            f"head_freeze={vis.summary_features.get('vis_head_freeze_ratio', 0):.0%}, "
            f"tension_2nd_vs_1st_half={vis.summary_features.get('vis_first_vs_second_half_tension_delta', 0):+.3f}"
        ),
        (
            "Acoustic prosody summary: "
            f"F0={ac.summary_features.get('ac_f0_mean_hz', 0):.0f}Hz "
            f"(std={ac.summary_features.get('ac_f0_std_hz', 0):.1f}Hz, "
            f"2nd_vs_1st_half={ac.summary_features.get('ac_f0_half_delta_hz', 0):+.1f}Hz), "
            f"jitter={ac.summary_features.get('ac_jitter_rel', 0):.4f}, "
            f"shimmer={ac.summary_features.get('ac_shimmer_rel', 0):.4f}, "
            f"pauses={ac.summary_features.get('ac_pause_count_per_min', 0):.1f}/min "
            f"(max={ac.summary_features.get('ac_pause_max_s', 0):.2f}s), "
            f"syllable_rate={ac.summary_features.get('ac_syllable_rate_hz', 0):.2f}/s"
        ),
        (
            "Cross-modal sync: "
            f"face_motion_vs_speech_rms_corr={xm['xm_av_motion_rms_corr']:+.3f}, "
            f"peak_lag={xm['xm_av_lag_peak_s']:+.2f}s"
        ),
    ]
    if vis.spikes:
        lines.append("Top high-frequency facial-kinematic spikes (recommended frames.crop high-FPS zoom targets):")
        for sp in vis.spikes[:4]:
            lines.append(
                f"  - [{sp.start_s:.2f}s - {sp.end_s:.2f}s] {sp.channel} (z={sp.peak_z:.2f}, val={sp.peak_value:.3f}, crop={sp.face_crop})"
            )
    if ac.spikes:
        lines.append("Top millisecond prosodic ruptures (verify against native audio):")
        for sp in ac.spikes[:3]:
            lines.append(f"  - [{sp.start_s:.2f}s - {sp.end_s:.2f}s] {sp.channel} (z={sp.peak_z:.2f}): {sp.detail}")
    return "\n".join(lines)


def extract_or_load_multimodal_features(
    clip: ClipRecord,
    cache_dir: Path = CACHE_DIR / "features",
    target_fps: float = 15.0,
) -> MultimodalFeatureBundle:
    """Extract (or load cached) full visual + acoustic + cross-modal feature bundle for a clip."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    vpath = Path(clip.video_path)
    cache_file = cache_dir / f"{clip.clip_id}.json"

    if cache_file.exists():
        cached = json.loads(cache_file.read_text(encoding="utf-8"))
        if cached.get("video_mtime") == vpath.stat().st_mtime:
            return MultimodalFeatureBundle(
                clip_id=clip.clip_id,
                features=cached["features"],
                median_face_crop=cached.get("median_face_crop"),
                visual_spikes=cached.get("visual_spikes", []),
                acoustic_spikes=cached.get("acoustic_spikes", []),
                telemetry_digest=cached.get("telemetry_digest", ""),
            )

    vis = extract_visual_kinematics(vpath, target_fps=target_fps)
    ac = extract_acoustic_prosody(vpath)
    xm = _compute_cross_modal_features(vis, ac)

    combined: dict[str, float] = {}
    combined.update(vis.summary_features)
    combined.update(ac.summary_features)
    combined.update(xm)

    # Also add lightweight transcript structural features (word count, hedge rate) ONLY if transcript exists
    # Note: kept strictly separate in Baseline 1 (classical audiovisual only does NOT use text unless requested)
    vis_spikes = [
        {
            "start_s": s.start_s,
            "end_s": s.end_s,
            "channel": s.channel,
            "peak_z": s.peak_z,
            "peak_value": s.peak_value,
            "face_crop": s.face_crop,
        }
        for s in vis.spikes
    ]
    ac_spikes = [
        {
            "start_s": s.start_s,
            "end_s": s.end_s,
            "channel": s.channel,
            "peak_z": s.peak_z,
            "detail": s.detail,
        }
        for s in ac.spikes
    ]
    digest = _format_telemetry_digest(clip, vis, ac, xm)

    cache_file.write_text(
        json.dumps(
            {
                "clip_id": clip.clip_id,
                "video_mtime": vpath.stat().st_mtime,
                "features": combined,
                "median_face_crop": vis.median_face_crop,
                "visual_spikes": vis_spikes,
                "acoustic_spikes": ac_spikes,
                "telemetry_digest": digest,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return MultimodalFeatureBundle(
        clip_id=clip.clip_id,
        features=combined,
        median_face_crop=vis.median_face_crop,
        visual_spikes=vis_spikes,
        acoustic_spikes=ac_spikes,
        telemetry_digest=digest,
    )
