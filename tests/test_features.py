"""Unit tests for deterministic 100 Hz acoustic prosody and cross-modal sync feature extractors."""

from __future__ import annotations

import subprocess
from pathlib import Path

from veritas.features.acoustic_prosody import extract_acoustic_prosody
from veritas.features.visual_kinematics import VisualKinematicsResult
from veritas.features.baseline_delta import _compute_cross_modal_features


def _make_pitched_av_clip(path: Path) -> Path:
    # 1.5s 150Hz voice-range tone -> 0.6s pause -> 1.5s 240Hz tone
    cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-f", "lavfi", "-i", "testsrc2=size=320x240:rate=25:duration=3.6",
        "-f", "lavfi", "-i", "sine=frequency=150:duration=1.5:sample_rate=16000",
        "-f", "lavfi", "-i", "anullsrc=r=16000:cl=mono:d=0.6",
        "-f", "lavfi", "-i", "sine=frequency=240:duration=1.5:sample_rate=16000",
        "-filter_complex", "[1:a][2:a][3:a]concat=n=3:v=0:a=1[a]",
        "-map", "0:v", "-map", "[a]",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac",
        str(path),
    ]
    subprocess.run(cmd, check=True)
    return path


def test_acoustic_prosody_detects_pitch_shift_and_pause(tmp_path: Path) -> None:
    vid = _make_pitched_av_clip(tmp_path / "pitch_pause.mp4")
    res = extract_acoustic_prosody(vid)
    assert res.has_audio is True
    assert 3.4 <= res.duration_seconds <= 3.8
    # Mean pitch should sit between 150Hz and 240Hz, with positive second-half jump
    assert 150.0 <= res.summary_features["ac_f0_mean_hz"] <= 240.0
    assert res.summary_features["ac_f0_half_delta_hz"] > 40.0
    # Mid-utterance 0.6s pause detected
    assert res.summary_features["ac_pause_max_s"] >= 0.45
    assert any(sp.channel == "hesitation_pause" for sp in res.spikes)

    # Cross-modal sync helper handles synthetic curves cleanly without NaN
    dummy_vis = VisualKinematicsResult(
        duration_seconds=res.duration_seconds,
        sampled_fps=5.0,
        total_frames=len(res.frame_times),
        face_detected_ratio=1.0,
        median_face_crop={"x": 50, "y": 40, "width": 120, "height": 120},
        timestamps=res.frame_times,
        motion_energy_curve=res.rms_curve,
        summary_features={},
    )
    xm = _compute_cross_modal_features(dummy_vis, res)
    assert xm["xm_av_motion_rms_corr"] > 0.95
