"""Tests for deterministic Evidence Grounding Verifier (timestamps, audio silence, trace coverage)."""

from __future__ import annotations

import subprocess
from pathlib import Path

from veritas.eval.grounding import verify_prediction_grounding
from veritas.schemas import ContenderPrediction, GroundedCue, VideoReadTraceEntry


def _make_clip_with_silent_half(path: Path) -> Path:
    # First 2s loud 440Hz tone, last 2s silence
    cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-f", "lavfi", "-i", "testsrc2=size=320x240:rate=25:duration=4.0",
        "-f", "lavfi", "-i", "sine=frequency=440:duration=2.0:sample_rate=16000",
        "-f", "lavfi", "-i", "anullsrc=r=16000:cl=mono:d=2.0",
        "-filter_complex", "[1:a][2:a]concat=n=2:v=0:a=1[a]",
        "-map", "0:v", "-map", "[a]",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac",
        str(path),
    ]
    subprocess.run(cmd, check=True)
    return path


def test_grounding_rejects_hallucinated_timestamps_and_silent_vocal_cues(tmp_path: Path) -> None:
    vid = _make_clip_with_silent_half(tmp_path / "half_silent.mp4")
    pred = ContenderPrediction(
        clip_id="c1",
        contender_id="c1_agentic",
        speaker_id="spk1",
        dataset="test",
        tier="tier_b_post_cutoff",
        label=1,
        raw_score=0.7,
        video_read_trace=[
            VideoReadTraceEntry(
                call_id="r1",
                call_type="video_read_call",
                start_seconds=0.0,
                end_seconds=3.5,
                modalities=["frames", "audio"],
                fps=2.0,
                frames_returned=7,
            )
        ],
        cues=[
            # Valid acoustic cue during 0.5-1.5s tone
            GroundedCue(
                start_s=0.5,
                end_s=1.5,
                channel="acoustic",
                cue_type="pitch_shift",
                description="Audible vocal pitch increase",
                direction="deceptive_signal",
                strength=0.7,
                benign_alternative="emphasis",
            ),
            # Hallucinated vocal cue during dead silence (2.5-3.4s)
            GroundedCue(
                start_s=2.5,
                end_s=3.4,
                channel="acoustic",
                cue_type="vocal_tremor",
                description="Audible vocal tremor while answering",
                direction="deceptive_signal",
                strength=0.8,
                benign_alternative="nervousness",
            ),
            # Hallucinated out-of-bounds timestamp (10.0-11.0s on 4s clip)
            GroundedCue(
                start_s=10.0,
                end_s=11.0,
                channel="visual",
                cue_type="micro_smile",
                description="Duping delight smile",
                direction="deceptive_signal",
                strength=0.9,
                benign_alternative="nervous smile",
            ),
        ],
    )

    rate, n = verify_prediction_grounding(pred, vid, artifact_dir=tmp_path / "artifacts")
    assert n == 3
    assert pred.cues[0].verified is True
    assert pred.cues[1].verified is False
    assert "near-zero audio energy" in (pred.cues[1].verification_note or "")
    assert pred.cues[2].verified is False
    assert "outside video duration" in (pred.cues[2].verification_note or "")
    assert abs(rate - (1 / 3)) < 1e-4
