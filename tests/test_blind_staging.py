"""Tests proving blind staging strips all truth/lie filenames, clip_ids, and telemetry leaks."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

from veritas.astra.blind_staging import (
    cleanup_blind_root,
    parse_blinded_worker_results,
    stage_blinded_batch,
)
from veritas.schemas import ClipRecord


def _tiny_mp4(path: Path) -> Path:
    subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error",
            "-f", "lavfi", "-i", "color=c=gray:s=160x120:r=10:d=1.0",
            "-f", "lavfi", "-i", "sine=frequency=200:duration=1.0:sample_rate=16000",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac",
            str(path),
        ],
        check=True,
    )
    return path


def test_blind_staging_strips_all_label_hints(tmp_path: Path) -> None:
    vid = _tiny_mp4(tmp_path / "trial_lie_001.mp4")
    clip = ClipRecord(
        clip_id="rlt_trial_lie_001",
        dataset="real_life_trial",
        tier="tier_a_public",
        domain="courtroom_testimony",
        speaker_id="rlt_S02",
        label=1,
        video_path=str(vid),
        duration_seconds=1.0,
        transcript="I was nowhere near the building that night.",
    )
    try:
        stage_dir, mapping, items = stage_blinded_batch(
            [clip],
            batch_name="unit_test_blind",
            salt="test_salt_123",
            include_video=True,
            include_telemetry=False,
        )
        assert len(mapping) == 1
        bid = items[0]["blind_id"]
        assert "lie" not in bid.lower()
        assert "truth" not in bid.lower()
        assert (stage_dir / f"{bid}.mp4").exists()

        raw_manifest = (stage_dir / "batch_items.json").read_text(encoding="utf-8").lower()
        assert "trial_lie" not in raw_manifest
        assert '"label"' not in raw_manifest
        assert "rlt_s02" not in raw_manifest

        parsed = parse_blinded_worker_results(
            {
                "results": [
                    {
                        "blind_id": bid,
                        "binary_leaning": "DECEPTIVE",
                        "deception_signal_score": 0.72,
                        "verbal_confidence": 0.65,
                        "within_subject_baseline_summary": "steady baseline",
                        "strongest_benign_explanation": "stress",
                        "summary": "test",
                        "refused": False,
                        "cues": [],
                    }
                ]
            },
            blind_to_clip=mapping,
            contender_id="c1_agentic_astra",
            token_usage={"total": {"inputTokens": 10000, "cachedInputTokens": 4000, "outputTokens": 300}, "last": {"inputTokens": 5000}},
            duration_ms=4000.0,
        )
        assert len(parsed) == 1
        assert parsed[0].clip_id == "rlt_trial_lie_001"
        assert parsed[0].label == 1
        assert parsed[0].raw_score == 0.72
    finally:
        cleanup_blind_root()
