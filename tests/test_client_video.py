"""Tests for client-side video_read execution, crop/resize, WAV slicing, and 64 MiB audio guard."""

from __future__ import annotations

import base64
import io
import subprocess
from pathlib import Path

from PIL import Image

from veritas.astra.client_video import ClientVideoSession, probe_video_metadata


def _make_test_video(path: Path) -> Path:
    cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-f", "lavfi", "-i", "testsrc2=size=640x360:rate=30:duration=3.0",
        "-f", "lavfi", "-i", "sine=frequency=440:duration=3.0:sample_rate=16000",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac",
        str(path),
    ]
    subprocess.run(cmd, check=True)
    return path


def test_metadata_and_cropped_read_and_audio_slice(tmp_path: Path) -> None:
    vid = _make_test_video(tmp_path / "sample.mp4")
    meta = probe_video_metadata(vid)
    assert meta.width == 640
    assert meta.height == 360
    assert 2.8 <= meta.duration_seconds <= 3.2
    assert meta.has_audio is True

    session = ClientVideoSession(
        video_id="sample",
        video_path=vid,
        trace_artifact_dir=tmp_path / "trace",
    )
    meta_out = session.handle_metadata_call("call_m1")
    assert meta_out["type"] == "video_metadata_call_output"
    assert meta_out["output"]["source_fps"] > 20

    read_out = session.handle_read_call(
        call_id="call_r1",
        start_seconds=0.5,
        end_seconds=2.5,
        modalities=["frames", "audio"],
        frames_opts={
            "fps": 2.0,
            "crop": {"x": 100, "y": 50, "width": 200, "height": 200},
            "size": {"width": 128, "height": 128},
        },
    )
    assert read_out["status"] == "completed"
    media = read_out["output"]
    assert isinstance(media, dict)
    frames = media["frames"]
    assert len(frames) >= 3
    # Strictly increasing timestamps inside [0.5, 2.5)
    ts = [f["timestamp_seconds"] for f in frames]
    assert ts == sorted(ts) and len(set(ts)) == len(ts)
    assert ts[0] >= 0.5 and ts[-1] < 2.5

    # Verify cropped + resized output dimensions
    b64_img = frames[0]["image_url"].split(",", 1)[1]
    im = Image.open(io.BytesIO(base64.b64decode(b64_img)))
    assert im.size == (128, 128)

    # Verify audio WAV returned & decoded bytes tracked
    assert "audio" in media
    assert media["audio"]["start_seconds"] == 0.5
    assert media["audio"]["audio_url"].startswith("data:audio/wav;base64,")
    assert session.cumulative_decoded_audio_bytes > 0


def test_audio_cap_guard_blocks_oversized_audio(tmp_path: Path) -> None:
    vid = _make_test_video(tmp_path / "sample.mp4")
    # Artificially tiny decoded audio cap (10 KB) to verify guard triggers cleanly
    session = ClientVideoSession(
        video_id="sample",
        video_path=vid,
        max_decoded_audio_bytes=10_000,
    )
    out = session.handle_read_call(
        call_id="call_audio_over",
        start_seconds=0.0,
        end_seconds=2.0,
        modalities=["audio"],
    )
    assert session.audio_cap_hit is True
    assert isinstance(out["output"], str)
    assert "Audio budget guard" in out["output"]
