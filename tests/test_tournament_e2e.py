"""End-to-end tournament pipeline test (offline local mode) verifying calibration, grounding, and leaderboard outputs."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

from veritas.eval.tournament import run_tournament
from veritas.schemas import ClipRecord


def _synth_clip(path: Path, freq: int) -> Path:
    cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-f", "lavfi", "-i", "testsrc2=size=240x180:rate=15:duration=2.0",
        "-f", "lavfi", "-i", f"sine=frequency={freq}:duration=2.0:sample_rate=16000",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac",
        str(path),
    ]
    subprocess.run(cmd, check=True)
    return path


def test_local_tournament_end_to_end(tmp_path: Path, monkeypatch) -> None:
    # Isolate feature cache to tmp_path
    import veritas.features.baseline_delta as bd
    monkeypatch.setattr(bd, "CACHE_DIR", tmp_path / "cache")

    clips: list[ClipRecord] = []
    for i in range(6):
        lbl = i % 2
        vid = _synth_clip(tmp_path / f"c{i}.mp4", freq=280 if lbl == 1 else 140)
        clips.append(
            ClipRecord(
                clip_id=f"synth_{i}",
                dataset="synth_bluff",
                tier="tier_b_post_cutoff",
                domain="bluff",
                speaker_id=f"spk_{i}",
                label=lbl,  # type: ignore[arg-type]
                video_path=str(vid),
                duration_seconds=2.0,
                source_date="2026-08-01",
            )
        )

    rep_dir = tmp_path / "reports"
    lb = run_tournament(
        clips=clips,
        run_astra_contenders=False,
        target_fps=5.0,
        reports_dir=rep_dir,
    )
    assert (rep_dir / "leaderboard.json").exists()
    assert (rep_dir / "leaderboard.md").exists()
    assert (rep_dir / "predictions" / "b1_classical_av.json").exists()
    assert lb["n_clips"] == 6
    assert len(lb["contenders"]) == 1
    preds = json.loads((rep_dir / "predictions" / "b1_classical_av.json").read_text(encoding="utf-8"))
    assert all(p["calibrated_prob"] is not None for p in preds)
    assert all(p["decision"] in ("TRUTHFUL", "DECEPTIVE", "ABSTAIN") for p in preds)
