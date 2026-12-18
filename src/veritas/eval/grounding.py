"""Deterministic Evidence Grounding Verifier.

Independently checks every cited audiovisual cue against raw video/audio media and
Astra's `video_read` trace so hallucinated timestamps, cutaway facial cues, silent
acoustic claims, and unread timestamps are automatically caught and rejected.
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from PIL import Image

from veritas.astra.client_video import extract_frames_ffmpeg, probe_video_metadata
from veritas.config import PROJECT_ROOT
from veritas.schemas import ContenderPrediction, GroundedCue


def _measure_audio_rms(video_path: Path, start_s: float, end_s: float) -> Optional[float]:
    dur = max(end_s - start_s, 0.05)
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-ss",
        f"{start_s:.4f}",
        "-t",
        f"{dur:.4f}",
        "-i",
        str(video_path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-f",
        "s16le",
        "pipe:1",
    ]
    proc = subprocess.run(cmd, capture_output=True, check=False)
    if proc.returncode != 0 or len(proc.stdout) < 32:
        return None
    samples = np.frombuffer(proc.stdout, dtype=np.int16).astype(np.float32) / 32768.0
    if samples.size == 0:
        return None
    return float(np.sqrt(np.mean(samples**2)))


def _detect_face_present_haar(img_path: Path) -> bool:
    """Fast deterministic face presence verifier using OpenCV Haar cascade (with graceful fallback)."""
    img = cv2.imread(str(img_path))
    if img is None:
        return False
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    # Check non-blank image variance first
    if float(np.std(gray)) < 5.0:
        return False
    cascade_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
    if not cascade_path.exists():
        return True
    clf = cv2.CascadeClassifier(str(cascade_path))
    faces = clf.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=3, minSize=(24, 24))
    if len(faces) > 0:
        return True
    # Also try profile face cascade for side angles
    profile_path = Path(cv2.data.haarcascades) / "haarcascade_profileface.xml"
    if profile_path.exists():
        pclf = cv2.CascadeClassifier(str(profile_path))
        pfaces = pclf.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=3, minSize=(24, 24))
        if len(pfaces) > 0:
            return True
    return False


def _trace_covers_interval(
    prediction: ContenderPrediction,
    start_s: float,
    end_s: float,
    need_modality: str,
) -> bool:
    """Verify Astra actually issued a video_read call overlapping [start_s, end_s] for the needed modality."""
    read_calls = [t for t in prediction.video_read_trace if t.call_type == "video_read_call" and t.diagnostic is None]
    if not read_calls:
        # Contender does not use video_read (e.g. transcript-only or local classical baseline)
        return True
    for t in read_calls:
        ts0 = 0.0 if t.start_seconds is None else t.start_seconds
        ts1 = float("inf") if t.end_seconds is None else t.end_seconds
        overlaps = ts0 <= end_s + 0.25 and ts1 >= start_s - 0.25
        if overlaps and (need_modality in t.modalities or not t.modalities):
            return True
    return False


def verify_prediction_grounding(
    prediction: ContenderPrediction,
    video_path: str | Path,
    artifact_dir: Optional[Path] = None,
    require_face_for_visual: bool = True,
) -> tuple[float, int]:
    """Audit every GroundedCue on `prediction` in place and return (verified_rate, n_audited)."""
    vpath = Path(video_path)
    if not prediction.cues:
        return 1.0, 0
    if not vpath.exists():
        for cue in prediction.cues:
            cue.verified = False
            cue.verification_note = "Source video missing on disk."
        return 0.0, len(prediction.cues)

    meta = probe_video_metadata(vpath)
    save_dir = (artifact_dir / prediction.contender_id / prediction.clip_id) if artifact_dir else None

    verified_count = 0
    for idx, cue in enumerate(prediction.cues):
        reasons: list[str] = []

        # 1. Timestamp bounds check
        if cue.start_s < 0.0 or cue.end_s > meta.duration_seconds + 0.15 or cue.end_s < cue.start_s:
            reasons.append(
                f"Timestamp [{cue.start_s:.2f}, {cue.end_s:.2f}] outside video duration [0, {meta.duration_seconds:.2f}]"
            )

        # 2. Check Astra video_read coverage if contender uses video_read
        if cue.channel in ("visual", "cross_modal"):
            if not _trace_covers_interval(prediction, cue.start_s, cue.end_s, "frames"):
                reasons.append("No video_read frames call covered this timestamp window.")
        if cue.channel in ("acoustic", "cross_modal") and meta.has_audio:
            if not _trace_covers_interval(prediction, cue.start_s, cue.end_s, "audio"):
                reasons.append("No video_read audio call covered this timestamp window.")

        # 3. Extract and inspect real midpoint frame for visual/cross_modal cues
        mid_s = min(max((cue.start_s + cue.end_s) / 2.0, 0.0), max(0.0, meta.duration_seconds - 0.05))
        if not reasons and cue.channel in ("visual", "cross_modal", "baseline_delta"):
            frames, saved = extract_frames_ffmpeg(
                video_path=vpath,
                meta=meta,
                start_seconds=max(0.0, mid_s - 0.05),
                end_seconds=min(meta.duration_seconds, mid_s + 0.15),
                fps=2.0,
                crop=cue.crop_box,
                size=None,
                max_frames=1,
                save_dir=save_dir,
                call_id=f"cue{idx:02d}",
            )
            if not frames:
                reasons.append("Could not decode frame at cue midpoint.")
            else:
                rel_saved = []
                for sp in saved:
                    try:
                        rel_saved.append(Path(sp).resolve().relative_to(PROJECT_ROOT.resolve()).as_posix())
                    except Exception:
                        rel_saved.append(sp)
                cue.frame_artifact_paths = rel_saved
                if saved and require_face_for_visual and cue.channel == "visual":
                    # Check non-blank image; also record face visibility (soft-check if tight eye/mouth crop)
                    im = Image.open(saved[0]).convert("L")
                    if float(np.std(np.asarray(im))) < 4.0:
                        reasons.append("Extracted frame at cue midpoint is blank/flat.")
                    elif cue.crop_box is None and not _detect_face_present_haar(Path(saved[0])):
                        # Only fail full-frame face-absence when cue explicitly claims facial/micro-expression
                        desc_l = f"{cue.cue_type} {cue.description}".lower()
                        if any(k in desc_l for k in ("face", "eye", "brow", "smile", "lip", "mouth", "micro-expression", "blink")):
                            reasons.append("Cited facial cue but no face detected in uncropped frame at midpoint.")

        # 4. Acoustic energy check for acoustic/cross_modal cues
        if not reasons and cue.channel in ("acoustic", "cross_modal") and meta.has_audio:
            rms = _measure_audio_rms(vpath, cue.start_s, max(cue.end_s, cue.start_s + 0.1))
            if rms is None:
                reasons.append("Failed to decode audio segment for acoustic cue.")
            elif rms < 0.0005 and "silence" not in cue.description.lower() and "pause" not in cue.description.lower():
                reasons.append(f"Cited vocal cue during near-zero audio energy (rms={rms:.5f}).")

        if reasons:
            cue.verified = False
            cue.verification_note = "; ".join(reasons)
        else:
            cue.verified = True
            cue.verification_note = "Verified against source video/audio."
            verified_count += 1

    rate = verified_count / len(prediction.cues)
    return round(rate, 5), len(prediction.cues)
