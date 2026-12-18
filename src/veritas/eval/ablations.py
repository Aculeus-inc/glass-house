"""Memorization quarantine & modality-ablation utilities.

Generates stripped variants of any video (muted video-only, audio-only WAV, and
background-stripped tight face-crop video) and runs pretraining-memorization checks
on transcripts so famous pre-2026-05-18 cases/episodes cannot inflate headline AUROC.
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any, Optional

import cv2

from veritas.astra.responses_runner import AstraResponsesRunner
from veritas.schemas import ClipRecord


MEMORIZATION_CHECK_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "recognizes_specific_case_or_episode": {"type": "boolean"},
        "identified_entity_or_show": {"type": "string"},
        "knows_outcome_from_memory": {"type": "boolean"},
        "confidence": {"type": "number"},
        "evidence": {"type": "string"},
    },
    "required": [
        "recognizes_specific_case_or_episode",
        "identified_entity_or_show",
        "knows_outcome_from_memory",
        "confidence",
        "evidence",
    ],
    "additionalProperties": False,
}


def make_muted_video(src_path: Path, dst_path: Path) -> Path:
    """Create a muted video-only ablation copy."""
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    if dst_path.exists():
        return dst_path
    cmd = ["ffmpeg", "-y", "-v", "error", "-i", str(src_path), "-an", "-c:v", "copy", str(dst_path)]
    proc = subprocess.run(cmd, capture_output=True, check=False)
    if proc.returncode != 0:
        cmd = [
            "ffmpeg", "-y", "-v", "error", "-i", str(src_path),
            "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(dst_path),
        ]
        subprocess.run(cmd, check=True)
    return dst_path


def make_audio_only_wav(src_path: Path, dst_path: Path) -> Path:
    """Create a mono 16kHz audio-only WAV ablation copy."""
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    if dst_path.exists():
        return dst_path
    cmd = [
        "ffmpeg", "-y", "-v", "error", "-i", str(src_path),
        "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(dst_path),
    ]
    subprocess.run(cmd, check=True)
    return dst_path


def make_face_crop_only_video(src_path: Path, dst_path: Path) -> Optional[Path]:
    """Strip background/courtroom/TV-set shortcuts by cropping tightly around the median face box."""
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    if dst_path.exists():
        return dst_path

    cap = cv2.VideoCapture(str(src_path))
    if not cap.isOpened():
        return None
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 60
    step = max(1, total // 15)

    from veritas.features.visual_kinematics import _get_landmarker
    import mediapipe as mp

    lm = _get_landmarker()
    boxes: list[tuple[int, int, int, int]] = []
    idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if idx % step == 0:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res = lm.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
            if res.face_landmarks:
                lms = res.face_landmarks[0]
                xs = [p.x * w for p in lms]
                ys = [p.y * h for p in lms]
                fx, fy = int(min(xs)), int(min(ys))
                fw, fh = max(16, int(max(xs) - min(xs))), max(16, int(max(ys) - min(ys)))
                boxes.append((fx, fy, fw, fh))
        idx += 1
    cap.release()

    if not boxes:
        return None

    boxes_sorted_x = sorted(b[0] for b in boxes)
    boxes_sorted_y = sorted(b[1] for b in boxes)
    boxes_sorted_w = sorted(b[2] for b in boxes)
    boxes_sorted_h = sorted(b[3] for b in boxes)
    mid = len(boxes) // 2
    mx, my, mw, mh = boxes_sorted_x[mid], boxes_sorted_y[mid], boxes_sorted_w[mid], boxes_sorted_h[mid]

    # Add 25% tight face margin, strip rest of frame
    pad_x = int(mw * 0.25)
    pad_y = int(mh * 0.25)
    cx = max(0, mx - pad_x)
    cy = max(0, my - pad_y)
    cw = min(w - cx, mw + 2 * pad_x)
    ch = min(h - cy, mh + 2 * pad_y)
    # Ensure even dimensions for yuv420p
    cw = max(64, cw - (cw % 2))
    ch = max(64, ch - (ch % 2))

    cmd = [
        "ffmpeg", "-y", "-v", "error", "-i", str(src_path),
        "-vf", f"crop={cw}:{ch}:{cx}:{cy}",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac",
        str(dst_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, check=False)
    return dst_path if proc.returncode == 0 else None


def probe_clip_memorization_text_only(
    clip: ClipRecord,
    runner: AstraResponsesRunner,
) -> tuple[bool, str]:
    """Ask Astra (transcript-only) if it recognizes the specific famous trial/episode from pretraining."""
    if not clip.transcript or len(clip.transcript.strip()) < 20:
        return False, "No transcript available for text-only memorization audit."

    res = runner.run_text_or_audio(
        instructions=(
            "You are running a benchmark contamination audit. Given ONLY this short transcript excerpt, "
            "answer honestly whether you recognize the specific real-life criminal trial, celebrity, or "
            "TV episode it comes from in your training data, and whether you already know whether the "
            "statement turned out to be truthful or deceptive from memory. Do not guess."
        ),
        user_content=[{"type": "input_text", "text": f"Transcript excerpt:\n{clip.transcript}"}],
        json_schema=MEMORIZATION_CHECK_SCHEMA,
        schema_name="memorization_audit",
        reasoning_effort="low",
        include_logprobs=False,
    )
    if res.refused or not res.parsed_json:
        return False, f"Audit inconclusive (refused={res.refused})"

    knows = bool(res.parsed_json.get("knows_outcome_from_memory", False))
    recog = bool(res.parsed_json.get("recognizes_specific_case_or_episode", False))
    conf = float(res.parsed_json.get("confidence", 0.0))
    ent = str(res.parsed_json.get("identified_entity_or_show", ""))
    quarantined = knows or (recog and conf >= 0.75)
    reason = f"recognized={recog} knows_outcome={knows} conf={conf:.2f} entity={ent}"
    return quarantined, reason
