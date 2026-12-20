"""Offline local speech-to-text via faster-whisper (CTranslate2 INT8 on CPU).

Used by the local Glass House workbench so ChatGPT Plus/Pro OAuth sessions (which do not accept
raw audio uploads under OpenAI's preview limitations) still receive verbatim timestamped spoken
transcripts alongside video stills and local prosodic/facial telemetry.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import subprocess
import tempfile
import wave
from pathlib import Path
from threading import Lock

import numpy as np

_MODEL_LOCK = Lock()
_MODEL = None
_DEFAULT_MODEL = os.getenv("GLASS_HOUSE_WHISPER_MODEL", "base.en")
_MAX_AUDIO_SECONDS = 300


def _get_model():
    global _MODEL
    if _MODEL is not None:
        return _MODEL
    with _MODEL_LOCK:
        if _MODEL is not None:
            return _MODEL
        from faster_whisper import WhisperModel

        _MODEL = WhisperModel(_DEFAULT_MODEL, device="cpu", compute_type="int8")
        return _MODEL


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def _extract_wav_16k(video_path: Path, wav_path: Path) -> bool:
    proc = subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-y",
            "-v",
            "error",
            "-i",
            str(video_path),
            "-vn",
            "-t",
            str(_MAX_AUDIO_SECONDS),
            "-ac",
            "1",
            "-ar",
            "16000",
            "-f",
            "wav",
            str(wav_path),
        ],
        capture_output=True,
        timeout=60,
    )
    return proc.returncode == 0 and wav_path.is_file() and wav_path.stat().st_size > 1000


def _read_wav_f32(wav_path: Path) -> np.ndarray:
    with wave.open(str(wav_path), "rb") as wf:
        raw = wf.readframes(wf.getnframes())
    if not raw:
        return np.zeros(0, dtype=np.float32)
    return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0


def transcribe_video_local(
    video_path: Path,
    *,
    cache_dir: Path | None = None,
) -> tuple[str, list[dict]]:
    """Return (full_transcript, timestamped_segments) for a local video file.

    Returns ("", []) cleanly if faster-whisper is unavailable or the clip has no speech track.
    """
    path = Path(video_path)
    if not path.is_file():
        return "", []

    cache_file: Path | None = None
    if cache_dir is not None:
        try:
            digest = _file_sha256(path)[:24]
            cache_file = Path(cache_dir) / "transcripts" / f"{digest}_{_DEFAULT_MODEL}.json"
            if cache_file.is_file():
                cached = json.loads(cache_file.read_text(encoding="utf-8"))
                if isinstance(cached, dict) and isinstance(cached.get("transcript"), str):
                    segs = cached.get("segments") if isinstance(cached.get("segments"), list) else []
                    return cached["transcript"], segs
        except (OSError, ValueError):
            cache_file = None

    try:
        model = _get_model()
    except Exception:
        logging.getLogger(__name__).debug("faster-whisper unavailable; skipping local transcription", exc_info=True)
        return "", []

    try:
        with tempfile.TemporaryDirectory(prefix="gh_asr_") as tmp:
            wav_path = Path(tmp) / "audio.wav"
            if not _extract_wav_16k(path, wav_path):
                return "", []
            audio = _read_wav_f32(wav_path)
            if audio.size < 1600:
                return "", []
            raw_segments, _ = model.transcribe(
                audio,
                beam_size=1,
                vad_filter=True,
                condition_on_previous_text=False,
            )
            segments: list[dict] = []
            for seg in raw_segments:
                text = " ".join(str(seg.text or "").split()).strip()
                if not text:
                    continue
                start_s = round(max(0.0, float(seg.start)), 2)
                end_s = round(max(start_s, float(seg.end)), 2)
                segments.append({"start_s": start_s, "end_s": end_s, "text": text})
                if len(segments) >= 200:
                    break
            transcript = " ".join(s["text"] for s in segments).strip()
    except Exception:
        logging.getLogger(__name__).warning("Local transcription failed for %s", path.name, exc_info=True)
        return "", []

    if cache_file is not None:
        try:
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            cache_file.write_text(
                json.dumps({"transcript": transcript, "segments": segments}, ensure_ascii=False),
                encoding="utf-8",
            )
        except OSError:
            pass
    return transcript, segments
