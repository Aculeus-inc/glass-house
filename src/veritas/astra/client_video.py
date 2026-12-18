"""Client-side video_read execution handler for GPT-6.3 Astra.

Keeps raw video strictly local (ZDR-friendly), fulfills `video_metadata_call` and
`video_read_call` (exact source-pixel crop before resize, strictly increasing timestamps,
synchronized >=12.5ms WAV audio), saves audit crops, and enforces the 64 MiB decoded-audio
ceiling and inline payload limits.
"""

from __future__ import annotations

import base64
import io
import json
import math
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import av
from PIL import Image

from veritas.config import (
    MIN_AUDIO_SLICE_SECONDS,
    SAFE_DECODED_AUDIO_BYTES,
    SAFE_INLINE_PAYLOAD_BYTES,
)
from veritas.schemas import VideoReadTraceEntry


@dataclass(frozen=True)
class VideoMetadata:
    duration_seconds: float
    width: int
    height: int
    source_fps: float
    has_audio: bool


def probe_video_metadata(video_path: str | Path) -> VideoMetadata:
    """Inspect source video display metadata accurately using ffprobe with PyAV fallback."""
    path = Path(video_path)
    if not path.exists():
        raise FileNotFoundError(f"Video not found: {path}")

    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode == 0 and proc.stdout.strip():
        data = json.loads(proc.stdout)
        streams = data.get("streams", [])
        fmt = data.get("format", {})
        v_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
        if v_stream is None:
            raise ValueError(f"No video stream found in {path}")
        has_audio = any(s.get("codec_type") == "audio" for s in streams)

        width = int(v_stream["width"])
        height = int(v_stream["height"])
        # Handle display rotation side_data or tags
        rotation = 0
        for sd in v_stream.get("side_data_list", []):
            if "rotation" in sd:
                rotation = int(abs(float(sd["rotation"])))
        if rotation == 0 and "tags" in v_stream and "rotate" in v_stream["tags"]:
            rotation = int(abs(float(v_stream["tags"]["rotate"])))
        if rotation in (90, 270):
            width, height = height, width

        fps_str = v_stream.get("avg_frame_rate") or v_stream.get("r_frame_rate") or "30/1"
        if "/" in fps_str:
            num, den = fps_str.split("/", 1)
            source_fps = float(num) / float(den) if float(den) > 0 else 30.0
        else:
            source_fps = float(fps_str)
        if source_fps <= 0 or math.isnan(source_fps):
            source_fps = 30.0

        dur_raw = v_stream.get("duration") or fmt.get("duration")
        duration_seconds = float(dur_raw) if dur_raw is not None else 0.0
        if duration_seconds <= 0:
            # Fallback to PyAV decode count
            with av.open(str(path)) as container:
                if container.duration:
                    duration_seconds = float(container.duration) / av.time_base
        return VideoMetadata(
            duration_seconds=round(max(duration_seconds, 0.05), 4),
            width=width,
            height=height,
            source_fps=round(source_fps, 4),
            has_audio=has_audio,
        )

    # Pure PyAV fallback
    with av.open(str(path)) as container:
        if not container.streams.video:
            raise ValueError(f"No video stream in {path}")
        vs = container.streams.video[0]
        has_audio = len(container.streams.audio) > 0
        duration = float(container.duration) / av.time_base if container.duration else 1.0
        fps = float(vs.average_rate) if vs.average_rate else 30.0
        return VideoMetadata(
            duration_seconds=round(max(duration, 0.05), 4),
            width=vs.width,
            height=vs.height,
            source_fps=round(fps, 4),
            has_audio=has_audio,
        )


def extract_frames_ffmpeg(
    video_path: Path,
    meta: VideoMetadata,
    start_seconds: float,
    end_seconds: float,
    fps: float,
    crop: Optional[dict[str, int]] = None,
    size: Optional[dict[str, int]] = None,
    jpeg_quality: int = 85,
    max_frames: int = 64,
    save_dir: Optional[Path] = None,
    call_id: str = "read",
) -> tuple[list[dict[str, Any]], list[str]]:
    """Extract frames with exact source-pixel crop before resize and strictly increasing timestamps."""
    start = max(0.0, float(start_seconds))
    end = min(float(end_seconds), meta.duration_seconds)
    if end <= start:
        end = min(meta.duration_seconds, start + max(1.0 / max(fps, 1.0), 0.1))
    if start >= meta.duration_seconds:
        start = max(0.0, meta.duration_seconds - 0.1)
        end = meta.duration_seconds

    duration = max(end - start, 0.01)
    effective_fps = max(0.1, min(float(fps), meta.source_fps, 16.0))
    step = 1.0 / effective_fps

    # Compute target timestamps strictly inside [start, end)
    target_times: list[float] = []
    t = start
    eps = 1e-4
    while t < end - eps and len(target_times) < max_frames:
        target_times.append(round(t, 4))
        t += step
    if not target_times:
        target_times = [round(start, 4)]

    # Clamp crop to valid source display bounds
    crop_box: Optional[tuple[int, int, int, int]] = None
    if crop is not None:
        cx = max(0, min(int(crop.get("x", 0)), meta.width - 1))
        cy = max(0, min(int(crop.get("y", 0)), meta.height - 1))
        cw = max(1, min(int(crop.get("width", meta.width - cx)), meta.width - cx))
        ch = max(1, min(int(crop.get("height", meta.height - cy)), meta.height - cy))
        crop_box = (cx, cy, cx + cw, cy + ch)

    resize_dims: Optional[tuple[int, int]] = None
    if size is not None:
        rw = max(16, min(int(size.get("width", 768)), 2048))
        rh = max(16, min(int(size.get("height", 432)), 2048))
        resize_dims = (rw, rh)

    # Decode requested interval with PyAV (auto-oriented via filter or PIL)
    decoded: list[tuple[float, Image.Image]] = []
    with av.open(str(video_path)) as container:
        vstream = container.streams.video[0]
        try:
            vstream.codec_context.thread_type = "AUTO"
        except Exception:
            pass
        # Seek slightly before start for keyframe accuracy
        seek_ts = max(0, int((start - 0.5) * av.time_base))
        try:
            container.seek(seek_ts, any_frame=False, backward=True)
        except Exception:
            pass

        next_idx = 0
        last_img: Optional[Image.Image] = None
        last_ts: float = start
        for frame in container.decode(vstream):
            if frame.time is None:
                continue
            ft = float(frame.time)
            if ft > end + 0.25 and next_idx >= len(target_times):
                break
            if ft < start - 0.5:
                continue
            img = frame.to_image()
            # Handle display rotation if raw dimensions swapped vs probed display dimensions
            if (img.width, img.height) == (meta.height, meta.width) and meta.width != meta.height:
                img = img.rotate(-90, expand=True)
            last_img = img
            last_ts = ft
            while next_idx < len(target_times) and ft >= target_times[next_idx] - (0.5 / max(meta.source_fps, 1.0)):
                # Clamp emitted timestamp strictly into [start, end)
                ts_emit = target_times[next_idx]
                if decoded and ts_emit <= decoded[-1][0]:
                    ts_emit = round(decoded[-1][0] + 0.001, 4)
                if ts_emit < end:
                    decoded.append((ts_emit, img.copy()))
                next_idx += 1
            if next_idx >= len(target_times):
                break

        # Guarantee at least 1 frame if frames were requested
        if not decoded and last_img is not None:
            decoded.append((round(start, 4), last_img.copy()))

    # Final fallback via ffmpeg single frame if PyAV seek missed (rare VFR containers)
    if not decoded:
        cmd = [
            "ffmpeg",
            "-v",
            "error",
            "-ss",
            f"{start:.4f}",
            "-i",
            str(video_path),
            "-frames:v",
            "1",
            "-f",
            "image2pipe",
            "-vcodec",
            "mjpeg",
            "-",
        ]
        proc = subprocess.run(cmd, capture_output=True, check=False)
        if proc.returncode == 0 and proc.stdout:
            decoded.append((round(start, 4), Image.open(io.BytesIO(proc.stdout)).convert("RGB")))

    frames_out: list[dict[str, Any]] = []
    saved_paths: list[str] = []
    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)

    for idx, (ts_sec, pil_img) in enumerate(decoded):
        img = pil_img.convert("RGB")
        if crop_box is not None:
            img = img.crop(crop_box)
        if resize_dims is not None:
            img = img.resize(resize_dims, Image.Resampling.LANCZOS)

        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=jpeg_quality, optimize=True)
        raw_bytes = buf.getvalue()
        b64 = base64.b64encode(raw_bytes).decode("ascii")
        frames_out.append(
            {
                "timestamp_seconds": float(ts_sec),
                "image_url": f"data:image/jpeg;base64,{b64}",
            }
        )
        if save_dir is not None:
            out_file = save_dir / f"{call_id}_{idx:02d}_{ts_sec:.3f}s.jpg"
            out_file.write_bytes(raw_bytes)
            saved_paths.append(str(out_file))

    return frames_out, saved_paths


def extract_audio_wav_slice(
    video_path: Path,
    meta: VideoMetadata,
    start_seconds: float,
    end_seconds: float,
    sample_rate: int = 16_000,
) -> tuple[Optional[dict[str, Any]], int]:
    """Extract mono PCM16 WAV slice >= 12.5 ms and return (audio_dict, conservative_decoded_bytes)."""
    if not meta.has_audio:
        return None, 0

    start = max(0.0, float(start_seconds))
    end = min(float(end_seconds), meta.duration_seconds)
    duration = end - start
    if duration < MIN_AUDIO_SLICE_SECONDS:
        end = min(meta.duration_seconds, start + MIN_AUDIO_SLICE_SECONDS)
        duration = end - start
        if duration < 0.0125:
            start = max(0.0, meta.duration_seconds - 0.02)
            duration = meta.duration_seconds - start
    if duration < 0.0125:
        return None, 0

    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-ss",
        f"{start:.4f}",
        "-t",
        f"{duration:.4f}",
        "-i",
        str(video_path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(sample_rate),
        "-c:a",
        "pcm_s16le",
        "-f",
        "wav",
        "pipe:1",
    ]
    proc = subprocess.run(cmd, capture_output=True, check=False)
    if proc.returncode != 0 or len(proc.stdout) <= 44:
        return None, 0

    wav_bytes = proc.stdout
    # Conservative estimate accounting for potential 24 kHz mono PCM16 internal decode on OpenAI side
    conservative_decoded = max(len(wav_bytes), int(math.ceil(duration * 24_000 * 2)))
    b64 = base64.b64encode(wav_bytes).decode("ascii")
    return (
        {
            "start_seconds": round(start, 4),
            "audio_url": f"data:audio/wav;base64,{b64}",
        },
        conservative_decoded,
    )


@dataclass
class ClientVideoSession:
    """Stateful client-side executor for a single local video across Responses API turns."""

    video_id: str
    video_path: Path
    trace_artifact_dir: Optional[Path] = None
    max_decoded_audio_bytes: int = SAFE_DECODED_AUDIO_BYTES
    max_inline_payload_bytes: int = SAFE_INLINE_PAYLOAD_BYTES
    meta: VideoMetadata = field(init=False)
    cumulative_decoded_audio_bytes: int = 0
    cumulative_inline_bytes: int = 0
    audio_cap_hit: bool = False
    traces: list[VideoReadTraceEntry] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.video_path = Path(self.video_path)
        self.meta = probe_video_metadata(self.video_path)

    def handle_metadata_call(self, call_id: str) -> dict[str, Any]:
        self.traces.append(
            VideoReadTraceEntry(
                call_id=call_id,
                call_type="video_metadata_call",
            )
        )
        return {
            "type": "video_metadata_call_output",
            "execution": "client",
            "call_id": call_id,
            "output": {
                "duration_seconds": self.meta.duration_seconds,
                "width": self.meta.width,
                "height": self.meta.height,
                "source_fps": self.meta.source_fps,
                "has_audio": self.meta.has_audio,
            },
        }

    def handle_read_call(
        self,
        call_id: str,
        start_seconds: Optional[float],
        end_seconds: Optional[float],
        modalities: Optional[list[str]],
        frames_opts: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        req_modalities = list(modalities or ["frames"])
        s = 0.0 if start_seconds is None else max(0.0, float(start_seconds))
        e = self.meta.duration_seconds if end_seconds is None else min(float(end_seconds), self.meta.duration_seconds)
        if e <= s:
            e = min(self.meta.duration_seconds, s + 0.5)

        output_media: dict[str, Any] = {}
        saved_paths: list[str] = []
        audio_decoded_bytes = 0
        fps_used: Optional[float] = None
        crop_dict: Optional[dict[str, int]] = None
        size_dict: Optional[dict[str, int]] = None
        diagnostic: Optional[str] = None

        want_frames = "frames" in req_modalities
        want_audio = "audio" in req_modalities and self.meta.has_audio

        # Guard 64 MiB decoded audio ceiling BEFORE extracting
        if want_audio:
            projected_audio = int(math.ceil(max(e - s, 0.02) * 24_000 * 2))
            if self.cumulative_decoded_audio_bytes + projected_audio > self.max_decoded_audio_bytes:
                self.audio_cap_hit = True
                remaining_sec = max(
                    0.0,
                    (self.max_decoded_audio_bytes - self.cumulative_decoded_audio_bytes) / (24_000 * 2),
                )
                diagnostic = (
                    f"Audio budget guard: requested {e - s:.1f}s would exceed safe decoded-audio ceiling "
                    f"(remaining audio budget ~{remaining_sec:.1f}s). Request a shorter audio window or frames only."
                )
                if not want_frames:
                    self.traces.append(
                        VideoReadTraceEntry(
                            call_id=call_id,
                            call_type="video_read_call",
                            start_seconds=s,
                            end_seconds=e,
                            modalities=req_modalities,
                            diagnostic=diagnostic,
                        )
                    )
                    return {
                        "type": "video_read_call_output",
                        "execution": "client",
                        "call_id": call_id,
                        "status": "completed",
                        "output": diagnostic,
                    }
                want_audio = False

        if want_frames:
            f_opts = frames_opts or {}
            fps_used = float(f_opts.get("fps", 2.0))
            crop_raw = f_opts.get("crop")
            if crop_raw is not None:
                crop_dict = {
                    "x": int(crop_raw["x"]),
                    "y": int(crop_raw["y"]),
                    "width": int(crop_raw["width"]),
                    "height": int(crop_raw["height"]),
                }
            size_raw = f_opts.get("size")
            if size_raw is not None:
                size_dict = {
                    "width": int(size_raw["width"]),
                    "height": int(size_raw["height"]),
                }
            frames, saved_paths = extract_frames_ffmpeg(
                video_path=self.video_path,
                meta=self.meta,
                start_seconds=s,
                end_seconds=e,
                fps=fps_used,
                crop=crop_dict,
                size=size_dict,
                save_dir=self.trace_artifact_dir,
                call_id=call_id,
            )
            if frames:
                output_media["frames"] = frames

        if want_audio:
            audio_item, audio_decoded_bytes = extract_audio_wav_slice(
                video_path=self.video_path,
                meta=self.meta,
                start_seconds=s,
                end_seconds=e,
            )
            if audio_item is not None:
                output_media["audio"] = audio_item
                self.cumulative_decoded_audio_bytes += audio_decoded_bytes

        # Track inline payload size (512 MiB hard API ceiling)
        added_bytes = sum(len(f["image_url"]) for f in output_media.get("frames", []))
        if "audio" in output_media:
            added_bytes += len(output_media["audio"]["audio_url"])
        if self.cumulative_inline_bytes + added_bytes > self.max_inline_payload_bytes:
            diagnostic = "Inline payload budget guard: request a shorter time range or lower frame rate."
            self.traces.append(
                VideoReadTraceEntry(
                    call_id=call_id,
                    call_type="video_read_call",
                    start_seconds=s,
                    end_seconds=e,
                    modalities=req_modalities,
                    fps=fps_used,
                    crop=crop_dict,
                    size=size_dict,
                    diagnostic=diagnostic,
                )
            )
            return {
                "type": "video_read_call_output",
                "execution": "client",
                "call_id": call_id,
                "status": "completed",
                "output": diagnostic,
            }

        self.cumulative_inline_bytes += added_bytes

        if not output_media:
            diag = diagnostic or "No frames or audio could be decoded for the requested time interval."
            self.traces.append(
                VideoReadTraceEntry(
                    call_id=call_id,
                    call_type="video_read_call",
                    start_seconds=s,
                    end_seconds=e,
                    modalities=req_modalities,
                    diagnostic=diag,
                )
            )
            return {
                "type": "video_read_call_output",
                "execution": "client",
                "call_id": call_id,
                "status": "completed",
                "output": diag,
            }

        self.traces.append(
            VideoReadTraceEntry(
                call_id=call_id,
                call_type="video_read_call",
                start_seconds=s,
                end_seconds=e,
                modalities=req_modalities,
                fps=fps_used,
                crop=crop_dict,
                size=size_dict,
                frames_returned=len(output_media.get("frames", [])),
                audio_bytes_decoded=audio_decoded_bytes,
                diagnostic=diagnostic,
                saved_frame_paths=saved_paths,
            )
        )
        return {
            "type": "video_read_call_output",
            "execution": "client",
            "call_id": call_id,
            "status": "completed",
            "output": output_media,
        }
