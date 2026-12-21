"""Local stdio MCP server for Glass House (`uv run glass-house-mcp`).

Exposes the full Glass House forensic toolkit — including local yt-dlp link download,
offline faster-whisper timestamped speech transcription, 30fps MediaPipe facial tells,
100Hz vocal prosody, keyless .gov record search, deterministic 4-channel verification,
and 1200x675 Receipt Card rendering — directly to ChatGPT, Codex, Cursor, or
Antigravity with ZERO API keys or billing.
"""

from __future__ import annotations

import io
import json
import os
import re
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any

import av
from veritas.astra.client_video import probe_video_metadata
from veritas.config import ARTIFACTS_DIR, CACHE_DIR, MANIFESTS_DIR, REPORTS_DIR
from veritas.eval.datasets import load_all_manifests
from veritas.features.local_transcribe import transcribe_video_local
from veritas.features.microexpression_scan import scan_behavioral_tells
from veritas.receipts.bls import fetch_bls_economy_receipts
from veritas.receipts.congress import fetch_congress_receipts, fetch_fec_receipts
from veritas.receipts.edgar import fetch_sec_receipts
from veritas.receipts.fda import fetch_fda_enforcement_receipts
from veritas.receipts.federal_register import fetch_federal_register_receipts
from veritas.receipts.mcp_server import GlassHouseMCPServer
from veritas.receipts.treasury import fetch_treasury_fiscal_receipts
from veritas.receipts.usaspending import fetch_agency_budget_receipts, fetch_award_receipts
from veritas.receipts.video_links import LOCAL_MAX_LINK_BYTES, download_video_link
from veritas.workbench.consumer import build_curated_samples


def _local_record_fetcher(source: str, query: str, limit: int):
    if source == "sec_edgar":
        return fetch_sec_receipts(query, limit=limit)
    if source == "usaspending_awards":
        return fetch_award_receipts(query, limit=limit)
    if source == "usaspending_agency":
        return fetch_agency_budget_receipts(query, limit=limit)
    if source == "federal_register":
        return fetch_federal_register_receipts(query, limit=limit)
    if source == "treasury_fiscal":
        return fetch_treasury_fiscal_receipts(query, limit=limit)
    if source == "bls_economy":
        return fetch_bls_economy_receipts(query, limit=limit)
    if source == "fda_enforcement":
        return fetch_fda_enforcement_receipts(query, limit=limit)
    if source == "congress":
        res = fetch_congress_receipts(query, limit=limit)
        return res[0] if isinstance(res, tuple) else res
    if source == "fec":
        res = fetch_fec_receipts(query, limit=limit)
        return res[0] if isinstance(res, tuple) else res
    raise ValueError(f"Unsupported source: {source}")


def _local_samples_loader() -> list[dict[str, Any]]:
    cache_file = CACHE_DIR / "curated_samples_v1.json"
    if cache_file.is_file():
        try:
            cached = json.loads(cache_file.read_text(encoding="utf-8"))
            if isinstance(cached, dict) and isinstance(cached.get("samples"), list):
                return cached["samples"]
        except (OSError, ValueError):
            pass
    pred_file = REPORTS_DIR / "predictions" / "c7_glasshouse_historical_showcase.json"
    if not pred_file.is_file():
        return []
    preds = {row["clip_id"]: row for row in json.loads(pred_file.read_text(encoding="utf-8"))}
    clips = {c.clip_id: c for c in load_all_manifests(MANIFESTS_DIR)}
    return build_curated_samples(clips, preds, ARTIFACTS_DIR, reports_dir=REPORTS_DIR)


def _local_leaderboard_loader() -> dict[str, Any]:
    lb = REPORTS_DIR / "leaderboard.json"
    return json.loads(lb.read_text(encoding="utf-8")) if lb.is_file() else {}


def _detect_qa_windows(segments: list[dict[str, Any]], duration: float) -> list[tuple[float, float]]:
    """Anchor 5-second behavioral windows immediately after detected '?' questions."""
    dur = max(1.0, float(duration or 5.0))
    windows: list[tuple[float, float]] = []
    for seg in segments:
        txt = str(seg.get("text") or "").strip()
        if "?" in txt:
            start = max(0.0, float(seg.get("end_s") or seg.get("start_s") or 0.0))
            if start < dur:
                windows.append((round(start, 2), round(min(dur, start + 5.0), 2)))
                if len(windows) >= 4:
                    break
    if not windows:
        windows.append((0.0, round(min(dur, 5.0), 2)))
        if dur > 12.0:
            mid = round(dur * 0.45, 2)
            windows.append((mid, round(min(dur, mid + 5.0), 2)))
    return windows


def _extract_keyframes(video_path: Path, duration: float, count: int = 4) -> tuple[list[float], list[bytes]]:
    """Extract up to `count` evenly spaced 512px JPEG keyframes so vision models can see the clip."""
    dur = max(0.5, float(duration or 1.0))
    targets = [round(dur * ((i + 0.5) / count), 2) for i in range(count)]
    stamps: list[float] = []
    jpegs: list[bytes] = []
    idx = 0
    try:
        with av.open(str(video_path)) as container:
            if not container.streams.video:
                return [], []
            stream = container.streams.video[0]
            start = float((stream.start_time or 0) * stream.time_base)
            fps = float(stream.average_rate or 25.0)
            for i, frame in enumerate(container.decode(stream)):
                t = float(frame.time) - start if frame.time is not None else i / fps
                if t + 0.02 < targets[idx]:
                    continue
                img = frame.to_image()
                if frame.rotation:
                    img = img.rotate(frame.rotation, expand=True)
                img.thumbnail((512, 512))
                buf = io.BytesIO()
                img.save(buf, format="JPEG", quality=75)
                stamps.append(round(max(0.0, t), 2))
                jpegs.append(buf.getvalue())
                idx += 1
                if idx >= len(targets):
                    break
    except Exception:
        return [], []
    return stamps, jpegs


def _save_local_receipt_png(speaker: str, repro_hash: str, png_bytes: bytes) -> str:
    out_dir = ARTIFACTS_DIR / "mcp_cards"
    out_dir.mkdir(parents=True, exist_ok=True)
    slug = re.sub(r"[^a-z0-9]+", "-", speaker.lower()).strip("-")[:40] or "receipt"
    dest = out_dir / f"{slug}-{repro_hash[:8]}.png"
    dest.write_bytes(png_bytes)
    return str(dest.resolve())


def local_transcribe_and_scan(args: dict[str, Any]) -> dict[str, Any]:
    raw_path = str(args.get("video_path") or "").strip()
    raw_url = str(args.get("video_url") or "").strip()
    question = str(args.get("question_context") or "").strip()[:4000]
    include_keyframes = bool(args.get("include_keyframes", True))
    if not raw_path and not raw_url:
        raise ValueError("Provide either video_path (local file) or video_url (public https:// link).")

    speaker = ""
    title = ""
    source_url = None
    caption_text = ""

    with tempfile.TemporaryDirectory(prefix="gh_mcp_vid_") as tmp:
        if raw_path:
            target = Path(raw_path).expanduser().resolve()
            if not target.is_file():
                raise ValueError(f"Video file not found: {raw_path}")
            if target.suffix.lower() not in {".mp4", ".mov", ".mkv", ".webm"}:
                raise ValueError("Supported local video formats: .mp4, .mov, .mkv, .webm.")
            if target.stat().st_size > LOCAL_MAX_LINK_BYTES:
                raise ValueError("Local video must be 150 MB or smaller.")
            filename = target.name
        else:
            downloaded = download_video_link(
                raw_url,
                max_bytes=LOCAL_MAX_LINK_BYTES,
                allow_ytdlp=bool(shutil.which("yt-dlp")),
                include_thumbnail=False,
            )
            target = Path(tmp) / downloaded.filename
            target.write_bytes(downloaded.data)
            filename = downloaded.filename
            speaker = downloaded.resolved.speaker
            title = downloaded.resolved.title
            source_url = downloaded.resolved.source_url
            caption_text = downloaded.resolved.caption_text

        meta = probe_video_metadata(target)
        duration = round(float(meta.duration_seconds), 2)
        transcript, segments = transcribe_video_local(target, cache_dir=CACHE_DIR)
        qa_turns = [
            {
                "turn_index": idx,
                "start_s": seg["start_s"],
                "end_s": seg["end_s"],
                "speaker_role": "questioner" if "?" in str(seg.get("text") or "") else "respondent",
                "turn_type": "probe" if "?" in str(seg.get("text") or "") else "other",
                "text_summary": seg["text"],
            }
            for idx, seg in enumerate(segments)
        ]
        windows = _detect_qa_windows(segments, duration)
        tells = scan_behavioral_tells(
            str(target),
            windows,
            prosody_100hz=None,
            artifact_dir=None,
            qa_turns=qa_turns or None,
        )
        frame_stamps, frame_jpegs = _extract_keyframes(target, duration, count=4) if include_keyframes else ([], [])
        out: dict[str, Any] = {
            "filename": filename,
            "source_url": source_url,
            "speaker": speaker or None,
            "title": title or None,
            "caption_text": caption_text or None,
            "question_context": question or None,
            "duration_seconds": duration,
            "stimulus_windows_s": [[a, b] for a, b in windows],
            "transcript": transcript,
            "segments": segments,
            "behavioral_tells": [t.to_dict() for t in tells],
        }
        if frame_jpegs:
            out["keyframe_timestamps_s"] = frame_stamps
            out["_keyframes_jpeg"] = frame_jpegs
        return out


def build_local_mcp_server() -> GlassHouseMCPServer:
    return GlassHouseMCPServer(
        local_mode=True,
        samples_loader=_local_samples_loader,
        leaderboard_loader=_local_leaderboard_loader,
        record_fetcher=_local_record_fetcher,
        local_video_scanner=local_transcribe_and_scan,
        png_saver=_save_local_receipt_png,
    )


def main() -> None:
    # Ensure noisy ML runtimes never pollute JSON-RPC stdout.
    os.environ.setdefault("GLOG_minloglevel", "3")
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    server = build_local_mcp_server()

    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            err = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Parse error."}}
            sys.stdout.write(json.dumps(err, ensure_ascii=False) + "\n")
            sys.stdout.flush()
            continue

        if isinstance(msg, list):
            responses = [r for item in msg if (r := server.handle_message(item)) is not None]
            if responses:
                sys.stdout.write(json.dumps(responses, ensure_ascii=False) + "\n")
                sys.stdout.flush()
        else:
            reply = server.handle_message(msg)
            if reply is not None:
                sys.stdout.write(json.dumps(reply, ensure_ascii=False) + "\n")
                sys.stdout.flush()


if __name__ == "__main__":
    main()
