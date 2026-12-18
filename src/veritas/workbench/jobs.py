"""Disk-backed local upload jobs for the Forensic Workbench."""

from __future__ import annotations

import hashlib
import json
import logging
import math
import re
import secrets
import shutil
import subprocess
from concurrent.futures import CancelledError, Future, ThreadPoolExecutor
from copy import deepcopy
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from threading import RLock

from fastapi import UploadFile

from veritas.astra.codex_live_runner import analyze_uploaded_video, upload_clip
from veritas.astra.openai_user_runner import OpenAIUsageLimitError
from veritas.eval.intake import evaluate_clip_intake
from veritas.workbench.consumer import translate_prediction_to_consumer_read

MAX_UPLOAD_BYTES = 150 * 1024 * 1024
EXTENSIONS = {".mp4", ".mov", ".webm", ".mkv"}
ACTIVE = {"queued", "running"}
JOB_ID = re.compile("[0-9a-f]{20}")


def _inside(root: Path, *parts: str) -> Path:
    path = root.joinpath(*parts)
    if path.resolve() != path or not path.is_relative_to(root) or ".." in path.parts:
        raise ValueError("Invalid upload storage path")
    return path


def _write_json(path: Path, data: dict) -> None:
    tmp = path.with_name(f".{secrets.token_hex(10)}.tmp")
    try:
        with tmp.open("x", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, allow_nan=False)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def _save_upload(folder: Path, stem: str, upload: UploadFile) -> tuple[Path, str]:
    name = upload.filename or ""
    suffix = Path(name).suffix.lower()
    if any(ch in name for ch in "/\\:\x00") or suffix not in EXTENSIONS:
        raise ValueError("Choose an MP4, MOV, WebM or MKV video with a plain file name")
    path = _inside(folder, stem + suffix)
    digest = hashlib.sha256()
    size = 0
    with path.open("xb") as out:
        while chunk := upload.file.read(1024 * 1024):
            size += len(chunk)
            if size > MAX_UPLOAD_BYTES:
                raise ValueError("Each video must be at most 150 MiB")
            digest.update(chunk)
            out.write(chunk)
    if not size:
        raise ValueError("The uploaded video is empty")
    return path, digest.hexdigest()


def _browser_video(path: Path) -> Path:
    if path.suffix == ".mp4":
        return path
    output = _inside(path.parent, path.stem + ".mp4")
    proc = subprocess.run(
        [
            "ffmpeg", "-nostdin", "-n", "-v", "error", "-protocol_whitelist", "file",
            "-f", "mov" if path.suffix == ".mov" else "matroska", "-i", str(path),
            "-map", "0:v:0", "-map", "0:a:0?", "-map_metadata", "-1",
            "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-c:v", "libx264", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-movflags", "+faststart", str(output),
        ],
        capture_output=True, timeout=360,
    )
    if proc.returncode:
        output.unlink(missing_ok=True)
        raise RuntimeError(f"Video conversion failed: {proc.stderr[-500:].decode(errors='replace')}")
    path.unlink()
    return output


class UploadJobManager:
    def __init__(
        self, uploads_dir: Path, artifacts_dir: Path, reports_dir: Path, cache_dir: Path,
        runner_fn=None,
    ):
        self.root = _inside(uploads_dir.resolve(), "jobs")
        self.artifacts = artifacts_dir.resolve()
        self.cache = cache_dir.resolve()
        self.reports = reports_dir
        self.runner = runner_fn
        self._lock = RLock()
        self._pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="veritas")
        self._jobs: dict[str, dict] = {}
        self._futures: dict[str, Future] = {}
        self._records: dict[str, dict] = {}
        self._restore()

    def _folder(self, job_id: str) -> Path:
        if not JOB_ID.fullmatch(job_id):
            raise ValueError("Invalid job ID")
        return _inside(self.root, job_id)

    def _restore(self) -> None:
        for folder in self.root.glob("*"):
            if not JOB_ID.fullmatch(folder.name):
                continue
            try:
                path = _inside(self._folder(folder.name), "job.json")
                job = json.loads(path.read_text(encoding="utf-8"))
                job.setdefault("error_code", None)
                if job["job_id"] != folder.name or job["clip_id"] != f"upload_{folder.name}":
                    continue
                if job["status"] == "cancelled":
                    self._cleanup(folder.name)
                    continue
                if job["status"] in ACTIVE:
                    self._update(job, status="failed", stage="failed", error="Interrupted by server restart")
                elif job["status"] == "completed":
                    data = json.loads(_inside(folder, "analysis.json").read_text(encoding="utf-8"))
                    self._index(job, data)
                self._jobs[folder.name] = job
            except (OSError, ValueError, KeyError, TypeError):
                logging.getLogger(__name__).warning("Cannot restore upload job %s", folder.name, exc_info=True)

    def _index(self, job: dict, data: dict) -> None:
        folder = self._folder(job["job_id"])
        job["video_url"] = f"/api/video/{job['clip_id']}"
        job["consumer_read"] = translate_prediction_to_consumer_read(
            data["clip"], data["prediction"], data["local_telemetry"],
            bool(job["baseline_sha256"]), artifacts_dir=self.artifacts,
        )
        entries = {}
        for baseline in (False, True):
            if baseline and not job["baseline_sha256"]:
                continue
            cid = job["clip_id"] + ("_ref" if baseline else "")
            clip = data["baseline_clip" if baseline else "clip"]
            telemetry = data["baseline_telemetry" if baseline else "local_telemetry"]
            # AAC decoding can append padded samples after the final video frame.
            # Limit only the inspector's playback curves, keeping raw measurements on disk.
            if curve := telemetry.get("prosody_100hz"):
                stop = math.ceil(clip["duration_seconds"] * 100)
                playback = {name: samples[:stop] for name, samples in curve.items()}
                telemetry = dict(telemetry, prosody_100hz=playback)
            path = _inside(folder, "reference.mp4" if baseline else "target.mp4")
            entries[cid] = {
                "clip": dict(clip, clip_id=cid, video_path=str(path), label=None),
                "filename": job.get("baseline_filename") if baseline else job.get("filename"),
                "prediction": None if baseline else data["prediction"],
                "local_telemetry": telemetry,
                "is_baseline": baseline,
                "owner": job.get("owner"),
            }
        self._records.update(entries)

    def _update(self, job: dict, **changes) -> None:
        updated = dict(job, **changes, updated_at=datetime.now(timezone.utc).isoformat())
        _write_json(_inside(self._folder(job["job_id"]), "job.json"), updated)
        job.update(updated)

    @staticmethod
    def _public(job: dict) -> dict:
        return deepcopy({k: v for k, v in job.items() if k != "owner"})

    def submit(
        self, video: UploadFile, baseline_video: UploadFile | None = None,
        domain: str = "interview_statement", speaker_label: str = "uploaded_speaker",
        notes: str = "", analysis_mode: str = "auto",
        *, runner_fn=None, owner: str | None = None,
    ) -> dict:
        if analysis_mode not in ("auto", "force_full"):
            raise ValueError("Analysis mode must be auto or force_full")
        job_id = secrets.token_hex(10)
        cid = f"upload_{job_id}"
        folder = self._folder(job_id)
        folder.mkdir(parents=True)
        accepted = False
        try:
            target, sha = _save_upload(folder, "target", video)
            baseline, ref_sha = (_save_upload(folder, "reference", baseline_video)
                                 if baseline_video else (None, None))
            clip = upload_clip(target, cid, domain, speaker_label, notes)
            refs = [upload_clip(baseline, cid + "_ref", domain, speaker_label, "")] if baseline else []
            intake = evaluate_clip_intake(clip, refs)
            with self._lock:
                for job in self._jobs.values():
                    if (job.get("owner") == owner and job["status"] in ACTIVE
                            and (job["sha256"], job["baseline_sha256"]) == (sha, ref_sha)):
                        return self._public(job)
                job = {
                    "job_id": job_id, "clip_id": cid, "sha256": sha, "baseline_sha256": ref_sha,
                    "filename": video.filename or f"{cid}.mp4",
                    "baseline_filename": baseline_video.filename if baseline_video else None,
                    "duration_seconds": round(float(clip.duration_seconds), 2),
                    "created_at": datetime.now(timezone.utc).isoformat(),
                    "domain": domain, "speaker_label": speaker_label, "notes": notes,
                    "analysis_mode": analysis_mode, "status": "queued", "stage": "queued",
                    "stage_label": "Queued", "progress_pct": 0, "message": "Queued",
                    "decision": None, "calibrated_prob": None, "error": None,
                    "error_code": None, "owner": owner,
                    "intake_preview": dict(asdict(intake), duration_seconds=clip.duration_seconds),
                }
                self._update(job)
                self._futures[job_id] = self._pool.submit(self._run, job, target, baseline, runner_fn)
                self._jobs[job_id] = job
                accepted = True
                return self._public(job)
        finally:
            if not accepted:
                shutil.rmtree(folder)

    def _run(self, job: dict, target: Path, baseline: Path | None, runner_fn) -> None:
        jid = job["job_id"]
        cid = job["clip_id"]

        def progress(stage: str, message: str, pct: int) -> None:
            with self._lock:
                if jid not in self._jobs:
                    raise CancelledError
                self._update(
                    job, status="running", stage=stage, stage_label=message,
                    message=message, progress_pct=pct,
                )

        try:
            progress("preparing_video", "Preparing video", 5)
            _inside(self.cache, "features", f"{cid}.json")
            _inside(self.cache, "features", f"{cid}_ref.json")
            _inside(self.artifacts, "uploads", cid)
            analysis = analyze_uploaded_video(
                _browser_video(target), _browser_video(baseline) if baseline else None,
                cid, job["domain"], job["speaker_label"], job["notes"],
                self.artifacts, self.reports, self.cache, job["analysis_mode"], progress, runner_fn or self.runner,
            )
            with self._lock:
                if jid in self._jobs:
                    _write_json(_inside(self._folder(jid), "analysis.json"), analysis)
                    pred = analysis["prediction"]
                    self._update(
                        job, status="completed", stage="completed", stage_label="Analysis complete",
                        progress_pct=100, message="Analysis complete",
                        intake_status=pred.get("intake_status"),
                        decision=pred.get("decision"),
                        calibrated_prob=pred.get("calibrated_prob"),
                    )
                    self._index(job, analysis)
        except Exception as exc:
            limit = isinstance(exc, OpenAIUsageLimitError)
            # Provider exceptions may contain request headers or response bodies.
            message = str(exc)[:2000] if runner_fn is None or limit else "Unable to finish this analysis."
            with self._lock:
                if jid in self._jobs:
                    self._update(
                        job, status="failed", stage="failed", stage_label="Analysis failed",
                        message="Analysis failed", error=message,
                        error_code=exc.error_code if limit else None,
                    )
        finally:
            with self._lock:
                self._futures.pop(jid, None)
                if jid not in self._jobs:
                    self._cleanup(jid)

    def list_jobs(self, owner=None) -> list[dict]:
        with self._lock:
            visible = (j for j in self._jobs.values() if j.get("owner") == owner)
            return [self._public(j) for j in sorted(visible, key=lambda j: j["created_at"], reverse=True)]

    def get_job(self, job_id: str, owner=None) -> dict | None:
        with self._lock:
            job = self._jobs.get(job_id)
            return self._public(job) if job and job.get("owner") == owner else None

    def load_completed_upload_records(self, owner=None) -> dict[str, dict]:
        with self._lock:
            return {cid: record for cid, record in self._records.items() if record["owner"] == owner}

    def video_path(self, clip_id: str, owner=None) -> Path | None:
        with self._lock:
            record = self._records.get(clip_id)
            if record is None or record["owner"] != owner:
                return None
            return _inside(self.root, record["clip"]["video_path"])

    def _cleanup(self, job_id: str) -> None:
        cid = f"upload_{job_id}"
        for suffix in ("", "_ref"):
            _inside(self.cache, "features", f"{cid}{suffix}.json").unlink(missing_ok=True)
        for folder in (_inside(self.artifacts, "uploads", cid), self._folder(job_id)):
            if folder.exists():
                shutil.rmtree(folder)

    def cancel_or_delete_job(self, job_id: str, owner=None) -> dict | None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None or job.get("owner") != owner:
                return None
            future = self._futures.get(job_id)
            if job["status"] in ACTIVE:
                self._update(job, status="cancelled", stage="cancelled", message="Cancelled")
            if future is None or future.cancel():
                self._futures.pop(job_id, None)
                self._cleanup(job_id)
            # An active decoder owns its files until the next stage boundary.
            self._jobs.pop(job_id)
            self._records.pop(job["clip_id"], None)
            self._records.pop(job["clip_id"] + "_ref", None)
            return {"job_id": job_id, "status": "cancelled" if job["status"] == "cancelled" else "deleted"}

    def shutdown(self) -> None:
        self._pool.shutdown(wait=True)
