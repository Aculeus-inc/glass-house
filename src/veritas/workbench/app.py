"""FastAPI backend serving the VERITAS Forensic Workbench, video streaming, verified cue crops, and leaderboard."""

from __future__ import annotations

import json
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Callable, Optional

from fastapi import FastAPI, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles

from veritas.astra.codex_live_runner import find_codex_binary
from veritas.config import (
    ARTIFACTS_DIR,
    ASTRA_MODEL_ID,
    CACHE_DIR,
    DATA_DIR,
    LAWFUL_USE_NOTICE,
    MANIFESTS_DIR,
    PROJECT_ROOT,
    REPORTS_DIR,
)
from veritas.contenders.c4_veritas_v2 import CONTENDER_ID
from veritas.eval.datasets import load_all_manifests
from veritas.schemas import ClipRecord
from veritas.workbench.jobs import UploadJobManager

STATIC_DIR = Path(__file__).resolve().parent / "static"


def create_app(
    manifests_dir: Path = MANIFESTS_DIR,
    reports_dir: Path = REPORTS_DIR,
    artifacts_dir: Path = ARTIFACTS_DIR,
    cache_dir: Path = CACHE_DIR,
    uploads_dir: Optional[Path] = None,
    live_runner_fn: Optional[Callable] = None,
) -> FastAPI:
    jobs = UploadJobManager(
        uploads_dir or DATA_DIR / "uploads", artifacts_dir, reports_dir, cache_dir, live_runner_fn,
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        try:
            yield
        finally:
            jobs.shutdown()

    app = FastAPI(title="VERITAS Forensic Workbench", version="0.1.0", lifespan=lifespan)
    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    def _load_clips_map(uploads: dict) -> dict[str, ClipRecord]:
        clips = load_all_manifests(manifests_dir)
        for c in clips:
            if c.label == 0 and "high_stakes_courtroom_stress" in c.confounder_tags:
                c.tier = "tier_c_hard_negative"
        result = {c.clip_id: c for c in clips}
        for cid, record in uploads.items():
            result[cid] = ClipRecord(**dict(record["clip"], label=0))
        return result

    def _load_predictions(contender_id: str) -> dict[str, dict[str, Any]]:
        if any(ch in contender_id for ch in "/\\:\x00"):
            return {}
        pfile = reports_dir / "predictions" / f"{contender_id}.json"
        if not pfile.exists():
            return {}
        items = json.loads(pfile.read_text(encoding="utf-8"))
        return {item["clip_id"]: item for item in items}

    def _ordered_contenders(uploads: dict) -> list[str]:
        preds_dir = reports_dir / "predictions"
        raw = sorted(p.stem for p in preds_dir.glob("*.json"))
        if uploads and CONTENDER_ID not in raw:
            raw.append(CONTENDER_ID)
        priority = [
            "c4_veritas_v2_flagship",
            "b0_transcript_astra_v2_120",
            "b1_classical_av_v2_120",
            "c2_red_blue_astra",
            "c3_telemetry_guided_astra",
            "c1_agentic_astra",
            "b0_transcript_astra",
            "b1_classical_av",
            "c3_hybrid_fusion",
        ]
        order = {k: i for i, k in enumerate(priority)}
        return sorted(raw, key=lambda name: (order.get(name, 999), name))

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        idx_file = STATIC_DIR / "index.html"
        if not idx_file.exists():
            raise HTTPException(status_code=404, detail="Workbench UI not found")
        return HTMLResponse(idx_file.read_text(encoding="utf-8"))

    @app.get("/api/status")
    def get_status() -> dict[str, Any]:
        day0 = {}
        day0_path = reports_dir / "day0_probe_report.json"
        if day0_path.exists():
            day0 = json.loads(day0_path.read_text(encoding="utf-8"))
        uploads = jobs.load_completed_upload_records()
        contenders = _ordered_contenders(uploads)
        clips = _load_clips_map(uploads)
        return {
            "codex_cli_available": find_codex_binary() is not None,
            "live_engine": f"codex exec ({ASTRA_MODEL_ID})",
            "n_user_uploads": sum(not record["is_baseline"] for record in uploads.values()),
            "lawful_use_notice": LAWFUL_USE_NOTICE,
            "n_clips": len(clips),
            "n_speakers": len({c.speaker_id for c in clips.values()}),
            "datasets": sorted({c.dataset for c in clips.values()}),
            "contenders_available": contenders,
            "default_contender": contenders[0] if contenders else None,
            "openai_key_present": bool(os.environ.get("OPENAI_API_KEY")),
            "day0_probe": day0,
        }

    @app.post("/api/analyze/upload", status_code=202)
    def upload(
        video: UploadFile,
        baseline_video: Optional[UploadFile] = None,
        domain: str = Form("interview_statement"),
        speaker_label: str = Form("uploaded_speaker"),
        notes: str = Form(""),
        analysis_mode: str = Form("auto"),
    ) -> dict:
        try:
            return jobs.submit(video, baseline_video, domain, speaker_label, notes, analysis_mode)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/analyze/jobs")
    def list_jobs() -> list[dict]:
        return jobs.list_jobs()

    @app.get("/api/analyze/jobs/{job_id}")
    def get_job(job_id: str) -> dict:
        job = jobs.get_job(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Job not found")
        return job

    @app.delete("/api/analyze/jobs/{job_id}")
    def delete_job(job_id: str) -> dict:
        result = jobs.cancel_or_delete_job(job_id)
        if result is None:
            raise HTTPException(status_code=404, detail="Job not found")
        return result

    @app.get("/api/intake-check")
    def intake_check(
        duration_seconds: float = Query(gt=0.0),
        has_same_speaker_baseline: bool = Query(default=False),
        n_sibling_claims: int = Query(default=0, ge=0),
    ) -> dict[str, Any]:
        """Interactive VERITAS v2 Intake Gate check for new footage."""
        if 1 <= n_sibling_claims <= 3 and duration_seconds < 15.0:
            return {
                "status": "ELIGIBLE_COMPARATIVE_GROUP",
                "auto_abstain": False,
                "reason": "Multi-claim same-speaker comparative group enabled.",
            }
        if has_same_speaker_baseline or n_sibling_claims >= 1:
            return {
                "status": "ELIGIBLE_WITH_BASELINE",
                "auto_abstain": False,
                "reason": "Same-speaker reference baseline clip enables within-subject delta scoring.",
            }
        if duration_seconds >= 15.0:
            return {
                "status": "ELIGIBLE_SUSTAINED_SELF_BASELINE",
                "auto_abstain": False,
                "reason": f"Sustained clip ({duration_seconds:.1f}s >= 15.0s) enables internal opening-vs-peak self-baselining.",
            }
        return {
            "status": "AUTO_ABSTAIN_INSUFFICIENT_CONTEXT",
            "auto_abstain": True,
            "reason": f"Isolated {duration_seconds:.1f}s clip (<15.0s) with no same-speaker reference baseline. Auto-abstained per VERITAS v2 intake gate.",
        }

    @app.get("/api/leaderboard")
    def get_leaderboard() -> dict[str, Any]:
        lb_path = reports_dir / "leaderboard.json"
        if not lb_path.exists():
            return {"contenders": [], "cross_dataset_diagnostics": {}, "note": "No tournament run yet."}
        return json.loads(lb_path.read_text(encoding="utf-8"))

    @app.get("/api/clips")
    def list_clips(
        contender_id: Optional[str] = Query(default=None),
        dataset: Optional[str] = Query(default=None),
        tier: Optional[str] = Query(default=None),
    ) -> list[dict[str, Any]]:
        uploads = jobs.load_completed_upload_records()
        clips_map = _load_clips_map(uploads)
        if contender_id is None:
            avail = _ordered_contenders(uploads)
            contender_id = avail[0] if avail else None
        preds = _load_predictions(contender_id) if contender_id else {}

        out: list[dict[str, Any]] = []
        for cid, clip in sorted(clips_map.items()):
            if dataset and clip.dataset != dataset:
                continue
            if tier and clip.tier != tier:
                continue
            pred = uploads[cid]["prediction"] if cid in uploads else preds.get(cid)
            out.append(
                {
                    "clip_id": clip.clip_id,
                    "filename": uploads[cid].get("filename") if cid in uploads else None,
                    "dataset": clip.dataset,
                    "tier": clip.tier,
                    "domain": clip.domain,
                    "speaker_id": clip.speaker_id,
                    "label": None if cid in uploads else clip.label,
                    "is_user_upload": cid in uploads,
                    "duration_seconds": clip.duration_seconds,
                    "confounder_tags": clip.confounder_tags,
                    "memorization_quarantined": clip.memorization_quarantined,
                    "prediction_summary": (
                        {
                            "contender_id": pred["contender_id"],
                            "calibrated_prob": pred.get("calibrated_prob"),
                            "raw_score": pred.get("raw_score"),
                            "ci_low": pred.get("ci_low"),
                            "ci_high": pred.get("ci_high"),
                            "decision": pred.get("decision"),
                            "intake_status": pred.get("intake_status"),
                            "n_cues": len(pred.get("cues", [])),
                        }
                        if pred
                        else None
                    ),
                }
            )
        # Put user uploads first, then scored benchmark clips so users immediately land on analyzed footage
        out.sort(
            key=lambda r: (
                0 if r["is_user_upload"] and r["prediction_summary"] is not None else (
                    1 if r["is_user_upload"] else (2 if r["prediction_summary"] is not None else 3)
                ),
                r["dataset"],
                r["clip_id"],
            )
        )
        return out

    @app.get("/api/clips/{clip_id}")
    def get_clip_detail(
        clip_id: str,
        contender_id: Optional[str] = Query(default=None),
    ) -> dict[str, Any]:
        uploads = jobs.load_completed_upload_records()
        clips_map = _load_clips_map(uploads)
        clip = clips_map.get(clip_id)
        if clip is None:
            raise HTTPException(status_code=404, detail=f"Clip {clip_id} not found")

        preds_dir = reports_dir / "predictions"
        all_contender_preds: dict[str, Any] = {}
        record = uploads.get(clip_id)
        if record:
            if record["prediction"]:
                all_contender_preds[CONTENDER_ID] = record["prediction"]
        elif preds_dir.exists():
            for pfile in sorted(preds_dir.glob("*.json")):
                pmap = _load_predictions(pfile.stem)
                if clip_id in pmap:
                    all_contender_preds[pfile.stem] = pmap[clip_id]

        selected_pred = None
        if contender_id and contender_id in all_contender_preds:
            selected_pred = all_contender_preds[contender_id]
        elif all_contender_preds:
            selected_pred = next(iter(all_contender_preds.values()))

        # Load cached local kinematic/prosodic telemetry if present
        telemetry: Optional[dict[str, Any]] = None
        feat_file = cache_dir / "features" / f"{clip_id}.json"
        if record:
            telemetry = record["local_telemetry"]
        elif feat_file.exists():
            telemetry = json.loads(feat_file.read_text(encoding="utf-8"))

        contender_comparison = [
            {
                "contender_id": cid,
                "calibrated_prob": p.get("calibrated_prob"),
                "raw_score": p.get("raw_score"),
                "ci_low": p.get("ci_low"),
                "ci_high": p.get("ci_high"),
                "decision": p.get("decision"),
                "intake_status": p.get("intake_status"),
                "n_cues": len(p.get("cues", [])),
            }
            for cid in _ordered_contenders(uploads)
            if cid in all_contender_preds
            for p in [all_contender_preds[cid]]
        ]

        ref_ids = (selected_pred or {}).get("reference_clip_ids") or []
        reference_clips = [
            {
                "clip_id": rid,
                "duration_seconds": clips_map[rid].duration_seconds,
                "dataset": clips_map[rid].dataset,
            }
            for rid in ref_ids
            if rid in clips_map
        ]

        clip_data = clip.model_dump()
        if record:
            clip_data.update(
                is_user_upload=True,
                filename=record.get("filename"),
                label=None,
                video_path=f"/api/video/{clip_id}",
            )
        return {
            "clip": clip_data,
            "prediction": selected_pred,
            "available_predictions": [c["contender_id"] for c in contender_comparison],
            "contender_comparison": contender_comparison,
            "reference_clips": reference_clips,
            "local_telemetry": telemetry,
        }

    @app.get("/api/video/{clip_id}")
    def stream_video(clip_id: str) -> FileResponse:
        try:
            vpath = jobs.video_path(clip_id)
        except (ValueError, OSError, RuntimeError) as exc:
            raise HTTPException(status_code=403, detail="Invalid upload storage path") from exc
        if vpath is None:
            clip = _load_clips_map({}).get(clip_id)
            if clip is None:
                raise HTTPException(status_code=404, detail="Clip not found")
            vpath = Path(clip.video_path)
        if not vpath.is_file():
            raise HTTPException(status_code=404, detail="Video file missing on disk")
        return FileResponse(str(vpath), media_type="video/mp4")

    @app.get("/api/artifact")
    def get_artifact_image(path: str = Query(...)) -> FileResponse:
        """Serve verified cue crop thumbnails strictly inside project artifacts_dir."""
        root_allowed = artifacts_dir.resolve()
        try:
            p = Path(path)
            if ".." in p.parts or (p.drive and not p.is_absolute()) or p.drive.startswith("\\\\"):
                raise ValueError
            resolved = (root_allowed / p).resolve()
            if not p.is_absolute() and not resolved.is_file():
                project_path = (PROJECT_ROOT / p).resolve()
                if project_path.is_relative_to(root_allowed):
                    resolved = project_path
            resolved.relative_to(root_allowed)
        except (ValueError, OSError, RuntimeError):
            raise HTTPException(status_code=403, detail="Artifact path outside allowed artifacts directory")
        if not resolved.is_file() or resolved.suffix.lower() not in (".jpg", ".jpeg", ".png", ".webp"):
            raise HTTPException(status_code=404, detail="Artifact image not found")
        return FileResponse(str(resolved))

    return app


app = create_app()
