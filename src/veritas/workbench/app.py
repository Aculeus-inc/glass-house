"""FastAPI backend serving the VERITAS Forensic Workbench, video streaming, verified cue crops, and leaderboard."""

from __future__ import annotations

import io
import json
import os
import re
import shutil
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Callable, Optional

import httpx
import jwt
from fastapi import FastAPI, Form, HTTPException, Query, Request, Response, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

from veritas.astra.codex_live_runner import find_codex_binary
from veritas.astra.openai_user_runner import _media, list_eligible_models, openai_user_runner
from veritas.auth.openai_oauth import COOKIE, AuthError, OpenAIOAuth, Session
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
from veritas.eval.datasets import load_all_manifests
from veritas.receipts import ReceiptCard, render_receipt_card_png
from veritas.receipts.bls import fetch_bls_economy_receipts
from veritas.receipts.congress import fetch_congress_receipts, fetch_fec_receipts
from veritas.receipts.edgar import fetch_sec_receipts
from veritas.receipts.evidence import evidence_download
from veritas.receipts.fda import fetch_fda_enforcement_receipts
from veritas.receipts.federal_register import fetch_federal_register_receipts
from veritas.receipts.mcp_server import GlassHouseMCPServer
from veritas.receipts.treasury import fetch_treasury_fiscal_receipts
from veritas.receipts.usaspending import fetch_agency_budget_receipts, fetch_award_receipts
from veritas.receipts.video_links import (
    LOCAL_MAX_LINK_BYTES, VideoLinkError, download_video_link, fetch_thumbnail_data_url, resolve_video_link,
)
from veritas.schemas import ClipRecord
from veritas.workbench.consumer import build_curated_samples, sample_id, translate_prediction_to_consumer_read
from veritas.workbench.jobs import RECORD_ERRORS, UploadJobManager

STATIC_DIR = Path(__file__).resolve().parent / "static"
AUTH_ERRORS = (ValueError, KeyError, TypeError, OSError, httpx.HTTPError, jwt.PyJWTError)
SHOWCASE_REPORT = "c7_glasshouse_historical_showcase"
RECORD_SOURCES = {
    "sec_edgar": fetch_sec_receipts,
    "federal_register": fetch_federal_register_receipts,
    "usaspending_awards": fetch_award_receipts,
    "usaspending_agency": fetch_agency_budget_receipts,
    "treasury_fiscal": fetch_treasury_fiscal_receipts,
    "bls_economy": fetch_bls_economy_receipts,
    "fda_enforcement": fetch_fda_enforcement_receipts,
    "congress": fetch_congress_receipts,
    "fec": fetch_fec_receipts,
}


class _PriorVideoTransport(httpx.BaseTransport):
    """Extend the two-video account runner with a separate, timestamped prior recording."""

    def __init__(self, transport: httpx.BaseTransport | None, *, include_audio: bool = True):
        self.transport = transport
        self._default: httpx.HTTPTransport | None = None
        self.prior: Path | None = None
        self.include_audio = include_audio

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        if self.prior and request.method == "POST" and request.url.path.endswith("/responses"):
            payload = json.loads(request.content)
            payload["input"][0]["content"].extend(_media(self.prior, 6, include_audio=self.include_audio))
            headers = request.headers.copy()
            headers.pop("content-length", None)
            request = httpx.Request(request.method, request.url, headers=headers, json=payload,
                                    extensions=request.extensions)
        if self.transport is not None:
            return self.transport.handle_request(request)
        if self._default is None:
            self._default = httpx.HTTPTransport()
        return self._default.handle_request(request)

    def close(self):
        if self._default is not None:
            self._default.close()
            self._default = None


def _account_runner(bearer, *, api_key, model, transport, has_prior):
    if not has_prior:
        return openai_user_runner(bearer, api_key=api_key, model=model, transport=transport)
    media = _PriorVideoTransport(transport, include_audio=bool(api_key))
    run = openai_user_runner(bearer, api_key=api_key, model=model, transport=media)

    def with_prior(stage, prompt, schema):
        path = stage / "prior.mp4"
        media.prior = path if path.is_file() else None
        return run(stage, prompt, schema)

    with_prior.needs_local_transcript = getattr(run, "needs_local_transcript", False)  # type: ignore[attr-defined]
    return with_prior


def _loopback(request: Request) -> bool:
    return (request.url.hostname in {"127.0.0.1", "localhost"} and request.client is not None
            and request.client.host in {"127.0.0.1", "::1", "testclient"})


def create_app(
    manifests_dir: Path = MANIFESTS_DIR,
    reports_dir: Path = REPORTS_DIR,
    artifacts_dir: Path = ARTIFACTS_DIR,
    cache_dir: Path = CACHE_DIR,
    uploads_dir: Optional[Path] = None,
    live_runner_fn: Optional[Callable] = None,
    *,
    config_dir: Path | None = None,
    openai_transport: httpx.BaseTransport | None = None,
    receipts_transport: httpx.BaseTransport | None = None,
) -> FastAPI:
    auth = OpenAIOAuth(config_dir, openai_transport)
    jobs = UploadJobManager(
        uploads_dir or DATA_DIR / "uploads", artifacts_dir, reports_dir, cache_dir, live_runner_fn,
        receipts_transport=receipts_transport,
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        try:
            yield
        finally:
            jobs.shutdown()

    app = FastAPI(title="Glass House — Open Public-Record & Video Accountability", version="0.1.0", lifespan=lifespan)
    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.middleware("http")
    async def browser(request: Request, call_next):
        if request.url.path != "/api/mcp" and request.method in {"POST", "DELETE"}:
            origin = request.headers.get("origin")
            if ((origin and origin != str(request.base_url).rstrip("/"))
                    or request.headers.get("sec-fetch-site") == "cross-site"):
                return JSONResponse({"detail": "Open Glass House to continue."}, 403)
        response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "SAMEORIGIN")
        response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
        if hasattr(request.state, "session_id"):
            sid = request.state.session_id
            if response.status_code < 400 and sid != request.cookies.get(COOKIE):
                response.set_cookie(COOKIE, sid, httponly=True, samesite="lax", secure=request.url.scheme == "https")
            response.headers["Cache-Control"] = "private, no-store"
            response.headers["Referrer-Policy"] = "no-referrer"
        return response

    def session(request: Request) -> Session:
        if not hasattr(request.state, "session"):
            request.state.session_id, request.state.session = auth.session(request.cookies.get(COOKIE))
        return request.state.session

    def rotate(request: Request) -> None:
        try:
            request.state.session_id = auth.rotate(request.state.session_id, request.state.session)
        except AuthError:
            raise HTTPException(409, "Your sign-in changed. Refresh the page.") from None

    def owner(request: Request) -> str:
        current = session(request)
        if live_runner_fn is not None or (_loopback(request) and (not current.explicit or current.mode == "local_codex")):
            return "desktop:" + current.owner
        return current.owner

    @app.get("/api/auth/status")
    def auth_status(request: Request) -> dict:
        loopback = _loopback(request)
        return session(request).status(
            loopback and find_codex_binary() is not None,
            auth.available(loopback),
            client_id=auth.client_id,
        )

    @app.get("/api/auth/models")
    def auth_models(request: Request) -> dict:
        current = session(request)
        with current.lock:
            mode = auth_status(request)["mode"]
            generation = current.generation
            if mode not in ("chatgpt_oauth", "api_key"):
                return {"models": []}
            if mode == "chatgpt_oauth" and not current.plan_sharing_enabled:
                return {"models": []}
            try:
                token = auth.bearer(current, generation)
            except AUTH_ERRORS:
                return {"models": []}
        try:
            models = list_eligible_models(token, api_key=mode == "api_key", transport=openai_transport)
        except Exception:
            return {"models": []}
        return {"models": models}

    @app.post("/api/auth/openai/start")
    async def start(request: Request) -> dict:
        reconsent = False
        try:
            body = await request.json()
            if isinstance(body, dict):
                reconsent = bool(body.get("reconsent"))
        except ValueError:
            pass
        try:
            url = auth.start(
                session(request), _loopback(request), request.url.port or 80,
                request.url.hostname == "localhost", reconsent=reconsent,
            )
        except AUTH_ERRORS:
            raise HTTPException(503, "ChatGPT sign-in is unavailable here.") from None
        return {"authorize_url": url}

    @app.get("/auth/callback")
    @app.get("/api/auth/openai/callback")
    def callback(request: Request):
        current = session(request)
        params = request.query_params
        if len(params.multi_items()) != len(params):
            raise HTTPException(400, "Invalid sign-in response.")
        try:
            if not auth.available(_loopback(request)):
                raise AuthError
            if _loopback(request) and request.url.hostname == "127.0.0.1":
                relay = auth.localhost_return(dict(params), request.url.port or 80)
                if relay:
                    return RedirectResponse(relay, 303)
            connected = auth.callback(current, dict(params))
        except AUTH_ERRORS:
            raise HTTPException(400, "Sign-in could not be verified. Please try again.") from None
        if not connected:
            return RedirectResponse("/?error=access_denied", 303)
        rotate(request)
        result = "connected" if current.plan_sharing_enabled else "identity_only"
        return RedirectResponse(f"/?auth={result}", 303)

    @app.post("/api/auth/api-key")
    async def api_key(request: Request) -> dict:
        # FastAPI validation errors include the offending input. Never echo a key.
        try:
            body = await request.json()
        except ValueError:
            body = None
        key = body.get("api_key") if isinstance(body, dict) else None
        if not isinstance(key, str) or not re.fullmatch(r"sk-[A-Za-z0-9_-]{5,512}", key.strip()):
            raise HTTPException(400, "Enter an OpenAI API key.")
        return await run_in_threadpool(switch_mode, request, "api_key", key.strip())

    def switch_mode(request: Request, mode: str, key: str = "") -> dict:
        current = session(request)
        with current.lock:
            rotate(request)
            current.switch(mode, key)
        return auth_status(request)

    @app.post("/api/auth/confirm-welcome")
    def confirm(request: Request) -> dict:
        current = session(request)
        with current.lock:
            if current.first_sign_in_confirmation_needed:
                current.confirmed.add((current.client_id, current.subject))
                current.first_sign_in_confirmation_needed = False
        return auth_status(request)

    @app.post("/api/auth/use-local-codex")
    def use_local(request: Request) -> dict:
        if not auth_status(request)["local_codex_available"]:
            raise HTTPException(403, "Local analysis is unavailable here.")
        return switch_mode(request, "local_codex")

    @app.post("/api/auth/logout")
    def logout(request: Request) -> dict:
        current = session(request)
        rotate(request)
        try:
            auth.logout(current)
        except AuthError as exc:
            return dict(auth_status(request), warning=str(exc))
        return auth_status(request)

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
        for record in uploads.values():
            prediction = record["prediction"]
            if prediction and prediction["contender_id"] not in raw:
                raw.append(prediction["contender_id"])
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

    def _sample_reports():
        return sorted(_ordered_contenders({}), key=lambda n: (n != SHOWCASE_REPORT, not n.startswith("c4_veritas_v2")))

    def _usable_sample(name, pred):
        return (name == SHOWCASE_REPORT or pred.get("decision")) and not pred.get("refused") and not pred.get("error")

    _samples_cache: list[dict] | None = None

    def _samples_fingerprint() -> str:
        import hashlib as _hashlib

        h = _hashlib.sha256()
        for folder in (manifests_dir, reports_dir / "predictions"):
            if folder.is_dir():
                for f in sorted(folder.glob("*.json")):
                    st = f.stat()
                    h.update(f"{f.name}:{st.st_size}:{st.st_mtime_ns}\n".encode())
        return h.hexdigest()[:24]

    def _curated_samples() -> list[dict]:
        nonlocal _samples_cache
        if _samples_cache is None:
            cache_file = cache_dir / "curated_samples_v1.json"
            fp = _samples_fingerprint()
            try:
                if cache_file.is_file():
                    cached = json.loads(cache_file.read_text(encoding="utf-8"))
                    if isinstance(cached, dict) and cached.get("fingerprint") == fp and isinstance(cached.get("samples"), list):
                        _samples_cache = cached["samples"]
                        return _samples_cache
            except (OSError, ValueError):
                pass
            predictions = {}
            for name in _sample_reports():
                for cid, pred in _load_predictions(name).items():
                    if _usable_sample(name, pred):
                        predictions.setdefault(cid, pred)
            _samples_cache = build_curated_samples(
                _load_clips_map({}), predictions, artifacts_dir, reports_dir=reports_dir
            )
            try:
                cache_dir.mkdir(parents=True, exist_ok=True)
                cache_file.write_text(
                    json.dumps({"fingerprint": fp, "samples": _samples_cache}, ensure_ascii=False),
                    encoding="utf-8",
                )
            except OSError:
                pass
        return _samples_cache

    @app.get("/", response_class=HTMLResponse)
    @app.get("/case/{slug}", response_class=HTMLResponse)
    def index(request: Request, slug: str | None = None) -> HTMLResponse:
        public = STATIC_DIR / "public" / "index.html"
        if not public.is_file():
            return research()
        html = public.read_text(encoding="utf-8")
        if "</head>" not in html:
            return HTMLResponse(html)
        alternate = '<link rel="alternate" href="/research" title="VERITAS Forensic Workbench">'
        safe_samples = json.dumps(_curated_samples(), ensure_ascii=False).replace("</", "<\\/")
        safe_auth = json.dumps(auth_status(request), ensure_ascii=False).replace("</", "<\\/")
        hydration = (
            f'<script id="initial-samples" type="application/json">{safe_samples}</script>\n'
            f'<script id="initial-auth" type="application/json">{safe_auth}</script>'
        )
        if slug:
            safe_slug = json.dumps(slug, ensure_ascii=False).replace("</", "<\\/")
            hydration += f'\n<script id="initial-case" type="application/json">{safe_slug}</script>'
        return HTMLResponse(html.replace("</head>", f"{alternate}\n{hydration}\n</head>", 1))

    @app.get("/site.webmanifest", include_in_schema=False)
    def manifest() -> FileResponse:
        return FileResponse(STATIC_DIR / "public" / "site.webmanifest", media_type="application/manifest+json")

    @app.get("/favicon.svg", include_in_schema=False)
    def favicon() -> FileResponse:
        return FileResponse(STATIC_DIR / "public" / "favicon.svg", media_type="image/svg+xml")

    @app.get("/license.txt", include_in_schema=False)
    def license_text() -> FileResponse:
        return FileResponse(PROJECT_ROOT / "LICENSE", media_type="text/plain")

    @app.get("/research", response_class=HTMLResponse)
    def research() -> HTMLResponse:
        idx_file = STATIC_DIR / "index.html"
        if not idx_file.exists():
            raise HTTPException(status_code=404, detail="Workbench UI not found")
        return HTMLResponse(idx_file.read_text(encoding="utf-8"))

    @app.get("/api/samples")
    def samples() -> list[dict]:
        return _curated_samples()

    @app.get("/api/status")
    def get_status(request: Request) -> dict[str, Any]:
        day0 = {}
        day0_path = reports_dir / "day0_probe_report.json"
        if day0_path.exists():
            day0 = json.loads(day0_path.read_text(encoding="utf-8"))
        uploads = jobs.load_completed_upload_records(owner(request))
        contenders = _ordered_contenders(uploads)
        clips = _load_clips_map(uploads)
        return {
            "codex_cli_available": find_codex_binary() is not None,
            "live_engine": f"codex exec ({ASTRA_MODEL_ID})",
            "n_user_uploads": sum(not (r["is_baseline"] or r["is_prior"]) for r in uploads.values()),
            "lawful_use_notice": LAWFUL_USE_NOTICE,
            "n_clips": len(clips),
            "n_speakers": len({c.speaker_id for c in clips.values()}),
            "datasets": sorted({c.dataset for c in clips.values()}),
            "contenders_available": contenders,
            "default_contender": contenders[0] if contenders else None,
            "openai_key_present": bool(os.environ.get("OPENAI_API_KEY")),
            "day0_probe": day0,
        }

    @app.post("/api/media/resolve")
    def resolve_media(body: dict) -> dict:
        raw_url = body.get("url")
        if not isinstance(raw_url, str) or not 1 <= len(raw_url.strip()) <= 2048:
            raise HTTPException(400, "Paste a public video link to preview.")
        try:
            resolved = resolve_video_link(
                raw_url.strip(), max_bytes=LOCAL_MAX_LINK_BYTES, allow_ytdlp=bool(shutil.which("yt-dlp")),
                transport=receipts_transport,
            )
        except VideoLinkError as exc:
            raise HTTPException(exc.status_code, str(exc)) from None
        thumb = fetch_thumbnail_data_url(resolved.thumbnail_url, transport=receipts_transport)
        return {
            "provider": resolved.provider,
            "provider_label": resolved.provider_label,
            "source_url": resolved.source_url,
            "playable_url": resolved.media_url,
            "filename": resolved.filename,
            "speaker": resolved.speaker,
            "title": resolved.title,
            "caption_text": resolved.caption_text,
            "duration_seconds": resolved.duration_seconds,
            "thumbnail_data_url": thumb,
        }

    @app.post("/api/receipts/lookup")
    def lookup(body: dict) -> dict:
        source, query, limit = body.get("source"), body.get("query"), body.get("limit", 6)
        if not isinstance(source, str) or source not in RECORD_SOURCES:
            raise HTTPException(400, "Choose a supported public record source.")
        if not isinstance(query, str) or not query.strip():
            raise HTTPException(400, "Enter a search term.")
        if type(limit) is not int or not 1 <= limit <= 100:
            raise HTTPException(400, "Choose between 1 and 100 records.")
        query = query.strip()
        if source == "usaspending_agency" and not re.fullmatch(r"[0-9]{3,4}", query):
            raise HTTPException(400, "Enter a three- or four-digit agency code.")
        try:
            result = RECORD_SOURCES[source](query, limit=limit, transport=receipts_transport)
            receipts, diagnostic = result if isinstance(result, tuple) else (result, None)
            return {"receipts": [r.model_dump(mode="json") for r in receipts], "diagnostic": diagnostic}
        except RECORD_ERRORS:
            raise HTTPException(502, "The public records service is unavailable. Try again later.") from None

    @app.post("/api/analyze/upload", status_code=202)
    def upload(
        request: Request,
        video: Optional[UploadFile] = None,
        video_url: str = Form(""),
        baseline_video: Optional[UploadFile] = None,
        domain: str = Form("interview_statement"),
        speaker_label: str = Form("uploaded_speaker"),
        notes: str = Form(""),
        question_context: str = Form(""),
        analysis_mode: str = Form("auto"),
        model: str = Form("auto"),
        receipts_text: str = Form(""),
        prior_video: Optional[UploadFile] = None,
        enable_public_records: bool = Form(False),
        public_record_query: str = Form(""),
    ) -> dict:
        runner = None
        job_owner = owner(request)
        if live_runner_fn is None:
            current = session(request)
            with current.lock:
                mode = auth_status(request)["mode"]
                generation = current.generation
                if mode in ("chatgpt_oauth", "api_key"):
                    job_owner = current.owner
                    try:
                        auth.bearer(current, generation)
                    except AUTH_ERRORS:
                        needs_plan = not current.plan_sharing_enabled
                        return JSONResponse({
                            "detail": "Reconnect ChatGPT and allow plan usage, or add an OpenAI API key.",
                            "error_code": "plan_sharing_required" if needs_plan else "auth_required",
                        }, 403 if needs_plan else 401)
                    runner = _account_runner(lambda: auth.bearer(current, generation), api_key=mode == "api_key",
                                             model=model, transport=openai_transport, has_prior=prior_video is not None)
                elif mode != "local_codex":
                    return JSONResponse({
                        "detail": "Connect your ChatGPT account or add an OpenAI API key to analyze your video.",
                        "error_code": "auth_required",
                    }, 401)
        if video is None or not video.filename:
            if not video_url.strip():
                raise HTTPException(status_code=400, detail="Paste a video link or choose a video file.")
            try:
                downloaded = download_video_link(
                    video_url.strip(), max_bytes=LOCAL_MAX_LINK_BYTES, allow_ytdlp=True,
                    include_thumbnail=False, transport=receipts_transport,
                )
            except VideoLinkError as exc:
                raise HTTPException(status_code=exc.status_code, detail=str(exc)) from None
            video = UploadFile(file=io.BytesIO(downloaded.data), filename=downloaded.filename)
            if (not speaker_label or speaker_label == "uploaded_speaker") and downloaded.resolved.speaker:
                speaker_label = downloaded.resolved.speaker[:160]
            if not notes.strip() and downloaded.resolved.caption_text:
                notes = downloaded.resolved.caption_text[:4000]
        try:
            return jobs.submit(video, baseline_video, domain, speaker_label, notes, analysis_mode,
                               question_context=question_context, runner_fn=runner, owner=job_owner,
                               receipts_text=receipts_text, prior_video=prior_video,
                               enable_public_records=enable_public_records, public_record_query=public_record_query)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/analyze/jobs")
    def list_jobs(request: Request) -> list[dict]:
        return jobs.list_jobs(owner(request))

    @app.get("/api/analyze/jobs/{job_id}")
    def get_job(job_id: str, request: Request) -> dict:
        job = jobs.get_job(job_id, owner(request))
        if job is None:
            raise HTTPException(status_code=404, detail="Job not found")
        return job

    @app.delete("/api/analyze/jobs/{job_id}")
    def delete_job(job_id: str, request: Request) -> dict:
        result = jobs.cancel_or_delete_job(job_id, owner(request))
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
        request: Request,
        contender_id: Optional[str] = Query(default=None),
        dataset: Optional[str] = Query(default=None),
        tier: Optional[str] = Query(default=None),
    ) -> list[dict[str, Any]]:
        uploads = jobs.load_completed_upload_records(owner(request))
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
        request: Request,
        contender_id: Optional[str] = Query(default=None),
    ) -> dict[str, Any]:
        uploads = jobs.load_completed_upload_records(owner(request))
        clips_map = _load_clips_map(uploads)
        is_sample = clip_id.startswith("sample-")
        if is_sample:
            clip_id = next((cid for cid in clips_map if sample_id(cid) == clip_id), clip_id)
        clip = clips_map.get(clip_id)
        if clip is None:
            raise HTTPException(status_code=404, detail=f"Clip {clip_id} not found")

        preds_dir = reports_dir / "predictions"
        all_contender_preds: dict[str, Any] = {}
        record = uploads.get(clip_id)
        sample_read = None
        if record:
            if record["prediction"]:
                all_contender_preds[record["prediction"]["contender_id"]] = record["prediction"]
        elif preds_dir.exists():
            for pfile in sorted(preds_dir.glob("*.json")):
                pmap = _load_predictions(pfile.stem)
                if clip_id in pmap:
                    all_contender_preds[pfile.stem] = pmap[clip_id]

        selected_pred = None
        if is_sample and contender_id is None:
            contender_id = next((name for name in _sample_reports() if name in all_contender_preds
                                 and _usable_sample(name, all_contender_preds[name])), None)
            # The gallery has already scanned the exact published prediction.
            # An explicitly selected comparison still gets its own review.
            sample_read = next((s["consumer_read"] for s in _curated_samples()
                                if s["clip_id"] == sample_id(clip_id)), None)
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
            "consumer_read": sample_read or translate_prediction_to_consumer_read(
                clip_data, selected_pred, telemetry, bool(ref_ids), artifacts_dir=artifacts_dir, reports_dir=reports_dir,
            ) if selected_pred else None,
            "available_predictions": [c["contender_id"] for c in contender_comparison],
            "contender_comparison": contender_comparison,
            "reference_clips": reference_clips,
            "local_telemetry": telemetry,
        }

    @app.get("/api/clips/{clip_id}/evidence.json")
    def evidence(clip_id: str, request: Request) -> JSONResponse:
        detail = get_clip_detail(clip_id, request, contender_id=None)
        return evidence_download(clip_id, detail)

    @app.get("/api/clips/{clip_id}/receipt-card")
    def receipt_card(clip_id: str, request: Request) -> ReceiptCard:
        if clip_id.startswith("sample-"):
            sample = next((s for s in _curated_samples() if s["clip_id"] == clip_id), None)
            if sample:
                return ReceiptCard.model_validate(sample["consumer_read"]["receipt_card"])
        elif clip_id.startswith("upload_"):
            current_owner = owner(request)
            record = jobs.load_completed_upload_records(current_owner).get(clip_id)
            if record and record["owner"] == current_owner and record["receipt_card"]:
                return ReceiptCard.model_validate(record["receipt_card"])
        raise HTTPException(404, "Receipt card not found")

    @app.get("/api/clips/{clip_id}/receipt-card.png", response_class=Response)
    def receipt_card_png(clip_id: str, request: Request) -> Response:
        return Response(render_receipt_card_png(receipt_card(clip_id, request)), media_type="image/png")

    @app.get("/api/video/{clip_id}")
    def stream_video(clip_id: str, request: Request) -> FileResponse:
        try:
            vpath = jobs.video_path(clip_id, owner(request))
        except (ValueError, OSError, RuntimeError) as exc:
            raise HTTPException(status_code=403, detail="Invalid upload storage path") from exc
        if vpath is None:
            clips = _load_clips_map({})
            clip = clips.get(clip_id)
            if clip_id.startswith("sample-"):
                clip = next((c for cid, c in clips.items() if sample_id(cid) == clip_id), None)
            if clip is None:
                raise HTTPException(status_code=404, detail="Clip not found")
            vpath = Path(clip.video_path)
        if not vpath.is_file():
            raise HTTPException(status_code=404, detail="Video file missing on disk")
        return FileResponse(str(vpath), media_type="video/mp4")

    @app.get("/api/artifact")
    def get_artifact_image(request: Request, path: str = Query(...)) -> FileResponse:
        """Serve verified cue crop thumbnails strictly inside project artifacts_dir."""
        root_allowed = artifacts_dir.resolve()
        try:
            if path.startswith("~"):
                path = bytes.fromhex(path[1:]).decode()
            p = Path(path)
            if ".." in p.parts or (p.drive and not p.is_absolute()) or p.drive.startswith("\\\\"):
                raise ValueError
            resolved = (root_allowed / p).resolve()
            if not p.is_absolute() and not resolved.is_file():
                project_path = (PROJECT_ROOT / p).resolve()
                if project_path.is_relative_to(root_allowed):
                    resolved = project_path
            relative = resolved.relative_to(root_allowed)
        except (ValueError, OSError, RuntimeError):
            raise HTTPException(status_code=403, detail="Artifact path outside allowed artifacts directory")
        if (len(relative.parts) >= 2 and relative.parts[0].lower() == "uploads"
                and relative.parts[1] not in jobs.load_completed_upload_records(owner(request))):
            raise HTTPException(status_code=404, detail="Artifact image not found")
        if not resolved.is_file() or resolved.suffix.lower() not in (".jpg", ".jpeg", ".png", ".webp"):
            raise HTTPException(status_code=404, detail="Artifact image not found")
        return FileResponse(str(resolved))

    def _local_mcp() -> GlassHouseMCPServer:
        from veritas.mcp_cli import _save_local_receipt_png, local_transcribe_and_scan

        def _fetch_rec(source: str, query: str, limit: int):
            res = RECORD_SOURCES[source](query, limit=limit, transport=receipts_transport)
            return res[0] if isinstance(res, tuple) else res

        return GlassHouseMCPServer(
            local_mode=True,
            samples_loader=_curated_samples,
            leaderboard_loader=get_leaderboard,
            record_fetcher=_fetch_rec,
            local_video_scanner=local_transcribe_and_scan,
            png_saver=_save_local_receipt_png,
            transport=receipts_transport,
        )

    @app.get("/api/mcp")
    def local_mcp_get(request: Request):
        if not _loopback(request):
            raise HTTPException(403, "Local MCP is available on loopback only.")
        return Response(status_code=405, headers={"Allow": "POST"})

    @app.post("/api/mcp")
    async def local_mcp_post(request: Request):
        if not _loopback(request):
            raise HTTPException(403, "Local MCP is available on loopback only.")
        raw = await request.body()
        if len(raw) > 256 * 1024:
            return JSONResponse(
                {"jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "Request body too large."}},
                status_code=413,
            )
        try:
            payload = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            return JSONResponse(
                {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Invalid JSON payload."}},
                status_code=400,
            )
        server = _local_mcp()
        if isinstance(payload, list):
            replies = await run_in_threadpool(lambda: [r for item in payload if (r := server.handle_message(item)) is not None])
            return Response(status_code=202) if not replies else JSONResponse(replies)
        reply = await run_in_threadpool(server.handle_message, payload)
        return Response(status_code=202) if reply is None else JSONResponse(reply)

    return app


app = create_app()
