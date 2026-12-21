"""Portable evidence shared by the local workbench and the serverless API."""

import re
from urllib.parse import unquote, urlsplit

from fastapi import HTTPException
from fastapi.responses import JSONResponse


# Match local/private filesystem locators and workbench artifact endpoints without
# mangling normal SEC prose such as "Signed /s/ Jane Smith" or query parameters.
_LOCAL_PATH = re.compile(
    r"/api/artifact\?|\bfile:/|\\|(?<!\w)[a-z]:/|(?<!:)//[\w.-]|"
    r"(?<![\w./%-])(?:~|\.\.?)/[\w.-]|"
    r"(?<![\w./%-])/(?:Users|home|tmp|var|etc|opt|mnt|proc|private|Volumes|root|uploads)/[\w.-]|"
    r"(?<![\w./%-])uploads/[\w.-]+/[\w.-]",
    re.IGNORECASE,
)
_PUBLIC_CROP = re.compile(r"/media/artifacts/(?:[\w-]+/)*[\w-]+\.(?:jpg|jpeg|png|webp)", re.ASCII)


def _fully_unquote(value: str) -> str:
    prev = value
    for _ in range(4):
        decoded = unquote(prev)
        if decoded == prev:
            break
        prev = decoded
    return prev


def _safe_https_url(value: str) -> str | None:
    if not value or any(ch.isspace() or ord(ch) < 32 or ord(ch) == 127 for ch in value):
        return None
    if "\\" in value or "/api/artifact?" in _fully_unquote(value).lower():
        return None
    parts = urlsplit(value)
    if parts.scheme.lower() != "https" or not parts.hostname:
        return None
    if parts.username is not None or parts.password is not None:
        return None
    if parts.port == 0:
        return None
    return value


def portable_evidence(value, key: str = ""):
    """Copy the selected evidence without modifying cached samples or upload records."""
    if key == "crop_path":
        # Only a published crop is portable. Never embed a workbench artifact locator.
        return value if isinstance(value, str) and _PUBLIC_CROP.fullmatch(value) else None
    if isinstance(value, dict):
        return {name: portable_evidence(item, name) for name, item in value.items()}
    if isinstance(value, list):
        return [portable_evidence(item) for item in value]
    if isinstance(value, str):
        if key.endswith("url"):
            return _safe_https_url(value)
        if _LOCAL_PATH.search(_fully_unquote(value)):
            return "[local path removed]"
    return value


def evidence_download(clip_id: str, detail: dict) -> JSONResponse:
    """Export only the public reading of a clip already resolved for this request."""
    read = detail.get("consumer_read")
    if not read:
        raise HTTPException(404, "No evidence is available for this clip.")
    safe_id = re.sub(r"[^a-zA-Z0-9_-]+", "-", clip_id).strip("-")[:128] or "clip"
    payload = portable_evidence({
        "schema_version": "glass-house-evidence-v1",
        "license": "VFL-1.0",
        "clip_id": clip_id,
        "source_url": detail["clip"].get("source_url"),
        **{field: read[field] for field in (
            "speaker", "event_title", "event_date", "is_historical_showcase",
            "receipt_audits", "known_receipts", "receipt_card",
        )},
    })
    card = payload.get("receipt_card") or {}
    confidence = card.get("deception_confidence")
    payload["deception_confidence"] = confidence
    tells_summary = confidence.get("tells_summary") if isinstance(confidence, dict) else None
    payload["tells_scan"] = tells_summary.get("items", []) if isinstance(tells_summary, dict) else []
    return JSONResponse(payload, media_type="application/json", headers={
        "Content-Disposition": f'attachment; filename="{safe_id}-evidence.json"',
    })
