"""Portable evidence shared by the local workbench and the serverless API."""

import re
from urllib.parse import unquote

from fastapi import HTTPException
from fastapi.responses import JSONResponse


# Free text (including pasted receipts) can itself contain a local filename.
_LOCAL_PATH = re.compile(
    r"/api/artifact\?|\bfile:/|\\|(?<!\w)[a-z]:/|(?<!:)//[\w.-]|"
    r"(?<![\w./%-])(?:~|\.\.?)?/[\w.-]",
    re.IGNORECASE,
)
_PUBLIC_CROP = re.compile(r"/media/artifacts/(?:[\w-]+/)*[\w-]+\.(?:jpg|jpeg|png|webp)", re.ASCII)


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
        if key.endswith("url") and not re.match(r"https?://[^/\s?#]+", value, re.IGNORECASE):
            return None
        if _LOCAL_PATH.search(unquote(value)):
            return None if key.endswith("url") else "[local path removed]"
    return value


def evidence_download(clip_id: str, detail: dict) -> JSONResponse:
    """Export only the public reading of a clip already resolved for this request."""
    read = detail.get("consumer_read")
    if not read:
        raise HTTPException(404, "No evidence is available for this clip.")
    safe_id = re.sub(r"[^a-zA-Z0-9_-]+", "-", clip_id).strip("-")[:128] or "clip"
    payload = portable_evidence({
        "schema_version": "glass-house-evidence-v1",
        "license": "MIT",
        "clip_id": clip_id,
        "source_url": detail["clip"].get("source_url"),
        **{field: read[field] for field in (
            "speaker", "event_title", "event_date", "is_historical_showcase",
            "receipt_audits", "known_receipts", "receipt_card",
        )},
    })
    confidence = payload["receipt_card"]["deception_confidence"]
    payload["deception_confidence"] = confidence
    payload["tells_scan"] = confidence["tells_summary"]["items"]
    return JSONResponse(payload, media_type="application/json", headers={
        "Content-Disposition": f'attachment; filename="{safe_id}-evidence.json"',
    })
