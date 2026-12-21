"""Headless Model Context Protocol (MCP) server for Glass House.

Shared verbatim between:
  - Hosted Streamable HTTP MCP at https://glass-house.app/api/mcp (zero install, zero API key)
  - Local stdio MCP via `uv run glass-house-mcp` (adds yt-dlp, offline faster-whisper, 30fps face/voice scan)

Zero LLM calls or API keys happen inside this server: the user's host AI client (ChatGPT,
Codex, Cursor, Antigravity) supplies the reasoning on the plan the user already pays for, while
Glass House provides deterministic .gov public-record retrieval, SSRF-safe video link resolution,
citation-locked 4-channel scoring, steel-man enforcement, and 1200x675 Receipt Card rendering.
"""

from __future__ import annotations

import base64
import json
import re
from pathlib import Path
from typing import Any, Callable
from unicodedata import category

import httpx

from .bls import fetch_bls_economy_receipts
from .edgar import fetch_sec_receipts
from .fda import fetch_fda_enforcement_receipts
from .federal_register import fetch_federal_register_receipts
from .models import ClaimReceiptAudit, ReceiptItem
from .parser import parse_user_receipts
from .sue_engine import (
    build_receipt_card,
    enforce_steel_man_invariant,
    render_receipt_card_png,
    verify_receipt_citations,
)
from .treasury import fetch_treasury_fiscal_receipts
from .usaspending import fetch_agency_budget_receipts, fetch_award_receipts
from .video_links import CLOUD_MAX_LINK_BYTES, VideoLinkError, resolve_video_link

SUPPORTED_PROTOCOLS = ("2025-06-18", "2025-03-26", "2024-11-05")
SERVER_INFO = {"name": "glass-house", "version": "1.0.0"}
SERVER_INSTRUCTIONS = (
    "Glass House checks statements on video against official U.S. government records (SEC EDGAR, "
    "USAspending, Federal Register, U.S. Treasury Fiscal Data, Bureau of Labor Statistics, and openFDA), "
    "enforces a strongest-benign-reading invariant, and produces SHA-256 verifiable receipt cards. "
    "Workflow: (1) inspect or transcribe the video via resolve_video_link (or transcribe_and_scan_video "
    "in local mode), (2) fetch primary .gov filings via search_public_records, and (3) pass verbatim "
    "quotes + matched receipt_ids to verify_and_score_claims to lock citations, compute the bounded "
    "4-channel confidence score, and render a 1200x675 Receipt Card PNG + share_card_url."
)

_VERDICTS = ("matches", "contradicts", "qualified_or_omitted", "dodged", "unverifiable")
_VERDICT_LABELS = {
    "matches": "Matches record",
    "contradicts": "Conflicts with record",
    "qualified_or_omitted": "Qualified or omitted",
    "dodged": "Dodged the question",
    "unverifiable": "Needs a receipt",
}


def _strip_controls(text: str) -> str:
    return "".join(c for c in text if c in "\n\t " or category(c) not in {"Cc", "Cf", "Cs"})


def _jsonrpc_error(req_id: Any, code: int, message: str) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": message}}


def _tool_result(
    payload: dict[str, Any],
    *,
    is_error: bool = False,
    png_bytes: bytes | None = None,
    images: list[tuple[bytes, str]] | None = None,
) -> dict[str, Any]:
    content: list[dict[str, Any]] = [
        {"type": "text", "text": json.dumps(payload, ensure_ascii=False, indent=2)}
    ]
    if png_bytes:
        content.append({
            "type": "image",
            "data": base64.b64encode(png_bytes).decode("ascii"),
            "mimeType": "image/png",
        })
    for img_bytes, mime in images or ():
        content.append({
            "type": "image",
            "data": base64.b64encode(img_bytes).decode("ascii"),
            "mimeType": mime,
        })
    return {"content": content, "structuredContent": payload, "isError": is_error}


def build_share_card_url(card_dump: dict[str, Any], *, site: str = "https://glass-house.app") -> str:
    """Encode a compact, stateless, self-contained interactive Receipt Card link (zero DB)."""
    dc = card_dump.get("deception_confidence") or {}
    compact = {
        "s": str(card_dump.get("speaker") or "")[:120],
        "e": str(card_dump.get("event_title") or "")[:140],
        "q": str(card_dump.get("quote_on_tape") or "")[:360],
        "t": str(card_dump.get("quote_timestamp_label") or "")[:32],
        "v": str(card_dump.get("verdict_stamp") or "")[:40],
        "c": str(card_dump.get("primary_citation") or "")[:220],
        "u": str(card_dump.get("primary_url") or "")[:400],
        "b": str(card_dump.get("benign_counter_read") or "")[:360],
        "f": str(card_dump.get("sharpest_follow_up") or "")[:260],
        "h": str(card_dump.get("repro_hash") or "")[:64],
        "p": dc.get("score_pct"),
        "k": str(dc.get("band") or "")[:24],
    }
    raw = json.dumps(compact, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    encoded = base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")
    return f"{site.rstrip('/')}/#card={encoded}"


class GlassHouseMCPServer:
    """Stateless JSON-RPC 2.0 MCP engine usable over Streamable HTTP or local stdio."""

    def __init__(
        self,
        *,
        local_mode: bool = False,
        samples_loader: Callable[[], list[dict[str, Any]]] | None = None,
        leaderboard_loader: Callable[[], dict[str, Any]] | None = None,
        record_fetcher: Callable[[str, str, int], list[ReceiptItem]] | None = None,
        local_video_scanner: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
        png_saver: Callable[[str, str, bytes], str] | None = None,
        transport: httpx.BaseTransport | None = None,
    ):
        self.local_mode = local_mode
        self._samples_loader = samples_loader
        self._leaderboard_loader = leaderboard_loader
        self._record_fetcher = record_fetcher
        self._local_video_scanner = local_video_scanner
        self._png_saver = png_saver
        self._transport = transport

    def _allowed_sources(self) -> list[str]:
        base = [
            "sec_edgar",
            "usaspending_awards",
            "usaspending_agency",
            "federal_register",
            "treasury_fiscal",
            "bls_economy",
            "fda_enforcement",
        ]
        if self.local_mode:
            base.extend(["congress", "fec"])
        return base

    def _fetch_records(self, source: str, query: str, limit: int) -> list[ReceiptItem]:
        if self._record_fetcher is not None:
            return self._record_fetcher(source, query, limit)
        if source == "sec_edgar":
            return fetch_sec_receipts(query, limit=limit, transport=self._transport)
        if source == "usaspending_awards":
            return fetch_award_receipts(query, limit=limit, transport=self._transport)
        if source == "usaspending_agency":
            return fetch_agency_budget_receipts(query, limit=limit, transport=self._transport)
        if source == "federal_register":
            return fetch_federal_register_receipts(query, limit=limit, transport=self._transport)
        if source == "treasury_fiscal":
            return fetch_treasury_fiscal_receipts(query, limit=limit, transport=self._transport)
        if source == "bls_economy":
            return fetch_bls_economy_receipts(query, limit=limit, transport=self._transport)
        if source == "fda_enforcement":
            return fetch_fda_enforcement_receipts(query, limit=limit, transport=self._transport)
        raise ValueError(f"Unsupported public record source: {source}")

    def tools(self) -> list[dict[str, Any]]:
        sources = self._allowed_sources()
        items: list[dict[str, Any]] = [
            {
                "name": "search_public_records",
                "description": (
                    "Search official U.S. government public-record databases without an API key: "
                    "SEC EDGAR (10-K/10-Q/8-K Exhibit 99.1 earnings releases & XBRL free cash flow), "
                    "USAspending federal contracts/awards or agency budgets, Federal Register rules, "
                    "U.S. Treasury Fiscal Data (national debt, Monthly Treasury Statement deficit/surplus, interest rates), "
                    "Bureau of Labor Statistics (CPI inflation, unemployment, nonfarm payrolls, wages), "
                    "and openFDA (Class I/II/III drug, medical device, and food recalls)."
                ),
                "inputSchema": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "source": {
                            "type": "string",
                            "enum": sources,
                            "description": "Official public record connector to query.",
                        },
                        "query": {
                            "type": "string",
                            "minLength": 1,
                            "maxLength": 200,
                            "description": "Company name/ticker/CIK (for sec_edgar), contractor/topic keyword, or 3-4 digit agency code (for usaspending_agency).",
                        },
                        "limit": {
                            "type": "integer",
                            "minimum": 1,
                            "maximum": 20,
                            "default": 6,
                            "description": "Maximum number of primary records to return (1-20).",
                        },
                    },
                    "required": ["source", "query"],
                },
                "annotations": {"readOnlyHint": True, "openWorldHint": True},
            },
            {
                "name": "resolve_video_link",
                "description": (
                    "Resolve a public X (Twitter), Bluesky, YouTube, or direct MP4/WebM video link "
                    "into SSRF-verified metadata: speaker, title, post caption, duration, playable URL, "
                    "and keyless timestamped English captions/transcript for public YouTube videos."
                ),
                "inputSchema": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "url": {
                            "type": "string",
                            "minLength": 8,
                            "maxLength": 2048,
                            "description": "Public https:// URL to an X post, Bluesky post, YouTube video, or direct MP4/WebM clip.",
                        },
                    },
                    "required": ["url"],
                },
                "annotations": {"readOnlyHint": True, "openWorldHint": True},
            },
            {
                "name": "verify_and_score_claims",
                "description": (
                    "Run Glass House's deterministic citation-verification, steel-man counter-reading, "
                    "wording-tell scan, bounded 4-channel confidence engine, and optional 1200x675 "
                    "Obsidian Receipt Card PNG renderer. Zero LLM calls — enforces all hard invariants mechanically."
                ),
                "inputSchema": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "speaker": {
                            "type": "string",
                            "minLength": 1,
                            "maxLength": 160,
                            "description": "Speaker name or label.",
                        },
                        "event_title": {
                            "type": "string",
                            "maxLength": 200,
                            "default": "Checked video",
                            "description": "Short title for the hearing, interview, or clip.",
                        },
                        "transcript": {
                            "type": "string",
                            "maxLength": 40000,
                            "default": "",
                            "description": "Optional verbatim spoken transcript (used to verify claim quotes and scan wording tells).",
                        },
                        "question_context": {
                            "type": "string",
                            "maxLength": 4000,
                            "default": "",
                            "description": "Optional question asked on camera.",
                        },
                        "claims": {
                            "type": "array",
                            "minLength": 1,
                            "maxLength": 6,
                            "description": "1 to 6 material claims extracted from the speaker's statement.",
                            "items": {
                                "type": "object",
                                "additionalProperties": False,
                                "properties": {
                                    "claim_text": {"type": "string", "minLength": 4, "maxLength": 1000},
                                    "receipt_id": {"type": ["string", "null"], "default": None},
                                    "verdict": {"type": "string", "enum": list(_VERDICTS)},
                                    "explanation": {"type": "string", "minLength": 4, "maxLength": 1000},
                                    "benign_reading": {"type": "string", "maxLength": 1000, "default": ""},
                                    "video_start_s": {"type": "number", "minimum": 0, "default": 0},
                                    "video_end_s": {"type": "number", "minimum": 0, "default": 0},
                                },
                                "required": ["claim_text", "verdict", "explanation"],
                            },
                        },
                        "records": {
                            "type": "array",
                            "maxLength": 25,
                            "default": [],
                            "description": "Primary ReceiptItem objects returned by search_public_records.",
                            "items": {"type": "object"},
                        },
                        "receipts_text": {
                            "type": "string",
                            "maxLength": 30000,
                            "default": "",
                            "description": "Optional newline-separated pasted records (each line with quote, citation, and URL).",
                        },
                        "follow_up_question": {
                            "type": "string",
                            "maxLength": 500,
                            "default": "Which dated public filing or official record directly backs up that statement?",
                            "description": "One concise, neutral, record-anchored follow-up question.",
                        },
                        "behavioral_tells": {
                            "type": "array",
                            "maxLength": 20,
                            "default": [],
                            "description": "Optional behavioral tell scan items returned by transcribe_and_scan_video.",
                            "items": {"type": "object"},
                        },
                        "include_receipt_card_png": {
                            "type": "boolean",
                            "default": False,
                            "description": "When true, also returns the rendered 1200x675 Obsidian Receipt Card PNG as an image block.",
                        },
                    },
                    "required": ["speaker", "claims"],
                },
                "annotations": {"readOnlyHint": True, "openWorldHint": False},
            },
            {
                "name": "list_historical_cases",
                "description": (
                    "List the six curated historical public-record cases in Glass House (including the "
                    "Warren Buffett truthful control) with verdicts, confidence scores, and slugs."
                ),
                "inputSchema": {"type": "object", "additionalProperties": False, "properties": {}},
                "annotations": {"readOnlyHint": True, "openWorldHint": False},
            },
            {
                "name": "get_case_evidence",
                "description": (
                    "Fetch the full verified public-record evidence, claim audits, benign counter-readings, "
                    "and 4-channel confidence breakdown for a historical case by slug (e.g. 'james-clapper', "
                    "'warren-buffett', 'elizabeth-holmes', 'sam-bankman-fried', 'dennis-muilenburg', 'tobacco-executives')."
                ),
                "inputSchema": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "slug": {
                            "type": "string",
                            "minLength": 2,
                            "maxLength": 80,
                            "description": "Case slug from list_historical_cases.",
                        },
                        "include_receipt_card_png": {
                            "type": "boolean",
                            "default": False,
                            "description": "When true, also returns the 1200x675 Receipt Card PNG.",
                        },
                    },
                    "required": ["slug"],
                },
                "annotations": {"readOnlyHint": True, "openWorldHint": False},
            },
        ]
        if self.local_mode and self._local_video_scanner is not None:
            items.insert(
                0,
                {
                    "name": "transcribe_and_scan_video",
                    "description": (
                        "Local-only multimodal tool: download or open a video (local MP4/MOV/WebM path OR public "
                        "X, Bluesky, YouTube, C-SPAN, or direct MP4 link), run offline faster-whisper verbatim "
                        "timestamped transcription + auto Q&A stimulus window detection + 30fps MediaPipe facial "
                        "tells + 100Hz vocal prosody + timestamped JPEG keyframes so vision models can see the video. "
                        "Zero API keys or cloud LLM costs."
                    ),
                    "inputSchema": {
                        "type": "object",
                        "additionalProperties": False,
                        "properties": {
                            "video_path": {
                                "type": "string",
                                "maxLength": 1024,
                                "description": "Absolute local path to an MP4, MOV, MKV, or WebM file.",
                            },
                            "video_url": {
                                "type": "string",
                                "maxLength": 2048,
                                "description": "Public https:// video link (X, Bluesky, YouTube, C-SPAN, or direct MP4/WebM).",
                            },
                            "question_context": {
                                "type": "string",
                                "maxLength": 4000,
                                "default": "",
                                "description": "Optional question asked on camera to anchor wording & timing checks.",
                            },
                            "include_keyframes": {
                                "type": "boolean",
                                "default": True,
                                "description": "When true, attaches up to 4 timestamped JPEG video frames as MCP image blocks.",
                            },
                        },
                    },
                    "annotations": {"readOnlyHint": True, "openWorldHint": True},
                },
            )
        return items

    def _list_samples(self) -> list[dict[str, Any]]:
        return self._samples_loader() if self._samples_loader else []

    def resources(self) -> list[dict[str, Any]]:
        out = [
            {
                "uri": "glasshouse://cases",
                "name": "Historical Public-Record Cases",
                "description": "Index of all six historical testimony and CEO Q&A cases with verdicts and scores.",
                "mimeType": "application/json",
            },
            {
                "uri": "glasshouse://leaderboard",
                "name": "Wave 3 Civic & Corporate Benchmark",
                "description": "Verified post-May 2026 benchmark metrics comparing pure behavioral detectors vs Glass House 4-channel scoring.",
                "mimeType": "application/json",
            },
        ]
        for sample in self._list_samples():
            slug = sample.get("slug")
            if slug:
                out.append({
                    "uri": f"glasshouse://cases/{slug}",
                    "name": f"{sample.get('speaker') or slug} — Case Evidence",
                    "description": str(sample.get("title") or slug),
                    "mimeType": "application/json",
                })
        return out

    def read_resource(self, uri: str) -> dict[str, Any]:
        if uri == "glasshouse://cases":
            summary = self._summarize_cases()
            return {"contents": [{"uri": uri, "mimeType": "application/json", "text": json.dumps(summary, ensure_ascii=False, indent=2)}]}
        if uri == "glasshouse://leaderboard":
            lb = self._leaderboard_loader() if self._leaderboard_loader else {}
            return {"contents": [{"uri": uri, "mimeType": "application/json", "text": json.dumps(lb, ensure_ascii=False, indent=2)}]}
        if uri.startswith("glasshouse://cases/"):
            slug = uri.removeprefix("glasshouse://cases/").strip("/")
            sample = next((s for s in self._list_samples() if s.get("slug") == slug), None)
            if sample is None:
                raise KeyError(f"Unknown case slug: {slug}")
            return {"contents": [{"uri": uri, "mimeType": "application/json", "text": json.dumps(sample, ensure_ascii=False, indent=2)}]}
        raise KeyError(f"Unknown resource URI: {uri}")

    def prompts(self) -> list[dict[str, Any]]:
        return [
            {
                "name": "audit_public_statement",
                "description": "End-to-end Glass House public-record accountability workflow using your host LLM plan (zero API keys).",
                "arguments": [
                    {"name": "video_or_statement", "description": "Public video URL, local video path, or verbatim quote/transcript to check.", "required": True},
                    {"name": "speaker", "description": "Speaker name or organization (optional).", "required": False},
                    {"name": "question_context", "description": "Question asked on camera (optional).", "required": False},
                ],
            }
        ]

    def get_prompt(self, name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        if name != "audit_public_statement":
            raise KeyError(f"Unknown prompt: {name}")
        args = arguments if isinstance(arguments, dict) else {}
        target = str(args.get("video_or_statement") or "").strip()
        speaker = str(args.get("speaker") or "").strip()
        question = str(args.get("question_context") or "").strip()
        step1 = (
            "1. If the input is a local file or video URL, call `transcribe_and_scan_video` (local mode) "
            "or `resolve_video_link` (remote mode) to obtain metadata, spoken transcript, and optional facial/voice tells."
            if self.local_mode
            else "1. If the input is a public video URL, call `resolve_video_link` to obtain speaker metadata and captions."
        )
        text = (
            "Run a Glass House public-record accountability audit with zero speculation about intent:\n"
            f"- Target: {target or '(provided by user)'}\n"
            f"- Speaker: {speaker or '(identify from video/context)'}\n"
            f"- Question asked: {question or '(optional)'}\n\n"
            f"{step1}\n"
            "2. Identify 1 to 4 concrete, verifiable factual claims made by the speaker and call `search_public_records` "
            "across relevant official .gov sources (`sec_edgar`, `usaspending_awards`, `usaspending_agency`, `federal_register`, `treasury_fiscal`, `bls_economy`, `fda_enforcement`).\n"
            "3. Call `verify_and_score_claims` with exact verbatim quotes (`claim_text`), matched `receipt_id`s from step 2, "
            "plain-English explanations, the strongest fair benign counter-reading (`benign_reading`), one sharp neutral "
            "`follow_up_question`, and `include_receipt_card_png: true`.\n"
            "4. Present the verified verdict, primary .gov citations, benign counter-reading, and Receipt Card clearly without accusing anyone of lying."
        )
        return {
            "description": "Glass House public-record audit protocol",
            "messages": [{"role": "user", "content": {"type": "text", "text": text}}],
        }

    def _summarize_cases(self) -> list[dict[str, Any]]:
        rows = []
        for s in self._list_samples():
            cr = s.get("consumer_read") or {}
            dc = cr.get("deception_confidence") or {}
            card = cr.get("receipt_card") or {}
            rows.append({
                "slug": s.get("slug"),
                "speaker": s.get("speaker"),
                "speaker_role": s.get("speaker_role"),
                "event_title": s.get("title"),
                "event_date": s.get("event_date"),
                "arena": s.get("arena"),
                "verdict_stamp": card.get("verdict_stamp"),
                "confidence_pct": dc.get("score_pct"),
                "confidence_band": dc.get("band"),
                "primary_citation": card.get("primary_citation"),
                "primary_url": card.get("primary_url"),
            })
        return rows

    def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        args = arguments if isinstance(arguments, dict) else {}
        if name == "search_public_records":
            source = str(args.get("source") or "").strip()
            query = _strip_controls(str(args.get("query") or "")).strip()
            raw_limit = args.get("limit", 6)
            if source not in self._allowed_sources():
                return _tool_result({"error": f"Choose one of: {', '.join(self._allowed_sources())}."}, is_error=True)
            if not 1 <= len(query) <= 200:
                return _tool_result({"error": "Provide a query between 1 and 200 characters."}, is_error=True)
            if type(raw_limit) is not int or not 1 <= raw_limit <= 20:
                return _tool_result({"error": "limit must be an integer between 1 and 20."}, is_error=True)
            if source == "usaspending_agency" and not re.fullmatch(r"[0-9]{3,4}", query):
                return _tool_result({"error": "usaspending_agency requires a 3- or 4-digit agency code."}, is_error=True)
            try:
                recs = self._fetch_records(source, query, raw_limit)
            except Exception:
                return _tool_result({"error": "The official public-records service was unavailable. Try again shortly."}, is_error=True)
            return _tool_result({
                "source": source,
                "query": query,
                "count": len(recs),
                "records": [r.model_dump(mode="json") for r in recs],
            })

        if name == "resolve_video_link":
            raw_url = str(args.get("url") or "").strip()
            if not raw_url:
                return _tool_result({"error": "Provide a public https:// video URL."}, is_error=True)
            try:
                resolved = resolve_video_link(
                    raw_url,
                    max_bytes=CLOUD_MAX_LINK_BYTES,
                    allow_youtube_direct=True,
                    transport=self._transport,
                )
            except VideoLinkError as exc:
                return _tool_result({"error": str(exc)}, is_error=True)
            out = {
                "provider": resolved.provider,
                "provider_label": resolved.provider_label,
                "source_url": resolved.source_url,
                "playable_url": resolved.media_url,
                "filename": resolved.filename,
                "speaker": resolved.speaker,
                "title": resolved.title,
                "caption_text": resolved.caption_text,
                "duration_seconds": resolved.duration_seconds,
                "thumbnail_url": resolved.thumbnail_url,
            }
            if resolved.transcript:
                out["transcript"] = resolved.transcript
                out["transcript_segments"] = list(resolved.transcript_segments)
            return _tool_result(out)

        if name == "transcribe_and_scan_video":
            if not self.local_mode or self._local_video_scanner is None:
                return _tool_result(
                    {"error": "transcribe_and_scan_video requires the local stdio MCP server (`uv run glass-house-mcp`)."},
                    is_error=True,
                )
            try:
                scan = self._local_video_scanner(args)
            except Exception as exc:
                return _tool_result({"error": str(exc)}, is_error=True)
            raw_frames = scan.pop("_keyframes_jpeg", None) if isinstance(scan, dict) else None
            images = [(fb, "image/jpeg") for fb in raw_frames] if isinstance(raw_frames, list) else None
            return _tool_result(scan, images=images)

        if name == "verify_and_score_claims":
            return self._verify_and_score(args)

        if name == "list_historical_cases":
            cases = self._summarize_cases()
            return _tool_result({"count": len(cases), "cases": cases})

        if name == "get_case_evidence":
            slug = str(args.get("slug") or "").strip().lower()
            sample = next((s for s in self._list_samples() if str(s.get("slug") or "").lower() == slug), None)
            if sample is None:
                available = [s.get("slug") for s in self._list_samples() if s.get("slug")]
                return _tool_result({"error": f"Unknown case slug '{slug}'. Available: {', '.join(available)}."}, is_error=True)
            png_bytes = None
            if bool(args.get("include_receipt_card_png")):
                card_data = (sample.get("consumer_read") or {}).get("receipt_card")
                if card_data:
                    from .models import ReceiptCard

                    png_bytes = render_receipt_card_png(ReceiptCard.model_validate(card_data))
            return _tool_result(sample, png_bytes=png_bytes)

        raise KeyError(f"Unknown tool: {name}")

    def _verify_and_score(self, args: dict[str, Any]) -> dict[str, Any]:
        speaker = _strip_controls(str(args.get("speaker") or "")).strip()[:160]
        event_title = _strip_controls(str(args.get("event_title") or "Checked video")).strip()[:200] or "Checked video"
        transcript = _strip_controls(str(args.get("transcript") or "")).strip()[:40000]
        raw_claims = args.get("claims")
        if not speaker or not isinstance(raw_claims, list) or not 1 <= len(raw_claims) <= 6:
            return _tool_result({"error": "Provide a speaker name and 1 to 6 claims."}, is_error=True)

        known: list[ReceiptItem] = []
        seen_ids: set[str] = set()
        raw_records = args.get("records")
        if isinstance(raw_records, list):
            for rec in raw_records[:25]:
                if not isinstance(rec, dict):
                    continue
                normalized = dict(rec)
                normalized.setdefault("title", normalized.get("citation") or normalized.get("receipt_id") or "Public record")
                try:
                    item = ReceiptItem.model_validate(normalized)
                except Exception:
                    continue
                if item.receipt_id not in seen_ids:
                    known.append(item)
                    seen_ids.add(item.receipt_id)
        raw_text = str(args.get("receipts_text") or "")
        if raw_text.strip():
            for item in parse_user_receipts(raw_text)[:25]:
                if item.receipt_id not in seen_ids:
                    known.append(item)
                    seen_ids.add(item.receipt_id)

        proposed: list[ClaimReceiptAudit] = []
        has_timestamps = False
        for row in raw_claims:
            if not isinstance(row, dict):
                return _tool_result({"error": "Each claim must be an object."}, is_error=True)
            verdict = str(row.get("verdict") or "unverifiable").strip()
            if verdict not in _VERDICTS:
                return _tool_result({"error": f"Invalid verdict '{verdict}'. Must be one of: {', '.join(_VERDICTS)}."}, is_error=True)
            claim_text = " ".join(_strip_controls(str(row.get("claim_text") or "")).split())
            explanation = " ".join(_strip_controls(str(row.get("explanation") or "")).split())
            benign = " ".join(_strip_controls(str(row.get("benign_reading") or "")).split())
            if len(claim_text) < 4 or len(explanation) < 4:
                return _tool_result({"error": "Each claim requires non-empty claim_text and explanation."}, is_error=True)
            start_s = max(0.0, float(row.get("video_start_s") or 0.0))
            end_s = max(start_s, float(row.get("video_end_s") or start_s))
            if start_s > 0.0 or end_s > 0.0:
                has_timestamps = True
            rid = row.get("receipt_id")
            rid_clean = str(rid).strip() if isinstance(rid, str) and rid.strip() else None
            proposed.append(ClaimReceiptAudit(
                claim_text=claim_text,
                receipt_id=rid_clean,
                verdict=verdict,  # type: ignore[arg-type]
                explanation=explanation,
                benign_reading=benign,
                video_start_s=start_s,
                video_end_s=end_s,
            ))

        checked, _ = verify_receipt_citations(proposed, known)
        for audit in checked:
            if audit.verdict == "unverifiable" and not audit.citation_verified:
                audit.explanation = "The attached records do not verify this statement."
        checked = enforce_steel_man_invariant(checked)

        behavioral_tells = args.get("behavioral_tells") if isinstance(args.get("behavioral_tells"), list) else []
        follow_up = _strip_controls(str(
            args.get("follow_up_question")
            or "Which dated public filing or official record directly backs up that statement?"
        )).strip()[:500]
        qa_turns = []
        if transcript:
            qa_turns = [{"start_s": 0.0, "end_s": 0.0, "speaker_role": "respondent", "text_summary": transcript}]

        consumer_read_arg: dict[str, Any] = {"sharpest_follow_up": follow_up}
        if behavioral_tells:
            consumer_read_arg["tells_scan"] = behavioral_tells

        card = build_receipt_card(
            {"clip_id": "mcp_audit", "speaker": speaker, "event_title": event_title, "transcript": transcript},
            {
                "receipt_audits": checked,
                "known_receipts": known,
                "qa_turns": qa_turns,
            },
            consumer_read_arg,
            timestamps_available=has_timestamps,
        )
        png_bytes = render_receipt_card_png(card) if bool(args.get("include_receipt_card_png")) else None
        card_dump = card.model_dump(mode="json")
        saved_path = None
        if png_bytes and self._png_saver is not None:
            try:
                saved_path = self._png_saver(speaker, str(card.repro_hash), png_bytes)
            except Exception:
                saved_path = None
        payload = {
            "speaker": speaker,
            "event_title": event_title,
            "receipt_card": card_dump,
            "share_card_url": build_share_card_url(card_dump),
            "deception_confidence": card.deception_confidence,
            "tells_scan": card.deception_confidence["tells_summary"]["items"],
            "receipt_audits": [
                {
                    "claim_text": row.claim_text,
                    "verdict": row.verdict,
                    "verdict_label": _VERDICT_LABELS[row.verdict],
                    "explanation": row.explanation,
                    "benign_reading": row.benign_reading,
                    "citation_verified": row.citation_verified,
                    "citation": row.receipt_citation,
                    "url": row.receipt_url,
                    "video_start_s": row.video_start_s,
                    "video_end_s": row.video_end_s,
                }
                for row in checked
            ],
            "known_receipts": [r.model_dump(mode="json", exclude={"metadata", "timestamp_s"}) for r in known],
            "follow_up_question": card.sharpest_follow_up,
        }
        if saved_path:
            payload["saved_png_path"] = saved_path
        return _tool_result(payload, png_bytes=png_bytes)

    def handle_message(self, message: Any) -> dict[str, Any] | None:
        """Process one JSON-RPC 2.0 MCP message. Returns None for notifications (no id)."""
        if not isinstance(message, dict) or message.get("jsonrpc") != "2.0":
            return _jsonrpc_error(None, -32600, "Invalid JSON-RPC 2.0 request.")
        method = message.get("method")
        has_id = "id" in message
        req_id = message.get("id")
        if not isinstance(method, str):
            return _jsonrpc_error(req_id, -32600, "Missing method.")
        if not has_id or method.startswith("notifications/"):
            return None
        params = message.get("params") if isinstance(message.get("params"), dict) else {}

        try:
            if method == "initialize":
                req_ver = str(params.get("protocolVersion") or "")
                version = req_ver if req_ver in SUPPORTED_PROTOCOLS else SUPPORTED_PROTOCOLS[1]
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "protocolVersion": version,
                        "capabilities": {
                            "tools": {"listChanged": False},
                            "resources": {"subscribe": False, "listChanged": False},
                            "prompts": {"listChanged": False},
                        },
                        "serverInfo": SERVER_INFO,
                        "instructions": SERVER_INSTRUCTIONS,
                    },
                }
            if method == "ping":
                return {"jsonrpc": "2.0", "id": req_id, "result": {}}
            if method == "tools/list":
                return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": self.tools()}}
            if method == "tools/call":
                tool_name = params.get("name")
                if not isinstance(tool_name, str):
                    return _jsonrpc_error(req_id, -32602, "Missing tool name.")
                result = self.call_tool(tool_name, params.get("arguments"))
                return {"jsonrpc": "2.0", "id": req_id, "result": result}
            if method == "resources/list":
                return {"jsonrpc": "2.0", "id": req_id, "result": {"resources": self.resources()}}
            if method == "resources/read":
                uri = params.get("uri")
                if not isinstance(uri, str):
                    return _jsonrpc_error(req_id, -32602, "Missing resource uri.")
                return {"jsonrpc": "2.0", "id": req_id, "result": self.read_resource(uri)}
            if method == "prompts/list":
                return {"jsonrpc": "2.0", "id": req_id, "result": {"prompts": self.prompts()}}
            if method == "prompts/get":
                pname = params.get("name")
                if not isinstance(pname, str):
                    return _jsonrpc_error(req_id, -32602, "Missing prompt name.")
                return {"jsonrpc": "2.0", "id": req_id, "result": self.get_prompt(pname, params.get("arguments"))}
            return _jsonrpc_error(req_id, -32601, f"Method not found: {method}")
        except KeyError as exc:
            return _jsonrpc_error(req_id, -32602, str(exc.args[0] if exc.args else exc))
        except Exception:
            return _jsonrpc_error(req_id, -32603, "Internal Glass House MCP error.")
