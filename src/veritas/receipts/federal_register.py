"""Keyless searches of the official Federal Register document index."""

import os
import re

import httpx
from pydantic import HttpUrl, TypeAdapter, ValidationError

from . import _request_json
from .edgar import DEFAULT_USER_AGENT, _FilingText
from .models import ReceiptItem

_DOCUMENTS = "https://www.federalregister.gov/api/v1/documents.json"
_ALLOWED_HOSTS = {"www.federalregister.gov", "federalregister.gov", "www.govinfo.gov", "govinfo.gov"}
_MAX_EXCERPT_CHARS = 2_400
_URL = TypeAdapter(HttpUrl)


def _https(value: object) -> str | None:
    if not isinstance(value, str) or not value.isprintable():
        return None
    if not re.fullmatch(r"""https://(?!/)[^\s<>"'\\]+""", value, re.IGNORECASE):
        return None
    try:
        url = _URL.validate_python(value, strict=True)
    except ValidationError:
        return None
    host = (url.host or "").lower()
    if (url.scheme == "https" and host in _ALLOWED_HOSTS
            and url.username is None and url.password is None and url.port != 0):
        return value
    return None


def _text(value: object) -> str:
    if not isinstance(value, str):
        return ""
    # Search highlights can also arrive as entity-encoded markup.
    for _ in range(2):
        if "<" not in value and "&" not in value:
            break
        parser = _FilingText()
        try:
            parser.feed(value)
            parser.close()
        except AssertionError:  # HTMLParser can reject malformed marked sections.
            return ""
        value = "".join(parser.parts)
        if not re.search(r"<[A-Za-z!/?]", value):
            break
    else:
        return ""
    printable = "".join(c if c.isprintable() else " " for c in value)
    return " ".join(printable.split())


def _values(value: object) -> list:
    return value if isinstance(value, list) else [value]


def fetch_federal_register_receipts(
    query: str, *, limit: int = 6, user_agent: str | None = None,
    timeout: float = 15.0, transport: httpx.BaseTransport | None = None,
) -> list[ReceiptItem]:
    """Return the most relevant documents with their original publication dates."""
    query = query.strip()
    if not query or limit <= 0:
        return []
    limit = min(limit, 100)
    data = _request_json(
        "Federal Register", _DOCUMENTS, transport=transport, timeout=timeout,
        params={"conditions[term]": query, "per_page": limit, "order": "relevance"},
        headers={"User-Agent": user_agent or os.getenv("SEC_USER_AGENT") or DEFAULT_USER_AGENT},
    )
    results = data.get("results")
    if not isinstance(results, list):
        raise RuntimeError("Federal Register returned an unexpected response")

    receipts = []
    used = set()
    for row in results:
        if not isinstance(row, dict) or not (number := _text(row.get("document_number"))):
            continue
        slug = re.sub(r"[^A-Za-z0-9_-]+", "_", number).strip("_-") or "document"
        receipt_id = f"fedreg_{slug}"
        suffix = 2
        while receipt_id in used:
            receipt_id = f"fedreg_{slug}_{suffix}"
            suffix += 1
        used.add(receipt_id)

        agencies = []
        for agency in _values(row.get("agencies")):
            if isinstance(agency, dict):
                agency = agency.get("name") or agency.get("raw_name")
            if name := _text(agency):
                agencies.append(name)
        title = _text(row.get("title")) or f"Federal Register Doc. {number}"
        kind = _text(row.get("type")) or None
        published = _text(row.get("publication_date")) or None
        effective = _text(row.get("effective_on")) or None
        citation = ["Federal Register", ", ".join(agencies), kind, f"Doc. {number}", published]
        excerpt = [_text(row.get("abstract"))]
        excerpt.extend(_text(part) for part in _values(row.get("excerpts")))
        if effective:
            excerpt.append(f"Effective on {effective}.")
        dockets = [text for item in _values(row.get("docket_ids")) if (text := _text(item))]
        if dockets:
            excerpt.append(f"Docket IDs: {', '.join(dockets)}.")

        joined_excerpt = " ".join(part for part in excerpt if part)
        if len(joined_excerpt) > _MAX_EXCERPT_CHARS:
            joined_excerpt = joined_excerpt[:_MAX_EXCERPT_CHARS - 1].rsplit(" ", 1)[0].rstrip() + "…"
        receipts.append(ReceiptItem(
            receipt_id=receipt_id, source_type="public_record",
            title=title[:240].rstrip(),
            citation=" · ".join(part for part in citation if part),
            url=_https(row.get("html_url")), excerpt=joined_excerpt,
            period_or_date=published,
            metadata={"document_number": number, "document_type": kind, "agencies": agencies,
                      "pdf_url": _https(row.get("pdf_url")), "effective_on": effective},
        ))
        if len(receipts) == limit:
            break
    return receipts
