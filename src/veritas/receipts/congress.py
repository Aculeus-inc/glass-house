"""Congress.gov and OpenFEC receipts, returned with an optional configuration diagnostic.

Explicit keys take precedence over service keys, then DATA_GOV_API_KEY. HTTP and
network failures raise RuntimeError without exposing the request URL or key.
"""

import os
import re

import httpx

from . import _request_json
from .models import ReceiptItem

_BILL_TYPES = {
    "HR": "house-bill", "S": "senate-bill",
    "HJRES": "house-joint-resolution", "SJRES": "senate-joint-resolution",
    "HCONRES": "house-concurrent-resolution", "SCONRES": "senate-concurrent-resolution",
    "HRES": "house-resolution", "SRES": "senate-resolution",
}


def _key(explicit: str | None, variable: str) -> str | None:
    for value in (explicit, os.getenv(variable), os.getenv("DATA_GOV_API_KEY")):
        if value and value.strip():
            return value.strip()
    return None


def _ordinal(number: int) -> str:
    suffix = "th" if 11 <= number % 100 <= 13 else {1: "st", 2: "nd", 3: "rd"}.get(number % 10, "th")
    return f"{number}{suffix}"


def fetch_congress_receipts(
    keyword: str = "", *, api_key: str | None = None, limit: int = 6,
    transport: httpx.BaseTransport | None = None,
) -> tuple[list[ReceiptItem], str | None]:
    """Filter the latest page of bills locally by title, identifier or latest action."""
    key = _key(api_key, "CONGRESS_API_KEY")
    if not key:
        return [], "Congress.gov API key not configured (set CONGRESS_API_KEY or DATA_GOV_API_KEY)"
    if limit <= 0:
        return [], None
    needle = keyword.strip().casefold()
    data = _request_json(
        "Congress.gov", "https://api.congress.gov/v3/bill", transport=transport,
        params={"api_key": key, "format": "json", "limit": 250 if needle else min(limit, 250)},
    )
    records = []
    for bill in data.get("bills", []):
        kind = str(bill.get("type", "")).upper().replace(".", "")
        number = str(bill.get("number", ""))
        session = str(bill.get("congress", ""))
        if kind not in _BILL_TYPES or not re.fullmatch(r"[0-9]+", number) or not session.isdecimal():
            continue
        congress = _ordinal(int(session))
        identifier = f"{kind} {number}"
        title = bill.get("title") or identifier
        action = bill.get("latestAction") or {}
        text = action.get("text") or ""
        date = action.get("actionDate") or bill.get("updateDate")
        if needle not in f"{identifier} {title} {text}".casefold():
            continue
        records.append(ReceiptItem(
            receipt_id=f"congress_{session}_{kind}_{number}", source_type="congress_gov",
            title=title, citation=f"Congress.gov · {congress} Congress · {identifier}",
            url=f"https://www.congress.gov/bill/{congress}-congress/{_BILL_TYPES[kind]}/{number}",
            excerpt=f"{title} {text}".strip(), period_or_date=date,
            metadata={"congress": int(session), "bill_type": kind, "bill_number": number},
        ))
        if len(records) == limit:
            break
    return records, None


def fetch_fec_receipts(
    keyword: str = "", *, api_key: str | None = None, limit: int = 6,
    transport: httpx.BaseTransport | None = None,
) -> tuple[list[ReceiptItem], str | None]:
    """Search OpenFEC committee registrations by name."""
    key = _key(api_key, "OPENFEC_API_KEY")
    if not key:
        return [], "OpenFEC API key not configured (set OPENFEC_API_KEY or DATA_GOV_API_KEY)"
    if limit <= 0:
        return [], None
    params = {"api_key": key, "per_page": min(100, limit)}
    if keyword.strip():
        params["q"] = keyword.strip()
    data = _request_json(
        "OpenFEC", "https://api.open.fec.gov/v1/committees/", params=params, transport=transport,
    )
    records = []
    for row in data.get("results", []):
        committee = row.get("committee_id")
        if not committee or not re.fullmatch(r"C[0-9]+", committee):
            continue
        name = row.get("name") or committee
        detail = [name, row.get("committee_type_full"), row.get("party_full"), row.get("state")]
        records.append(ReceiptItem(
            receipt_id=f"fec_{committee}", source_type="fec", title=name,
            citation=f"FEC · {name} · {committee}", url=f"https://www.fec.gov/data/committee/{committee}/",
            excerpt=" · ".join(part for part in detail if part),
            period_or_date=row.get("first_file_date"),
            metadata={"committee_id": committee},
        ))
        if len(records) == limit:
            break
    return records, None
