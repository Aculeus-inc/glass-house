"""Keyless USAspending v2 receipts. Network and HTTP failures raise RuntimeError."""

import re
from decimal import Decimal, InvalidOperation
from urllib.parse import quote

import httpx

from . import _request_json
from .models import ReceiptItem

_API = "https://api.usaspending.gov/api/v2"
_FIELDS = [
    "Award ID", "Recipient Name", "Award Amount", "Start Date",
    "Awarding Agency", "Description", "generated_internal_id",
]


def _usd(amount) -> str:
    if amount is None:
        return "not reported"
    try:
        value = Decimal(str(amount))
    except InvalidOperation:
        return "not reported"
    if not value.is_finite():
        return "not reported"
    return f"${value:,.{max(2, -value.as_tuple().exponent)}f} USD"


def fetch_award_receipts(
    keyword: str, *, recipient: str | None = None, limit: int = 6,
    transport: httpx.BaseTransport | None = None, award_type_codes: tuple[str, ...] = ("A", "B", "C", "D"),
) -> list[ReceiptItem]:
    """Search one award group per request, defaulting to contracts. For grants use 02 through 05."""
    if not keyword.strip() or limit <= 0:
        return []
    filters = {
        "keywords": [keyword.strip()],
        "award_type_codes": list(award_type_codes),
    }
    if recipient and recipient.strip():
        filters["recipient_search_text"] = [recipient.strip()]
    data = _request_json(
        "USAspending awards", f"{_API}/search/spending_by_award/", method="POST", transport=transport,
        json={"filters": filters, "fields": _FIELDS, "limit": limit, "page": 1,
              "sort": "Award Amount", "order": "desc"},
    )
    receipts = []
    for row in data.get("results", []):
        identifier = row.get("generated_internal_id")
        if not identifier or identifier in (".", ".."):
            continue
        award = row.get("Award ID") or identifier
        name = row.get("Recipient Name") or "Recipient not reported"
        agency = row.get("Awarding Agency") or "Agency not reported"
        start = row.get("Start Date")
        amount = _usd(row.get("Award Amount"))
        receipts.append(ReceiptItem(
            receipt_id=f"usa_award_{identifier}", source_type="usaspending",
            title=f"{name} · {award}", citation=f"USAspending · {agency} · Award {award}",
            url=f"https://www.usaspending.gov/award/{quote(identifier, safe='')}",
            period_or_date=start,
            excerpt=(f"{agency} · {name} · {amount} · {start or 'Start date not reported'}. "
                     f"{row.get('Description') or ''}").rstrip(),
            metadata={"generated_internal_id": identifier, "award_id": award, "amount": amount},
        ))
        if len(receipts) == limit:
            break
    return receipts


def fetch_agency_budget_receipts(
    toptier_code: str, *, limit: int = 4, transport: httpx.BaseTransport | None = None,
) -> list[ReceiptItem]:
    """Return newest funded years first. A reported zero is distinct from a missing total."""
    if limit <= 0:
        return []
    if not re.fullmatch(r"[0-9]{3,4}", toptier_code):
        raise ValueError("Expected a three- or four-digit agency code")
    url = f"{_API}/agency/{toptier_code}/budgetary_resources/"
    data = _request_json("USAspending agency budgets", url, transport=transport)
    years = data.get("agency_data_by_year") or data.get("agency_by_year") or []
    funded = [
        row for row in years if row.get("agency_budgetary_resources") is not None
        and re.fullmatch(r"[0-9]{4}", str(row.get("fiscal_year")))
    ]
    receipts = []
    for row in sorted(funded, key=lambda row: int(row["fiscal_year"]), reverse=True)[:limit]:
        fiscal = f"FY{row['fiscal_year']}"
        title = f"Agency {toptier_code} · {fiscal}"
        resources = _usd(row["agency_budgetary_resources"])
        obligated = _usd(row.get("agency_total_obligated"))
        outlayed = _usd(row.get("agency_total_outlayed"))
        receipts.append(ReceiptItem(
            receipt_id=f"usa_budget_{toptier_code}_{fiscal}", source_type="usaspending",
            title=title, citation=f"USAspending · {title} · Budgetary resources",
            url=url, period_or_date=fiscal,
            excerpt=f"{fiscal} budgetary resources {resources}. Obligated {obligated}. Outlayed {outlayed}.",
            metadata={"toptier_code": toptier_code, "fiscal_year": row["fiscal_year"],
                      "obligated": obligated, "outlayed": outlayed},
        ))
    return receipts
