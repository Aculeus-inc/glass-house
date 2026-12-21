"""Keyless official U.S. FDA Recalls & Enforcement (openFDA / api.fda.gov) connector.

Queries https://api.fda.gov/{drug,device,food}/enforcement.json (100% public, zero API key)
for official Class I / II / III product recalls and FDA enforcement reports.
"""

from __future__ import annotations

import hashlib
import re
from typing import Any
from urllib.parse import quote

import httpx

from .models import ReceiptItem

FDA_API = "https://api.fda.gov"
USER_AGENT = "GlassHouse/1.0 (+https://glass-house.app)"

_CAT_LABELS = {
    "drug": "FDA Drug Recall",
    "device": "FDA Medical Device Recall",
    "food": "FDA Food Recall",
}

_STOP_WORDS = frozenset({"fda", "recall", "recalls", "enforcement", "safety", "drug", "drugs", "device", "devices", "food", "foods"})


def _rid(category: str, key: str) -> str:
    return f"fda_{category}_{hashlib.sha256(key.encode('utf-8')).hexdigest()[:10]}"


def _fmt_fda_date(raw: Any) -> str:
    s = str(raw or "").strip()
    if len(s) == 8 and s.isdigit():
        return f"{s[:4]}-{s[4:6]}-{s[6:8]}"
    return s


def _clip(text: Any, limit: int = 220) -> str:
    clean = " ".join(str(text or "").split()).strip()
    if len(clean) <= limit:
        return clean
    return clean[: max(0, limit - 1)].rsplit(" ", 1)[0].rstrip(",;:") + "…"


def _select_categories(query: str) -> list[str]:
    q = query.lower()
    cats: list[str] = []
    if any(w in q for w in ("drug", "pharma", "tablet", "capsule", "vaccine", "insulin", "injection", "rx", "medication")):
        cats.append("drug")
    if any(w in q for w in ("device", "implant", "stent", "pacemaker", "pump", "ventilator", "catheter", "surgical", "diagnostic", "blood test", "scanner")):
        cats.append("device")
    if any(w in q for w in ("food", "formula", "milk", "meat", "poultry", "listeria", "salmonella", "e. coli", "allergen", "beverage", "snack")):
        cats.append("food")
    return cats or ["drug", "device", "food"]


def _build_search_expr(query: str) -> str:
    # Keep only safe alphanumeric tokens so user input can never break openFDA Lucene syntax.
    tokens = [t for t in re.findall(r"[A-Za-z0-9]+", query) if len(t) >= 2]
    meaningful = [t for t in tokens if t.lower() not in _STOP_WORDS] or tokens
    if not meaningful:
        return 'classification:"Class I"'
    phrase = " ".join(meaningful[:5])
    return (
        f'recalling_firm:"{phrase}"+OR+product_description:"{phrase}"+OR+reason_for_recall:"{phrase}"'
    )


def fetch_fda_enforcement_receipts(
    query: str,
    *,
    limit: int = 6,
    transport: httpx.BaseTransport | None = None,
) -> list[ReceiptItem]:
    """Fetch official U.S. FDA enforcement and recall records across drugs, medical devices, and food."""
    categories = _select_categories(query)
    expr = _build_search_expr(query)
    per_cat = max(2, min(limit, 4))
    raw_hits: list[tuple[str, str, dict[str, Any]]] = []

    with httpx.Client(
        transport=transport,
        trust_env=False,
        timeout=httpx.Timeout(15.0, connect=6.0),
        headers={"User-Agent": USER_AGENT, "Accept": "application/json"},
    ) as client:
        for cat in categories:
            url = f"{FDA_API}/{cat}/enforcement.json?search={quote(expr, safe=':\"+')}&sort=report_date:desc&limit={per_cat}"
            resp = client.get(url)
            if resp.status_code == 404:
                continue  # openFDA returns 404 when a category has zero matches.
            resp.raise_for_status()
            rows = (resp.json() or {}).get("results") or []
            for row in rows:
                if isinstance(row, dict):
                    raw_hits.append((cat, str(row.get("report_date") or row.get("recall_initiation_date") or ""), row))

    # Sort newest FDA report_date first across all matched categories.
    raw_hits.sort(key=lambda item: item[1], reverse=True)
    results: list[ReceiptItem] = []
    seen: set[str] = set()

    for cat, _, row in raw_hits:
        if len(results) >= limit:
            break
        recall_no = str(row.get("recall_number") or row.get("event_id") or "").strip()
        firm = _clip(row.get("recalling_firm") or "Unknown firm", 90)
        dedup = f"{cat}:{recall_no or firm}:{row.get('recall_initiation_date') or ''}"
        if dedup in seen:
            continue
        seen.add(dedup)
        cls = str(row.get("classification") or "Unclassified").strip()
        status = str(row.get("status") or "").strip()
        init_date = _fmt_fda_date(row.get("recall_initiation_date"))
        report_date = _fmt_fda_date(row.get("report_date")) or init_date
        reason = _clip(row.get("reason_for_recall") or "No reason stated.", 190)
        product = _clip(row.get("product_description") or "", 110)

        if recall_no:
            rec_url = f"{FDA_API}/{cat}/enforcement.json?search=recall_number:%22{quote(recall_no, safe='')}%22"
        else:
            rec_url = f"{FDA_API}/{cat}/enforcement.json?limit=1"

        status_part = f" ({status})" if status else ""
        prod_part = f" Product: {product}" if product else ""
        excerpt = (
            f"{cls} recall{status_part} by {firm} (initiated {init_date or report_date}, report {report_date}): "
            f"{reason}{prod_part}"
        )
        results.append(ReceiptItem(
            receipt_id=_rid(cat, dedup),
            source_type="fda_enforcement",
            title=f"{_CAT_LABELS[cat]} — {firm} ({cls}, {report_date})",
            citation=f"U.S. FDA Enforcement Report · {recall_no or cat.title()} · {report_date}",
            url=rec_url,
            excerpt=excerpt,
            period_or_date=report_date,
            metadata={
                "category": cat,
                "recall_number": recall_no,
                "event_id": str(row.get("event_id") or ""),
                "classification": cls,
                "status": status,
            },
        ))

    return results[:limit]
