"""Keyless official U.S. Bureau of Labor Statistics (BLS.gov) connector.

Queries https://api.bls.gov/publicAPI/v1/timeseries/data/ (100% public, zero API key) for:
  - CPI-U All Items (Headline Inflation) — CUUR0000SA0
  - Core CPI (Less Food & Energy) — CUUR0000SA0L1E
  - U.S. Unemployment Rate (Seasonally Adjusted) — LNS14000000
  - Total Nonfarm Payrolls (Jobs, thousands) — CES0000000001
  - Average Hourly Earnings (Total Private, $/hr) — CES0500000003
"""

from __future__ import annotations

import hashlib
import re
from datetime import datetime, timezone
from typing import Any

import httpx

from .models import ReceiptItem

BLS_API = "https://api.bls.gov/publicAPI/v1/timeseries/data/"
BLS_PORTAL = "https://data.bls.gov/timeseries/"
USER_AGENT = "GlassHouse/1.0 (+https://glass-house.app)"

_SERIES_META: dict[str, dict[str, str]] = {
    "CUUR0000SA0": {
        "name": "CPI-U Headline Inflation (All Items)",
        "kind": "index",
    },
    "CUUR0000SA0L1E": {
        "name": "Core CPI Inflation (Less Food & Energy)",
        "kind": "index",
    },
    "LNS14000000": {
        "name": "U.S. Unemployment Rate (Seasonally Adjusted)",
        "kind": "percent",
    },
    "CES0000000001": {
        "name": "Total Nonfarm Payrolls (Seasonally Adjusted)",
        "kind": "thousands_jobs",
    },
    "CES0500000003": {
        "name": "Average Hourly Earnings (Total Private)",
        "kind": "hourly_dollars",
    },
}


def _rid(series_id: str, period_key: str) -> str:
    return f"bls_{hashlib.sha256(f'{series_id}:{period_key}'.encode('utf-8')).hexdigest()[:10]}"


def _select_series(query: str) -> list[str]:
    q = query.lower()
    chosen: list[str] = []
    if any(w in q for w in ("inflation", "cpi", "price", "prices", "cost of living", "grocery", "groceries")):
        chosen.append("CUUR0000SA0")
        if "core" in q or "inflation" in q or "cpi" in q:
            chosen.append("CUUR0000SA0L1E")
    if any(w in q for w in ("unemploy", "jobless", "labor", "labour", "workforce")):
        chosen.append("LNS14000000")
    if any(w in q for w in ("job", "jobs", "payroll", "hiring", "employment", "employ")):
        chosen.append("CES0000000001")
        if "LNS14000000" not in chosen:
            chosen.append("LNS14000000")
    if any(w in q for w in ("wage", "wages", "earning", "earnings", "hourly", "pay", "salary", "income")):
        chosen.append("CES0500000003")
    if not chosen:
        chosen = ["CUUR0000SA0", "LNS14000000", "CES0000000001", "CES0500000003"]
    # Deduplicate preserving order
    return list(dict.fromkeys(chosen))


def _extract_year(query: str) -> int | None:
    m = re.search(r"\b(20[1-3]\d)\b", query)
    return int(m.group(1)) if m else None


def _month_rows(raw_data: list[dict[str, Any]]) -> list[tuple[int, int, str, float, bool]]:
    parsed: list[tuple[int, int, str, float, bool]] = []
    for row in raw_data:
        period = str(row.get("period") or "")
        if not re.fullmatch(r"M(0[1-9]|1[0-2])", period):
            continue
        try:
            yr = int(row["year"])
            mo = int(period[1:])
            val = float(str(row["value"]).replace(",", ""))
        except (KeyError, TypeError, ValueError):
            continue
        prelim = any(
            isinstance(fn, dict) and str(fn.get("code") or "").upper() == "P"
            for fn in (row.get("footnotes") or [])
        )
        label = f"{row.get('periodName') or period} {yr}"
        parsed.append((yr, mo, label, val, prelim))
    parsed.sort(key=lambda r: (r[0], r[1]), reverse=True)
    return parsed


def _find_prior(rows: list[tuple[int, int, str, float, bool]], yr: int, mo: int) -> tuple[int, int, str, float, bool] | None:
    for r in rows:
        if r[0] == yr and r[1] == mo:
            return r
    return None


def fetch_bls_economy_receipts(
    query: str,
    *,
    limit: int = 6,
    transport: httpx.BaseTransport | None = None,
) -> list[ReceiptItem]:
    """Fetch official U.S. Bureau of Labor Statistics economic indicators (inflation, jobs, wages)."""
    series_ids = _select_series(query)[: max(1, min(5, limit))]
    explicit_year = _extract_year(query)
    now_year = datetime.now(timezone.utc).year
    end_year = min(explicit_year, now_year) if explicit_year else now_year
    start_year = max(2010, end_year - 1)

    payload = {
        "seriesid": series_ids,
        "startyear": str(start_year),
        "endyear": str(end_year),
    }

    with httpx.Client(
        transport=transport,
        trust_env=False,
        timeout=httpx.Timeout(15.0, connect=6.0),
        headers={"User-Agent": USER_AGENT, "Accept": "application/json", "Content-Type": "application/json"},
    ) as client:
        resp = client.post(BLS_API, json=payload)
        resp.raise_for_status()
        body = resp.json() or {}

    series_list = (body.get("Results") or {}).get("series") or []
    results: list[ReceiptItem] = []

    for series in series_list:
        sid = str(series.get("seriesID") or "")
        meta = _SERIES_META.get(sid)
        if not meta:
            continue
        rows = _month_rows(series.get("data") or [])
        if not rows:
            continue
        yr, mo, label, val, prelim = rows[0]
        prev_mo_yr, prev_mo = (yr, mo - 1) if mo > 1 else (yr - 1, 12)
        prior_mo = _find_prior(rows, prev_mo_yr, prev_mo)
        prior_yr = _find_prior(rows, yr - 1, mo)
        prelim_tag = " (preliminary)" if prelim else ""
        date_iso = f"{yr}-{mo:02d}"

        kind = meta["kind"]
        if kind == "index":
            yoy_part = ""
            if prior_yr and prior_yr[3] > 0:
                yoy = ((val - prior_yr[3]) / prior_yr[3]) * 100.0
                yoy_part = f" — {yoy:+.2f}% year-over-year (vs. {prior_yr[3]:.3f} in {prior_yr[2]})."
            else:
                yoy_part = "."
            excerpt = f"In {label}{prelim_tag}, BLS {meta['name']} stood at index {val:.3f}{yoy_part}"
        elif kind == "percent":
            parts = [f"In {label}{prelim_tag}, the {meta['name']} was {val:.1f}%"]
            if prior_yr:
                diff = val - prior_yr[3]
                parts.append(f" ({diff:+.1f} percentage points vs. {prior_yr[3]:.1f}% in {prior_yr[2]})")
            excerpt = "".join(parts) + "."
        elif kind == "thousands_jobs":
            millions = val / 1000.0
            deltas: list[str] = []
            if prior_mo:
                mom_k = val - prior_mo[3]
                deltas.append(f"{mom_k:+,.0f},000 vs. {prior_mo[2]}")
            if prior_yr:
                yoy_k = val - prior_yr[3]
                deltas.append(f"{yoy_k:+,.0f},000 over 12 months")
            delta_txt = f" ({'; '.join(deltas)})" if deltas else ""
            excerpt = f"In {label}{prelim_tag}, {meta['name']} stood at {millions:.2f} million jobs ({val:,.0f} thousand){delta_txt}."
        else:  # hourly_dollars
            yoy_part = ""
            if prior_yr and prior_yr[3] > 0:
                yoy = ((val - prior_yr[3]) / prior_yr[3]) * 100.0
                yoy_part = f" ({yoy:+.2f}% year-over-year vs. ${prior_yr[3]:.2f}/hr in {prior_yr[2]})"
            excerpt = f"In {label}{prelim_tag}, {meta['name']} was ${val:.2f}/hour{yoy_part}."

        results.append(ReceiptItem(
            receipt_id=_rid(sid, f"{date_iso}:{val}"),
            source_type="bls_economy",
            title=f"BLS {meta['name']} ({label})",
            citation=f"U.S. Bureau of Labor Statistics · Series {sid} · {label}",
            url=f"{BLS_PORTAL}{sid}",
            excerpt=excerpt,
            period_or_date=date_iso,
            metadata={"series_id": sid, "year": yr, "month": mo, "preliminary": prelim},
        ))
        if len(results) >= limit:
            break

    return results[:limit]
