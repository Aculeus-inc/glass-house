"""Keyless official U.S. Treasury Fiscal Data (.gov) connector.

Queries https://api.fiscaldata.treasury.gov (100% public, no API key required) for:
  - Debt to the Penny (exact daily U.S. total public debt)
  - Monthly Treasury Statement (federal receipts, outlays, and surplus/deficit)
  - Average Interest Rates on U.S. Treasury Securities
"""

from __future__ import annotations

import hashlib
import re
from typing import Any

import httpx

from .models import ReceiptItem

TREASURY_API = "https://api.fiscaldata.treasury.gov/services/api/fiscal_service"
TREASURY_PORTAL = "https://fiscaldata.treasury.gov/datasets/"
USER_AGENT = "GlassHouse/1.0 (+https://glass-house.app)"


def _rid(prefix: str, key: str) -> str:
    return f"{prefix}_{hashlib.sha256(key.encode('utf-8')).hexdigest()[:10]}"


def _fmt_dollars(raw: Any, *, millions: bool = False) -> str:
    try:
        val = float(str(raw).replace(",", ""))
    except (TypeError, ValueError):
        return str(raw or "N/A")
    if millions:
        val *= 1_000_000.0
    sign = "-" if val < 0 else ""
    aval = abs(val)
    if aval >= 1_000_000_000_000:
        return f"{sign}${aval / 1_000_000_000_000:,.2f} trillion"
    if aval >= 1_000_000_000:
        return f"{sign}${aval / 1_000_000_000:,.2f} billion"
    if aval >= 1_000_000:
        return f"{sign}${aval / 1_000_000:,.2f} million"
    return f"{sign}${aval:,.2f}"


def _select_topics(query: str) -> list[str]:
    q = query.lower()
    topics: list[str] = []
    if any(w in q for w in ("debt", "ceiling", "borrowing", "national", "trillion", "treasury")):
        topics.append("debt")
    if any(w in q for w in ("deficit", "surplus", "spending", "outlay", "revenue", "receipt", "budget", "tax")):
        topics.append("mts")
    if any(w in q for w in ("interest", "rate", "yield", "bond", "bill", "note")):
        topics.append("rates")
    if not topics:
        topics = ["debt", "mts"]
    return topics


def _extract_year(query: str) -> str | None:
    m = re.search(r"\b(20[0-3]\d)\b", query)
    return m.group(1) if m else None


def fetch_treasury_fiscal_receipts(
    query: str,
    *,
    limit: int = 6,
    transport: httpx.BaseTransport | None = None,
) -> list[ReceiptItem]:
    """Fetch official U.S. Treasury Fiscal Data receipts matching debt, deficit, or interest-rate queries."""
    topics = _select_topics(query)
    year = _extract_year(query)
    results: list[ReceiptItem] = []

    with httpx.Client(
        transport=transport,
        trust_env=False,
        timeout=httpx.Timeout(15.0, connect=6.0),
        headers={"User-Agent": USER_AGENT, "Accept": "application/json"},
    ) as client:
        if "debt" in topics and len(results) < limit:
            params: dict[str, str] = {"sort": "-record_date", "page[size]": "3"}
            if year:
                params["filter"] = f"record_date:gte:{year}-01-01,record_date:lte:{year}-12-31"
            resp = client.get(f"{TREASURY_API}/v2/accounting/od/debt_to_penny", params=params)
            resp.raise_for_status()
            rows = (resp.json() or {}).get("data") or []
            for row in rows[: max(1, min(2, limit - len(results)))]:
                rec_date = str(row.get("record_date") or "")
                total_debt = _fmt_dollars(row.get("tot_pub_debt_out_amt"))
                held_public = _fmt_dollars(row.get("debt_held_public_amt"))
                intragov = _fmt_dollars(row.get("intragov_hold_amt"))
                excerpt = (
                    f"As of {rec_date}, total U.S. public debt outstanding was {total_debt} "
                    f"({held_public} held by the public; {intragov} intragovernmental holdings)."
                )
                results.append(ReceiptItem(
                    receipt_id=_rid("tr_debt", f"{rec_date}:{row.get('tot_pub_debt_out_amt')}"),
                    source_type="treasury_fiscal",
                    title=f"U.S. Treasury Debt to the Penny ({rec_date})",
                    citation=f"U.S. Treasury Fiscal Data · Debt to the Penny · {rec_date}",
                    url=TREASURY_PORTAL + "debt-to-the-penny/debt-to-the-penny",
                    excerpt=excerpt,
                    period_or_date=rec_date,
                    metadata={"endpoint": "debt_to_penny", "record_date": rec_date},
                ))

        if "mts" in topics and len(results) < limit:
            params = {"sort": "-record_date", "page[size]": "25"}
            if year:
                params["filter"] = f"record_calendar_year:eq:{year}"
            resp = client.get(f"{TREASURY_API}/v1/accounting/mts/mts_table_1", params=params)
            resp.raise_for_status()
            rows = (resp.json() or {}).get("data") or []
            parent_fy: dict[str, str] = {
                str(r.get("classification_id") or ""): str(r.get("classification_desc") or "").strip()
                for r in rows
                if r.get("classification_id") and str(r.get("classification_desc") or "").strip().upper().startswith("FY ")
            }
            picked = [
                r for r in rows
                if r.get("current_month_gross_rcpt_amt") not in (None, "null", "")
                and r.get("current_month_gross_outly_amt") not in (None, "null", "")
            ]
            # Prefer Year-to-Date / Total summary lines from the latest statement date first, newest fiscal section first.
            picked.sort(key=lambda r: (
                0 if any(k in str(r.get("classification_desc") or "").lower() for k in ("year-to-date", "total")) else 1,
                -int(str(r.get("record_date") or "0").replace("-", "") or 0),
                -int(str(r.get("src_line_nbr") or "0") if str(r.get("src_line_nbr") or "").isdigit() else 0),
            ))
            seen_keys: set[str] = set()
            for row in picked:
                if len(results) >= limit or len(seen_keys) >= 2:
                    break
                rec_date = str(row.get("record_date") or "")
                period = str(row.get("classification_desc") or "Period")
                parent_label = parent_fy.get(str(row.get("parent_id") or ""), "")
                fy_label = parent_label or f"FY {row.get('record_fiscal_year') or ''}".strip()
                dedup_key = f"{rec_date}:{fy_label}:{period}"
                if dedup_key in seen_keys:
                    continue
                seen_keys.add(dedup_key)
                rcpt = _fmt_dollars(row.get("current_month_gross_rcpt_amt"))
                outly = _fmt_dollars(row.get("current_month_gross_outly_amt"))
                dfct_raw = row.get("current_month_dfct_sur_amt")
                try:
                    dfct_num = float(str(dfct_raw).replace(",", ""))
                    dfct_label = "deficit" if dfct_num >= 0 else "surplus"
                    dfct_str = _fmt_dollars(abs(dfct_num))
                except (TypeError, ValueError):
                    dfct_label = "balance"
                    dfct_str = _fmt_dollars(dfct_raw)
                excerpt = (
                    f"Monthly Treasury Statement ({period}, {fy_label}, reported {rec_date}): "
                    f"federal receipts {rcpt}, federal outlays {outly}, {dfct_label} {dfct_str}."
                )
                results.append(ReceiptItem(
                    receipt_id=_rid("tr_mts", f"{dedup_key}:{row.get('classification_id') or ''}"),
                    source_type="treasury_fiscal",
                    title=f"Monthly Treasury Statement — {period} {fy_label} ({rec_date})",
                    citation=f"U.S. Treasury Fiscal Data · Monthly Treasury Statement · {rec_date}",
                    url=TREASURY_PORTAL + "monthly-treasury-statement/summary-of-receipts-outlays-and-the-deficit-surplus",
                    excerpt=excerpt,
                    period_or_date=rec_date,
                    metadata={"endpoint": "mts_table_1", "fiscal_year": fy_label, "period": period},
                ))

        if "rates" in topics and len(results) < limit:
            params = {"sort": "-record_date", "page[size]": "6"}
            if year:
                params["filter"] = f"record_date:gte:{year}-01-01,record_date:lte:{year}-12-31"
            resp = client.get(f"{TREASURY_API}/v2/accounting/od/avg_interest_rates", params=params)
            resp.raise_for_status()
            rows = (resp.json() or {}).get("data") or []
            for row in rows[: max(1, min(3, limit - len(results)))]:
                rec_date = str(row.get("record_date") or "")
                sec_desc = str(row.get("security_desc") or "Treasury Securities")
                rate = str(row.get("avg_interest_rate_amt") or "")
                if not rate:
                    continue
                results.append(ReceiptItem(
                    receipt_id=_rid("tr_rate", f"{rec_date}:{sec_desc}"),
                    source_type="treasury_fiscal",
                    title=f"Treasury Average Interest Rate — {sec_desc} ({rec_date})",
                    citation=f"U.S. Treasury Fiscal Data · Average Interest Rates · {rec_date}",
                    url=TREASURY_PORTAL + "average-interest-rates-treasury-securities/average-interest-rates-on-u-s-treasury-securities",
                    excerpt=f"As of {rec_date}, average interest rate on {sec_desc} was {rate}%.",
                    period_or_date=rec_date,
                    metadata={"endpoint": "avg_interest_rates", "security_desc": sec_desc},
                ))

    return results[:limit]
