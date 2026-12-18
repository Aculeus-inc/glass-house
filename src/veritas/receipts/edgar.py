"""Keyless EDGAR access. Failed requests (including optional facts) raise RuntimeError.

An empty result means no matching issuer or filing. Supply a real contact in
user_agent for deployment. An injected ticker cache holds the SEC JSON mapping.
"""

import re
from urllib.parse import quote

import httpx

from . import _request_json
from .models import ReceiptItem

DEFAULT_USER_AGENT = "GlassHouseOpenAudit/0.1 (public-record-audit@glasshouse.local)"
_TICKERS = "https://www.sec.gov/files/company_tickers.json"
_DATA = "https://data.sec.gov"
_FACTS = ("Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax", "NetIncomeLoss")


def _headers(user_agent: str) -> dict:
    if not re.fullmatch(r"[ -~]+", user_agent) or not re.search(r"[\w.+-]+@[\w.-]+\.\w+", user_agent):
        raise ValueError("SEC User-Agent must include a contact email")
    return {"User-Agent": user_agent}


def resolve_company_cik(
    query: str, *, transport: httpx.BaseTransport | None = None, ticker_cache: dict | None = None,
    user_agent: str = DEFAULT_USER_AGENT, timeout: float = 15.0,
) -> dict | None:
    """Return the original SEC row, preferring a ticker over a partial issuer name."""
    needle = query.strip().casefold()
    if not needle:
        return None
    rows = ticker_cache if ticker_cache is not None else {}
    if not rows:
        rows.update(_request_json(
            "SEC tickers", _TICKERS, headers=_headers(user_agent), transport=transport, timeout=timeout,
        ))
    candidate = None
    for row in rows.values():
        if not isinstance(row, dict) or not re.fullmatch(r"[0-9]{1,10}", str(row.get("cik_str"))):
            continue
        if needle == str(row.get("ticker") or "").casefold():
            return row.copy()
        if candidate is None and needle in str(row.get("title") or "").casefold():
            candidate = row.copy()
    return candidate


def _filing_facts(payload: dict, accession: str, filed: str, period: str, form: str) -> list[dict]:
    """Join only USD facts for this filing. Keep quarter and year-to-date intervals distinct."""
    concepts = payload.get("facts", {}).get("us-gaap", {})
    result = []
    for name in _FACTS:
        for fact in concepts.get(name, {}).get("units", {}).get("USD", []):
            if fact.get("accn") != accession or fact.get("filed", filed) != filed:
                continue
            if fact.get("form", form) != form or not fact.get("end") or fact.get("val") is None:
                continue
            if period and fact["end"] != period:
                continue
            result.append({
                "concept": name, "start": fact.get("start"), "end": fact["end"],
                "filed": filed, "unit": "USD", "value": str(fact["val"]),
            })
    return result


def fetch_sec_receipts(
    query_or_cik: str, *, forms=("10-K", "10-Q", "8-K", "4"), limit: int = 8,
    include_xbrl_facts: bool = True, transport: httpx.BaseTransport | None = None,
    ticker_cache: dict | None = None, user_agent: str = DEFAULT_USER_AGENT, timeout: float = 15.0,
) -> list[ReceiptItem]:
    """Return up to limit recent filings with facts embedded in their source receipts."""
    query = query_or_cik.strip()
    if not query or limit <= 0 or not forms:
        return []
    options = dict(transport=transport, timeout=timeout)
    headers = _headers(user_agent)
    number = re.fullmatch(r"(?:CIK\s*)?([0-9]{1,10})", query, re.IGNORECASE)
    if number:
        cik = int(number[1])
    else:
        issuer = resolve_company_cik(query, ticker_cache=ticker_cache, user_agent=user_agent, **options)
        if not issuer:
            return []
        cik = int(issuer["cik_str"])
    if cik == 0:
        return []
    path = f"CIK{cik:010d}.json"
    submissions = _request_json("SEC submissions", f"{_DATA}/submissions/{path}", headers=headers, **options)
    name = submissions.get("name") or f"CIK {cik}"
    recent = submissions.get("filings", {}).get("recent", {})
    records = []
    facts = None
    for index, form in enumerate(recent.get("form", [])):
        if form not in forms:
            continue

        def column(key: str) -> str:
            values = recent.get(key) or []
            return (values[index] or "") if index < len(values) else ""

        accession, doc = column("accessionNumber"), column("primaryDocument")
        filed, period = column("filingDate"), column("reportDate")
        if not accession or not filed or not doc or ".." in doc.split("/") or doc.startswith("/"):
            continue
        compact = accession.replace("-", "")
        if not compact.isascii() or not compact.isdigit():
            continue
        if include_xbrl_facts and facts is None:
            facts = _request_json(
                "SEC company facts", f"{_DATA}/api/xbrl/companyfacts/{path}", headers=headers, **options,
            )
        values = _filing_facts(facts or {}, accession, filed, period, form)
        citation = f"SEC EDGAR · {name} · Form {form} · filed {filed} · {accession}"
        excerpt = [f"{name} filed Form {form} on {filed}."]
        if period:
            excerpt.append(f"Report date {period}.")
        if description := column("primaryDocDescription"):
            excerpt.append(description)
        for value in values:
            interval = f"{value['start']} to {value['end']}" if value["start"] else value["end"]
            excerpt.append(f"{value['concept']} ({interval}) USD {value['value']}.")
        records.append(ReceiptItem(
            receipt_id=f"sec_{cik}_{compact}", source_type="sec_edgar", title=f"{name} · Form {form}",
            citation=citation, url=f"https://www.sec.gov/Archives/edgar/data/{cik}/{compact}/{quote(doc)}",
            excerpt=" ".join(excerpt), period_or_date=period or filed,
            metadata=dict(cik=cik, accession=accession, form=form, filing_date=filed,
                          report_date=period or None, xbrl_facts=values),
        ))
        if len(records) == limit:
            break
    return records
