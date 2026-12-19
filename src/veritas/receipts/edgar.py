"""Keyless EDGAR access. Ticker, submissions and requested company facts errors raise.

Document excerpts are best effort. A missing release never discards a filing.
"""

import json
import os
import re
from decimal import Decimal, InvalidOperation, localcontext
from html.parser import HTMLParser
from time import monotonic
from unicodedata import category
from urllib.parse import quote

import httpx

from . import _request_json
from .models import ReceiptItem

DEFAULT_USER_AGENT = "Glass House (postmaster@glass-house.app)"
# Direct callers of the standalone ticker resolver retain its original contact.
_RESOLVER_AGENT = "GlassHouseOpenAudit/0.1 (public-record-audit@glasshouse.local)"
_TICKERS = "https://www.sec.gov/files/company_tickers.json"
_DATA = "https://data.sec.gov"
_CASH_FLOW = "NetCashProvidedByUsedInOperatingActivities"
_CAPEX = "PaymentsToAcquirePropertyPlantAndEquipment"
_EPS = "EarningsPerShareDiluted"
_FACTS = {
    "Revenues": "Revenue",
    "RevenueFromContractWithCustomerExcludingAssessedTax": "Contract revenue excluding assessed tax",
    "NetIncomeLoss": "Net income",
    "OperatingIncomeLoss": "Operating income",
    "GrossProfit": "Gross profit",
    _CASH_FLOW: "Operating cash flow",
    _CAPEX: "CapEx",
    _EPS: "Diluted EPS",
    "CashAndCashEquivalentsAtCarryingValue": "Cash and cash equivalents",
}
_SCAN_BYTES = 250_000
_DOCUMENT_BUDGET_S = 6.0
_MAX_EXCERPT_CHARS = 2_400


def _strip_invisible(text: str) -> str:
    return "".join(c for c in text if c in "\n\t " or category(c) not in {"Cc", "Cf", "Cs"})


def _headers(user_agent: str) -> dict:
    if not re.fullmatch(r"[ -~]+", user_agent) or not re.search(r"[\w.+-]+@[\w.-]+\.\w+", user_agent):
        raise ValueError("SEC User-Agent must include a contact email")
    return {"User-Agent": user_agent}


def resolve_company_cik(
    query: str, *, transport: httpx.BaseTransport | None = None, ticker_cache: dict | None = None,
    user_agent: str | None = None, timeout: float = 15.0,
) -> dict | None:
    """Return the original SEC row, preferring a ticker over a partial issuer name."""
    needle = query.strip().casefold()
    if not needle:
        return None
    rows = ticker_cache if ticker_cache is not None else {}
    if not rows:
        if user_agent is None:
            user_agent = os.getenv("SEC_USER_AGENT", _RESOLVER_AGENT)
        rows.update(_request_json(
            "SEC tickers", _TICKERS, headers=_headers(user_agent), transport=transport, timeout=timeout,
            max_bytes=16 * 1024 * 1024,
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
    """Join by filing and unit, keeping quarter and year-to-date intervals distinct."""
    concepts = payload.get("facts", {}).get("us-gaap", {})
    result = []
    cash_flows = {}
    for name in _FACTS:
        unit = "USD/shares" if name == _EPS else "USD"
        for fact in concepts.get(name, {}).get("units", {}).get(unit, []):
            if fact.get("accn") != accession or fact.get("filed", filed) != filed:
                continue
            if fact.get("form", form) != form or not fact.get("end") or fact.get("val") is None:
                continue
            if period and fact["end"] != period:
                continue
            try:
                value = Decimal(str(fact["val"]))
            except InvalidOperation:
                continue
            # Keep fixed-point rendering and exact subtraction bounded even for
            # malformed scientific notation. SEC dollar and EPS values fit amply.
            if not value.is_finite() or value.adjusted() > 64 or value.as_tuple().exponent < -64:
                continue
            start, end = fact.get("start"), fact["end"]
            result.append({
                "concept": name, "start": start, "end": end,
                "filed": filed, "unit": unit, "value": str(fact["val"]),
            })
            if name in (_CASH_FLOW, _CAPEX):
                interval = cash_flows.setdefault((start, end), {_CASH_FLOW: set(), _CAPEX: set()})
                interval[name].add(value)
    for (start, end), amounts in cash_flows.items():
        # Ambiguous duplicate values are unsafe to pair. Never subtract across durations.
        if len(amounts[_CASH_FLOW]) != 1 or len(amounts[_CAPEX]) != 1:
            continue
        operating, = amounts[_CASH_FLOW]
        capex, = amounts[_CAPEX]
        with localcontext() as ctx:
            ctx.prec = max(operating.adjusted(), capex.adjusted()) - min(
                operating.as_tuple().exponent, capex.as_tuple().exponent,
            ) + 2
            free_cash_flow = operating - capex
        result.append({
            "concept": "FreeCashFlow", "start": start, "end": end, "filed": filed,
            "unit": "USD", "value": str(free_cash_flow), "derived_from": [_CASH_FLOW, _CAPEX],
        })
    return result


def _fact_excerpt(fact: dict) -> str:
    amount = Decimal(fact["value"])
    sign = "-" if amount < 0 else ""
    amount = amount.copy_abs()
    if fact["unit"] == "USD/shares":
        display = f"{amount:,.{max(2, -amount.as_tuple().exponent)}f}"
    else:
        display = f"{amount:,f}"
        for scale, suffix in ((10**12, "T"), (10**9, "B"), (10**6, "M"), (10**3, "K")):
            if amount >= scale:
                scaled = amount / scale
                display = f"{scaled:.{1 if scaled >= 100 else 2}f}{suffix}"
                break
    label = _FACTS.get(fact["concept"], "Calculated FCF")
    interval = f"{fact['start']} to {fact['end']}" if fact["start"] else fact["end"]
    return f"{label} {sign}${display} ({interval})."


class _FilingText(HTMLParser):
    """Keep visible prose and table rows, excluding scripts, CSS-hidden text, and hidden inline XBRL."""

    _HIDDEN = {"script", "style", "head", "noscript", "template", "svg", "ix:hidden", "ix:header"}
    _BLOCKS = {"p", "div", "li", "tr", "section", "h1", "h2", "h3", "h4"}
    _OPTIONAL_CLOSE = {"p", "li", "tr", "td", "th"}
    _VOID = {"area", "base", "col", "embed", "hr", "img", "input", "link", "meta",
             "param", "source", "track", "wbr"}
    _HIDDEN_STYLE = re.compile(
        r"display\s*:\s*none|visibility\s*:\s*hidden|"
        r"opacity\s*:\s*0(?:\.0+)?(?:\s*;|\s*$)|"
        r"font-size\s*:\s*0(?:px|pt|em|rem|%)?(?:\s*;|\s*$)|"
        r"clip-path\s*:\s*inset\s*\(|"
        r"(?:left|text-indent)\s*:\s*-\d{3,}",
        re.I,
    )
    _CSS_RULE = re.compile(r"\.([a-zA-Z0-9_-]+)[^{]*\{([^}]*)\}", re.S)

    def __init__(self):
        super().__init__()
        self.parts = []
        self.hidden_tag = None
        self.hidden_depth = 0
        self.in_style = False
        self.style_buf = []
        self.hidden_classes: set[str] = set()

    def _is_hidden_element(self, tag: str, attributes: dict) -> bool:
        if tag in self._HIDDEN or "hidden" in attributes:
            return True
        if (attributes.get("aria-hidden") or "").strip().lower() == "true":
            return True
        if self._HIDDEN_STYLE.search(attributes.get("style") or ""):
            return True
        classes = (attributes.get("class") or "").split()
        return any(cls in self.hidden_classes for cls in classes)

    def handle_starttag(self, tag, attrs):
        if tag in self._VOID:
            return
        if tag == "style":
            self.in_style = True
            self.style_buf.clear()
            if not self.hidden_tag:
                self.hidden_tag, self.hidden_depth = "style", 1
            return
        if self.hidden_tag:
            # Optional-end HTML tags like <p> close implicitly on a sibling <p>.
            if self.hidden_tag in self._OPTIONAL_CLOSE and tag == self.hidden_tag and self.hidden_depth == 1:
                self.hidden_tag, self.hidden_depth = None, 0
            else:
                if tag == self.hidden_tag:
                    self.hidden_depth += 1
                return
        if tag == "br":
            self.parts.append(" ")
            return
        attributes = {k.lower(): v for k, v in attrs}
        if self._is_hidden_element(tag, attributes):
            self.hidden_tag, self.hidden_depth = tag, 1
        elif tag in self._BLOCKS:
            self.parts.append("\n")
        elif tag in {"td", "th"}:
            self.parts.append(" ")

    def handle_endtag(self, tag):
        if tag == "style" and self.in_style:
            css = "".join(self.style_buf)
            for cls, body in self._CSS_RULE.findall(css):
                if self._HIDDEN_STYLE.search(body):
                    self.hidden_classes.add(cls)
            self.in_style = False
            self.style_buf.clear()
        if self.hidden_tag:
            if tag == self.hidden_tag:
                self.hidden_depth -= 1
                if not self.hidden_depth:
                    self.hidden_tag = None
        elif tag in self._BLOCKS:
            self.parts.append("\n")

    def handle_data(self, data):
        if self.in_style:
            self.style_buf.append(data)
            return
        if not self.hidden_tag:
            # In HTML a line wrap inside a paragraph is whitespace, not a new sentence.
            self.parts.append(re.sub(r"\s+", " ", _strip_invisible(data)))


_SIGNALS = (
    re.compile(r"\b(?:guidance|outlook|expect\w*|forecast\w*|full[- ‑]year|fiscal 20\d\d|"
               r"free cash flow|targets?)\b", re.I),
    re.compile(r"\b(?:non[- ‑]?gaap|gaap|operating margins?|operating loss(?:es)?|net loss(?:es)?|"
               r"net income|free cash flow|gross margins?|arr|backlog)\b", re.I),
    re.compile(r"\b(?:liquidity|working capital|capital resources|risks?|uncertaint(?:y|ies))\b", re.I),
)
_SENTENCE_BREAK = re.compile(
    r"\n+|(?<=[.!?])(?<![a-z]\.[a-z]\.)(?<!\b(?:Inc|Ltd|Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\.)"
    r"(?<!\b(?:Corp|Sept)\.)(?<!\b(?:Co|vs|No)\.)\s+", re.I,
)


_TOC_LINE = re.compile(
    r"^(?:table of contents|item\s+\d+[a-z]?\b.*\b\d{1,3}$|.{8,80}\s+\d{1,3}$)", re.I,
)
_FINANCIAL_FIGURE = re.compile(r"[$%]|\b(?:billion|million|thousand|bps|basis points|quarter|fiscal)\b", re.I)


def _snippets(document: str, truncated: bool = False) -> list[str]:
    if "<" in document:
        parser = _FilingText()
        parser.feed(document)
        parser.close()
        document = "".join(parser.parts)
    else:
        # Plain-text releases wrap at a fixed column, even between a figure and its unit.
        document = _strip_invisible(document)
        document = re.sub(r"(?<!\n)\n(?!\n)", " ", document.replace("\r\n", "\n").replace("\r", "\n"))
    parts = _SENTENCE_BREAK.split(document)
    if truncated:
        # Only quote complete sentences or closed blocks when the stream was cut.
        parts.pop()
    sentences = {}
    for text in parts:
        line = " ".join(text.split())
        if not (10 <= len(line) <= 420 and (len(line) >= 16 or any(c.isdigit() for c in line))):
            continue
        if _TOC_LINE.match(line) and not _FINANCIAL_FIGURE.search(line) and not line.endswith("."):
            continue
        sentences.setdefault(line.casefold(), line)
    # Give outlook, financial results and liquidity/risk disclosures their own slots.
    selected = {}
    for signal in _SIGNALS:
        matches = [s for key, s in sentences.items() if key not in selected and signal.search(s)]
        matches.sort(key=lambda s: (not _FINANCIAL_FIGURE.search(s), not any(c.isdigit() for c in s)))
        for sentence in matches[:2]:
            selected[sentence.casefold()] = sentence
    return list(selected.values())


def _document(client: httpx.Client, url: str, deadline: float) -> tuple[str, bool]:
    remaining = deadline - monotonic()
    if remaining <= 0:
        return "", True
    # Some servers ignore Range. Stop reading even when they return an entire filing.
    headers = {"Range": f"bytes=0-{_SCAN_BYTES - 1}", "Accept-Encoding": "identity"}
    with client.stream("GET", url, headers=headers, timeout=min(remaining, 3.0)) as response:
        response.raise_for_status()
        body = bytearray()
        truncated = False
        for chunk in response.iter_bytes():
            body.extend(chunk[:_SCAN_BYTES - len(body)])
            if len(body) >= _SCAN_BYTES or monotonic() >= deadline:
                truncated = True
                break
        return body.decode(response.encoding or "utf-8", errors="replace"), truncated


def _release_name(index: str, primary: str) -> tuple[str, str] | None:
    data = json.loads(index)
    directory = data.get("directory") if isinstance(data, dict) else None
    items = directory.get("item") if isinstance(directory, dict) else None
    if not isinstance(items, list):
        return None
    candidates = []
    for item in items:
        name = item.get("name") if isinstance(item, dict) else None
        if (not isinstance(name, str) or name == primary
                or not re.fullmatch(r"[a-z0-9_.-]+\.(?:html?|txt)", name, re.I | re.ASCII)):
            continue
        if re.search(r"(?:ex(?:hibit)?[-_.]*|(?<!\d))99[-_.]?0?1(?!\d)", name, re.I):
            candidates.append((0, name, "Exhibit 99.1"))
        elif re.search(r"earnings|release", name, re.I):
            candidates.append((1, name, "Earnings release"))
        elif re.search(r"ex(?:hibit)?[-_.]*99(?![-_.]?\d)", name, re.I):
            candidates.append((2, name, "Exhibit 99"))
    if candidates:
        _, name, label = min(candidates)
        return name, label
    return None


def _filing_excerpt(
    client: httpx.Client, form: str, base: str, doc: str, deadline: float,
) -> tuple[str, str, list[str]] | None:
    label = "Filing"
    if form == "8-K":
        index, _ = _document(client, base + "index.json", deadline)
        release = _release_name(index, doc)
        if not release:
            return None
        doc, label = release
    url = base + quote(doc)
    document, truncated = _document(client, url, deadline)
    snippets = _snippets(document, truncated)
    return (label, url, snippets) if snippets else None


def fetch_sec_receipts(
    query_or_cik: str, *, forms=("10-K", "10-Q", "8-K", "4"), limit: int = 8,
    include_xbrl_facts: bool = True, include_earnings_exhibits: bool = True,
    transport: httpx.BaseTransport | None = None, ticker_cache: dict | None = None,
    user_agent: str | None = None, timeout: float = 15.0,
) -> list[ReceiptItem]:
    """Return up to limit filings, with facts and any earnings quotes on the same receipt."""
    query = query_or_cik.strip()
    if not query or limit <= 0 or not forms:
        return []
    options = dict(transport=transport, timeout=timeout)
    if user_agent is None:
        user_agent = os.getenv("SEC_USER_AGENT", DEFAULT_USER_AGENT)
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
    deadline = None
    aligned = len(recent.get("form", [])) == len(recent.get("primaryDocument") or [])
    doc_client: httpx.Client | None = None
    try:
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
            excerpt.extend(_fact_excerpt(value) for value in values)
            base = f"https://www.sec.gov/Archives/edgar/data/{cik}/{compact}/"
            metadata = dict(cik=cik, accession=accession, form=form, filing_date=filed,
                            report_date=period or None, xbrl_facts=values)
            # Only attach periodic-report prose when its document and period can be identified.
            periodic = form in ("10-Q", "10-K") and aligned and period
            if include_earnings_exhibits and (form == "8-K" or periodic):
                if deadline is None:
                    deadline = monotonic() + min(timeout, _DOCUMENT_BUDGET_S)
                if monotonic() < deadline:
                    if doc_client is None:
                        doc_client = httpx.Client(headers=headers, transport=transport)
                    try:
                        source = _filing_excerpt(doc_client, form, base, doc, deadline)
                    except httpx.HTTPStatusError as error:
                        if error.response.status_code == 429:
                            deadline = 0  # Respect throttling for the rest of this batch.
                        source = None
                    except (httpx.HTTPError, OSError, ValueError, LookupError, RuntimeError, AssertionError):
                        source = None
                    if source:
                        label, url, snippets = source
                        metadata["earnings_snippets"] = snippets
                        if form == "8-K":
                            metadata["exhibit_url"] = url
                        excerpt.append(f"{label} · " + " ".join(snippets))
            joined = " ".join(excerpt)
            if len(joined) > _MAX_EXCERPT_CHARS:
                joined = joined[:_MAX_EXCERPT_CHARS - 1].rsplit(" ", 1)[0].rstrip() + "…"
            records.append(ReceiptItem(
                receipt_id=f"sec_{cik}_{compact}", source_type="sec_edgar", title=f"{name} · Form {form}",
                citation=citation, url=base + quote(doc), excerpt=joined,
                period_or_date=period or filed, metadata=metadata,
            ))
            if len(records) == limit:
                break
    finally:
        if doc_client is not None:
            doc_client.close()
    return records
