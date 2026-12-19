"""Offline earnings checks through the same HTTP boundary as the receipts API."""

import httpx
import pytest

from veritas.receipts import edgar
from veritas.receipts.edgar import DEFAULT_USER_AGENT, fetch_sec_receipts


ACCESSION = "0000000077-26-000042"
ARCHIVE = "https://www.sec.gov/Archives/edgar/data/77/000000007726000042/"
SUBMISSIONS = "https://data.sec.gov/submissions/CIK0000000077.json"
FACTS = "https://data.sec.gov/api/xbrl/companyfacts/CIK0000000077.json"
OCF = "NetCashProvidedByUsedInOperatingActivities"
CAPEX = "PaymentsToAcquirePropertyPlantAndEquipment"
EPS = "EarningsPerShareDiluted"


def _recent(form="8-K"):
    return dict(form=[form], accessionNumber=[ACCESSION], filingDate=["2026-08-01"],
                reportDate=["2026-06-30"], primaryDocument=["report.htm"], items=["2.02,9.01"])


def _fetch(recent, docs, *, facts=None, **options):
    calls = []

    def handler(request):
        calls.append(request)
        url = str(request.url)
        if url == SUBMISSIONS:
            return httpx.Response(200, json={"name": "Example", "filings": {"recent": recent}})
        if url == FACTS:
            return httpx.Response(200, json={"facts": {"us-gaap": facts}})
        if url not in docs:
            pytest.fail(f"Unexpected document request {url}")
        response = docs[url]
        if isinstance(response, Exception):
            raise response
        return response

    records = fetch_sec_receipts("77", transport=httpx.MockTransport(handler),
                                 include_xbrl_facts=facts is not None, **options)
    return records, calls


def _index(*names):
    return httpx.Response(200, json={"directory": {"item": [{"name": name} for name in names]}})


def _fact(value, **changes):
    return dict(accn=ACCESSION, form="10-Q", start="2026-04-01", end="2026-06-30",
                filed="2026-08-01", val=value) | changes


def _usd(*rows):
    return {"units": {"USD": list(rows)}}


def test_expanded_facts_preserve_raw_units_exact_intervals_and_display():
    facts = {
        "Revenues": _usd(_fact(24_190_000_000)),
        "OperatingIncomeLoss": _usd(_fact(-564_000_000)),
        "GrossProfit": _usd(_fact(3_100_000_000)),
        OCF: _usd(_fact(2_000_000_000), _fact("9007199254740993.38", start="2026-01-01")),
        CAPEX: _usd(_fact(580_000_000), _fact("999999.19", start="2026-01-01")),
        EPS: {"units": {"USD/shares": [_fact(-0.12)], "USD": [_fact(55)]}},
        "CashAndCashEquivalentsAtCarryingValue": _usd(_fact(73_500_000, start=None)),
    }
    (receipt,), calls = _fetch(_recent("10-Q"), {}, facts=facts, include_earnings_exhibits=False)
    assert [str(r.url) for r in calls] == [SUBMISSIONS, FACTS]
    values = receipt.metadata["xbrl_facts"]
    assert {row["concept"] for row in values} == {*facts, "FreeCashFlow"}
    assert [(row["start"], row["value"]) for row in values if row["concept"] == "FreeCashFlow"] == [
        ("2026-04-01", "1420000000"), ("2026-01-01", "9007199253740994.19"),
    ]
    assert [(r["unit"], r["value"]) for r in values if r["concept"] == EPS] == [("USD/shares", "-0.12")]
    assert [(r["unit"], r["value"]) for r in values if r["concept"] == "OperatingIncomeLoss"] == [
        ("USD", "-564000000"),
    ]
    for text in ("$24.19B", "Operating income -$564.0M", "Gross profit $3.10B", "FCF $1.42B",
                 "Diluted EPS -$0.12", "Cash and cash equivalents $73.50M (2026-06-30)"):
        assert text in receipt.excerpt


@pytest.mark.parametrize("capex", [
    [_fact(20, start="2026-01-01")], [_fact(20, end="2026-03-31")], [_fact(20, accn="other")],
    [_fact(20, form="10-K")], [_fact(20, filed="2026-08-02")], [_fact(20), _fact(30)],
])
def test_no_cross_period_cross_filing_or_ambiguous_free_cash_flow(capex):
    facts = {OCF: _usd(_fact(100)), CAPEX: _usd(*capex)}
    (receipt,), _ = _fetch(_recent("10-Q"), {}, facts=facts, include_earnings_exhibits=False)
    assert "FCF" not in receipt.excerpt
    assert all(row["concept"] != "FreeCashFlow" for row in receipt.metadata["xbrl_facts"])


def test_zero_duplicate_and_negative_cash_flows_keep_full_decimal_precision():
    facts = {
        OCF: _usd(_fact(0), _fact(0)),
        CAPEX: _usd(_fact("12345678901234567890123456789.01")),
    }
    (receipt,), _ = _fetch(_recent("10-Q"), {}, facts=facts, include_earnings_exhibits=False)
    fcf, = [f for f in receipt.metadata["xbrl_facts"] if f["concept"] == "FreeCashFlow"]
    assert fcf["value"] == "-12345678901234567890123456789.01"
    assert fcf["derived_from"] == [OCF, CAPEX]


def test_malformed_amounts_cannot_expand_into_unbounded_fixed_point_values():
    invalid = [_fact(v) for v in ("1e1000000000", "1e-1000000000", "0e999999999", "Infinity", "NaN", "bad")]
    facts = {OCF: _usd(*invalid), CAPEX: _usd(_fact(1)),
             EPS: {"units": {"USD/shares": [*invalid, _fact("1.23")]}}}
    (receipt,), _ = _fetch(_recent("10-Q"), {}, facts=facts, include_earnings_exhibits=False)
    assert [(r["concept"], r["value"]) for r in receipt.metadata["xbrl_facts"]] == [(CAPEX, "1"), (EPS, "1.23")]
    assert "Diluted EPS $1.23" in receipt.excerpt


def test_exhibit_991_uses_visible_text_and_keeps_the_filing_identity(monkeypatch):
    monkeypatch.delenv("SEC_USER_AGENT", raising=False)
    release = "company-ex99_1.HTM"
    docs = {
        ARCHIVE + "index.json": _index("../ex991.htm", "ex991.xml", "ex992.htm", "release.htm", release),
        ARCHIVE + release: httpx.Response(200, html="""
            <html><head><style>.outlook {color:red}</style></head><body>
            <script>Our forecast was $999 billion.</script>
            <div style="display: none"><div>Our net income was $999.</div></div>
            <ix:header><ix:hidden>GAAP loss was $999.</ix:hidden></ix:header>
            <!-- Our forecast is $999 billion. -->
            <img hidden src="not-fetched.png">
            <p>We <strong>expect</strong> full-year
            sales of $10.25&nbsp;billion.</p>
            <p>GAAP operating margin was 8% &amp; non-GAAP operating margin was 12%.</p>
            <p>Free cash flow was $2.3 billion.</p><p>Other text.</p></body></html>
        """),
    }
    (receipt,), calls = _fetch(_recent(), docs, timeout=2.5)
    assert DEFAULT_USER_AGENT == "Glass House (postmaster@glass-house.app)"
    assert all(r.headers["User-Agent"] == DEFAULT_USER_AGENT for r in calls)
    assert all(r.extensions["timeout"]["read"] <= 2.5 for r in calls)
    assert [str(r.url) for r in calls] == [SUBMISSIONS, *docs]
    assert receipt.receipt_id == "sec_77_000000007726000042"
    assert receipt.url == ARCHIVE + "report.htm"
    assert receipt.metadata["exhibit_url"] == ARCHIVE + release
    assert "Exhibit 99.1" in receipt.excerpt
    assert "We expect full-year sales of $10.25 billion." in receipt.excerpt
    assert "GAAP operating margin was 8% & non-GAAP operating margin was 12%." in receipt.excerpt
    assert "Free cash flow was $2.3 billion." in receipt.excerpt
    assert not any(s in receipt.excerpt for s in ("<", "999", "Other text", "color:red"))


@pytest.mark.parametrize("name,wrap", [("ex991.htm", "<br>"), ("ex991.html", "<br/>"),
                                       ("ex991.txt", "\n"), ("ex991.txt", "\r\n")])
def test_soft_wraps_and_abbreviations_preserve_complete_amounts(name, wrap):
    guidance = f"We expect revenue to reach $1.5{wrap}billion in 2027."
    income = "Our net income, in U.S. dollars, was $4.1 billion."
    outlook = "Example Inc. forecast sales of $6 million for Jan. 2027."
    body = (f"{guidance} {income} {outlook}" if name.endswith(".txt") else
            f"<p>{guidance}</p><p>{income} {outlook}</p>")
    docs = {ARCHIVE + "index.json": _index(name), ARCHIVE + name: httpx.Response(200, text=body)}
    (receipt,), _ = _fetch(_recent(), docs)
    assert receipt.metadata["earnings_snippets"] == [
        "We expect revenue to reach $1.5 billion in 2027.", outlook, income,
    ]


@pytest.mark.parametrize("name", ["ex99.htm", "q2-earnings.html", "news-release.txt", "99.1.txt"])
def test_recent_eight_k_fallbacks_and_agent_precedence(name, monkeypatch):
    monkeypatch.setenv("SEC_USER_AGENT", "Records (sec@example.org)")
    recent = _recent() | {"items": [], "reportDate": []}
    for options, expected in [({}, "Records (sec@example.org)"),
                              ({"user_agent": "Reporter (news@example.org)"}, "Reporter (news@example.org)")]:
        docs = {ARCHIVE + "index.json": _index(name),
                ARCHIVE + name: httpx.Response(200, text="ARR grew 11%. ARR grew 11%. Backlog rose to $12 million.")}
        (receipt,), calls = _fetch(recent, docs, **options)
        assert receipt.excerpt.count("ARR grew 11%.") == 1
        assert "Backlog rose to $12 million." in receipt.excerpt
        assert all(r.headers["User-Agent"] == expected for r in calls)
    (_,), calls = _fetch(recent, {}, include_earnings_exhibits=False)
    assert len(calls) == 1


@pytest.mark.parametrize("form", ["10-K", "10-Q"])
def test_periodic_report_reads_liquidity_risk_outlook_and_reconciliation(form):
    docs = {ARCHIVE + "report.htm": httpx.Response(200, html="""
        <h2>Management's discussion and analysis</h2>
        <p>We forecast full-year revenue of $19 billion.</p>
        <p>Non-GAAP earnings exclude restructuring charges.</p>
        <p>Liquidity fell by $35 million.</p><p>Interest rate risk rose in June.</p>
    """)}
    (receipt,), _ = _fetch(_recent(form), docs)
    assert receipt.metadata["earnings_snippets"] == [
        "We forecast full-year revenue of $19 billion.",
        "Non-GAAP earnings exclude restructuring charges.",
        "Liquidity fell by $35 million.", "Interest rate risk rose in June.",
    ]
    assert all(sentence in receipt.excerpt for sentence in receipt.metadata["earnings_snippets"])


@pytest.mark.parametrize("failure", [
    _index("ex991.pdf", "../ex991.htm", "https://example.org/earnings.html", "ex992.htm"),
    httpx.Response(404), httpx.Response(429), httpx.Response(200, text="not JSON"),
    httpx.Response(200, json={"directory": {"item": None}}), httpx.ConnectError("offline"),
])
def test_missing_or_unusable_index_preserves_original_receipt(failure):
    (receipt,), _ = _fetch(_recent(), {ARCHIVE + "index.json": failure})
    assert receipt.url == ARCHIVE + "report.htm"
    assert "earnings_snippets" not in receipt.metadata and "exhibit_url" not in receipt.metadata


@pytest.mark.parametrize("form", ["8-K", "10-Q", "10-K"])
@pytest.mark.parametrize("failure", [httpx.Response(404), httpx.ReadTimeout("offline")])
def test_optional_document_failure_preserves_receipt_and_facts(form, failure):
    docs = {ARCHIVE + "index.json": _index("ex991.htm"),
            ARCHIVE + ("ex991.htm" if form == "8-K" else "report.htm"): failure}
    facts = {"GrossProfit": _usd(_fact(720_000, form=form))}
    (receipt,), _ = _fetch(_recent(form), docs, facts=facts)
    assert receipt.url == ARCHIVE + "report.htm"
    assert "Gross profit $720.0K" in receipt.excerpt
    assert "earnings_snippets" not in receipt.metadata


def test_throttling_abandons_only_optional_requests_for_batch():
    recent = {k: v * 2 for k, v in _recent().items()}
    recent["accessionNumber"][1] = "0000000077-26-000041"
    receipts, calls = _fetch(recent, {ARCHIVE + "index.json": httpx.Response(429)})
    assert len(receipts) == 2 and len(calls) == 2


def test_optional_filings_share_one_time_budget(monkeypatch):
    recent = {k: v * 2 for k, v in _recent("10-K").items()}
    recent["accessionNumber"][1] = "0000000077-26-000041"
    clock = [0.0]
    monkeypatch.setattr(edgar, "monotonic", lambda: clock[0])

    class SlowStream(httpx.SyncByteStream):
        def __iter__(self):
            clock[0] += 1.1
            yield b"Net income was $9 million. Revenue guidance was $12"
            pytest.fail("Read past the timeout")

    docs = {ARCHIVE + "report.htm": httpx.Response(200, stream=SlowStream())}
    receipts, calls = _fetch(recent, docs, timeout=1.0)
    assert len(receipts) == len(calls) == 2
    assert "Net income was $9 million." in receipts[0].excerpt
    assert "Revenue guidance" not in receipts[0].excerpt
    assert "earnings_snippets" not in receipts[1].metadata


def test_byte_limit_even_when_sec_ignores_range():
    class Stream(httpx.SyncByteStream):
        def __iter__(self):
            yield b"<p>Net income was $9 million.</p>".ljust(250_000)
            pytest.fail("Read beyond the first 250 KB")

    docs = {ARCHIVE + "index.json": _index("ex991.htm"),
            ARCHIVE + "ex991.htm": httpx.Response(200, stream=Stream())}
    (receipt,), calls = _fetch(_recent(), docs)
    assert calls[-1].headers["Range"] == "bytes=0-249999"
    assert "Net income was $9 million." in receipt.excerpt


@pytest.mark.parametrize("partial", [
    b"We expect revenue to reach $1.5\n", b"Our net income, in U.S. ", b"We expect revenue to reach $1.5<br>",
])
def test_truncation_discards_partial_sentences_even_at_wraps_or_abbreviations(partial):
    body = (b"Gross margin was 40%. " + partial).rjust(250_000) + b"billion in 2027."
    docs = {ARCHIVE + "index.json": _index("ex991.txt"),
            ARCHIVE + "ex991.txt": httpx.Response(200, content=body)}
    (receipt,), _ = _fetch(_recent(), docs)
    assert receipt.metadata["earnings_snippets"] == ["Gross margin was 40%."]
