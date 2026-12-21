"""Protocol, security, forensic-invariant, and live stdio tests for Glass House MCP."""

from __future__ import annotations

import base64
import io
import json
import subprocess
import sys

from PIL import Image

from veritas.receipts.mcp_server import GlassHouseMCPServer
from veritas.receipts.models import ReceiptItem


def _sample_record() -> dict:
    return ReceiptItem(
        receipt_id="sec_ba_10k_2025",
        source_type="sec_edgar",
        title="Boeing Co Form 10-K (FY2024)",
        citation="SEC EDGAR · Boeing Co 10-K (2025-02-03)",
        url="https://www.sec.gov/Archives/edgar/data/12927/000001292725000008/ba-20241231.htm",
        excerpt="Free cash flow was -$14.3 billion in fiscal year 2024.",
        period_or_date="2025-02-03",
    ).model_dump(mode="json")


def test_mcp_initialize_discovery_resources_and_prompts():
    sample_cases = [{
        "slug": "warren-buffett",
        "speaker": "Warren Buffett",
        "speaker_role": "CEO, Berkshire Hathaway",
        "title": "2010 FCIC Hearing",
        "event_date": "2010-06-02",
        "arena": "corporate",
        "consumer_read": {
            "deception_confidence": {"score_pct": 12, "band": "low"},
            "receipt_card": {
                "clip_id": "hist_buffett_2010_fcic",
                "speaker": "Warren Buffett",
                "event_title": "2010 FCIC Hearing",
                "quote_on_tape": "We've never bought a credit default swap.",
                "quote_timestamp_label": "0:11",
                "verdict_stamp": "MATCHES RECORD",
                "primary_citation": "Berkshire Hathaway 10-K (2010)",
                "primary_url": "https://www.sec.gov/Archives/edgar/data/1067983/000119312510043450/d10k.htm",
                "benign_counter_read": "Direct answer supported by the 10-K.",
                "sharpest_follow_up": "What collateral terms applied to those contracts?",
                "repro_hash": "a" * 64,
                "deception_confidence": {"score_pct": 12, "band": "low", "channels": [], "tells_summary": {"items": []}},
            },
        },
    }]
    server = GlassHouseMCPServer(
        local_mode=False,
        samples_loader=lambda: sample_cases,
        leaderboard_loader=lambda: {"contenders": [{"id": "v5", "auroc": 0.9722}]},
    )

    init = server.handle_message({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "test", "version": "1"}},
    })
    assert init["result"]["protocolVersion"] == "2025-06-18"
    assert init["result"]["serverInfo"]["name"] == "glass-house"
    assert server.handle_message({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None
    assert server.handle_message({"jsonrpc": "2.0", "id": 2, "method": "ping"})["result"] == {}

    tools = server.handle_message({"jsonrpc": "2.0", "id": 3, "method": "tools/list"})["result"]["tools"]
    names = {t["name"] for t in tools}
    assert names == {
        "search_public_records",
        "resolve_video_link",
        "verify_and_score_claims",
        "list_historical_cases",
        "get_case_evidence",
    }

    resources = server.handle_message({"jsonrpc": "2.0", "id": 4, "method": "resources/list"})["result"]["resources"]
    uris = {r["uri"] for r in resources}
    assert {"glasshouse://cases", "glasshouse://leaderboard", "glasshouse://cases/warren-buffett"} <= uris
    read_case = server.handle_message({
        "jsonrpc": "2.0", "id": 5, "method": "resources/read", "params": {"uri": "glasshouse://cases/warren-buffett"}
    })["result"]["contents"][0]["text"]
    assert "Warren Buffett" in read_case

    prompts = server.handle_message({"jsonrpc": "2.0", "id": 6, "method": "prompts/list"})["result"]["prompts"]
    assert prompts[0]["name"] == "audit_public_statement"
    prompt = server.handle_message({
        "jsonrpc": "2.0",
        "id": 7,
        "method": "prompts/get",
        "params": {"name": "audit_public_statement", "arguments": {"video_or_statement": "https://x.com/i/status/1"}},
    })["result"]
    assert "verify_and_score_claims" in prompt["messages"][0]["content"]["text"]


def test_mcp_verify_claims_enforces_citations_steelman_ceilings_and_png():
    server = GlassHouseMCPServer(local_mode=False)

    # 1. Fabricated receipt_id is mechanically stripped and behavioral-only score stays <= 62%.
    fake_res = server.call_tool("verify_and_score_claims", {
        "speaker": "Example CEO",
        "transcript": "We were cash flow positive all year.",
        "claims": [{
            "claim_text": "We were cash flow positive all year.",
            "receipt_id": "fabricated_id_999",
            "verdict": "contradicts",
            "explanation": "The speaker lied about cash flow.",
            "benign_reading": "",
        }],
        "records": [_sample_record()],
    })
    assert fake_res["isError"] is False
    data = fake_res["structuredContent"]
    assert data["receipt_audits"][0]["citation_verified"] is False
    assert data["receipt_audits"][0]["verdict"] == "unverifiable"
    assert "lied" not in data["receipt_audits"][0]["explanation"].lower()
    assert data["deception_confidence"]["score_pct"] <= 62

    # 2. Verified match caps confidence <= 28%.
    match_res = server.call_tool("verify_and_score_claims", {
        "speaker": "Example CEO",
        "transcript": "Free cash flow was negative fourteen point three billion in 2024.",
        "claims": [{
            "claim_text": "Free cash flow was negative fourteen point three billion in 2024.",
            "receipt_id": "sec_ba_10k_2025",
            "verdict": "matches",
            "explanation": "The 2025 10-K reports -$14.3 billion in FY2024 free cash flow.",
            "benign_reading": "Statement aligns directly with the audited 10-K.",
        }],
        "records": [_sample_record()],
    })
    assert match_res["structuredContent"]["deception_confidence"]["score_pct"] <= 28
    assert match_res["structuredContent"]["receipt_card"]["verdict_stamp"] == "MATCHES RECORD"

    # 3. Verified contradiction with blank benign_reading triggers steel-man invariant + PNG Receipt Card block.
    contradict_res = server.call_tool("verify_and_score_claims", {
        "speaker": "Example CEO",
        "event_title": "Q4 Earnings Call",
        "transcript": "We were cash flow positive throughout fiscal 2024.",
        "claims": [{
            "claim_text": "We were cash flow positive throughout fiscal 2024.",
            "receipt_id": "sec_ba_10k_2025",
            "verdict": "contradicts",
            "explanation": "The FY2024 10-K reports -$14.3 billion in free cash flow.",
            "benign_reading": "",
            "video_start_s": 14.2,
            "video_end_s": 18.0,
        }],
        "records": [_sample_record()],
        "include_receipt_card_png": True,
    })
    assert contradict_res["isError"] is False
    assert contradict_res["structuredContent"]["receipt_audits"][0]["benign_reading"]
    assert contradict_res["structuredContent"]["receipt_card"]["verdict_stamp"] == "CONFLICTS WITH RECORD"
    assert contradict_res["structuredContent"]["receipt_card"]["quote_timestamp_label"] == "0:14"
    assert len(contradict_res["structuredContent"]["receipt_card"]["repro_hash"]) == 64
    img_blocks = [b for b in contradict_res["content"] if b.get("type") == "image"]
    assert len(img_blocks) == 1 and img_blocks[0]["mimeType"] == "image/png"
    with Image.open(io.BytesIO(base64.b64decode(img_blocks[0]["data"]))) as im:
        assert im.format == "PNG" and im.size == (1200, 675)


def test_mcp_ssrf_blocked_on_resolve_video_link():
    server = GlassHouseMCPServer(local_mode=False)
    for bad in ("http://127.0.0.1:8123/secret.mp4", "https://169.254.169.254/latest/meta-data"):
        res = server.call_tool("resolve_video_link", {"url": bad})
        assert res["isError"] is True


def test_local_stdio_mcp_subprocess_handshake_is_pure_jsonrpc():
    requests = "\n".join([
        json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-03-26"}}),
        json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}),
        json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/list"}),
        json.dumps({"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "list_historical_cases", "arguments": {}}}),
    ]) + "\n"
    proc = subprocess.run(
        [sys.executable, "-m", "veritas.mcp_cli"],
        input=requests,
        text=True,
        capture_output=True,
        timeout=30,
        check=True,
    )
    lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
    assert len(lines) == 3, proc.stdout
    init, tools_res, cases_res = (json.loads(ln) for ln in lines)
    assert init["id"] == 1 and init["result"]["serverInfo"]["name"] == "glass-house"
    tool_names = {t["name"] for t in tools_res["result"]["tools"]}
    assert "transcribe_and_scan_video" in tool_names
    assert "search_public_records" in tool_names
    assert cases_res["id"] == 3 and cases_res["result"]["isError"] is False


def test_treasury_fiscal_connector_and_mcp_source():
    import httpx

    from veritas.receipts.treasury import fetch_treasury_fiscal_receipts

    def mock_treasury(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "debt_to_penny" in url:
            return httpx.Response(200, json={"data": [{
                "record_date": "2026-12-17",
                "tot_pub_debt_out_amt": "40859375553777.73",
                "debt_held_public_amt": "33080000000000.00",
                "intragov_hold_amt": "7779375553777.73",
            }]})
        if "mts_table_1" in url:
            return httpx.Response(200, json={"data": [
                {
                    "record_date": "2026-11-30",
                    "parent_id": "null",
                    "classification_id": "100",
                    "classification_desc": "FY 2026",
                    "src_line_nbr": "1",
                    "record_fiscal_year": "2027",
                    "current_month_gross_rcpt_amt": "null",
                    "current_month_gross_outly_amt": "null",
                    "current_month_dfct_sur_amt": "null",
                },
                {
                    "record_date": "2026-11-30",
                    "parent_id": "100",
                    "classification_id": "114",
                    "classification_desc": "Year-to-Date",
                    "src_line_nbr": "14",
                    "record_fiscal_year": "2027",
                    "current_month_gross_rcpt_amt": "5403327905593.58",
                    "current_month_gross_outly_amt": "7391653677665.93",
                    "current_month_dfct_sur_amt": "1988325772072.35",
                },
                {
                    "record_date": "2026-11-30",
                    "parent_id": "null",
                    "classification_id": "200",
                    "classification_desc": "FY 2027",
                    "src_line_nbr": "15",
                    "record_fiscal_year": "2027",
                    "current_month_gross_rcpt_amt": "null",
                    "current_month_gross_outly_amt": "null",
                    "current_month_dfct_sur_amt": "null",
                },
                {
                    "record_date": "2026-11-30",
                    "parent_id": "200",
                    "classification_id": "218",
                    "classification_desc": "Year-to-Date",
                    "src_line_nbr": "18",
                    "record_fiscal_year": "2027",
                    "current_month_gross_rcpt_amt": "726039585848.68",
                    "current_month_gross_outly_amt": "511015450650.91",
                    "current_month_dfct_sur_amt": "-215024135197.77",
                },
            ]})
        if "avg_interest_rates" in url:
            return httpx.Response(200, json={"data": [{
                "record_date": "2026-11-30",
                "security_desc": "Total Interest-bearing Debt",
                "avg_interest_rate_amt": "3.312",
            }]})
        raise AssertionError(f"Unexpected URL: {url}")

    recs = fetch_treasury_fiscal_receipts("national debt deficit interest rate 2026", limit=6, transport=httpx.MockTransport(mock_treasury))
    assert len(recs) == 4
    assert len({r.receipt_id for r in recs}) == 4
    assert any("$40.86 trillion" in r.excerpt for r in recs)
    assert any("FY 2027" in r.title and "surplus $215.02 billion" in r.excerpt and "$-" not in r.excerpt and "-$" not in r.excerpt for r in recs)
    assert any("FY 2026" in r.title and "deficit $1.99 trillion" in r.excerpt for r in recs)
    assert any("3.312%" in r.excerpt for r in recs)
    assert all(r.source_type == "treasury_fiscal" and r.url.startswith("https://fiscaldata.treasury.gov/") for r in recs)

    server = GlassHouseMCPServer(local_mode=False, transport=httpx.MockTransport(mock_treasury))
    res = server.call_tool("search_public_records", {"source": "treasury_fiscal", "query": "national debt", "limit": 2})
    assert res["isError"] is False and res["structuredContent"]["count"] == 1


def test_youtube_innertube_keyless_transcript_and_share_card_url(monkeypatch):
    import httpx

    from veritas.receipts import video_links as vl

    monkeypatch.setattr(vl, "_resolve_host_ips", lambda host: ["142.250.80.46"])

    def mock_yt(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "oembed" in url:
            return httpx.Response(200, json={"author_name": "C-SPAN", "title": "Senate Hearing 2026"})
        if "youtubei/v1/player" in url:
            return httpx.Response(200, json={
                "videoDetails": {"lengthSeconds": "45"},
                "captions": {"playerCaptionsTracklistRenderer": {"captionTracks": [
                    {"languageCode": "en", "baseUrl": "https://www.youtube.com/api/timedtext?v=9hE5-98ZeCg&lang=en"},
                ]}},
            })
        if "api/timedtext" in url:
            xml = (
                '<?xml version="1.0" encoding="utf-8"?>'
                '<timedtext format="3"><body>'
                '<p t="1200" d="3100">We never collected bulk records.</p>'
                '<p t="5000" d="2400">Not wittingly &amp; never intentionally.</p>'
                '</body></timedtext>'
            )
            return httpx.Response(200, text=xml)
        raise AssertionError(f"Unexpected URL: {url}")

    server = GlassHouseMCPServer(local_mode=False, transport=httpx.MockTransport(mock_yt))
    resolved = server.call_tool("resolve_video_link", {"url": "https://www.youtube.com/watch?v=9hE5-98ZeCg"})
    assert resolved["isError"] is False
    sc = resolved["structuredContent"]
    assert sc["speaker"] == "C-SPAN" and sc["duration_seconds"] == 45.0
    assert "We never collected bulk records." in sc["transcript"]
    assert "Not wittingly & never intentionally." in sc["transcript"]
    assert len(sc["transcript_segments"]) == 2 and sc["transcript_segments"][0]["start_s"] == 1.2

    saved_calls = []
    server2 = GlassHouseMCPServer(local_mode=True, png_saver=lambda spk, h, raw: (saved_calls.append(len(raw)) or f"/tmp/{spk}-{h[:8]}.png"))
    verify = server2.call_tool("verify_and_score_claims", {
        "speaker": "Example CEO",
        "transcript": "We were cash flow positive.",
        "claims": [{
            "claim_text": "We were cash flow positive.",
            "receipt_id": "sec_ba_10k_2025",
            "verdict": "contradicts",
            "explanation": "10-K shows negative cash flow.",
            "benign_reading": "May refer to a single division.",
        }],
        "records": [_sample_record()],
        "include_receipt_card_png": True,
    })
    out = verify["structuredContent"]
    assert out["share_card_url"].startswith("https://glass-house.app/#card=")
    assert out["saved_png_path"].endswith(".png") and saved_calls and saved_calls[0] > 5000
    # Verify share_card_url decodes back cleanly.
    encoded = out["share_card_url"].split("#card=", 1)[1]
    decoded = json.loads(base64.urlsafe_b64decode(encoded + "=" * (-len(encoded) % 4)).decode("utf-8"))
    assert decoded["s"] == "Example CEO" and decoded["v"] == "CONFLICTS WITH RECORD"


def test_local_mcp_qa_windows_and_multimodal_keyframes(tmp_path):
    from test_live_upload_api import _video
    from veritas.mcp_cli import _detect_qa_windows, _extract_keyframes

    wins = _detect_qa_windows([
        {"start_s": 0.0, "end_s": 4.2, "text": "Does the NSA collect data on millions of Americans?"},
        {"start_s": 4.5, "end_s": 7.0, "text": "No sir, not wittingly."},
    ], 30.0)
    assert wins == [(4.2, 9.2)]

    vid = tmp_path / "sample.mp4"
    vid.write_bytes(_video())
    stamps, jpegs = _extract_keyframes(vid, 1.0, count=2)
    assert len(stamps) >= 1 and len(jpegs) == len(stamps)
    assert all(b.startswith(b"\xff\xd8\xff") for b in jpegs)

    server = GlassHouseMCPServer(
        local_mode=True,
        local_video_scanner=lambda args: {
            "filename": "sample.mp4",
            "transcript": "Test speech.",
            "segments": [],
            "behavioral_tells": [],
            "keyframe_timestamps_s": stamps,
            "_keyframes_jpeg": jpegs,
        },
    )
    res = server.call_tool("transcribe_and_scan_video", {"video_path": str(vid)})
    assert res["isError"] is False
    assert "_keyframes_jpeg" not in res["structuredContent"]
    imgs = [b for b in res["content"] if b.get("type") == "image"]
    assert len(imgs) == len(jpegs) and all(b["mimeType"] == "image/jpeg" for b in imgs)


def test_bls_economy_and_fda_enforcement_connectors():
    import httpx

    from veritas.receipts.bls import fetch_bls_economy_receipts
    from veritas.receipts.fda import fetch_fda_enforcement_receipts

    def mock_bls(request: httpx.Request) -> httpx.Response:
        assert "api.bls.gov" in str(request.url)
        return httpx.Response(200, json={
            "status": "REQUEST_SUCCEEDED",
            "Results": {"series": [
                {
                    "seriesID": "CUUR0000SA0",
                    "data": [
                        {"year": "2026", "period": "M11", "periodName": "November", "value": "336.040", "footnotes": [{}]},
                        {"year": "2025", "period": "M11", "periodName": "November", "value": "325.000", "footnotes": [{}]},
                    ],
                },
                {
                    "seriesID": "LNS14000000",
                    "data": [
                        {"year": "2026", "period": "M11", "periodName": "November", "value": "4.0", "footnotes": [{}]},
                        {"year": "2025", "period": "M11", "periodName": "November", "value": "4.2", "footnotes": [{}]},
                    ],
                },
                {
                    "seriesID": "CES0000000001",
                    "data": [
                        {"year": "2026", "period": "M11", "periodName": "November", "value": "159209", "footnotes": [{"code": "P"}]},
                        {"year": "2026", "period": "M10", "periodName": "October", "value": "159009", "footnotes": [{}]},
                        {"year": "2025", "period": "M11", "periodName": "November", "value": "157209", "footnotes": [{}]},
                    ],
                },
                {
                    "seriesID": "CES0500000003",
                    "data": [
                        {"year": "2026", "period": "M11", "periodName": "November", "value": "38.10", "footnotes": [{"code": "P"}]},
                        {"year": "2025", "period": "M11", "periodName": "November", "value": "36.50", "footnotes": [{}]},
                    ],
                },
            ]},
        })

    bls_recs = fetch_bls_economy_receipts("inflation jobs unemployment wages 2026", limit=6, transport=httpx.MockTransport(mock_bls))
    assert len(bls_recs) == 4
    assert any("+3.40% year-over-year" in r.excerpt for r in bls_recs)
    assert any("4.0%" in r.excerpt and "-0.2 percentage points" in r.excerpt for r in bls_recs)
    assert any("159.21 million jobs" in r.excerpt and "+200,000" in r.excerpt for r in bls_recs)
    assert any("$38.10/hour" in r.excerpt for r in bls_recs)
    assert all(r.source_type == "bls_economy" and r.url.startswith("https://data.bls.gov/timeseries/") for r in bls_recs)

    def mock_fda(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "/device/enforcement.json" in url:
            return httpx.Response(200, json={"results": [{
                "recall_number": "Z-0514-2027",
                "event_id": "100150",
                "recalling_firm": "Medtronic Inc",
                "classification": "Class II",
                "status": "Ongoing",
                "recall_initiation_date": "20261014",
                "report_date": "20261202",
                "reason_for_recall": "Software anomaly may interrupt pump delivery.",
                "product_description": "MiniMed Insulin Infusion Pump",
            }]})
        if "/drug/enforcement.json" in url:
            return httpx.Response(404, json={"error": {"code": "NOT_FOUND", "message": "No matches found!"}})
        if "/food/enforcement.json" in url:
            return httpx.Response(404, json={"error": {"code": "NOT_FOUND", "message": "No matches found!"}})
        raise AssertionError(f"Unexpected FDA URL: {url}")

    fda_recs = fetch_fda_enforcement_receipts("Medtronic; drop table", limit=4, transport=httpx.MockTransport(mock_fda))
    assert len(fda_recs) == 1
    assert fda_recs[0].source_type == "fda_enforcement"
    assert "Class II recall (Ongoing) by Medtronic Inc" in fda_recs[0].excerpt
    assert "Z-0514-2027" in fda_recs[0].citation and fda_recs[0].url.startswith("https://api.fda.gov/device/enforcement.json")

    server = GlassHouseMCPServer(local_mode=False, transport=httpx.MockTransport(mock_fda))
    res = server.call_tool("search_public_records", {"source": "fda_enforcement", "query": "Medtronic", "limit": 2})
    assert res["isError"] is False and res["structuredContent"]["count"] == 1


def test_mcp_directory_manifests_match_schema():
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    srv = json.loads((root / "server.json").read_text(encoding="utf-8"))
    assert srv["$schema"] == "https://static.modelcontextprotocol.io/schemas/2025-12-11/server.schema.json"
    assert srv["name"] == "io.github.Aculeus-inc/glass-house"
    assert 1 <= len(srv["description"]) <= 100
    assert srv["remotes"] == [{"type": "streamable-http", "url": "https://glass-house.app/api/mcp"}]
    assert srv["repository"]["url"] == "https://github.com/Aculeus-inc/glass-house"

    glama = json.loads((root / "glama.json").read_text(encoding="utf-8"))
    assert glama["$schema"] == "https://glama.ai/mcp/schemas/server.json"
    assert "Jeremyaculeus" in glama["maintainers"]
