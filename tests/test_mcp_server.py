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
