"""Glass House workbench contracts with real media, offline providers and separate sessions."""

import hashlib
import io
import json
import re
import tomllib
from pathlib import Path

import av
import httpx
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from test_calmtell_public import KEY, _plain as check_copy, _sse
from test_live_upload_api import JOBS, UPLOAD, _video, _wait
from test_v5_sue_contender import AUDIT, _row
from veritas.contenders import c7_veritas_v5_sue as sue
from veritas.workbench.app import create_app
from veritas.workbench.consumer import _plain, build_curated_samples, sample_id, translate_prediction_to_consumer_read

LOOKUP = "/api/receipts/lookup"
HISTORY = ("hist_clapper_2013_nsa", "hist_tobacco_1994_nicotine",
           "hist_holmes_2015_theranos", "hist_sbf_2022_ftx")


def _app(root, **kwargs):
    return create_app(root / "manifests", root / "reports", root / "artifacts", root / "cache",
                      root / "uploads", config_dir=root / "config", **kwargs)


def test_vfl_package():
    root = Path(__file__).resolve().parents[1]
    license_text = (root / "LICENSE").read_text(encoding="utf-8")
    assert "Vampire Free License" in license_text and "Version 1.0" in license_text
    assert "Copyright 2026 Aculeus Inc." in license_text
    assert "MIT License" not in license_text
    project = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    assert project["name"] == "veritas" and project["license"] == {"text": "VFL-1.0"}
    assert "Glass House" in project["description"] and "source-available" in project["description"]
    for rel in (
        "README.md",
        "src/veritas/mcp_cli.py",
        "src/veritas/receipts/mcp_server.py",
        "src/veritas/workbench/static/public/index.html",
        "src/veritas/workbench/static/public/app.js",
    ):
        text = (root / rel).read_text(encoding="utf-8").lower()
        assert "claude" not in text, f"Unexpected Claude reference in {rel}"
        assert "mit license" not in text, f"Unexpected MIT License reference in {rel}"


@pytest.mark.parametrize("term", ["ECE", "AUROC", "Platt", "FACS", "DeLong", "Brier", "OOF"])
def test_public_record_copy_and_standalone_jargon(term):
    sentence = "Congress received a recent receipt, SEC filing and court record at a Senate hearing on House testimony."
    assert _plain(sentence) == sentence
    check_copy({"receipt": sentence})
    assert not _plain(f"Result ({term}).")
    with pytest.raises(AssertionError):
        check_copy({"result": f"Result ({term})."})


def test_legacy_audits_and_public_verdict_labels():
    record = dict(receipt_id="R-01", source_type="court_record", title="Minutes",
                  citation="Court record, page 7", excerpt="The vote was in April.")
    verdicts = ["contradicts", "matches", "dodged", "qualified_or_omitted", "unverifiable"]
    rows = [dict(AUDIT, verdict=verdict, citation="Wrong source") for verdict in verdicts]
    read = translate_prediction_to_consumer_read(
        {"known_receipts": [record]}, {"extra": {"receipt_audits": rows}},
    )
    assert [a["verdict_label"] for a in read["receipt_audits"]] == [
        "Conflicts with record", "Matches record", "Dodged the question", "Qualified or omitted", "Needs a receipt",
    ]
    assert all(a["citation"] == record["citation"] for a in read["receipt_audits"])
    assert read["receipt_card"]["primary_citation"] == record["citation"]


def _records(request):
    if request.url.path == "/files/company_tickers.json":
        return httpx.Response(200, json={"0": {"ticker": "ABC", "cik_str": 12, "title": "ABC Ltd"}})
    if request.url.path == "/submissions/CIK0000000012.json":
        recent = dict(form=["10-K"], accessionNumber=["00012-26-001"], filingDate=["2026-03-02"],
                      primaryDocument=["report.htm"])
        return httpx.Response(200, json={"name": "ABC Ltd", "filings": {"recent": recent}})
    if request.url.path == "/api/xbrl/companyfacts/CIK0000000012.json":
        return httpx.Response(200, json={"facts": {}})
    if request.url.path == "/api/v2/search/spending_by_award/":
        assert request.method == "POST" and json.loads(request.content)["filters"]["keywords"] == ["ABC"]
        return httpx.Response(200, json={"results": [
            {"Award ID": f"A{i}", "generated_internal_id": f"CONT_{i}", "Recipient Name": "ABC"}
            for i in (1, 2)
        ]})
    if request.url.path == "/api/v2/agency/012/budgetary_resources/":
        return httpx.Response(200, json={"agency_data_by_year": [
            {"fiscal_year": 2026, "agency_budgetary_resources": 1500}
        ]})
    raise AssertionError(request.url.path)


@pytest.mark.parametrize("source,query,expected", [
    ("sec_edgar", " ABC ", "sec_12_0001226001"),
    ("usaspending_awards", "ABC", "usa_award_CONT_1"),
    ("usaspending_agency", "012", "usa_budget_012_FY2026"),
])
def test_lookup(tmp_path, source, query, expected):
    with TestClient(_app(tmp_path, receipts_transport=httpx.MockTransport(_records))) as client:
        response = client.post(LOOKUP, json=dict(source=source, query=query, limit=1))
        assert response.status_code == 200 and response.json()["diagnostic"] is None
        receipt, = response.json()["receipts"]
        assert receipt["receipt_id"] == expected and receipt["url"].startswith("https://")
        assert receipt["citation"] and receipt["excerpt"]


@pytest.mark.parametrize("source,service", [("congress", "Congress.gov"), ("fec", "OpenFEC")])
def test_lookup_missing_key(tmp_path, monkeypatch, source, service):
    for key in ("OPENFEC_API_KEY", "CONGRESS_API_KEY", "DATA_GOV_API_KEY"):
        monkeypatch.delenv(key, raising=False)
    with TestClient(_app(tmp_path, receipts_transport=httpx.MockTransport(_records))) as client:
        result = client.post(LOOKUP, json=dict(source=source, query="funding"))
        assert result.status_code == 200 and result.json()["receipts"] == []
        assert service in result.json()["diagnostic"] and "key not configured" in result.json()["diagnostic"]


def test_lookup_errors_and_cross_site(tmp_path, monkeypatch):
    monkeypatch.setenv("CONGRESS_API_KEY", "private-key")

    def unavailable(request):
        assert request.url.params["api_key"] == "private-key"
        return httpx.Response(503, text="private-key upstream error")

    with TestClient(_app(tmp_path, receipts_transport=httpx.MockTransport(unavailable))) as client:
        assert client.app.title == "Glass House — Open Public-Record & Video Accountability"
        for body in [dict(source="bad", query="ABC"), dict(source="sec_edgar", query=" "),
                     dict(source="fec", query="ABC", limit=-1), dict(source="usaspending_agency", query="abc")]:
            assert client.post(LOOKUP, json=body).status_code == 400
        response = client.post(LOOKUP, json=dict(source="congress", query="funding"))
        assert response.status_code == 502 and "private-key" not in response.text and "Traceback" not in response.text
        blocked = client.post(LOOKUP, headers={"sec-fetch-site": "cross-site"}, json={})
        assert blocked.status_code == 403 and blocked.json()["detail"] == "Open Glass House to continue."


def _check_card(client, cid, expected):
    url = f"/api/clips/{cid}/receipt-card"
    response = client.get(url)
    assert response.status_code == 200
    assert response.json() == expected == client.get(url).json()
    assert expected["clip_id"] == cid and re.fullmatch("[0-9a-f]{64}", expected["repro_hash"])
    png = client.get(url + ".png")
    assert png.status_code == 200 and png.headers["content-type"] == "image/png"
    assert png.content.startswith(b"\x89PNG\r\n\x1a\n")
    with Image.open(io.BytesIO(png.content)) as image:
        assert image.size == (1200, 675)
        image.verify()


def _assessment(bid, review, rid="user_r01"):
    row = _row(review)
    row["blind_id"] = bid
    row["receipt_audits"] = [
        dict(AUDIT, receipt_id=rid, benign_reading=""),
        dict(AUDIT, claim_text="There was another vote.", receipt_id="invented"),
    ]
    if review:
        row["receipt_audits"].append(dict(AUDIT, receipt_id=rid, claim_text="New claim."))
        row["then_vs_now_pairs"][0]["prior_quote"] = "A replacement quote."
    else:
        row["cues"].append(dict(row["cues"][0], start_s=1.4, indicator_code="selective_memory",
                                description="Remembers only the month."))
    return {"results": [row]}


def test_upload_evidence_prior_playback_and_privacy(tmp_path):
    calls = []

    def runner(stage, prompt, schema):
        review = (stage / "judge_items.json").is_file()
        calls.append(review)
        if review:
            assert not list(stage.glob("*.mp4"))
            assert schema == sue.v5_sue_review_output_schema()
            assert prompt.startswith(sue.V5_SUE_REVIEW_PROMPT_TEMPLATE)
        else:
            assert schema == sue.v5_sue_examiner_output_schema()
            assert prompt.startswith(sue.V5_SUE_EXAMINER_PROMPT_TEMPLATE)
            assert (stage / "prior.mp4").is_file() and not (stage / "reference.mp4").exists()
        item, = json.loads(next(stage.glob("*.json")).read_text(encoding="utf-8"))
        assert item["has_prior_video"] and not item["has_baseline"]
        assert [r["source_type"] for r in item["receipts"]] == ["user_text", "sec_edgar", "usaspending", "usaspending"]
        assert "PRIVATE" not in prompt
        return _assessment(item["blind_id"], review)

    app = _app(tmp_path, live_runner_fn=runner, receipts_transport=httpx.MockTransport(_records))
    previous = _video(220, "mov", seconds=8)
    with TestClient(app) as client:
        submitted = client.post(UPLOAD, files={
            "video": ("today.mp4", _video(seconds=3)), "prior_video": ("PRIVATE.mov", previous),
        }, data={"receipts_text": "Minutes from April https://example.org/vote",
                 "enable_public_records": "true", "public_record_query": " ABC "})
        assert submitted.status_code == 202
        job = _wait(client, submitted.json())
        assert calls == [False, True] and job["prior_sha256"] == hashlib.sha256(previous).hexdigest()
        cid = job["clip_id"]
        detail = client.get(f"/api/clips/{cid}").json()
        pred = detail["prediction"]
        assert pred["contender_id"] == sue.CONTENDER_ID and pred["raw_score"] == 0.85
        assert pred["decision"] == "ABSTAIN" and pred["citation_grounding_rate"] == 0.5
        assert pred["tba_clusters"][0]["indicator_count"] == 2
        assert pred["receipt_audits"][1]["receipt_id"] is None
        read = job["consumer_read"]
        assert read == detail["consumer_read"]
        assert len(read["qa_turns"]) == 2 and len(read["known_receipts"]) == 4
        assert read["then_vs_now_pairs"][0]["prior_quote"] == "I voted in April."
        good, bad = read["receipt_audits"]
        assert good["citation_verified"] and good["verdict_label"] == "Conflicts with record"
        assert good["url"] == "https://example.org/vote" and good["benign_reading"]
        assert not bad["citation_verified"] and bad["verdict_label"] == "Needs a receipt"
        assert bad["verdict"] == "unverifiable" and bad["url"] is bad["citation"] is None
        assert read["receipt_card"]["verdict_stamp"] == "CONFLICTS WITH RECORD"
        _check_card(client, cid, read["receipt_card"])
        assert job["prior_video_url"] == f"/api/video/{cid}_prior"
        prior = client.get(job["prior_video_url"])
        assert prior.status_code == 200 and prior.headers["content-type"] == "video/mp4"
        with av.open(io.BytesIO(prior.content)) as media:
            assert media.streams.video[0].codec_context.name == "h264"
        assert client.get("/api/status").json()["n_user_uploads"] == 1
        other = TestClient(app)
        for path in (job["prior_video_url"], f"/api/clips/{cid}/receipt-card", f"/api/clips/{cid}/receipt-card.png"):
            assert other.get(path).status_code == 404
        assert client.delete(f"{JOBS}/{job['job_id']}").status_code == 200
        assert client.get(job["prior_video_url"]).status_code == 404
        assert client.get(f"/api/clips/{cid}/receipt-card").status_code == 404


def test_public_records_offline_keeps_upload(tmp_path):
    def offline(request):
        raise httpx.ConnectError("private upstream message")

    def runner(stage, prompt, schema):
        item, = json.loads(next(stage.glob("*.json")).read_text(encoding="utf-8"))
        assert item["receipts"] == []
        return _assessment(item["blind_id"], (stage / "judge_items.json").exists())

    with TestClient(_app(tmp_path, live_runner_fn=runner, receipts_transport=httpx.MockTransport(offline))) as client:
        request = client.post(UPLOAD, files={"video": ("today.mp4", _video(seconds=3))},
                              data={"enable_public_records": "true", "public_record_query": "ABC"})
        job = _wait(client, request.json())
        assert "SEC EDGAR" in job["diagnostic"] and "USAspending" in job["diagnostic"]
        assert "private upstream" not in json.dumps(job)
        assert not job["consumer_read"]["then_vs_now_pairs"]
        assert job["consumer_read"]["receipt_card"]["verdict_stamp"] == "NEEDS RECEIPT"


def test_pasted_receipt_alone_and_invalid_prior(tmp_path):
    def runner(stage, prompt, schema):
        item, = json.loads(next(stage.glob("*.json")).read_text(encoding="utf-8"))
        receipt, = item["receipts"]
        assert receipt["source_type"] == "user_text" and not item["has_prior_video"]
        return _assessment(item["blind_id"], (stage / "judge_items.json").exists())

    def unexpected(request):
        raise AssertionError("A search term alone must never enable network access.")

    with TestClient(_app(tmp_path, live_runner_fn=runner, receipts_transport=httpx.MockTransport(unexpected))) as client:
        files = {"video": ("today.mp4", _video(seconds=3))}
        bad = client.post(UPLOAD, files=dict(files, prior_video=("bad.mp4", b"broken")))
        assert bad.status_code == 400 and client.get(JOBS).json() == []
        response = client.post(UPLOAD, files=files, data={"receipts_text": "April minutes", "public_record_query": "ABC"})
        job = _wait(client, response.json())
        assert job["consumer_read"]["receipt_audits"][0]["citation_verified"]
        assert client.get(job["video_url"] + "_prior").status_code == 404


def test_account_runner_sends_all_three_recordings_only_to_examiner(tmp_path):
    calls = []

    def provider(request):
        if request.method == "GET":
            return httpx.Response(200, json={"data": [{"id": "gpt-6.3-astra"}]})
        assert int(request.headers["content-length"]) == len(request.content)
        content = json.loads(request.content)["input"][0]["content"]
        bid = re.search(r'"blind_id": "(clip_\w+)"', content[0]["text"])[1]
        row = _assessment(bid, bool(calls))
        calls.append(content)
        return _sse({"type": "response.output_text.delta", "delta": json.dumps(row)},
                    {"type": "response.completed", "response": {"status": "completed"}})

    app = _app(tmp_path, openai_transport=httpx.MockTransport(provider))
    with TestClient(app) as client:
        assert client.post("/api/auth/api-key", json={"api_key": KEY}).status_code == 200
        response = client.post(UPLOAD, files={
            "video": ("target.mp4", _video(seconds=3)), "baseline_video": ("normal.mp4", _video(210)),
            "prior_video": ("old.mp4", _video(240, seconds=8)),
        })
        job = _wait(client, response.json())
        first, review = calls
        assert len(review) == 1 and review[0]["type"] == "input_text"
        assert sum(part["type"] == "input_audio" for part in first) == 3
        for name in ("prior", "reference", "target"):
            assert any(p.get("text", "").startswith(name + ".mp4 at ") for p in first)
        assert job["consumer_read"]["then_vs_now_pairs"]
        _check_card(client, job["clip_id"], job["consumer_read"]["receipt_card"])


def test_showcase_priority_projection_and_benchmark_fallback(tmp_path):
    path = tmp_path / "recording.mp4"
    path.write_bytes(_video(seconds=3))
    base = dict(clip_id="demo", dataset="examples", speaker_id="person", video_path=str(path),
                duration_seconds=3, domain="interview", label=0, tier="tier_a_public")
    clips = {"demo": base}
    predictions = {"demo": dict(clip_id="demo", decision="ABSTAIN", contender_id="c4_veritas_v2")}
    sample, = build_curated_samples(clips, predictions, tmp_path)
    assert sample["clip_id"] == sample_id("demo") and not sample["consumer_read"]["is_historical_showcase"]
    for i, cid in enumerate(reversed(HISTORY)):
        clips[cid] = dict(base, clip_id=cid, dataset="historical_showcase" if i else "examples",
                          speaker_id=cid, is_historical_showcase=not i, speaker_role="Witness",
                          event_title="Public testimony", event_date="2013-03-12",
                          notes="The Senate received a recent filing for the hearing.",
                          known_receipts=[dict(receipt_id="R-01", source_type="court_record", title="Minutes",
                                               citation="Court record, page 7", excerpt="The vote was in April.")])
        predictions[cid] = dict(clip_id=cid, contender_id="c7_glasshouse_historical_showcase",
                                receipt_audits=[AUDIT], known_receipts=[])
    samples = build_curated_samples(clips, predictions, tmp_path)
    assert [s["clip_id"] for s in samples] == [sample_id(cid) for cid in HISTORY]
    assert [s["arena"] for s in samples] == ["congressional_hearing"] * 2 + ["ceo_qa"] * 2
    manifests = tmp_path / "manifests"
    manifests.mkdir()
    (manifests / "demo.json").write_text(json.dumps([base]))
    reports = tmp_path / "reports" / "predictions"
    reports.mkdir(parents=True)
    (reports / "c4_veritas_v2.json").write_text(json.dumps([dict(predictions["demo"], clip_id=k) for k in clips]))
    with TestClient(_app(tmp_path)) as client:
        fallback, = client.get("/api/samples").json()
        assert fallback == sample
        _check_card(client, fallback["clip_id"], fallback["consumer_read"]["receipt_card"])
    (manifests / "demo.json").write_text(json.dumps(list(clips.values())))
    (reports / "c7_glasshouse_historical_showcase.json").write_text(json.dumps([predictions[k] for k in HISTORY]))
    with TestClient(_app(tmp_path)) as client:
        assert client.get("/api/samples").json() == samples
        for sample in samples:
            cid = sample["clip_id"]
            assert sample["is_historical_showcase"] and sample["speaker_role"] == "Witness"
            assert sample["subtitle"].startswith("The Senate received")
            assert sample["receipt_card_url"] == f"/api/clips/{cid}/receipt-card"
            assert sample["receipt_card_png_url"] == sample["receipt_card_url"] + ".png"
            read = sample["consumer_read"]
            assert read == client.get(f"/api/clips/{cid}").json()["consumer_read"]
            assert read["receipt_card"]["primary_citation"] == "Court record, page 7"
            assert read["receipt_card"]["is_historical_showcase"]
            _check_card(client, cid, read["receipt_card"])
