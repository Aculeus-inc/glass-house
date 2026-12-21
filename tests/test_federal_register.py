"""Offline Federal Register lookup and downloadable evidence through both APIs."""

import json
import re
import runpy
import sys
from urllib.parse import quote

import httpx
import pytest
from fastapi.testclient import TestClient

import test_vercel_bundle as vercel
from test_glasshouse_api import _app, _assessment
from test_live_upload_api import JOBS, UPLOAD, _video, _wait
from test_vercel_bundle import bundle, upstream, video
from veritas.features.microexpression_scan import TellScanResult
from veritas.receipts import ReceiptItem
from veritas.receipts.federal_register import fetch_federal_register_receipts
from veritas.workbench import consumer

API = "https://www.federalregister.gov/api/v1/documents.json"
DOCUMENT = {
    "document_number": "2026-01234", "type": "Rule", "publication_date": "2026-01-09",
    "agencies": [{"name": "Energy Department"}, {"name": "Office of Science"}],
    "title": "  Clean\t energy\n standards  ",
    "html_url": "https://www.federalregister.gov/documents/2026/01/09/2026-01234",
    "pdf_url": "https://www.govinfo.gov/content/pkg/FR-2026-01-09/pdf/2026-01234.pdf",
    "abstract": "New\n standards for buildings.",
    "excerpts": '<p>Power &amp; <em>light</em>.\x00</p><script>unsafe()</script><style>hidden</style>',
    "effective_on": "2026-03-01", "docket_ids": ["ENE-123", "ENE-456"],
}


def _results(*rows, **options):
    calls = []

    def respond(request):
        calls.append(request)
        return httpx.Response(200, json={"results": rows})

    items = fetch_federal_register_receipts("  energy & fuel  ", transport=httpx.MockTransport(respond), **options)
    request, = calls
    return items, request


def test_federal_register_request_and_receipt(monkeypatch):
    monkeypatch.delenv("SEC_USER_AGENT", raising=False)
    (item,), request = _results(DOCUMENT, DOCUMENT, limit=1)
    assert request.method == "GET" and request.url.copy_with(query=None) == httpx.URL(API)
    assert dict(request.url.params) == {"conditions[term]": "energy & fuel", "per_page": "1", "order": "relevance"}
    assert request.headers["user-agent"] == "Glass House (postmaster@glass-house.app)"
    assert set(request.extensions["timeout"].values()) == {15.0}
    assert isinstance(item, ReceiptItem) and item.source_type == "public_record"
    assert item.receipt_id == "fedreg_2026-01234" and item.title == "Clean energy standards"
    assert item.url == DOCUMENT["html_url"] and item.period_or_date == DOCUMENT["publication_date"]
    assert item.citation == (
        "Federal Register · Energy Department, Office of Science · Rule · Doc. 2026-01234 · 2026-01-09"
    )
    assert item.metadata == {
        "document_number": "2026-01234", "document_type": "Rule", "agencies": ["Energy Department", "Office of Science"],
        "pdf_url": DOCUMENT["pdf_url"], "effective_on": "2026-03-01",
    }
    for text in ("New standards for buildings.", "Power & light", "2026-03-01", "ENE-123", "ENE-456"):
        assert text in item.excerpt
    assert item.excerpt == " ".join(item.excerpt.split())
    assert not re.search(r"[<>\x00-\x1f\x7f]|unsafe|hidden", item.excerpt)


def test_federal_register_limits_agent_and_timeout(monkeypatch):
    monkeypatch.setenv("SEC_USER_AGENT", "Environment (env@example.org)")
    items, request = _results(*([DOCUMENT] * 101), limit=101)
    assert len(items) == len({item.receipt_id for item in items}) == 100
    assert request.url.params["per_page"] == "100"
    assert request.headers["user-agent"] == "Environment (env@example.org)"
    items, request = _results(user_agent="Explicit (user@example.org)", timeout=2.5)
    assert items == [] and request.headers["user-agent"] == "Explicit (user@example.org)"
    assert set(request.extensions["timeout"].values()) == {2.5}


def test_federal_register_unique_slugs_and_plain_text():
    numbers = ["2026-01234", "2026-01234", "2026-01234_2", "A B/3", "A B/3", "Å B/3"]
    rows = [dict(DOCUMENT, document_number=n, title="X" * 300, abstract=None,
                 excerpts="Only <strong>this</strong> &lt;img src=x&gt; remains.") for n in numbers]
    items, _ = _results(*rows, limit=len(rows))
    assert len(items) == len({item.receipt_id for item in items}) == len(numbers)
    for item in items:
        assert re.fullmatch(r"fedreg_[a-zA-Z0-9_-]+", item.receipt_id)
        assert len(item.title) == 240 and "Only this" in item.excerpt
        assert "<" not in item.excerpt and ">" not in item.excerpt


@pytest.mark.parametrize("url", [
    "javascript:alert(1)", "http://example.org/rule", "https:///no-host", "https://bad host/file",
    "https://example.org:invalid/file", "https://[broken", "https:incomplete", "https://x.com\\path", None,
])
def test_federal_register_rejects_invalid_links(url):
    (item,), _ = _results(dict(DOCUMENT, html_url=url, pdf_url=url))
    assert item.url is None and item.metadata["pdf_url"] is None


@pytest.mark.parametrize("query,limit", [("", 1), (" \t ", 1), ("energy", 0), ("energy", -1)])
def test_federal_register_empty_input_never_calls_upstream(query, limit):
    transport = httpx.MockTransport(lambda request: pytest.fail("Unexpected Federal Register request"))
    assert fetch_federal_register_receipts(query, limit=limit, transport=transport) == []


@pytest.mark.parametrize("status,body,message", [
    (500, "private error", "HTTP 500"), (200, "private error", "invalid JSON"), (200, "[]", "unexpected response"),
    (200, '{"results":{}}', "unexpected response"),
])
def test_federal_register_errors(status, body, message):
    transport = httpx.MockTransport(lambda request: httpx.Response(status, text=body))
    with pytest.raises(RuntimeError, match=message) as error:
        fetch_federal_register_receipts("energy", transport=transport)
    assert "private error" not in str(error.value)


@pytest.fixture(scope="module")
def hosted_app(bundle):
    # Keep lazy imports bound to this build until its last request completes.
    def unload_receipts():
        return {name: sys.modules.pop(name) for name in tuple(sys.modules)
                if name.partition(".")[0] == "veritas_receipts"}

    previous = unload_receipts()
    try:
        with pytest.MonkeyPatch.context() as patch:
            patch.syspath_prepend(str(bundle / "api"))
            yield runpy.run_path(str(bundle / "api/index.py"))["app"]
    finally:
        unload_receipts()
        sys.modules.update(previous)


@pytest.mark.parametrize("runtime", ["local", "vercel"])
def test_lookup_through_api(runtime, request, tmp_path, upstream):
    responses, calls = upstream
    url = str(httpx.URL(API, params={"conditions[term]": "clean energy", "per_page": 1, "order": "relevance"}))
    responses[url] = httpx.Response(200, json={"results": [DOCUMENT]})
    app = _app(tmp_path) if runtime == "local" else request.getfixturevalue("hosted_app")
    with TestClient(app, base_url=vercel.SITE) as client:
        body = {"source": "federal_register", "query": " clean energy ", "limit": 1}
        response = client.post(vercel.LOOKUP, json=body)
        assert response.status_code == 200 and response.json()["diagnostic"] is None
        receipt, = response.json()["receipts"]
        assert receipt["receipt_id"] == "fedreg_2026-01234" and receipt["url"] == DOCUMENT["html_url"]
        assert receipt["source_type"] == "public_record" and "Power & light" in receipt["excerpt"]
        assert calls.keys() == responses.keys()
        assert "authorization" not in calls[url].headers and "cookie" not in calls[url].headers
        calls.clear()
        responses[url] = httpx.Response(500, text="private error")
        error = client.post(vercel.LOOKUP, json=body)
        assert error.status_code == 502 and "private error" not in error.text


def _check_export(client, cid, *, local_crop=None):
    url = f"/api/clips/{cid}"
    detail = client.get(url).json()
    read = detail["consumer_read"]
    card = client.get(url + "/receipt-card").json()
    response = client.get(url + "/evidence.json")
    assert response.status_code == 200 and response.headers["content-type"] == "application/json"
    assert response.headers["content-disposition"] == f'attachment; filename="{cid}-evidence.json"'
    assert "no-store" in response.headers["cache-control"]
    data = response.json()
    assert data["schema_version"] == "glass-house-evidence-v1" and data["license"] == "VFL-1.0"
    assert data["clip_id"] == cid and data["source_url"] == detail["clip"].get("source_url")
    for key in ("speaker", "event_title", "event_date", "is_historical_showcase", "receipt_audits", "known_receipts"):
        assert data[key] == read[key]
    assert data["receipt_card"] == card == read["receipt_card"]
    assert re.fullmatch("[0-9a-f]{64}", card["repro_hash"])
    assert data["deception_confidence"] == read["deception_confidence"] == card["deception_confidence"]
    assert data["tells_scan"] == data["deception_confidence"]["tells_summary"]["items"]
    expected = read["tells_scan"]
    if local_crop:
        assert [row["crop_path"] for row in expected if row["crop_path"]] == [local_crop]
        expected = [dict(row, crop_path=None) for row in expected]
    assert data["tells_scan"] == expected
    assert len(data["tells_scan"]) == len({row["tell_id"] for row in data["tells_scan"]}) == 14
    assert not re.search(r"[A-Za-z]:\\|/api/artifact\?|/tmp/|/home/|file://", response.text)
    assert not {"clip", "prediction", "local_telemetry", "video_path", "filename"} & data.keys()
    return data


def test_vercel_showcase_exports(hosted_app):
    with TestClient(hosted_app, base_url=vercel.SITE) as client:
        samples = client.get("/api/samples").json()
        assert len(samples) == 6
        for sample in samples:
            data = _check_export(client, sample["clip_id"])
            assert data["is_historical_showcase"] and data["source_url"].startswith("https://")
        assert client.get("/api/clips/missing/evidence.json").status_code == 404


def _local_showcase(tmp_path, video, **changes):
    path = tmp_path / "private.mp4"
    path.write_bytes(video)
    clip = vercel._json(vercel.ROOT / "data/manifests/historical_showcase.json")[0]
    clip.update(video_path=str(path), **changes)
    manifest = tmp_path / "manifests/sample.json"
    manifest.parent.mkdir()
    manifest.write_text(json.dumps([clip]), encoding="utf-8")
    report = tmp_path / "reports/predictions/c7_glasshouse_historical_showcase.json"
    report.parent.mkdir(parents=True)
    pred = vercel._json(vercel.ROOT / "reports/predictions" / report.name)[0]
    report.write_text(json.dumps([dict(pred, clip_id=clip["clip_id"])]), encoding="utf-8")
    return clip


def test_local_showcase_export_with_private_crops(tmp_path, monkeypatch, video):
    clip = _local_showcase(tmp_path, video)
    measured = dict(tell_id="brow_tension_flash", family="face", status="detected", start_s=1, end_s=1.2,
                    intensity=0.6, crop_path="/api/artifact?path=tells/private.jpg")
    monkeypatch.setattr(consumer, "scan_clip_behavior", lambda *args, **kwargs: [measured])
    with TestClient(_app(tmp_path)) as client:
        sample, = client.get("/api/samples").json()
        data = _check_export(client, sample["clip_id"], local_crop=measured["crop_path"])
        assert data["is_historical_showcase"] and data["source_url"] == clip["source_url"]
        assert data["receipt_audits"] and data["known_receipts"]
        row, = [t for t in data["tells_scan"] if t["tell_id"] == measured["tell_id"]]
        assert row["status"] == "detected" and row["intensity"] == measured["intensity"]
        assert client.get("/api/clips/missing/evidence.json").status_code == 404


@pytest.mark.parametrize("source_url", ["file:///tmp/local.mp4", "/private.mov"])
def test_evidence_does_not_publish_local_filenames(tmp_path, video, source_url):
    cid = "example; filename=other"
    record = dict(receipt_id="private", source_type="user_text", title=r"C:\Users\privateWitness42\private.pdf",
                  citation="April minutes", excerpt="See /home/privateWitness42/minutes.pdf for details.")
    other = dict(record, receipt_id="second", title=r"\\server\privateWitness42\report",
                 excerpt="April minutes [/home/privateWitness42/note.pdf]")
    _local_showcase(tmp_path, video, clip_id=cid, known_receipts=[record, other],
                    event_title="Hearing /api/artifact?path=private.jpg", source_url=source_url)
    with TestClient(_app(tmp_path)) as client:
        url = f"/api/clips/{quote(cid)}"
        original = client.get(url).json()["consumer_read"]
        assert original["known_receipts"][0]["title"] == record["title"]
        response = client.get(url + "/evidence.json")
        assert response.status_code == 200
        assert re.fullmatch(r'attachment; filename="[A-Za-z0-9_-]+-evidence\.json"',
                            response.headers["content-disposition"])
        assert response.json()["receipt_card"]["repro_hash"] == original["receipt_card"]["repro_hash"]
        assert response.json()["source_url"] is None
        for private in ("C:", "/home/", "file://", "privateWitness42", "/api/artifact?", "private.jpg", "local.mp4"):
            assert private not in response.text


def test_local_crops_cannot_change_evidence_or_hash():
    measured = TellScanResult("brow_tension_flash", "face", "Brow tension", "detected", True,
                              1.0, 1.2, 0.7, "A brief movement.", "Concentration.")

    def read(*rows):
        return consumer.translate_prediction_to_consumer_read({}, {}, {"behavioral_tells": list(rows)})

    base = read(measured)
    assert base["deception_confidence"]["tells_summary"]["detected_count"] == 1
    for crop in (123, "/api/artifact?path=x.jpg", "/media/artifacts/../api/artifact?path=x.jpg",
                 "/media/artifacts/C:/Users/name/face.jpg", "/tmp/x.jpg"):
        projected = read(None, {"crop_path": crop}, dict(measured.to_dict(), crop_path=crop))
        assert projected["receipt_card"] == base["receipt_card"]
        assert projected["deception_confidence"] == base["deception_confidence"]


def test_local_upload_export_requires_owner(tmp_path):
    def runner(stage, prompt, schema):
        item, = vercel._json(next(stage.glob("*.json")))
        return _assessment(item["blind_id"], (stage / "judge_items.json").is_file())

    app = _app(tmp_path, live_runner_fn=runner)
    with TestClient(app) as client:
        submitted = client.post(UPLOAD, files={"video": ("private.mp4", _video(seconds=3))},
                                data={"receipts_text": "April minutes https://example.org/vote"})
        assert submitted.status_code == 202
        job = _wait(client, submitted.json())
        cid = job["clip_id"]
        data = _check_export(client, cid)
        assert not data["is_historical_showcase"] and data["receipt_audits"][0]["citation_verified"]
        assert data["known_receipts"][0]["url"] == "https://example.org/vote"
        url = f"/api/clips/{cid}"
        with TestClient(app) as other:
            for suffix in ("", "/receipt-card", "/evidence.json"):
                assert other.get(url + suffix).status_code == 404
        assert client.delete(f"{JOBS}/{job['job_id']}").status_code == 200
        assert client.get(url + "/evidence.json").status_code == 404


def test_vercel_private_review_is_never_retained(hosted_app, upstream, video):
    responses, _ = upstream
    vercel._review(responses, json.dumps({"audits": [vercel.AUDIT], "follow_up_question": vercel.QUESTION}))
    with TestClient(hosted_app, base_url=vercel.SITE) as client, TestClient(hosted_app, base_url=vercel.SITE) as other:
        vercel._connect(client)
        result = client.post(UPLOAD, files={"video": ("private.mp4", video)}, data={"receipts_text": "April minutes"})
        assert result.status_code == 200 and result.json()["status"] == "completed"
        url = "/api/clips/" + result.json()["clip_id"]
        for session in (client, other):
            for suffix in ("", "/receipt-card", "/evidence.json"):
                assert session.get(url + suffix).status_code == 404
