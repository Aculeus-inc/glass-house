"""Build a fresh deployment from tracked inputs and exercise it without live accounts."""

import base64
import hashlib
import io
import json
import re
import subprocess
import sys
from http.cookies import SimpleCookie
from pathlib import Path
from xml.etree import ElementTree

import httpx
import pytest
from fastapi.testclient import TestClient
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SITE = "https://glass-house.app"
KEY = "sk-proj-visitor-session-only-0123456789"
LIMIT = 4 * 1024 * 1024
UPLOAD = "/api/analyze/upload"
LOOKUP = "/api/receipts/lookup"
TRANSCRIBE = "https://api.openai.com/v1/audio/transcriptions"
RESPONSES = "https://api.openai.com/v1/responses"
TRANSCRIPT = "We voted in May. We voted twice."
AUDIT = dict(claim_text="We voted in May.", receipt_id="user_r01", verdict="contradicts",
             explanation="The speaker lied.", benign_reading="")
QUESTION = "Which minutes record the vote?"
HISTORY = (
    "hist_clapper_2013_nsa",
    "hist_tobacco_1994_nicotine",
    "hist_holmes_2015_theranos",
    "hist_sbf_2022_ftx",
    "hist_boeing_2019_737max",
    "hist_buffett_2010_fcic",
)


def _json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _build_root(tmp_path_factory):
    # The nested paths preserved from the original frame reports can exceed MAX_PATH.
    root = tmp_path_factory.mktemp("vercel")
    if sys.platform == "win32" and not root.drive.startswith("\\\\"):
        return Path("\\\\?\\" + str(root))
    return root


def _build(source, output):
    subprocess.run([
        sys.executable, "-B", str(ROOT / "scripts/build_vercel_bundle.py"),
        "--source-root", str(source), "--output-dir", str(output),
    ], cwd=source, check=True, timeout=90)


@pytest.fixture(scope="module")
def video():
    from test_live_upload_api import _video

    return _video()


@pytest.fixture(scope="module")
def bundle(tmp_path_factory, video):
    root = _build_root(tmp_path_factory)
    source = root / "source"
    videos = source / "data/videos/historical_showcase"
    videos.mkdir(parents=True)
    for name in HISTORY:
        (videos / f"{name}.mp4").write_bytes(video)
    report = _json(ROOT / "reports/predictions/c7_glasshouse_historical_showcase.json")
    for row in report:
        for cue in row["cues"]:
            for path in cue["frame_artifact_paths"]:
                frame = source / path
                frame.parent.mkdir(parents=True, exist_ok=True)
                Image.new("RGB", (16, 9), "navy").save(frame)
    target = root / "out"
    _build(source, target)
    return target


def _png(data):
    with Image.open(io.BytesIO(data)) as image:
        assert image.format == "PNG" and image.size == (1200, 675)
        image.verify()


def test_deterministic_bundle_and_missing_media(bundle, tmp_path_factory):
    def hashes(root):
        return {p.relative_to(root): hashlib.sha256(p.read_bytes()).digest()
                for p in root.rglob("*") if p.is_file() and p.suffix != ".pyc"}

    tmp_path = _build_root(tmp_path_factory)
    target = tmp_path / "out"
    _build(bundle.parent / "source", target)
    assert hashes(target) == hashes(bundle)
    empty = tmp_path / "empty"
    empty.mkdir()
    failed = subprocess.run([
        sys.executable, "-B", str(ROOT / "scripts/build_vercel_bundle.py"), "--require-media",
        "--source-root", str(empty), "--output-dir", str(target),
    ], capture_output=True, text=True, timeout=90)
    assert failed.returncode != 0 and "Missing" in failed.stderr and "--source-root" in failed.stderr
    assert hashes(target) == hashes(bundle)
    _build(empty, target)
    assert not list(target.rglob("*.mp4"))
    assert not list(target.rglob("*.jpg"))
    assert (target / "public/index.html").is_file()
    _png((target / "public/og-card.png").read_bytes())
    assert len(_json(target / "api/_data/samples.json")) == len(HISTORY)


def test_builder_preserves_other_projects_and_rolls_back(tmp_path_factory, bundle, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT))
    from scripts.build_vercel_bundle import build_vercel_bundle

    root = _build_root(tmp_path_factory)
    project = root / "project"
    project.mkdir()
    sentinel = project / "requirements.txt"
    sentinel.write_bytes(b"other project")
    with pytest.raises(FileExistsError, match="unrelated"):
        build_vercel_bundle(root, project)
    assert list(project.iterdir()) == [sentinel] and sentinel.read_bytes() == b"other project"

    output = build_vercel_bundle(bundle.parent / "source", root / "site", require_media=True)
    original = {p.relative_to(output): p.read_bytes() for p in output.rglob("*") if p.is_file()}
    rename = Path.rename

    def interrupted(path, target):
        if target == output / "api/_data" and path.parent.name == "api":
            raise OSError("second swap failed")
        return rename(path, target)

    monkeypatch.setattr(Path, "rename", interrupted)
    with pytest.raises(OSError, match="second swap failed"):
        build_vercel_bundle(root, output)
    assert {p.relative_to(output): p.read_bytes() for p in output.rglob("*") if p.is_file()} == original


def test_deployment_boundary_and_routing(bundle):
    assert not list(bundle.rglob("pyproject.toml"))
    requirements = (bundle / "requirements.txt").read_text(encoding="utf-8")
    packages = {re.split(r"[<>=!~\s]", line)[0].lower()
                for line in requirements.splitlines() if line and not line.startswith("#")}
    assert packages == {"fastapi", "httpx", "pillow", "pydantic", "pyjwt[crypto]", "python-multipart"}
    for path in (ROOT / "src/veritas/receipts").glob("*.py"):
        assert (bundle / "api/veritas_receipts" / path.name).read_bytes() == path.read_bytes()
    # Loading from the full development environment can conceal accidental research imports.
    subprocess.run([sys.executable, "-IB", "-c", """
import sys
sys.path.insert(0, ".")
from api.index import app
forbidden = {"veritas", "av", "cv2", "mediapipe", "librosa", "scipy", "sklearn", "numpy", "lightgbm"}
assert not forbidden.intersection(sys.modules), forbidden.intersection(sys.modules)
"""], cwd=bundle, check=True, timeout=30)
    config = _json(bundle / "vercel.json")
    assert config["outputDirectory"] == "public"
    assert config["functions"]["api/index.py"]["excludeFiles"] == "public/**"
    routes = {r["source"]: r["destination"] for r in config["rewrites"]}
    assert routes == {"/api/(.*)": "/api/index.py", "/research": "/research/index.html",
                      "/research/(.*)": "/research/$1"}
    headers = {rule["source"]: {h["key"].lower(): h["value"] for h in rule["headers"]}
               for rule in config["headers"]}
    assert headers["/media/(.*)"]["cache-control"] == "public, max-age=31536000, immutable"
    assert headers["/(.*)"]["x-content-type-options"] == "nosniff"
    assert headers["/(.*)"]["x-frame-options"] == "SAMEORIGIN"
    assert headers["/(.*)"]["referrer-policy"] == "strict-origin-when-cross-origin"


def test_local_manifest_and_icon(tmp_path):
    from veritas.workbench.app import create_app

    local = create_app(tmp_path / "manifests", tmp_path / "reports", tmp_path / "artifacts",
                       tmp_path / "cache", tmp_path / "uploads", config_dir=tmp_path / "config")
    with TestClient(local) as client:
        manifest = client.get("/site.webmanifest")
        assert manifest.headers["content-type"] == "application/manifest+json"
        assert manifest.json()["name"] == "Glass House"
        icon = client.get(manifest.json()["icons"][0]["src"])
        assert icon.headers["content-type"] == "image/svg+xml" and b"<svg" in icon.content
        assert client.get("/license.txt").content == (ROOT / "LICENSE").read_bytes()


def test_site_and_research_assets(bundle):
    public = bundle / "public"
    home = (public / "index.html").read_text(encoding="utf-8")
    assert "/static/" not in home and "initial-auth" not in home
    assert 'href="/license.txt"' in home and (public / "license.txt").read_bytes() == (ROOT / "LICENSE").read_bytes()
    for name in ("app.js", "styles.css", "favicon.svg", "logo.svg", "site.webmanifest"):
        assert f'"/{name}"' in home and (public / name).is_file()
    for portrait in ("warren-buffett.webp", "elizabeth-holmes.webp"):
        asset = public / "portraits" / portrait
        assert asset.is_file()
        with Image.open(asset) as img:
            assert img.format == "WEBP" and img.width >= 1000
    assert f'<link rel="canonical" href="{SITE}/">' in home
    meta = {}
    for tag in re.findall(r"<meta [^>]*>", home):
        attrs = dict(re.findall(r'(\w+)="([^"]*)"', tag))
        meta[attrs.get("property") or attrs.get("name")] = attrs.get("content")
    assert "Glass House" in meta["og:title"] and meta["og:description"] and meta["theme-color"]
    assert meta["og:type"] == "website" and meta["og:url"] == SITE + "/"
    assert meta["og:image"] == SITE + "/og-card.png" and meta["twitter:card"] == "summary_large_image"
    assert _json(public / "site.webmanifest")["name"] == "Glass House"
    server_card = _json(public / ".well-known/mcp/server-card.json")
    assert server_card["transport"]["url"] == SITE + "/api/mcp"
    assert _json(public / "mcp.json") == server_card
    assert _json(public / ".well-known/mcp/server.json")["name"] == "io.github.Aculeus-inc/glass-house"
    assert "Jeremyaculeus" in _json(public / ".well-known/glama.json")["maintainers"]
    assert SITE + "/sitemap.xml" in (public / "robots.txt").read_text(encoding="utf-8")
    urls = {loc.text for loc in ElementTree.parse(public / "sitemap.xml").iterfind(".//{*}loc")}
    assert {SITE + "/", SITE + "/research", SITE + "/case/warren-buffett", SITE + "/case/elizabeth-holmes"} <= urls
    buffett_html = (public / "case/warren-buffett/index.html").read_text(encoding="utf-8")
    assert f'<link rel="canonical" href="{SITE}/case/warren-buffett">' in buffett_html
    assert "Warren Buffett" in buffett_html and 'id="initial-case"' in buffett_html
    assert f'property="og:image" content="{SITE}/media/cards/' in buffett_html
    research = (public / "research/index.html").read_text(encoding="utf-8")
    assert "/static/" not in research
    for asset in ("app.js", "styles.css"):
        assert f'"/research/{asset}"' in research and (public / "research" / asset).is_file()
    script = (public / "research/app.js").read_text(encoding="utf-8")
    assert "/api/video/" not in script and "/api/artifact?" not in script


def test_hydration_and_static_media(bundle, video):
    public = bundle / "public"
    html = (public / "index.html").read_text(encoding="utf-8")
    initial, = re.findall(r'<script[^>]+id="initial-samples"[^>]*>(.*?)</script>', html, re.S)
    samples = _json(bundle / "api/_data/samples.json")
    details = _json(bundle / "api/_data/clips_detail.json")
    assert json.loads(initial) == samples
    assert "/api/video/" not in initial and "/api/artifact?" not in initial
    assert len(details) == len(samples) == len(HISTORY)
    for sample, name in zip(samples, HISTORY, strict=True):
        cid = sample["clip_id"]
        assert re.fullmatch(r"sample-\d+", cid)
        assert sample["video_url"] == f"/media/historical_showcase/{name}.mp4"
        assert (public / sample["video_url"][1:]).read_bytes() == video
        assert sample["receipt_card_png_url"] == f"/media/cards/{cid}.png"
        png = (public / sample["receipt_card_png_url"][1:]).read_bytes()
        _png(png)
        if name == HISTORY[0]:
            assert "Clapper" in sample["speaker"]
            assert png == (public / "og-card.png").read_bytes()
        read = sample["consumer_read"]
        assert details[cid]["consumer_read"] == read
        assert details[cid]["receipt_card"] == read["receipt_card"]
        assert details[cid]["clip"]["video_path"] == sample["video_url"]
        crops = [m["crop_url"] for m in read["moments"] if m["crop_url"]]
        assert bool(crops) == (name != "hist_holmes_2015_theranos")
        for url in crops:
            assert url.startswith(f"/media/artifacts/historical_showcase/{name}/")
            assert (public / url[1:]).is_file()
    for frame in (bundle.parent / "source/artifacts").rglob("*.jpg"):
        relative = frame.relative_to(bundle.parent / "source")
        assert (public / "media" / relative).read_bytes() == frame.read_bytes()
    assert not list((bundle / "api").rglob("*.mp4"))


@pytest.fixture(scope="module")
def app(bundle):
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(bundle))
        from api import index

        assert Path(index.__file__).resolve() == bundle / "api/index.py"
        yield index.app


@pytest.fixture
def client(app):
    with TestClient(app, base_url=SITE) as session:
        yield session


@pytest.fixture(autouse=True)
def upstream(monkeypatch):
    responses, calls = {}, {}

    def send(transport, request):
        request.read()
        url = str(request.url)
        if url not in responses or url in calls:
            pytest.fail(f"Unexpected request to {request.url.host}{request.url.path}")
        calls[url] = request
        return responses[url]

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", send)
    return responses, calls


def test_showcase_routes(client, bundle):
    assert client.get("/api/status").json()["n_clips"] == len(HISTORY)
    assert client.get("/api/leaderboard").json() == _json(ROOT / "reports/leaderboard.json")
    samples = client.get("/api/samples").json()
    assert samples == _json(bundle / "api/_data/samples.json")
    assert {c["clip_id"] for c in client.get("/api/clips").json()} == {s["clip_id"] for s in samples}
    for sample in samples:
        cid = sample["clip_id"]
        detail = client.get(f"/api/clips/{cid}").json()
        assert detail["clip"]["clip_id"] == cid
        assert detail["consumer_read"] == sample["consumer_read"]
        card = client.get(f"/api/clips/{cid}/receipt-card").json()
        assert card == sample["consumer_read"]["receipt_card"] and card["clip_id"] == cid
        png = client.get(f"/api/clips/{cid}/receipt-card.png")
        assert png.status_code == 200 and png.headers["content-type"] == "image/png"
        _png(png.content)
        assert client.get(f"/api/video/{cid}").status_code == 404
    for suffix in ("", "/receipt-card", "/receipt-card.png"):
        assert client.get("/api/clips/missing" + suffix).status_code == 404


def _connect(client):
    response = client.post("/api/auth/api-key", json={"api_key": KEY})
    assert response.status_code == 200 and response.json()["mode"] == "api_key"
    assert KEY not in response.text
    return response


def test_private_session(client, caplog):
    caplog.set_level("INFO")
    before = client.get("/api/auth/status").json()
    assert before["mode"] == "none" and before["codex_available"] is False
    for body in ({"api_key": "invalid"}, {"api_key": [KEY]}, [KEY]):
        bad = client.post("/api/auth/api-key", json=body)
        assert bad.status_code in (400, 422) and KEY not in bad.text
    response = _connect(client)
    cookie, = SimpleCookie(response.headers["set-cookie"]).values()
    assert cookie["secure"] and cookie["httponly"] and cookie["samesite"].lower() == "strict"
    assert cookie["path"] == "/api" and not cookie["domain"]
    assert "cookie" not in client.build_request("GET", "/media/sample.mp4").headers
    assert not cookie["max-age"] and not cookie["expires"]
    connected = client.get("/api/auth/status")
    assert connected.json()["mode"] == "api_key" and KEY not in connected.text
    assert "no-store" in connected.headers["cache-control"]
    with TestClient(client.app, base_url=SITE) as other:
        assert other.get("/api/auth/status").json() == before
    assert client.post("/api/auth/logout").json() == before
    assert client.get("/api/auth/status").json() == before
    assert KEY not in caplog.text


@pytest.mark.parametrize("headers", [{"origin": "https://elsewhere.example"}, {"sec-fetch-site": "cross-site"}])
def test_cross_site_actions_rejected(client, video, headers):
    assert client.post("/api/auth/api-key", headers=headers, json={"api_key": KEY}).status_code == 403
    _connect(client)
    assert client.post(UPLOAD, files={"video": ("mine.mp4", video)}, headers=headers).status_code == 403
    assert client.post("/api/auth/logout", headers=headers).status_code == 403
    assert client.get("/api/auth/status").json()["mode"] == "api_key"


@pytest.mark.parametrize("body", [
    {"source": "unknown", "query": "ABC"},
    {"source": "sec_edgar", "query": " "},
    {"source": "usaspending_awards", "query": KEY},
    {"source": "usaspending_awards", "query": "ABC", "limit": True},
    {"source": "sec_edgar", "query": "ABC", "limit": 0},
    {"source": "usaspending_agency", "query": "abc"},
])
def test_lookup_validation(client, body):
    response = client.post(LOOKUP, json=body)
    assert response.status_code == 400 and response.json()["detail"]


@pytest.fixture
def records(upstream):
    responses, _ = upstream
    recent = dict(form=["10-K"], accessionNumber=["00012-26-001"], filingDate=["2026-03-02"],
                  primaryDocument=["report.htm"])
    responses.update({
        "https://www.sec.gov/files/company_tickers.json":
            httpx.Response(200, json={"0": {"ticker": "ABC", "cik_str": 12, "title": "ABC Ltd"}}),
        "https://data.sec.gov/submissions/CIK0000000012.json":
            httpx.Response(200, json={"name": "ABC Ltd", "filings": {"recent": recent}}),
        "https://data.sec.gov/api/xbrl/companyfacts/CIK0000000012.json":
            httpx.Response(200, json={"facts": {}}),
        "https://api.usaspending.gov/api/v2/search/spending_by_award/":
            httpx.Response(200, json={"results": [
                {"Award ID": "A1", "generated_internal_id": "CONT_1", "Recipient Name": "ABC"}
            ]}),
    })
    return upstream


def test_keyless_public_lookup(client, records):
    _connect(client)
    responses, calls = records
    responses["https://api.usaspending.gov/api/v2/agency/012/budgetary_resources/"] = httpx.Response(
        200, json={"agency_data_by_year": [{"fiscal_year": 2026, "agency_budgetary_resources": 1500}]},
    )
    for source, query, expected in (
        ("sec_edgar", " ABC ", "sec_12_0001226001"),
        ("usaspending_awards", "ABC", "usa_award_CONT_1"),
        ("usaspending_agency", "012", "usa_budget_012_FY2026"),
    ):
        response = client.post(LOOKUP, json={"source": source, "query": query, "limit": 1})
        assert response.status_code == 200 and response.json()["diagnostic"] is None
        receipt, = response.json()["receipts"]
        assert receipt["receipt_id"] == expected and receipt["url"].startswith("https://")
        assert receipt["citation"] and receipt["excerpt"]
    assert calls.keys() == responses.keys()
    for request in calls.values():
        assert "authorization" not in request.headers and "cookie" not in request.headers
        if request.url.path.endswith("/spending_by_award/"):
            assert request.method == "POST" and json.loads(request.content)["filters"]["keywords"] == ["ABC"]


def test_upload_guards(client, video):
    jobs = client.get("/api/analyze/jobs")
    assert jobs.status_code == 401 and "OpenAI" in jobs.json()["detail"]
    denied = client.post(UPLOAD, files={"video": ("private.mp4", video)})
    assert denied.status_code == 401 and "OpenAI" in denied.json()["detail"]
    _connect(client)
    assert client.get("/api/analyze/jobs").json() == []
    oversize = client.post(UPLOAD, files={"video": ("private.mp4", video.ljust(LIMIT + 1, b"\0"))})
    assert oversize.status_code == 413
    message = oversize.json()["detail"].lower()
    assert all(term in message for term in ("4 mb", "trim", "free", "local", "on your computer"))
    for data in ({"frame": "https://example.org/remote.jpg"}, {"frame": "data:image/jpeg;base64,/9j/xxx"},
                 {"notes": KEY}):
        invalid = client.post(UPLOAD, files={"video": ("private.mp4", video)}, data=data)
        assert invalid.status_code == 400 and KEY not in invalid.text


def _review(responses, text):
    responses[TRANSCRIBE] = httpx.Response(200, json={"text": TRANSCRIPT})
    content = [{"type": "output_text", "text": text}]
    responses[RESPONSES] = httpx.Response(200, json={
        "status": "completed", "output": [{"type": "message", "role": "assistant", "content": content}],
    })


def test_upload_reads_clip_and_checks_citations_at_limit(client, video, records, caplog):
    caplog.set_level("INFO")
    _connect(client)
    responses, calls = records
    _review(responses, json.dumps({
        "audits": [AUDIT, dict(AUDIT, claim_text="We voted twice.", receipt_id="invented")],
        "follow_up_question": QUESTION,
    }))
    still = io.BytesIO()
    Image.new("RGB", (16, 9), "green").save(still, "JPEG")
    frame = "data:image/jpeg;base64," + base64.b64encode(still.getvalue()).decode("ascii")
    # A valid MP4 free-space box lets us hit exactly 4 MiB before multipart overhead.
    free = LIMIT - len(video)
    clip = video + free.to_bytes(4, "big") + b"free" + bytes(free - 8)
    response = client.post(UPLOAD, files={"video": ("private.mp4", clip)}, data={
        "receipts_text": "Minutes from April https://example.org/vote",
        "enable_public_records": "true", "public_record_query": "ABC", "frame": frame,
    })
    assert response.status_code == 200 and KEY not in response.text and KEY not in caplog.text
    assert calls.keys() == responses.keys()
    for url in (TRANSCRIBE, RESPONSES):
        assert calls[url].method == "POST" and calls[url].headers["authorization"] == "Bearer " + KEY
        assert b"private.mp4" not in calls[url].content
    assert clip in calls[TRANSCRIBE].content
    payload = json.loads(calls[RESPONSES].content)
    assert payload["store"] is False
    assert payload["text"]["format"]["type"] == "json_schema" and payload["text"]["format"]["strict"]
    parts = payload["input"][0]["content"]
    assert [p["image_url"] for p in parts if p["type"] == "input_image"] == [frame]
    for term in (TRANSCRIPT, "user_r01", "sec_12_0001226001", "usa_award_CONT_1"):
        assert term in json.dumps(payload["input"])
    job = response.json()
    assert job["status"] == "completed" and job["job_id"] and job["clip_id"]
    read = job["consumer_read"]
    good, bad = read["receipt_audits"]
    assert good["citation_verified"] and good["url"] == "https://example.org/vote"
    assert good["benign_reading"] and "lied" not in good["explanation"]
    assert not bad["citation_verified"] and bad["verdict"] == "unverifiable"
    assert bad["citation"] is bad["url"] is None
    assert read["receipt_card"]["verdict_stamp"] == "CONFLICTS WITH RECORD"
    assert read["receipt_card"]["primary_url"] == good["url"]
    assert read["receipt_card"]["quote_timestamp_label"] == "Time unavailable"
    assert read["receipt_card"]["sharpest_follow_up"] == QUESTION
    prefix, encoded = job["receipt_card_png"].split(",", 1)
    assert prefix == "data:image/png;base64"
    _png(base64.b64decode(encoded, validate=True))
    assert client.get("/api/analyze/jobs").json() == []
    assert client.get("/api/clips/" + job["clip_id"]).status_code == 404


@pytest.mark.parametrize("text", [
    "not a completed review",
    json.dumps({"audits": [dict(AUDIT, claim_text="No vote occurred.")], "follow_up_question": QUESTION}),
    json.dumps({"audits": [dict(AUDIT, explanation=KEY)], "follow_up_question": QUESTION}),
])
def test_unverified_or_private_review_never_returned(client, video, upstream, text, caplog):
    _connect(client)
    responses, calls = upstream
    _review(responses, text)
    response = client.post(UPLOAD, files={"video": ("private.mp4", video)})
    assert calls.keys() == responses.keys()
    assert response.status_code == 502 and set(response.json()) == {"detail"}
    assert KEY not in caplog.text and KEY not in response.text and "No vote occurred" not in response.text


def test_provider_error_is_private(client, video, upstream, caplog):
    caplog.set_level("INFO")
    _connect(client)
    responses, _ = upstream
    responses[TRANSCRIBE] = httpx.Response(401, json={"error": {"message": KEY + " private error"}})
    response = client.post(UPLOAD, files={"video": ("private.mp4", video)})
    assert response.status_code == 401 and response.json()["detail"]
    responses["https://www.sec.gov/files/company_tickers.json"] = httpx.Response(500, text="private error")
    lookup = client.post(LOOKUP, json={"source": "sec_edgar", "query": "ABC"})
    assert lookup.status_code == 502 and lookup.json()["detail"]
    for private in (KEY, "private error", "Traceback"):
        assert private not in response.text and private not in lookup.text and private not in caplog.text


def test_media_resolve_and_x_link_upload(client, video, upstream, monkeypatch):
    import veritas_receipts.video_links as vlinks

    monkeypatch.setattr(vlinks, "_resolve_host_ips", lambda host: ["93.184.216.34"])
    responses, calls = upstream
    tweet_api = "https://api.fxtwitter.com/i/status/1845442658397049011"
    mp4_url = "https://video.twimg.com/amplify_video/1/vid/640x360/clip.mp4"
    thumb_url = "https://pbs.twimg.com/amplify_video_thumb/1/img/thumb.jpg"
    still = io.BytesIO()
    Image.new("RGB", (64, 36), "navy").save(still, "JPEG")
    tweet_json = {
        "code": 200,
        "tweet": {
            "text": "Senate exchange on data collection",
            "author": {"name": "C-SPAN", "screen_name": "cspan"},
            "media": {
                "videos": [{
                    "duration": 18.5,
                    "thumbnail_url": thumb_url,
                    "formats": [{"container": "mp4", "mime_type": "video/mp4", "bitrate": 832000, "url": mp4_url}],
                }],
            },
        },
    }
    # Preview works without connecting an API key.
    responses[tweet_api] = httpx.Response(200, json=tweet_json)
    responses[thumb_url] = httpx.Response(200, headers={"content-type": "image/jpeg"}, content=still.getvalue())
    preview = client.post("/api/media/resolve", json={"url": "https://x.com/cspan/status/1845442658397049011"})
    assert preview.status_code == 200
    body = preview.json()
    assert body["provider"] == "x" and body["speaker"] == "C-SPAN" and body["duration_seconds"] == 18.5
    assert body["thumbnail_data_url"].startswith("data:image/jpeg;base64,")

    # Key-in-URL and cross-site requests are rejected.
    assert client.post("/api/media/resolve", json={"url": f"https://x.com/i/status/{KEY}"}).status_code == 400
    assert client.post("/api/media/resolve", headers={"sec-fetch-site": "cross-site"},
                       json={"url": "https://x.com/cspan/status/1845442658397049011"}).status_code == 403

    # Full analysis from an X link (zero file upload) works end-to-end.
    calls.clear()
    responses.clear()
    _connect(client)
    responses[tweet_api] = httpx.Response(200, json=tweet_json)
    responses[mp4_url] = httpx.Response(200, headers={"content-type": "video/mp4"}, content=video)
    responses[thumb_url] = httpx.Response(200, headers={"content-type": "image/jpeg"}, content=still.getvalue())
    _review(responses, json.dumps({"audits": [AUDIT], "follow_up_question": QUESTION}))
    res = client.post(UPLOAD, data={
        "video_url": "https://x.com/cspan/status/1845442658397049011",
        "receipts_text": "Minutes from April https://example.org/vote",
    })
    assert res.status_code == 200 and KEY not in res.text
    job = res.json()
    assert job["source_url"] == "https://x.com/cspan/status/1845442658397049011"
    assert job["video_url"] == mp4_url
    assert job["consumer_read"]["speaker"] == "C-SPAN"
    assert job["consumer_read"]["receipt_card"]["verdict_stamp"] == "CONFLICTS WITH RECORD"
    # Thumbnail from the X post was automatically forwarded to the reviewer.
    payload = json.loads(calls[RESPONSES].content)
    imgs = [p["image_url"] for p in payload["input"][0]["content"] if p["type"] == "input_image"]
    assert len(imgs) == 1 and imgs[0].startswith("data:image/jpeg;base64,")


def test_openai_segment_timestamps_and_live_captions(client, video, upstream):
    _connect(client)
    responses, _ = upstream
    responses[TRANSCRIBE] = httpx.Response(200, json={
        "text": "Good morning. We voted in May. Thank you.",
        "segments": [
            {"start": 0.0, "end": 1.4, "text": "Good morning."},
            {"start": 4.2, "end": 6.8, "text": "We voted in May."},
            {"start": 7.0, "end": 8.5, "text": "Thank you."},
        ],
    })
    responses[RESPONSES] = httpx.Response(200, json={
        "status": "completed",
        "output": [{"type": "message", "role": "assistant", "content": [{
            "type": "output_text",
            "text": json.dumps({"audits": [AUDIT], "follow_up_question": QUESTION}),
        }]}],
    })
    res = client.post(UPLOAD, files={"video": ("clip.mp4", video)}, data={
        "receipts_text": "Minutes from April https://example.org/vote",
    })
    assert res.status_code == 200
    job = res.json()
    read = job["consumer_read"]
    assert read["receipt_audits"][0]["video_start_s"] == 4.2
    assert read["receipt_card"]["quote_timestamp_label"] == "0:04"
    assert len(read["qa_turns"]) == 3 and read["qa_turns"][1]["text_summary"] == "We voted in May."


def test_gemini_byok_youtube_and_auto_gov_records(client, records, monkeypatch):
    import veritas_receipts.video_links as vlinks

    monkeypatch.setattr(vlinks, "_resolve_host_ips", lambda host: ["93.184.216.34"])
    gemini_key = "AIzaSyTestVisitorSessionOnlyKey1234567890"
    auth = client.post("/api/auth/api-key", json={"api_key": gemini_key, "provider": "gemini"})
    assert auth.status_code == 200 and auth.json()["mode"] == "gemini_api_key"
    assert gemini_key not in auth.text
    assert client.get("/api/auth/status").json()["mode"] == "gemini_api_key"

    responses, calls = records
    yt_url = "https://www.youtube.com/watch?v=9hE5-98ZeCg"
    oembed = "https://www.youtube.com/oembed?url=https%3A%2F%2Fwww.youtube.com%2Fwatch%3Fv%3D9hE5-98ZeCg&format=json"
    responses[oembed] = httpx.Response(200, json={"title": "ABC Corp Hearing", "author_name": "C-SPAN"})
    responses["https://www.youtube.com/youtubei/v1/player?prettyPrint=false"] = httpx.Response(200, json={})

    # Gemini Interactions API is called twice: pass 1 (transcribe + auto-queries), pass 2 (audit).
    gemini_endpoint = "https://generativelanguage.googleapis.com/v1beta/interactions"
    gemini_turns = [
        httpx.Response(200, json={
            "status": "completed",
            "steps": [{"type": "model_output", "content": [{"type": "text", "text": json.dumps({
                "segments": [{"start_s": 12.5, "end_s": 16.0, "text": "We voted in May."}],
                "queries": [{"source": "sec_edgar", "query": "ABC"}],
            })}]}],
        }),
        httpx.Response(200, json={
            "status": "completed",
            "steps": [{"type": "model_output", "content": [{"type": "text", "text": json.dumps({
                "audits": [{
                    "claim_text": "We voted in May.", "receipt_id": "sec_12_0001226001",
                    "verdict": "contradicts", "explanation": "The 10-K lists June.",
                    "benign_reading": "They may have misspoken about the month.",
                }],
                "follow_up_question": QUESTION,
            })}]}],
        }),
    ]
    orig_send = httpx.HTTPTransport.handle_request
    gemini_seen = []

    def multi_send(transport, request):
        if str(request.url) == gemini_endpoint:
            request.read()
            gemini_seen.append(request)
            assert request.headers["x-goog-api-key"] == gemini_key
            return gemini_turns.pop(0)
        return orig_send(transport, request)

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", multi_send)
    res = client.post(UPLOAD, data={"video_url": yt_url, "auto_find_records": "true"})
    assert res.status_code == 200 and gemini_key not in res.text
    assert len(gemini_seen) == 2
    first_body = json.loads(gemini_seen[0].content)
    assert first_body["model"] == "gemini-4-hydrogen"
    assert {"type": "video", "uri": yt_url} in first_body["input"]
    job = res.json()
    assert job["source_url"] == yt_url and "video_url" not in job
    read = job["consumer_read"]
    assert read["speaker"] == "C-SPAN"
    assert read["receipt_card"]["verdict_stamp"] == "CONFLICTS WITH RECORD"
    assert read["receipt_card"]["quote_timestamp_label"] == "0:12"
    assert read["receipt_audits"][0]["citation_verified"] is True
    assert client.post("/api/auth/logout").json()["mode"] == "none"


def test_hosted_chatgpt_oauth_full_lifecycle_and_security(bundle, video, monkeypatch, caplog):
    import importlib
    import time
    from urllib.parse import parse_qsl, urlsplit

    import jwt
    from cryptography.hazmat.primitives.asymmetric import rsa

    sys.path.insert(0, str(bundle / "api"))
    index_mod = importlib.import_module("api.index")

    # 1. Fail-closed when OAuth client ID or session secret is absent or weak.
    for var in ("OPENAI_OAUTH_CLIENT_ID", "OPENAI_OAUTH_CLIENT_SECRET", "OPENAI_OAUTH_REDIRECT_URI", "GLASS_HOUSE_SESSION_SECRET"):
        monkeypatch.delenv(var, raising=False)
    with TestClient(index_mod.app, base_url=SITE) as c:
        st = c.get("/api/auth/status").json()
        assert st["openai_oauth_available"] is False and st["mode"] == "none"
        assert c.post("/api/auth/openai/start").status_code == 503
        monkeypatch.setenv("OPENAI_OAUTH_CLIENT_ID", "oaiapp_hosted_test")
        monkeypatch.setenv("GLASS_HOUSE_SESSION_SECRET", "too-short")
        assert c.get("/api/auth/status").json()["openai_oauth_available"] is False
        monkeypatch.setenv("OPENAI_OAUTH_CLIENT_ID", "dynamic_agent_client")
        monkeypatch.setenv("GLASS_HOUSE_SESSION_SECRET", "x" * 40)
        assert c.get("/api/auth/status").json()["openai_oauth_available"] is False

    # 2. Configure valid hosted OAuth credentials + mock OpenAI IdP and Responses API.
    monkeypatch.setenv("OPENAI_OAUTH_CLIENT_ID", "oaiapp_hosted_test")
    monkeypatch.setenv("OPENAI_OAUTH_CLIENT_SECRET", "hosted-secret-999")
    monkeypatch.setenv("OPENAI_OAUTH_REDIRECT_URI", SITE + "/api/auth/openai/callback")
    monkeypatch.setenv("GLASS_HOUSE_SESSION_SECRET", "s" * 48)

    rsa_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    state_box = {
        "scope": "openid profile email offline_access resource.invoke chatgpt.tokens.use.direct",
        "nonce": "",
        "bad_sig": False,
        "claims_override": {},
        "access": "oauth-access-token-1",
        "refresh": "oauth-refresh-token-1",
        "expires_in": 3600,
        "revoked": False,
        "grants": [],
        "response_payloads": [],
        "failure": None,
    }

    def _sse(*events):
        return httpx.Response(
            200,
            headers={"Content-Type": "text/event-stream"},
            content="".join("data: " + json.dumps(e) + "\n\n" for e in events),
        )

    def mock_idp(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url == "https://auth.openai.com/.well-known/openid-configuration":
            return httpx.Response(200, json={
                "issuer": "https://auth.openai.com",
                "authorization_endpoint": "https://auth.openai.com/api/accounts/authorize",
                "token_endpoint": "https://auth.openai.com/api/accounts/oauth/token",
                "jwks_uri": "https://auth.openai.com/.well-known/jwks.json",
                "revocation_endpoint": "https://auth.openai.com/api/accounts/oauth/revoke",
            })
        if url == "https://auth.openai.com/.well-known/jwks.json":
            pub = jwt.algorithms.RSAAlgorithm.to_jwk(rsa_key.public_key(), as_dict=True)
            return httpx.Response(200, json={"keys": [dict(pub, kid="k1", use="sig", alg="RS256")]})
        if url == "https://auth.openai.com/api/accounts/oauth/revoke":
            form = dict(parse_qsl(request.content.decode()))
            assert form["client_secret"] == "hosted-secret-999"
            assert form["token"].startswith("oauth-refresh-token-")
            state_box["revoked"] = True
            return httpx.Response(200)
        if url == "https://auth.openai.com/api/accounts/oauth/token":
            form = dict(parse_qsl(request.content.decode()))
            state_box["grants"].append(form)
            assert form["client_id"] == "oaiapp_hosted_test"
            assert form["client_secret"] == "hosted-secret-999"
            assert form["resource"] == "https://api.openai.com/v1"
            if form["grant_type"] == "refresh_token":
                assert "scope" not in form
                state_box["access"] = "oauth-access-token-2"
                state_box["refresh"] = "oauth-refresh-token-2"
                return httpx.Response(200, json={
                    "access_token": state_box["access"],
                    "refresh_token": state_box["refresh"],
                    "expires_in": 3600,
                })
            signing_key = rsa.generate_private_key(public_exponent=65537, key_size=2048) if state_box["bad_sig"] else rsa_key
            claims = {
                "iss": "https://auth.openai.com",
                "aud": "oaiapp_hosted_test",
                "sub": "user-sub-123",
                "email": "citizen@glass-house.app",
                "nonce": state_box["nonce"],
                "exp": int(time.time()) + 600,
                **state_box["claims_override"],
            }
            id_tok = jwt.encode(claims, signing_key, algorithm="RS256", headers={"kid": "k1"})
            return httpx.Response(200, json={
                "id_token": id_tok,
                "access_token": state_box["access"],
                "refresh_token": state_box["refresh"],
                "scope": state_box["scope"],
                "expires_in": state_box["expires_in"],
            })
        if url == "https://api.openai.com/v1/models":
            assert request.headers["authorization"] == "Bearer " + state_box["access"]
            return httpx.Response(200, json={"models": [
                {"slug": "internal-hidden", "visibility": "hide"},
                {"slug": "gpt-6.2-sol", "visibility": "list", "display_name": "GPT-6.2 Sol"},
            ]})
        if url == "https://api.openai.com/v1/responses":
            assert request.headers["authorization"] == "Bearer " + state_box["access"]
            body = json.loads(request.content)
            state_box["response_payloads"].append(body)
            if state_box["failure"] == "limit":
                return _sse({"type": "response.failed", "response": {"error": {"code": "subscription_sharing_usage_limit_exceeded"}}})
            text = json.dumps({"audits": [AUDIT], "follow_up_question": QUESTION})
            return _sse(
                {"type": "response.output_text.delta", "delta": text[:20]},
                {"type": "response.output_text.delta", "delta": text[20:]},
                {"type": "response.completed", "response": {"status": "completed"}},
            )
        raise AssertionError(f"Unexpected upstream URL: {url}")

    monkeypatch.setattr(index_mod.OAUTH, "transport", httpx.MockTransport(mock_idp))
    index_mod.OAUTH._discovery_cache = None
    index_mod.OAUTH._jwks_cache = None
    caplog.set_level("INFO")

    with TestClient(index_mod.app, base_url=SITE) as c:
        st = c.get("/api/auth/status").json()
        assert st["openai_oauth_available"] is True and st["oauth_client_id"] == "oaiapp_hosted_test"

        # Start flow and verify PKCE S256 + sealed pending cookie + state/signature defenses.
        start = c.post("/api/auth/openai/start")
        assert start.status_code == 200
        auth_url = start.json()["authorize_url"]
        assert auth_url.startswith("https://auth.openai.com/api/accounts/authorize?")
        params = dict(parse_qsl(urlsplit(auth_url).query))
        assert params["client_id"] == "oaiapp_hosted_test"
        assert params["redirect_uri"] == SITE + "/api/auth/openai/callback"
        assert params["code_challenge_method"] == "S256"
        assert "chatgpt.tokens.use.direct" in params["scope"].split()
        assert "hosted-secret-999" not in auth_url
        state_box["nonce"] = params["nonce"]

        # Wrong state rejected; denied redirects cleanly.
        assert c.get("/api/auth/openai/callback", params={"state": "wrong", "code": "c1"}).status_code == 400
        # Restart for access_denied test (pending cookie was cleared on failure).
        params = dict(parse_qsl(urlsplit(c.post("/api/auth/openai/start").json()["authorize_url"]).query))
        denied = c.get("/api/auth/openai/callback", params={"state": params["state"], "error": "access_denied"}, follow_redirects=False)
        assert denied.status_code == 303 and denied.headers["location"] == "/?error=access_denied"

        # Bad RS256 signature rejected cleanly.
        params = dict(parse_qsl(urlsplit(c.post("/api/auth/openai/start").json()["authorize_url"]).query))
        state_box["nonce"] = params["nonce"]
        state_box["bad_sig"] = True
        assert c.get("/api/auth/openai/callback", params={"state": params["state"], "code": "c2"}).status_code == 400
        state_box["bad_sig"] = False

        # Identity-only sign-in blocks analysis with 403 and triggers prompt=consent on reconnect.
        state_box["scope"] = "openid profile email"
        params = dict(parse_qsl(urlsplit(c.post("/api/auth/openai/start").json()["authorize_url"]).query))
        state_box["nonce"] = params["nonce"]
        cb = c.get("/api/auth/openai/callback", params={"state": params["state"], "code": "c3"}, follow_redirects=False)
        assert cb.status_code == 303 and cb.headers["location"] == "/?auth=identity_only"
        assert c.get("/api/auth/status").json()["plan_sharing_enabled"] is False
        assert c.post(UPLOAD, files={"video": ("clip.mp4", video)}).status_code == 403

        # Reconnect with full plan sharing (prompt=consent sent automatically).
        state_box["scope"] = "openid profile email offline_access resource.invoke chatgpt.tokens.use.direct"
        params = dict(parse_qsl(urlsplit(c.post("/api/auth/openai/start").json()["authorize_url"]).query))
        assert params.get("prompt") == "consent" and params.get("login_hint") == "citizen@glass-house.app"
        state_box["nonce"] = params["nonce"]
        cb = c.get("/api/auth/openai/callback", params={"state": params["state"], "code": "c4"}, follow_redirects=False)
        assert cb.status_code == 303 and cb.headers["location"] == "/?auth=connected"
        assert cb.headers.get("referrer-policy") == "no-referrer"
        status = c.get("/api/auth/status").json()
        assert status["mode"] == "chatgpt_oauth" and status["plan_sharing_enabled"] is True
        assert status["first_sign_in_confirmation_needed"] is True
        assert status["email"] == "citizen@glass-house.app"
        assert "oauth-access-token" not in json.dumps(status)

        # Replay of callback rejected because pending cookie was cleared.
        assert c.get("/api/auth/openai/callback", params={"state": params["state"], "code": "c4"}).status_code == 400

        # Upload blocked until first-sign-in confirmation is acknowledged.
        assert c.post(UPLOAD, files={"video": ("clip.mp4", video)}).status_code == 403
        confirmed = c.post("/api/auth/confirm-welcome").json()
        assert confirmed["first_sign_in_confirmation_needed"] is False

        # /api/auth/models exposes only visibility=list models.
        models = c.get("/api/auth/models").json()["models"]
        assert [m["slug"] for m in models] == ["gpt-6.2-sol"]

        # Uncaptioned MP4 without transcript returns clear 422 guidance (never calls audio/transcriptions).
        no_tx = c.post(UPLOAD, files={"video": ("clip.mp4", video)})
        assert no_tx.status_code == 422 and "transcript" in no_tx.json()["detail"].lower()

        # Full ChatGPT plan review with VTT timestamps + video still obeys preview-limitations strictly.
        still = io.BytesIO()
        Image.new("RGB", (64, 36), "navy").save(still, "JPEG")
        frame_b64 = "data:image/jpeg;base64," + base64.b64encode(still.getvalue()).decode("ascii")
        vtt = "WEBVTT\n\n00:00:04.200 --> 00:00:06.800\nWe voted in May.\n\n00:00:07.000 --> 00:00:09.000\nWe voted twice.\n"
        res = c.post(UPLOAD, files={"video": ("clip.mp4", video)}, data={
            "frame": frame_b64,
            "transcript_text": vtt,
            "receipts_text": "Minutes from April https://example.org/vote",
        })
        assert res.status_code == 200
        job = res.json()
        assert job["consumer_read"]["receipt_card"]["verdict_stamp"] == "CONFLICTS WITH RECORD"
        assert job["consumer_read"]["receipt_card"]["quote_timestamp_label"] == "0:04"
        assert job["consumer_read"]["receipt_audits"][0]["video_start_s"] == 4.2
        assert len(job["consumer_read"]["qa_turns"]) == 2
        payload = state_box["response_payloads"][-1]
        assert payload["model"] == "gpt-6.2-sol"
        assert payload["store"] is False and payload["stream"] is True
        assert "max_output_tokens" not in payload
        assert not any(p.get("type") == "input_audio" for p in payload["input"][0]["content"])
        assert any(p.get("type") == "input_image" for p in payload["input"][0]["content"])

        # Expiring access token silently rotates via refresh_token and updates sealed cookies.
        old_session = index_mod.OAUTH.read_session(c.cookies.get("__Secure-gh-oa"), c.cookies.get("__Secure-gh-or"))
        expiring = index_mod.HostedOAuthSession(**{**old_session.__dict__, "expires_at": time.time() + 10})
        acc_c, ref_c = index_mod.OAUTH.seal_session(expiring)
        c.cookies.set("__Secure-gh-oa", acc_c)
        c.cookies.set("__Secure-gh-or", ref_c)
        models_after = c.get("/api/auth/models")
        assert models_after.status_code == 200 and state_box["access"] == "oauth-access-token-2"
        assert models_after.json()["models"][0]["slug"] == "gpt-6.2-sol"

        # Usage limit stream error maps to HTTP 429 cleanly.
        state_box["failure"] = "limit"
        lim = c.post(UPLOAD, files={"video": ("clip.mp4", video)}, data={"transcript_text": vtt})
        assert lim.status_code == 429 and "usage" in lim.json()["detail"].lower()

        # Logout revokes refresh token and clears cookies cleanly; zero token leakage.
        out = c.post("/api/auth/logout")
        assert out.status_code == 200 and out.json()["mode"] == "none" and state_box["revoked"] is True
        for secret in ("oauth-access-token-1", "oauth-access-token-2", "oauth-refresh-token-1", "oauth-refresh-token-2", "hosted-secret-999"):
            assert secret not in res.text and secret not in out.text and secret not in caplog.text


def test_hosted_streamable_http_mcp_endpoint(client):
    # CORS preflight and GET 405 per MCP Streamable HTTP stateless spec.
    opt = client.options("/api/mcp")
    assert opt.status_code == 204 and opt.headers["access-control-allow-origin"] == "*"
    assert client.get("/api/mcp").status_code == 405

    # External MCP client origin (e.g. ChatGPT Connector) succeeds with zero API key or cookie.
    hdrs = {"Origin": "https://chatgpt.com", "Sec-Fetch-Site": "cross-site"}
    init = client.post("/api/mcp", headers=hdrs, json={
        "jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-03-26"},
    })
    assert init.status_code == 200 and init.json()["result"]["serverInfo"]["name"] == "glass-house"
    notif = client.post("/api/mcp", headers=hdrs, json={"jsonrpc": "2.0", "method": "notifications/initialized"})
    assert notif.status_code == 202

    listed = client.post("/api/mcp", headers=hdrs, json={"jsonrpc": "2.0", "id": 2, "method": "tools/list"}).json()
    tool_names = {t["name"] for t in listed["result"]["tools"]}
    assert {"search_public_records", "resolve_video_link", "verify_and_score_claims", "list_historical_cases", "get_case_evidence"} == tool_names

    cases = client.post("/api/mcp", headers=hdrs, json={
        "jsonrpc": "2.0", "id": 3, "method": "tools/call",
        "params": {"name": "list_historical_cases", "arguments": {}},
    }).json()
    assert cases["result"]["structuredContent"]["count"] == len(HISTORY)

    buffett = client.post("/api/mcp", headers=hdrs, json={
        "jsonrpc": "2.0", "id": 4, "method": "tools/call",
        "params": {"name": "get_case_evidence", "arguments": {"slug": "warren-buffett", "include_receipt_card_png": True}},
    }).json()
    assert buffett["result"]["isError"] is False
    assert any(b.get("type") == "image" and b.get("mimeType") == "image/png" for b in buffett["result"]["content"])

    # Oversized body rejected cleanly.
    big = client.post("/api/mcp", headers=hdrs, content=("x" * (260 * 1024)))
    assert big.status_code == 413
