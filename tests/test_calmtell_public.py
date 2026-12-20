"""Public API contracts with real signed tokens and media, without external requests."""

import base64
import hashlib
import io
import json
import re
import subprocess
import time
import uuid
import wave
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import parse_qsl, urlsplit

import httpx
import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import rsa
from fastapi.testclient import TestClient
from PIL import Image

from test_live_upload_api import JOBS, UPLOAD, _video, _wait
from veritas.astra.openai_user_runner import (
    OpenAIPlanEligibilityError, OpenAIPlanUnavailableError, OpenAIUsageLimitError, openai_user_runner,
)
from veritas.auth.openai_oauth import OpenAIOAuth, AuthError
from veritas.config import REPORTS_DIR
from veritas.contenders.c6_veritas_v4_tba import (
    CONTENDER_ID, V4_ELICITATION_REVIEW_PROMPT_TEMPLATE, V4_TBA_EXAMINER_PROMPT_TEMPLATE,
    v4_elicitation_review_schema, v4_tba_examiner_output_schema,
)
from veritas.workbench import app as workbench
from veritas.workbench.consumer import translate_prediction_to_consumer_read

AUTH = "/api/auth/"
CALLBACK = "/auth/callback"
LOCAL = "http://127.0.0.1:8123"
ISSUER = "https://auth.openai.com"
RESOURCE = "https://api.openai.com/v1"
SCOPES = "openid profile email offline_access resource.invoke chatgpt.tokens.use.direct"
KEY = "sk-proj-session-only-test-4f9a"
BANNED = ("AUROC", "ECE", "Platt", "FACS", "DeLong", "Tier B", "Tier A", "Tier C", "Contender",
          "Conformal", "ProMax", "Telemetry", "Brier", "OOF", "AU12", "AU4", "AU1+4", "c4_veritas_v2",
          "ABSTAIN", "DECEPTIVE", "TRUTHFUL")


def _plain(data):
    text = json.dumps(data).casefold()
    standalone = {"AUROC", "ECE", "Platt", "FACS", "DeLong", "Brier", "OOF"}
    assert not [word for word in BANNED if (
        re.search(rf"\b{re.escape(word.casefold())}\b", text) if word in standalone else word.casefold() in text
    )]


def _sse(*events):
    return httpx.Response(200, headers={"Content-Type": "text/event-stream"},
                          content="".join("data: " + json.dumps(event) + "\n\n" for event in events))


class Provider:
    def __init__(self, root):
        self.registration = root / "config" / "registration.json"
        self.key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        self.claims = {"iss": ISSUER, "aud": "issued", "sub": "user", "email": "reader@example.org",
                       "exp": int(time.time()) + 600}
        self.scope = SCOPES
        self.grants = []
        self.calls = []
        self.bad_signature = False
        self.hosted = False
        self.expires = 3600
        self.bearer = "access-private"
        self.failure = None
        self.revoked = False

    def __call__(self, request):
        url = str(request.url)
        if url == ISSUER + "/.well-known/openid-configuration":
            return httpx.Response(200, json={"issuer": ISSUER, "jwks_uri": ISSUER + "/keys",
                                             "revocation_endpoint": ISSUER + "/revoke"})
        if url == ISSUER + "/keys":
            key = jwt.algorithms.RSAAlgorithm.to_jwk(self.key.public_key(), as_dict=True)
            return httpx.Response(200, json={"keys": [dict(key, kid="test", alg="RS256")]})
        if url == ISSUER + "/revoke":
            assert dict(parse_qsl(request.content.decode()))["token"].startswith("refresh-private")
            self.revoked = True
            return httpx.Response(200)
        if url == ISSUER + "/api/accounts/oauth/token":
            assert request.method == "POST"
            if not self.hosted:
                assert json.loads(self.registration.read_text())["client_id"] == "issued"
            grant = dict(parse_qsl(request.content.decode()))
            self.grants.append(grant)
            assert grant["client_id"] == "issued" and grant["resource"] == RESOURCE
            if grant["grant_type"] == "refresh_token":
                n = len(self.grants) - 1
                assert grant["refresh_token"] == f"refresh-private-{n}" and "scope" not in grant
                self.bearer = f"access-private-{n}"
                return httpx.Response(200, json={"access_token": self.bearer,
                                                 "refresh_token": f"refresh-private-{n+1}", "expires_in": 3600})
            key = rsa.generate_private_key(public_exponent=65537, key_size=2048) if self.bad_signature else self.key
            token = jwt.encode(self.claims, key, algorithm="RS256", headers={"kid": "test"})
            return httpx.Response(200, json={"id_token": token, "scope": self.scope, "expires_in": self.expires,
                                             "access_token": self.bearer, "refresh_token": "refresh-private-1"})

        assert request.headers["authorization"] == "Bearer " + self.bearer
        if url == RESOURCE + "/models":
            assert request.method == "GET"
            if self.bearer == KEY:
                return httpx.Response(200, json={"data": [{"id": "gpt-6.3-astra"}]})
            return httpx.Response(200, json={"models": [{"slug": "hidden", "visibility": "hide"},
                                                        {"slug": "gpt-6.3-astra", "visibility": "list"}]})
        assert request.method == "POST" and url == RESOURCE + "/responses"
        payload = json.loads(request.content)
        self.calls.append(payload)
        if self.failure == 429:
            return httpx.Response(429, text=self.bearer)
        if self.failure:
            return _sse({"type": "response.failed", "response": {"error": {"code": self.failure}}})
        prompt = payload["input"][0]["content"][0]["text"]
        bid = re.search(r'"blind_id": "(clip_\w+)"', prompt)[1]
        row = {"blind_id": bid, "deception_signal_score": 0.76, "verbal_confidence": 0.68,
               "strongest_benign_explanation": "They may be choosing their words carefully.",
               "defense_brief": "They may be thinking.",
               "follow_up_questions": [
                   dict(question="Which day was it?", why_it_works="It narrows down the time.",
                        straight_answer_looks_like="Names a day.", evasive_answer_looks_like="Changes the subject."),
                   dict(question="What happened next?", why_it_works="It fills in the order.",
                        straight_answer_looks_like="Names the next step.", evasive_answer_looks_like="Repeats the start."),
               ]}
        if len(self.calls) == 1:
            cue = dict(start_s=0.1, end_s=0.6, channel="visual", cue_type="movement",
                       direction="deceptive_signal", description="They turn to one side.",
                       benign_alternative="The camera may have moved.", strength=0.6,
                       baseline_comparison="They moved more.", stimulus_t0_s=0.05, indicator_code="anchor_point_shift")
            row.update(prosecution_brief="They pause before answering.", refused=False, summary="Two changes.",
                       within_subject_baseline_summary="More movement.", direct_comparison=False,
                       stimulus_events=[dict(stimulus_t0_s=0.05, turn_type="probe", trigger_summary="Which day?")],
                       directness_audit=dict(style="Mixed", headline="A short pause", detail="They repeat the question."),
                       verifiability_audit=dict(committed_on_record=["Last week"], left_unsaid=["The day"]),
                       cues=[cue, dict(cue, start_s=0.3, channel="verbal", cue_type="repeat",
                                       indicator_code="stalling_or_repeat", description="They repeat the question.")])
        else:
            row.update(adjudication_summary="A short pause.", deception_signal_score=0.19,
                       defense_brief="They may be checking the date in their head.")
            row["follow_up_questions"][0]["question"] = "Which day last week was it?"
        text = json.dumps({"results": [row]})
        return _sse({"type": "response.output_text.delta", "delta": text[:12]},
                    {"type": "response.output_text.delta", "delta": text[12:]},
                    {"type": "response.completed", "response": {"status": "completed"}})


@pytest.fixture(autouse=True)
def isolated(monkeypatch):
    for name in ("CLIENT_ID", "REDIRECT_URI", "CLIENT_SECRET"):
        monkeypatch.delenv("OPENAI_OAUTH_" + name, raising=False)
    monkeypatch.setattr(workbench, "find_codex_binary", lambda: None)


@pytest.fixture
def provider(tmp_path):
    return Provider(tmp_path)


def _app(root, provider):
    return workbench.create_app(root / "manifests", root / "reports", root / "artifacts",
                                root / "cache", root / "uploads", config_dir=root / "config",
                                openai_transport=httpx.MockTransport(provider))


def _start(client, provider):
    url = client.post(AUTH + "openai/start").json()["authorize_url"]
    assert url.split("?")[0] == ISSUER + "/api/accounts/authorize"
    params = dict(parse_qsl(urlsplit(url).query))
    provider.claims["nonce"] = params["nonce"]
    return params


def _callback(client, params, **extra):
    return client.get(CALLBACK, params={"state": params["state"], "code": "private-code",
                                        "client_id": "issued", **extra}, follow_redirects=False)


def test_dynamic_pkce_registration_confirmation_and_return(tmp_path, provider):
    with TestClient(_app(tmp_path, provider), base_url="http://localhost:8123") as client:
        p = _start(client, provider)
        assert p["redirect_uri"] == LOCAL + CALLBACK
        assert p["client_id"] == "dynamic_agent_client" and p["agent_name_hint"] == "Glass House"
        assert uuid.UUID(p["ext_agent_host_id"]).urn == p["ext_agent_host_id"]
        assert p["resource"] == RESOURCE and p["scope"] == SCOPES
        assert p["code_challenge_method"] == "S256" and p["response_type"] == "code"
        actual = client.get(p["redirect_uri"], params={"client_id": "issued", "state": p["state"], "code": "ok"})
        assert actual.status_code == 200
        grant, = provider.grants
        verifier = grant.pop("code_verifier")
        challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).decode().rstrip("=")
        assert challenge == p["code_challenge"]
        assert grant == {"grant_type": "authorization_code", "code": "ok", "redirect_uri": p["redirect_uri"],
                         "client_id": "issued", "resource": RESOURCE}
        status = client.get(AUTH + "status")
        assert "access-private" not in status.text and "refresh-private" not in status.text
        assert status.json()["mode"] == "chatgpt_oauth" and status.json()["plan_sharing_enabled"]
        assert status.json()["first_sign_in_confirmation_needed"]
        assert client.post(AUTH + "confirm-welcome").json()["first_sign_in_confirmation_needed"] is False
        returning = _start(client, provider)
        assert returning["login_hint"] == provider.claims["email"]
        assert _callback(client, returning).status_code == 303
        assert not client.get(AUTH + "status").json()["first_sign_in_confirmation_needed"]
        assert client.post(AUTH + "logout").json()["mode"] == "none" and provider.revoked
    with TestClient(_app(tmp_path, provider), base_url=LOCAL) as client:
        again = _start(client, provider)
        assert again["ext_agent_host_id"] == p["ext_agent_host_id"]
        assert again["client_id"] == "issued" and "agent_name_hint" not in again
        assert _callback(client, again, client_id="changed").status_code == 400
        again = _start(client, provider)
        assert client.get(AUTH + "openai/callback", params={"state": again["state"], "code": "ok"},
                          follow_redirects=False).status_code == 303
    assert set(json.loads(provider.registration.read_text())) == {"ext_agent_host_id", "client_id"}


def test_invalid_state_decline_replay_and_missing_client(tmp_path, provider):
    app = _app(tmp_path, provider)
    with TestClient(app, base_url=LOCAL) as client:
        p = _start(client, provider)
        assert _callback(client, p, state="wrong").status_code == 400
        assert _callback(TestClient(app, base_url=LOCAL), p).status_code == 400
        denied = _callback(client, p, error="access_denied")
        assert denied.status_code == 303 and "access_denied" in denied.headers["location"]
        assert _callback(client, p).status_code == 400
        p = _start(client, provider)
        assert client.get(CALLBACK, params={"state": p["state"], "code": "x"}).status_code == 400
        assert _callback(client, _start(client, provider), client_id="dynamic_agent_client").status_code == 400
        assert not provider.grants
        p = _start(client, provider)
        with ThreadPoolExecutor(2) as pool:
            statuses = list(pool.map(lambda _: _callback(client, p).status_code, range(2)))
        assert sorted(statuses) == [303, 400] and len(provider.grants) == 1


def test_expired_state_and_rotating_refresh(tmp_path, provider):
    auth = OpenAIOAuth(tmp_path / "config", httpx.MockTransport(provider))
    _, session = auth.session(None)
    auth.start(session, True, 8123)
    pending = session.pending
    assert 599 < pending.expires - time.monotonic() <= 600
    pending.expires -= 601
    with pytest.raises(AuthError):
        auth.callback(session, {"state": pending.state, "client_id": "issued", "code": "ok"})
    assert not provider.grants and not session.pending
    auth.start(session, True, 8123)
    provider.claims["nonce"] = session.pending.nonce
    assert auth.callback(session, {"state": session.pending.state, "client_id": "issued", "code": "ok"})
    for i in (1, 2):
        session.expires = time.time() + 59
        assert auth.bearer(session, session.generation) == f"access-private-{i}"
        assert session.refresh_token == f"refresh-private-{i+1}"


@pytest.mark.parametrize("bad", ["nonce", "signature", "iss", "aud", "exp"])
def test_reject_invalid_identity(tmp_path, provider, bad):
    with TestClient(_app(tmp_path, provider), base_url=LOCAL) as client:
        p = _start(client, provider)
        if bad == "signature":
            provider.bad_signature = True
        else:
            provider.claims[bad] = 1 if bad == "exp" else "wrong"
        assert _callback(client, p).status_code == 400
        assert client.get(AUTH + "status").json()["mode"] == "none"
        assert _callback(client, p).status_code == 400


def test_hosted_identity_only(tmp_path, provider, monkeypatch):
    provider.hosted = True
    provider.scope = "openid profile email chatgpt.tokens.use.direct.other"
    site = "https://fivetell.example"
    monkeypatch.setenv("OPENAI_OAUTH_CLIENT_ID", "issued")
    monkeypatch.setenv("OPENAI_OAUTH_REDIRECT_URI", site + CALLBACK)
    monkeypatch.setenv("OPENAI_OAUTH_CLIENT_SECRET", "confidential")
    with TestClient(_app(tmp_path, provider), base_url=site) as client:
        p = _start(client, provider)
        assert p["redirect_uri"] == site + CALLBACK and "client_secret" not in p
        assert "ext_agent_host_id" not in p and not provider.registration.exists()
        assert _callback(client, p).status_code == 303
        assert provider.grants[0]["client_secret"] == "confidential"
        status = client.get(AUTH + "status").json()
        assert status["mode"] == "chatgpt_oauth" and not status["plan_sharing_enabled"]
        assert not status["first_sign_in_confirmation_needed"]
        assert client.post(UPLOAD, files={"video": ("x.mp4", b"x")}).status_code == 403
        assert not provider.calls


def test_session_key_isolation_logout_and_anonymous_upload(tmp_path, provider, caplog):
    app = _app(tmp_path, provider)
    with TestClient(app, base_url="https://fivetell.example") as a:
        b = TestClient(app, base_url="https://fivetell.example")
        response = a.post(AUTH + "api-key", json={"api_key": KEY})
        cookie = response.headers["set-cookie"].lower()
        assert all(word in cookie for word in ("fivetell_session=", "httponly", "samesite=lax", "secure"))
        assert len(a.cookies["fivetell_session"]) == 43
        assert KEY not in response.text and response.json()["api_key_masked"] == "...4f9a"
        assert KEY not in a.get(AUTH + "status").text
        assert a.get(AUTH + "status").json()["mode"] == "api_key"
        assert b.get(AUTH + "status").json()["mode"] == "none"
        assert a.cookies["fivetell_session"] != b.cookies["fivetell_session"]
        original = a.cookies["fivetell_session"]
        assert b.post(AUTH + "api-key", headers={"Origin": "https://other.example"},
                      json={"api_key": KEY}).status_code == 403
        signed_out = a.post(AUTH + "logout").json()
        assert a.cookies["fivetell_session"] != original
        assert b.get(AUTH + "status", headers={"Cookie": f"fivetell_session={original}"}).json()["mode"] == "none"
        assert signed_out["mode"] == "none" and signed_out["api_key_masked"] is None
        response = a.post(UPLOAD, files={"video": ("x.mp4", b"x")})
        assert response.status_code == 401 and response.json() == {
            "detail": "Connect your ChatGPT account or add an OpenAI API key to analyze your video.",
            "error_code": "auth_required",
        }
        assert KEY not in caplog.text
        assert not any(KEY.encode() in p.read_bytes() for p in tmp_path.rglob("*") if p.is_file())


def test_local_opt_out_and_host_boundary(tmp_path, provider, monkeypatch):
    monkeypatch.setattr(workbench, "find_codex_binary", lambda: "codex.exe")
    app = _app(tmp_path, provider)
    with TestClient(app, base_url=LOCAL) as client:
        status = client.get(AUTH + "status")
        assert "Secure" not in status.headers["set-cookie"]
        assert status.json()["mode"] == "local_codex" and status.json()["local_codex_available"]
        assert client.post(AUTH + "logout").json()["mode"] == "none"
        assert client.get(AUTH + "status").json()["mode"] == "none"
        assert client.post(AUTH + "use-local-codex").json()["mode"] == "local_codex"
        for remote in (TestClient(app), TestClient(app, base_url=LOCAL, client=("192.0.2.9", 80))):
            assert remote.get(AUTH + "status").json()["mode"] == "none"
            assert remote.post(AUTH + "use-local-codex").status_code == 403
            assert remote.post(AUTH + "openai/start").status_code == 503


@pytest.mark.parametrize("by_key", [True, False])
def test_user_compute_to_private_job_and_consumer_read(tmp_path, provider, by_key):
    app = _app(tmp_path, provider)
    with TestClient(app, base_url=LOCAL) as client:
        if by_key:
            provider.bearer = KEY
            assert client.post(AUTH + "api-key", json={"api_key": KEY}).status_code == 200
        else:
            provider.expires = 10
            assert _callback(client, _start(client, provider)).status_code == 303
        files = {"video": ("PRIVATE.mp4", _video()), "baseline_video": ("normal.mp4", _video(220))}
        context = {"question_context": "Which day?", "notes": "Last week"} if by_key else {}
        submitted = client.post(UPLOAD, files=files, data=context)
        assert submitted.status_code == 202 and submitted.json()["error_code"] is None
        job = _wait(client, submitted.json())
        assert job["error_code"] is None and job["video_url"] == "/api/video/" + job["clip_id"]
        assert client.get(JOBS).json() == [job]
        detail = "/api/clips/" + job["clip_id"]
        read = job["consumer_read"]
        assert read == client.get(detail).json()["consumer_read"]
        pred = client.get(detail).json()["prediction"]
        assert pred["contender_id"] == CONTENDER_ID and pred["raw_score"] == 0.76
        assert pred["defense_brief"] == "They may be checking the date in their head."
        cluster, = pred["tba_clusters"]
        assert cluster["is_cross_channel"] and cluster["indicator_count"] == 2
        assert {cue["cluster_id"] for cue in pred["cues"]} == {cluster["cluster_id"]}
        assert read["verdict_label"] == "5-second cluster spotted"
        assert read["five_second_clusters"][0]["crop_url"] == read["moments"][0]["crop_url"]
        assert read["follow_up_questions"][0]["question"] == "Which day last week was it?"
        assert read["verdict_key"] == "closer_look" and not read["short_clip_holdback"]
        assert client.get(job["video_url"]).content == files["video"][1]
        crop = read["moments"][0]["crop_url"]
        assert client.get(crop).content.startswith(b"\xff\xd8")
        _plain(read)
        other = TestClient(app, base_url=LOCAL)
        assert other.get(JOBS).json() == [] and other.get("/api/clips").json() == []
        for url in (JOBS + "/" + job["job_id"], detail, job["video_url"], crop):
            assert other.get(url).status_code == 404
        assert other.delete(JOBS + "/" + job["job_id"]).status_code == 404
        assert len(provider.calls) == 2
        for payload, template, schema in zip(provider.calls,
                (V4_TBA_EXAMINER_PROMPT_TEMPLATE, V4_ELICITATION_REVIEW_PROMPT_TEMPLATE),
                (v4_tba_examiner_output_schema(), v4_elicitation_review_schema()), strict=True):
            assert payload["store"] is False and payload["stream"] is True and payload["model"] == "gpt-6.3-astra"
            assert payload["text"]["format"]["type"] == "json_schema"
            assert payload["text"]["format"]["schema"] == schema
            assert payload["instructions"].startswith(template.strip())
            prompt = payload["input"][0]["content"][0]["text"]
            assert "PRIVATE" not in prompt and job["clip_id"] not in prompt
        first, second = (p["input"][0]["content"] for p in provider.calls)
        if by_key:
            assert '"question_context": "Which day?"' in first[0]["text"] and '"notes": "Last week"' in first[0]["text"]
        else:
            assert '"question_context": ""' in first[0]["text"] and '"notes": ""' in first[0]["text"]
        assert '"stage1_score": 0.76' in second[0]["text"] and '"has_baseline": true' in second[0]["text"]
        assert '"is_cross_channel": true' in second[0]["text"] and "frame_artifact_paths" not in second[0]["text"]
        assert len(second) == 1 and second[0]["type"] == "input_text"
        images = [item["image_url"] for item in first if item["type"] == "input_image"]
        assert len(images) == 18
        for url in images:
            assert url.startswith("data:image/jpeg;base64,")
            with Image.open(io.BytesIO(base64.b64decode(url.split(",")[1]))) as picture:
                assert max(picture.size) <= 640 and picture.format == "JPEG"
        audio = [item["audio_url"] for item in first if item["type"] == "input_audio"]
        if by_key:
            assert len(audio) == 2
            for url in audio:
                assert url.startswith("data:audio/wav;base64,")
                with wave.open(io.BytesIO(base64.b64decode(url.split(",")[1]))) as wav:
                    assert wav.getframerate() == 16000 and wav.getnchannels() == 1
                    assert 0 < len(wav.readframes(46 * 16000)) <= 45 * 16000 * 2
        else:
            # OpenAI ChatGPT plan tokens (preview-limitations) accept text + images only, not raw audio.
            assert audio == []
        for path in tmp_path.rglob("*"):
            if path.is_file():
                assert all(value not in path.read_bytes() for value in (KEY.encode(), b"access-private", b"refresh-private"))


@pytest.mark.parametrize("failure", [429, "subscription_sharing_usage_limit_exceeded",
                                     "rate_limit_exceeded", "insufficient_quota"])
def test_usage_limit(tmp_path, provider, failure):
    provider.failure = failure
    run = openai_user_runner(provider.bearer, transport=httpx.MockTransport(provider))
    with pytest.raises(OpenAIUsageLimitError) as exc:
        run(tmp_path, "Judge", {})
    assert exc.value.error_code == "usage_limit_reached"


def test_failed_job_has_limit_code(tmp_path, provider):
    provider.failure = 429
    provider.bearer = KEY
    with TestClient(_app(tmp_path, provider)) as client:
        client.post(AUTH + "api-key", json={"api_key": KEY})
        job = client.post(UPLOAD, files={"video": ("test.mp4", _video())}, data={"analysis_mode": "force_full"})
        failed = _wait(client, job.json(), "failed")
        assert failed["error_code"] == "usage_limit_reached" and KEY not in json.dumps(failed)
        assert client.get(JOBS).json() == [failed]


def test_playback_excludes_decoded_audio_beyond_video_end(tmp_path, provider):
    path = tmp_path / "padded.mp4"
    subprocess.run([
        "ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi", "-i", "color=s=160x120:r=15:d=1",
        "-f", "lavfi", "-i", "sine=frequency=180:duration=1.25:sample_rate=16000",
        "-c:v", "libx264", "-c:a", "aac", str(path),
    ], check=True, timeout=30)
    with TestClient(_app(tmp_path, provider)) as client:
        client.post(AUTH + "api-key", json={"api_key": KEY})
        job = _wait(client, client.post(UPLOAD, files={"video": (path.name, path.read_bytes())}).json())
        detail = client.get("/api/clips/" + job["clip_id"]).json()
        raw = tmp_path / "uploads" / "jobs" / job["job_id"] / "analysis.json"
        original = json.loads(raw.read_text(encoding="utf-8"))["local_telemetry"]["prosody_100hz"]
        assert detail["clip"]["duration_seconds"] == 1
        assert not provider.calls
        for name in ("rms", "f0_hz"):
            assert len(original[name]) >= 125
            assert detail["local_telemetry"]["prosody_100hz"][name] == original[name][:100]


def test_hidden_model_and_interrupted_stream(tmp_path, provider):
    with pytest.raises(RuntimeError, match="unavailable"):
        openai_user_runner(provider.bearer, model="hidden", transport=httpx.MockTransport(provider))(tmp_path, "", {})
    assert not provider.calls

    def transport(request):
        if request.method == "GET":
            return provider(request)
        return _sse({"type": "response.output_text.delta", "delta": "{}"})

    with pytest.raises(RuntimeError, match="before completion"):
        openai_user_runner(provider.bearer, transport=httpx.MockTransport(transport))(tmp_path, "", {})


def test_long_media_caps_selected_model_and_completed_output(tmp_path):
    subprocess.run([
        "ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi", "-i", "color=s=960x540:r=1:d=48",
        "-f", "lavfi", "-i", "sine=frequency=220:duration=48:sample_rate=44100",
        "-c:v", "libx264", "-c:a", "aac", "-ac", "2", str(tmp_path / "target.mp4"),
    ], check=True, timeout=30)

    def transport(request):
        if request.method == "GET":
            return httpx.Response(200, json={"models": [{"slug": "selected", "visibility": "list"}]})
        payload = json.loads(request.content)
        assert payload["model"] == "selected"
        parts = payload["input"][0]["content"]
        stamps = [item["text"] for item in parts if item.get("text", "").startswith("target.mp4 at")]
        assert stamps == [f"target.mp4 at {t:.3f}s" for t in range(0, 48, 4)]
        for item in parts:
            if item["type"] == "input_image":
                with Image.open(io.BytesIO(base64.b64decode(item["image_url"].split(",")[1]))) as img:
                    assert img.size == (640, 360)
        audio, = [item["audio_url"] for item in parts if item["type"] == "input_audio"]
        with wave.open(io.BytesIO(base64.b64decode(audio.split(",")[1]))) as wav:
            assert wav.getnchannels() == 1 and wav.getframerate() == 16000
            assert len(wav.readframes(48 * 16000)) == 45 * 16000 * 2
        part = {"type": "output_text", "text": '```json\n{"results": []}\n```'}
        return _sse({"type": "response.completed", "response": {"output": [{"content": [part]}]}})

    run = openai_user_runner("access", api_key=True, model="selected", transport=httpx.MockTransport(transport))
    assert run(tmp_path, "Examine", {}) == {"results": []}


def test_local_oauth_models_auto_fallback_reconsent_and_plan_errors(tmp_path, provider):
    with TestClient(_app(tmp_path, provider), base_url=LOCAL) as client:
        # Identity-only sign-in triggers prompt=consent on reconnect.
        provider.scope = "openid profile email"
        p = _start(client, provider)
        assert "prompt" not in p
        assert _callback(client, p).status_code == 303
        assert client.get(AUTH + "models").json() == {"models": []}
        re = _start(client, provider)
        assert re.get("prompt") == "consent"

        # Full plan sharing populates /api/auth/models and hides visibility != list.
        provider.scope = SCOPES
        assert _callback(client, re).status_code == 303
        models = client.get(AUTH + "models").json()["models"]
        assert [m["slug"] for m in models] == ["gpt-6.3-astra"]

    # Auto model resolution falls back to the account's listed model when gpt-6.3-astra isn't present.
    seen = []

    def fallback_transport(request):
        if request.method == "GET":
            return httpx.Response(200, json={"models": [
                {"slug": "hidden-m", "visibility": "hide"},
                {"slug": "gpt-6.2-sol", "visibility": "list", "display_name": "GPT-6.2 Sol"},
            ]})
        seen.append(json.loads(request.content))
        return _sse({"type": "response.completed", "response": {"output_text": '{"ok": true}'}})

    run = openai_user_runner("access", model="auto", transport=httpx.MockTransport(fallback_transport))
    assert run(tmp_path, "Judge", {}) == {"ok": True}
    assert seen[0]["model"] == "gpt-6.2-sol"

    # Structured OpenAI subscription-sharing errors map cleanly.
    provider.failure = "subscription_sharing_user_not_eligible"
    with pytest.raises(OpenAIPlanEligibilityError) as elig:
        openai_user_runner(provider.bearer, transport=httpx.MockTransport(provider))(tmp_path, "Judge", {})
    assert elig.value.error_code == "plan_not_eligible"

    provider.failure = "subscription_sharing_usage_unavailable"
    with pytest.raises(OpenAIPlanUnavailableError) as unavail:
        openai_user_runner(provider.bearer, transport=httpx.MockTransport(provider))(tmp_path, "Judge", {})
    assert unavail.value.error_code == "plan_usage_unavailable"


def test_chatgpt_oauth_injects_local_transcript_into_stage1(tmp_path, provider, monkeypatch):
    from veritas.workbench import jobs as jobs_mod

    monkeypatch.setattr(
        jobs_mod,
        "transcribe_video_local",
        lambda path, cache_dir=None: (
            "We never collected that data.",
            [{"start_s": 0.2, "end_s": 1.8, "text": "We never collected that data."}],
        ),
    )
    with TestClient(_app(tmp_path, provider), base_url=LOCAL) as client:
        assert _callback(client, _start(client, provider)).status_code == 303
        submitted = client.post(UPLOAD, files={"video": ("speech.mp4", _video())}, data={"analysis_mode": "force_full"})
        assert submitted.status_code == 202
        job = _wait(client, submitted.json())
        assert job["status"] == "completed"
        first_prompt = provider.calls[0]["input"][0]["content"][0]["text"]
        assert "We never collected that data." in first_prompt
        detail = client.get("/api/clips/" + job["clip_id"]).json()
        assert detail["clip"]["transcript"] == "We never collected that data."
        assert detail["prediction"]["qa_turns"][0]["text_summary"] == "We never collected that data."


def test_published_predictions_have_plain_reads():
    count = 0
    for path in (REPORTS_DIR / "predictions").glob("*.json"):
        for prediction in json.loads(path.read_text(encoding="utf-8")):
            read = translate_prediction_to_consumer_read({}, prediction)
            _plain(read)
            assert len(read["could_be_nerves"]) >= 2
            count += 1
    assert count > 0


@pytest.mark.parametrize("decision,prob,key,label,confidence", [
    ("DECEPTIVE", .72, "closer_look", "Worth a closer look", "Clear lean"),
    ("TRUTHFUL", .28, "consistent", "Direct & consistent", "Clear lean"),
    ("TRUTHFUL", .35, "consistent", "Direct & consistent", "Moderate lean"),
    ("ABSTAIN", .81, "too_close", "Too close to call", "Not enough to call"),
    ("AUTO_ABSTAIN_INSUFFICIENT_CONTEXT", None, "too_close", "Too close to call", "Not enough to call"),
])
def test_plain_read(decision, prob, key, label, confidence):
    jargon = " ".join(BANNED)
    pred = {"decision": decision, "calibrated_prob": prob, "summary": jargon, "prosecution_brief": jargon,
            "cues": [{"channel": "visual", "description": jargon, "benign_alternative": jargon,
                      "direction": "deceptive_signal", "start_s": 1, "end_s": 2}],
            "benign_alternatives": [jargon, "The light changed."], "truth_side_arguments": ["They gave a date."]}
    read = translate_prediction_to_consumer_read({"duration_seconds": 16}, pred)
    _plain(read)
    assert (read["verdict_key"], read["verdict_label"], read["confidence_label"]) == (key, label, confidence)
    assert read["moments"][0]["channel_label"] == "Expression"
    assert read["could_be_nerves"][:2] == ["The light changed.", "They gave a date."]
    short = translate_prediction_to_consumer_read({"duration_seconds": 14.99}, {"decision": "ABSTAIN"})
    assert short["short_clip_holdback"] and short["holdback_reason"] and len(short["could_be_nerves"]) >= 2


def test_public_research_and_scored_samples(tmp_path, provider, monkeypatch):
    static = tmp_path / "web"
    static.mkdir()
    (static / "index.html").write_text("VERITAS research")
    monkeypatch.setattr(workbench, "STATIC_DIR", static)
    clips, predictions = [], []
    for i, decision in enumerate(["DECEPTIVE", "TRUTHFUL", "ABSTAIN", "TRUTHFUL", "DECEPTIVE"]):
        cid = f"clip_{decision}_{i}"
        path = tmp_path / f"{cid}.mp4"
        if i != 4:
            path.write_bytes(_video())
        clips.append(dict(clip_id=cid, speaker_id=f"person{i}", video_path=str(path), duration_seconds=1,
                          dataset="examples", domain="interview", label=i % 2, tier="tier_a_public"))
        predictions.append(dict(clip_id=cid, decision=decision, contender_id="c4_veritas_v2", calibrated_prob=.8,
                                cues=[dict(verified=True, channel="visual", description=" ".join(BANNED),
                                           frame_artifact_paths=["artifacts/c4_veritas_v2/DECEPTIVE.jpg"])]))
    crops = tmp_path / "artifacts" / "c4_veritas_v2"
    crops.mkdir(parents=True)
    Image.new("RGB", (8, 8)).save(crops / "DECEPTIVE.jpg")
    (tmp_path / "manifests").mkdir()
    (tmp_path / "manifests" / "demo.json").write_text(json.dumps(clips))
    scores = tmp_path / "reports" / "predictions"
    scores.mkdir(parents=True)
    (scores / "c4_veritas_v2.json").write_text(json.dumps(predictions))
    with TestClient(_app(tmp_path, provider)) as client:
        assert client.get("/").text == "VERITAS research"
        (static / "public").mkdir()
        (static / "public" / "index.html").write_text("FiveTell")
        assert client.get("/").text == "FiveTell" and client.get("/research").text == "VERITAS research"
        samples = client.get("/api/samples").json()
        assert len(samples) == 4
        _plain(samples)
        assert {s["consumer_read"]["verdict_key"] for s in samples} == {"closer_look", "consistent", "too_close"}
        for sample in samples:
            assert client.get(sample["video_url"]).status_code == 200
            assert client.get(sample["consumer_read"]["moments"][0]["crop_url"]).status_code == 200
            assert client.get("/api/clips/" + sample["clip_id"]).json()["consumer_read"] == sample["consumer_read"]
