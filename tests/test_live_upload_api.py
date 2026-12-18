"""Exercise real upload, decode, measurement and evidence paths with a blinded test runner."""

import io
import json
import subprocess
import time
from pathlib import Path
from threading import Event
from unittest.mock import Mock

import av
import numpy as np
import pytest
from fastapi.testclient import TestClient

from veritas.astra import codex_live_runner as live
from veritas.astra.blind_staging import v2_examiner_output_schema, v2_judge_output_schema
from veritas.config import REPORTS_DIR
from veritas.contenders.c4_veritas_v2 import CONTENDER_ID
from veritas.workbench import jobs
from veritas.workbench.app import create_app

UPLOAD = "/api/analyze/upload"
JOBS = "/api/analyze/jobs"
ABSTAIN = "AUTO_ABSTAIN_INSUFFICIENT_CONTEXT"


def _client(root, runner, reports=None):
    return TestClient(create_app(
        root / "manifests", reports or root / "reports", root / "evidence",
        root / "cache", root / "uploads", runner,
    ))


def _video(frequency=180, fmt="mp4", seconds=1):
    buf = io.BytesIO()
    with av.open(buf, mode="w", format=fmt) as container:
        video = container.add_stream("libx264", rate=15)
        video.codec_context.width, video.codec_context.height = 160, 120
        video.codec_context.pix_fmt = "yuv420p"
        audio = container.add_stream("aac", rate=16000)
        audio.codec_context.layout = "mono"
        for i in range(15 * seconds):
            pixels = np.zeros((120, 160, 3), dtype=np.uint8)
            offset = (i % 15) * 5
            pixels[:, offset:offset + 50] = 220
            frame = av.VideoFrame.from_ndarray(pixels, format="rgb24")
            container.mux(video.encode(frame))
        container.mux(video.encode())
        samples = np.arange(16000 * seconds)
        tone = np.sin(2 * np.pi * frequency * samples / 16000)
        tone[samples % 16000 >= 12000] = 0  # Measurable noise floor for adaptive voice detection.
        sound = av.AudioFrame.from_ndarray((tone * 8000).astype(np.int16)[None], format="s16", layout="mono")
        sound.sample_rate = 16000
        container.mux(audio.encode(sound))
        container.mux(audio.encode())
    return buf.getvalue()


def _wait(client, job, expected="completed"):
    deadline = time.monotonic() + 45
    while time.monotonic() < deadline:
        response = client.get(f"{JOBS}/{job['job_id']}")
        assert response.status_code == 200
        state = response.json()
        if state["status"] not in ("queued", "running"):
            assert state["status"] == expected, state["error"]
            return state
        time.sleep(0.05)
    pytest.fail(f"Timed out waiting for {job}")


def _runner(stage_dir, prompt, output_schema):
    examiner = (stage_dir / "batch_items.json").exists()
    manifest = "batch_items.json" if examiner else "judge_items.json"
    assert f"Get-Content ./{manifest} -Raw" in prompt
    text = (stage_dir / manifest).read_text(encoding="utf-8")
    assert all(word not in text for word in ('"label"', "PRIVATE", "upload_", "trial_lie"))
    item, = json.loads(text)
    common = dict(blind_id=item["blind_id"], binary_leaning="DECEPTIVE",
                  verbal_confidence=0.65, strongest_benign_explanation="Changing lighting")
    if examiner:
        assert output_schema == v2_examiner_output_schema()
        assert "video_understanding_get_metadata" in prompt and "video_understanding_video_view" in prompt
        assert (stage_dir / item["video_file"]).is_file()
        assert "local_telemetry" in item and "within_subject_delta_digest" in item
        if item["intake_status"] in ("ELIGIBLE_COMPARATIVE_GROUP", "ELIGIBLE_WITH_BASELINE"):
            assert (stage_dir / item["reference_video_file"]).is_file()
        else:
            assert "reference_video_file" not in item and not (stage_dir / "reference.mp4").exists()
        row = dict(
            common, deception_signal_score=0.8, refused=False, summary="Movement",
            within_subject_baseline_summary="Higher pitch", prosecution_brief="Rapid change",
            defense_brief="Camera motion", cues=[
                dict(start_s=0.2, end_s=0.6, channel=channel, cue_type=cue,
                     description=cue, direction="ambiguous", strength=0.4,
                     baseline_comparison="More movement", benign_alternative="Camera motion")
                for channel, cue in [("visual", "Moving stripe"), ("acoustic", "Tone")]
            ],
        )
    else:
        assert output_schema == v2_judge_output_schema()
        assert list(stage_dir.iterdir()) == [stage_dir / manifest]
        assert item["stage1_score"] == 0.8 and item["defense_brief"] == "Camera motion"
        assert item["within_subject_deltas"]
        row = dict(common, deception_signal_score=0.68, adjudication_summary="Mixed evidence")
    return {"results": [row]}


def test_short_clip_no_model_calls(tmp_path):
    runner = Mock(side_effect=AssertionError("Short isolated clip reached Astra"))
    with _client(tmp_path, runner) as client:
        response = client.post(UPLOAD, files={"video": ("tiny.mp4", _video())})
        assert response.status_code == 202
        job = response.json()
        assert job["intake_preview"]["status"] == ABSTAIN
        assert _wait(client, job)["progress_pct"] == 100
        detail = client.get("/api/clips/" + job["clip_id"]).json()
        pred = detail["prediction"]
        assert pred["intake_status"] == ABSTAIN and pred["decision"] == "ABSTAIN"
        assert (pred["calibrated_prob"], pred["ci_low"], pred["ci_high"]) == (0.5, 0, 1)
        assert pred["api_turns"] == 0
        assert 165 < detail["local_telemetry"]["features"]["ac_f0_mean_hz"] < 195
        assert "vis_face_detected_ratio" in detail["local_telemetry"]["features"]
        curve = detail["local_telemetry"]["prosody_100hz"]
        assert 98 <= len(curve["f0_hz"]) <= 107
        assert len(curve["f0_hz"]) == len(curve["rms"])
        runner.assert_not_called()


def test_exactly_fifteen_seconds_uses_internal_baseline(tmp_path):
    runner = Mock(side_effect=_runner)
    with _client(tmp_path, runner) as client:
        response = client.post(UPLOAD, files={"video": ("statement.mov", _video(fmt="mov", seconds=15))})
        assert response.status_code == 202
        job = response.json()
        assert job["intake_preview"]["duration_seconds"] == 15
        assert _wait(client, job)["intake_status"] == "ELIGIBLE_SUSTAINED_SELF_BASELINE"
        detail = client.get("/api/clips/" + job["clip_id"]).json()
        assert detail["reference_clips"] == []
        assert runner.call_count == 2


def test_baseline_grounding_restart_and_delete(tmp_path):
    runner = Mock(side_effect=_runner)
    target = _video(240)
    with _client(tmp_path, runner, REPORTS_DIR) as client:
        response = client.post(
            UPLOAD, files={"video": ("trial_lie.mp4", target),
                           "baseline_video": ("PRIVATE.mkv", _video(150, "matroska"))},
            data={"speaker_label": "PRIVATE", "notes": "PRIVATE notes"},
        )
        assert response.status_code == 202
        job = response.json()
        cid = job["clip_id"]
        assert _wait(client, job)["intake_status"] == "ELIGIBLE_COMPARATIVE_GROUP"
        assert runner.call_count == 2
        stages = [call.args[0] for call in runner.call_args_list]
        assert stages[0] != stages[1] and not any(path.exists() for path in stages)
        assert client.get("/api/clips/" + cid).json()["prediction"]["raw_score"] == 0.68

    with _client(tmp_path, runner) as client:
        status = client.get("/api/status").json()
        assert status["n_user_uploads"] == 1 and status["n_clips"] == 2
        assert isinstance(status["codex_cli_available"], bool)
        assert "gpt-6.3-astra" in status["live_engine"]
        assert status["default_contender"] == CONTENDER_ID
        clips = client.get("/api/clips").json()
        assert len(clips) == 2 and all(c["is_user_upload"] and c["label"] is None for c in clips)
        assert clips[0]["prediction_summary"]["raw_score"] == 0.68
        detail = client.get("/api/clips/" + cid).json()
        pred = detail["prediction"]
        assert pred["summary"] == "Mixed evidence" and pred["prosecution_brief"] == "Rapid change"
        assert pred["api_turns"] == 2 and pred["label"] is None
        expected = live.build_live_calibrator(REPORTS_DIR).predict_with_conformal(np.array([0.68]))[0]
        assert expected[0] != 0.68
        assert tuple(pred[k] for k in ("calibrated_prob", "ci_low", "ci_high", "decision")) == expected
        assert detail["available_predictions"] == [CONTENDER_ID]
        ref = detail["reference_clips"][0]["clip_id"]
        assert pred["reference_clip_ids"] == [ref]
        assert client.get("/api/clips/" + ref).json()["local_telemetry"]["features"]["ac_f0_mean_hz"] > 0
        assert client.get("/api/video/" + cid).content == target
        with av.open(io.BytesIO(client.get("/api/video/" + ref).content)) as video:
            assert video.format.name.startswith("mov")
            assert [s.codec_context.name for s in video.streams] == ["h264", "aac"]
        assert len(pred["cues"]) == 2 and all(c["verified"] for c in pred["cues"])
        frame = pred["cues"][0]["frame_artifact_paths"][0]
        assert not Path(frame).is_absolute()
        assert client.get("/api/artifact", params={"path": frame}).content.startswith(b"\xff\xd8")
        assert client.get("/api/artifact", params={"path": "../outside.jpg"}).status_code == 403
        url = f"{JOBS}/{job['job_id']}"
        assert client.delete(url).status_code == 200
        for path in [url, "/api/clips/" + cid, "/api/video/" + ref, "/api/video/" + cid]:
            assert client.get(path).status_code == 404
        assert client.delete(url).status_code == 404
        assert client.get("/api/artifact", params={"path": frame}).status_code == 404
        assert not list((tmp_path / "uploads" / "jobs").iterdir())
        assert not list((tmp_path / "cache").rglob("*.json"))
        assert not list((tmp_path / "evidence").rglob("*.jpg"))


def test_reject_invalid_media_and_paths(tmp_path, monkeypatch):
    with _client(tmp_path, _runner) as client:
        for name in ("bad.exe", "../clip.mp4", "broken.mp4"):
            assert client.post(UPLOAD, files={"video": (name, b"bad")}).status_code == 400
        monkeypatch.setattr(jobs, "MAX_UPLOAD_BYTES", 8)
        response = client.post(UPLOAD, files={"video": ("large.mp4", b"123456789")})
        assert response.status_code == 400 and "150 MiB" in response.text
        assert client.get(JOBS).json() == []
        assert not list((tmp_path / "uploads" / "jobs").iterdir())


def test_running_duplicate_and_cancellation(tmp_path):
    entered, release = Event(), Event()

    def blocked(*args):
        entered.set()
        assert release.wait(15)
        return _runner(*args)

    runner = Mock(side_effect=blocked)
    files = {"video": ("short.mp4", _video()), "baseline_video": ("ref.mp4", _video(145))}
    with _client(tmp_path, runner) as client:
        try:
            first = client.post(UPLOAD, files=files).json()
            assert entered.wait(20)
            duplicate = client.post(UPLOAD, files=files).json()
            assert duplicate["job_id"] == first["job_id"] and duplicate["status"] == "running"
            assert duplicate["stage"] == "astra_stage1_video" and duplicate["progress_pct"] == 55
            assert len(client.get(JOBS).json()) == 1
            url = JOBS + "/" + first["job_id"]
            assert client.delete(url).json()["status"] == "cancelled"
            assert client.get(url).status_code == 404
        finally:
            release.set()
    assert runner.call_count == 1
    assert not list((tmp_path / "uploads" / "jobs").iterdir())
    assert not list((tmp_path / "cache").rglob("*.json"))


def test_forced_diagnostic_and_failed_retry(tmp_path):
    runner = Mock(side_effect=RuntimeError("model unavailable"))
    with _client(tmp_path, runner) as client:
        files = {"video": ("short.mp4", _video())}
        data = {"analysis_mode": "force_full"}
        failed = client.post(UPLOAD, files=files, data=data).json()
        assert "model unavailable" in _wait(client, failed, "failed")["error"]
        assert not runner.call_args.args[0].exists()
        runner.side_effect = _runner
        job = client.post(UPLOAD, files=files, data=data).json()
        _wait(client, job)
        assert [j["job_id"] for j in client.get(JOBS).json()] == [job["job_id"], failed["job_id"]]
        pred = client.get("/api/clips/" + job["clip_id"]).json()["prediction"]
        assert pred["intake_status"] == ABSTAIN and "forced diagnostic" in pred["intake_reason"]
        assert pred["decision"] == "ABSTAIN" and pred["api_turns"] == 2
        assert pred["calibrated_prob"] == pred["raw_score"] == 0.68


def test_queued_job_deduplicates_and_cancels_before_execution(tmp_path):
    release = Event()

    def blocked(*args):
        assert release.wait(25)
        return _runner(*args)

    runner = Mock(side_effect=blocked)
    target = _video()
    with _client(tmp_path, runner) as client:
        try:
            pending = []
            for freq in (140, 160, 220):
                files = {"video": ("clip.mp4", target), "baseline_video": ("ref.mp4", _video(freq))}
                response = client.post(UPLOAD, files=files)
                assert response.status_code == 202
                pending.append(response.json()["job_id"])
            assert len(set(pending)) == 3
            duplicate = client.post(UPLOAD, files=files).json()
            assert duplicate["status"] == "queued" and duplicate["job_id"] == pending[-1]
            assert client.delete(JOBS + "/" + pending.pop()).json()["status"] == "cancelled"
            assert len(client.get(JOBS).json()) == 2
        finally:
            release.set()
        for jid in pending:
            _wait(client, {"job_id": jid})
        assert runner.call_count == 4


def test_subscription_cli_transport_and_cleanup(tmp_path, monkeypatch):
    monkeypatch.setenv("CODEX_API_KEY", "must not pass")
    monkeypatch.setenv("OPENAI_API_KEY", "must not pass")
    monkeypatch.setattr(live, "find_codex_binary", lambda: "codex.ps1")
    prompt = "long prompt " * 6000

    def execute(cmd, **kwargs):
        assert not {"OPENAI_API_KEY", "CODEX_API_KEY"}.intersection(kwargs["env"])
        if cmd[-2:] == ["login", "status"]:
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="Logged in using ChatGPT")
        assert cmd[:5] == ["pwsh", "-NoProfile", "-File", "codex.ps1", "exec"]
        assert cmd[-1] == "-" and kwargs["input"] == prompt and prompt not in cmd
        assert cmd[cmd.index("-C") + 1] == str(tmp_path)
        assert cmd[cmd.index("-m") + 1] == "gpt-6.3-astra"
        assert cmd[cmd.index("-s") + 1] == "read-only"
        assert "--skip-git-repo-check" in cmd and "--ephemeral" in cmd
        assert 'forced_login_method="chatgpt"' in cmd
        assert json.loads(Path(cmd[cmd.index("--output-schema") + 1]).read_text()) == {"type": "object"}
        Path(cmd[cmd.index("-o") + 1]).write_text('{"results":[]}', encoding="utf-8")
        return subprocess.CompletedProcess(cmd, 0, stderr="")

    run = Mock(side_effect=execute)
    monkeypatch.setattr(subprocess, "run", run)
    assert live.run_codex_structured(tmp_path, prompt, {"type": "object"}) == {"results": []}
    login = subprocess.CompletedProcess("codex", 0, stdout="", stderr="Logged in using ChatGPT")
    run.side_effect = [login, subprocess.TimeoutExpired("codex", 1, stderr=b"timeout detail")]
    with pytest.raises(RuntimeError, match="timed out.*timeout detail"):
        live.run_codex_structured(tmp_path, prompt, {}, timeout_s=1)
    run.side_effect = [login, subprocess.CompletedProcess("codex", 1, stderr="failed sign-in")]
    with pytest.raises(RuntimeError, match="failed sign-in"):
        live.run_codex_structured(tmp_path, prompt, {})
    run.side_effect = [subprocess.CompletedProcess("codex", 0, stdout="", stderr="Logged in using API key")]
    with pytest.raises(RuntimeError, match="ChatGPT login"):
        live.run_codex_structured(tmp_path, prompt, {})
    assert not list(tmp_path.iterdir())
