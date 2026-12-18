"""Tests for VERITAS FastAPI Forensic Workbench endpoints and artifact path sandboxing."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from veritas.eval.datasets import save_manifest
from veritas.schemas import ClipRecord, ContenderPrediction
from veritas.workbench.app import create_app


def test_workbench_api_endpoints_and_artifact_sandbox(tmp_path: Path) -> None:
    manifests = tmp_path / "manifests"
    reports = tmp_path / "reports"
    artifacts = tmp_path / "artifacts"
    cache = tmp_path / "cache"
    (reports / "predictions").mkdir(parents=True)
    artifacts.mkdir(parents=True)

    dummy_mp4 = tmp_path / "clip.mp4"
    dummy_mp4.write_bytes(b"fake-mp4-bytes")

    clip = ClipRecord(
        clip_id="c_demo",
        dataset="demo_ds",
        tier="tier_b_post_cutoff",
        domain="bluff",
        speaker_id="spk_1",
        label=1,
        video_path=str(dummy_mp4),
        duration_seconds=8.0,
        source_date="2026-07-15",
    )
    save_manifest([clip], manifests / "demo.json")

    pred = ContenderPrediction(
        clip_id="c_demo",
        contender_id="b1_classical_av",
        speaker_id="spk_1",
        dataset="demo_ds",
        tier="tier_b_post_cutoff",
        label=1,
        raw_score=0.72,
        calibrated_prob=0.68,
        ci_low=0.52,
        ci_high=0.84,
        decision="DECEPTIVE",
    )
    (reports / "predictions" / "b1_classical_av.json").write_text(
        json.dumps([pred.model_dump()]), encoding="utf-8"
    )

    app = create_app(
        manifests_dir=manifests,
        reports_dir=reports,
        artifacts_dir=artifacts,
        cache_dir=cache,
    )
    client = TestClient(app)

    r_home = client.get("/")
    assert r_home.status_code == 200
    assert "VERITAS" in r_home.text

    r_status = client.get("/api/status")
    assert r_status.status_code == 200
    assert r_status.json()["n_clips"] == 1
    assert "b1_classical_av" in r_status.json()["contenders_available"]

    r_clips = client.get("/api/clips")
    assert r_clips.status_code == 200
    assert r_clips.json()[0]["prediction_summary"]["decision"] == "DECEPTIVE"

    r_detail = client.get("/api/clips/c_demo")
    assert r_detail.status_code == 200
    assert r_detail.json()["clip"]["speaker_id"] == "spk_1"
    assert len(r_detail.json()["contender_comparison"]) == 1
    assert r_detail.json()["contender_comparison"][0]["contender_id"] == "b1_classical_av"

    # Security check: artifact endpoint MUST reject path traversal outside artifacts_dir
    secret = tmp_path / "secret.jpg"
    secret.write_bytes(b"not-allowed")
    r_bad = client.get("/api/artifact", params={"path": str(secret)})
    assert r_bad.status_code == 403

    # VERITAS v2 interactive intake-check endpoint
    r_abstain = client.get("/api/intake-check", params={"duration_seconds": 6.5, "has_same_speaker_baseline": False})
    assert r_abstain.status_code == 200
    assert r_abstain.json()["status"] == "AUTO_ABSTAIN_INSUFFICIENT_CONTEXT"
    assert r_abstain.json()["auto_abstain"] is True

    r_ok = client.get("/api/intake-check", params={"duration_seconds": 22.0, "has_same_speaker_baseline": False})
    assert r_ok.status_code == 200
    assert r_ok.json()["status"] == "ELIGIBLE_SUSTAINED_SELF_BASELINE"
    assert r_ok.json()["auto_abstain"] is False
