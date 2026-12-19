"""Measured changes, window boundaries, and missing-evidence behavior."""

import json
import subprocess
import sys
from dataclasses import replace
from fractions import Fraction
from itertools import product
from pathlib import Path
from types import SimpleNamespace

import pytest

from veritas.features import microexpression_scan as scanner
from veritas.features.wording_scan import WORDING_TELL_IDS, stimulus_windows_from_prediction
from veritas.receipts import ClaimReceiptAudit, ReceiptItem, build_receipt_card, compute_deception_confidence
from veritas.workbench.consumer import _plain, translate_prediction_to_consumer_read


def _make_clip(path):
    """Real 30 fps MP4 with an 800 ms gap and a short pitch change."""
    import av
    import numpy as np

    with av.open(str(path), mode="w", format="mp4") as media:
        video = media.add_stream("libx264", rate=30)
        video.codec_context.width, video.codec_context.height = 160, 100
        video.codec_context.pix_fmt = "yuv420p"
        audio = media.add_stream("aac", rate=16000)
        audio.codec_context.layout = "mono"
        pixels = np.zeros((100, 160, 3), dtype=np.uint8)
        pixels[20:80, 50:110, 1] = 220
        for _ in range(300):
            media.mux(video.encode(av.VideoFrame.from_ndarray(pixels, format="rgb24")))
        media.mux(video.encode())
        t = np.arange(160000) / 16000
        tone = 8000 * np.sin(2 * np.pi * t * np.where((t >= 5.2) & (t < 5.6), 230, 150))
        tone[(t >= 3) & (t < 3.8)] = 0
        frame = av.AudioFrame.from_ndarray(tone.astype(np.int16)[None], format="s16", layout="mono")
        frame.sample_rate = 16000
        frame.time_base = Fraction(1, frame.sample_rate)
        frame.pts = 0
        media.mux(audio.encode(frame))
        media.mux(audio.encode())
    return path


class _Landmarker:
    """Controlled measurements on real decoded frames, independent of model weights."""

    count = 0

    def detect(self, image):
        assert image.width == 160
        i = self.count
        self.count += 1
        blink = any(start <= i < start + 3 for start in (15, 45, 246, 258))
        values = dict(mouthRollLower=0.75 if 96 <= i < 103 else 0,
                      mouthSmileLeft=0.65 if 120 <= i < 133 else 0, mouthSmileRight=0,
                      browInnerUp=0.6 if 150 <= i < 153 else 0,
                      eyeBlinkLeft=blink, eyeBlinkRight=blink, eyeLookOutRight=0.6 if i == 180 else 0)
        return SimpleNamespace(
            face_blendshapes=[[SimpleNamespace(category_name=k, score=v) for k, v in values.items()]],
            face_landmarks=[[SimpleNamespace(x=0.35, y=0.3), SimpleNamespace(x=0.65, y=0.7)]],
            facial_transformation_matrixes=[],
        )


def test_native_cadence_all_seven_and_peak_crops(tmp_path, monkeypatch):
    from PIL import Image
    from veritas.features import visual_kinematics

    clip = _make_clip(tmp_path / "input.mp4")
    model = _Landmarker()
    monkeypatch.setattr(visual_kinematics, "_get_landmarker", lambda path: model)
    audio = scanner._audio_samples(clip)
    assert 995 < len(audio) < 1010
    assert audio[100].time - audio[99].time == pytest.approx(0.01)
    observations = scanner.scan_microexpressions(
        clip, prediction={"stimulus_events": [{"stimulus_t0_s": 3}]}, artifact_dir=tmp_path / "face",
        prosody_100hz={"rms": [0.2] * 100, "f0_hz": [110] * 100},
    )
    assert model.count == 300
    assert len(observations) == len({x.tell_id for x in observations}) == 14
    physical = {x.tell_id: x for x in observations if x.family != "wording"}
    assert len(physical) == 7
    for row in physical.values():
        assert row.status == "detected" and row.in_five_sec_window, row
        assert 3 <= row.start_s < row.end_s <= 8 and 0 < row.intensity <= 1
        assert row.benign_alternative and row.plain_detail
        if row.family == "face":
            with Image.open(row.crop_path) as image:
                assert image.format == "JPEG" and image.width == 384
                assert image.getpixel((192, image.height // 2))[1] > 190
        else:
            assert row.crop_path is None
    assert physical["brow_tension_flash"].start_s == 5
    assert physical["brow_tension_flash"].end_s == 5.1
    assert physical["answer_latency_break"].end_s == pytest.approx(3.8, abs=0.03)
    assert physical["vocal_pitch_rupture"].start_s == pytest.approx(5.2, abs=0.03)


@pytest.mark.parametrize("length,expected", [(1, False), (2, True), (9, True), (10, False)])
def test_brow_duration_requires_40_to_300_ms(length, expected):
    samples = [scanner._Sample(i / 30, {"brow": float(60 <= i < 60 + length)}) for i in range(240)]
    events = scanner._face_events(samples, [(1, 6)], 1 / 30)
    assert bool(events["brow_tension_flash"]) == expected
    assert events["lip_compression"] is None


@pytest.mark.parametrize("windows,inside", [([], False), ([(1, 12)], False), ([(2, 7)], True)])
def test_outside_and_unanchored_changes_keep_actual_time(windows, inside):
    # The first five seconds after 1.0 end at 6.0, even for a longer input window.
    curve = {"rms": [0.1] * 900, "f0_hz": [125] * 900}
    curve["f0_hz"][601:621] = [200] * 20
    pitch, pause = scanner.scan_behavioral_tells(stimulus_windows=windows, prosody_100hz=curve)[-2:]
    assert pitch.status == "detected" and pitch.start_s == 6.01
    assert pitch.in_five_sec_window is inside
    assert pause.status == "normal"


@pytest.mark.parametrize("ticks,expected", [(69, "normal"), (70, "detected")])
def test_question_onset_silence_threshold(ticks, expected):
    curve = {"rms": [0.1] * 900, "f0_hz": [125] * 900}
    for values in curve.values():
        values[200:200 + ticks] = [0] * ticks
    pause = scanner.scan_behavioral_tells(stimulus_windows=[(2, 7)], prosody_100hz=curve)[-1]
    assert pause.status == expected
    if expected == "detected":
        assert (pause.start_s, pause.end_s) == (2, 2.7)


def test_missing_native_libraries_and_silent_media_are_unavailable(monkeypatch):
    def missing(*args):
        raise ImportError("Optional decoder unavailable")

    monkeypatch.setattr(scanner, "_face_samples", missing)
    monkeypatch.setattr(scanner, "_audio_samples", missing)
    for rows in (scanner.scan_behavioral_tells(Path(__file__)),
                 scanner.scan_behavioral_tells(prosody_100hz={"rms": [0] * 100, "f0_hz": [0] * 100})):
        assert len(rows) == 7
        assert all(x.status == "unavailable" and x.intensity == 0 and x.crop_path is None for x in rows)


def test_symmetric_smile_with_quiet_cheeks_and_head_turn():
    samples = []
    for i in range(240):
        v = dict(mouthSmileLeft=0.8, mouthSmileRight=0.8, cheekSquintLeft=0.7, cheekSquintRight=0.7)
        if 65 <= i < 71:
            v.update(cheekSquintLeft=0.1, cheekSquintRight=0.1)
        values = scanner._face_values(v, (0, 10 if i >= 90 else 0, 0))
        samples.append(scanner._Sample(i / 30, values))
    events = scanner._face_events(samples, [(1, 6)], 1 / 30)
    smile, = events["smile_asymmetry"]
    recoil, = events["gaze_head_recoil"]
    assert smile.start == 65 / 30 and recoil.start == 3


def test_blink_burst_requires_observed_suppression_and_rebound():
    def blink_events(blinks, skipped):
        rows = [scanner._Sample(i / 30, {"blink": float(any(j <= i < j + 3 for j in blinks))})
                for i in range(300) if i not in skipped]
        return scanner._face_events(rows, [(3, 8)], 1 / 30)["blink_suppression_rebound"]

    assert blink_events([15, 45, 246], []) == []
    assert blink_events([15, 45, 120, 160, 180, 246, 258], []) == []
    assert blink_events([15, 45, 246, 258], range(120, 180)) is None


def test_flat_speaker_and_no_outside_sample_are_distinct():
    curve = {"rms": [0.12] * 450, "f0_hz": [290] * 450}
    full = scanner.scan_behavioral_tells(prosody_100hz=curve)
    short = scanner.scan_behavioral_tells(stimulus_windows=[(0, 5)], prosody_100hz=curve)
    assert full[-2].status == "normal"
    assert short[-2].status == "unavailable"


def test_mid_answer_pause_and_rapid_pitch_changes_are_measured():
    curve = {"rms": [0.1] * 900, "f0_hz": [145] * 900}
    for values in curve.values():
        values[300:360] = [0] * 60
    curve["f0_hz"][450:462] = [150, 135] * 6
    pitch, pause = scanner.scan_behavioral_tells(stimulus_windows=[(1, 6)], prosody_100hz=curve)[-2:]
    assert pitch.in_five_sec_window and 4.5 <= pitch.start_s <= 4.51
    assert pause.in_five_sec_window and (pause.start_s, pause.end_s) == (3, 3.6)


def test_questioner_and_interruptions_are_neither_baseline_nor_answer():
    # A steady respondent at 195 Hz should not be compared with the questioner's 125 Hz.
    prediction = {"qa_turns": [
        dict(speaker_role="questioner", turn_type="probe", start_s=0, end_s=10),
        dict(speaker_role="respondent", start_s=10.8, end_s=18),
        dict(speaker_role="questioner", turn_type="other", start_s=12, end_s=13),
    ]}
    assert stimulus_windows_from_prediction(prediction) == [(10, 15)]
    curve = {"rms": [0.1] * 1800, "f0_hz": [125] * 1000 + [195] * 800}
    for values in curve.values():
        values[1000:1080] = [0] * 80
    curve["f0_hz"][1200:1300] = [310] * 100
    items = scanner.scan_microexpressions(prediction=prediction, prosody_100hz=curve)
    assert items[5].status == "normal"
    assert items[6].status == "detected" and items[6].start_s == 10
    curve["rms"][1000:1080] = [0.1] * 80
    curve["f0_hz"][1000:1080] = [350] * 80
    assert scanner.scan_microexpressions(prediction=prediction, prosody_100hz=curve)[5].status == "normal"
    prediction["qa_turns"][1]["end_s"] = 14
    assert scanner.scan_microexpressions(prediction=prediction, prosody_100hz=curve)[5].status == "unavailable"


def test_separate_witnesses_do_not_supply_each_others_baselines():
    # One short reply at 220 Hz, followed by a different witness at 110 Hz.
    curve = {"rms": [0.1] * 1400, "f0_hz": [220] * 500 + [110] * 900}
    turns = [dict(speaker_role="respondent", start_s=0, end_s=5),
             dict(speaker_role="respondent", start_s=5, end_s=14)]
    pitch = scanner.scan_behavioral_tells(stimulus_windows=[(0, 5)], prosody_100hz=curve, qa_turns=turns)[5]
    assert pitch.status != "detected"
    # A genuine within-answer change survives isolation.
    curve["f0_hz"][700:720] = [180] * 20
    pitch = scanner.scan_behavioral_tells(stimulus_windows=[(6, 11)], prosody_100hz=curve, qa_turns=turns)[5]
    assert pitch.status == "detected" and pitch.start_s == 7 and pitch.in_five_sec_window


def _wording():
    codes = ("non_answer_statement", "exclusion_qualifier", "convincing_pledge", "selective_memory",
             "pronoun_tense_distancing", "self_contradiction", "verifiable_detail_collapse")
    return {
        "stimulus_events": [dict(stimulus_t0_s=1, turn_type="probe")],
        "cues": [dict(channel="verbal", indicator_code=code, verified=True, start_s=1 + i / 2,
                      end_s=1.2 + i / 2, direction="deceptive_signal", strength=0.9)
                 for i, code in enumerate(codes)],
    }


def test_all_seven_wording_checks_are_distinct_and_timed():
    pred = _wording()
    rows = scanner.scan_microexpressions(prediction=pred)
    assert len(rows) == 14 and {row.status for row in rows[:7]} == {"unavailable"}
    assert tuple(row.tell_id for row in rows[7:]) == WORDING_TELL_IDS
    for row, cue in zip(rows[7:], pred["cues"], strict=True):
        assert row.family == "wording" and row.status == "detected" and row.in_five_sec_window
        assert row.start_s == cue["start_s"] and row.end_s == cue["end_s"]
        assert row.intensity == 0.9 and row.benign_alternative and row.plain_detail
    pred["cues"][0].update(verified=False)
    pred["cues"][1].update(direction="truthful_signal")
    pred["cues"][2].update(start_s=6, end_s=6.01)
    pred["cues"][3].update(start_s=6.001, end_s=7)
    pred["cues"][4].update(turn_type="control")
    pred["cues"][5].update(start_s=-1)
    rows = scanner.scan_microexpressions(prediction=pred)[7:]
    assert [r.status == "detected" for r in rows] == [False, False, True, True, False, False, True]
    assert [r.in_five_sec_window for r in rows] == [False, False, True, False, False, False, True]


def test_untimed_wording_audits_never_get_a_phantom_anchor():
    pred = {
        "directness_audit": {"style": "convincing"},
        "verifiability_audit": {"left_unsaid": ["The year."]},
        "then_vs_now_pairs": [dict(shift_type="direct_reversal", current_timestamp_s=1,
                                   prior_quote="Yes.", current_quote="No.")],
        "receipt_audits": [dict(verdict="dodged", video_start_s=0, video_end_s=0)],
        "timestamps_available": False, "stimulus_events": [{"stimulus_t0_s": 0}],
    }
    hits = [r for r in scanner.scan_microexpressions(prediction=pred) if r.status == "detected"]
    assert {r.tell_id for r in hits} == {
        "non_answer_dodge", "convincing_pledge", "detail_collapse", "self_contradiction",
    }
    assert all(r.start_s is None and r.end_s is None and not r.in_five_sec_window for r in hits)


def _record(key="r1", source="public_record"):
    return ReceiptItem(receipt_id=key, source_type=source, title="Minutes", citation=f"Vote, page {key}",
                       excerpt="The vote took place in June.")


def _audit(verdict, key="r1"):
    return ClaimReceiptAudit(
        claim_text="We voted in May.", video_start_s=1, video_end_s=4,
        verdict=verdict, explanation="Check the month.", receipt_id=key,
    )


def _strong_tells():
    return [replace(t, status="detected", start_s=2, end_s=2.2, in_five_sec_window=True, intensity=1.0)
            for t in scanner.scan_microexpressions()]


def test_verified_conflict_and_timed_tells_reach_very_high():
    audits = [_audit("contradicts"), _audit("contradicts", "r2"), _audit("contradicts")]
    result = compute_deception_confidence(audits, _strong_tells(), known_receipts=[_record(), _record("r2")])
    assert 85 <= result["score_pct"] <= 99 and result["band"] == "Very High"
    assert "2 cited records" in result["plain_why"] and "14 changes" in result["plain_why"]
    assert result["plain_headline"].endswith("Conflicts with the record")
    assert not result["capped_by_missing_record"]
    assert [c["label"] for c in result["channels"]] == ["Public record", "Wording", "Face", "Voice"]
    assert all(c["score_pct"] == 100 and c["summary"] for c in result["channels"])
    assert result["tells_summary"]["in_window_count"] == 14
    assert result["tells_summary"]["total_scanned"] == 14
    assert result["tells_summary"]["normal_count"] == 0
    json.dumps(result, allow_nan=False)


def test_missing_and_matching_record_caps_across_channel_strengths():
    rows = _strong_tells()
    for face, voice, wording in product((0, 0.25, 0.5, 0.75, 1), repeat=3):
        strengths = {"face": face, "voice": voice, "wording": wording}
        tells = [replace(t, intensity=strengths[t.family]) for t in rows if strengths[t.family]]
        uncited = compute_deception_confidence([], tells)
        assert 0 <= uncited["score_pct"] <= 62 and uncited["capped_by_missing_record"] == bool(tells)
        assert uncited["band"] in ("Very Low", "Low", "Moderate")
        match = compute_deception_confidence([_audit("matches")], tells, known_receipts=[_record()])
        assert 0 <= match["score_pct"] <= 28 and match["band"] in ("Very Low", "Low")
        assert match["channels"][0]["status"] == "matches"
    assert compute_deception_confidence([], rows)["score_pct"] == 62


@pytest.mark.parametrize("verdict", ["contradicts", "qualified_or_omitted", "dodged"])
def test_unverified_ambiguous_and_pasted_records_cannot_lift_the_cap(verdict):
    row = _audit(verdict).model_copy(update={"citation_verified": True, "receipt_citation": "Invented"})
    tells = _strong_tells()
    for known in ([], [_record("wrong")], [_record(), _record(source="court_record")],
                  [_record(source="user_text")]):
        score = compute_deception_confidence([row], tells, known_receipts=known)
        assert score["score_pct"] <= 62 and score["capped_by_missing_record"]
    verified = compute_deception_confidence([row], tells, known_receipts=[_record()])
    assert verified["score_pct"] > 62 and not verified["capped_by_missing_record"]
    uncited = compute_deception_confidence([_audit(verdict)], tells)
    assert uncited["score_pct"] <= 62 and uncited["capped_by_missing_record"]


def test_outside_window_stress_cannot_affect_the_score():
    rows = _strong_tells()[:7]
    assert compute_deception_confidence([], rows)["score_pct"] > 0
    for window in ([], [(2.001, 7)], [(0, 1)]):
        score = compute_deception_confidence([], rows, stimulus_windows=window)
        assert score["score_pct"] == score["tells_summary"]["in_window_count"] == 0
        assert score["tells_summary"]["detected_count"] == 7 and score["capped_by_missing_record"]
    score = compute_deception_confidence([], rows * 3, stimulus_windows=[(1, 6)])
    assert score["tells_summary"]["detected_count"] == 7
    assert score["score_pct"] == compute_deception_confidence([], rows)["score_pct"]
    malformed = [replace(t, intensity=float("nan"), start_s=float("inf")) for t in rows]
    score = compute_deception_confidence([], malformed)
    assert score["score_pct"] == 0
    json.dumps(score, allow_nan=False)


def test_directness_is_case_insensitive_and_rejected_audits_are_ignored():
    def score(**audit):
        return compute_deception_confidence(directness_audit=audit)["channels"][1]["score_pct"]
    assert score(style="Convincing", verified=False) == 0
    assert score(style="Convincing") == score(style="convincing") > score(style="Conveying")


def test_case_and_card_share_only_checked_evidence_across_speaker_labels():
    pred = dict(_wording(), receipt_audits=[_audit("matches").model_dump(),
                _audit("contradicts", "r2").model_dump() | {"claim_text": "In April."}])
    clip = dict(known_receipts=[_record(), _record("r2")], duration_seconds=9)
    reads = [translate_prediction_to_consumer_read(dict(clip, speaker=label), pred)
             for label in ("Democratic witness", "Republican witness")]
    assert reads[0]["deception_confidence"] == reads[1]["deception_confidence"]
    read = reads[0]
    card = read["receipt_card"]
    assert card["quote_on_tape"] == "In April." and card["verdict_stamp"] == "CONFLICTS WITH RECORD"
    assert read["deception_confidence"] == card["deception_confidence"]
    assert read["tells_scan"] == read["deception_confidence"]["tells_summary"]["items"]
    assert len(read["tells_scan"]) == 14
    assert read["deception_confidence"]["score_pct"] >= 85
    blank = translate_prediction_to_consumer_read({}, {})
    assert blank["deception_confidence"]["tells_summary"]["unavailable_count"] == 14
    assert blank["deception_confidence"]["score_pct"] == 0
    rebuilt = build_receipt_card({}, {"known_receipts": [], "receipt_audits": pred["receipt_audits"]}, read)
    assert rebuilt.deception_confidence["score_pct"] <= 62


def test_consumer_projects_real_crops_without_file_paths(tmp_path, monkeypatch):
    from veritas.features import visual_kinematics
    from urllib.parse import parse_qs, urlsplit
    from PIL import Image

    model = _Landmarker()
    monkeypatch.setattr(visual_kinematics, "_get_landmarker", lambda path: model)
    clip = dict(video_path=str(_make_clip(tmp_path / "clip.mp4")), clip_id="local", duration_seconds=10)
    prediction = dict(stimulus_events=[dict(stimulus_t0_s=3)])
    read = translate_prediction_to_consumer_read(clip, prediction, artifacts_dir=tmp_path)
    assert model.count == 300 and str(tmp_path) not in str(read)
    urls = [t["crop_path"] for t in read["tells_scan"] if t["family"] == "face"]
    assert len(urls) == 5
    for url in urls:
        assert url.startswith("/api/artifact?path=")
        name, = parse_qs(urlsplit(url).query)["path"]
        if name.startswith("~"):
            name = bytes.fromhex(name[1:]).decode()
        crop = (tmp_path / name).resolve()
        assert crop.is_relative_to(tmp_path)
        with Image.open(crop) as image:
            assert image.format == "JPEG" and image.width == 384


def test_badge_is_rendered_next_to_verdict_and_old_cards_remain_readable(monkeypatch):
    from PIL import ImageDraw
    from veritas.receipts import ReceiptCard, render_receipt_card_png

    card = build_receipt_card({}, {"known_receipts": [_record()], "receipt_audits": [_audit("matches")]}, {})
    original = ImageDraw.ImageDraw.text
    positions = {}

    def draw_text(self, xy, text, *args, **kwargs):
        positions[text] = xy
        return original(self, xy, text, *args, **kwargs)

    monkeypatch.setattr(ImageDraw.ImageDraw, "text", draw_text)
    render_receipt_card_png(card)
    badge = positions[f"{card.deception_confidence['score_pct']}% CONFIDENCE"]
    assert 500 < badge[0] < positions["MATCHES RECORD"][0] and badge[1] < 75
    positions.clear()
    legacy = ReceiptCard.model_validate(card.model_dump(exclude={"deception_confidence"}))
    render_receipt_card_png(legacy)
    assert not any("CONFIDENCE" in text for text in positions)


def test_public_copy_rejects_model_terms_but_allows_confidence():
    assert _plain("The expression changed.") and _plain("Confidence score")
    for word in ("AUROC", "ECE", "Platt", "FACS", "DeLong", "Brier", "OOF", "SUE", "TBA", "Veritas",
                 "blendshape", "z-score", "AU12", "FiveTell", "CalmTell", "deception", *WORDING_TELL_IDS):
        assert not _plain(word)


def test_cloud_review_without_native_modules_or_timestamps(tmp_path):
    root = Path(__file__).resolve().parents[1]
    output = tmp_path / "bundle"
    subprocess.run([sys.executable, "-B", str(root / "scripts/build_vercel_bundle.py"),
                    "--source-root", str(tmp_path), "--output-dir", str(output)], check=True, timeout=60)
    subprocess.run([sys.executable, "-IB", "-c", """
import sys
sys.path.insert(0, ".")
from api.index import Review, reading, ReceiptItem
from veritas_receipts.edgar import DEFAULT_USER_AGENT
assert DEFAULT_USER_AGENT == "Glass House (postmaster@glass-house.app)"
record = ReceiptItem(receipt_id="r", source_type="sec_edgar", title="Earnings", citation="Report", excerpt="Q1")
review = Review(audits=[dict(claim_text="Next quarter.", verdict="dodged", receipt_id="r",
    explanation="The reply covered next quarter.", benign_reading="")], follow_up_question="What about Q1?")
read = reading(review, [record], "upload_1", "Witness")
assert read["deception_confidence"] == read["receipt_card"]["deception_confidence"]
assert read["receipt_card"]["quote_timestamp_label"] == "Time unavailable"
assert len(read["tells_scan"]) == 14 and any(t["status"] == "detected" for t in read["tells_scan"])
assert all(t["start_s"] is None and not t["in_five_sec_window"] for t in read["tells_scan"])
assert all(t["status"] == "unavailable" for t in read["tells_scan"] if t["family"] != "wording")
assert not {"veritas", "cv2", "mediapipe", "av", "numpy", "scipy"}.intersection(sys.modules)
"""], cwd=output, check=True, timeout=30)
