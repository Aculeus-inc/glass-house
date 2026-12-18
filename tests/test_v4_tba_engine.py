"""Deterministic checks for the v4 examination and the FiveTell public projection."""

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from test_calmtell_public import BANNED, _plain
from test_live_upload_api import _video
from veritas.config import MANIFESTS_DIR, REPORTS_DIR
from veritas.contenders.c6_veritas_v4_tba import (
    CONTENDER_ID, ExaminerOutput, ReviewOutput, TBA_INDICATOR_TAXONOMY,
    enforce_five_second_cluster_rule, reviewed_score, v4_elicitation_review_schema, v4_tba_examiner_output_schema,
)
from veritas.schemas import ContenderPrediction
from veritas.workbench.consumer import (
    _INTERNAL, build_curated_samples, translate_prediction_to_consumer_read,
)

PROBE = {"stimulus_t0_s": 10, "turn_type": "probe", "trigger_summary": "What happened?"}
WORDS = {"indicator_code": "non_answer_statement", "channel": "verbal", "start_s": 10.5}
SHIFT = {"indicator_code": "anchor_point_shift", "channel": "visual", "start_s": 14.9}


@pytest.mark.parametrize("start,expected", [(9, False), (9.99999, False), (10, True), (14.9, True),
                                              (15, True), (15.00001, False), (16.2, False)])
def test_inclusive_window_recomputes_delay(start, expected):
    cue = dict(SHIFT, start_s=start, onset_delay_s=1)
    clusters = enforce_five_second_cluster_rule([PROBE], [WORDS, cue])
    assert len(clusters) == int(expected)
    if expected:
        cluster, = clusters
        assert cluster["indicator_count"] == 2 and cluster["is_cross_channel"]
        assert cluster["window_end_s"] == 15 and cluster["stimulus_t0_s"] == 10
        assert sorted(i["onset_delay_s"] for i in cluster["indicators"]) == pytest.approx(sorted([.5, start - 10]))
    assert cue["onset_delay_s"] == 1


@pytest.mark.parametrize("other", [
    [], [WORDS], [dict(WORDS, start_s=14, channel="visual")], [dict(SHIFT, verified=False)],
    [dict(SHIFT, indicator_code="unknown")], [dict(SHIFT, start_s=float("nan"))],
    [dict(SHIFT, stimulus_t0_s=11)],
])
def test_isolated_repeated_or_invalid_cues_never_cluster(other):
    assert not enforce_five_second_cluster_rule([PROBE], [WORDS, *other])


def test_adjacent_probes_and_controls_do_not_share_untagged_onsets():
    events = [PROBE, dict(PROBE, stimulus_t0_s=12)]
    assert not enforce_five_second_cluster_rule(events, [WORDS, SHIFT])
    assert not enforce_five_second_cluster_rule([dict(PROBE, turn_type="control")], [WORDS, SHIFT])
    voice = dict(SHIFT, channel="acoustic", indicator_code="onset_latency_spike")
    cluster, = enforce_five_second_cluster_rule(events, [WORDS, dict(voice, stimulus_t0_s=10)])
    assert cluster["is_cross_channel"]
    second = dict(WORDS, indicator_code="convincing_pledge", start_s=11)
    cluster, = enforce_five_second_cluster_rule(events, [WORDS, second])
    assert not cluster["is_cross_channel"]
    assert not enforce_five_second_cluster_rule([PROBE], [WORDS, SHIFT], window_seconds=4)
    assert not enforce_five_second_cluster_rule([PROBE], [
        dict(WORDS, description="They pause."), dict(SHIFT, description="They  PAUSE."),
    ])
    with pytest.raises(ValueError):
        enforce_five_second_cluster_rule([PROBE], [WORDS, SHIFT], window_seconds=6)


@pytest.mark.parametrize("baseline,comparison,domain,score,review,expected", [
    (True, False, "courtroom_testimony", .832178, .51, .832178),
    (False, True, "high_stress", .23, .45, .23),
    (False, False, "interview_statement", .82, .55, .82),
    (False, False, "courtroom_testimony", .82, .69, .69),
    (False, False, "high_stress", .23, .31, .31),
    (False, False, "courtroom_testimony", .82, .48, .82),
    (False, False, "high_stress", .23, .11, .23),
])
def test_only_unpaired_stress_may_attenuate(baseline, comparison, domain, score, review, expected):
    assert reviewed_score(score, review, has_baseline=baseline, direct_comparison=comparison, domain=domain) == expected


def test_strict_schemas_and_taxonomy():
    def check(node):
        if isinstance(node, dict):
            if node.get("type") == "object":
                assert node["additionalProperties"] is False
                assert set(node["required"]) == set(node["properties"])
            for child in node.values():
                check(child)
        elif isinstance(node, list):
            for child in node:
                check(child)

    schema = v4_tba_examiner_output_schema()
    for output, contract in [(ExaminerOutput, schema), (ReviewOutput, v4_elicitation_review_schema())]:
        check(contract)
        assert contract == output.model_json_schema()
        with pytest.raises(ValidationError):
            output.model_validate({"results": []})
    codes = schema["$defs"]["_Cue"]["properties"]["indicator_code"]["enum"]
    assert len(set(codes)) == 14 and [len(group) for group in TBA_INDICATOR_TAXONOMY.values()] == [9, 5]
    assert set(codes) == {code for group in TBA_INDICATOR_TAXONOMY.values() for code in group}


_PROTOCOL_KEYS = {
    "receipt_id", "source_type", "verdict", "arena", "shift_type",
    "speaker_role", "turn_type", "clip_id", "url", "primary_url", "repro_hash",
}


def _check_copy(value):
    if isinstance(value, dict):
        for key, item in value.items():
            if key == "verdict_key":
                # Stable protocol values contain underscores. Never display these as copy.
                assert item in ("closer_look", "consistent", "too_close")
            elif key in _PROTOCOL_KEYS:
                continue
            else:
                _check_copy(item)
    elif isinstance(value, list):
        for item in value:
            _check_copy(item)
    elif isinstance(value, str):
        assert not _INTERNAL.search(value), value


def _check_read(read):
    _plain(read)
    _check_copy(read)
    direct = read["directness_read"]
    assert direct["style"] in ("Conveying", "Convincing", "Mixed") and direct["headline"] and direct["detail"]
    assert set(read["verifiability_read"]) == {"committed_on_record", "left_unsaid"}
    assert 2 <= len(read["follow_up_questions"]) <= 3
    for q in read["follow_up_questions"]:
        assert set(q) == {"question", "why_it_works", "straight_answer_looks_like", "evasive_answer_looks_like"}
        assert all(q.values())
    for c in read["five_second_clusters"]:
        assert set(c) == {"cluster_id", "stimulus_t0", "window_end", "timestamp_label", "window_label",
                          "trigger_summary", "indicator_count", "indicators", "summary", "benign_alternative", "crop_url"}
        assert c["indicator_count"] == len(c["indicators"]) >= 2
        assert c["stimulus_t0"] < c["window_end"] <= c["stimulus_t0"] + 5


def test_all_published_predictions_load_and_project_plain_copy():
    files = list((REPORTS_DIR / "predictions").glob("*.json"))
    assert files
    for path in files:
        for pred in json.loads(path.read_text(encoding="utf-8")):
            old = ContenderPrediction.model_validate(pred)
            assert old.clip_id == pred["clip_id"]
            _check_read(translate_prediction_to_consumer_read({}, pred))


def test_untrusted_new_fields_and_no_legacy_regrouping():
    jargon = " ".join(BANNED)
    cues = [dict(c, verified=True, description=f"{jargon} {i}") for i, c in enumerate([WORDS, SHIFT])]
    pred = dict(contender_id=CONTENDER_ID, decision="DECEPTIVE", cues=cues, stimulus_events=[PROBE],
                directness_audit=dict(style=jargon, headline=jargon, detail=jargon),
                verifiability_audit=dict(committed_on_record=[jargon], left_unsaid=["A date.", jargon]),
                follow_up_questions=[dict(question=jargon, why_it_works=jargon)])
    read = translate_prediction_to_consumer_read({}, pred)
    assert not read["five_second_clusters"] and read["verdict_label"] == "Worth a closer look"
    pred["tba_clusters"] = enforce_five_second_cluster_rule([PROBE], cues)
    pred["tba_clusters"][0].update(trigger_summary=jargon, summary=jargon, benign_alternative=jargon)
    read = translate_prediction_to_consumer_read({}, pred)
    _check_read(read)
    assert read["verdict_label"] == "5-second cluster spotted"
    assert read["verifiability_read"]["left_unsaid"] == ["A date."]
    cues[0]["verified"] = False
    assert not translate_prediction_to_consumer_read({}, pred)["five_second_clusters"]


def test_all_featured_replays_use_real_report_times_and_distinct_questions(tmp_path: Path):
    ids = {"bol_ep01_s00_lie", "pc26_adapt_ben_q1_truth", "pc26_adapt_wilson_s1_truth", "pc26_lion2_keira_q5_truth"}
    clips, predictions = {}, {}
    for path in MANIFESTS_DIR.glob("*.json"):
        for clip in json.loads(path.read_text(encoding="utf-8")):
            if clip["clip_id"] in ids:
                media = tmp_path / (clip["clip_id"] + ".mp4")
                media.write_bytes(_video())
                clips[clip["clip_id"]] = dict(clip, video_path=str(media))
    for path in sorted((REPORTS_DIR / "predictions").glob("c4*.json")):
        for pred in json.loads(path.read_text(encoding="utf-8")):
            if pred["clip_id"] in ids:
                predictions.setdefault(pred["clip_id"], pred)
    samples = build_curated_samples(clips, predictions, tmp_path)
    assert len(samples) == 4
    _plain(samples)
    _check_copy(samples)
    questions = set()
    for sample in samples:
        read = sample["consumer_read"]
        _check_read(read)
        questions.update(q["question"] for q in read["follow_up_questions"])
        assert read["five_second_clusters"]
        assert all(c["window_end"] <= sample["duration_seconds"] for c in read["five_second_clusters"])
    assert len(questions) == 8
    for cid, pred in predictions.items():
        times = {c["start_s"] for c in pred["cues"] if c["verified"]}
        read = translate_prediction_to_consumer_read(clips[cid], pred)
        assert all(c["stimulus_t0"] in times for c in read["five_second_clusters"])
        if cid == "pc26_adapt_ben_q1_truth":
            # Without the independent expression report, the three observations
            # in the main report are too far apart to qualify.
            unpaired = translate_prediction_to_consumer_read(clips[cid], pred, reports_dir=tmp_path)
            assert not unpaired["five_second_clusters"]
            replay, = read["five_second_clusters"]
            assert replay["stimulus_t0"] == 7.4 and replay["indicator_count"] == 2
        for cue in pred["cues"]:
            cue["verified"] = False
        assert not translate_prediction_to_consumer_read(clips[cid], pred)["five_second_clusters"]
