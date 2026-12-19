"""Normalize reviewed wording observations without guessing from a transcript or a score."""

from sys import float_info

from .microexpression_scan import TellScanResult


# Public explanations are fixed copy. Never echo raw model notes or benchmark labels.
_WORDING = {
    "non_answer_dodge": (
        "Indirect answer", "The reply leaves the question open or moves to another point.",
        "The speaker may have understood the question differently.",
    ),
    "exclusion_qualifier": (
        "A narrower answer", "The speaker limits which cases the answer covers.",
        "A precise answer may need an exception.",
    ),
    "convincing_pledge": (
        "Reassurance first", "The speaker puts reassurance or persuasion before the main point.",
        "They may want to put the listener at ease.",
    ),
    "selective_memory": (
        "Uneven recall", "The speaker recalls some details but has trouble with others.",
        "Some details are easier to remember than others.",
    ),
    "pronoun_distancing": (
        "Shift in pronouns or tense", "The speaker changes how they refer to their role or when things happened.",
        "They may be describing a group decision or a change over time.",
    ),
    "self_contradiction": (
        "Conflicting statements", "Two statements from the speaker differ on the same point.",
        "New information may have changed their answer.",
    ),
    "detail_collapse": (
        "A detail left open", "The answer leaves out or limits a detail that could be checked.",
        "They may need to look up that detail.",
    ),
}
WORDING_TELL_IDS = tuple(_WORDING)

# Exact codes from the structured examiner and the older published reports.
_CODES = {key: key for key in _WORDING}
_CODES.update(dict.fromkeys((
    "non_answer_statement", "attack_or_deflection",
    "nonanswer", "nonanswer_pivot", "repeated_nonanswer", "question_substitution", "explicit_refusal",
    "repeated_deflection", "authority_redirection", "process_substitution", "repeated_pivot", "pivot",
    "metric_substitution", "moral_deflection", "process_deflection", "redirection", "refusal",
    "stalling_or_repeat",
), "non_answer_dodge"))
_CODES.update({
    "scope_narrowing": "exclusion_qualifier", "scope_restriction": "exclusion_qualifier",
    "pronoun_tense_distancing": "pronoun_distancing", "verifiable_detail_collapse": "detail_collapse",
    "missing_or_weak_denial": "detail_collapse",
    "direct_reversal": "self_contradiction",
})


def _row(row) -> dict:
    if hasattr(row, "model_dump"):
        row = row.model_dump()
    return row if isinstance(row, dict) and row.get("verified") is not False else {}


def _rows(values):
    for row in values or ():
        if data := _row(row):
            yield data


def _nonnegative(value) -> bool:
    return type(value) in (int, float) and 0 <= value <= float_info.max


def _anchor(row):
    return row.get("stimulus_t0_s", row.get("stimulus_t0", row.get("t0_s", row.get("t0"))))


def _event_anchors(prediction):
    probes, controls = set(), set()
    for key in ("stimulus_events", "qa_turns"):
        for row in _rows(prediction.get(key)):
            anchor = _anchor(row)
            if anchor is None and row.get("speaker_role") == "questioner" and row.get("turn_type") in ("probe", "control", "routine"):
                anchor = row.get("end_s")
            if not _nonnegative(anchor):
                continue
            if row.get("turn_type", "probe") == "probe":
                probes.add(anchor)
            elif row.get("turn_type") in ("control", "routine"):
                controls.add(anchor)
    return probes, controls


def stimulus_windows_from_prediction(prediction: dict) -> list[tuple[float, float]]:
    """Use recorded probe times only. A cue's own onset is never a substitute for a question."""
    if prediction.get("timestamps_available") is False:
        return []
    starts, controls = _event_anchors(prediction)
    if not starts:
        # Older reports often contain only cluster or cue anchors.
        for key in ("tba_clusters", "cues"):
            starts.update(_anchor(row) for row in _rows(prediction.get(key))
                          if row.get("turn_type", "probe") == "probe" and _nonnegative(_anchor(row)))
    return [(float(t), t + 5.0) for t in sorted(starts - controls)]


def scan_wording_tells(
    prediction: dict, stimulus_windows: list[tuple[float, float]] | None = None,
) -> list[TellScanResult]:
    """Keep one observation per family, favoring a timed onset over a stronger untimed reading."""
    windows = stimulus_windows_from_prediction(prediction) if stimulus_windows is None else stimulus_windows
    timed = prediction.get("timestamps_available") is not False
    _, controls = _event_anchors(prediction)
    turns = controls.union(t0 for t0, _ in windows)
    reviewed = set()
    found = {}

    def record(key, row, start=None, end=None):
        # A review without measured strength gets the midpoint, never full weight.
        strength = row.get("strength", 0.5)
        if not _nonnegative(strength) or strength == 0:
            return
        if not timed:
            start = end = None
        if start is not None and not _nonnegative(start):
            return
        if end is not None and (start is None or not _nonnegative(end) or end < start):
            return
        if end is None:
            end = start
        anchor = _anchor(row)
        if anchor is not None and (not _nonnegative(anchor) or anchor in controls):
            return
        if anchor is None and start is not None and controls:
            # A routine follow-up can interrupt an earlier five-second window.
            latest = max((t for t in turns if t <= start), default=None)
            if latest in controls:
                return
        inside = start is not None and any(
            (anchor is None or anchor == t0) and t0 <= start <= min(t1, t0 + 5.0) for t0, t1 in windows
        )
        intensity = min(1.0, float(strength))
        if key in found and (inside, intensity) <= (found[key].in_five_sec_window, found[key].intensity):
            return
        label, detail, alternative = _WORDING[key]
        found[key] = TellScanResult(
            tell_id=key, family="wording", plain_label=label, status="detected", in_five_sec_window=inside,
            start_s=start, end_s=end, intensity=intensity, plain_detail=detail,
            benign_alternative=alternative, crop_path=None,
        )

    for cue in _rows(prediction.get("cues")):
        if cue.get("channel", "verbal") not in ("verbal", "language", "wording"):
            continue
        if cue.get("turn_type") in ("routine", "control"):
            continue
        code = cue.get("indicator_code") or cue.get("cue_type")
        if not isinstance(code, str) or not code.strip():
            continue
        reviewed.update(WORDING_TELL_IDS)
        key = _CODES.get(code.strip().casefold().replace("-", "_").replace(" ", "_"))
        if key and cue.get("direction") in (None, "deceptive_signal", "deception", "deceptive"):
            record(key, cue, cue.get("start_s", cue.get("start_sec")), cue.get("end_s", cue.get("end_sec")))

    direct = _row(prediction.get("directness_audit"))
    style = str(direct.get("style") or "").strip().casefold()
    if style in ("conveying", "mixed", "convincing"):
        reviewed.add("convincing_pledge")
        if style == "convincing":
            record("convincing_pledge", direct)

    details = _row(prediction.get("verifiability_audit"))
    omitted = details.get("left_unsaid")
    if isinstance(omitted, list):
        reviewed.add("detail_collapse")
        if any(isinstance(s, str) and s.strip() for s in omitted):
            record("detail_collapse", details)

    for pair in _rows(prediction.get("then_vs_now_pairs")):
        if pair.get("prior_quote") and pair.get("current_quote"):
            reviewed.add("self_contradiction")
            if pair.get("shift_type") == "direct_reversal" and pair["prior_quote"] != pair["current_quote"]:
                record("self_contradiction", pair, pair.get("current_timestamp_s"))

    # A disagreement with an outside record is not a contradiction between the speaker's own words.
    audits = prediction.get("receipt_audits")
    if audits is None:
        audits = prediction.get("claim_receipt_audits") or (prediction.get("extra") or {}).get("receipt_audits")
    for audit in _rows(audits):
        if audit.get("verdict") == "dodged":
            record("non_answer_dodge", audit, audit.get("video_start_s"), audit.get("video_end_s"))
        elif audit.get("verdict") == "qualified_or_omitted" and audit.get("citation_verified") is True:
            record("detail_collapse", audit, audit.get("video_start_s"), audit.get("video_end_s"))

    for key, (label, _, alternative) in _WORDING.items():
        if key not in found:
            found[key] = TellScanResult(
                tell_id=key, family="wording", plain_label=label, status="normal" if key in reviewed else "unavailable",
                in_five_sec_window=False, start_s=None, end_s=None, intensity=0.0,
                plain_detail=("This pattern did not stand out in the wording reviewed." if key in reviewed
                              else "There is too little information to check this pattern."),
                benign_alternative=alternative, crop_path=None,
            )
    return [found[key] for key in WORDING_TELL_IDS]
