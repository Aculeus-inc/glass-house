"""Plain-language views of scored clips. Never publish the raw research record here."""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import deque
from pathlib import Path
from urllib.parse import quote

from veritas.config import ARTIFACTS_DIR, REPORTS_DIR
from veritas.contenders.c6_veritas_v4_tba import CONTENDER_ID
from veritas.contenders.c7_veritas_v5_sue import CONTENDER_ID as SUE_ID
from veritas.features.microexpression_scan import BEHAVIORAL_TELL_IDS, TellScanResult, scan_behavioral_tells
from veritas.features.wording_scan import WORDING_TELL_IDS, scan_wording_tells, stimulus_windows_from_prediction
from veritas.receipts import (
    ClaimReceiptAudit, QaTurn, ReceiptItem, ThenVsNowPair, build_receipt_card,
    enforce_steel_man_invariant, verify_receipt_citations,
)
from veritas.receipts.evidence import portable_evidence

# The public protocol contains 14 fixed identifiers. Ordinary copy still
# rejects every underscore, including when a model repeats an identifier.
_TELL_IDS = "|".join(map(re.escape, BEHAVIORAL_TELL_IDS + WORDING_TELL_IDS))
_INTERNAL = re.compile(
    rf"\A(?!(?:{_TELL_IDS})\Z)[^_]*_|"
    r"\b(?:auroc|ece|platt|facs|delong|brier|oof|sue)\b|tier[ _][abc]|contender|conformal|promax|telemetry|"
    r"au\d+|c4_veritas_v2|abstain|deceptive|truthful|fivetell|calmtell|[<>]|"
    r"\b(?:tba|veritas|stimulus|multimodal|autonomic|elicitation|verifiability|latency|grooming)\b|"
    r"\b(?:hz|rms|f0|sd|fps|ms|z-score|logit|calibrat\w*|kinematic\w*|prosod\w*|"
    r"cross.modal|within.subject|baseline|jitter|blendshape\w*|arousal|cognitive load|"
    r"duchenne|deception|veracity|signal|leakage|prosecution|adjudicat\w*|deltas?|"
    r"attribution|diagnostic|confound\w*|intonation contour|microexpression\w*|"
    r"physiological|autobiographical|asymmetr\w*|hedging|affect|warrant scrutiny)\b", re.I,
)
_VERDICTS = {
    "DECEPTIVE": ("closer_look", "Worth a closer look"),
    "TRUTHFUL": ("consistent", "Direct & consistent"),
    "ABSTAIN": ("too_close", "Too close to call"),
}
_RECORD_LABELS = {
    "contradicts": "Conflicts with record", "matches": "Matches record", "dodged": "Dodged the question",
    "qualified_or_omitted": "Qualified or omitted", "unverifiable": "Needs a receipt",
}
_SHOWCASE = {
    "hist_clapper_2013_nsa": ("congressional_hearing", "James Clapper"),
    "hist_tobacco_1994_nicotine": ("congressional_hearing", "Tobacco company executives"),
    "hist_holmes_2015_theranos": ("ceo_qa", "Elizabeth Holmes"),
    "hist_sbf_2022_ftx": ("ceo_qa", "Sam Bankman-Fried"),
    "hist_boeing_2019_737max": ("congressional_hearing", "Dennis Muilenburg"),
    "hist_buffett_2010_fcic": ("congressional_hearing", "Warren Buffett"),
}
CASE_SLUGS = {
    "hist_clapper_2013_nsa": "james-clapper",
    "hist_tobacco_1994_nicotine": "tobacco-executives",
    "hist_holmes_2015_theranos": "elizabeth-holmes",
    "hist_sbf_2022_ftx": "sam-bankman-fried",
    "hist_boeing_2019_737max": "dennis-muilenburg",
    "hist_buffett_2010_fcic": "warren-buffett",
}
_CHANNELS = {"visual": "Expression", "facial": "Expression", "acoustic": "Voice",
             "audio": "Voice", "verbal": "Wording", "language": "Wording",
             "expression": "Expression", "voice": "Voice", "wording": "Wording"}
_FEATURED = {
    "bol_ep01_s00_lie": ("What’s in the box?", "Compare the first guess with what the camera shows."),
    "pc26_adapt_ben_q1_truth": ("The price of a bike race", "Listen for the pause before he names the entry fee."),
    "pc26_adapt_wilson_s1_truth": ("A love of coffee", "How much can a few seconds tell us?"),
    "pc26_lion2_keira_q5_truth": ("Which school was it?", "Follow the story as two friends try to remember a name."),
}
_GUIDES = {
    "Expression": ("Watch their expression", "Notice how their face moves as they speak.",
                   "Speaking or turning toward the camera can change the shape of a smile."),
    "Voice": ("Listen to their voice", "Listen for a change in the way they sound.",
              "Taking a breath or feeling nervous can change how someone sounds."),
    "Wording": ("Listen to the words", "Listen to how they put their answer together.",
                "Someone may choose their words carefully to get a detail right."),
    "Timing": ("Follow the timing", "Notice how the words and pauses fit together.",
               "A pause can give someone time to remember a detail."),
}


def _question(question, why, straight, evasive):
    return {"question": question, "why_it_works": why, "straight_answer_looks_like": straight,
            "evasive_answer_looks_like": evasive}


_SAMPLE_READS = {
    "bol_ep01_s00_lie": (
        "Mixed", "A quick answer, then a restart",
        "She names a toaster oven, laughs and starts to describe the box again.",
        ["She says the box holds a toaster oven."], ["Which part of the object looked like an oven."],
        [
            _question("What did you see first when you opened the box?", "It pins the first guess to a visible detail.",
                      "Names a shape or color we can see.", "Repeats the name without describing the object."),
            _question("What did you mean by ‘toaster oven’?", "It leaves room for a joke or a first impression.",
                      "Explains the comparison or the joke.", "Changes the subject to the other player’s guess."),
        ],
    ),
    "pc26_adapt_ben_q1_truth": (
        "Conveying", "He gives a place and a price",
        "He names Kansas and gives a rough fee before naming the race.",
        ["He names Unbound in Kansas and puts the fee at about $400."], ["The race year and what the fee included."],
        [
            _question("Which year and distance did you enter?", "Entry fees can vary by year and route.",
                      "Names a year and route, or narrows it down.", "Describes the race without saying which one."),
            _question("What did the $400 cover?", "It separates the entry fee from the whole trip.",
                      "Explains which costs went into the estimate.", "Repeats the total without saying what it covered."),
        ],
    ),
    "pc26_adapt_wilson_s1_truth": (
        "Conveying", "He states a preference right away",
        "He says he loves coffee in one short phrase.",
        ["He says he has a passion for coffee."], ["An example from his daily routine."],
        [
            _question("How did you have your last coffee?", "It turns a broad preference into a specific example.",
                      "Describes a drink and where he had it.", "Repeats how much he likes coffee."),
            _question("What would you order somewhere new?", "It gives him room to explain a choice in his own words.",
                      "Names a drink and says why.", "Talks about coffee in general without picking a drink."),
        ],
    ),
    "pc26_lion2_keira_q5_truth": (
        "Mixed", "She revises the timing",
        "She moves the story back to primary school and later names Charlotte.",
        ["She places the story in primary school and names Charlotte."], ["Which school year she has in mind."],
        [
            _question("Which school year were you in when this started?", "It gives the revised timing a clear anchor.",
                      "Names a year or a class she remembers.", "Says she was younger without narrowing it down."),
            _question("What do you remember doing with Charlotte then?", "A shared event can help place the friendship.",
                      "Recalls something they did together.", "Only repeats that the first name was wrong."),
        ],
    ),
}

_CHANNEL_QUESTIONS = {
    "Voice": _question("Which part took a moment to remember?", "It gives a pause some context.",
                       "Names the detail or explains the pause.", "Moves on without saying what was unclear."),
    "Expression": _question("What was happening around you at that point?", "Something off camera may explain a reaction.",
                            "Describes the setting or says nothing changed.", "Talks around what was happening."),
    "Wording": _question("Could you put the main point in your own words?", "It makes room for a clearer answer.",
                         "Answers the point in a sentence.", "Shifts to why someone should believe them."),
    "Timing": _question("What happened just before that?", "It places the moment in order.",
                        "Gives the previous step or explains a gap.", "Repeats the ending without the lead-up."),
}
_CHECK = _question("What could help us check that detail?", "It leaves room for a record or another person’s account.",
                   "Suggests a way to check or explains why there isn’t one.", "Offers reassurance without an example.")


def _questions(supplied, fallback):
    questions = {}
    for item in supplied or []:
        if isinstance(item, dict):
            cleaned = {key: _plain(item.get(key)) for key in _CHECK}
            if all(cleaned.values()):
                questions.setdefault(cleaned["question"], cleaned)
        if len(questions) == 3:
            break
    for item in fallback:
        if len(questions) >= 2:
            break
        questions.setdefault(item["question"], item.copy())
    return list(questions.values())


def _audits(pred, cid, moments):
    direct = pred.get("directness_audit")
    check = pred.get("verifiability_audit")
    fallback = [_CHANNEL_QUESTIONS[moments[0]["channel_label"] if moments else "Timing"], _CHECK]
    if sample := _SAMPLE_READS.get(cid):
        style, headline, detail, committed, omitted, fallback = sample
        direct = direct or dict(style=style, headline=headline, detail=detail)
        check = check or dict(committed_on_record=committed, left_unsaid=omitted)
    direct = direct or {}
    check = check or {}
    style = str(direct.get("style")).strip().capitalize()
    if style not in ("Conveying", "Convincing", "Mixed"):
        style = "Mixed"
    first = dict(style=style, headline=_plain(direct.get("headline")) or {
        "Conveying": "Straight to the point", "Convincing": "Reassurance comes first",
        "Mixed": "The opening is hard to judge",
    }[style], detail=_plain(direct.get("detail")) or "Listen for what they say before giving the main answer.")
    details = {key: _points(check.get(key)) for key in ("committed_on_record", "left_unsaid")}
    return first, details, _questions(pred.get("follow_up_questions"), fallback)


def _stamp(t):
    return f"{int(t) // 60}:{int(t) % 60:02}"


def _replay(cluster, index, start, details, crop, alternative, duration):
    end = min(start + 5, duration) if duration else start + 5
    fallback_trigger = details[0] if details else "Two cues inside five seconds."
    if len(fallback_trigger) > 88:
        fallback_trigger = fallback_trigger[:85].rsplit(" ", 1)[0].rstrip(",;:") + "…"
    return {
        "cluster_id": _plain(cluster.get("cluster_id")) or f"replay-{index}",
        "stimulus_t0": start, "window_end": end, "timestamp_label": _stamp(start),
        "window_label": f"{_stamp(start)}–{_stamp(end)}",
        "trigger_summary": _plain(cluster.get("trigger_summary")) or fallback_trigger,
        "indicator_count": len(details), "indicators": details,
        "summary": _plain(cluster.get("summary")) or " ".join(details[:2]),
        "benign_alternative": _plain(cluster.get("benign_alternative")) or alternative,
        "crop_url": crop,
    }


def _cluster_replays(pred, verified, duration, alternative):
    result = []
    for cluster in pred.get("tba_clusters") or []:
        start = cluster.get("stimulus_t0_s", cluster.get("stimulus_t0"))
        if not isinstance(start, (int, float)) or not math.isfinite(start) or start < 0 or (duration and start >= duration):
            continue
        details, seen, crop = [], set(), None
        for item in cluster.get("indicators") or []:
            cue = item if isinstance(item, dict) else {"description": item}
            src = verified.get(cue.get("cue_index"))
            if "cue_index" in cue and pred.get("cues") and not src:
                continue
            if src:
                cue, moment = src
            onset = cue.get("start_s", start)
            if (cue.get("verified") is False or not isinstance(onset, (int, float))
                    or not start <= onset <= start + 5 or (duration and onset >= duration)):
                continue
            code = cue.get("indicator_code") or cue.get("description")
            if not isinstance(code, str) or not code or code in seen:
                continue
            seen.add(code)
            channel = _CHANNELS.get(cue.get("channel"), "Timing")
            details.append(_plain(cue) or _GUIDES[channel][1])
            if src:
                crop = crop or moment["crop_url"]
        if len(details) >= 2:
            result.append(_replay(cluster, len(result) + 1, start, details, crop, alternative, duration))
    return result


def _paired_expression(pred, moment, reports_dir):
    """Look up an independently measured expression within a published answer interval."""
    if (pred.get("clip_id") not in _FEATURED or pred.get("dataset") != "post_cutoff_2026_bluff"
            or not pred.get("contender_id", "").startswith("c4_veritas_v2")):
        return None
    path = reports_dir / "predictions" / "b1_classical_post_cutoff_150.json"
    if not path.is_file():
        return None
    expressions = {
        "non_duchenne_smile": "The corners of their mouth lift briefly.",
        "brow_inner_up_flash": "Their eyebrows lift briefly.",
        "smile_asymmetry_spike": "One side of their smile lifts more than the other.",
    }
    for row in json.loads(path.read_text(encoding="utf-8")):
        if row.get("clip_id") != pred["clip_id"] or row.get("dataset") != pred["dataset"]:
            continue
        for cue in row.get("cues") or []:
            if (cue.get("verified") is True and cue.get("channel") == "visual"
                    and cue.get("cue_type") in expressions
                    and moment["start_sec"] <= cue["start_s"] <= min(moment["end_sec"], moment["start_sec"] + 5)):
                return expressions[cue["cue_type"]]
    return None


def _legacy_replays(pred, verified, duration, alternative, reports_dir):
    # Older reports have observations but no question clock. Anchor replays at
    # the first verified observation, without assigning v4 codes or scores.
    result = []
    rows = deque(sorted(verified.values(), key=lambda row: row[1]["start_sec"]))
    while rows:
        first, moment = rows.popleft()
        start = moment["start_sec"]
        group = [(first, moment)]
        while rows and rows[0][1]["start_sec"] <= start + 5:
            group.append(rows.popleft())
        unique = {(c.get("channel"), c.get("cue_type") or m["detail"]): m for c, m in group}
        details = [m["detail"] for m in unique.values()]
        if len(details) == 1 and first.get("channel") == "cross_modal":
            if expression := _paired_expression(pred, moment, reports_dir):
                details.append(expression)
        if len(details) >= 2:
            crop = next((m["crop_url"] for _, m in group if m["crop_url"]), None)
            result.append(_replay({}, len(result) + 1, start, details, crop,
                                  _plain(first.get("benign_alternative")) or alternative, duration))
    return result


def _plain(value) -> str:
    if isinstance(value, dict):
        value = value.get("description") or value.get("observation") or value.get("text")
    if not isinstance(value, str):
        return ""
    parts = re.split(
        r"(?<!\bSen)(?<!\bRep)(?<!\bDr)(?<!\bMr)(?<!\bMrs)(?<!\bMs)(?<!\bSt)(?<!\bNo)(?<!\bU\.S)(?<=[.!?])\s+",
        " ".join(value.split()),
    )
    kept: list[str] = []
    total = 0
    for sentence in parts:
        if not sentence or "_" in sentence or _INTERNAL.search(sentence):
            continue
        cleaned = (
            sentence.replace("The speaker", "They") if sentence.startswith("The speaker may ") else sentence
        ).replace("subsequently", "then").replace("redirects his gaze", "looks back")
        if len(cleaned) > 340:
            if kept:
                break
            continue
        if kept and total + 1 + len(cleaned) > 340:
            break
        kept.append(cleaned)
        total += len(cleaned) + (1 if len(kept) > 1 else 0)
        if len(kept) >= 2:
            break
    return " ".join(kept)


def _points(*sources) -> list[str]:
    values = []
    for source in sources:
        for item in source if isinstance(source, list) else [source]:
            point = _plain(item)
            if point and point not in values:
                values.append(point)
    return values


def _crop(cue: dict, root: Path) -> str | None:
    if cue.get("verified") is not True:
        return None
    for name in [cue.get("crop_path"), *(cue.get("frame_artifact_paths") or [])]:
        if not name:
            continue
        path = Path(name)
        if path.parts and path.parts[0] == "artifacts":
            path = Path(*path.parts[1:])
        try:
            resolved = (root / path).resolve()
            relative = resolved.relative_to(root.resolve()).as_posix()
            if resolved.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp"} or not resolved.is_file():
                continue
        except (OSError, RuntimeError, ValueError):
            continue
        # Paths in benchmark reports include model names and answer labels.
        if _INTERNAL.search(relative) or relative.startswith("~"):
            relative = "~" + relative.encode().hex()
        return "/api/artifact?path=" + quote(relative)
    return None


def _historical(clip):
    return bool(clip.get("is_historical_showcase") or clip.get("dataset") == "historical_showcase")


def checked_receipt_audits(rows: list[dict], records: list[ReceiptItem]) -> list[ClaimReceiptAudit]:
    # A precomputed report can include derived citation fields. Resolve them from the records only.
    audits = [ClaimReceiptAudit.model_validate({k: v for k, v in row.items()
                                               if k in ClaimReceiptAudit.model_fields}) for row in rows]
    checked, _ = verify_receipt_citations(audits, records)
    for audit in checked:
        if audit.verdict == "unverifiable" and not audit.citation_verified:
            audit.explanation = "The attached records do not verify this statement."
    return enforce_steel_man_invariant(checked)


def scan_clip_behavior(clip, pred, telemetry, artifacts_dir, *, crop_dir=None):
    """Keep local file paths out of both the public read and the saved measurements."""
    results = scan_behavioral_tells(
        clip.get("video_path"), stimulus_windows_from_prediction(pred),
        prosody_100hz=(telemetry or {}).get("prosody_100hz"), artifact_dir=crop_dir, qa_turns=pred.get("qa_turns"),
    )
    items = []
    for result in results:
        row = result.to_dict()
        if result.crop_path:
            row["crop_path"] = _crop(dict(verified=True, crop_path=result.crop_path), artifacts_dir)
        items.append(row)
    return items


def _record_read(clip, pred, read, behavior):
    """Bind citations to attached records again, including for precomputed reports."""
    cid = clip.get("clip_id") or pred.get("clip_id")
    historical = _historical(clip)
    arena, name = _SHOWCASE.get(cid, (None, None))
    speaker = clip.get("speaker") or clip.get("speaker_name") or name or clip.get("speaker_id")
    if not speaker or speaker == "uploaded_speaker":
        speaker = "Unidentified speaker"
    else:
        speaker = speaker.replace("_", " ")
    records = [ReceiptItem.model_validate(item) for item in
               (clip.get("known_receipts") or pred.get("known_receipts") or [])]
    rows = (pred.get("receipt_audits") or pred.get("claim_receipt_audits")
            or (pred.get("extra") or {}).get("receipt_audits") or [])
    checked = checked_receipt_audits(rows, records)
    cards = []
    for audit in checked:
        audit.explanation = _plain(audit.explanation)
        audit.benign_reading = _plain(audit.benign_reading)
        cards.append(dict(
            claim_text=audit.claim_text, timestamp_label=_stamp(audit.video_start_s),
            video_start_s=audit.video_start_s, video_end_s=audit.video_end_s,
            verdict=audit.verdict, verdict_label=_RECORD_LABELS[audit.verdict],
            citation=audit.receipt_citation, url=audit.receipt_url, citation_verified=audit.citation_verified,
            explanation=audit.explanation, benign_reading=audit.benign_reading,
        ))
    pairs = []
    for item in pred.get("then_vs_now_pairs") or []:
        pair = ThenVsNowPair.model_validate(item).model_dump()
        for key in ("topic", "explanation", "benign_reading"):
            pair[key] = _plain(pair[key])
        pairs.append(pair)
    turns = []
    for item in pred.get("qa_turns") or []:
        turn = QaTurn.model_validate(item).model_dump()
        turn["text_summary"] = _plain(turn["text_summary"])
        turns.append(turn)
    read.update(
        receipt_audits=cards, then_vs_now_pairs=pairs, qa_turns=turns,
        known_receipts=[r.model_dump(exclude={"metadata", "timestamp_s"}) for r in records],
        is_historical_showcase=historical, arena=clip.get("arena") or arena, speaker=speaker,
        speaker_role=clip.get("speaker_role"), event_title=clip.get("event_title"),
        event_date=clip.get("event_date") or clip.get("source_date"),
    )
    # Public samples use opaque IDs. Benchmark filenames and transcripts may contain answer labels.
    public_id = cid if not cid or cid.startswith(("upload_", "sample-")) else sample_id(cid)
    card_clip = dict(clip_id=public_id, speaker=speaker, event_title=read["event_title"],
                     event_date=read["event_date"], transcript=clip.get("transcript") if historical else None)
    card_pred = dict(pred, known_receipts=records, receipt_audits=checked, claim_receipt_audits=checked)
    # Keep local replay links out of the confidence object before the card is hashed.
    local_crops, measurements = {}, []
    for row in behavior:
        if isinstance(row, TellScanResult):
            row = row.to_dict()
        if not isinstance(row, dict) or row.get("tell_id") not in BEHAVIORAL_TELL_IDS:
            continue
        crop = row.get("crop_path")
        if isinstance(crop, str) and crop.startswith("/api/artifact?"):
            local_crops[row["tell_id"]] = crop
        measurements.append(portable_evidence(row))
    read["tells_scan"] = measurements + [t.to_dict() for t in scan_wording_tells(card_pred)]
    card_read = dict(read)
    primary_exp = next((a.explanation for a in checked if a.citation_verified and a.explanation), "")
    if primary_exp:
        card_read["cluster_summary"] = primary_exp
    read["receipt_card"] = build_receipt_card(
        card_clip, card_pred, card_read, is_historical_showcase=historical,
    ).model_dump()
    read["deception_confidence"] = read["receipt_card"]["deception_confidence"]
    read["tells_scan"] = read["deception_confidence"]["tells_summary"]["items"]
    if local_crops:
        read["tells_scan"] = [
            dict(row, crop_path=local_crops[row["tell_id"]])
            if row["tell_id"] in local_crops and row["start_s"] is not None else row
            for row in read["tells_scan"]
        ]
    return read


def translate_prediction_to_consumer_read(
    clip_dict, prediction_dict, telemetry_dict=None, has_baseline=False, *, artifacts_dir=ARTIFACTS_DIR,
    reports_dir=REPORTS_DIR,
) -> dict:
    pred = prediction_dict
    duration = float(clip_dict.get("duration_seconds") or 0)
    has_baseline = bool(has_baseline or pred.get("reference_clip_ids"))
    short = 0 < duration < 15 and not has_baseline
    decision = pred.get("decision")
    if pred.get("intake_status") == "AUTO_ABSTAIN_INSUFFICIENT_CONTEXT":
        decision = "ABSTAIN"
    key, label = _VERDICTS.get(decision, _VERDICTS["ABSTAIN"])
    prob = pred.get("calibrated_prob")
    confidence = "Not enough to call" if key == "too_close" else (
        "Clear lean" if prob is not None and (prob <= 0.28 or prob >= 0.72) else "Moderate lean"
    )
    moments, concerns, support, alternatives, everyday = [], [], [], [], []
    verified = {}
    for index, cue in enumerate(pred.get("cues") or []):
        if cue.get("verified") is False:
            continue
        start = float(cue.get("start_s", cue.get("start_sec", 0)))
        end = float(cue.get("end_s", cue.get("end_sec", start)))
        if not 0 <= start <= end or not math.isfinite(end) or (duration and start >= duration):
            continue
        channel = _CHANNELS.get(str(cue.get("channel")).lower(), "Timing")
        title, fallback, explanation = _GUIDES[channel]
        detail = _plain(cue.get("description") or cue.get("observation"))
        for word, heading in (("pause", "A pause"), ("smile", "A smile"), ("laugh", "A laugh"),
                              ("glance", "A glance"), ("repeats", "A word repeated")):
            if word in detail.lower():
                title = heading
                break
        moments.append({
            "start_sec": start, "end_sec": min(end, duration) if duration else end,
            "timestamp_label": _stamp(start),
            "channel_label": channel, "title": title, "detail": detail or fallback,
            "crop_url": _crop(cue, artifacts_dir),
        })
        if cue.get("verified") is True and ("start_s" in cue or "start_sec" in cue):
            verified[index] = (cue, moments[-1])
        if cue.get("direction") in ("deceptive_signal", "deception", "deceptive"):
            concerns.append(detail or fallback)
        elif cue.get("direction") in ("truthful_signal", "truth", "truthful"):
            support.append(detail)
        alternatives.extend(_points(cue.get("benign_alternative"), cue.get("benign_alternatives")))
        everyday.append(explanation)

    stood_out = _points(concerns, pred.get("deception_side_observations"))
    if not stood_out:
        stood_out = _points(pred.get("prosecution_brief"), support)
    other_side = _points(
        alternatives, pred.get("benign_alternatives"), pred.get("strongest_benign_explanation"),
        support, pred.get("truth_side_arguments"), pred.get("defense_brief"), everyday,
        "Being on camera can make people pause or speak faster than usual.",
        "Thinking back to a detail can take a moment, even when someone remembers it well.",
    )
    tip = ("You included another clip of the same person. It helps show which habits are usual for them."
           if has_baseline else "There was no separate clip of this person talking normally.")
    moments.sort(key=lambda m: m["start_sec"])
    cid = clip_dict.get("clip_id") or pred.get("clip_id")
    direct, details, questions = _audits(pred, cid, moments)
    if (pred.get("tba_clusters") or pred.get("stimulus_events") or pred.get("contender_id") in (CONTENDER_ID, SUE_ID)
            or any(c.get("indicator_code") for c in pred.get("cues") or [])):
        clusters = _cluster_replays(pred, verified, duration, other_side[0])
    else:
        clusters = _legacy_replays(pred, verified, duration, other_side[0], reports_dir)
    if clusters and key == "closer_look":
        label = "5-second cluster spotted"
    read = {
        "verdict_key": key, "verdict_label": label, "confidence_label": confidence,
        "moments": moments, "directness_read": direct, "verifiability_read": details,
        "five_second_clusters": clusters, "follow_up_questions": questions,
        "what_stood_out": stood_out[:3] or ["There was no clear change to single out."],
        "could_be_nerves": other_side[:3],
        "baseline_tip": tip + " Next time, try a 15-second clip of them chatting about their day "
                               "so it’s easier to spot what changes.",
        "short_clip_holdback": short,
        "holdback_reason": ("This clip is under 15 seconds. Add a little more of the conversation "
                            "or a clip of the same person talking normally so we can compare.") if short else None,
    }
    behavior = (telemetry_dict or {}).get("behavioral_tells")
    if behavior is None:
        crop_dir = None
        if (cid and clip_dict.get("video_path") and clip_dict.get("dataset") != "user_uploads"
                and not cid.startswith("upload_")):
            crop_dir = Path(artifacts_dir).resolve() / "tells" / sample_id(cid)
        behavior = scan_clip_behavior(clip_dict, pred, telemetry_dict, artifacts_dir, crop_dir=crop_dir)
    return _record_read(clip_dict, pred, read, behavior)


def sample_id(clip_id: str) -> str:
    return "sample-" + str(int.from_bytes(hashlib.sha256(clip_id.encode()).digest()[:12]))


def build_curated_samples(clips_map, predictions_map, artifacts_dir, *, reports_dir=REPORTS_DIR) -> list[dict]:
    historical_candidates: list[tuple[str, dict, dict]] = []
    for cid, record in clips_map.items():
        pred = predictions_map.get(cid)
        if not pred or pred.get("error") or pred.get("refused"):
            continue
        clip = record.model_dump() if hasattr(record, "model_dump") else record
        if _historical(clip) and clip.get("dataset") != "user_uploads" and Path(clip["video_path"]).is_file():
            historical_candidates.append((cid, clip, pred))
    if historical_candidates:
        historical = {}
        for cid, clip, pred in historical_candidates:
            read = translate_prediction_to_consumer_read(clip, pred, artifacts_dir=artifacts_dir, reports_dir=reports_dir)
            public_id = sample_id(cid)
            card_url = f"/api/clips/{public_id}/receipt-card"
            historical[cid] = {
                "clip_id": public_id, "slug": CASE_SLUGS.get(cid),
                "title": read["event_title"] or read["speaker"],
                "subtitle": _plain(clip.get("notes")) or read["speaker"], "consumer_read": read,
                "duration_seconds": clip["duration_seconds"], "video_url": f"/api/video/{public_id}",
                "receipt_card_url": card_url, "receipt_card_png_url": card_url + ".png",
                **{k: read[k] for k in ("is_historical_showcase", "arena", "speaker", "speaker_role",
                                        "event_title", "event_date")},
            }
        order = [*_SHOWCASE, *sorted(historical.keys() - _SHOWCASE.keys())]
        return [historical[cid] for cid in order if cid in historical][:6]

    pool = []
    for cid, record in clips_map.items():
        pred = predictions_map.get(cid)
        if not pred or pred.get("error") or pred.get("refused"):
            continue
        clip = record.model_dump() if hasattr(record, "model_dump") else record
        if pred.get("decision") not in _VERDICTS:
            continue
        if clip.get("dataset") == "user_uploads" or not Path(clip["video_path"]).is_file():
            continue
        # Rank the benchmark catalogue without decoding every video on the home page.
        preview = dict(clip, video_path=None)
        read = translate_prediction_to_consumer_read(preview, pred, artifacts_dir=artifacts_dir, reports_dir=reports_dir)
        has_crop = any(m["crop_url"] for m in read["moments"])
        paired = bool(pred.get("reference_clip_ids")) or "interview" in clip.get("domain", "")
        pool.append((cid, clip, read, has_crop, paired))

    result, speakers, datasets = [], set(), set()
    for key, title, subtitle in [
        ("closer_look", "A moment worth replaying", "What caught your attention the second time?"),
        ("consistent", "A story that fits together", "Listen for the details that stay the same."),
        ("too_close", "Room for doubt", "See why the same moment can have two explanations."),
        (None, "A second perspective", "Look at the timing of the answer and the speaker’s expression."),
    ]:
        if not pool:
            break

        def rank(item):
            cid, clip, read, crop, paired = item
            return (cid in _FEATURED, read["verdict_key"] == key if key else crop and paired,
                    bool(read["five_second_clusters"]), clip.get("domain") != "courtroom_testimony",
                    clip.get("speaker_id") not in speakers, crop, clip.get("dataset") not in datasets,
                    paired, len(read["moments"]))

        best = max(pool, key=rank)
        pool.remove(best)
        cid, clip, read, _, _ = best
        read = translate_prediction_to_consumer_read(
            clip, predictions_map[cid], artifacts_dir=artifacts_dir, reports_dir=reports_dir,
        )
        speakers.add(clip.get("speaker_id"))
        datasets.add(clip.get("dataset"))
        if key and read["verdict_key"] != key:
            title, subtitle = f"Another story to explore · {len(result) + 1}", "What do you notice as you watch?"
        title, subtitle = _FEATURED.get(cid, (title, subtitle))
        public_id = sample_id(cid)
        result.append({
            "clip_id": public_id, "title": title, "subtitle": subtitle, "consumer_read": read,
            "duration_seconds": clip["duration_seconds"], "video_url": f"/api/video/{public_id}",
        })
    return result
