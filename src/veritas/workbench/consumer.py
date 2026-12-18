"""Plain-language views of scored clips. Never publish the raw research record here."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from urllib.parse import quote

from veritas.config import ARTIFACTS_DIR

_INTERNAL = re.compile(
    r"auroc|ece|platt|facs|delong|tier[ _][abc]|contender|conformal|promax|telemetry|brier|oof|"
    r"au\d+|c4_veritas_v2|abstain|deceptive|truthful|[<>_]|"
    r"\b(?:hz|rms|f0|sd|fps|ms|z-score|logit|calibrat\w*|kinematic\w*|prosod\w*|"
    r"cross.modal|within.subject|baseline|jitter|blendshape\w*|arousal|cognitive load|"
    r"duchenne|deception|veracity|signal|leakage|prosecution|adjudicat\w*|deltas?|"
    r"attribution|diagnostic|confound\w*|intonation contour|microexpression\w*|"
    r"physiological|autobiographical|asymmetr\w*|hedging|affect|warrant scrutiny)\b", re.I,
)
_VERDICTS = {
    "DECEPTIVE": ("closer_look", "Worth a closer look"),
    "TRUTHFUL": ("consistent", "Looks consistent"),
    "ABSTAIN": ("too_close", "Too close to call"),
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


def _plain(value) -> str:
    if isinstance(value, dict):
        value = value.get("description") or value.get("observation") or value.get("text")
    if not isinstance(value, str):
        return ""
    for sentence in re.split(r"(?<=[.!?])\s+", " ".join(value.split())):
        if sentence and len(sentence) <= 180 and not _INTERNAL.search(sentence):
            return (sentence.replace("The speaker", "They") if sentence.startswith("The speaker may ")
                    else sentence).replace("subsequently", "then").replace("redirects his gaze", "looks back")
    return ""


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


def translate_prediction_to_consumer_read(
    clip_dict, prediction_dict, telemetry_dict=None, has_baseline=False, *, artifacts_dir=ARTIFACTS_DIR,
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
    for cue in pred.get("cues") or []:
        if cue.get("verified") is False:
            continue
        start = max(0.0, float(cue.get("start_s", cue.get("start_sec", 0))))
        end = max(start, float(cue.get("end_s", cue.get("end_sec", start))))
        if duration and start >= duration:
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
            "timestamp_label": f"{int(start) // 60}:{int(start) % 60:02}",
            "channel_label": channel, "title": title, "detail": detail or fallback,
            "crop_url": _crop(cue, artifacts_dir),
        })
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
    return {
        "verdict_key": key, "verdict_label": label, "confidence_label": confidence,
        "moments": sorted(moments, key=lambda m: m["start_sec"]),
        "what_stood_out": stood_out[:3] or ["There was no clear change to single out."],
        "could_be_nerves": other_side[:3],
        "baseline_tip": tip + " Next time, try a 15-second clip of them chatting about their day "
                               "so it’s easier to spot what changes.",
        "short_clip_holdback": short,
        "holdback_reason": ("This clip is under 15 seconds. Add a little more of the conversation "
                            "or a clip of the same person talking normally so we can compare.") if short else None,
    }


def sample_id(clip_id: str) -> str:
    return "sample-" + str(int.from_bytes(hashlib.sha256(clip_id.encode()).digest()[:12]))


def build_curated_samples(clips_map, predictions_map, artifacts_dir) -> list[dict]:
    pool = []
    for cid, record in clips_map.items():
        pred = predictions_map.get(cid)
        if not pred or pred.get("decision") not in _VERDICTS or pred.get("error") or pred.get("refused"):
            continue
        clip = record.model_dump() if hasattr(record, "model_dump") else record
        if clip.get("dataset") == "user_uploads" or not Path(clip["video_path"]).is_file():
            continue
        read = translate_prediction_to_consumer_read(clip, pred, artifacts_dir=artifacts_dir)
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
            return (read["verdict_key"] == key if key else crop and paired,
                    cid in _FEATURED, clip.get("domain") != "courtroom_testimony",
                    clip.get("speaker_id") not in speakers, crop, clip.get("dataset") not in datasets,
                    paired, len(read["moments"]))

        best = max(pool, key=rank)
        pool.remove(best)
        cid, clip, read, _, _ = best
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
