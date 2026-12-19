"""Time-localized observations for a single speaker, never conclusions about intent.

Native decoders and models are optional. The result type and missing-evidence path
also work in the small serverless bundle.
"""

from __future__ import annotations

import math
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from statistics import median
from typing import Literal


@dataclass(frozen=True)
class TellScanResult:
    tell_id: str
    family: Literal["face", "voice", "wording"]
    plain_label: str
    status: Literal["detected", "normal", "unavailable"]
    in_five_sec_window: bool
    start_s: float | None
    end_s: float | None
    intensity: float
    plain_detail: str
    benign_alternative: str
    crop_path: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)


_TELLS = {
    "lip_compression": ("face", "Pressed lips", "Dry lips can cause the same movement."),
    "smile_asymmetry": ("face", "One-sided or masked smile", "Some people naturally smile unevenly."),
    "brow_tension_flash": ("face", "Brief brow tension", "The speaker may be concentrating."),
    "blink_suppression_rebound": ("face", "Blink pause & burst", "Reading can change how often someone blinks."),
    "gaze_head_recoil": ("face", "Look-away or head shift", "The speaker may be looking at notes."),
    "vocal_pitch_rupture": ("voice", "Voice pitch jump", "Emphasis or background noise can change the sound."),
    "answer_latency_break": ("voice", "Pause before answering", "The speaker may need time to recall a detail."),
}
BEHAVIORAL_TELL_IDS = tuple(_TELLS)

_Windows = list[tuple[float, float]]
_MAX_SCAN_SECONDS = 120.0


@dataclass
class _Sample:
    time: float
    values: dict[str, float]
    frame: int | None = None
    box: tuple[int, int, int, int] | None = None


@dataclass
class _Event:
    start: float
    end: float
    strength: float
    detail: str
    peak: _Sample


def _inside(t: float, windows: _Windows) -> bool:
    return any(start <= t <= end for start, end in windows)


def _respondent_groups(rows: list[_Sample], turns: list[dict] | None, windows: _Windows) -> list[list[_Sample]]:
    """Exclude questioners and use a separate comparison for each annotated answer.

    A hearing can have many respondents. A role alone cannot establish that
    two replies came from one person. Unannotated clips assume one speaker.
    """
    if not turns:
        return [rows]
    answers, others = [], []
    for turn in turns:
        if hasattr(turn, "model_dump"):
            turn = turn.model_dump()
        if not isinstance(turn, dict):
            continue
        start, end = turn.get("start_s"), turn.get("end_s")
        if (type(start) not in (int, float) or type(end) not in (int, float)
                or not 0 <= start < end < math.inf):
            continue
        if turn.get("speaker_role") == "respondent":
            answers.append((start, end))
        elif turn.get("speaker_role") in ("questioner", "other"):
            others.append((start, end))
    answers.sort()
    groups = [[] for _ in answers] or [[]]
    gaps = {}
    for t, _ in windows:
        next_turn = next((i for i, (a, _) in enumerate(answers) if t <= a <= t + 15.0), None)
        if next_turn is not None:
            # Do not bridge across an intervening questioner or third-party turn.
            ans_start = answers[next_turn][0]
            if not any(t < oa < ans_start for oa, _ in others):
                gaps[next_turn] = max(t, gaps.get(next_turn, 0))
    for sample in rows:
        t = sample.time
        if any(a <= t < b for a, b in others):
            continue
        index = next((i for i, (a, b) in enumerate(answers) if a <= t < b), None)
        if answers and index is None:
            # Preserve pre-answer facial reaction frames in the silence gap, and
            # preserve measured loudness (not pitch) for the silence check.
            index = next((i for i, start in gaps.items() if start <= t < answers[i][0]), None)
            if index is None:
                continue
            if "volume" in sample.values:
                sample = _Sample(t, {"volume": sample.values["volume"]})
        selected = groups[index or 0]
        if not selected or "pitch" not in selected[-1].values or t - selected[-1].time > 0.011:
            sample.values.pop("jitter", None)
            sample.values.pop("shimmer", None)
        selected.append(sample)
    return groups


def _scale(values: list[float], floor: float) -> tuple[float, float]:
    center = median(values)
    # A flat track has zero MAD. The floor keeps tiny sensor noise from
    # crossing the three-deviation threshold, even in a perfectly still clip.
    return center, max(floor, 1.4826 * median(abs(v - center) for v in values))


def _runs(samples: list[_Sample], key: str, windows: _Windows, step: float,
          floor: float, detail: str, *, shortest=0.0, longest=math.inf,
          both_directions=False) -> list[_Event] | None:
    """None means insufficient data. An empty list means measured and quiet."""
    usable = [s for s in samples if key in s.values]
    outside = [s.values[key] for s in usable if not _inside(s.time, windows)]
    if len(outside) < 5 or (windows and len(usable) == len(outside)):
        return None
    center, scale = _scale(outside, floor)
    events = []
    run = []

    def finish():
        start = run[0][0].time
        end = run[-1][0].time + step
        if shortest - 1e-6 <= end - start <= longest + 1e-6:
            peak, z = max(run, key=lambda pair: pair[1])
            events.append(_Event(start, end, z, detail, peak))
        run.clear()

    for sample in usable:
        z = (sample.values[key] - center) / scale
        if both_directions:
            z = abs(z)
        if run and (z < 3 or sample.time - run[-1][0].time > step * 1.75):
            finish()
        if z >= 3:
            run.append((sample, z))
    if run:
        finish()
    return events


def _face_values(blends: dict, pose: tuple | None) -> dict[str, float]:
    values = {}
    lip = [v for k, v in blends.items() if k.startswith(("mouthPress", "mouthRoll"))]
    if lip:
        values["lip"] = max(lip)
    if "mouthSmileLeft" in blends and "mouthSmileRight" in blends:
        left, right = blends["mouthSmileLeft"], blends["mouthSmileRight"]
        values["smile"] = abs(left - right)
        cheeks = max(blends.get("cheekSquintLeft", 1), blends.get("cheekSquintRight", 1))
        if cheeks < 0.2 and (left + right) / 2 >= 0.45:
            values["smile"] = max(values["smile"], (left + right) / 2)
    if "browInnerUp" in blends:
        values["brow"] = blends["browInnerUp"] + (
            blends.get("browDownLeft", 0) + blends.get("browDownRight", 0)
        ) / 2
    if "eyeBlinkLeft" in blends and "eyeBlinkRight" in blends:
        values["blink"] = (blends["eyeBlinkLeft"] + blends["eyeBlinkRight"]) / 2
    values.update((key, v) for key, v in blends.items() if key.startswith("eyeLook"))
    if pose:
        values.update(pitch=pose[0] / 30, yaw=pose[1] / 30)
    return values


@contextmanager
def _media(path: Path):
    import av

    fmt = "matroska" if path.suffix.lower() in {".mkv", ".webm"} else "mov"
    try:
        with path.open("rb") as stream, av.open(stream, format=fmt) as media:
            yield media, (media.start_time or 0) / av.time_base
    except av.FFmpegError as exc:
        raise ValueError("Cannot decode this clip") from exc


def _face_samples(path: Path, target_fps: float) -> tuple[list[_Sample], float]:
    import mediapipe as mp

    from .visual_kinematics import MODELS_DIR, _get_landmarker, _rotation_matrix_to_euler

    # Explicit path prevents an accidental model download while serving a request.
    model = _get_landmarker(MODELS_DIR / "face_landmarker.task")
    rows = []
    with _media(path) as (media, origin):
        if not media.streams.video:
            return [], 1 / target_fps
        stream = media.streams.video[0]
        rate = float(stream.average_rate or target_fps)
        step = 1 / min(rate, target_fps)
        next_time = 0.0
        for index, frame in enumerate(media.decode(video=0)):
            t = frame.time - origin if frame.pts is not None else index / rate
            if t > _MAX_SCAN_SECONDS:
                break
            if t + 0.001 < next_time:  # Allow for millisecond timestamp rounding.
                continue
            next_time = max(next_time + step, t + step / 2)
            if frame.rotation:
                import numpy as np
                pil_img = frame.to_image().rotate(frame.rotation, expand=True)
                rgb = np.asarray(pil_img.convert("RGB"))
                width, height = pil_img.width, pil_img.height
            else:
                rgb = frame.to_ndarray(format="rgb24")
                width, height = frame.width, frame.height
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = model.detect(image)
            if not result.face_blendshapes or not result.face_landmarks:
                continue
            blends = {b.category_name: float(b.score) for b in result.face_blendshapes[0]}
            matrices = result.facial_transformation_matrixes
            pose = _rotation_matrix_to_euler(matrices[0]) if matrices else None
            xs, ys = zip(*((p.x * width, p.y * height) for p in result.face_landmarks[0]))
            pad = 0.18 * max(max(xs) - min(xs), max(ys) - min(ys))
            box = (max(0, int(min(xs) - pad)), max(0, int(min(ys) - pad)),
                   min(width, int(max(xs) + pad)), min(height, int(max(ys) + pad)))
            rows.append(_Sample(t, _face_values(blends, pose), index, box))
    return rows, step


def _blinks(rows: list[_Sample], windows: _Windows, step: float) -> list[_Event] | None:
    closed = _runs(rows, "blink", windows, step, 0.12, "", shortest=0.04, longest=0.5)
    if closed is None:
        return None
    eyes = [s for s in rows if "blink" in s.values]
    # Without question times, look for a quiet five seconds just before a burst.
    intervals = windows or [(b.start - 5, b.start - step) for b in closed if b.start >= 5]
    events = []
    observed = not windows and eyes[-1].time - eyes[0].time >= 5
    for start, end in intervals:
        inside = [s for s in eyes if start <= s.time <= end]
        after = [b for b in closed if end < b.start <= end + 1.5]
        rebound_coverage = sum(end < s.time <= end + 1.5 for s in eyes) * step
        if (len(inside) * step < 0.85 * (end - start) or not inside
                or (rebound_coverage < 1.25 and len(after) < 2)):
            continue

        def outside(t):
            return not _inside(t, windows) and not start <= t <= end + 1.5

        baseline = sum(outside(s.time) for s in eyes) * step
        if baseline < 1:
            continue
        observed = True
        rate = sum(outside(b.start) for b in closed) / baseline
        count = sum(start <= b.start <= end for b in closed)
        if rate > 0 and count / (end - start) < 0.5 * rate and len(after) >= 2:
            events.append(_Event(start, end, min(b.strength for b in after[:2]),
                                 "Blinks slowed, followed by two quick blinks.", after[0].peak))
    return events if observed else None


def _face_events(rows: list[_Sample], windows: _Windows, step: float) -> dict:
    for previous, current in zip(rows, rows[1:]):
        dt = current.time - previous.time
        if 0 < dt <= step * 1.75:
            changes = [abs(v - previous.values[k]) / dt for k, v in current.values.items()
                       if k.startswith(("eyeLook", "pitch", "yaw")) and k in previous.values]
            if changes:
                current.values["motion"] = max(changes)
    return {
        "lip_compression": _runs(rows, "lip", windows, step, 0.06,
                                 "The lips pressed together or rolled inward."),
        "smile_asymmetry": _runs(rows, "smile", windows, step, 0.06,
                                 "The smile was uneven or had little movement around the eyes."),
        "brow_tension_flash": _runs(rows, "brow", windows, step, 0.06,
                                    "The brows briefly lifted or drew together.", shortest=0.04, longest=0.30),
        "blink_suppression_rebound": _blinks(rows, windows, step),
        "gaze_head_recoil": _runs(rows, "motion", windows, step, 1.2,
                                  "The eyes or head changed direction quickly."),
    }


def _voice_sample(rows: list[_Sample], t: float, rms: float, pitch: float) -> _Sample:
    values = {"volume": rms}
    if rms >= 0.008 and pitch > 0:
        values["pitch"] = pitch
        if rows and "pitch" in rows[-1].values and 0 < t - rows[-1].time < 0.011:
            previous = rows[-1].values
            values["jitter"] = abs(pitch / previous["pitch"] - 1)
            values["shimmer"] = abs(rms / previous["volume"] - 1)
    return _Sample(round(t, 6), values)


def _inspector_samples(curve: dict | None) -> list[_Sample]:
    if not isinstance(curve, dict):
        return []
    pitch, rms = curve.get("f0_hz"), curve.get("rms")
    if not isinstance(pitch, list) or not isinstance(rms, list) or len(pitch) != len(rms):
        return []
    rows = []
    for index, pair in enumerate(zip(rms, pitch)):
        if not all(type(v) in (int, float) and 0 <= v < math.inf for v in pair):
            return []
        rows.append(_voice_sample(rows, index / 100, *pair))
    return rows


def _audio_samples(path: Path) -> list[_Sample]:
    import av
    import numpy as np

    from .acoustic_prosody import _estimate_f0_autocorr

    # Analyze 30 ms of sound every 10 ms. Preserve track offsets and never
    # concatenate samples across a discontinuity in the recording.
    rows = []
    with _media(path) as (media, origin):
        if not media.streams.audio:
            return []
        resample = av.AudioResampler(format="flt", layout="mono", rate=16000)
        samples = np.empty(0, dtype=np.float32)
        clock = 0.0
        for frame in media.decode(audio=0):
            if clock > _MAX_SCAN_SECONDS:
                break
            for block in resample.resample(frame):
                t = block.time - origin if block.pts is not None else clock + len(samples) / 16000
                if t > _MAX_SCAN_SECONDS:
                    return rows
                if abs(t - clock - len(samples) / 16000) > 0.002:
                    clock, samples = t, samples[:0]
                samples = np.concatenate((samples, block.to_ndarray()[0]))
                while len(samples) >= 480:
                    segment = samples[:480]
                    # Use the middle 10 ms for loudness so the 30 ms pitch
                    # frame does not shorten a measured pause at both ends.
                    rms = float(np.sqrt(np.mean(segment[160:320]**2)))
                    pitch = _estimate_f0_autocorr(segment) if rms >= 0.008 else 0.0
                    rows.append(_voice_sample(rows, clock + 0.015, rms, pitch))
                    clock += 0.01
                    samples = samples[160:]
    return rows


def _pauses(rows: list[_Sample], windows: _Windows) -> list[_Event] | None:
    voiced = [s for s in rows if "pitch" in s.values]
    if not voiced or (windows and not any(_inside(s.time, windows) for s in rows)):
        return None
    outside = [s.values["volume"] for s in voiced if not _inside(s.time, windows)]
    threshold = max(0.008, 0.12 * median(outside or [s.values["volume"] for s in voiced]))
    quiet = []
    breaks = []
    for s in rows:
        if s.values["volume"] < threshold:
            quiet.append(s)
        elif quiet:
            if abs(s.time - quiet[0].time - 0.01 * len(quiet)) < 0.002:
                breaks.append((quiet[0], s.time))
            quiet.clear()
    baseline = [end - s.time for s, end in breaks if not _inside(s.time, windows)]
    has_baseline = len(baseline) >= 3
    center, scale = _scale(baseline if has_baseline else [0], 0.15)
    events = []
    for first, end in breaks:
        anchors = [t for t, _ in windows if first.time - 0.15 <= t < end]
        start = max(anchors) if anchors else first.time
        duration = round(end - start, 6)
        z = (duration - center) / scale
        if anchors and duration >= 0.7 and (not has_baseline or z >= 2.0):
            detail = f"There was a {duration:.1f}-second pause before speech began."
        elif not anchors and first != rows[0] and duration >= (0.45 if has_baseline else 0.55) and z >= 3:
            detail = f"Speech stopped for {duration:.1f} seconds and then resumed."
        else:
            continue
        events.append(_Event(start, end, max(3, z), detail, first))
    return events


def _voice_events(rows: list[_Sample], windows: _Windows) -> dict:
    pitches = [s.values["pitch"] for s in rows if "pitch" in s.values and not _inside(s.time, windows)]
    changes = _runs(rows, "pitch", windows, 0.01, 0.06 * median(pitches or [0]),
                    "The voice shifted noticeably in pitch.", shortest=0.04, both_directions=True)
    if changes is not None:
        for key, floor, detail in (
            ("jitter", 0.02, "The pitch began changing rapidly."),
            ("shimmer", 0.06, "The loudness of the voice began changing rapidly."),
        ):
            changes.extend(_runs(rows, key, windows, 0.01, floor, detail, shortest=0.04) or [])
    return {"vocal_pitch_rupture": changes, "answer_latency_break": _pauses(rows, windows)}


def _save_crops(path: Path, directory: Path, peaks: dict[str, _Sample]) -> dict[str, str]:
    from PIL import Image

    directory.mkdir(parents=True, exist_ok=True)
    paths = {}
    with _media(path) as (media, _):
        for index, frame in enumerate(media.decode(video=0)):
            for key, sample in peaks.items():
                if index != sample.frame or not sample.box:
                    continue
                img = frame.to_image()
                if frame.rotation:
                    img = img.rotate(frame.rotation, expand=True)
                face = img.crop(sample.box)
                if min(face.size) < 4:
                    continue
                target = directory / f"{key}-{index}.jpg"
                size = (384, min(768, max(1, round(face.height * 384 / face.width))))
                face.resize(size, Image.Resampling.LANCZOS).save(target, quality=90)
                paths[key] = str(target)
            if len(paths) == len(peaks):
                break
    return paths


def scan_behavioral_tells(
    video_path: str | Path | None = None,
    stimulus_windows: _Windows | None = None,
    *,
    target_fps: float = 30.0,
    artifact_dir: str | Path | None = None,
    prosody_100hz: dict | None = None,
    qa_turns: list[dict] | None = None,
) -> list[TellScanResult]:
    """Scan the local clip, prioritizing events that start in a question window."""
    if not math.isfinite(target_fps) or target_fps <= 0:
        raise ValueError("target_fps must be positive and finite")
    windows = [(a, min(a + 5, b)) for a, b in stimulus_windows or []
               if math.isfinite(a) and math.isfinite(b) and 0 <= a < b]
    path = Path(video_path) if video_path else None
    events = {}

    def collect(measurements):
        for key, observations in measurements.items():
            if observations is not None:
                events.setdefault(key, []).extend(observations)

    unavailable = (ImportError, OSError, RuntimeError, ValueError)
    audio = []
    if path and path.is_file():
        try:
            faces, step = _face_samples(path, target_fps)
        except unavailable:
            faces, step = [], 1 / target_fps
        for group in _respondent_groups(faces, qa_turns, windows):
            collect(_face_events(group, windows, step))
        try:
            audio = _audio_samples(path)
        except unavailable:
            audio = []
    # Stored inspector curves can be truncated and omit stream offsets.
    audio = audio or _inspector_samples(prosody_100hz)
    for group in _respondent_groups(audio, qa_turns, windows):
        collect(_voice_events(group, windows))

    results = []
    peaks = {}
    for key, (family, label, alternative) in _TELLS.items():
        candidates = events.get(key)
        if candidates:
            event = max(candidates, key=lambda e: (_inside(e.start, windows), e.strength))
            results.append(TellScanResult(key, family, label, "detected", _inside(event.start, windows),
                                          round(event.start, 4), round(event.end, 4),
                                          round(min(1, event.strength / 6), 3), event.detail, alternative))
            if event.peak.box:
                peaks[key] = event.peak
        else:
            measured = candidates is not None
            results.append(TellScanResult(key, family, label, "normal" if measured else "unavailable",
                                          False, None, None, 0.0, "No unusual change stood out." if measured
                                          else "There was too little information to check this.", alternative))
    if artifact_dir and peaks:
        try:
            crops = _save_crops(path, Path(artifact_dir), peaks)
        except unavailable:
            crops = {}
        results = [replace(row, crop_path=crops.get(row.tell_id)) for row in results]
    return results


def scan_microexpressions(
    video_path: str | Path | None = None,
    stimulus_windows: _Windows | None = None,
    *,
    prediction: dict | None = None,
    target_fps: float = 30.0,
    artifact_dir: str | Path | None = None,
    prosody_100hz: dict | None = None,
) -> list[TellScanResult]:
    """Return all 14 observations, including checks unavailable on this host."""
    from .wording_scan import scan_wording_tells, stimulus_windows_from_prediction

    prediction = prediction or {}
    windows = stimulus_windows_from_prediction(prediction) if stimulus_windows is None else stimulus_windows
    physical = scan_behavioral_tells(video_path, windows, target_fps=target_fps,
                                     artifact_dir=artifact_dir, prosody_100hz=prosody_100hz,
                                     qa_turns=prediction.get("qa_turns"))
    return physical + scan_wording_tells(prediction, windows)
