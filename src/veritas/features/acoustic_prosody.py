"""Deterministic 100 Hz acoustic prosody & hesitation-rupture extractor.

Extracts fundamental frequency (F0 pitch), local pitch jitter, amplitude shimmer,
voice activity / pause structure, syllabic speech-rate proxy, spectral tilt/centroid,
and sharpest prosodic rupture timestamps using FFmpeg + NumPy/SciPy (zero native build fragility).
"""

from __future__ import annotations

import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.signal import find_peaks


@dataclass
class AcousticSpike:
    start_s: float
    end_s: float
    channel: str
    peak_z: float
    detail: str


@dataclass
class AcousticProsodyResult:
    duration_seconds: float
    has_audio: bool
    frame_times: list[float]
    rms_curve: list[float]
    f0_curve: list[float]
    summary_features: dict[str, float]
    spikes: list[AcousticSpike] = field(default_factory=list)


def _load_mono_16k(video_path: Path, sample_rate: int = 16_000, max_seconds: float = 120.0) -> np.ndarray:
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-t",
        f"{max_seconds:.2f}",
        "-i",
        str(video_path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(sample_rate),
        "-f",
        "s16le",
        "pipe:1",
    ]
    proc = subprocess.run(cmd, capture_output=True, check=False)
    if proc.returncode != 0 or len(proc.stdout) < 320:
        return np.array([], dtype=np.float32)
    return np.frombuffer(proc.stdout, dtype=np.int16).astype(np.float32) / 32768.0


def _estimate_f0_autocorr(frame: np.ndarray, sr: int = 16_000, fmin: float = 75.0, fmax: float = 400.0) -> float:
    """Normalized autocorrelation F0 pitch estimator over human vocal range."""
    energy = float(np.dot(frame, frame))
    if energy < 1e-6:
        return 0.0
    frame_zm = frame - np.mean(frame)
    corr = np.correlate(frame_zm, frame_zm, mode="full")[len(frame_zm) - 1 :]
    if corr[0] <= 1e-9:
        return 0.0
    corr /= corr[0]
    lag_min = max(1, int(sr / fmax))
    lag_max = min(len(corr) - 1, int(sr / fmin))
    if lag_max <= lag_min:
        return 0.0
    seg = corr[lag_min : lag_max + 1]
    peak_rel = int(np.argmax(seg))
    peak_val = float(seg[peak_rel])
    if peak_val < 0.35:
        return 0.0
    lag = lag_min + peak_rel
    return float(sr / lag)


def extract_acoustic_prosody(
    video_path: str | Path,
    sample_rate: int = 16_000,
    max_duration_seconds: float = 120.0,
) -> AcousticProsodyResult:
    """Compute millisecond-resolution acoustic prosody features and prosodic rupture windows."""
    path = Path(video_path)
    wav = _load_mono_16k(path, sample_rate=sample_rate, max_seconds=max_duration_seconds)

    zero_keys = (
        "ac_voiced_ratio",
        "ac_pause_count_per_min",
        "ac_pause_mean_s",
        "ac_pause_max_s",
        "ac_initial_latency_s",
        "ac_f0_mean_hz",
        "ac_f0_std_hz",
        "ac_f0_iqr_hz",
        "ac_f0_slope_hz_per_s",
        "ac_f0_half_delta_hz",
        "ac_jitter_rel",
        "ac_shimmer_rel",
        "ac_rms_mean",
        "ac_rms_std",
        "ac_rms_dynamic_range_db",
        "ac_syllable_rate_hz",
        "ac_spectral_centroid_hz",
        "ac_zcr_mean",
    )

    if wav.size < 800:
        return AcousticProsodyResult(
            duration_seconds=0.0,
            has_audio=False,
            frame_times=[],
            rms_curve=[],
            f0_curve=[],
            summary_features={k: 0.0 for k in zero_keys},
            spikes=[],
        )

    duration = float(wav.size / sample_rate)
    win = int(0.030 * sample_rate)  # 30 ms window
    hop = int(0.015 * sample_rate)  # 15 ms hop (~66.7 Hz)
    n_frames = max(1, (wav.size - win) // hop + 1)

    hann = np.hanning(win).astype(np.float32)
    freqs = np.fft.rfftfreq(win, d=1.0 / sample_rate)

    times = np.zeros(n_frames, dtype=float)
    rms = np.zeros(n_frames, dtype=float)
    f0 = np.zeros(n_frames, dtype=float)
    zcr = np.zeros(n_frames, dtype=float)
    centroid = np.zeros(n_frames, dtype=float)

    for i in range(n_frames):
        s = i * hop
        seg = wav[s : s + win]
        if seg.size < win:
            seg = np.pad(seg, (0, win - seg.size))
        times[i] = (s + win / 2.0) / sample_rate
        rms[i] = float(np.sqrt(np.mean(seg**2)))
        zcr[i] = float(np.mean(seg[:-1] * seg[1:] < 0))
        mag = np.abs(np.fft.rfft(seg * hann))
        mag_sum = float(np.sum(mag))
        centroid[i] = float(np.sum(freqs * mag) / mag_sum) if mag_sum > 1e-8 else 0.0
        if rms[i] > 0.008:
            f0[i] = _estimate_f0_autocorr(seg, sr=sample_rate)

    # Adaptive VAD threshold from noise floor
    noise_floor = float(np.percentile(rms, 15))
    vad_thresh = max(0.008, noise_floor * 2.2, float(np.percentile(rms, 75)) * 0.14)
    speech_mask = rms >= vad_thresh
    voiced_mask = (f0 > 0.0) & speech_mask

    # Pause segmentation (contiguous unvoiced/silent runs >= 200ms inside speech span)
    voiced_indices = np.where(speech_mask)[0]
    initial_latency = float(times[voiced_indices[0]]) if voiced_indices.size > 0 else duration
    pauses_s: list[float] = []
    pause_windows: list[tuple[float, float]] = []
    if voiced_indices.size > 1:
        first_v, last_v = int(voiced_indices[0]), int(voiced_indices[-1])
        in_pause = False
        p_start = 0
        for idx in range(first_v, last_v + 1):
            if not speech_mask[idx] and not in_pause:
                in_pause = True
                p_start = idx
            elif speech_mask[idx] and in_pause:
                in_pause = False
                dur_p = float(times[idx] - times[p_start])
                if dur_p >= 0.20:
                    pauses_s.append(dur_p)
                    pause_windows.append((float(times[p_start]), float(times[idx])))

    voiced_f0 = f0[voiced_mask]
    voiced_times = times[voiced_mask]
    voiced_rms = rms[voiced_mask]

    if voiced_f0.size >= 4:
        f0_mean = float(np.mean(voiced_f0))
        f0_std = float(np.std(voiced_f0))
        f0_iqr = float(np.percentile(voiced_f0, 75) - np.percentile(voiced_f0, 25))
        # Linear pitch trend across utterance
        if float(np.std(voiced_times)) > 1e-4:
            f0_slope = float(np.polyfit(voiced_times, voiced_f0, 1)[0])
        else:
            f0_slope = 0.0
        mid = voiced_f0.size // 2
        f0_half_delta = float(np.mean(voiced_f0[mid:]) - np.mean(voiced_f0[:mid]))
        # Local pitch jitter & amplitude shimmer on adjacent voiced frames
        adj_mask = np.diff(np.where(voiced_mask)[0]) == 1
        if np.any(adj_mask):
            df0 = np.abs(np.diff(voiced_f0))[adj_mask]
            jitter_rel = float(np.mean(df0) / max(f0_mean, 1.0))
            drms = np.abs(np.diff(voiced_rms))[adj_mask]
            shimmer_rel = float(np.mean(drms) / max(float(np.mean(voiced_rms)), 1e-5))
        else:
            jitter_rel, shimmer_rel = 0.0, 0.0
    else:
        f0_mean = f0_std = f0_iqr = f0_slope = f0_half_delta = jitter_rel = shimmer_rel = 0.0

    # Syllabic modulation rate proxy (peaks in smoothed RMS envelope)
    kernel = np.ones(5, dtype=float) / 5.0
    smooth_rms = np.convolve(rms, kernel, mode="same")
    syl_peaks, _ = find_peaks(smooth_rms, height=vad_thresh, distance=max(1, int(0.12 / 0.015)))
    active_dur = max(float(np.sum(speech_mask) * (hop / sample_rate)), 0.5)
    syllable_rate = float(len(syl_peaks) / active_dur)

    p95_rms = float(np.percentile(rms, 95))
    p10_rms = max(float(np.percentile(rms, 10)), 1e-5)
    dyn_range_db = float(20.0 * np.log10(max(p95_rms, 1e-5) / p10_rms))

    feats = {
        "ac_voiced_ratio": round(float(np.mean(speech_mask)), 5),
        "ac_pause_count_per_min": round(float(len(pauses_s) / max(duration / 60.0, 0.05)), 4),
        "ac_pause_mean_s": round(float(np.mean(pauses_s)) if pauses_s else 0.0, 4),
        "ac_pause_max_s": round(float(np.max(pauses_s)) if pauses_s else 0.0, 4),
        "ac_initial_latency_s": round(initial_latency, 4),
        "ac_f0_mean_hz": round(f0_mean, 3),
        "ac_f0_std_hz": round(f0_std, 3),
        "ac_f0_iqr_hz": round(f0_iqr, 3),
        "ac_f0_slope_hz_per_s": round(f0_slope, 4),
        "ac_f0_half_delta_hz": round(f0_half_delta, 3),
        "ac_jitter_rel": round(jitter_rel, 5),
        "ac_shimmer_rel": round(shimmer_rel, 5),
        "ac_rms_mean": round(float(np.mean(rms)), 5),
        "ac_rms_std": round(float(np.std(rms)), 5),
        "ac_rms_dynamic_range_db": round(dyn_range_db, 3),
        "ac_syllable_rate_hz": round(syllable_rate, 4),
        "ac_spectral_centroid_hz": round(float(np.mean(centroid[speech_mask])) if np.any(speech_mask) else 0.0, 2),
        "ac_zcr_mean": round(float(np.mean(zcr[speech_mask])) if np.any(speech_mask) else 0.0, 5),
    }

    # Detect Top-K sharpest prosodic ruptures (pitch spikes, long hesitation pauses, energy surges)
    spikes: list[AcousticSpike] = []
    if voiced_f0.size >= 8 and f0_std > 5.0:
        z_f0 = (voiced_f0 - f0_mean) / f0_std
        idx_max = int(np.argmax(np.abs(z_f0)))
        if abs(float(z_f0[idx_max])) >= 2.1:
            tp = float(voiced_times[idx_max])
            spikes.append(
                AcousticSpike(
                    start_s=round(max(0.0, tp - 0.6), 3),
                    end_s=round(min(duration, tp + 0.6), 3),
                    channel="pitch_rupture",
                    peak_z=round(abs(float(z_f0[idx_max])), 3),
                    detail=f"F0 jumped to {voiced_f0[idx_max]:.0f}Hz vs speaker mean {f0_mean:.0f}Hz",
                )
            )
    for ps, pe in sorted(pause_windows, key=lambda x: -(x[1] - x[0]))[:2]:
        if pe - ps >= 0.45:
            spikes.append(
                AcousticSpike(
                    start_s=round(max(0.0, ps - 0.3), 3),
                    end_s=round(min(duration, pe + 0.5), 3),
                    channel="hesitation_pause",
                    peak_z=round(min(5.0, (pe - ps) / 0.25), 3),
                    detail=f"Mid-utterance pause of {pe - ps:.2f}s before resuming speech",
                )
            )
    spikes.sort(key=lambda s: -s.peak_z)

    # Downsample curves slightly for compact storage (~5 Hz)
    ds_step = max(1, n_frames // max(1, int(duration * 5)))
    return AcousticProsodyResult(
        duration_seconds=round(duration, 4),
        has_audio=True,
        frame_times=[round(float(x), 3) for x in times[::ds_step]],
        rms_curve=[round(float(x), 5) for x in rms[::ds_step]],
        f0_curve=[round(float(x), 2) for x in f0[::ds_step]],
        summary_features=feats,
        spikes=spikes[:4],
    )
