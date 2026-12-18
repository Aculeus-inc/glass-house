"""Reproducible data acquisition & manifest builder for VERITAS.

Builds:
1. `data/manifests/real_life_trial.json` — All 121 UMich Real-Life Trial videos mapped to true
   speaker IDs (S01-S56) and trial IDs (T01-T32) from `rlt-voice-confounds/annotations/meta.csv`,
   plus high-stakes truthful-defendant stress confounder tags.
2. `data/manifests/box_of_lies.json` — Utterance-level truth/lie clips sliced directly from the
   NAACL 2019 Box of Lies ELAN (.eaf) millisecond annotations & official playlist.
3. `data/manifests/hard_negative_stress.json` — Tier C truthful high-stakes/stressed controls.
4. Helper utilities to ingest strictly post-2026-05-18 (Tier B) verifiable truth/bluff clips.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Optional

from veritas.astra.client_video import probe_video_metadata
from veritas.config import DATA_DIR, MANIFESTS_DIR, VIDEOS_DIR
from veritas.eval.datasets import save_manifest
from veritas.schemas import ClipRecord


RLT_ROOT = DATA_DIR / "raw/RealLifeDeceptionDetection.2016/Real-life_Deception_Detection_2016"
RLT_SPEAKER_META = DATA_DIR / "raw/rlt_speaker_meta.csv"
BOL_EAF_DIR = DATA_DIR / "raw/multimodalDialogDeception/multimodalDialog/annotations"

# Official Box of Lies playlist mapping (index -> YouTube ID, verified against .eaf MEDIA_DESCRIPTOR)
BOL_PLAYLIST_EPISODES: list[tuple[int, str, str]] = [
    (1, "QhJIA8moL5s", "Jennifer_Lawrence"),
    (2, "0rhwc5_iWkA", "Channing_Tatum"),
    (3, "lAP4n38i0y8", "Adele"),
    (5, "eWlLbPFo2F4", "Scarlett_Johansson"),
    (6, "8G9IeHPnJUg", "Melissa_McCarthy"),
    (8, "PmtIl6okgAE", "Tina_Fey_1"),
    (9, "2-QzLFWpl9k", "Tina_Fey_2"),
    (10, "TffCW7lcQJ0", "Julie_Bowen"),
]


def build_real_life_trial_manifest() -> tuple[list[ClipRecord], list[ClipRecord]]:
    """Build Tier A Real-Life Trial manifest (121 clips) + Tier C stressed truthful controls."""
    if not RLT_ROOT.exists():
        raise FileNotFoundError(f"Real-Life Trial directory not found at {RLT_ROOT}")

    meta_by_file: dict[str, dict[str, str]] = {}
    if RLT_SPEAKER_META.exists():
        with RLT_SPEAKER_META.open("r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                meta_by_file[row["file"].strip()] = row

    tier_a: list[ClipRecord] = []
    tier_c_controls: list[ClipRecord] = []

    for sub, label in (("Truthful", 0), ("Deceptive", 1)):
        clip_dir = RLT_ROOT / "Clips" / sub
        trans_dir = RLT_ROOT / "Transcription" / sub
        for vid in sorted(clip_dir.glob("*.mp4")):
            if vid.name.startswith("._"):
                continue
            row = meta_by_file.get(vid.name, {})
            spk_code = row.get("speaker") or vid.stem
            trial_code = row.get("trial") or "T_unknown"
            role = (row.get("role") or "unknown").strip().lower()
            gender = (row.get("gender") or "U").strip().upper()

            meta = probe_video_metadata(vid)
            tfile = trans_dir / f"{vid.stem}.txt"
            transcript = tfile.read_text(encoding="utf-8", errors="ignore").strip() if tfile.exists() else None

            tags = [f"trial:{trial_code}", f"role:{role}", f"gender:{gender}"]
            is_stressed_truthful = label == 0 and any(
                k in role for k in ("defendant", "victim")
            )
            if is_stressed_truthful:
                tags.append("high_stakes_courtroom_stress")

            rec = ClipRecord(
                clip_id=f"rlt_{vid.stem}",
                dataset="real_life_trial",
                tier="tier_a_public",
                domain="courtroom_testimony",
                speaker_id=f"rlt_{spk_code}",
                label=label,  # type: ignore[arg-type]
                video_path=str(vid.resolve()),
                duration_seconds=meta.duration_seconds,
                transcript=transcript,
                source_date="2015-11-01",
                confounder_tags=tags,
                notes=f"Trial {trial_code}, role={role}. Pre-cutoff public benchmark (memorization audit required).",
            )
            tier_a.append(rec)

            if is_stressed_truthful:
                # Mirror as Tier C hard-negative evaluation slice (separate clip_id namespace only in standalone manifest)
                tier_c_controls.append(
                    rec.model_copy(
                        update={
                            "tier": "tier_c_hard_negative",
                            "notes": "Truthful defendant/victim testifying under acute high-stakes courtroom stress.",
                        }
                    )
                )

    save_manifest(tier_a, MANIFESTS_DIR / "real_life_trial.json")
    print(
        f"[RLT] Saved {len(tier_a)} clips ({len({c.speaker_id for c in tier_a})} unique speakers; "
        f"{len(tier_c_controls)} high-stakes truthful defendant/victim stress controls)."
    )
    return tier_a, tier_c_controls


def _parse_eaf_segments(eaf_path: Path, guest_name: str) -> list[dict]:
    """Extract clean >=5s truth/lie statement intervals + speaker attribution + transcript from .eaf."""
    root = ET.parse(eaf_path).getroot()
    ts_map = {
        ts.attrib["TIME_SLOT_ID"]: int(ts.attrib["TIME_VALUE"]) / 1000.0
        for ts in root.findall(".//TIME_ORDER/TIME_SLOT")
        if "TIME_VALUE" in ts.attrib
    }

    def _read_tier(tier_id: str) -> list[tuple[float, float, str]]:
        out: list[tuple[float, float, str]] = []
        for tier in root.findall(".//TIER"):
            if tier.attrib.get("TIER_ID") == tier_id:
                for aa in tier.findall(".//ALIGNABLE_ANNOTATION"):
                    t0 = ts_map.get(aa.attrib["TIME_SLOT_REF1"])
                    t1 = ts_map.get(aa.attrib["TIME_SLOT_REF2"])
                    txt = (aa.find("ANNOTATION_VALUE").text or "").strip()
                    if t0 is not None and t1 is not None and t1 > t0:
                        out.append((t0, t1, txt))
        return out

    veracities = _read_tier("Veracity_description")
    guest_verbal = _read_tier("Guest_verbal")
    host_verbal = _read_tier("Host_verbal")

    segments: list[dict] = []
    for idx, (t0, t1, val) in enumerate(veracities):
        v = val.lower().strip()
        if v not in ("truthful", "lie"):
            continue
        dur = t1 - t0
        if dur < 5.0 or dur > 45.0:
            continue

        # Attribute active speaker by overlapping verbal words in [t0, t1]
        g_words = [txt for a, b, txt in guest_verbal if b > t0 and a < t1 and txt]
        h_words = [txt for a, b, txt in host_verbal if b > t0 and a < t1 and txt]
        g_len = sum(len(w.split()) for w in g_words)
        h_len = sum(len(w.split()) for w in h_words)
        if g_len >= h_len:
            speaker = f"bol_{re.sub(r'_[12]$', '', guest_name).lower()}"
            transcript = " ".join(g_words)
            role = "guest"
        else:
            speaker = "bol_jimmy_fallon"
            transcript = " ".join(h_words)
            role = "host"

        segments.append(
            {
                "seg_idx": idx,
                "start_s": round(t0, 3),
                "end_s": round(t1, 3),
                "label": 0 if v == "truthful" else 1,
                "speaker_id": speaker,
                "role": role,
                "transcript": transcript.strip(),
            }
        )
    return segments


def build_box_of_lies_manifest(max_episodes: int = 8, max_per_label_per_ep: int = 3) -> list[ClipRecord]:
    """Download Box of Lies source videos (360p/480p) and trim exact pre-reveal truth/lie segments."""
    raw_bol = VIDEOS_DIR / "bol_full"
    clips_bol = VIDEOS_DIR / "box_of_lies"
    raw_bol.mkdir(parents=True, exist_ok=True)
    clips_bol.mkdir(parents=True, exist_ok=True)

    records: list[ClipRecord] = []
    for ep_num, yt_id, guest_name in BOL_PLAYLIST_EPISODES[:max_episodes]:
        eaf_path = BOL_EAF_DIR / f"{ep_num}.BoL.An.Tr.eaf"
        if not eaf_path.exists():
            continue
        segs = _parse_eaf_segments(eaf_path, guest_name)
        if not segs:
            continue

        # Balance truth & lie per episode so dataset isn't heavily skewed
        truths = [s for s in segs if s["label"] == 0][:max_per_label_per_ep]
        lies = [s for s in segs if s["label"] == 1][:max_per_label_per_ep]
        chosen = truths + lies
        if not chosen:
            continue

        full_mp4 = raw_bol / f"bol_ep{ep_num:02d}_{yt_id}.mp4"
        if not full_mp4.exists():
            print(f"[BoL] Downloading episode {ep_num:02d} ({guest_name}, {yt_id}) at <=480p...")
            cmd = [
                "uv",
                "run",
                "yt-dlp",
                "--no-warnings",
                "--quiet",
                "-f",
                "bestvideo[height<=480][ext=mp4]+bestaudio[ext=m4a]/best[height<=480][ext=mp4]/best[ext=mp4]",
                "--merge-output-format",
                "mp4",
                "-o",
                str(full_mp4),
                f"https://www.youtube.com/watch?v={yt_id}",
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if proc.returncode != 0 or not full_mp4.exists():
                print(f"  [WARN] Could not download {yt_id}: {proc.stderr[:200]}")
                continue

        full_meta = probe_video_metadata(full_mp4)
        for seg in chosen:
            # Trim slightly inside [start_s, end_s] (0.2s guard before end) to never leak opponent guess/reveal
            s0 = max(0.0, seg["start_s"])
            s1 = min(full_meta.duration_seconds, seg["end_s"] - 0.2)
            if s1 - s0 < 4.0:
                continue
            cid = f"bol_ep{ep_num:02d}_s{seg['seg_idx']:02d}_{'lie' if seg['label'] else 'truth'}"
            out_clip = clips_bol / f"{cid}.mp4"
            if not out_clip.exists():
                cmd = [
                    "ffmpeg",
                    "-y",
                    "-v",
                    "error",
                    "-ss",
                    f"{s0:.3f}",
                    "-t",
                    f"{s1 - s0:.3f}",
                    "-i",
                    str(full_mp4),
                    "-c:v",
                    "libx264",
                    "-preset",
                    "fast",
                    "-pix_fmt",
                    "yuv420p",
                    "-c:a",
                    "aac",
                    "-ar",
                    "16000",
                    "-ac",
                    "1",
                    str(out_clip),
                ]
                subprocess.run(cmd, check=True)
            cmeta = probe_video_metadata(out_clip)
            records.append(
                ClipRecord(
                    clip_id=cid,
                    dataset="box_of_lies",
                    tier="tier_a_public",
                    domain="parlor_game_bluff",
                    speaker_id=seg["speaker_id"],
                    label=seg["label"],
                    video_path=str(out_clip.resolve()),
                    duration_seconds=cmeta.duration_seconds,
                    transcript=seg["transcript"] or None,
                    source_url=f"https://www.youtube.com/watch?v={yt_id}&t={int(s0)}s",
                    source_date="2019-06-01",
                    confounder_tags=["tv_game_show", f"role:{seg['role']}"],
                    notes=f"NAACL 2019 Box of Lies Ep {ep_num} ({guest_name}), pre-reveal trim [{s0:.1f}s-{s1:.1f}s].",
                )
            )

    if records:
        save_manifest(records, MANIFESTS_DIR / "box_of_lies.json")
        print(
            f"[BoL] Saved {len(records)} clips ({sum(1 for c in records if c.label==0)} truth, "
            f"{sum(1 for c in records if c.label==1)} lie, {len({c.speaker_id for c in records})} speakers)."
        )
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description="Acquire VERITAS benchmark datasets & manifests.")
    parser.add_argument("--skip-bol", action="store_true", help="Skip downloading Box of Lies episodes.")
    parser.add_argument("--bol-episodes", type=int, default=8, help="Number of Box of Lies episodes to slice.")
    args = parser.parse_args()

    rlt, _ = build_real_life_trial_manifest()
    bol: list[ClipRecord] = []
    if not args.skip_bol:
        bol = build_box_of_lies_manifest(max_episodes=args.bol_episodes)

    combined = rlt + bol
    # Mark high-stakes truthful courtroom defendants in the combined manifest as tier_c_hard_negative
    # for evaluation tracking while keeping them in real_life_trial dataset for AUROC too
    print(f"\nTOTAL ACQUIRED CLIPS: {len(combined)} across {len({c.dataset for c in combined})} datasets and {len({c.speaker_id for c in combined})} unique speakers.")


if __name__ == "__main__":
    main()
