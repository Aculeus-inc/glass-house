"""Dataset manifest loaders and standardized adapters for VERITAS benchmarks.

Supports:
- Real-Life Trial Dataset (UMich LIT group)
- DOLOS Dataset (NTU ROSE Lab / Would I Lie to You?)
- Tier B Post-2026-05-18 Zero-Contamination Corpus
- Tier C Hard-Negative Confounder Stress Suite
- DUA-gated plug-in adapters for MU3D and Bag-of-Lies
"""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from typing import Optional

from veritas.astra.client_video import probe_video_metadata
from veritas.config import MANIFESTS_DIR, PROJECT_ROOT
from veritas.eval.splits import validate_manifest_integrity
from veritas.schemas import ClipRecord


def save_manifest(clips: list[ClipRecord], path: Path) -> Path:
    validate_manifest_integrity(clips)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = []
    for c in clips:
        d = c.model_dump()
        try:
            rel = Path(d["video_path"]).resolve().relative_to(PROJECT_ROOT.resolve())
            d["video_path"] = rel.as_posix()
        except Exception:
            pass
        payload.append(d)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


_TIER_ALIASES = {
    "tier_a_primary_record": "tier_b_post_cutoff",
    "tier_b_corporate": "tier_b_post_cutoff",
}


def load_manifest(path: Path) -> list[ClipRecord]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    clips: list[ClipRecord] = []
    for item in raw:
        item = dict(item)
        vp = Path(item["video_path"])
        if not vp.is_absolute():
            item["video_path"] = str((PROJECT_ROOT / vp).resolve())
        item.setdefault("dataset", path.stem)
        item.setdefault("domain", item.get("source_type") or "interview_statement")
        if item.get("tier") in _TIER_ALIASES:
            item["tier"] = _TIER_ALIASES[item["tier"]]
        clips.append(ClipRecord.model_validate(item))
    validate_manifest_integrity(clips)
    return clips


def load_all_manifests(manifest_dir: Path = MANIFESTS_DIR) -> list[ClipRecord]:
    clips: list[ClipRecord] = []
    if not manifest_dir.exists():
        return clips
    for mf in sorted(manifest_dir.glob("*.json")):
        if mf.name == "combined_manifest.json":
            continue
        clips.extend(load_manifest(mf))
    if clips:
        validate_manifest_integrity(clips)
    return clips


def parse_real_life_trial_dir(root_dir: Path) -> list[ClipRecord]:
    """Parse extracted University of Michigan Real-Life Trial dataset directory into ClipRecords.

    Standard structure:
      Clips/Deceptive/trial_lie_001.mp4
      Clips/Truthful/trial_truth_001.mp4
      Transcription/Deceptive/trial_lie_001.txt
      Transcription/Truthful/trial_truth_001.txt
    Also infers speaker_id conservatively (or maps via optional speaker_map.csv if present).
    """
    clips_dir = root_dir / "Clips"
    if not clips_dir.exists():
        # Handle nested extracted folder
        candidates = list(root_dir.glob("**/Clips"))
        if not candidates:
            raise FileNotFoundError(f"Could not find Clips/ directory under {root_dir}")
        clips_dir = candidates[0]
        root_dir = clips_dir.parent

    trans_dir = root_dir / "Transcription"
    speaker_map: dict[str, str] = {}
    map_file = root_dir / "speaker_map.csv"
    if map_file.exists():
        with map_file.open("r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                speaker_map[row["clip_id"]] = row["speaker_id"]

    records: list[ClipRecord] = []
    for sub, label in (("Truthful", 0), ("Deceptive", 1)):
        folder = clips_dir / sub
        if not folder.exists():
            continue
        for vid in sorted(folder.glob("*.mp4")):
            clip_id = f"rlt_{vid.stem}"
            meta = probe_video_metadata(vid)
            transcript: Optional[str] = None
            tfile = trans_dir / sub / f"{vid.stem}.txt"
            if tfile.exists():
                transcript = tfile.read_text(encoding="utf-8", errors="ignore").strip()
            # Use provided speaker map or group by trial clip stem cleanly
            spk = speaker_map.get(vid.stem, f"rlt_spk_{vid.stem}")
            records.append(
                ClipRecord(
                    clip_id=clip_id,
                    dataset="real_life_trial",
                    tier="tier_a_public",
                    domain="courtroom_testimony",
                    speaker_id=spk,
                    label=label,
                    video_path=str(vid.resolve()),
                    duration_seconds=meta.duration_seconds,
                    transcript=transcript,
                    source_date="2015-11-01",
                    notes="UMich Real-Life Trial dataset (pre-cutoff; requires memorization audit).",
                )
            )
    return records


def parse_mu3d_dir(root_dir: Path) -> list[ClipRecord]:
    """Plug-in adapter for DUA-gated Miami University Deception Detection Database (MU3D).

    Expected filenames follow MU3D convention: `<Race><Gender><ID>_<Valence><Truth|Lie>.wmv|.mp4`
    e.g., `BF001_PT.mp4` (Black Female 001, Positive Truth) -> speaker_id = `mu3d_BF001`.
    """
    records: list[ClipRecord] = []
    pattern = re.compile(r"^([A-Z]{2}\d+)_([PN])([TL])$", re.IGNORECASE)
    for vid in sorted(list(root_dir.glob("**/*.mp4")) + list(root_dir.glob("**/*.wmv"))):
        m = pattern.match(vid.stem)
        if not m:
            continue
        spk_code, valence, veracity = m.groups()
        label = 0 if veracity.upper() == "T" else 1
        meta = probe_video_metadata(vid)
        records.append(
            ClipRecord(
                clip_id=f"mu3d_{vid.stem}",
                dataset="mu3d",
                tier="tier_a_public",
                domain="interpersonal_statement",
                speaker_id=f"mu3d_{spk_code.upper()}",
                label=label,
                video_path=str(vid.resolve()),
                duration_seconds=meta.duration_seconds,
                source_date="2019-01-01",
                confounder_tags=[f"valence_{valence.upper()}"],
            )
        )
    return records


def parse_bag_of_lies_dir(root_dir: Path, annotations_csv: Path) -> list[ClipRecord]:
    """Plug-in adapter for DUA-gated IIT Jodhpur Bag-of-Lies dataset."""
    records: list[ClipRecord] = []
    with annotations_csv.open("r", encoding="utf-8") as f:
        for idx, row in enumerate(csv.DictReader(f)):
            rel = row.get("video") or row.get("video_path") or ""
            vid = root_dir / rel
            if not vid.exists():
                continue
            truth_val = str(row.get("truth", row.get("label", ""))).strip().lower()
            label = 0 if truth_val in ("1", "true", "truth", "truthful") else 1
            spk = str(row.get("user", row.get("subject", f"subj_{idx}")))
            meta = probe_video_metadata(vid)
            records.append(
                ClipRecord(
                    clip_id=f"bol_{spk}_{idx:04d}",
                    dataset="bag_of_lies",
                    tier="tier_a_public",
                    domain="image_description_deception",
                    speaker_id=f"bol_{spk}",
                    label=label,
                    video_path=str(vid.resolve()),
                    duration_seconds=meta.duration_seconds,
                    source_date="2019-06-01",
                )
            )
    return records
