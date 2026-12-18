"""Prepare the VERITAS v4 Tactical Behavior Assessment (TBA) 5-Second Stimulus-Cluster experiment.

Controlled A/B on the exact same n = 53 strictly post-May 2026 (zero-contamination)
*The Traitors* Roundtable clips (30 Traitor lies / 23 Faithful truths across 10 unseen speakers),
each paired with its verified Episode 1 pre-role-assignment neutral baseline:
  - v2 control (unlabeled sibling baseline, global stress cues): 0.5529 cal / 0.5812 raw AUROC
  - v3 Stage 1 (verified neutral baseline, global cues):        0.6152 cal / 0.6145 raw AUROC
  - v4 treatment (verified neutral baseline + Philip Houston / BIA Tactical Behavior Assessment:
      1. Stimulus-Response Timing (anchor exact t0 of accusation/question/key claim trigger)
      2. 5-Second Onset Rule (discount non-anchored global nervousness outside [t0, t0 + 5.0s])
      3. Cluster Rule (>= 2 independent indicators inside the same 5s window before flagging)
      4. Verbal-First Conveying-vs-Convincing + Non-Answer / Exclusion Qualifier / Pronoun Distancing
      5. Aldert Vrij Verifiability Ratio (concrete checkable specifics vs vague evasion)
      6. Direct Multimodal Scoring (NO video-blind text-only Stage-2 overwrite!)
      7. Surgical Follow-Up Elicitation Question per clip)
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import Any

from veritas.astra.blind_staging import make_blind_id, sanitize_telemetry_digest
from veritas.config import DATA_DIR, MANIFESTS_DIR
from veritas.eval.datasets import load_manifest
from veritas.eval.intake import compute_within_subject_delta_digest
from veritas.features.baseline_delta import extract_or_load_multimodal_features
from veritas.schemas import ClipRecord

SCRATCH_DIR = Path(
    os.environ.get("VERITAS_V4_SCRATCH", str(Path.home() / ".agent-scratch" / "veritas_v4_tba"))
)
V4_SALT = "veritas_v4_tba_five_second_cluster_20261218"
CUTOFF_DATE = "2026-05-18"


def _chunk(lst: list, size: int) -> list[list]:
    return [lst[i : i + size] for i in range(0, len(lst), size)]


def main() -> None:
    if SCRATCH_DIR.exists():
        shutil.rmtree(SCRATCH_DIR)
    SCRATCH_DIR.mkdir(parents=True, exist_ok=True)

    panel = sorted(
        load_manifest(MANIFESTS_DIR / "post_cutoff_tier_b.json"),
        key=lambda c: (c.speaker_id, c.clip_id),
    )
    raw_baselines = json.loads((DATA_DIR / "v3_neutral_baselines.json").read_text(encoding="utf-8"))

    baseline_clips: dict[str, ClipRecord] = {}
    for b in raw_baselines:
        sp = b["speaker_id"]
        vpath = Path(b["video_path"])
        if not vpath.is_file():
            raise FileNotFoundError(f"Missing neutral baseline video: {vpath}")
        baseline_clips[sp] = ClipRecord(
            clip_id=f"v4_neutral_base_{sp}",
            dataset="post_cutoff_2026_traitors_neutral_baseline",
            tier="tier_b_post_cutoff",
            label=0,
            video_path=str(vpath.resolve()),
            duration_seconds=float(b["duration_seconds"]),
            domain="high_stakes_traitors_pregame_neutral",
            speaker_id=sp,
            source_url=b.get("source_url", ""),
            source_date=b.get("event_date", "2026-09-21"),
            notes="Verified pre-role-assignment Episode 1 neutral introduction.",
        )

    matched_targets = [c for c in panel if c.speaker_id in baseline_clips]
    for c in matched_targets:
        if c.memorization_quarantined or not c.source_date or c.source_date <= CUTOFF_DATE:
            raise ValueError(f"Contamination check failed on {c.clip_id}")
        if not Path(c.video_path).is_file():
            raise FileNotFoundError(f"Missing target clip: {c.video_path}")

    n_lies = sum(c.label == 1 for c in matched_targets)
    n_truths = sum(c.label == 0 for c in matched_targets)
    print(
        f"VERITAS v4 TBA COHORT: n={len(matched_targets)} "
        f"(Traitor Lies={n_lies}, Faithful Truths={n_truths}, speakers={len(baseline_clips)})"
    )

    base_bundles = {sp: extract_or_load_multimodal_features(bc) for sp, bc in baseline_clips.items()}
    chunks = _chunk(matched_targets, 9)  # 6 balanced blinded batches

    index: dict[str, Any] = {
        "salt": V4_SALT,
        "n_clips": len(matched_targets),
        "n_lies": n_lies,
        "n_truths": n_truths,
        "n_speakers": len(baseline_clips),
        "target_clip_ids": [c.clip_id for c in matched_targets],
        "batches": [],
    }

    for idx, batch_clips in enumerate(chunks, start=1):
        bname = f"v4_tba_{idx:02d}"
        sdir = SCRATCH_DIR / "stage1" / bname
        sdir.mkdir(parents=True, exist_ok=True)
        items = []
        blind_to_clip: dict[str, str] = {}
        deltas_by_blind: dict[str, dict[str, float]] = {}

        for clip in batch_clips:
            bid = make_blind_id(clip.clip_id, V4_SALT)
            ref_clip = baseline_clips[clip.speaker_id]
            ref_bid = make_blind_id(ref_clip.clip_id, V4_SALT)

            shutil.copy2(clip.video_path, sdir / f"{bid}.mp4")
            if not (sdir / f"{ref_bid}.mp4").exists():
                shutil.copy2(ref_clip.video_path, sdir / f"{ref_bid}.mp4")

            target_bundle = extract_or_load_multimodal_features(clip)
            ref_bundle = base_bundles[clip.speaker_id]
            deltas, digest = compute_within_subject_delta_digest(
                target_bundle=target_bundle,
                reference_bundles=[ref_bundle],
                target_blind_id=bid,
                reference_label=ref_bid,
            )
            deltas_by_blind[bid] = deltas
            blind_to_clip[bid] = clip.clip_id

            items.append(
                {
                    "blind_id": bid,
                    "domain": clip.domain,
                    "duration_seconds": round(clip.duration_seconds, 2),
                    "intake_status": "ELIGIBLE_WITH_BASELINE",
                    "video_file": f"{bid}.mp4",
                    "reference_video_file": f"{ref_bid}.mp4",
                    "reference_type": "verified_pre_game_neutral_baseline",
                    "reference_duration_seconds": round(ref_clip.duration_seconds, 2),
                    "local_telemetry": sanitize_telemetry_digest(
                        target_bundle.telemetry_digest, clip.clip_id, bid
                    ),
                    "within_subject_delta_digest": sanitize_telemetry_digest(
                        digest, clip.clip_id, bid
                    ),
                }
            )

        (sdir / "paired_items.json").write_text(json.dumps(items, indent=2), encoding="utf-8")
        index["batches"].append(
            {
                "batch_name": bname,
                "stage_dir": str(sdir),
                "n_clips": len(items),
                "blind_to_clip_id": blind_to_clip,
                "deltas_by_blind": deltas_by_blind,
            }
        )
        print(f"  Staged {bname}: {len(items)} clips -> {sdir}")

    (SCRATCH_DIR / "v4_staging_index.json").write_text(json.dumps(index, indent=2), encoding="utf-8")
    print(f"Ready: {len(chunks)} blinded v4 TBA batches staged under {SCRATCH_DIR}")


if __name__ == "__main__":
    main()
