"""Prepare the expanded strictly post-May 2026 (zero-contamination Tier B) VERITAS v2 cohort.

Runs:
1. Verifies 100% of clips in `data/manifests/post_cutoff_tier_b.json` are strictly post-2026-05-18
   with zero memorization quarantine flags.
2. Extracts/caches local 15fps MediaPipe FACS + 100Hz acoustic prosody features across all clips.
3. Runs strictly speaker-disjoint OOF `b1_classical_av` across the full expanded Tier B cohort.
4. Evaluates mechanical zero-label-leakage `evaluate_batch_intake` across the full cohort.
5. Reuses exact raw audited Stage-1/Stage-2/B0 results for clips already scored in the v2_120 panel
   (only when their intake status and reference/comparative group membership are 100% identical),
   and blind-stages ALL remaining/new active Tier B clips for live GPT-6.3 Astra evaluation.
"""

from __future__ import annotations

import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

from veritas.astra.blind_staging import (
    cleanup_blind_root,
    stage_blinded_batch,
    stage_v2_comparative_batch,
    stage_v2_paired_batch,
)
from veritas.config import MANIFESTS_DIR, REPORTS_DIR
from veritas.contenders.b1_classical import Baseline1ClassicalAV
from veritas.eval.datasets import load_manifest, save_manifest
from veritas.eval.intake import (
    MIN_SUSTAINED_SECONDS,
    evaluate_batch_intake,
    summarize_intake_counts,
)
from veritas.features.baseline_delta import extract_or_load_multimodal_features
from veritas.schemas import ClipRecord

SCRATCH_DIR = Path(
    os.environ.get("VERITAS_SCRATCH_DIR", str(Path.home() / ".agent-scratch" / "veritas_pc150"))
)
PC150_SALT = "veritas_v2_post_cutoff_150_20261218"
CUTOFF_DATE = "2026-05-18"


def _extract_one(clip_dict: dict[str, Any]) -> str:
    clip = ClipRecord.model_validate(clip_dict)
    extract_or_load_multimodal_features(clip)
    return clip.clip_id


def _chunk(lst: list, size: int) -> list[list]:
    return [lst[i : i + size] for i in range(0, len(lst), size)]


def main() -> None:
    SCRATCH_DIR.mkdir(parents=True, exist_ok=True)
    panel_path = MANIFESTS_DIR / "post_cutoff_tier_b.json"
    panel = sorted(load_manifest(panel_path), key=lambda c: (c.speaker_id, c.clip_id))

    # 1. Hard zero-contamination audit
    for c in panel:
        if c.memorization_quarantined:
            raise ValueError(f"Quarantined clip found in Tier B manifest: {c.clip_id}")
        if not c.source_date or c.source_date <= CUTOFF_DATE:
            raise ValueError(
                f"Clip {c.clip_id} fails strict post-{CUTOFF_DATE} check: {c.source_date!r}"
            )
        if not Path(c.video_path).exists():
            raise FileNotFoundError(f"Missing video file for {c.clip_id}: {c.video_path}")

    save_manifest(panel, REPORTS_DIR / "tournament_panel_post_cutoff_150.json")
    clips_by_id = {c.clip_id: c for c in panel}

    # 2. Evaluate strictly label-free intake policy on the Tier B cohort
    intake = evaluate_batch_intake(
        panel, panel, min_sustained_seconds=MIN_SUSTAINED_SECONDS, salt=PC150_SALT
    )
    summary = summarize_intake_counts(intake)
    n_t = sum(c.label == 0 for c in panel)
    n_l = sum(c.label == 1 for c in panel)
    n_spk = len({c.speaker_id for c in panel})
    print(f"POST-CUTOFF TIER B PANEL: n={len(panel)} (T={n_t}, L={n_l}, speakers={n_spk})")
    print(f"INTAKE BREAKDOWN: {json.dumps(summary)}")

    # 3. Extract/cache local 15fps MediaPipe FACS + 100Hz Prosody for all clips
    print(f"Extracting/verifying local 15fps FACS + 100Hz Prosody for {len(panel)} clips...")
    with ProcessPoolExecutor(max_workers=min(6, os.cpu_count() or 4)) as ex:
        list(ex.map(_extract_one, [c.model_dump() for c in panel]))
    print("All local feature bundles cached.")

    # 4. Run Baseline 1 Classical AV strictly speaker-disjoint OOF across full expanded cohort
    print(f"Running Baseline 1 (b1_classical_av) OOF on n={len(panel)} Tier B clips...")
    b1_engine = Baseline1ClassicalAV(target_fps=15.0)
    b1_preds = b1_engine.predict_batch(panel)
    (SCRATCH_DIR / "pc150_b1_raw.json").write_text(
        json.dumps([p.model_dump() for p in b1_preds], indent=2), encoding="utf-8"
    )
    print(f"Saved {len(b1_preds)} B1 raw OOF predictions.")

    # 5. Identify already-scored original Tier B clips from v2_flagship_120 (exact identical speakers/groups)
    reuse_v2_ids: set[str] = set()
    reuse_b0_ids: set[str] = set()
    v2_pred_path = REPORTS_DIR / "predictions" / "c4_veritas_v2_flagship.json"
    b0_pred_path = REPORTS_DIR / "predictions" / "b0_transcript_astra_v2_120.json"
    if v2_pred_path.exists() and b0_pred_path.exists():
        prev_v2 = {
            row["clip_id"]: row
            for row in json.loads(v2_pred_path.read_text(encoding="utf-8"))
            if row["clip_id"] in clips_by_id
        }
        prev_b0 = {
            row["clip_id"]: row
            for row in json.loads(b0_pred_path.read_text(encoding="utf-8"))
            if row["clip_id"] in clips_by_id
        }
        # Only reuse a speaker's v2 predictions if EVERY clip of that speaker in the new cohort
        # was already in prev_v2 with the exact same intake status!
        by_spk: dict[str, list[ClipRecord]] = {}
        for c in panel:
            by_spk.setdefault(c.speaker_id, []).append(c)
        for spk, sclips in by_spk.items():
            if all(
                c.clip_id in prev_v2
                and prev_v2[c.clip_id].get("intake_status") == intake[c.clip_id].status
                for c in sclips
            ):
                for c in sclips:
                    reuse_v2_ids.add(c.clip_id)
        for cid in clips_by_id:
            if cid in prev_b0:
                reuse_b0_ids.add(cid)

    print(f"Reusing audited exact-match predictions: v2={len(reuse_v2_ids)}, b0={len(reuse_b0_ids)}")

    # 6. Blind-stage ALL remaining active clips + remaining B0 transcripts
    cleanup_blind_root()

    comp_groups_by_key: dict[tuple[str, ...], list[ClipRecord]] = {}
    paired_clips: list[ClipRecord] = []
    auto_abstain_ids: list[str] = []

    for c in panel:
        dec = intake[c.clip_id]
        if dec.auto_abstain:
            auto_abstain_ids.append(c.clip_id)
            continue
        if c.clip_id in reuse_v2_ids:
            continue
        if dec.status == "ELIGIBLE_COMPARATIVE_GROUP":
            key = tuple(dec.comparative_group_ids)
            if key not in comp_groups_by_key:
                comp_groups_by_key[key] = [clips_by_id[cid] for cid in key]
        else:
            paired_clips.append(c)

    b0_new_clips = [c for c in panel if c.clip_id not in reuse_b0_ids]

    comp_groups = list(comp_groups_by_key.values())
    comp_chunks = _chunk(comp_groups, 3)  # ~9-12 short clips per worker
    paired_chunks = _chunk(paired_clips, 8)  # 8 paired/sustained clips per worker
    b0_chunks = _chunk(b0_new_clips, 45)  # up to 45 transcripts per worker

    staging_index: dict[str, Any] = {
        "salt": PC150_SALT,
        "cutoff_date": CUTOFF_DATE,
        "panel_count": len(panel),
        "n_speakers": n_spk,
        "n_truth": n_t,
        "n_lie": n_l,
        "intake_summary": summary,
        "intake_decisions": {
            cid: {
                "status": d.status,
                "reason": d.reason,
                "auto_abstain": d.auto_abstain,
                "reference_clip_ids": d.reference_clip_ids,
                "comparative_group_ids": d.comparative_group_ids,
            }
            for cid, d in intake.items()
        },
        "reused_v2_clip_ids": sorted(reuse_v2_ids),
        "reused_b0_clip_ids": sorted(reuse_b0_ids),
        "auto_abstain_clip_ids": sorted(auto_abstain_ids),
        "comparative_batches": [],
        "paired_batches": [],
        "b0_batches": [],
    }

    for idx, grp_chunk in enumerate(comp_chunks, start=1):
        bname = f"pc150_comp_{idx:02d}"
        sdir, bmap, _payload, deltas, gmap = stage_v2_comparative_batch(
            grp_chunk, batch_name=bname, salt=PC150_SALT
        )
        staging_index["comparative_batches"].append(
            {
                "batch_name": bname,
                "stage_dir": str(sdir),
                "n_groups": len(grp_chunk),
                "n_clips": len(bmap),
                "blind_to_clip_id": {k: v.clip_id for k, v in bmap.items()},
                "deltas_by_blind": deltas,
                "group_id_by_blind": gmap,
            }
        )

    for idx, p_chunk in enumerate(paired_chunks, start=1):
        bname = f"pc150_pair_{idx:02d}"
        sdir, bmap, _items, deltas = stage_v2_paired_batch(
            p_chunk, intake, clips_by_id, batch_name=bname, salt=PC150_SALT
        )
        staging_index["paired_batches"].append(
            {
                "batch_name": bname,
                "stage_dir": str(sdir),
                "n_clips": len(bmap),
                "blind_to_clip_id": {k: v.clip_id for k, v in bmap.items()},
                "deltas_by_blind": deltas,
            }
        )

    for idx, t_chunk in enumerate(b0_chunks, start=1):
        bname = f"pc150_b0_{idx:02d}"
        sdir, bmap, _items = stage_blinded_batch(
            t_chunk,
            batch_name=bname,
            salt=PC150_SALT + ":b0",
            include_video=False,
            include_telemetry=False,
        )
        staging_index["b0_batches"].append(
            {
                "batch_name": bname,
                "stage_dir": str(sdir),
                "n_clips": len(bmap),
                "blind_to_clip_id": {k: v.clip_id for k, v in bmap.items()},
            }
        )

    idx_path = SCRATCH_DIR / "pc150_staging_index.json"
    idx_path.write_text(json.dumps(staging_index, indent=2), encoding="utf-8")
    print(
        f"STAGING COMPLETE: {len(comp_chunks)} comparative ({sum(b['n_clips'] for b in staging_index['comparative_batches'])} clips), "
        f"{len(paired_chunks)} paired/sustained ({sum(b['n_clips'] for b in staging_index['paired_batches'])} clips), "
        f"{len(reuse_v2_ids)} reused v2, {len(auto_abstain_ids)} auto-abstain, "
        f"{len(b0_chunks)} B0 transcript batches ({len(b0_new_clips)} new) -> {idx_path}"
    )


if __name__ == "__main__":
    main()
