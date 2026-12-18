"""Prepare the balanced n=120 VERITAS v2 evaluation cohort, run local B1 classical baseline,
and blind-stage all GPT-6.3 Astra Stage-1 examiner + B0 transcript batches."""

from __future__ import annotations

import json
import os
from collections import defaultdict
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
from veritas.eval.datasets import load_all_manifests, load_manifest, save_manifest
from veritas.eval.intake import (
    MIN_SUSTAINED_SECONDS,
    evaluate_batch_intake,
    summarize_intake_counts,
)
from veritas.features.baseline_delta import extract_or_load_multimodal_features
from veritas.schemas import ClipRecord

SCRATCH_DIR = Path(
    os.environ.get("VERITAS_SCRATCH_DIR", str(Path.home() / ".agent-scratch" / "veritas"))
)
V2_SALT = "veritas_v2_flagship_120_20261218"


def _extract_one(clip_dict: dict[str, Any]) -> str:
    clip = ClipRecord.model_validate(clip_dict)
    extract_or_load_multimodal_features(clip)
    return clip.clip_id


def _chunk(lst: list, size: int) -> list[list]:
    return [lst[i : i + size] for i in range(0, len(lst), size)]


def main() -> None:
    SCRATCH_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Persist tier_c_hard_negative in real_life_trial.json for high-stakes courtroom stress controls
    rlt_path = MANIFESTS_DIR / "real_life_trial.json"
    rlt_clips = load_manifest(rlt_path)
    updated_stress = 0
    for c in rlt_clips:
        if c.label == 0 and "high_stakes_courtroom_stress" in c.confounder_tags:
            if c.tier != "tier_c_hard_negative":
                c.tier = "tier_c_hard_negative"
                updated_stress += 1
    if updated_stress:
        save_manifest(rlt_clips, rlt_path)
        print(f"Persisted tier_c_hard_negative on {updated_stress} courtroom stress clips.")

    corpus = load_all_manifests(MANIFESTS_DIR)
    uncontam = [c for c in corpus if not c.memorization_quarantined]
    corpus_by_id = {c.clip_id: c for c in uncontam}

    # Evaluate intake across the entire uncontaminated corpus (strictly label-free!)
    full_intake = evaluate_batch_intake(
        uncontam, uncontam, min_sustained_seconds=MIN_SUSTAINED_SECONDS, salt=V2_SALT
    )

    # Load v1 36-clip panel IDs so v2 includes 100% of v1's uncontaminated panel for paired comparison
    v1_panel_path = REPORTS_DIR / "tournament_panel_36.json"
    v1_ids: set[str] = set()
    if v1_panel_path.exists():
        v1_ids = {c.clip_id for c in load_manifest(v1_panel_path) if not c.memorization_quarantined}

    selected: dict[str, ClipRecord] = {}

    # A. 100% of strictly post-2026-05-18 Tier B zero-contamination clips (29)
    for c in uncontam:
        if c.dataset == "post_cutoff_2026_bluff":
            selected[c.clip_id] = c

    # B. 100% of Box of Lies clips (25)
    for c in uncontam:
        if c.dataset == "box_of_lies":
            selected[c.clip_id] = c

    # C. 100% of Tier C Stressed-Truthful courtroom controls (25)
    for c in uncontam:
        if c.tier == "tier_c_hard_negative":
            selected[c.clip_id] = c

    # D. 100% of isolated <15s single-clip auto-abstain clips (6)
    for c in uncontam:
        if full_intake[c.clip_id].auto_abstain:
            selected[c.clip_id] = c

    # E. All remaining v1 uncontaminated panel clips so v1 vs v2 paired DeLong is exact
    for cid in sorted(v1_ids):
        if cid in corpus_by_id and cid not in selected:
            selected[cid] = corpus_by_id[cid]

    # F. Fill to exact n=120 with balanced deceptive/truthful courtroom clips prioritizing speaker diversity
    cur_truth = sum(1 for c in selected.values() if c.label == 0)
    cur_lie = sum(1 for c in selected.values() if c.label == 1)
    target_n = 120
    target_each = target_n // 2  # 60 Truth, 60 Lie

    remaining_rlt_lies = [
        c
        for c in uncontam
        if c.dataset == "real_life_trial"
        and c.label == 1
        and c.clip_id not in selected
        and not full_intake[c.clip_id].auto_abstain
    ]
    remaining_rlt_truths = [
        c
        for c in uncontam
        if c.dataset == "real_life_trial"
        and c.label == 0
        and c.clip_id not in selected
        and not full_intake[c.clip_id].auto_abstain
    ]

    def _pick_speaker_diverse(pool: list[ClipRecord], need: int) -> list[ClipRecord]:
        if need <= 0:
            return []
        by_spk: dict[str, list[ClipRecord]] = defaultdict(list)
        for c in sorted(pool, key=lambda x: (-x.duration_seconds, x.clip_id)):
            by_spk[c.speaker_id].append(c)
        # Round-robin across unique speakers (preferring speakers not yet heavily represented)
        picked: list[ClipRecord] = []
        spk_order = sorted(
            by_spk.keys(),
            key=lambda s: (sum(1 for x in selected.values() if x.speaker_id == s), s),
        )
        while len(picked) < need:
            progressed = False
            for s in spk_order:
                if by_spk[s] and len(picked) < need:
                    picked.append(by_spk[s].pop(0))
                    progressed = True
            if not progressed:
                break
        return picked

    for c in _pick_speaker_diverse(remaining_rlt_lies, target_each - cur_lie):
        selected[c.clip_id] = c
    cur_truth = sum(1 for c in selected.values() if c.label == 0)
    for c in _pick_speaker_diverse(remaining_rlt_truths, target_each - cur_truth):
        selected[c.clip_id] = c

    panel = sorted(selected.values(), key=lambda c: (c.dataset, c.speaker_id, c.clip_id))
    assert len(panel) == 120, f"Expected 120 panel clips, got {len(panel)}"
    save_manifest(panel, REPORTS_DIR / "tournament_panel_v2_120.json")

    # Re-evaluate intake for panel clips against the full uncontaminated unlabeled corpus
    panel_intake = evaluate_batch_intake(
        panel, uncontam, min_sustained_seconds=MIN_SUSTAINED_SECONDS, salt=V2_SALT
    )
    summary = summarize_intake_counts(panel_intake)
    n_t = sum(c.label == 0 for c in panel)
    n_l = sum(c.label == 1 for c in panel)
    n_spk = len({c.speaker_id for c in panel})
    print(f"V2 PANEL SAVED: n={len(panel)} (T={n_t}, L={n_l}, speakers={n_spk})")
    print(f"INTAKE BREAKDOWN: {json.dumps(summary)}")

    # 2. Ensure local 15fps MediaPipe FACS + 100Hz Prosody feature cache exists for every panel & ref clip
    needed_ids = {c.clip_id for c in panel}
    for d in panel_intake.values():
        needed_ids.update(d.reference_clip_ids)
    needed_clips = [corpus_by_id[cid] for cid in sorted(needed_ids)]
    print(f"Verifying/extracting local FACS+Prosody features for {len(needed_clips)} clips...")
    with ProcessPoolExecutor(max_workers=min(6, os.cpu_count() or 4)) as ex:
        list(ex.map(_extract_one, [c.model_dump() for c in needed_clips]))
    print("All local feature bundles cached.")

    # 3. Run Baseline 1 Classical AV strictly speaker-disjoint OOF on the exact n=120 panel
    print("Running Baseline 1 (b1_classical_av) OOF on n=120 panel...")
    b1_engine = Baseline1ClassicalAV(target_fps=15.0)
    b1_preds = b1_engine.predict_batch(panel)
    (SCRATCH_DIR / "v2_b1_120_raw.json").write_text(
        json.dumps([p.model_dump() for p in b1_preds], indent=2), encoding="utf-8"
    )
    print(f"Saved {len(b1_preds)} B1 raw predictions.")

    # 4. Blind-stage all VERITAS v2 Stage-1 examiner batches + paired B0 transcript batches
    cleanup_blind_root()

    # 4a. Comparative group clips (deduplicated by speaker group)
    comp_groups_by_key: dict[tuple[str, ...], list[ClipRecord]] = {}
    paired_clips: list[ClipRecord] = []
    auto_abstain_ids: list[str] = []

    for c in panel:
        dec = panel_intake[c.clip_id]
        if dec.auto_abstain:
            auto_abstain_ids.append(c.clip_id)
        elif dec.status == "ELIGIBLE_COMPARATIVE_GROUP":
            key = tuple(dec.comparative_group_ids)
            if key not in comp_groups_by_key:
                comp_groups_by_key[key] = [corpus_by_id[cid] for cid in key]
        else:
            paired_clips.append(c)

    comp_groups = list(comp_groups_by_key.values())
    comp_chunks = _chunk(comp_groups, 3)  # 3 speakers (9 clips) per worker -> 3 workers

    # Partition paired_clips into ~6-clip chunks balanced across domains
    paired_chunks = _chunk(paired_clips, 6)  # ~15 workers for 87 clips

    # Partition all 120 clips into 3 text-only B0 transcript chunks (40 transcripts each)
    b0_chunks = _chunk(panel, 40)

    staging_index: dict[str, Any] = {
        "salt": V2_SALT,
        "panel_count": len(panel),
        "n_speakers": n_spk,
        "intake_summary": summary,
        "intake_decisions": {
            cid: {
                "status": d.status,
                "reason": d.reason,
                "auto_abstain": d.auto_abstain,
                "reference_clip_ids": d.reference_clip_ids,
                "comparative_group_ids": d.comparative_group_ids,
            }
            for cid, d in panel_intake.items()
        },
        "auto_abstain_clip_ids": auto_abstain_ids,
        "comparative_batches": [],
        "paired_batches": [],
        "b0_batches": [],
    }

    for idx, grp_chunk in enumerate(comp_chunks, start=1):
        bname = f"v2_comp_{idx:02d}"
        sdir, bmap, _payload, deltas, gmap = stage_v2_comparative_batch(
            grp_chunk, batch_name=bname, salt=V2_SALT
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
        bname = f"v2_pair_{idx:02d}"
        sdir, bmap, _items, deltas = stage_v2_paired_batch(
            p_chunk, panel_intake, corpus_by_id, batch_name=bname, salt=V2_SALT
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
        bname = f"v2_b0_{idx:02d}"
        sdir, bmap, _items = stage_blinded_batch(
            t_chunk, batch_name=bname, salt=V2_SALT + ":b0", include_video=False, include_telemetry=False
        )
        staging_index["b0_batches"].append(
            {
                "batch_name": bname,
                "stage_dir": str(sdir),
                "n_clips": len(bmap),
                "blind_to_clip_id": {k: v.clip_id for k, v in bmap.items()},
            }
        )

    idx_path = SCRATCH_DIR / "v2_staging_index.json"
    idx_path.write_text(json.dumps(staging_index, indent=2), encoding="utf-8")
    print(
        f"STAGING COMPLETE: {len(comp_chunks)} comparative batches ({sum(b['n_clips'] for b in staging_index['comparative_batches'])} clips), "
        f"{len(paired_chunks)} paired/sustained batches ({sum(b['n_clips'] for b in staging_index['paired_batches'])} clips), "
        f"{len(auto_abstain_ids)} auto-abstain clips, {len(b0_chunks)} B0 transcript batches -> {idx_path}"
    )


if __name__ == "__main__":
    main()
