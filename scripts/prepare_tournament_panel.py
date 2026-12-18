"""Build the balanced 36-clip cross-domain + zero-contamination + stress tournament panel and blind-stage batches."""

from __future__ import annotations

import json
import os
from pathlib import Path

from veritas.astra.blind_staging import cleanup_blind_root, stage_blinded_batch
from veritas.config import MANIFESTS_DIR, REPORTS_DIR
from veritas.contenders.b1_classical import Baseline1ClassicalAV
from veritas.eval.datasets import load_all_manifests, save_manifest


SCRATCH_DIR = Path(os.environ.get("VERITAS_SCRATCH_DIR", str(Path.home() / ".agent-scratch" / "veritas")))


def chunk(lst: list, size: int) -> list[list]:
    return [lst[i : i + size] for i in range(0, len(lst), size)]


def main() -> None:
    SCRATCH_DIR.mkdir(parents=True, exist_ok=True)
    clips = load_all_manifests(MANIFESTS_DIR)
    for c in clips:
        if c.label == 0 and "high_stakes_courtroom_stress" in c.confounder_tags:
            c.tier = "tier_c_hard_negative"

    print(f"Full corpus: {len(clips)} clips, {len({c.speaker_id for c in clips})} speakers")

    # 1. Balanced 36-clip / 24-speaker tournament panel (17 deceptive, 19 truthful)
    tier_b = [c for c in clips if c.dataset == "post_cutoff_2026_bluff"]
    tb_lies = [c for c in tier_b if c.label == 1]  # all 10 Tier B lies
    tb_truth_by_spk: dict[str, list] = {}
    for c in tier_b:
        if c.label == 0:
            tb_truth_by_spk.setdefault(c.speaker_id, []).append(c)
    tb_truths = []
    for spk in sorted(tb_truth_by_spk.keys()):
        tb_truths.append(tb_truth_by_spk[spk][0])
    for spk in sorted(tb_truth_by_spk.keys()):
        if len(tb_truths) >= 12:
            break
        if len(tb_truth_by_spk[spk]) > 1:
            tb_truths.append(tb_truth_by_spk[spk][1])
    panel_b = tb_lies + tb_truths[:12]  # 22 Tier B post-cutoff clips (10L, 12T)

    # Real-Life Trial: 10 distinct speakers (5 lies + 5 Tier C stressed truthful defendants/victims)
    rlt = [c for c in clips if c.dataset == "real_life_trial"]
    rlt_lies, seen_spk = [], set()
    for c in rlt:
        if c.label == 1 and c.speaker_id not in seen_spk and c.duration_seconds <= 35.0:
            rlt_lies.append(c)
            seen_spk.add(c.speaker_id)
        if len(rlt_lies) == 5:
            break
    rlt_stress = []
    for c in rlt:
        if c.tier == "tier_c_hard_negative" and c.speaker_id not in seen_spk and c.duration_seconds <= 35.0:
            rlt_stress.append(c)
            seen_spk.add(c.speaker_id)
        if len(rlt_stress) == 5:
            break

    # Box of Lies pre-cutoff: 4 clips (2 truths, 2 lies) across distinct speakers
    bol = [c for c in clips if c.dataset == "box_of_lies"]
    bol_sel, bol_spk = [], set()
    for target_lbl in (0, 1, 0, 1):
        for c in bol:
            if c.label == target_lbl and c.clip_id not in {x.clip_id for x in bol_sel} and c.duration_seconds <= 30.0:
                if c.speaker_id not in bol_spk or len(bol_sel) >= 3:
                    bol_sel.append(c)
                    bol_spk.add(c.speaker_id)
                    break

    panel = panel_b + rlt_lies + rlt_stress + bol_sel
    print(
        f"Tournament panel: {len(panel)} clips | {len({c.speaker_id for c in panel})} unique speakers | "
        f"truth={sum(1 for c in panel if c.label==0)}, lie={sum(1 for c in panel if c.label==1)} | "
        f"tier_b={sum(1 for c in panel if c.tier=='tier_b_post_cutoff')}, "
        f"tier_c_stress={sum(1 for c in panel if c.tier=='tier_c_hard_negative')}"
    )

    save_manifest(panel, REPORTS_DIR / "tournament_panel_36.json")

    # 2. Extract/cache local MediaPipe+Prosody features for all 175 clips and run Baseline 1
    b1_full = Baseline1ClassicalAV(n_splits=5, target_fps=8.0, eval_mode="speaker_disjoint")
    b1_full_preds = b1_full.predict_batch(clips)
    (REPORTS_DIR / "b1_full_175_raw.json").write_text(
        json.dumps([p.model_dump() for p in b1_full_preds], indent=2), encoding="utf-8"
    )
    panel_ids = {c.clip_id for c in panel}
    b1_panel_preds = [p for p in b1_full_preds if p.clip_id in panel_ids]
    (REPORTS_DIR / "b1_panel_36_raw.json").write_text(
        json.dumps([p.model_dump() for p in b1_panel_preds], indent=2), encoding="utf-8"
    )
    print(f"Baseline 1 scored across all {len(clips)} clips (matched 36-clip panel saved).")

    # 3. Stage cheat-proof blinded batches with distinct salts per contender
    cleanup_blind_root()
    staging_index: dict[str, dict] = {}

    pre_cutoff = [c for c in panel if c.tier != "tier_b_post_cutoff"]
    sdir, bmap, _ = stage_blinded_batch(pre_cutoff, "mem_audit", salt="mem2026", include_video=False)
    staging_index["mem_audit"] = {"dir": str(sdir), "map": {k: v.clip_id for k, v in bmap.items()}}

    for idx, ch in enumerate(chunk(panel, 18), start=1):
        sdir, bmap, _ = stage_blinded_batch(ch, f"b0_chunk{idx}", salt=f"b0s{idx}", include_video=False)
        staging_index[f"b0_chunk{idx}"] = {"dir": str(sdir), "map": {k: v.clip_id for k, v in bmap.items()}}

    for idx, ch in enumerate(chunk(panel, 6), start=1):
        sdir, bmap, _ = stage_blinded_batch(ch, f"c1_chunk{idx}", salt=f"c1s{idx}", include_video=True, include_telemetry=False)
        staging_index[f"c1_chunk{idx}"] = {"dir": str(sdir), "map": {k: v.clip_id for k, v in bmap.items()}}

    for idx, ch in enumerate(chunk(panel, 6), start=1):
        sdir, bmap, _ = stage_blinded_batch(ch, f"c2_chunk{idx}", salt=f"c2s{idx}", include_video=True, include_telemetry=False)
        staging_index[f"c2_chunk{idx}"] = {"dir": str(sdir), "map": {k: v.clip_id for k, v in bmap.items()}}

    for idx, ch in enumerate(chunk(panel, 6), start=1):
        sdir, bmap, _ = stage_blinded_batch(ch, f"c3_chunk{idx}", salt=f"c3s{idx}", include_video=True, include_telemetry=True)
        staging_index[f"c3_chunk{idx}"] = {"dir": str(sdir), "map": {k: v.clip_id for k, v in bmap.items()}}

    (SCRATCH_DIR / "staging_index.json").write_text(json.dumps(staging_index, indent=2), encoding="utf-8")
    print(f"Staged {len(staging_index)} blinded scratch batches cleanly -> {SCRATCH_DIR / 'staging_index.json'}")


if __name__ == "__main__":
    main()
