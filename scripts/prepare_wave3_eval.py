"""Prepare the Wave 3 strictly post-May 18, 2026 Political & Corporate Q->A 4-way blinded ablation.

Stages opaque blind_id MP4s and 4 strictly isolated contender payloads under
C:\\Users\\jerem\\.agent-scratch\\wave3_blind\\ with ZERO ground-truth labels,
ZERO party tags, ZERO original filenames, and ZERO rationales exposed to workers:
  1. b0_wave3_transcript       — Transcript + question context ONLY (no video, no receipts)
  2. c5_wave3_direct_av        — Full Q->A video+audio directly (no TBA rubric, no receipts)
  3. c6_wave3_tba_only         — Full Q->A video+audio + 5-Second TBA Cluster + Conveying/Convincing (no receipts)
  4. c7_wave3_glasshouse_v5_sue — Full Glass House v5: Q->A video+audio + 5-Second TBA + Live SEC/USAspending/Hearing Receipts
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import Any

from veritas.astra.blind_staging import make_blind_id
from veritas.config import MANIFESTS_DIR, PROJECT_ROOT

MANIFEST_PATH = MANIFESTS_DIR / "wave3_civic_corporate_2026.json"
SCRATCH_DIR = Path(
    os.environ.get("VERITAS_WAVE3_SCRATCH", str(Path.home() / ".agent-scratch" / "wave3_blind"))
)
WAVE3_SALT = "glasshouse_wave3_civic_corporate_20261218"
CUTOFF_DATE = "2026-05-18"


def _chunk(items: list, size: int) -> list[list]:
    return [items[i : i + size] for i in range(0, len(items), size)]


def main() -> None:
    rows = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    if not rows:
        raise RuntimeError(f"Empty Wave 3 manifest: {MANIFEST_PATH}")

    # Strict cutoff & integrity guard
    for r in rows:
        sd = str(r.get("source_date") or "")
        if sd <= CUTOFF_DATE:
            raise ValueError(f"Post-cutoff violation on {r['clip_id']}: {sd} <= {CUTOFF_DATE}")
        vp = PROJECT_ROOT / r["video_path"]
        if not vp.is_file():
            raise FileNotFoundError(f"Missing Wave 3 video: {vp}")
        if not r.get("known_receipts"):
            raise ValueError(f"Missing primary receipts on {r['clip_id']}")

    if SCRATCH_DIR.exists():
        shutil.rmtree(SCRATCH_DIR)
    SCRATCH_DIR.mkdir(parents=True, exist_ok=True)
    vid_dir = SCRATCH_DIR / "videos"
    vid_dir.mkdir(parents=True, exist_ok=True)

    # Deterministic blinded ordering by blind_id so batch order leaks NOTHING about label or party!
    enriched: list[tuple[str, dict[str, Any]]] = []
    for r in rows:
        bid = make_blind_id(r["clip_id"], WAVE3_SALT)
        enriched.append((bid, r))
    enriched.sort(key=lambda pair: pair[0])

    blind_to_clip: dict[str, str] = {}
    clip_to_blind: dict[str, str] = {}
    for bid, r in enriched:
        blind_to_clip[bid] = r["clip_id"]
        clip_to_blind[r["clip_id"]] = bid
        shutil.copy2(PROJECT_ROOT / r["video_path"], vid_dir / f"{bid}.mp4")

    # 3 blinded batches of 8 clips each for fast parallel Astra read-only evaluation
    batches = _chunk(enriched, 8)
    index: dict[str, Any] = {
        "salt": WAVE3_SALT,
        "cutoff_date": CUTOFF_DATE,
        "n_clips": len(rows),
        "n_truthful": sum(1 for r in rows if r["label"] == 0),
        "n_deceptive": sum(1 for r in rows if r["label"] == 1),
        "video_dir": str(vid_dir),
        "blind_to_clip_id": blind_to_clip,
        "clip_to_blind_id": clip_to_blind,
        "batches": [],
    }

    for b_idx, batch in enumerate(batches, 1):
        bname = f"batch_{b_idx:02d}"
        bdir = SCRATCH_DIR / bname
        bdir.mkdir(parents=True, exist_ok=True)

        b0_items, av_items, sue_items = [], [], []
        for bid, r in batch:
            base_meta = {
                "blind_id": bid,
                "duration_seconds": round(float(r["duration_seconds"]), 2),
                "question_context": r["question_context"],
            }
            b0_items.append({
                **base_meta,
                "transcript": r["transcript"],
            })
            av_items.append({
                **base_meta,
                "video_path": str((vid_dir / f"{bid}.mp4").resolve()),
            })
            sue_items.append({
                **base_meta,
                "video_path": str((vid_dir / f"{bid}.mp4").resolve()),
                "known_receipts": r["known_receipts"],
            })

        (bdir / "b0_items.json").write_text(json.dumps(b0_items, indent=2), encoding="utf-8")
        (bdir / "av_items.json").write_text(json.dumps(av_items, indent=2), encoding="utf-8")
        (bdir / "sue_items.json").write_text(json.dumps(sue_items, indent=2), encoding="utf-8")
        index["batches"].append({
            "batch_name": bname,
            "batch_dir": str(bdir),
            "blind_ids": [bid for bid, _ in batch],
        })
        print(f"Staged {bname}: {len(batch)} blinded clips -> {bdir}")

    (SCRATCH_DIR / "wave3_staging_index.json").write_text(json.dumps(index, indent=2), encoding="utf-8")
    print(f"Wave 3 blind staging complete: {len(rows)} clips ({index['n_truthful']} truthful / {index['n_deceptive']} evasive-conflicting) in {SCRATCH_DIR}")


if __name__ == "__main__":
    main()
