"""CLI to ingest new strictly post-2026-05-18 (Tier B) or Hard-Negative (Tier C) video clips.

Enforces `source_date > 2026-05-18` for Tier B zero-contamination clips and `label == 0`
for Tier C truthful confounder stress controls, trims exact pre-reveal `[start_s, end_s]`
segments via FFmpeg, and appends cleanly to the target manifest.
"""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

from veritas.astra.client_video import probe_video_metadata
from veritas.config import ASTRA_KNOWLEDGE_CUTOFF, MANIFESTS_DIR, VIDEOS_DIR
from veritas.eval.datasets import load_manifest, save_manifest
from veritas.schemas import ClipRecord


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest a verified Tier B (post-cutoff) or Tier C (stress control) clip.")
    parser.add_argument("--source", required=True, help="Local video path or YouTube URL.")
    parser.add_argument("--clip-id", required=True, help="Unique clip_id.")
    parser.add_argument("--speaker-id", required=True, help="Unique speaker_id.")
    parser.add_argument("--label", type=int, choices=[0, 1], required=True, help="0=truthful, 1=deceptive.")
    parser.add_argument("--tier", choices=["tier_b_post_cutoff", "tier_c_hard_negative"], default="tier_b_post_cutoff")
    parser.add_argument("--dataset", default="post_cutoff_2026_bluff")
    parser.add_argument("--domain", default="two_truths_and_a_lie")
    parser.add_argument("--source-date", required=True, help="YYYY-MM-DD (must be > 2026-05-18 for Tier B).")
    parser.add_argument("--start-s", type=float, default=0.0, help="Pre-reveal trim start (seconds).")
    parser.add_argument("--end-s", type=float, required=True, help="Pre-reveal trim end (seconds, strictly before reveal).")
    parser.add_argument("--transcript", default=None)
    parser.add_argument("--tags", nargs="*", default=[])
    parser.add_argument("--notes", default="")
    args = parser.parse_args()

    if args.tier == "tier_b_post_cutoff" and args.source_date <= ASTRA_KNOWLEDGE_CUTOFF:
        raise SystemExit(
            f"Contamination violation: Tier B source_date {args.source_date} <= Astra cutoff {ASTRA_KNOWLEDGE_CUTOFF}."
        )
    if args.tier == "tier_c_hard_negative" and args.label != 0:
        raise SystemExit("Tier C hard-negative control MUST have --label 0 (truthful).")

    out_dir = VIDEOS_DIR / ("post_cutoff" if args.tier == "tier_b_post_cutoff" else "hard_negatives")
    out_dir.mkdir(parents=True, exist_ok=True)

    src_path = Path(args.source)
    source_url = None
    if args.source.startswith(("http://", "https://")):
        source_url = args.source
        raw_dl = out_dir / f"{args.clip_id}_raw.mp4"
        if not raw_dl.exists():
            subprocess.run(
                [
                    "uv", "run", "yt-dlp", "--quiet", "--no-warnings",
                    "-f", "bestvideo[height<=480][ext=mp4]+bestaudio[ext=m4a]/best[height<=480][ext=mp4]/best[ext=mp4]",
                    "--merge-output-format", "mp4",
                    "-o", str(raw_dl), args.source,
                ],
                check=True,
            )
        src_path = raw_dl

    out_mp4 = out_dir / f"{args.clip_id}.mp4"
    dur = max(0.5, args.end_s - args.start_s)
    subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error",
            "-ss", f"{args.start_s:.3f}", "-t", f"{dur:.3f}",
            "-i", str(src_path),
            "-c:v", "libx264", "-preset", "fast", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-ar", "16000", "-ac", "1",
            str(out_mp4),
        ],
        check=True,
    )
    meta = probe_video_metadata(out_mp4)
    rec = ClipRecord(
        clip_id=args.clip_id,
        dataset=args.dataset,
        tier=args.tier,
        domain=args.domain,
        speaker_id=args.speaker_id,
        label=args.label,
        video_path=str(out_mp4.resolve()),
        duration_seconds=meta.duration_seconds,
        transcript=args.transcript,
        source_url=source_url,
        source_date=args.source_date,
        confounder_tags=list(args.tags),
        notes=args.notes or f"Pre-reveal trim [{args.start_s:.2f}s-{args.end_s:.2f}s].",
    )

    mf_path = MANIFESTS_DIR / ("post_cutoff_tier_b.json" if args.tier == "tier_b_post_cutoff" else "hard_negative_tier_c.json")
    existing = load_manifest(mf_path) if mf_path.exists() else []
    existing = [c for c in existing if c.clip_id != rec.clip_id]
    existing.append(rec)
    save_manifest(existing, mf_path)
    print(f"Ingested {rec.clip_id} into {mf_path} ({len(existing)} clips total).")


if __name__ == "__main__":
    main()
