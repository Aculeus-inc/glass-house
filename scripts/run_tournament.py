"""CLI entrypoint to execute the VERITAS 5-contender tournament and rejection gate."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from veritas.config import MANIFESTS_DIR, REPORTS_DIR
from veritas.eval.datasets import load_all_manifests, load_manifest
from veritas.eval.tournament import run_tournament


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the VERITAS deception-signal tournament.")
    parser.add_argument("--manifest", type=Path, default=None, help="Specific manifest JSON (default: all manifests).")
    parser.add_argument("--local-only", action="store_true", help="Run only local Baseline 1 (zero OpenAI API calls).")
    parser.add_argument("--contenders", nargs="*", default=None, help="Subset of contender IDs to run.")
    parser.add_argument("--max-clips", type=int, default=None, help="Optional balanced cap per dataset for fast pilot runs.")
    parser.add_argument("--budget-usd", type=float, default=15.0, help="Hard USD cap on OpenAI API spend.")
    parser.add_argument("--fps", type=float, default=10.0, help="Target FPS for MediaPipe FaceLandmarker extraction.")
    parser.add_argument("--memorization-audit", action="store_true", help="Run text-only pretraining memorization audit.")
    args = parser.parse_args()

    clips = load_manifest(args.manifest) if args.manifest else load_all_manifests(MANIFESTS_DIR)
    if not clips:
        raise SystemExit("No clips found in data/manifests/. Run scripts/acquire_data.py first.")

    # Tag high-stakes truthful courtroom defendants/victims as Tier C hard-negative controls for FPR tracking
    # while keeping them in their dataset for AUROC computation
    for c in clips:
        if c.label == 0 and "high_stakes_courtroom_stress" in c.confounder_tags:
            c.tier = "tier_c_hard_negative"

    if args.max_clips is not None:
        # Balanced stratified slice by (dataset, label)
        by_key: dict[tuple[str, int], list] = {}
        for c in clips:
            by_key.setdefault((c.dataset, c.label), []).append(c)
        sliced = []
        per_bucket = max(2, args.max_clips // max(len(by_key), 1))
        for k in sorted(by_key.keys()):
            sliced.extend(by_key[k][:per_bucket])
        clips = sliced

    lb = run_tournament(
        clips=clips,
        run_astra_contenders=not args.local_only,
        contenders_filter=args.contenders,
        run_memorization_audit=args.memorization_audit,
        max_budget_usd=args.budget_usd,
        target_fps=args.fps,
        reports_dir=REPORTS_DIR,
    )
    print("\n=== LEADERBOARD SUMMARY ===")
    print(json.dumps(lb["contenders"], indent=2))
    if lb.get("cross_dataset_diagnostics"):
        print("\n=== CROSS-DATASET (LODO) DIAGNOSTICS ===")
        print(json.dumps(lb["cross_dataset_diagnostics"], indent=2))


if __name__ == "__main__":
    main()
