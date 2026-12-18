"""Cheat-proof blinded staging harness for running GPT-6.3 Astra via astra-orchestrator.

Prevents filename leakage (e.g. `trial_lie_001.mp4`), manifest peeking, or speaker-identity
hints by staging clips under opaque randomized IDs (`clip_<8hex>.mp4`) inside an isolated
scratch directory outside the repository, stripping identifying strings from telemetry digests,
and re-mapping strict JSON worker outputs back into validated `ContenderPrediction` records.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
from pathlib import Path
from typing import Any, Optional

from veritas.features.baseline_delta import extract_or_load_multimodal_features
from veritas.schemas import ClipRecord, ContenderPrediction, GroundedCue


BLIND_ROOT = Path(os.environ.get("VERITAS_BLIND_ROOT", str(Path.home() / ".agent-scratch" / "veritas_blind")))


def make_blind_id(clip_id: str, salt: str) -> str:
    h = hashlib.sha256(f"{salt}:{clip_id}".encode("utf-8")).hexdigest()[:8]
    return f"clip_{h}"


def sanitize_telemetry_digest(digest: str, clip_id: str, blind_id: str) -> str:
    """Remove original clip_id and any accidental truth/lie tokens from local telemetry digest."""
    out = digest.replace(clip_id, blind_id)
    out = re.sub(r"\b(trial_lie|trial_truth|lie|truth|truthful|deceptive)\b", "clip", out, flags=re.I)
    return out


def stage_blinded_batch(
    clips: list[ClipRecord],
    batch_name: str,
    salt: str,
    include_video: bool = True,
    include_telemetry: bool = False,
) -> tuple[Path, dict[str, ClipRecord], list[dict[str, Any]]]:
    """Stage clips into an isolated scratch folder with opaque filenames and zero ground-truth labels."""
    stage_dir = BLIND_ROOT / batch_name
    if stage_dir.exists():
        shutil.rmtree(stage_dir, ignore_errors=True)
    stage_dir.mkdir(parents=True, exist_ok=True)

    blind_to_clip: dict[str, ClipRecord] = {}
    brief_items: list[dict[str, Any]] = []

    for clip in clips:
        bid = make_blind_id(clip.clip_id, salt=salt)
        blind_to_clip[bid] = clip

        item: dict[str, Any] = {
            "blind_id": bid,
            "domain": clip.domain,
            "duration_seconds": round(clip.duration_seconds, 2),
        }

        if include_video:
            src = Path(clip.video_path)
            dst = stage_dir / f"{bid}.mp4"
            try:
                os.link(src, dst)
            except OSError:
                shutil.copy2(src, dst)
            item["video_file"] = f"{bid}.mp4"
        else:
            item["transcript"] = (clip.transcript or "").strip()

        if include_telemetry:
            bundle = extract_or_load_multimodal_features(clip)
            item["local_telemetry"] = sanitize_telemetry_digest(
                bundle.telemetry_digest, clip.clip_id, bid
            )
            if bundle.median_face_crop:
                item["median_face_crop"] = bundle.median_face_crop

        brief_items.append(item)

    # Write ONLY the blinded manifest (no labels, no speaker names, no original IDs!)
    (stage_dir / "batch_items.json").write_text(json.dumps(brief_items, indent=2), encoding="utf-8")
    return stage_dir, blind_to_clip, brief_items


def batch_output_schema() -> dict[str, Any]:
    """Strict JSON Schema for an Astra batch evaluation worker."""
    return {
        "type": "object",
        "properties": {
            "results": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "blind_id": {"type": "string"},
                        "binary_leaning": {"type": "string", "enum": ["TRUTHFUL", "DECEPTIVE"]},
                        "deception_signal_score": {"type": "number"},
                        "verbal_confidence": {"type": "number"},
                        "within_subject_baseline_summary": {"type": "string"},
                        "strongest_benign_explanation": {"type": "string"},
                        "summary": {"type": "string"},
                        "refused": {"type": "boolean"},
                        "cues": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "start_s": {"type": "number"},
                                    "end_s": {"type": "number"},
                                    "channel": {
                                        "type": "string",
                                        "enum": ["visual", "acoustic", "cross_modal", "verbal", "baseline_delta"],
                                    },
                                    "cue_type": {"type": "string"},
                                    "description": {"type": "string"},
                                    "direction": {
                                        "type": "string",
                                        "enum": ["deceptive_signal", "truthful_signal", "ambiguous"],
                                    },
                                    "strength": {"type": "number"},
                                    "baseline_comparison": {"type": "string"},
                                    "benign_alternative": {"type": "string"},
                                },
                                "required": [
                                    "start_s",
                                    "end_s",
                                    "channel",
                                    "cue_type",
                                    "description",
                                    "direction",
                                    "strength",
                                    "baseline_comparison",
                                    "benign_alternative",
                                ],
                                "additionalProperties": False,
                            },
                        },
                    },
                    "required": [
                        "blind_id",
                        "binary_leaning",
                        "deception_signal_score",
                        "verbal_confidence",
                        "within_subject_baseline_summary",
                        "strongest_benign_explanation",
                        "summary",
                        "refused",
                        "cues",
                    ],
                    "additionalProperties": False,
                },
            }
        },
        "required": ["results"],
        "additionalProperties": False,
    }


def parse_blinded_worker_results(
    worker_json: dict[str, Any],
    blind_to_clip: dict[str, ClipRecord],
    contender_id: str,
    token_usage: Optional[dict[str, Any]] = None,
    duration_ms: float = 0.0,
) -> list[ContenderPrediction]:
    """Convert blinded Astra batch JSON back to ContenderPrediction records with telemetry."""
    raw_items = worker_json.get("results", [])
    n_items = max(len(raw_items), 1)
    tot_tok = (token_usage or {}).get("total", {})
    last_tok = (token_usage or {}).get("last", {})
    per_in = int(tot_tok.get("inputTokens", 0) // n_items)
    per_cached = int(tot_tok.get("cachedInputTokens", 0) // n_items)
    per_out = int(tot_tok.get("outputTokens", 0) // n_items)
    peak_in = int(last_tok.get("inputTokens", 0))
    per_lat = round((duration_ms / 1000.0) / n_items, 3)

    preds: list[ContenderPrediction] = []
    for row in raw_items:
        bid = str(row.get("blind_id", ""))
        clip = blind_to_clip.get(bid)
        if clip is None:
            continue
        refused = bool(row.get("refused", False))
        raw_score = float(min(1.0, max(0.0, row.get("deception_signal_score", 0.5))))
        vconf = float(min(1.0, max(0.0, row.get("verbal_confidence", 0.5))))
        cues: list[GroundedCue] = []
        for rc in (row.get("cues") or [])[:8]:
            try:
                s0 = max(0.0, float(rc.get("start_s", 0.0)))
                s1 = max(s0, float(rc.get("end_s", s0)))
                cues.append(
                    GroundedCue(
                        start_s=round(s0, 3),
                        end_s=round(s1, 3),
                        channel=rc["channel"],
                        cue_type=str(rc["cue_type"])[:80],
                        description=str(rc["description"])[:300],
                        direction=rc["direction"],
                        strength=float(min(1.0, max(0.0, rc.get("strength", 0.5)))),
                        baseline_comparison=str(rc.get("baseline_comparison", ""))[:200],
                        benign_alternative=str(rc.get("benign_alternative", "stress/cognitive load"))[:200],
                    )
                )
            except Exception:
                continue

        preds.append(
            ContenderPrediction(
                clip_id=clip.clip_id,
                contender_id=contender_id,
                speaker_id=clip.speaker_id,
                dataset=clip.dataset,
                tier=clip.tier,
                label=clip.label,
                raw_score=round(raw_score, 5),
                verbal_confidence=round(vconf, 5),
                summary=str(row.get("summary", ""))[:600],
                within_subject_baseline_summary=str(row.get("within_subject_baseline_summary", ""))[:400],
                strongest_benign_explanation=str(row.get("strongest_benign_explanation", ""))[:400],
                cues=cues,
                refused=refused,
                input_tokens=per_in,
                cached_input_tokens=per_cached,
                output_tokens=per_out,
                peak_request_input_tokens=peak_in,
                cost_usd=0.0,  # ChatGPT ProMax subscription via astra-orchestrator
                latency_seconds=per_lat,
                api_turns=1,
                cliff_breached=(peak_in > 272_000),
            )
        )
    return preds


def cleanup_blind_root() -> None:
    if BLIND_ROOT.exists():
        shutil.rmtree(BLIND_ROOT, ignore_errors=True)
