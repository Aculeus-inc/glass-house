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

from veritas.eval.intake import IntakeDecision, compute_within_subject_delta_digest
from veritas.features.baseline_delta import extract_or_load_multimodal_features
from veritas.schemas import ClipRecord, ContenderPrediction, GroundedCue


BLIND_ROOT = Path(os.environ.get("VERITAS_BLIND_ROOT", str(Path.home() / ".agent-scratch" / "veritas_blind")))


def _link_or_copy(src: Path, dst: Path) -> None:
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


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


def stage_v2_paired_batch(
    clips: list[ClipRecord],
    intake_map: dict[str, IntakeDecision],
    corpus_by_id: dict[str, ClipRecord],
    batch_name: str,
    salt: str,
) -> tuple[Path, dict[str, ClipRecord], list[dict[str, Any]], dict[str, dict[str, float]]]:
    """Stage VERITAS v2 baseline-paired or sustained-self-baseline clips without label hints."""
    stage_dir = BLIND_ROOT / batch_name
    if stage_dir.exists():
        shutil.rmtree(stage_dir, ignore_errors=True)
    stage_dir.mkdir(parents=True, exist_ok=True)

    blind_to_clip: dict[str, ClipRecord] = {}
    brief_items: list[dict[str, Any]] = []
    deltas_by_blind: dict[str, dict[str, float]] = {}

    for clip in clips:
        intake = intake_map[clip.clip_id]
        bid = make_blind_id(clip.clip_id, salt=salt)
        blind_to_clip[bid] = clip

        target_fname = f"{bid}.mp4"
        _link_or_copy(Path(clip.video_path), stage_dir / target_fname)

        target_bundle = extract_or_load_multimodal_features(clip)
        ref_bundles = []
        ref_fname: Optional[str] = None
        ref_label = "self-baseline"

        if intake.reference_clip_ids:
            ref_clip = corpus_by_id[intake.reference_clip_ids[0]]
            ref_bid = f"ref_{make_blind_id(ref_clip.clip_id, salt=salt + ':ref')[5:]}"
            ref_fname = f"{ref_bid}.mp4"
            if not (stage_dir / ref_fname).exists():
                _link_or_copy(Path(ref_clip.video_path), stage_dir / ref_fname)
            ref_bundles.append(extract_or_load_multimodal_features(ref_clip))
            ref_label = ref_bid

        deltas, delta_digest = compute_within_subject_delta_digest(
            target_bundle=target_bundle,
            reference_bundles=ref_bundles,
            target_blind_id=bid,
            reference_label=ref_label,
        )
        deltas_by_blind[bid] = deltas

        item: dict[str, Any] = {
            "blind_id": bid,
            "domain": clip.domain,
            "duration_seconds": round(clip.duration_seconds, 2),
            "intake_status": intake.status,
            "video_file": target_fname,
            "local_telemetry": sanitize_telemetry_digest(
                target_bundle.telemetry_digest, clip.clip_id, bid
            ),
            "within_subject_delta_digest": sanitize_telemetry_digest(
                delta_digest, clip.clip_id, bid
            ),
        }
        if target_bundle.median_face_crop:
            item["median_face_crop"] = target_bundle.median_face_crop
        if ref_fname is not None:
            ref_clip = corpus_by_id[intake.reference_clip_ids[0]]
            item["reference_video_file"] = ref_fname
            item["reference_duration_seconds"] = round(ref_clip.duration_seconds, 2)
            item["reference_note"] = (
                "Unlabeled sibling clip from the same speaker for facial/vocal trait calibration; "
                "its truthfulness is unknown."
            )
        brief_items.append(item)

    (stage_dir / "batch_items.json").write_text(json.dumps(brief_items, indent=2), encoding="utf-8")
    return stage_dir, blind_to_clip, brief_items, deltas_by_blind


def stage_v2_comparative_batch(
    groups: list[list[ClipRecord]],
    batch_name: str,
    salt: str,
) -> tuple[Path, dict[str, ClipRecord], dict[str, Any], dict[str, dict[str, float]], dict[str, str]]:
    """Stage multi-claim same-speaker groups in salted blind order with zero label leakage."""
    stage_dir = BLIND_ROOT / batch_name
    if stage_dir.exists():
        shutil.rmtree(stage_dir, ignore_errors=True)
    stage_dir.mkdir(parents=True, exist_ok=True)

    blind_to_clip: dict[str, ClipRecord] = {}
    deltas_by_blind: dict[str, dict[str, float]] = {}
    group_id_by_blind: dict[str, str] = {}
    staged_groups: list[dict[str, Any]] = []

    for g_idx, group_clips in enumerate(groups):
        # Deterministic salted ordering independent of clip labels
        ordered = sorted(
            group_clips,
            key=lambda c: hashlib.sha256(f"{salt}:order:{c.clip_id}".encode("utf-8")).hexdigest(),
        )
        gid = f"grp_{hashlib.sha256(f'{salt}:grp:{ordered[0].speaker_id}'.encode('utf-8')).hexdigest()[:6]}"
        bundles = {c.clip_id: extract_or_load_multimodal_features(c) for c in ordered}

        statements = []
        for s_idx, clip in enumerate(ordered):
            slot = chr(ord("A") + s_idx)
            bid = make_blind_id(clip.clip_id, salt=salt)
            blind_to_clip[bid] = clip
            group_id_by_blind[bid] = gid

            fname = f"{gid}_stmt_{slot}_{bid}.mp4"
            _link_or_copy(Path(clip.video_path), stage_dir / fname)

            sibling_bundles = [bundles[o.clip_id] for o in ordered if o.clip_id != clip.clip_id]
            deltas, delta_digest = compute_within_subject_delta_digest(
                target_bundle=bundles[clip.clip_id],
                reference_bundles=sibling_bundles,
                target_blind_id=bid,
                reference_label=f"{gid} sibling statements mean",
            )
            deltas_by_blind[bid] = deltas
            statements.append(
                {
                    "slot": f"Statement {slot}",
                    "blind_id": bid,
                    "video_file": fname,
                    "duration_seconds": round(clip.duration_seconds, 2),
                    "local_telemetry": sanitize_telemetry_digest(
                        bundles[clip.clip_id].telemetry_digest, clip.clip_id, bid
                    ),
                    "within_subject_delta_digest": sanitize_telemetry_digest(
                        delta_digest, clip.clip_id, bid
                    ),
                }
            )
        staged_groups.append(
            {
                "group_id": gid,
                "domain": ordered[0].domain,
                "n_statements": len(statements),
                "statements": statements,
            }
        )

    payload = {"mode": "within_subject_comparative", "groups": staged_groups}
    (stage_dir / "batch_items.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return stage_dir, blind_to_clip, payload, deltas_by_blind, group_id_by_blind


def v2_examiner_output_schema() -> dict[str, Any]:
    """Strict JSON Schema for VERITAS v2 Stage 1 (Telemetry+Baseline Dual Examiner)."""
    base = batch_output_schema()
    item_schema = base["properties"]["results"]["items"]
    item_schema["properties"]["prosecution_brief"] = {"type": "string"}
    item_schema["properties"]["defense_brief"] = {"type": "string"}
    item_schema["required"] = list(item_schema["required"]) + [
        "prosecution_brief",
        "defense_brief",
    ]
    return base


def v2_judge_output_schema() -> dict[str, Any]:
    """Strict JSON Schema for VERITAS v2 Stage 2 (Independent Blinded Adversarial Judge)."""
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
                        "adjudication_summary": {"type": "string"},
                        "strongest_benign_explanation": {"type": "string"},
                    },
                    "required": [
                        "blind_id",
                        "binary_leaning",
                        "deception_signal_score",
                        "verbal_confidence",
                        "adjudication_summary",
                        "strongest_benign_explanation",
                    ],
                    "additionalProperties": False,
                },
            }
        },
        "required": ["results"],
        "additionalProperties": False,
    }


def merge_v2_examiner_and_judge(
    examiner_rows_by_blind: dict[str, dict[str, Any]],
    judge_rows_by_blind: dict[str, dict[str, Any]],
    blind_to_clip: dict[str, ClipRecord],
    intake_map: dict[str, IntakeDecision],
    contender_id: str,
    stage1_latency_by_blind: Optional[dict[str, float]] = None,
    stage2_latency_by_blind: Optional[dict[str, float]] = None,
    peak_tokens_by_blind: Optional[dict[str, int]] = None,
) -> list[ContenderPrediction]:
    """Combine Stage 1 examiner cues/briefs + Stage 2 blinded judge scores into ContenderPredictions."""
    preds: list[ContenderPrediction] = []
    for bid, clip in blind_to_clip.items():
        ex = examiner_rows_by_blind.get(bid)
        jd = judge_rows_by_blind.get(bid)
        intake = intake_map[clip.clip_id]
        if ex is None or jd is None:
            continue

        raw_score = float(min(1.0, max(0.0, jd.get("deception_signal_score", 0.5))))
        vconf = float(min(1.0, max(0.0, jd.get("verbal_confidence", 0.5))))
        cues: list[GroundedCue] = []
        for rc in (ex.get("cues") or [])[:8]:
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

        lat = round(
            float((stage1_latency_by_blind or {}).get(bid, 0.0))
            + float((stage2_latency_by_blind or {}).get(bid, 0.0)),
            3,
        )
        peak_in = int((peak_tokens_by_blind or {}).get(bid, 0))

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
                summary=str(jd.get("adjudication_summary", ""))[:600],
                within_subject_baseline_summary=str(
                    ex.get("within_subject_baseline_summary", "")
                )[:400],
                strongest_benign_explanation=str(
                    jd.get("strongest_benign_explanation")
                    or ex.get("defense_brief")
                    or ex.get("strongest_benign_explanation", "")
                )[:400],
                prosecution_brief=str(ex.get("prosecution_brief", ""))[:500],
                defense_brief=str(
                    ex.get("defense_brief") or ex.get("strongest_benign_explanation", "")
                )[:500],
                intake_status=intake.status,
                intake_reason=intake.reason,
                reference_clip_ids=list(intake.reference_clip_ids),
                cues=cues,
                refused=bool(ex.get("refused", False)),
                peak_request_input_tokens=peak_in,
                cost_usd=0.0,
                latency_seconds=lat,
                api_turns=2,
                cliff_breached=(peak_in > 272_000),
            )
        )
    return preds
