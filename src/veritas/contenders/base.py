"""Base contender interface and shared strict JSON output schema for GPT-6.3 Astra."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from veritas.astra.responses_runner import AstraRunResult
from veritas.schemas import ClipRecord, ContenderPrediction, GroundedCue


VERITAS_ANALYSIS_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "within_subject_baseline_summary": {"type": "string"},
        "strongest_benign_explanation": {"type": "string"},
        "summary": {"type": "string"},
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
        "binary_leaning": {"type": "string", "enum": ["TRUTHFUL", "DECEPTIVE"]},
        "deception_signal_score": {"type": "number"},
        "verbal_confidence": {"type": "number"},
    },
    "required": [
        "within_subject_baseline_summary",
        "strongest_benign_explanation",
        "summary",
        "cues",
        "binary_leaning",
        "deception_signal_score",
        "verbal_confidence",
    ],
    "additionalProperties": False,
}


def build_prediction_from_astra_result(
    clip: ClipRecord,
    contender_id: str,
    res: AstraRunResult,
) -> ContenderPrediction:
    """Convert an AstraRunResult into a validated ContenderPrediction with full telemetry."""
    if res.refused or not res.parsed_json:
        return ContenderPrediction(
            clip_id=clip.clip_id,
            contender_id=contender_id,
            speaker_id=clip.speaker_id,
            dataset=clip.dataset,
            tier=clip.tier,
            label=clip.label,
            raw_score=0.5,
            refused=res.refused,
            refusal_reason=res.refusal_reason,
            video_read_trace=res.video_read_trace,
            input_tokens=res.input_tokens,
            cached_input_tokens=res.cached_input_tokens,
            output_tokens=res.output_tokens,
            peak_request_input_tokens=res.peak_request_input_tokens,
            total_decoded_audio_bytes=res.total_decoded_audio_bytes,
            cost_usd=res.cost_usd,
            latency_seconds=res.latency_seconds,
            api_turns=res.api_turns,
            cliff_breached=res.cliff_breached,
            audio_cap_breached=res.audio_cap_breached,
            error=None if res.refused else "Model returned unparseable output",
        )

    data = res.parsed_json
    raw_score = float(min(1.0, max(0.0, data.get("deception_signal_score", 0.5))))
    vconf = float(min(1.0, max(0.0, data.get("verbal_confidence", 0.5))))
    cues: list[GroundedCue] = []
    for raw_c in data.get("cues", [])[:10]:
        try:
            s0 = max(0.0, float(raw_c.get("start_s", 0.0)))
            s1 = max(s0, float(raw_c.get("end_s", s0)))
            cues.append(
                GroundedCue(
                    start_s=round(s0, 3),
                    end_s=round(s1, 3),
                    channel=raw_c["channel"],
                    cue_type=str(raw_c["cue_type"])[:80],
                    description=str(raw_c["description"])[:300],
                    direction=raw_c["direction"],
                    strength=float(min(1.0, max(0.0, raw_c.get("strength", 0.5)))),
                    baseline_comparison=str(raw_c.get("baseline_comparison", ""))[:200],
                    benign_alternative=str(raw_c.get("benign_alternative", "stress / cognitive load"))[:200],
                )
            )
        except Exception:
            continue

    return ContenderPrediction(
        clip_id=clip.clip_id,
        contender_id=contender_id,
        speaker_id=clip.speaker_id,
        dataset=clip.dataset,
        tier=clip.tier,
        label=clip.label,
        raw_score=round(raw_score, 5),
        logit_score=res.logit_deceptive_prob,
        verbal_confidence=round(vconf, 5),
        summary=str(data.get("summary", ""))[:600],
        within_subject_baseline_summary=str(data.get("within_subject_baseline_summary", ""))[:400],
        strongest_benign_explanation=str(data.get("strongest_benign_explanation", ""))[:400],
        cues=cues,
        video_read_trace=res.video_read_trace,
        refused=False,
        input_tokens=res.input_tokens,
        cached_input_tokens=res.cached_input_tokens,
        output_tokens=res.output_tokens,
        peak_request_input_tokens=res.peak_request_input_tokens,
        total_decoded_audio_bytes=res.total_decoded_audio_bytes,
        cost_usd=res.cost_usd,
        latency_seconds=res.latency_seconds,
        api_turns=res.api_turns,
        cliff_breached=res.cliff_breached,
        audio_cap_breached=res.audio_cap_breached,
    )


class BaseContender(ABC):
    contender_id: str
    description: str

    @abstractmethod
    def predict_batch(self, clips: list[ClipRecord]) -> list[ContenderPrediction]:
        """Run inference across clips (strictly speaker-disjoint if trained)."""
