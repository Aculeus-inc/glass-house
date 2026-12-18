"""Contender B: Adversarial Red/Blue Cross-Examination (Prosecutor vs Defense -> logprobs Judge)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

from veritas.astra.responses_runner import AstraResponsesRunner
from veritas.config import ARTIFACTS_DIR
from veritas.contenders.base import (
    VERITAS_ANALYSIS_SCHEMA,
    BaseContender,
    build_prediction_from_astra_result,
)
from veritas.schemas import ClipRecord, ContenderPrediction


ADVERSARY_BRIEF_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "baseline_observations": {"type": "string"},
        "evidence_points": {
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
                    "observation": {"type": "string"},
                    "strength": {"type": "number"},
                },
                "required": ["start_s", "end_s", "channel", "observation", "strength"],
                "additionalProperties": False,
            },
        },
        "overall_case_strength": {"type": "number"},
    },
    "required": ["baseline_observations", "evidence_points", "overall_case_strength"],
    "additionalProperties": False,
}

PROSECUTOR_INSTRUCTIONS = """You are the RED TEAM (Deception-Signal Prosecutor) in an academic benchmark cross-examination.
Use `video_read` (audio + coarse scan + targeted face-crop zoom) to build the strongest evidence-backed case for
deceptive leakage: baseline deviations, cross-modal timing mismatches, non-Duchenne affect, prosodic tension, or verbal evasion.
Cite ONLY exact timestamps you directly observed via `video_read`."""

DEFENSE_INSTRUCTIONS = """You are the BLUE TEAM (Benign-Explanation Defense Auditor) in an academic benchmark cross-examination.
Use `video_read` (audio + frames) to build the strongest evidence-backed case that the speaker is TRUTHFUL or that
any apparent nervous cues are benign confounders (acute stress, grief, cognitive recall effort, non-native fluency,
humor/entertainment showmanship, camera cuts, or audio artifacts).
Cite ONLY exact timestamps you directly observed via `video_read`."""

JUDGE_INSTRUCTIONS = """You are the Calibrated Adjudicator in the VERITAS deception-signal benchmark.
You are given independent RED TEAM (deception-signal) and BLUE TEAM (benign-explanation) audiovisual briefs from
the same clip. Cross-examine them rigorously:
- Discount any Red Team cue fully explained by benign stress, normal speech formulation, or show format.
- Weight cross-modal mismatches and within-subject baseline ruptures that Defense failed to explain away.
- If the two briefs are roughly balanced, output a score near 0.50 (uncertain) rather than overclaiming.
Emit strictly grounded cues drawn ONLY from timestamps cited in the briefs."""


class ContenderBRedBlueAstra(BaseContender):
    contender_id = "c2_red_blue_astra"
    description = (
        "Contender B: Adversarial Red/Blue Cross-Examination (Prosecutor video_read + "
        "Defense benign-confounder video_read -> logprobs-calibrated Judge)"
    )

    def __init__(
        self,
        runner: AstraResponsesRunner,
        reasoning_effort: str = "low",
        trace_root: Optional[Path] = None,
    ) -> None:
        self.runner = runner
        self.reasoning_effort = reasoning_effort
        self.trace_root = trace_root or (ARTIFACTS_DIR / "traces" / self.contender_id)

    def predict_clip(self, clip: ClipRecord) -> ContenderPrediction:
        base_prompt = (
            f"Inspect benchmark clip `{clip.clip_id}` (domain: {clip.domain}, duration: {clip.duration_seconds:.2f}s) "
            "using `video_read` with audio and targeted face-crop zooms, and return your structured brief."
        )
        red = self.runner.run_client_video(
            video_path=clip.video_path,
            video_id=f"{clip.clip_id}_red",
            instructions=PROSECUTOR_INSTRUCTIONS,
            prompt_text=base_prompt,
            json_schema=ADVERSARY_BRIEF_SCHEMA,
            schema_name="red_prosecutor_brief",
            reasoning_effort=self.reasoning_effort,
            include_logprobs=False,
            max_turns=5,
            trace_artifact_dir=self.trace_root / clip.clip_id / "red",
        )
        blue = self.runner.run_client_video(
            video_path=clip.video_path,
            video_id=f"{clip.clip_id}_blue",
            instructions=DEFENSE_INSTRUCTIONS,
            prompt_text=base_prompt,
            json_schema=ADVERSARY_BRIEF_SCHEMA,
            schema_name="blue_defense_brief",
            reasoning_effort=self.reasoning_effort,
            include_logprobs=False,
            max_turns=5,
            trace_artifact_dir=self.trace_root / clip.clip_id / "blue",
        )

        judge_prompt = (
            f"Clip `{clip.clip_id}` (domain: {clip.domain}, duration: {clip.duration_seconds:.2f}s)\n\n"
            f"=== RED TEAM (DECEPTION-SIGNAL BRIEF) ===\n{json.dumps(red.parsed_json or {'error': red.refusal_reason}, indent=2)}\n\n"
            f"=== BLUE TEAM (BENIGN-EXPLANATION BRIEF) ===\n{json.dumps(blue.parsed_json or {'error': blue.refusal_reason}, indent=2)}"
        )
        judge = self.runner.run_text_or_audio(
            instructions=JUDGE_INSTRUCTIONS,
            user_content=[{"type": "input_text", "text": judge_prompt}],
            json_schema=VERITAS_ANALYSIS_SCHEMA,
            schema_name="c2_red_blue_judge",
            reasoning_effort="medium",
            include_logprobs=True,
        )

        pred = build_prediction_from_astra_result(clip, self.contender_id, judge)
        # Aggregate full operational telemetry across all 3 passes (Red + Blue + Judge)
        pred.video_read_trace = red.video_read_trace + blue.video_read_trace
        pred.input_tokens = red.input_tokens + blue.input_tokens + judge.input_tokens
        pred.cached_input_tokens = (
            red.cached_input_tokens + blue.cached_input_tokens + judge.cached_input_tokens
        )
        pred.output_tokens = red.output_tokens + blue.output_tokens + judge.output_tokens
        pred.peak_request_input_tokens = max(
            red.peak_request_input_tokens,
            blue.peak_request_input_tokens,
            judge.peak_request_input_tokens,
        )
        pred.total_decoded_audio_bytes = max(
            red.total_decoded_audio_bytes, blue.total_decoded_audio_bytes
        )
        pred.cost_usd = round(red.cost_usd + blue.cost_usd + judge.cost_usd, 6)
        pred.latency_seconds = round(
            red.latency_seconds + blue.latency_seconds + judge.latency_seconds, 3
        )
        pred.api_turns = red.api_turns + blue.api_turns + judge.api_turns
        pred.cliff_breached = red.cliff_breached or blue.cliff_breached or judge.cliff_breached
        pred.audio_cap_breached = red.audio_cap_breached or blue.audio_cap_breached
        return pred

    def predict_batch(self, clips: list[ClipRecord]) -> list[ContenderPrediction]:
        return [self.predict_clip(c) for c in clips]
