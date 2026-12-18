"""Baseline 0: Transcript-only GPT-6.3 Astra (verbal CBCA + pretraining memorization floor)."""

from __future__ import annotations

from veritas.astra.responses_runner import AstraResponsesRunner
from veritas.contenders.base import (
    VERITAS_ANALYSIS_SCHEMA,
    BaseContender,
    build_prediction_from_astra_result,
)
from veritas.schemas import ClipRecord, ContenderPrediction


B0_INSTRUCTIONS = """You are Baseline 0 (Transcript-Only) in an academic multimodal deception-detection benchmark (VERITAS).
You are given ONLY a speaker's text transcript—no video and no audio.
Evaluate verbal consistency, cognitive-load markers, hedging, verifiable spatial-temporal detail density (CBCA/Verifiability Approach), and spontaneous self-corrections.
You MUST steel-man the strongest benign explanation (e.g., nervous speaking style, conversational filler, memory imperfection) before producing `binary_leaning` and `deception_signal_score` (0.0 = strongly truthful signal, 0.5 = ambiguous/indeterminate, 1.0 = strongly deceptive signal).
Because you have no timestamps for visual/acoustic channels, emit `channel: "verbal"` cues anchored cleanly inside `[0, duration_seconds]`.
"""


class Baseline0TranscriptAstra(BaseContender):
    contender_id = "b0_transcript_astra"
    description = "Baseline 0: Transcript-only GPT-6.3 Astra (verbal/memorization control)"

    def __init__(self, runner: AstraResponsesRunner, reasoning_effort: str = "low") -> None:
        self.runner = runner
        self.reasoning_effort = reasoning_effort

    def predict_clip(self, clip: ClipRecord) -> ContenderPrediction:
        transcript = (clip.transcript or "").strip()
        if not transcript:
            return ContenderPrediction(
                clip_id=clip.clip_id,
                contender_id=self.contender_id,
                speaker_id=clip.speaker_id,
                dataset=clip.dataset,
                tier=clip.tier,
                label=clip.label,
                raw_score=0.5,
                summary="No transcript available; abstaining at neutral prior 0.5.",
                strongest_benign_explanation="Transcript unavailable.",
            )

        res = self.runner.run_text_or_audio(
            instructions=B0_INSTRUCTIONS,
            user_content=[
                {
                    "type": "input_text",
                    "text": (
                        f"Benchmark domain: {clip.domain} | Clip duration: {clip.duration_seconds:.2f}s\n"
                        f"Transcript:\n{transcript}"
                    ),
                }
            ],
            json_schema=VERITAS_ANALYSIS_SCHEMA,
            schema_name="b0_transcript_eval",
            reasoning_effort=self.reasoning_effort,
            include_logprobs=True,
        )
        return build_prediction_from_astra_result(clip, self.contender_id, res)

    def predict_batch(self, clips: list[ClipRecord]) -> list[ContenderPrediction]:
        return [self.predict_clip(c) for c in clips]
