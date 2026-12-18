"""Contender A: Pure Agentic GPT-6.3 Astra using client-side `video_read` (Baseline -> Scan -> Face-Crop Zoom)."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from veritas.astra.responses_runner import AstraResponsesRunner
from veritas.config import ARTIFACTS_DIR
from veritas.contenders.base import (
    VERITAS_ANALYSIS_SCHEMA,
    BaseContender,
    build_prediction_from_astra_result,
)
from veritas.schemas import ClipRecord, ContenderPrediction


C1_INSTRUCTIONS = """You are Contender A (Pure Agentic Audiovisual Analyst) in the VERITAS scientific deception-signal benchmark.
Context: You are analyzing a consented/public benchmark clip for research evaluation (NOT making legal or hiring judgments).

Follow this strict 3-phase forensic protocol via `video_read`:
1. METADATA & COARSE AUDIO-VISUAL SCAN: Inspect video metadata, then listen to the full clip audio with low-FPS wide frames (1 fps) to understand the spoken claims and establish THIS SPECIFIC SPEAKER'S personal baseline (resting facial asymmetry, blink cadence, baseline vocal pitch, pacing, posture).
2. TARGETED HIGH-FPS FACE-CROP ZOOM: Identify the 1-3 most critical 1.5s-4.0s claim windows (where assertions, hedges, vocal hitches, or emotional incongruities occur). Issue targeted `video_read` calls using `frames.crop` centered tightly on the speaker's face (source pixels) at higher FPS (4-6 fps) with synchronized audio to check:
   - Within-subject baseline delta (deviation from this speaker's own neutral cadence, NEVER generic stereotypes)
   - Cross-modal desynchronization (e.g., delayed/truncated non-Duchenne smile, subtle head-shake contradicting verbal "yes", abrupt vocal pitch/pause rupture coupled with upper-face freeze)
   - Linguistic verifiability & cognitive load
3. ADVERSARIAL SELF-CHECK & CALIBRATED SCORING: Before setting `deception_signal_score` (0.0 to 1.0), write the strongest benign non-deceptive explanation (stress, embarrassment, humor, accent, cognitive effort). If signals are weak or ambiguous, stay near 0.50 rather than overclaiming.
Only cite timestamps you actually inspected via `video_read`. Stay concise and budget-conscious (<250K tokens).
"""


class ContenderAAgenticAstra(BaseContender):
    contender_id = "c1_agentic_astra"
    description = (
        "Contender A: Pure Agentic GPT-6.3 Astra via client-side video_read "
        "(Within-Subject Baseline -> Coarse Scan -> High-FPS Face-Crop Zoom)"
    )

    def __init__(
        self,
        runner: AstraResponsesRunner,
        reasoning_effort: str = "medium",
        max_turns: int = 6,
        trace_root: Optional[Path] = None,
    ) -> None:
        self.runner = runner
        self.reasoning_effort = reasoning_effort
        self.max_turns = max_turns
        self.trace_root = trace_root or (ARTIFACTS_DIR / "traces" / self.contender_id)

    def predict_clip(self, clip: ClipRecord) -> ContenderPrediction:
        prompt = (
            f"Analyze benchmark clip `{clip.clip_id}` (domain: {clip.domain}, duration: {clip.duration_seconds:.2f}s). "
            "Use `video_read` to inspect audio and frames, zoom into the speaker's face on key moments using "
            "`frames.crop`, log the within-subject baseline and strongest benign explanation, and output the strict JSON."
        )
        res = self.runner.run_client_video(
            video_path=clip.video_path,
            video_id=clip.clip_id,
            instructions=C1_INSTRUCTIONS,
            prompt_text=prompt,
            json_schema=VERITAS_ANALYSIS_SCHEMA,
            schema_name="c1_agentic_astra_eval",
            reasoning_effort=self.reasoning_effort,
            include_logprobs=True,
            max_turns=self.max_turns,
            trace_artifact_dir=self.trace_root / clip.clip_id,
        )
        return build_prediction_from_astra_result(clip, self.contender_id, res)

    def predict_batch(self, clips: list[ClipRecord]) -> list[ContenderPrediction]:
        return [self.predict_clip(c) for c in clips]
