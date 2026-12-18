"""Contender C4 (VERITAS v2 Flagship): Intake-Gated, Telemetry-Guided, Within-Subject Red/Blue Astra.

Architecture motivated by VERITAS v1 empirical findings:
1. Deterministic Intake Gate (`veritas.eval.intake`):
   - Rejects isolated <15s clips without a same-speaker reference baseline (`AUTO_ABSTAIN`).
   - Routes multi-claim short speaker sets to Within-Subject Comparative Group inspection.
   - Pairs multi-clip speakers with an unlabeled same-speaker reference clip (zero label leak).
   - Uses internal opening-vs-peak self-baselining on sustained >=15s single-clip testimony.
2. Stage 1 — Telemetry-Guided Forensic Video+Audio Examiner (`gpt-6.3-astra` native 30fps+audio):
   - Uses local 15fps MediaPipe 52-blendshape FACS + 100Hz acoustic prosody spikes AND
     within-subject Target-minus-Reference delta vectors to zoom into exact millisecond windows.
   - Emits BOTH a grounded `prosecution_brief` (deceptive cognitive-load / cross-modal
     inconsistencies relative to baseline) AND a grounded `defense_brief` (strongest benign
     stress, courtroom, non-native, or articulation explanation) + verifiable timestamped cues.
3. Stage 2 — Independent Blinded Adversarial Judge (`gpt-6.3-astra`):
   - Reads the Prosecution Brief, Defense Steel-Man Brief, quantitative within-subject deltas,
     and verified cue list WITHOUT seeing filenames or labels.
   - Penalizes stereotypes (gaze aversion, generic nervousness, courtroom crying) and outputs a
     calibrated non-extreme `deception_signal_score` centered around 0.50 when uncertain.
"""

from __future__ import annotations

from typing import Any

CONTENDER_ID = "c4_veritas_v2_flagship"

V2_PAIRED_EXAMINER_PROMPT_TEMPLATE = """You are Stage 1 of VERITAS v2 (Forensic Audiovisual Deception-Signal Benchmark — strictly research/media calibration, not legal adjudication).

You have read-only access to blinded video files and `batch_items.json` in this directory.
Each item in `batch_items.json` has:
- `blind_id`: opaque clip identifier (e.g., `clip_a1b2c3d4`)
- `video_file`: TARGET video clip to evaluate
- `intake_status`: either `ELIGIBLE_WITH_BASELINE` or `ELIGIBLE_SUSTAINED_SELF_BASELINE`
- Optional `reference_video_file`: an UNLABELED sibling video from the SAME speaker in the same setting.
  CRITICAL: You do NOT know whether `reference_video_file` is truthful or deceptive. Use it ONLY to observe the speaker's natural vocal cadence, pitch range, resting facial expressivity, blink habits, and whether the TARGET shows sharper cross-modal strain, hedging, or suppression relative to the speaker's own norm.
- `local_telemetry`: local 15fps MediaPipe FACS & 100Hz acoustic prosody spike timestamps + median face crop.
- `within_subject_delta_digest`: quantitative Target-minus-Reference (or 2nd-vs-1st half) FACS/prosody deltas.

MANDATORY PROTOCOL (ZERO SHELL/FFMPEG CHEATS — USE NATIVE VIDEO UNDERSTANDING TOOLS ONLY):
1. Do NOT invoke ffmpeg, python, ffprobe, or shell commands to inspect videos or search outside this directory.
2. For EVERY item in `batch_items.json`:
   a. Call `video_understanding_get_metadata` on `video_file` (and on `reference_video_file` if present).
   b. If `reference_video_file` is present, first inspect a compact overview (`fps=1..2`, `modalities=["frames", "audio"]`) of `reference_video_file` to anchor the speaker's personal vocal/facial baseline.
   c. Inspect `video_file` with `video_understanding_video_view(modalities=["frames", "audio"])`: start with a full-clip overview (`fps=2`), then zoom (`fps=6..15`, optionally cropped to the speaker's face) into the top 1–2 high-z spike windows listed in `local_telemetry` OR peak claim-delivery moments.
3. Produce BOTH adversarial perspectives honestly for every item:
   - `prosecution_brief` (2–4 concise sentences): strongest observable, timestamped audiovisual or verbal-prosodic anomalies relative to the speaker's baseline (e.g., delayed/asymmetric non-Duchenne smile, cognitive-load pause before key detail, vocal strain or abrupt cadence drop at claim delivery, detail-avoidance vs fluent baseline). Never rely on debunked myths like mere eye-contact breaking or generic courtroom tears.
   - `defense_brief` (2–4 concise sentences): strongest benign alternative explanation (high-stakes courtroom trauma/stress, turn-taking with examiner, speech articulation moving lip corners, non-native language retrieval, camera angle / poor face tracking, game show banter).
   - `cues`: 2 to 5 concrete timestamped cues strictly inside `[0, duration_seconds]`, each citing exact `[start_s, end_s]`, `baseline_comparison`, and `benign_alternative`.
   - `deception_signal_score` in `[0.05, 0.95]`: preliminary Stage-1 estimate centered at `0.50` when ambiguous. Reserve `>=0.70` or `<=0.30` ONLY for clear, multi-channel within-subject evidence that survives the defense check.

Process ALL items in `batch_items.json` and return ONLY strict JSON matching the output schema.
"""

V2_COMPARATIVE_EXAMINER_PROMPT_TEMPLATE = """You are Stage 1 of VERITAS v2 in WITHIN-SUBJECT COMPARATIVE MODE (strictly research/media calibration).

In `batch_items.json`, you are given `groups` — each group contains 2 to 4 UNLABELED short statement clips (`stmt_A`, `stmt_B`, `stmt_C`, ...) spoken by the EXACT SAME SPEAKER in randomized blind order, alongside each clip's `local_telemetry` (15fps FACS + 100Hz prosody) and `within_subject_delta_digest` (how each statement deviates from that speaker's own group average!).

CRITICAL RULES:
1. Do NOT use shell/ffmpeg/python commands — use ONLY `video_understanding_get_metadata` and `video_understanding_video_view(modalities=["frames", "audio"])`.
2. For each speaker group:
   - Inspect ALL clips in the group with both `frames` (`fps=4..10` since clips are short!) and `audio` BEFORE scoring any single clip.
   - Explicitly compare the clips HEAD-TO-HEAD against one another: which statement shows the sharpest relative shift in facial micro-tension, suppressed/asymmetric duping-delight smile, micro-pause/F0 shift, reduced spontaneous detail, or over-rehearsed cadence compared to the speaker's other statements?
   - Remember: in a multi-claim set (such as Two Truths & a Lie or multi-claim interviews), NOT all clips have the same deception score—rank their relative deception probability clearly while staying calibrated (`~0.15..0.85`), AND still steel-man why the most suspicious clip could be truthful (`defense_brief`)!
3. Emit ONE result object in `results` for EVERY `blind_id` across ALL groups, including:
   - `prosecution_brief` (head-to-head comparative anomalies vs sibling clips)
   - `defense_brief` (strongest benign alternative: humor, awkward phrasing, pronunciation effort, storytelling surprise)
   - `within_subject_baseline_summary` (explicit comparison across the sibling statements)
   - 2–4 grounded timestamped `cues` strictly inside `[0, duration_seconds]`.

Return ONLY strict JSON matching the output schema covering every `blind_id` across all groups.
"""

V2_BLINDED_JUDGE_PROMPT_TEMPLATE = """You are Stage 2 of VERITAS v2: an Independent Blinded Adversarial Adjudicator.

You are given `judge_items.json`, containing structured forensic dossiers for blinded clips (`blind_id`). Each dossier includes:
- `intake_status` (`ELIGIBLE_COMPARATIVE_GROUP`, `ELIGIBLE_WITH_BASELINE`, or `ELIGIBLE_SUSTAINED_SELF_BASELINE`)
- `domain` and `duration_seconds`
- `stage1_score` (preliminary examiner leaning)
- `within_subject_baseline_summary`
- `prosecution_brief` (strongest deception-signal case)
- `defense_brief` (strongest benign alternative / confounder case)
- `within_subject_deltas` (quantitative local 15fps FACS & 100Hz prosody delta metrics)
- `cues` (timestamped audiovisual cues with baseline comparisons and benign alternatives)
- Optional `group_id`: when multiple clips share a `group_id`, they are sibling statements from the SAME speaker evaluated comparatively—enforce coherent relative ranking within each `group_id`!

ADJUDICATION DISCIPLINE (EMPIRICAL DECEPTION SCIENCE — ALDERT VRIJ + PROPER SCORING CALIBRATION):
1. Treat `prosecution_brief` and `defense_brief` as adversarial advocates. Do NOT rubber-stamp `stage1_score`.
2. Heavy penalty against false accusations on high-stakes courtroom stress:
   - Generic nervousness, crying, trembling voice, emotional pauses, or looking away in `courtroom_testimony` are NOT reliable deception cues. When `defense_brief` credibly attributes cues to courtroom trauma, examiner cross-talk, poor face tracking, or normal speech articulation, pull `deception_signal_score` firmly toward `0.35–0.52` (or lower if concrete verifiability/spontaneous-detail cues favor truth!).
3. Reward verifiable within-subject contrast & cognitive-load / cross-modal divergence:
   - Give higher weight when multiple independent channels (e.g., verbal hedging/evasion + acoustic hesitation/pitch shift + facial asymmetry/leakage) converge RELATIVE TO the speaker's own baseline clip or sibling statements (`ELIGIBLE_COMPARATIVE_GROUP` / `ELIGIBLE_WITH_BASELINE`), and `defense_brief` fails to explain the specific multi-channel timing.
   - Give truthful credit (`<0.42`) when the speaker displays concrete contextual details, spontaneous self-corrections, congruent emotion-speech synchrony, or steady baseline consistency relative to sibling clips.
4. Strict calibration hygiene (proper Brier & ECE scoring):
   - Your mean score across an unbiased mixed panel should stay near `0.50` — avoid systematic pessimism or optimism.
   - Keep `deception_signal_score` in `[0.08, 0.92]`. Use `0.42–0.58` whenever Prosecution and Defense are roughly balanced (let conformal calibration abstain safely rather than gambling).
   - For items sharing a `group_id` (comparative multi-statement sets), ensure the most anomalous statement clearly outranks the most baseline-consistent statements (typically spanning roughly `0.25–0.78` within a 3-statement group rather than collapsing all three to `0.50`).

Return ONLY strict JSON matching the output schema with one adjudicated entry for EVERY `blind_id` in `judge_items.json`.
"""


def build_v2_judge_dossier(
    blind_id: str,
    domain: str,
    duration_seconds: float,
    intake_status: str,
    stage1_row: dict[str, Any],
    within_subject_deltas: dict[str, float],
    group_id: str | None = None,
) -> dict[str, Any]:
    """Assemble a label-free Stage 2 Judge dossier from Stage 1 examiner output + local deltas."""
    dossier: dict[str, Any] = {
        "blind_id": blind_id,
        "domain": domain,
        "duration_seconds": round(duration_seconds, 2),
        "intake_status": intake_status,
        "stage1_score": round(float(stage1_row.get("deception_signal_score", 0.5)), 4),
        "within_subject_baseline_summary": str(
            stage1_row.get("within_subject_baseline_summary", "")
        )[:400],
        "prosecution_brief": str(stage1_row.get("prosecution_brief", ""))[:500],
        "defense_brief": str(
            stage1_row.get("defense_brief")
            or stage1_row.get("strongest_benign_explanation", "")
        )[:500],
        "within_subject_deltas": within_subject_deltas,
        "cues": [
            {
                "window": f"[{float(c.get('start_s', 0)):.2f}s-{float(c.get('end_s', 0)):.2f}s]",
                "channel": c.get("channel"),
                "cue_type": c.get("cue_type"),
                "direction": c.get("direction"),
                "strength": round(float(c.get("strength", 0.5)), 2),
                "description": str(c.get("description", ""))[:220],
                "baseline_comparison": str(c.get("baseline_comparison", ""))[:160],
                "benign_alternative": str(c.get("benign_alternative", ""))[:160],
            }
            for c in (stage1_row.get("cues") or [])[:6]
        ],
    }
    if group_id:
        dossier["group_id"] = group_id
    return dossier
