# VERITAS — Calibrated Multimodal Deception-Signal Benchmark & Forensic Workbench

**VERITAS** is a contamination-proof evaluation harness, calibrated confidence engine, 5-contender scientific tournament, and auditable *Lie to Me*-style Forensic Workbench built around **GPT-6.3 Astra** (`gpt-6.3-astra`) native `video_read` and synchronized audio understanding.

> **Lawful Scope & Scientific Honesty:** VERITAS measures calibrated statistical deception-signal estimates with explicit Split Conformal intervals and mandatory `ABSTAIN` zones for research benchmarking, forensic consistency auditing, and consented media/game analysis. It is **not** a magic polygraph and is prohibited for autonomous hiring, workplace/education screening (EU AI Act Art. 5), legal verdicts, or unconsented biometric profiling.

---

## Architecture

1. **Client-Side Local `video_read` Engine (`src/veritas/astra/`):**
   - Executes `video_read` in `execution="client"` mode with `store=false` (Zero Data Retention): raw video never leaves local storage unless explicitly configured.
   - Supports dynamic `frames.fps`, source-pixel `frames.crop` before resize, synchronized mono 16 kHz WAV audio slices (`>= 12.5 ms`), `message.output_text.logprobs`, exact USD cost tracking, and hard guards below the **272,000 input-token pricing cliff** (`<= 250K`) and **64 MiB decoded-audio cap** (`<= 58 MiB`).
2. **Layer-1 Spec & Layer-2 Automated Rejection Gate (`EVAL_SPEC.md`, `src/veritas/eval/`):**
   - **Speaker-Disjoint & Cross-Dataset Splits (`splits.py`):** Hard-fails on any speaker overlap (`S01–S56` true speaker mapping on Real-Life Trial, celebrity/host speakers on Box of Lies), cross-dataset speaker overlap, or pre-cutoff (`<= 2026-05-18`) dates in Tier B.
   - **Out-of-Fold Platt + Split Conformal Calibration (`calibration.py`):** Strictly speaker-disjoint calibration outputting `(calibrated_prob, ci_low, ci_high, decision ∈ {TRUTHFUL, DECEPTIVE, ABSTAIN})`, `ECE`, `Brier Skill Score`, `AURC` selective risk-coverage, speaker-clustered bootstrap 95% CIs, and paired **DeLong's test** against Baselines 0 & 1.
   - **Deterministic Evidence Grounding Verifier (`grounding.py`):** Audits every cited cue against actual video duration, midpoint frame extraction, face-presence checks, non-silent audio RMS checks, and Astra `video_read` coverage traces.
   - **Memorization & Modality Ablations (`ablations.py`):** Text-only pretraining memorization quarantine + muted video, audio-only, and background-stripped face-crop generators.
3. **High-FPS Local Kinematics & Prosody Engine (`src/veritas/features/`):**
   - MediaPipe 1.4 `FaceLandmarker` (52 ARKit digital FACS blendshapes + 3D head pose + smile/brow asymmetry + non-Duchenne ratio + blink bursts + 40–350ms transient spike detector).
   - 100 Hz acoustic prosody (autocorrelation F0 pitch, local jitter/shimmer, VAD hesitation pauses, syllabic speech rate, spectral centroid, and cross-modal AV lag correlation).
4. **5-Contender Scientific Tournament (`src/veritas/contenders/`):**
   - `b0_transcript_astra`: Transcript-only GPT-6.3 Astra (verbal + memorization floor).
   - `b1_classical_av`: 100% local MediaPipe 52-blendshape FACS + 100 Hz prosody + cross-modal sync (OOF LogReg + LightGBM).
   - `c1_agentic_astra`: Pure Agentic Astra `video_read` (Within-Subject Baseline → Coarse Scan → High-FPS `frames.crop` Zoom).
   - `c2_red_blue_astra`: Adversarial Red/Blue Cross-Examination (Prosecutor + Defense benign-confounder passes → `logprobs` Judge).
   - `c3_hybrid_fusion`: Local 15–30fps FACS & 100 Hz prosody spike telemetry guiding Astra targeted `video_read` zoom + speaker-disjoint stacked meta-fusion.
5. **Auditable Forensic Workbench (`src/veritas/workbench/`):**
   - FastAPI + single-page Forensic Timeline UI displaying synchronized video playback, clickable verified cue markers, calibrated posterior + conformal confidence ruler with shaded `ABSTAIN` zone, extracted crop filmstrips, mandatory Defense benign counter-explanations, local FACS/prosody telemetry, and the live Tournament Leaderboard & Gate audit.

---

## Quickstart

```bash
# 1. Install dependencies (Python 3.12 via uv)
uv sync

# 2. Run verification test suite (20 unit, leakage, calibration, grounding, blind-staging & E2E tests)
uv run pytest -v

# 3. Direct OpenAI API mode (requires valid OPENAI_API_KEY)
uv run python scripts/day0_probe.py
uv run python scripts/run_tournament.py --budget-usd 15.0 --memorization-audit

# 4. Blinded Astra Orchestrator mode (uses GPT-6.3 Astra via ChatGPT/Codex subscription)
uv run python scripts/prepare_tournament_panel.py
# (Spawn read-only blinded workers against ~/.agent-scratch/veritas_blind/* via astra_spawn, then:)
uv run python scripts/finalize_live_tournament.py

# 5. Acquire/expand datasets (Real-Life Trial + Box of Lies + strictly post-2026-05-18 Tier B)
uv run python scripts/acquire_data.py --bol-episodes 6
uv run python scripts/ingest_post_cutoff.py --help

# 6. Launch the Auditable Forensic Workbench UI
uv run uvicorn veritas.workbench.app:app --host 127.0.0.1 --port 8765
```
