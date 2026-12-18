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
4. **VERITAS v2 Flagship & 5-Contender Scientific Tournament (`src/veritas/contenders/`, `src/veritas/eval/intake.py`):**
   - `c4_veritas_v2_flagship` (**v2 Flagship**): Mechanical zero-leakage Intake Gate (`AUTO_ABSTAIN` on isolated `<15s` clips without a speaker baseline; within-subject comparative group or unlabeled reference baseline pairing; sustained `>=15s` self-baselining) + local 15fps MediaPipe FACS & 100 Hz prosody spike telemetry + Stage-1 Dual Prosecution/Defense Examiner → Stage-2 Independent Blinded Adversarial Judge.
     - **Balanced `n = 120` Cohort (52 speakers):** `0.695` AUROC (`+0.152` over Classical FACS+Prosody, DeLong `p = 0.025`), `0.0%` stressed-truthful FPR across 25 courtroom controls, `+0.091` Brier Skill, `99.2%` verified grounding (`reports/leaderboard_v2_120.md`).
     - **Extended Post-May 2026 Zero-Contamination Cohort (`n = 175`, 44 unseen speakers, `2026-05-21`–`2026-10-26`):** `#1` overall at `0.544` calibrated / `0.563` raw AUROC (`+0.081` vs Classical FACS, `ECE = 0.064`, `98.8%` grounding), reaching `0.722–0.750` on same-speaker self-confessed interviews and `0.673–0.685` on Two Truths & a Lie while honestly failing universal single-role gating (`reports/leaderboard_post_cutoff_150.md`).
   - `b0_transcript_astra`: Transcript-only GPT-6.3 Astra (verbal + memorization floor).
   - `b1_classical_av`: 100% local MediaPipe 52-blendshape FACS + 100 Hz prosody + cross-modal sync (OOF LogReg + LightGBM).
   - `c1_agentic_astra`: Pure Agentic Astra `video_read` (Within-Subject Baseline → Coarse Scan → High-FPS `frames.crop` Zoom).
   - `c2_red_blue_astra`: Adversarial Red/Blue Cross-Examination (Prosecutor + Defense benign-confounder passes → Judge).
   - `c3_telemetry_guided_astra` / `c3_hybrid_fusion`: Local 15–30fps FACS & 100 Hz prosody spike telemetry guiding Astra targeted `video_read` zoom.
5. **Auditable Forensic Workbench & Live ProMax Video Analyzer (`src/veritas/workbench/`, `src/veritas/astra/codex_live_runner.py`):**
   - FastAPI + Frost-and-Slate archival forensic UI (`Taste Skill 2.6`) with **Forensic Inspector** (266+ clips, synchronized video playback, clickable multi-lane cue timeline, proportional conformal confidence ruler with shaded `ABSTAIN` zone, verified MediaPipe crop filmstrips, mandatory Defense counter-explanations), **Analyze Video** (drag-and-drop MP4/MOV/WebM/MKV upload + optional same-speaker neutral baseline powered live by `gpt-6.3-astra` via ChatGPT ProMax Codex Desktop CLI with `$0` API spend), and **Benchmark & Gate** (paired `n = 120` + extended `n = 175` post-May 2026 leaderboards).

---

## Quickstart

```bash
# 1. Install dependencies (Python 3.12 via uv)
uv sync

# 2. Run verification test suite (33 unit, zero-leakage property, calibration, grounding, blind-staging & live upload E2E tests)
uv run pytest -v

# 3. Direct OpenAI API mode (requires valid OPENAI_API_KEY)
uv run python scripts/day0_probe.py
uv run python scripts/run_tournament.py --budget-usd 15.0 --memorization-audit

# 4. VERITAS v2 Flagship n=120 Blinded Astra Orchestrator mode (ChatGPT/Codex ProMax subscription, $0 API spend)
uv run python scripts/prepare_v2_tournament_120.py
# (Spawn read-only blinded Stage-1 & Stage-2 workers against ~/.agent-scratch/veritas_blind/* via astra_spawn, then:)
uv run python scripts/finalize_v2_tournament_120.py

# 5. Acquire/expand datasets (Real-Life Trial + Box of Lies + strictly post-2026-05-18 Tier B)
uv run python scripts/acquire_data.py --bol-episodes 6
uv run python scripts/ingest_post_cutoff.py --help

# 6. Launch the Auditable Forensic Workbench UI
uv run uvicorn veritas.workbench.app:app --host 127.0.0.1 --port 8765
```
