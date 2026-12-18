# IMPOSSIBLE.md

Empirical log of ambitious tasks and verification bars that failed or hit a real ceiling under strict verification. Re-run entries as keys, datasets, checks, or models improve.

---

## [2026-12-18] Live GPT-6.3 Astra Day-0 Probe & 5-Contender Audiovisual Tournament

- **Status:** `OPEN`
- **Diagnosis:** `missing-check`
- **Model / Harness:** `gpt-6.3-astra` / VERITAS client-side `video_read` + Responses API harness (`openai 3.73.0`)
- **Goal:** Prove (or falsify) that `gpt-6.3-astra` native audiovisual contenders (`c1_agentic_astra`, `c2_red_blue_astra`, `c3_hybrid_fusion`) beat both Transcript-Only (`b0_transcript_astra`, >= +0.05 AUROC, DeLong p < 0.05) and Classical AV (`b1_classical_av`) on uncontaminated, speaker-disjoint, cross-domain clips with `ECE <= 0.05`, stressed-truthful FPR `<= 15%`, and `>= 95%` verified cue grounding.
- **Prompt used:**
  > Step 0 Day-0 live API + client-side `video_read` + `logprobs` + policy-boundary probe (`scripts/day0_probe.py`), followed by the frozen 5-contender tournament (`scripts/run_tournament.py`).
- **Context:** Local environment `OPENAI_API_KEY` (`sk-proj-...REMA`) returned `401 Unauthorized` against `POST /v1/responses`. All local harnesses, 152 real clips (63 speakers across Real-Life Trial, Box of Lies, and strictly post-2026-05-18 Tier B), 17 unit/E2E tests, Baseline 1 classical benchmark, and Forensic Workbench UI are built and verified.
- **Failing check:** `uv run python scripts/day0_probe.py` -> `openai.AuthenticationError: Error code: 401 - Incorrect API key provided`.
- **Next time, try:** Rotate a valid `OPENAI_API_KEY` into the environment or `.env`, run `uv run python scripts/day0_probe.py` to map Astra's live `video_read`/`logprobs`/refusal boundaries, then execute `uv run python scripts/run_tournament.py --budget-usd 15.0 --memorization-audit`.

---

## [2026-12-18] Classical Audiovisual Kinematics & Prosody (Baseline 1) Cross-Domain & Stress-FPR Bar

- **Status:** `OPEN`
- **Diagnosis:** `model-ceiling`
- **Model / Harness:** `b1_classical_av` (MediaPipe 1.4 52-blendshape FACS + 100 Hz F0/jitter/shimmer/pause prosody + cross-modal AV sync + speaker-disjoint OOF LogReg/LightGBM + Platt/Conformal calibration)
- **Goal:** Clear VERITAS Automated Rejection Gate (`ECE <= 0.05`, `Brier Skill > 0`, monotonic selective accuracy, stressed-truthful FPR `<= 15%`, `>= 95%` cue grounding) across 152 real clips (63 speakers, 3 domains).
- **Prompt used:**
  > `uv run python scripts/run_tournament.py --local-only --fps 8.0`
- **Context:** 152 real videos (`real_life_trial`: 121 clips / 56 speakers; `box_of_lies`: 25 clips / 5 speakers; `post_cutoff_2026_bluff`: 6 clips / 2 speakers; 26 Tier C truthful courtroom defendant/victim stress controls). Zero speaker leakage (`GroupKFold` by true speaker ID) and `703/703` (100.0%) deterministically grounded cues.
- **Failing check:**
  - Speaker-disjoint within-corpus AUROC = `0.605` (95% speaker-clustered CI `0.508–0.734`; `box_of_lies: 0.675`, `real_life_trial: 0.607`, `post_cutoff_2026_bluff: 0.125`), selective accuracy rose monotonically (`56.6%` at 100% -> `65.2%` at 30% coverage), `Brier Skill = +0.004`, **REJECTED** on `ECE = 0.078 > 0.05` and **Hard-Negative Stress FPR = `26.9% > 15%`**.
  - Leave-One-Dataset-Out (LODO) cross-domain generalization collapsed to **AUROC = `0.368`** (`real_life_trial` zero-shot `0.337`, `ECE = 0.151`, `Brier Skill = -0.112`).
- **Next time, try:** Test whether `gpt-6.3-astra`'s native semantic + prosodic + face-crop `video_read` contenders (`c1_agentic_astra`, `c2_red_blue_astra`, `c3_hybrid_fusion`) overcome cross-domain arousal inversion and lower stressed-truthful FPR below `15%` once `OPENAI_API_KEY` is rotated.
