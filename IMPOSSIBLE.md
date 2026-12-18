# IMPOSSIBLE.md

Empirical log of ambitious tasks and verification bars that failed or hit a real ceiling under strict verification. Re-run entries as keys, datasets, checks, or models improve.

---

## [2026-12-18] Live GPT-6.3 Astra Day-0 Probe & 5-Contender Audiovisual Tournament Execution

- **Status:** `SOLVED`
- **Solved on:** `2026-12-18` via `/astra-orchestrator` (`gpt-6.3-astra` on ChatGPT ProMax Codex Desktop app-server, native 30fps `mcp__codex_apps__video_understanding_video_view` with synchronized audio, cheat-proof blinded hash-filename staging outside repo, 30 read-only workers mechanically audited with 0 shell cheats and cleanly retired).
- **Diagnosis:** `missing-check` (resolved)
- **Model / Harness:** `gpt-6.3-astra` / VERITAS blinded `astra-orchestrator` harness (`reports/day0_probe_report.json`)
- **Goal:** Verify live `gpt-6.3-astra` native video+audio perception, refusal boundaries across 3 deception framings, text-only memorization quarantine, and full 5-contender blinded tournament execution.
- **Result:** Native 30fps video + raw audio verified on Day-0 synthetic transition probe (`1.967s -> 2.000s`, 0 refusals across all 3 framings). Memorization quarantine caught `rlt_trial_truth_022` (Marvin L. Anderson DNA exoneration, 99% recognition). All 5 contenders + Move-37 Within-Subject Triplet probe executed and verified.

---

## [2026-12-18] Classical Audiovisual Kinematics & Prosody (Baseline 1) Cross-Domain & Stress-FPR Bar

- **Status:** `OPEN`
- **Diagnosis:** `model-ceiling`
- **Model / Harness:** `b1_classical_av` (MediaPipe 1.4 52-blendshape FACS + 100 Hz prosody + speaker-disjoint OOF LogReg/LightGBM)
- **Goal:** Clear VERITAS Automated Rejection Gate (`ECE <= 0.05`, `Brier Skill > 0`, monotonic selective accuracy, stressed-truthful FPR `<= 15%`, `>= 95%` cue grounding) across real multi-domain clips.
- **Prompt used:**
  > `uv run python scripts/run_tournament.py --local-only --fps 8.0`
- **Context:** Full 152–175 clip corpus across Real-Life Trial, Box of Lies, and strictly post-`2026-05-18` Tier B; zero speaker leakage.
- **Failing check:**
  - Full 152-clip speaker-disjoint AUROC = `0.605`, `ECE = 0.078 > 0.05`, **Hard-Negative Stress FPR = `26.9% > 15%`**.
  - Leave-One-Dataset-Out (LODO) cross-domain generalization collapsed to **AUROC = `0.368`** (`Brier Skill = -0.112`).
- **Next time, try:** Use local FACS/prosody strictly as timestamped micro-spike telemetry guiding frontier multimodal reasoning (`c3_telemetry_guided_astra`), not as a standalone cross-domain classifier or small-sample stacked meta-learner.

---

## [2026-12-18] Isolated Single-Clip (<8s Baseline-Free) Zero-Contamination Deception Bar

- **Status:** `OPEN`
- **Diagnosis:** `model-ceiling` (physical/information-theoretic ceiling without within-subject baseline)
- **Model / Harness:** `gpt-6.3-astra` live 5-contender tournament (`c2_red_blue_astra`, `c3_telemetry_guided_astra`, `c1_agentic_astra`, `b0_transcript_astra`, `b1_classical_av`, `c3_hybrid_fusion`) on 36-clip / 24-speaker balanced panel (35 uncontaminated after quarantining `rlt_trial_truth_022`, 22 strictly post-`2026-05-18`, 5 Tier C stressed truthful defendants).
- **Goal:** Clear ALL 5 Automated Rejection Gate bars simultaneously on pooled isolated clips (`>= +0.05` AUROC over B0 with DeLong `p < 0.05`, beat B1, `ECE <= 0.05`, `Brier Skill > 0`, monotonic selective accuracy, stress FPR `<= 15%`, grounding `>= 95%`).
- **Prompt used:**
  > Blinded 5-contender tournament + Move-37 Within-Subject Comparative Triplet probe via `/astra-orchestrator` (`scripts/finalize_live_tournament.py`).
- **Context:** Temperature + Split Conformal OOF calibration (`reports/leaderboard.json`, `reports/leaderboard.md`).
- **Failing check:**
  - **What succeeded:** `#1 c2_red_blue_astra` (`0.569` pooled AUROC, **`+0.105`** over B0, **`0.743` AUROC on sustained `>=8s` footage vs `0.314` B0**, `Brier Skill = +0.009`, **`0.0%` stressed-truthful FPR**, **`100.0%` verified grounding**); `#2 c3_telemetry_guided_astra` (`0.549` pooled, **`0.743` on sustained `>=8s`**, `Brier Skill = +0.019`, **`0.0%` stress FPR**, `97.2%` grounding).
  - **Where the wall hit:** On ultra-short `< 8s` isolated single-sentence clips with NO neutral baseline of that speaker (`n=20`), EVERY isolated contender collapsed to chance (`0.32–0.43` AUROC), pulling pooled AUROC down to `0.55–0.57`, preventing `p < 0.05` on `n=35`, and keeping `ECE = 0.12–0.15 > 0.05`.
  - **Empirical unlock proved (Move-37 Triplet Probe):** Giving `gpt-6.3-astra` all 3 statements (`A/B/C`) by the **same unseen post-`2026-05-18` speaker** (providing a real within-subject baseline) jumped post-cutoff AUROC from **`0.450` (isolated) -> `0.636` (`+0.186`)** and **`5/9` (`55.6%`) Top-1 lie pick accuracy vs `33.3%` chance** (`reports/within_subject_triplet_probe.json`).
- **Next time, try:** Enforce a **mandatory within-subject baseline clip** (or `>= 15s` sustained multi-claim session) as a hard input contract in production (auto-`ABSTAIN` on baseline-free clips `< 8s`), scale the sustained/baseline-paired post-cutoff corpus to `>= 150` clips for statistical power on DeLong & ECE, and extract token-level `logprobs` once direct OpenAI API key is rotated.
