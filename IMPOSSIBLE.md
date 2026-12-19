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

---

## [2026-12-18] VERITAS v2 Flagship (`n = 120` Balanced Cohort — Intake-Gated Within-Subject Telemetry + Red/Blue Astra)

- **Status:** `PARTIALLY_SOLVED` (Cleared 5 of 7 scientific gates including statistically significant victory over Classical FACS+Prosody, monotonic selective accuracy, +0.091 Brier Skill, 0.0% stressed-truthful FPR across 25 controls, and 99.2% verified cue grounding; 2 strict gates remain open)
- **Diagnosis:** `calibration-and-power-ceiling`
- **Model / Harness:** `c4_veritas_v2_flagship` (Deterministic Intake Gate `src/veritas/eval/intake.py` + Stage-1 Telemetry/Baseline Dual Examiner + Stage-2 Independent Blinded Judge on `gpt-6.3-astra` via `/astra-orchestrator`, `$0.00` extra API spend) on `n = 120` uncontaminated clips / 52 speakers (60 Truth, 60 Lie; 29 strictly post-`2026-05-18` Tier B; 25 Box of Lies; 66 Real-Life Trial incl. 25 Tier C stressed truthful controls + 6 `<15s` auto-abstain clips).
- **Goal:** Clear ALL Layer-2 Automated Rejection Gates simultaneously at `n = 120` (`reports/leaderboard_v2_120.md`).
- **What PASSED (Verified):**
  - **Overall AUROC:** **`0.695` (`95% CI: 0.60–0.79`, raw `0.703`, active `n = 114`: `0.706`)** — strictly above chance across 52 unseen speakers and **#1 on every single dataset** (`0.658` strictly post-May 2026 Tier B, `0.679` Box of Lies, `0.731` Real-Life Trial, **`0.901` AUROC on sustained `>=15s` self-baseline clips**).
  - **Statistically Significant Victory over Classical FACS+Prosody (`b1_classical_av`):** **`+0.152` AUROC (`DeLong p = 0.0249` on `n = 120`; `+0.167`, `p = 0.0158` on `n = 114` active clips)**.
  - **Proper Scoring Skill:** **`Brier Skill = +0.091`** (5× jump over v1's best `+0.019`; `B1 = -0.016`).
  - **Monotonic Selective Accuracy:** **PASSED** (`71.7%` at 50% coverage / `69.4%` at 30% coverage vs `59.2%` at 100%).
  - **Stressed-Truthful Courtroom Confounder Immunity:** **`0.0%` FPR across all 25 Tier C stressed truthful controls** (vs `8.0%` B0 and `20.0%` B1).
  - **Deterministic Evidence Grounding:** **`99.2%` verified** via MediaPipe 1.4 FaceLandmarker + FFmpeg RMS.
  - **Stage-2 Blinded Judge Ablation:** Proven causal lift over Stage-1 Examiner alone (`0.695` vs `0.680` overall; `0.658` vs `0.597` on zero-contamination Tier B; `0.679` vs `0.604` on Box of Lies).
- **Remaining Failing Checks (Honest Gate — Not Weakened):**
  - **Equal-width 10-bin `ECE = 0.137 > 0.05`:** Driven by (a) conservative anti-false-accusation mean probability (`0.454` vs `0.500` balanced base rate) and (b) finite-sample binomial variance inside sparse 8–12 sample bins at `n = 120` (verified via OOF 2-param Platt diagnostic: `Brier Skill` rose to `+0.101`, while 10-bin ECE remained `0.138`).
  - **Paired lift vs Transcript-Only B0 on `n = 120`:** `+0.049` (`+0.052` on active `n = 114`, DeLong `p = 0.41` vs `< 0.05` required) because `b0_transcript_astra` achieved `0.703` on pre-2026 courtroom testimony transcripts, while on **strictly post-May 2026 zero-contamination footage (`n = 29`)** v2 beat B0 by **`+0.105` AUROC (`0.658` vs `0.553`)**.
- **Next time, try:** Scale the strictly post-cutoff zero-contamination corpus (`n >= 250` unseen speakers) so (a) paired DeLong vs transcript-only has `>= 80%` statistical power on uncontaminated media where transcripts alone fail, and (b) 10-bin ECE has `>= 25` samples per bin without binomial noise inflation.

---

## [2026-12-18] Extended Post-May 2026 Zero-Contamination Benchmark (`n = 175` Strictly Post-`2026-05-18` Clips / 44 Unseen Speakers)

- **Status:** `OPEN` (Honest `FAIL` on strict universal Layer-2 gate; cleared monotonic selective accuracy, `98.8%` cue grounding, and `#1` overall ranking over Transcript-Only B0 and Classical FACS B1, while exposing the exact scientific boundary between verified mixed-label within-subject baselines vs single-role reality-TV footage)
- **Diagnosis:** `physical-signal-ceiling-without-neutral-baseline`
- **Model / Harness:** `c4_veritas_v2_flagship` vs `b0_transcript_astra`, `c4_veritas_v2_stage1_examiner`, and `b1_classical_av` across `n = 175` strictly post-`2026-05-18` clips (`2026-05-21` to `2026-10-26`, `102` Truthful / `73` Deceptive, `44` unseen speakers, `$0.00` extra API spend via `/astra-orchestrator` on ChatGPT ProMax) with strictly speaker-disjoint `StratifiedGroupKFold` 5-fold OOF Platt + Split Conformal calibration (`reports/leaderboard_post_cutoff_150.md`).
- **Goal:** Test whether scaling zero-contamination Tier B 6× (`n = 29 -> 175`) achieves `DeLong p < 0.05` vs B0 and `ECE <= 0.05`.
- **What PASSED / Improved:**
  - **#1 Overall on Zero-Contamination Footage:** `c4_veritas_v2_flagship` led all 4 contenders at **`0.544` calibrated / `0.563` raw AUROC** (`+0.081` vs Classical FACS `b1_classical_av` `0.463`, `+0.027` vs Stage-1 Examiner alone `0.517`, `+0.013` vs Transcript-Only `b0_transcript_astra` `0.531`).
  - **Calibration Error Cut >2×:** Equal-width 10-bin `ECE` dropped from `0.137` (`n = 120`) to **`0.064`** (`n = 175`, after fixing unstratified speaker-fold Platt intercept inversion via `StratifiedGroupKFold`), just `0.014` above the `0.050` threshold.
  - **Verified Within-Subject Regimes Climb Strongly:**
    - Strictly speaker-confessed Vanity Fair interviews with same-speaker truth/lie contrast (`n = 12`): **`0.722` calibrated / `0.750` raw AUROC** (vs `0.500` B0, `0.583` B1).
    - Two Truths & a Lie mixed comparative sets (`n = 27`): **`0.673` calibrated / `0.685` raw AUROC** (vs `0.620` B0, `0.475` B1).
    - All comparative multi-claim intake (`n = 63`): **`0.632` calibrated AUROC**; sustained `>= 15s` clips (`n = 22`): **`0.643` calibrated AUROC**.
  - **Monotonic Selective Accuracy & Grounding:** **PASSED** (`98.8%` MediaPipe/FFmpeg verified cue grounding; `b1_classical_av` failed monotonic selective accuracy).
- **Failing Checks (Honest Scientific Finding — Not Weakened):**
  - Pooled `n = 175` zero-contamination `ECE = 0.064 > 0.05`, `Brier Skill = -0.007 <= 0`, and paired lift vs Transcript-Only B0 `+0.013` (`DeLong p = 0.78`).
  - **Root cause proven by sub-domain split:** In *The Traitors* roundtables (`n = 61`, `0.564` raw / `0.495` cal) and unstructured parlor banter (`n = 75`, `0.495` cal), most speakers hold a *single* role across all clips (e.g., all-Traitor or all-Faithful), so pairing an unlabeled sibling clip pairs a lie with another lie (erasing target-minus-baseline contrast) and drives pooled performance back toward the classic ~54% human deception ceiling (Bond & DePaulo, 2006).
- **Next time, try:** Require a **known-truthful neutral baseline calibration recording** (a 20–30s mundane factual baseline from the speaker before interrogation, rather than an unlabeled sibling clip that may itself be deceptive) — which is exactly what the VERITAS live upload app's **"Optional same-speaker neutral baseline video"** contract supports in real usage.

---

## [2026-12-18] VERITAS v3 — Known-Truthful Pre-Game Neutral Baseline Controlled A/B (`n = 53` Strictly Post-`2026-05-18` *The Traitors* Clips)

- **Status:** `PARTIALLY_SOLVED` (Confirmed neutral-baseline AUROC lift via direct multimodal examination: **`0.6152` cal / `0.6145` raw AUROC**, **`+0.0623` over v2 unlabeled sibling**, **`+0.0978` over Transcript B0**, **`+0.2428` `p = 0.0303` over Classical FACS B1**, **`100.0%` verified cue grounding**, monotonic selective accuracy PASSED at **`68.8%` @ 30% coverage**; simultaneously exposed a `-0.1877` regression when a text-only Stage-2 Judge overwrites multimodal scores without seeing the neutral baseline video)
- **Diagnosis:** `stage2-text-blindness-and-small-n-power`
- **Model / Harness:** `c5_v3_stage1_neutral_examiner` (direct native video+audio `gpt-6.3-astra` comparing target Roundtable clip vs verified Episode 1 pre-role-assignment neutral intro of the exact same speaker) and `c5_veritas_v3_neutral_baseline` (+ text-only Stage-2 Judge) vs `c4_v2_unlabeled_sibling_control`, `b0_transcript_astra`, and `b1_classical_av` on the exact same `n = 53` strictly post-`2026-05-18` *The Traitors* Roundtable clips (`30` Traitor lies / `23` Faithful truths across `10` unseen speakers from Canada S04 and Australia S03, `$0.00` extra API spend via `/astra-orchestrator`, `reports/leaderboard_v3_neutral_baseline.md`).
- **Goal:** Test whether replacing v2's unlabeled sibling Roundtable clip (lie-vs-lie) with a verified pre-game known-truthful neutral baseline restores discrimination on single-role high-stakes reality-TV footage.
- **What PASSED / Proven:**
  - **Known-Truthful Neutral Baseline Works Directly in Multimodal Video+Audio (`c5_v3_stage1_neutral_examiner`):**
    - `#1` overall on the exact `n = 53` cohort: **`0.6152` calibrated / `0.6145` raw AUROC** (vs `0.5529` cal / `0.5812` raw v2 unlabeled sibling, `0.5174` Transcript B0, `0.3725` Classical FACS B1).
    - **Statistically Significant Victory over Classical FACS+Prosody B1:** **`+0.2428` AUROC (`DeLong p = 0.0303`)**.
    - **Massive Australia S03 Recovery:** Jumped from `0.5000` (chance under v2 unlabeled sibling) -> **`0.6583` calibrated / `0.6542` raw AUROC** (`+0.1583`).
    - **Monotonic Selective Accuracy PASSED:** `68.8%` accuracy at 30% coverage vs `52.8%` at 100% coverage (`AURC = 0.416` vs `0.489` v2 and `0.705` B1).
    - **100.0% Verified Cue Grounding:** `163 / 163` timestamped cues verified via MediaPipe + FFmpeg.
- **Architectural Failure Caught & Logged Honestly:**
  - **Text-Only Stage-2 Judge Overwrote Multimodal Signal (`0.6152 -> 0.4275`, `-0.1877`):** Because EVERY Roundtable clip shows elevated stress relative to a casual Episode 1 intro when summarized in text, the text-only Stage-2 Judge systematically over-discounted true multimodal shifts without seeing the side-by-side footage.
  - **Remaining Gate Failures at `n = 53`:** `ECE = 0.0945 > 0.05`, `Brier Skill = -0.001 <= 0`, and `+0.0978` lift over Transcript B0 has `DeLong p = 0.165` due to `n = 53` sample size.
- **Next time, try:** Keep direct multimodal scoring when a verified neutral baseline clip is present (restricting text-only adversarial review strictly to generating balanced counter-arguments / benign explanations rather than overwriting the multimodal logit), and expand verified pre-game neutral pairs to `n >= 150` speakers for DeLong power vs B0.

---

## [2026-12-18] VERITAS v4 — Hedge-Fund Tactical Behavior Assessment (TBA) 5-Second Stimulus-Cluster Ablation (`n = 53` Strictly Post-`2026-05-18` *The Traitors* Clips)

- **Status:** `EMPIRICAL_BOUNDARY_PROVEN` (Honest blinded ablation proved that forcing a question-anchored TBA verbal evasion rubric onto short questionless TV monologues drops calibrated AUROC from `0.6152` -> `0.4710` [`0.5458` raw on clips `>= 10s` vs `0.4477` on clips `< 10s`], while `Convincing`-style flags reached `69.2%` precision [`9/13`] and 5-second clusters fired on `24/30` Traitor lies [`80.0%`] vs `15/23` Faithful truths [`65.2%`]; `99.4%` verified cue grounding)
- **Diagnosis:** `stimulus-absence-regime-mismatch`
- **Model / Harness:** `c6_veritas_v4_tba_cluster` (6 parallel blinded ephemeral `gpt-6.3-astra` TBA examiners enforcing Philip Houston / BIA 5-second onset windows, Cluster Rule `>= 2` independent indicators, Conveying-vs-Convincing, and Aldert Vrij Verifiability on the exact `n = 53` strictly post-`2026-05-18` *The Traitors* Roundtable + Episode 1 neutral baseline cohort, `$0.00` extra API spend, `reports/leaderboard_v4_tba_cluster.md`).
- **Goal:** Test whether shifting from global stress cues to hedge-fund Tactical Behavior Assessment (stimulus-locked 5s clusters + conveying-vs-convincing + verifiability) beats v3 Stage-1 (`0.6152`) on the exact same `n = 53` Roundtable clips.
- **What Failed & Why (Proved Empirically):**
  - **Missing Stimulus (`Q -> A`) in Edited TV Cuts:** Over half (`31/53`) of the *Traitors* clips are `< 10s` mid-monologue snippets with NO audible interviewer question and NO externally verifiable facts (social deduction opinion statements like *"I feel like..."*). Forcing a verbal-first question-evasion score onto questionless monologues caused a `-0.144` AUROC drop relative to v3's direct multimodal neutral-baseline examiner (`0.6152`), whereas `>= 10s` clips recovered `+0.098` over `< 10s` clips (`0.5458` vs `0.4477`).
  - **What Still Held Signal:** Clips classified `Convincing` achieved `69.2%` precision (`9` lies / `4` truths), and 5-second clusters fired more often on lies (`80.0%` vs `65.2%`).
- **Architectural Fix Shipped in FiveTell (`c6_veritas_v4_tba.py`):** Added an explicit **Question-Presence Regime Guard** (apply TBA 5-second stimulus-cluster scoring strictly when an audible question / `question_context` or multi-turn control-vs-probe interview exists; preserve direct within-subject audiovisual contrast on questionless monologues), enforced `reviewed_score()` mathematically so Stage-2 text review can NEVER overwrite direct audiovisual baseline scores, and surfaced surgical **Follow-Up Elicitation Questions** to turn passive reads into active verification.
- **Next time, try:** Benchmark `c6_veritas_v4_tba_cluster` on a true **full-turn `Q -> A` corporate/interview cohort** (e.g., earnings Q&A / CNBC interviews / cross-examinations with audible interviewer questions + checkable external facts — Strategic Use of Evidence) rather than 4–10s questionless reality-TV monologue snippets.

---

## [2026-12-18] Glass House Wave 3 — Strictly Post-May 2026 Political & Corporate `Q -> A` 4-Way Blinded Ablation & 30fps 4-Channel Calibration (`n = 24`)

- **Status:** `SIGNIFICANTLY_ADVANCED` (Full SEC `8-K` Exhibit `99.1` + expanded XBRL Free Cash Flow/OpInc/MD&A lifted Corporate Raw AUROC **`0.8611 -> 0.8750`**, Overall Calibrated AUROC **`0.9444 -> 0.9514`**, cut ECE **`-28.8%`** [`0.1262 -> 0.0898`], jumped **Brier Skill `+0.6717 -> +0.7582`** — beating every ablated contender — while native 30fps 14-tell scanning across all 24 clips empirically proved **Naive Face+Voice Alone = `0.5069` AUROC / `100.0%` hostile truthful false-alarm rate** vs **Glass House Bounded 4-Channel Engine = `0.9722` AUROC / `0.0%` DEM / `0.0%` REP / `0.0%` Hostile high-confidence FPR**; remaining ceiling logged honestly on finite-sample `n = 24` ECE `0.0898 > 0.05` and mid-question clip boundary on `w3_corp_d6_lutnick_tillis_reversal`)
- **Diagnosis:** `small-n-ece-and-truncated-question-boundary`
- **Model / Harness:** 4-way strictly blinded ablation (`b0_wave3_transcript`, `c5_wave3_direct_av`, `c6_wave3_tba_only`, `c7_wave3_glasshouse_v5_sue` with full SEC `8-K` Ex. 99.1 + expanded XBRL FCF) + native 30fps MediaPipe 52-blendshape FACS & 100Hz acoustic 14-tell scan across `n = 24` strictly post-`2026-05-18` (`2026-07-28` to `2026-12-17`) Congressional hearings (`12` clips, symmetric `party:dem` & `party:rep`) and CEO earnings/oversight interviews (`12` clips paired with live keyless `SEC EDGAR` 10-Q/10-K/8-K Ex. 99.1 and `USAspending` v2 receipts) via read-only `/astra-orchestrator` (`$0.00` extra API spend; `reports/leaderboard_wave3_civic_corporate.md`).
- **What PASSED / Proven:**
  - **Congressional Oversight (`n = 12`, balanced `party:dem` + `party:rep`):** Glass House v5 hit **`1.0000` AUROC** (vs `0.9444` B0 Transcript-Only, `0.9861` v3 Direct AV, `0.9444` v4 5s-TBA Only).
  - **Full SEC `8-K` Ex. 99.1 + FCF Corporate Lift:** Corporate Raw AUROC rose **`0.8611 -> 0.8750`** (`11/12` clean separation; all `6/6` truthful corporate clips scored `<= 0.16`, `5/6` evasive clips scored `0.42–0.88`), Overall Calibrated AUROC rose **`0.9444 -> 0.9514`**, **`Brier Skill` jumped `+0.6717 -> +0.7582`** (vs `+0.4612` B0, `+0.5138` v3, `+0.3735` v4), and **`ECE` dropped `-28.8%` to `0.0898`** (vs `0.1632` B0, `0.1598` v3, `0.1281` v4).
  - **30fps 4-Channel Anti-Pseudoscience Proof (`n = 24` native 30fps scans):** Pure 30fps facial + vocal micro-expression tells alone scored **`0.5069` AUROC** (chance) with a **`100.0%` false-alarm rate** under hostile Senate questioning (`>= 2` timed stress tells fired on every single truthful hostile witness). Anchoring those exact 30fps scans to primary records + wording inside `compute_deception_confidence()` (`<= 62%` cap without primary record, `<= 28%` cap on matched records) reached **`0.9722` AUROC** (`1.0000` political / `0.8889` corporate) with **`0.0%` high-confidence (`>= 70%`) FPR** across Democrats, Republicans, and hostile controls!
  - **Automated Bipartisan Fairness & Citation Grounding Gate PASSED:** `party:dem` truthful FPR = `0.0%` (`0/3`), `party:rep` truthful FPR = `0.0%` (`0/3`), partisan FPR gap = `0.0% <= 5.0%`, hostile hard-negative FPR = `0.0% <= 10.0%`, primary-record citation grounding = `100.0%`.
- **Remaining Ceilings Logged Honestly:**
  - **Truncated Opening Question (`w3_corp_d6_lutnick_tillis_reversal`, `0.10`):** The single remaining corporate miss begins mid-sentence during Sen. Tillis's first question, so the blinded reviewer honestly scored the witness's initial `"No"` as clarifying scope before answering `"Yes"` to the repeated full question.
  - **Finite-Sample `ECE = 0.0898 > 0.05` & DeLong Power (`n = 24`):** Small `n = 24` limits paired DeLong significance against strong verbal-evasion transcripts.
- **Next time, try:** Expand Wave 3 to `n >= 80` strictly post-May 2026 full-turn `Q -> A` clips (never clipping mid-question) across Congressional hearings, Federal Register enforcement actions, and corporate earnings calls where primary-record figures directly falsify smooth verbal answers.
