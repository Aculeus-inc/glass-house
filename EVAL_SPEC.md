# VERITAS Evaluation & Calibration Specification (`EVAL_SPEC.md`)

**Status:** Frozen Layer-1 Spec (Anti-Slop Harness)  
**Target Model:** `gpt-6.3-astra` (Knowledge Cutoff: `2026-05-18`)  
**Lawful Scope:** Research benchmarking, forensic consistency analysis, media/game bluff analysis, and human-in-the-loop credibility-signal inspection on consented or public benchmark footage. Explicitly **excluded**: autonomous legal/criminal judgments, workplace/HR/hiring screening, educational surveillance (EU AI Act Art. 5 prohibited uses), or unconsented biometric profiling.

---

## 1. Ground-Truth Taxonomy & Tiers

Every clip in a manifest MUST carry verifiable ground-truth provenance (`label` in `{0: truthful, 1: deceptive}`), a unique `speaker_id`, `dataset`, `domain`, `upload_or_record_date`, and `contamination_risk`:

- **Tier A — Public Multimodal Deception Benchmarks (Cross-Domain Parity):**
  - *Real-Life Trial* (University of Michigan; courtroom testimonies verified by trial outcome/corroborated evidence; pre-cutoff -> high memorization risk, requires text-only & identity ablation audit).
  - *DOLOS* (NTU ROSE Lab; *Would I Lie to You?* reality-TV truth/bluff statements; pre-cutoff -> requires text-only & production-shortcut ablation audit).
  - *Plug-in DUA Adapters:* `MU3D` and `Bag-of-Lies` schema adapters included so gated academic datasets drop in cleanly upon DUA approval.
- **Tier B — Zero-Contamination Post-Cutoff Ground-Truth Corpus (`date > 2026-05-18`):**
  - Verifiable truth/bluff clips published strictly **after `2026-05-18`** (checked against source `upload_date` metadata) where ground truth is revealed objectively (e.g., *Two Truths and a Lie*, bluff/social-deduction games, poker hole-card reveals, panel bluff reveals).
  - **Strict Pre-Reveal Trimming Invariant:** Every Tier B clip MUST be trimmed strictly *before* the truth/lie reveal so neither audio nor visual overlays leak the ground truth.
- **Tier C — Hard-Negative Confounder Stress Suite (`label = 0`, Truthful Controls):**
  - Truthful speakers under acute emotional stress, grief, anxiety, cognitive load, non-native accents, atypical gaze, or degraded lighting/compression.
  - Purpose: punish any detector that confuses stress, discomfort, or atypical affect with deception.

---

## 2. Hard Invariants (Automated Rejection Gate)

A contender is **automatically rejected** if it violates ANY of the following:

1. **Zero Speaker Leakage (`speaker_overlap == 0`):** Every evaluation fold and calibration split is strictly speaker-disjoint (`GroupKFold` / `LOSO` by `speaker_id`) and cross-dataset where applicable. Zero clips used to tune prompts, weights, or calibration parameters may be evaluated in test metrics.
2. **Memorization Quarantine:** Every dataset runs a text-only memorization/identification audit. Clips where transcript-only identifies the famous case/episode or predicts the verdict purely from pretraining memory are flagged and excluded from the **Uncontaminated Headline Score**.
3. **Mathematically Calibrated Confidence + Explicit Abstention:**
   - Raw LLM verbalized percentages are NEVER treated as calibrated probabilities.
   - Final probability outputs MUST come from out-of-fold calibration (Temperature Scaling / Platt / Isotonic / Split Conformal Prediction) fit strictly on unseen speakers, producing `(p_deceptive, ci_low, ci_high, decision)` where `decision ∈ {TRUTHFUL, DECEPTIVE, ABSTAIN}`.
4. **Evidence Grounding (`>= 95%` Verified):** Every cited audiovisual cue must bind to a real `[start_s, end_s]` timestamp within `[0, duration_seconds]`, a valid extracted face/frame crop, and (when acoustic cues are cited) a verified non-silent audio segment.
5. **Hard API Cost & Memory Envelopes:**
   - Every single `gpt-6.3-astra` request MUST stay strictly below the **272,000 input-token cliff** (`<= 250,000` safe ceiling) and below the **64 MiB decoded audio cap** (`<= 58 MiB` safe ceiling).
   - Client-side `video_read` (`execution="client"`) with `store=false` (Zero Data Retention) is the default execution path.

---

## 3. Objective Proof Bar & Honest Floor

### SOTA Win Bar (All 5 Must Pass on Uncontaminated, Speaker-Disjoint Clips)
1. **Multimodal Lift Over Baselines:** Winning contender beats **Baseline 0 (Transcript-Only Astra)** by `>= +0.05` AUROC (`p < 0.05`, DeLong's test) AND beats **Baseline 1 (Classical 30–60fps MediaPipe Blendshapes + Acoustic Prosody)** on uncontaminated unseen speakers.
2. **Calibration Quality:** Held-out `ECE <= 0.05` and `Brier Skill Score > 0`, with selective accuracy rising monotonically as low-confidence clips are abstained (`AURC` strictly better than random abstention).
3. **Hard-Negative Confounder Resilience:** False Positive Rate on Tier C truthful stress/accent/emotional controls `<= 15%` at the operating decision threshold.
4. **Evidence Grounding:** `>= 95%` of cited cues pass deterministic timestamp/frame/audio verification.
5. **Unit Economics:** Exact `$/video-minute`, tokens/clip, and zero cliff/audio-cap breaches logged.

### Honest Floor Protocol (`IMPOSSIBLE.md`)
If uncontaminated cross-domain deception detection hits a genuine scientific, physical, policy, or model ceiling (e.g., short clips without external factual cross-checking or strong within-subject baselines cap below the Win Bar, or OpenAI safety policies restrict deception verdicts):
- **NEVER** weaken the gate, overfit prompts to test clips, or cherry-pick easy samples.
- Emit the verified **Ceiling Proof Report**: exact modality-ablation curves, selective-abstention coverage frontier (the exact `%` coverage where precision is genuinely reliable), confounder failure taxonomy, and policy boundary map.
- Log the failing bar to `IMPOSSIBLE.md` with root cause (`underspecified`, `missing-check`, or `model-ceiling`).
