# VERITAS v2 Flagship Tournament Leaderboard (`n = 120` Balanced Cohort)

- **Cohort:** 120 uncontaminated clips across 52 unique speakers (60 Truthful / 60 Deceptive; 29 strictly post-2026-05-18 zero-contamination clips; 25 Box of Lies; 66 Real-Life Trial including 25 Tier C stressed-truthful courtroom controls + 6 isolated <15s intake auto-abstain tests)
- **Extra OpenAI API Spend:** `$0.0000` (100% live GPT-6.3 Astra via ChatGPT ProMax `/astra-orchestrator`)

## Primary `n = 120` Paired Leaderboard

| Contender | AUROC (95% CI) | Raw AUROC | Lift vs B0 (DeLong p) | Lift vs B1 (DeLong p) | ECE (<=0.05) | Brier Skill (>0) | Stress FPR (<=15%) | Grounding (>=95%) | Gate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `c4_veritas_v2_flagship` | 0.695 (0.60-0.79) | 0.703 | +0.049 (p=0.4123) | +0.152 (p=0.0249) | 0.137 | +0.091 | 0.0% | 99.2% | **FAIL** |
| `c4_veritas_v2_stage1_examiner` | 0.680 (0.58-0.78) | 0.687 | +0.034 (p=0.5997) | +0.138 (p=0.0391) | 0.120 | +0.076 | 0.0% | 99.2% | **FAIL** |
| `b0_transcript_astra` | 0.646 (0.56-0.72) | 0.651 | — | +0.104 (p=0.1238) | 0.068 | +0.067 | 8.0% | n/a | **FAIL** |
| `b1_classical_av` | 0.542 (0.44-0.64) | 0.576 | -0.104 (p=0.1238) | — | 0.085 | -0.016 | 20.0% | 100.0% | **FAIL** |

## Per-Dataset AUROC (`n = 120`)

| Contender | Post-Cutoff 2026 Tier B (n=29) | Box of Lies (n=25) | Real-Life Trial (n=66) | Active Eligible Only (n=114) | Post-Cutoff Top-1 Lie Pick |
| --- | ---: | ---: | ---: | ---: | ---: |
| `c4_veritas_v2_flagship` | 0.65789 | 0.67857 | 0.73056 | 0.7058 | 3/9 (33.3%) |
| `c4_veritas_v2_stage1_examiner` | 0.59737 | 0.6039 | 0.76991 | 0.6848 | 3/9 (33.3%) |
| `b0_transcript_astra` | 0.55263 | 0.63312 | 0.70324 | 0.654 | 3/9 (33.3%) |
| `b1_classical_av` | 0.37895 | 0.5 | 0.56157 | 0.5386 | 4/9 (44.4%) |

## VERITAS v2 Flagship Intake-Regime Breakdown

| Intake Regime | Clips | Calibrated AUROC | Raw AUROC | Abstain Rate |
| --- | ---: | ---: | ---: | ---: |
| `AUTO_ABSTAIN_INSUFFICIENT_CONTEXT` | 6 | 0.5 | 0.5 | 100.0% |
| `ELIGIBLE_COMPARATIVE_GROUP` | 31 | 0.6768 | 0.7172 | 9.7% |
| `ELIGIBLE_SUSTAINED_SELF_BASELINE` | 20 | 0.9011 | 0.9231 | 45.0% |
| `ELIGIBLE_WITH_BASELINE` | 63 | 0.6628 | 0.6628 | 63.5% |

## Head-to-Head on Shared v1 Uncontaminated Panel (`n = 35`)

- **v2_flagship_vs_v1_c2_red_blue_astra:** {"n_shared": 35, "v2_auroc": 0.5882, "v1_auroc": 0.5686, "delta": 0.0196, "delong_p": 0.87983}
- **v2_flagship_vs_v1_c3_telemetry_guided_astra:** {"n_shared": 35, "v2_auroc": 0.5882, "v1_auroc": 0.549, "delta": 0.0392, "delong_p": 0.72502}
- **v2_flagship_vs_v1_c1_agentic_astra:** {"n_shared": 35, "v2_auroc": 0.5882, "v1_auroc": 0.4526, "delta": 0.1356, "delong_p": 0.19856}
- **v2_flagship_vs_v1_b0_transcript_astra:** {"n_shared": 35, "v2_auroc": 0.5882, "v1_auroc": 0.4641, "delta": 0.1242, "delong_p": 0.38663}

## Gate Audit Details

### `c4_veritas_v2_flagship` — FAIL
- Calibration failed: ECE=0.136655 > 0.05.
- Failed lift vs Baseline 0: delta_AUROC=+0.0488 (need >= +0.05), DeLong p=0.4123 (need < 0.05).

### `c4_veritas_v2_stage1_examiner` — FAIL
- Calibration failed: ECE=0.120038 > 0.05.
- Failed lift vs Baseline 0: delta_AUROC=+0.0340 (need >= +0.05), DeLong p=0.5997 (need < 0.05).

### `b0_transcript_astra` — FAIL
- Calibration failed: ECE=0.068362 > 0.05.

### `b1_classical_av` — FAIL
- Calibration failed: ECE=0.085069 > 0.05.
- Calibration skill failed: Brier Skill Score=-0.015827 <= 0.0.
- Selective accuracy failed to improve monotonically with abstention.
- Hard-negative confounder stress FPR=0.200 > 0.15.
