# VERITAS v2 Extended Post-May 2026 Zero-Contamination Benchmark (`n = 175`)

- **Cohort:** 175 strictly post-`2026-05-18` clips across 44 unique unseen speakers (102 Truthful / 73 Deceptive; zero training-cutoff memorization contamination).
- **Extra OpenAI API Spend:** `$0.0000` (100% live GPT-6.3 Astra via ChatGPT ProMax `/astra-orchestrator`).

## Paired Zero-Contamination Leaderboard (`n = 175`)

| Contender | AUROC (95% CI) | Raw AUROC | Lift vs B0 (DeLong p) | Lift vs B1 (DeLong p) | ECE (<=0.05) | Brier Skill (>0) | Grounding (>=95%) | Gate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `c4_veritas_v2_flagship` | 0.544 (0.45-0.66) | 0.563 | +0.013 (p=0.7841) | +0.081 (p=0.1680) | 0.064 | -0.007 | 98.8% | **FAIL** |
| `b0_transcript_astra` | 0.531 (0.46-0.61) | 0.541 | — | +0.068 (p=0.2782) | 0.057 | -0.009 | n/a | **FAIL** |
| `c4_veritas_v2_stage1_examiner` | 0.517 (0.41-0.64) | 0.553 | -0.013 (p=0.7846) | +0.054 (p=0.3551) | 0.094 | -0.027 | 98.8% | **FAIL** |
| `b1_classical_av` | 0.463 (0.33-0.60) | 0.485 | -0.068 (p=0.2782) | — | 0.095 | -0.085 | 100.0% | **FAIL** |

## Sub-Domain & Duration Breakdown (`c4_veritas_v2_flagship`)

| Domain | Clips | Calibrated AUROC | Raw AUROC |
| --- | ---: | ---: | ---: |
| `high_stakes_traitors_roundtable` | 61 | 0.4946 | 0.564 |
| `parlor_game_bluff` | 75 | 0.4954 | 0.4897 |
| `self_confessed_interview` | 12 | 0.7222 | 0.75 |
| `two_truths_and_a_lie` | 27 | 0.6728 | 0.6852 |

## Intake-Regime Breakdown (`c4_veritas_v2_flagship`)

| Intake Regime | Clips | Calibrated AUROC | Raw AUROC | Abstain Rate |
| --- | ---: | ---: | ---: | ---: |
| `AUTO_ABSTAIN_INSUFFICIENT_CONTEXT` | 1 | None | None | 100.0% |
| `ELIGIBLE_COMPARATIVE_GROUP` | 63 | 0.6322 | 0.6235 | 44.4% |
| `ELIGIBLE_SUSTAINED_SELF_BASELINE` | 2 | None | None | 50.0% |
| `ELIGIBLE_WITH_BASELINE` | 109 | 0.4649 | 0.505 | 56.9% |

- **3-Statement Two-Truths-and-a-Lie Top-1 Lie Pick:** 3/9 (33.3% vs 33.3% chance)
- **Duration Split:** >=15s (`n=22`): `0.6429` | >=8s (`n=65`): `0.5175` | <8s (`n=110`): `0.5589`

## Paired DeLong Summary (Raw & Calibrated)

- **v2_flagship_vs_b0_calibrated:** `{"n": 175, "auroc_a": 0.5436, "auroc_b": 0.5306, "delta": 0.0131, "delong_p": 0.7841}`
- **v2_flagship_vs_b0_raw:** `{"n": 175, "auroc_a": 0.5627, "auroc_b": 0.541, "delta": 0.0217, "delong_p": 0.64897}`
- **v2_flagship_vs_b1_calibrated:** `{"n": 175, "auroc_a": 0.5436, "auroc_b": 0.463, "delta": 0.0806, "delong_p": 0.16796}`
- **v2_flagship_vs_b1_raw:** `{"n": 175, "auroc_a": 0.5627, "auroc_b": 0.4854, "delta": 0.0773, "delong_p": 0.19458}`

## Gate Audit Details

### `c4_veritas_v2_flagship` — FAIL
- Calibration failed: ECE=0.064111 > 0.05.
- Calibration skill failed: Brier Skill Score=-0.006932 <= 0.0.
- Failed lift vs Baseline 0: delta_AUROC=+0.0131 (need >= +0.05), DeLong p=0.7841 (need < 0.05).

### `b0_transcript_astra` — FAIL
- Calibration failed: ECE=0.05737 > 0.05.
- Calibration skill failed: Brier Skill Score=-0.009112 <= 0.0.

### `c4_veritas_v2_stage1_examiner` — FAIL
- Calibration failed: ECE=0.094035 > 0.05.
- Calibration skill failed: Brier Skill Score=-0.027288 <= 0.0.
- Failed lift vs Baseline 0: delta_AUROC=-0.0135 (need >= +0.05), DeLong p=0.7846 (need < 0.05).

### `b1_classical_av` — FAIL
- Calibration failed: ECE=0.095161 > 0.05.
- Calibration skill failed: Brier Skill Score=-0.085289 <= 0.0.
- Selective accuracy failed to improve monotonically with abstention.
