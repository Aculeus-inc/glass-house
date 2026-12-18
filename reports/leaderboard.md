# VERITAS Tournament Leaderboard

- **Generated (UTC):** 2026-12-18T13:41:04Z
- **Eval Mode:** `speaker_disjoint` | **Astra Live API:** `False`
- **Corpus:** 152 clips | 63 unique speakers | datasets: `box_of_lies, post_cutoff_2026_bluff, real_life_trial`
- **Total OpenAI API Spend:** `$0.0000`

| Contender | AUROC (95% CI) | ECE | Brier Skill | Sel Acc (30% / 50% / 100%) | Stress FPR | Grounding | $/min | Gate |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `b1_classical_av` | 0.605 (0.51-0.73) | 0.078 | +0.004 | 0.65217 / 0.60526 / 0.56579 | 26.9% | 100.0% | $0.000 | **FAIL** |

## Per-Dataset AUROC & Gate Failures
- **`b1_classical_av`** per-dataset AUROC: `{'box_of_lies': 0.67532, 'post_cutoff_2026_bluff': 0.125, 'real_life_trial': 0.60738}`
  - REJECT: Calibration failed: ECE=0.077938 > 0.05.
  - REJECT: Hard-negative confounder stress FPR=0.269 > 0.15.

## Leave-One-Dataset-Out (Cross-Domain) Diagnostics
- **`b1_classical_av_lodo`**: overall cross-domain AUROC=`0.36762`, per-dataset=`{'box_of_lies': 0.5974, 'post_cutoff_2026_bluff': 0.125, 'real_life_trial': 0.33689}`, ECE=`0.150892`, Brier Skill=`-0.111714`
