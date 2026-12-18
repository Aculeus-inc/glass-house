# VERITAS Tournament Leaderboard

- **Generated (UTC):** 2026-12-18T14:12:53Z
- **Eval Mode:** `speaker_disjoint_live_5_contender_panel` | **Astra Live API:** `True`
- **Corpus:** 36 clips | 24 unique speakers | datasets: `box_of_lies, post_cutoff_2026_bluff, real_life_trial`
- **Total OpenAI API Spend:** `$0.0000`

| Contender | AUROC (95% CI) | ECE | Brier Skill | Sel Acc (30% / 50% / 100%) | Stress FPR | Grounding | $/min | Gate |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `c2_red_blue_astra` | 0.569 (0.37-0.77) | 0.150 | +0.009 | 0.45455 / 0.61111 / 0.57143 | 0.0% | 100.0% | $0.000 | **FAIL** |
| `c3_telemetry_guided_astra` | 0.549 (0.32-0.77) | 0.122 | +0.019 | 0.45455 / 0.55556 / 0.57143 | 0.0% | 97.2% | $0.000 | **FAIL** |
| `b0_transcript_astra` | 0.464 (0.27-0.67) | 0.072 | -0.039 | 0.54545 / 0.5 / 0.48571 | 0.0% | 100.0% | $0.000 | **FAIL** |
| `c1_agentic_astra` | 0.453 (0.28-0.68) | 0.102 | -0.025 | 0.36364 / 0.38889 / 0.51429 | 0.0% | 98.1% | $0.000 | **FAIL** |
| `b1_classical_av` | 0.444 (0.28-0.65) | 0.189 | -0.042 | 0.54545 / 0.44444 / 0.42857 | 0.0% | 100.0% | $0.000 | **FAIL** |
| `c3_hybrid_fusion` | 0.386 (0.23-0.56) | 0.015 | -0.013 | 0.36364 / 0.44444 / 0.51429 | 0.0% | 97.2% | $0.000 | **FAIL** |

## Per-Dataset AUROC & Gate Failures
- **`c2_red_blue_astra`** per-dataset AUROC: `{'box_of_lies': 0.75, 'post_cutoff_2026_bluff': 0.51667, 'real_life_trial': 0.55}`
  - REJECT: Calibration failed: ECE=0.149621 > 0.05.
  - REJECT: Selective accuracy failed to improve monotonically with abstention.
  - REJECT: Failed lift vs Baseline 0: delta_AUROC=+0.1046 (need >= +0.05), DeLong p=0.3669 (need < 0.05).
- **`c3_telemetry_guided_astra`** per-dataset AUROC: `{'box_of_lies': 0.75, 'post_cutoff_2026_bluff': 0.475, 'real_life_trial': 0.5}`
  - REJECT: Calibration failed: ECE=0.122097 > 0.05.
  - REJECT: Selective accuracy failed to improve monotonically with abstention.
  - REJECT: Failed lift vs Baseline 0: delta_AUROC=+0.0850 (need >= +0.05), DeLong p=0.5279 (need < 0.05).
- **`b0_transcript_astra`** per-dataset AUROC: `{'box_of_lies': 0.5, 'post_cutoff_2026_bluff': 0.4875, 'real_life_trial': 0.4}`
  - REJECT: Calibration failed: ECE=0.072433 > 0.05.
  - REJECT: Calibration skill failed: Brier Skill Score=-0.039386 <= 0.0.
- **`c1_agentic_astra`** per-dataset AUROC: `{'box_of_lies': 0.75, 'post_cutoff_2026_bluff': 0.37917, 'real_life_trial': 0.5}`
  - REJECT: Calibration failed: ECE=0.101598 > 0.05.
  - REJECT: Calibration skill failed: Brier Skill Score=-0.024884 <= 0.0.
  - REJECT: Selective accuracy failed to improve monotonically with abstention.
  - REJECT: Failed lift vs Baseline 0: delta_AUROC=-0.0114 (need >= +0.05), DeLong p=0.9300 (need < 0.05).
- **`b1_classical_av`** per-dataset AUROC: `{'box_of_lies': 0.5, 'post_cutoff_2026_bluff': 0.34167, 'real_life_trial': 0.75}`
  - REJECT: Calibration failed: ECE=0.189089 > 0.05.
  - REJECT: Calibration skill failed: Brier Skill Score=-0.042449 <= 0.0.
- **`c3_hybrid_fusion`** per-dataset AUROC: `{'box_of_lies': 0.5, 'post_cutoff_2026_bluff': 0.41667, 'real_life_trial': 0.45}`
  - REJECT: Calibration skill failed: Brier Skill Score=-0.012515 <= 0.0.
  - REJECT: Selective accuracy failed to improve monotonically with abstention.
  - REJECT: Failed lift vs Baseline 0: delta_AUROC=-0.0784 (need >= +0.05), DeLong p=0.6183 (need < 0.05).
  - REJECT: Failed to beat Baseline 1 (classical kinematics+prosody): delta_AUROC=-0.0588.

## Leave-One-Dataset-Out (Cross-Domain) Diagnostics
- **`b1_classical_av_lodo_152clips`**: overall cross-domain AUROC=`0.36762`, per-dataset=`{'box_of_lies': 0.5974, 'post_cutoff_2026_bluff': 0.125, 'real_life_trial': 0.33689}`, ECE=`0.150892`, Brier Skill=`-0.111714`

## Stratified Scientific Breakdown (Sustained >=8s Footage vs Ultra-Short <8s Isolated Clips)

| Contender | Sustained (>=8s, n=15) AUROC | Isolated Short (<8s, n=20) AUROC | Abstain Rate | Lift vs B0 (DeLong p) |
| :--- | :---: | :---: | :---: | :---: |
| `c2_red_blue_astra` | 0.7429 | 0.4231 | 74.3% | +0.105 (p=0.367) |
| `c3_telemetry_guided_astra` | 0.7429 | 0.4154 | 91.4% | +0.085 (p=0.528) |
| `b0_transcript_astra` | 0.3143 | 0.5808 | 97.1% | — |
| `c1_agentic_astra` | 0.7143 | 0.3192 | 80.0% | -0.011 (p=0.930) |
| `b1_classical_av` | 0.4571 | 0.4308 | 77.1% | -0.020 (p=0.891) |
| `c3_hybrid_fusion` | 0.4286 | 0.3923 | 100.0% | -0.078 (p=0.618) |

## Move-37 Within-Subject Comparative Triplet Probe (Strictly Post-2026-05-18 Zero-Contamination)
- **Speakers:** 9 unseen post-cutoff speakers (27 clips, 7 non-native athletes + 2 stage actors)
- **Top-1 Lie Pick Accuracy:** **5/9 (55.6%)** vs `33.3%` random chance
- **Comparative AUROC:** **`0.6358`** (vs `0.450` isolated without baseline -> **+0.186 AUROC purely from within-subject baselining!**)
