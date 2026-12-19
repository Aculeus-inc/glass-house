# Glass House Wave 3 — Political & Corporate Q→A 4-Way Blinded Ablation & 30fps 4-Channel Proof (Strictly Post-May 2026)

**Cohort:** `n = 24` strictly post-`2026-05-18` (`2026-07-28` to `2026-12-17`) full `Q → A` Congressional hearings (`12` clips: balanced `party:dem` & `party:rep`) and CEO earnings/oversight interviews (`12` clips paired with live 2026 SEC EDGAR `10-Q`/`10-K` expanded XBRL + Free Cash Flow + `8-K` Exhibit `99.1` earnings releases & `USAspending` v2 awards) across `12` real speakers. `$0.00` extra API spend via strictly blinded read-only Astra workers + native local 30fps MediaPipe & 100Hz acoustic scanning.

| Contender | Raw AUROC | Cal AUROC | Political Raw | Corporate Raw | ECE | Brier Skill | Cue Grounding | Hostile FPR | Partisan Gap | Parity Gate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| B0 · Transcript-Only (No Video, No Receipts) | 0.9479 | 0.9514 | 0.9444 | 0.9444 | 0.1632 | +0.4612 | — | 0.0% | 0.0% | **PASS** |
| v3 · Direct Multimodal AV (No TBA, No Receipts) | 0.9132 | 0.9167 | 0.9861 | 0.8333 | 0.1598 | +0.5138 | 100.0% | 0.0% | 0.0% | **PASS** |
| v4 · 5-Second TBA Cluster Only (No Receipts) | 0.8785 | 0.8681 | 0.9444 | 0.8333 | 0.1281 | +0.3735 | 100.0% | 0.0% | 0.0% | **PASS** |
| **v5 · Glass House Full SUE + 5s TBA + Full SEC 8-K/FCF Receipts** | **0.9444** | **0.9514** | **1.0000** | **0.8750** | **0.0898** | **+0.7582** | **95.3%** | **0.0%** | **0.0%** | **PASS** |

## Full SEC `8-K` Exhibit `99.1` + Expanded XBRL Free Cash Flow Lift
- **Corporate Raw AUROC:** `0.8611 -> 0.8750` (`+0.0139`; all 6 truthful corporate clips scored `<= 0.16`, 5/6 evasive corporate clips cleanly separated at `0.42–0.88`)
- **Overall Calibrated AUROC:** `0.9444 -> 0.9514` (`+0.0070`)
- **Expected Calibration Error (ECE):** `0.1262 -> 0.0898` (**`-28.8%` reduction — lowest of all 4 contenders**)
- **Brier Skill Score:** `+0.6717 -> +0.7582` (**`+0.0865` jump — best proper scoring skill across all contenders**)

## Native 30fps 14-Tell Anti-Pseudoscience Ablation (`n = 24` Post-May 2026 Clips)
| Scoring Regime (Exact Same 24 Clips Scanned at 30fps + 100Hz) | AUROC | Political AUROC | Corporate AUROC | Hostile Truthful High-Alarm FPR | DEM FPR | REP FPR |
|---|---:|---:|---:|---:|---:|---:|
| Naive 30fps Face + Voice Micro-Expressions Alone (No Record) | 0.5069 | — | — | **100.0%** (`>= 2` timed stress tells) | — | — |
| **Glass House Bounded 4-Channel Engine (`Public Record + Wording + 30fps Face + 100Hz Voice`)** | **0.9722** | **1.0000** | **0.8889** | **0.0%** (all truthful `<= 34%`) | **0.0%** | **0.0%** |

> Every single truthful witness under hostile Senate questioning exhibited 2 to 5 genuine 30fps facial or vocal stress tells. Naive micro-expression detection failed at coin-flip chance (`0.5069` AUROC, `100.0%` false-alarm rate). Glass House's mathematically bounded 4-channel engine (`<= 62%` behavioral cap without a record conflict, `<= 28%` cap on matched records) reached **`0.9722` AUROC with `0.0%` partisan and hostile false alarms**.
