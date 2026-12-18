# Glass House Wave 3 — Political & Corporate Q→A 4-Way Blinded Ablation (Strictly Post-May 2026)

**Cohort:** `n = 24` strictly post-`2026-05-18` (`2026-07-28` to `2026-12-17`) full `Q → A` Congressional hearings (`12` clips: balanced `party:dem` & `party:rep`) and CEO earnings/oversight interviews (`12` clips paired with live 2026 SEC EDGAR & USAspending receipts) across `12` real speakers. `$0.00` extra API spend via strictly blinded read-only Astra workers.

| Contender | Raw AUROC | Cal AUROC | Political Raw | Corporate Raw | ECE | Brier Skill | Cue Grounding | Hostile FPR | Partisan Gap | Parity Gate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| B0 · Transcript-Only (No Video, No Receipts) | 0.9479 | 0.9514 | 0.9444 | 0.9444 | 0.1632 | +0.4612 | — | 0.0% | 0.0% | **PASS** |
| v3 · Direct Multimodal AV (No TBA, No Receipts) | 0.9132 | 0.9167 | 0.9861 | 0.8333 | 0.1598 | +0.5138 | 100.0% | 0.0% | 0.0% | **PASS** |
| v4 · 5-Second TBA Cluster Only (No Receipts) | 0.8785 | 0.8681 | 0.9444 | 0.8333 | 0.1281 | +0.3735 | 100.0% | 0.0% | 0.0% | **PASS** |
| v5 · Glass House Full SUE + 5s TBA + Live Receipts | 0.9444 | 0.9444 | 1.0 | 0.8611 | 0.1262 | +0.6717 | 97.8% | 0.0% | 0.0% | **PASS** |

## Paired DeLong Tests (Exact Same n=24 Post-May 2026 Clips)
- **v5 Full SUE vs B0 Transcript-Only (Raw AUROC):** delta = `-0.0035`, p = `0.9428`
- **v5 Full SUE vs B0 Transcript-Only (Calibrated AUROC):** delta = `-0.0069`, p = `0.8794`
- **v5 Full SUE vs v3 Direct AV (Raw AUROC):** delta = `+0.0312`, p = `0.3308`
- **v5 Full SUE vs v4 5s-TBA Only (Raw AUROC):** delta = `+0.0660`, p = `0.1213`

## Automated Bipartisan Fairness & Citation Grounding Gate (v5 Full SUE)
- **Gate Status:** `PASSED` (All bipartisan parity, hostile hard-negative, and citation invariants passed)
- **Party FPRs (`label=0` truthful clips):** `{"dem": {"n_truthful": 3, "fpr": 0.0}, "rep": {"n_truthful": 3, "fpr": 0.0}}` (max gap = `0.0`, limit `<= 0.05`)
- **Hostile Hard-Negative FPR:** `0.0` (limit `<= 0.10`)
- **Primary-Record Citation Grounding:** `1.0` (`65/65` verified; limit `== 1.00`)
