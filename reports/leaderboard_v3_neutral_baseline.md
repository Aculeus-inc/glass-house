# VERITAS v3 — Known-Truthful Neutral Baseline Experiment (Strictly Post-May 2026)

**Cohort:** `n = 53` strictly post-`2026-05-18` *The Traitors* Roundtable clips (`30` Traitor lies / `23` Faithful truths across `10` unseen speakers).
**Controlled Variable:** Replaced v2's unlabeled sibling Roundtable reference clip (where a Traitor lie was compared against another Traitor lie) with each speaker's **verified Episode 1 pre-role-assignment neutral introduction** (recorded before Traitor roles existed).

| Contender | Raw AUROC | Cal AUROC | ECE | Brier Skill | Cue Grounding | CA S04 (n=27) Raw | AU S03 (n=26) Raw |
|---|---:|---:|---:|---:|---:|---:|---:|
| VERITAS v3 (Known-Truthful Pre-Game Neutral Baseline) | 0.5319 | 0.4275 | 0.1426 | -0.1209 | 100.0% | 0.4735 | 0.4708 |
| VERITAS v3 Stage-1 Neutral Examiner Only | 0.6145 | 0.6152 | 0.0945 | -0.0010 | 100.0% | 0.5529 | 0.6542 |
| VERITAS v2 Control (Unlabeled Sibling Baseline) | 0.5812 | 0.5529 | 0.0757 | -0.0303 | 100.0% | 0.65 | 0.5167 |
| Baseline 0 (Transcript-Only Astra) | 0.5254 | 0.5174 | 0.1038 | -0.0223 | — | 0.5147 | 0.425 |
| Baseline 1 (Classical MediaPipe FACS + Prosody) | 0.3725 | 0.3725 | 0.0996 | -0.0679 | 100.0% | 0.7 | 0.025 |

## Paired DeLong Tests (Exact Same n=53 Clips)
- **v3 vs v2 Control (Raw AUROC):** delta = `-0.0493`, p = `0.5580`
- **v3 vs v2 Control (Calibrated AUROC):** delta = `-0.1254`, p = `0.1792`
- **v3 Stage-1 Examiner vs v2 Control (Raw AUROC):** delta = `+0.0333`, p = `0.6332`
- **v3 vs Classical FACS+Prosody B1 (Calibrated AUROC):** delta = `+0.0551`, p = `0.5727`
