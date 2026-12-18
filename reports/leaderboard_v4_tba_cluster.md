# VERITAS v4 — Tactical Behavior Assessment (TBA) 5-Second Cluster Controlled A/B (Strictly Post-May 2026)

**Cohort:** `n = 53` strictly post-`2026-05-18` *The Traitors* Roundtable clips (`30` Traitor lies / `23` Faithful truths across `10` unseen speakers).
**Methodology Upgrade:** Replaced global stress-cue scanning with **Stimulus-Anchored 5-Second Onset Windows**, **Cluster Rule (`>= 2` independent indicators)**, **Conveying-vs-Convincing verbal evasion audit**, **Verifiability auditing**, and **Direct Multimodal Scoring** (no blind text-only overwrite).

| Contender | Raw AUROC | Cal AUROC | ECE | Brier Skill | Cue Grounding | CA S04 Raw | AU S03 Raw |
|---|---:|---:|---:|---:|---:|---:|---:|
| VERITAS v4 (TBA 5-Second Cluster + Verifiability + Neutral Baseline) | 0.4739 | 0.4710 | 0.1180 | -0.0686 | 99.4% | 0.4294 | 0.45 |
| VERITAS v3 Stage-1 Neutral Examiner Only | 0.6145 | 0.6152 | 0.0945 | -0.0010 | 100.0% | 0.5529 | 0.6542 |
| VERITAS v2 Control (Unlabeled Sibling Baseline) | 0.5812 | 0.5529 | 0.0757 | -0.0303 | 100.0% | 0.65 | 0.5167 |
| Baseline 0 (Transcript-Only Astra) | 0.5254 | 0.5174 | 0.1038 | -0.0223 | — | 0.5147 | 0.425 |
| Baseline 1 (Classical MediaPipe FACS + Prosody) | 0.3725 | 0.3725 | 0.0996 | -0.0679 | 100.0% | 0.7 | 0.025 |

## Paired DeLong Tests (Exact Same n=53 Clips)
- **v4 TBA vs v2 Control (Raw AUROC):** delta = `-0.1072`, p = `0.1699`
- **v4 TBA vs v2 Control (Calibrated AUROC):** delta = `-0.0819`, p = `0.3009`
- **v4 TBA vs Transcript-Only B0 (Calibrated AUROC):** delta = `-0.0464`, p = `0.5871`
- **v4 TBA vs Classical FACS+Prosody B1 (Calibrated AUROC):** delta = `+0.0985`, p = `0.3718`

## TBA Diagnostic Breakdown
- **Clips triggering a 5-Second Cluster:** `39` (`24` Traitor lies vs `15` Faithful truths)
- **Directness Style (`Convincing` vs `Conveying`):** Convincing = `9` lies / `4` truths; Conveying = `9` lies / `5` truths
