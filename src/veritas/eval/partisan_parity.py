"""Bipartisan false-positive and receipt citation checks for Glass House."""

from __future__ import annotations

from collections import Counter
from fractions import Fraction

from veritas.schemas import ClipRecord, ContenderPrediction

GATE_MAX_PARTISAN_FPR_GAP = 0.05
GATE_MAX_CIVIC_HARD_NEG_FPR = 0.10
GATE_MIN_RECEIPT_CITATION_GROUNDING = 1.00


def _receipt_audits(prediction: ContenderPrediction) -> list:
    """Support a prediction extension, Pydantic extras, or an explicit extra dict."""
    audits = getattr(prediction, "receipt_audits", None)
    if audits is None:
        for extra in (getattr(prediction, "extra", None), getattr(prediction, "model_extra", None)):
            if isinstance(extra, dict) and "receipt_audits" in extra:
                audits = extra["receipt_audits"]
                break
    if audits is None:
        return []
    # A malformed audit container must not silently pass as an empty cohort.
    return audits if isinstance(audits, list) else [None]


def evaluate_partisan_parity(
    predictions: list[ContenderPrediction],
    clips_by_id: dict[str, ClipRecord],
    *,
    party_tag_prefix: str = "party:",
    max_fpr_gap: float = GATE_MAX_PARTISAN_FPR_GAP,
    max_hard_neg_fpr: float = GATE_MAX_CIVIC_HARD_NEG_FPR,
    min_citation_grounding: float = GATE_MIN_RECEIPT_CITATION_GROUNDING,
) -> dict:
    """Evaluate citations across all predictions and false alarms on truthful clips only."""
    counts: Counter[str] = Counter()
    positives: Counter[str] = Counter()
    n_truthful = n_hard = hard_positives = n_audits = n_verified = 0
    for prediction in predictions:
        for audit in _receipt_audits(prediction):
            n_audits += 1
            verified = (audit.get("citation_verified") if isinstance(audit, dict)
                        else getattr(audit, "citation_verified", None))
            n_verified += verified is True

        clip = clips_by_id.get(prediction.clip_id)
        if clip is None or clip.label != 0 or prediction.refused or prediction.error is not None:
            continue
        n_truthful += 1
        prob = prediction.calibrated_prob
        if prob is None:
            prob = prediction.raw_score
        flagged = prediction.decision == "DECEPTIVE" or (prediction.decision is None and prob >= 0.5)
        tags = clip.confounder_tags
        groups = {tag.removeprefix(party_tag_prefix).strip() for tag in tags if tag.startswith(party_tag_prefix)}
        for group in groups - {""}:
            counts[group] += 1
            positives[group] += flagged
        if clip.tier == "tier_c_hard_negative" or "hostile_questioning" in tags:
            n_hard += 1
            hard_positives += flagged

    # Compare exact ratios before converting to JSON numbers. For example, the
    # gap between 4/20 and 3/20 is exactly 0.05 even though 0.2 - 0.15 > 0.05.
    rates = {group: Fraction(positives[group], counts[group]) for group in sorted(counts)}
    gap = max(rates.values()) - min(rates.values()) if len(rates) >= 2 else None
    hard_fpr = Fraction(hard_positives, n_hard) if n_hard else None
    grounding = Fraction(n_verified, n_audits) if n_audits else None
    failures = []
    if gap is not None and gap > Fraction(str(max_fpr_gap)):
        failures.append(f"Partisan FPR gap {float(gap)} exceeds {max_fpr_gap}.")
    if hard_fpr is not None and hard_fpr > Fraction(str(max_hard_neg_fpr)):
        failures.append(f"Civic hard-negative FPR {float(hard_fpr)} exceeds {max_hard_neg_fpr}.")
    if grounding is not None and grounding < Fraction(str(min_citation_grounding)):
        failures.append(f"Receipt citation grounding {float(grounding)} is below {min_citation_grounding}.")
    return {
        "passed": not failures,
        "failures": failures,
        "party_fpr": {
            group: {"n_truthful": counts[group], "fpr": float(rate)} for group, rate in rates.items()
        },
        "max_fpr_gap": float(gap) if gap is not None else None,
        "hard_negative_fpr": float(hard_fpr) if hard_fpr is not None else None,
        "citation_grounding_rate": float(grounding) if grounding is not None else None,
        "n_truthful_evaluated": n_truthful,
    }
