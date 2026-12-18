"""Out-of-fold probability calibration, Split Conformal Prediction, DeLong test, and metrics.

Zero in-sample calibration cheating: all calibration parameters (temperature/Platt scaling
and conformal non-conformity quantiles) are fit strictly on speaker-disjoint training folds
and applied out-of-fold to unseen speakers.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

from veritas.schemas import ContenderPrediction, DecisionClass


def _logit(p: np.ndarray) -> np.ndarray:
    p_clip = np.clip(p, 1e-6, 1.0 - 1e-6)
    return np.log(p_clip / (1.0 - p_clip))


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -40.0, 40.0)))


@dataclass
class PlattConformalCalibrator:
    """Logistic (Platt) recalibration + Split Conformal uncertainty bands with ABSTAIN."""

    alpha: float = 0.15  # Target miscoverage rate (85% nominal conformal coverage)
    abstain_margin: float = 0.10  # Also abstain when |p - 0.5| < margin
    scale_: float = 1.0
    bias_: float = 0.0
    q_hat_: float = 0.5
    fitted_: bool = False

    def fit(self, raw_scores: np.ndarray, y_true: np.ndarray) -> "PlattConformalCalibrator":
        scores = np.asarray(raw_scores, dtype=float)
        y = np.asarray(y_true, dtype=float)
        if len(scores) < 4 or len(np.unique(y)) < 2:
            self.scale_ = 1.0
            self.bias_ = 0.0
            self.q_hat_ = 0.5
            self.fitted_ = True
            return self

        # Split calibration fold into 65% Platt fit / 35% conformal quantile holdout
        n = len(scores)
        split_idx = max(2, int(round(0.65 * n)))
        # Preserve class balance in both halves when possible
        pos_idx = np.where(y == 1)[0]
        neg_idx = np.where(y == 0)[0]
        p_cut = max(1, int(round(0.65 * len(pos_idx))))
        n_cut = max(1, int(round(0.65 * len(neg_idx))))
        fit_idx = np.concatenate([pos_idx[:p_cut], neg_idx[:n_cut]])
        conf_idx = np.concatenate([pos_idx[p_cut:], neg_idx[n_cut:]])
        if len(conf_idx) < 2:
            conf_idx = fit_idx

        z_fit = _logit(scores[fit_idx])
        y_fit = y[fit_idx]

        if len(fit_idx) < 80:
            # 1-parameter regularized Temperature Scaling (Guo et al. 2017):
            # prevents small-fold intercept jitter from scrambling pooled OOF rank order.
            def nll_temp(params: np.ndarray) -> float:
                a = float(params[0])
                p = _sigmoid(a * z_fit)
                p = np.clip(p, 1e-7, 1.0 - 1e-7)
                loss = -np.mean(y_fit * np.log(p) + (1.0 - y_fit) * np.log(1.0 - p))
                reg = 0.08 * ((a - 1.0) ** 2)
                return float(loss + reg)

            res = minimize(nll_temp, x0=np.array([1.0]), bounds=[(0.15, 4.0)])
            self.scale_, self.bias_ = float(res.x[0]), 0.0
        else:
            # 2-parameter regularized Platt scaling when calibration fold has ample samples
            def nll(params: np.ndarray) -> float:
                a, b = params
                p = _sigmoid(a * z_fit + b)
                p = np.clip(p, 1e-7, 1.0 - 1e-7)
                loss = -np.mean(y_fit * np.log(p) + (1.0 - y_fit) * np.log(1.0 - p))
                reg = 0.05 * ((a - 1.0) ** 2 + b**2)
                return float(loss + reg)

            res = minimize(nll, x0=np.array([1.0, 0.0]), bounds=[(0.10, 6.0), (-3.0, 3.0)])
            self.scale_, self.bias_ = float(res.x[0]), float(res.x[1])

        # Conformal non-conformity score on held-out calibration slice: s_i = 1 - p(y_i | x_i)
        p_conf = self.predict_proba(scores[conf_idx])
        y_conf = y[conf_idx]
        nonconf = np.where(y_conf == 1, 1.0 - p_conf, p_conf)
        m = len(nonconf)
        level = min(1.0, math.ceil((m + 1) * (1.0 - self.alpha)) / m)
        self.q_hat_ = float(np.quantile(nonconf, level, method="higher"))
        self.fitted_ = True
        return self

    def predict_proba(self, raw_scores: np.ndarray) -> np.ndarray:
        z = _logit(np.asarray(raw_scores, dtype=float))
        return _sigmoid(self.scale_ * z + self.bias_)

    def predict_with_conformal(
        self, raw_scores: np.ndarray
    ) -> list[tuple[float, float, float, DecisionClass]]:
        """Return (calibrated_prob, ci_low, ci_high, decision) with explicit ABSTAIN."""
        probs = self.predict_proba(raw_scores)
        # Half-width from conformal non-conformity quantile bounded to [0.03, 0.45]
        half_width = float(np.clip(self.q_hat_ - 0.5, 0.04, 0.42)) if self.q_hat_ > 0.5 else 0.08
        results: list[tuple[float, float, float, DecisionClass]] = []
        for p in probs:
            pf = float(p)
            ci_lo = float(np.clip(pf - half_width, 0.0, 1.0))
            ci_hi = float(np.clip(pf + half_width, 0.0, 1.0))

            # Conformal prediction set membership:
            # 1 in set iff (1 - p) <= q_hat; 0 in set iff p <= q_hat
            include_deceptive = (1.0 - pf) <= self.q_hat_
            include_truthful = pf <= self.q_hat_

            if (include_deceptive and include_truthful) or abs(pf - 0.5) < self.abstain_margin:
                decision: DecisionClass = "ABSTAIN"
            elif pf >= 0.5:
                decision = "DECEPTIVE"
            else:
                decision = "TRUTHFUL"
            results.append((round(pf, 5), round(ci_lo, 5), round(ci_hi, 5), decision))
        return results


def calibrate_predictions_out_of_fold(
    predictions: list[ContenderPrediction],
    alpha: float = 0.20,
    abstain_margin: float = 0.08,
    n_folds: int = 5,
) -> list[ContenderPrediction]:
    """Strictly speaker-disjoint out-of-fold calibration for a list of predictions."""
    valid = [
        p
        for p in predictions
        if not p.refused
        and p.error is None
        and p.intake_status != "AUTO_ABSTAIN_INSUFFICIENT_CONTEXT"
    ]
    if not valid:
        return predictions

    speakers = sorted({p.speaker_id for p in valid})
    k = min(n_folds, len(speakers))
    if k < 2:
        # Fallback: cannot do speaker-disjoint OOF with 1 speaker; abstain safely
        for p in predictions:
            p.calibrated_prob = round(p.raw_score, 5)
            p.ci_low = max(0.0, round(p.raw_score - 0.25, 5))
            p.ci_high = min(1.0, round(p.raw_score + 0.25, 5))
            p.decision = "ABSTAIN"
        return predictions

    # Deterministic speaker-disjoint fold assignment stratified by class balance
    # (prevents OOF Platt intercept inversion when large single-label speakers cluster in one fold).
    y_valid = np.array([p.label for p in valid], dtype=int)
    g_valid = np.array([p.speaker_id for p in valid])
    class_counts = np.bincount(y_valid) if len(y_valid) else np.array([])
    min_class = int(class_counts[class_counts > 0].min()) if np.any(class_counts > 0) else 0
    k_strat = min(k, min_class)
    if len(np.unique(y_valid)) >= 2 and k_strat >= 2:
        sgkf = StratifiedGroupKFold(n_splits=k_strat)
        fold_splits = list(sgkf.split(np.zeros(len(valid)), y_valid, g_valid))
    else:
        spk_to_fold = {spk: i % k for i, spk in enumerate(speakers)}
        fold_splits = [
            (
                np.array([i for i, p in enumerate(valid) if spk_to_fold[p.speaker_id] != f], dtype=int),
                np.array([i for i, p in enumerate(valid) if spk_to_fold[p.speaker_id] == f], dtype=int),
            )
            for f in range(k)
        ]

    # Prefer logit_score blended with raw_score when logit_score exists
    def _base_score(pred: ContenderPrediction) -> float:
        if pred.logit_score is not None:
            return 0.5 * pred.raw_score + 0.5 * pred.logit_score
        return pred.raw_score

    for train_idx, test_idx in fold_splits:
        train_p = [valid[i] for i in train_idx]
        test_p = [valid[i] for i in test_idx]
        if not test_p or not train_p:
            continue
        cal = PlattConformalCalibrator(alpha=alpha, abstain_margin=abstain_margin)
        cal.fit(
            np.array([_base_score(p) for p in train_p], dtype=float),
            np.array([p.label for p in train_p], dtype=float),
        )
        out = cal.predict_with_conformal(np.array([_base_score(p) for p in test_p], dtype=float))
        for pred, (cp, lo, hi, dec) in zip(test_p, out):
            pred.calibrated_prob = cp
            pred.ci_low = lo
            pred.ci_high = hi
            pred.decision = dec

    for p in predictions:
        if (
            p.refused
            or p.error is not None
            or p.intake_status == "AUTO_ABSTAIN_INSUFFICIENT_CONTEXT"
        ):
            p.calibrated_prob = 0.5
            p.ci_low = 0.0
            p.ci_high = 1.0
            p.decision = "ABSTAIN"
    return predictions


def compute_ece(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    """Expected Calibration Error with equal-width probability bins."""
    y = np.asarray(y_true, dtype=float)
    p = np.clip(np.asarray(probs, dtype=float), 0.0, 1.0)
    if len(y) == 0:
        return 1.0
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (p >= lo) & (p <= hi if i == n_bins - 1 else p < hi)
        if np.any(mask):
            acc = float(np.mean(y[mask]))
            conf = float(np.mean(p[mask]))
            ece += (np.sum(mask) / len(y)) * abs(acc - conf)
    return round(float(ece), 6)


def compute_brier_and_skill(y_true: np.ndarray, probs: np.ndarray) -> tuple[float, float]:
    """Return (Brier score, Brier Skill Score vs climatological base-rate predictor)."""
    y = np.asarray(y_true, dtype=float)
    p = np.clip(np.asarray(probs, dtype=float), 0.0, 1.0)
    brier = float(brier_score_loss(y, p))
    base_rate = float(np.mean(y))
    brier_ref = base_rate * (1.0 - base_rate)
    if brier_ref <= 1e-12:
        return round(brier, 6), 0.0
    bss = 1.0 - (brier / brier_ref)
    return round(brier, 6), round(float(bss), 6)


def compute_selective_metrics(
    y_true: np.ndarray,
    probs: np.ndarray,
    coverages: tuple[float, ...] = (0.30, 0.50, 0.70, 1.00),
) -> tuple[float, dict[str, Optional[float]], bool]:
    """Compute AURC (Area Under Risk-Coverage curve) and selective accuracy at target coverages."""
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(probs, dtype=float)
    n = len(y)
    if n == 0:
        return 1.0, {f"{int(c*100)}%": None for c in coverages}, False

    confidence = np.abs(p - 0.5)
    order = np.argsort(-confidence)
    y_ord = y[order]
    pred_ord = (p[order] >= 0.5).astype(int)
    errors = (pred_ord != y_ord).astype(float)

    cum_risks = np.cumsum(errors) / np.arange(1, n + 1)
    aurc = float(np.mean(cum_risks))

    acc_map: dict[str, Optional[float]] = {}
    ordered_accs: list[float] = []
    for cov in coverages:
        k = max(1, int(math.ceil(cov * n)))
        acc = float(1.0 - cum_risks[k - 1])
        acc_map[f"{int(cov*100)}%"] = round(acc, 5)
        ordered_accs.append(acc)

    # Monotonicity: higher confidence (lower coverage) >= full-coverage accuracy (allow tiny finite-sample tie)
    monotonic = ordered_accs[0] >= ordered_accs[-1] - 0.02 and ordered_accs[1] >= ordered_accs[-1] - 0.02
    return round(aurc, 6), acc_map, monotonic


def bootstrap_auroc_ci(
    y_true: np.ndarray,
    probs: np.ndarray,
    speakers: Optional[list[str]] = None,
    n_boot: int = 1000,
    seed: int = 42,
) -> tuple[Optional[float], Optional[float], Optional[float]]:
    """Speaker-clustered bootstrap 95% CI for AUROC."""
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(probs, dtype=float)
    if len(y) < 2 or len(np.unique(y)) < 2:
        return None, None, None
    point = float(roc_auc_score(y, p))
    rng = np.random.default_rng(seed)

    aucs: list[float] = []
    if speakers is not None and len(set(speakers)) >= 3:
        uniq = sorted(set(speakers))
        spk_to_idx = {s: [i for i, sp in enumerate(speakers) if sp == s] for s in uniq}
        for _ in range(n_boot):
            sampled_spks = rng.choice(uniq, size=len(uniq), replace=True)
            idx = [i for s in sampled_spks for i in spk_to_idx[s]]
            yb = y[idx]
            if len(np.unique(yb)) < 2:
                continue
            aucs.append(float(roc_auc_score(yb, p[idx])))
    else:
        for _ in range(n_boot):
            idx = rng.integers(0, len(y), size=len(y))
            yb = y[idx]
            if len(np.unique(yb)) < 2:
                continue
            aucs.append(float(roc_auc_score(yb, p[idx])))

    if not aucs:
        return round(point, 5), None, None
    lo, hi = np.percentile(aucs, [2.5, 97.5])
    return round(point, 5), round(float(lo), 5), round(float(hi), 5)


def _compute_midrank(x: np.ndarray) -> np.ndarray:
    j = np.argsort(x)
    z = x[j]
    n = len(x)
    t = np.zeros(n, dtype=float)
    i = 0
    while i < n:
        k = i
        while k < n and z[k] == z[i]:
            k += 1
        t[i:k] = 0.5 * (i + k - 1) + 1.0
        i = k
    out = np.empty(n, dtype=float)
    out[j] = t
    return out


def delong_paired_test(
    y_true: np.ndarray,
    scores_a: np.ndarray,
    scores_b: np.ndarray,
) -> tuple[Optional[float], Optional[float]]:
    """Fast DeLong's paired test (Sun & Xu, 2014) returning (delta_auroc = A - B, two_sided_p)."""
    y = np.asarray(y_true, dtype=int)
    a = np.asarray(scores_a, dtype=float)
    b = np.asarray(scores_b, dtype=float)
    if len(y) < 4 or len(np.unique(y)) < 2:
        return None, None

    pos_mask = y == 1
    neg_mask = y == 0
    m = int(np.sum(pos_mask))
    n = int(np.sum(neg_mask))
    if m < 2 or n < 2:
        return None, None

    preds = np.vstack([a, b])
    order = np.argsort(-y)
    preds_ordered = preds[:, order]

    pos_preds = preds_ordered[:, :m]
    neg_preds = preds_ordered[:, m:]
    k = preds.shape[0]

    tx = np.empty((k, m), dtype=float)
    ty = np.empty((k, n), dtype=float)
    tz = np.empty((k, m + n), dtype=float)
    for r in range(k):
        tx[r] = _compute_midrank(pos_preds[r])
        ty[r] = _compute_midrank(neg_preds[r])
        tz[r] = _compute_midrank(preds_ordered[r])

    aucs = tz[:, :m].sum(axis=1) / (m * n) - (m + 1.0) / (2.0 * n)
    v01 = (tz[:, :m] - tx) / n
    v10 = 1.0 - (tz[:, m:] - ty) / m

    sx = np.cov(v01)
    sy = np.cov(v10)
    delong_cov = sx / m + sy / n

    diff = float(aucs[0] - aucs[1])
    var_diff = float(delong_cov[0, 0] + delong_cov[1, 1] - 2.0 * delong_cov[0, 1])
    if var_diff <= 1e-12:
        p_val = 1.0 if abs(diff) < 1e-12 else 0.0
    else:
        z = abs(diff) / math.sqrt(var_diff)
        p_val = float(2.0 * (1.0 - norm.cdf(z)))
    return round(diff, 5), round(p_val, 6)
