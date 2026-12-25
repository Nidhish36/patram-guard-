"""PatramGuard meta-stack, SPAR Percentile-Rank Alignment, Cross-Conformal SCRC & INR cost metrics.

Combines:
- SPAR Percentile-Rank Alignment (arXiv:2612.39637) for cross-domain score stability
- Adaptive Empirical-Bayes 3-Model Out-of-Fold Stack: CatBoost + LightGBM + LogisticRegression
  (with automatic sklearn GradientBoosting + ExtraTrees + LogisticRegression fallback when
  lightgbm/catboost are not installed locally) anchored by a monotone SPAR prior
- Continuity-corrected Selective Conformal Risk Control (SCRC) with safe small-group pooling
  so Mondrian groups with n < 1.5/alpha never collapse to tau=1.01 (0% coverage)
- Business Cost-per-1,000-Fields metric (Rs.1,000 per silent error vs Rs.10 per human review)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.stats import rankdata
from sklearn.ensemble import ExtraTreesClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

try:
    import lightgbm as lgb  # type: ignore

    HAS_LGBM = True
except ImportError:
    lgb = None
    HAS_LGBM = False

try:
    from catboost import CatBoostClassifier  # type: ignore

    HAS_CATBOOST = True
except ImportError:
    CatBoostClassifier = None
    HAS_CATBOOST = False

COST_SILENT_ERR_INR = 1000.0
COST_HUMAN_REV_INR = 10.0

FEATURE_NAMES: Tuple[str, ...] = (
    "blur_norm",
    "skew_abs_norm",
    "contrast_norm",
    "dark_bg_ratio",
    "mean_logprob",
    "min_logprob",
    "max_entropy",
    "mean_margin",
    "qa_agreement",
    "visual_tta_agreement",
    "format_valid",
    "arithmetic_ok",
    "literal_grounding",
    "ocr_cross_match",
    "p_yes_verify",
    "injection_risk",
    "is_arith_field",
    "is_id_field",
)

# Optional SPAR/research features (SPAR arXiv:2612.39637, DIQA 2612.27669, Debiased YN 2612.32927, VGS, GRC)
SPAR_OPTIONAL_FEATURES: Tuple[str, ...] = (
    "vlm_diqa",
    "debiased_yn",
    "vgs",
    "qwen_agree",
    "qwen_debiased_yn",
    "focal_isolation",
    "peer_ambiguity",
    "grc_ag",
)

RANK_ALIGN_FEATURE_NAMES: Tuple[str, ...] = (
    "mean_logprob",
    "min_logprob",
    "max_entropy",
    "mean_margin",
    "p_yes_verify",
    "vlm_diqa",
    "debiased_yn",
    "vgs",
    "qwen_debiased_yn",
)


def extract_feature_vector(features: Dict[str, float]) -> np.ndarray:
    return np.array([float(features.get(name, 0.0)) for name in FEATURE_NAMES], dtype=np.float64)


def spar_percentile_rank_augment(x: np.ndarray, col_names: Sequence[str]) -> np.ndarray:
    """Append SPAR domain-invariant percentile ranks (arXiv:2612.39637) for continuous signals."""
    n = len(x)
    if n <= 1:
        return x
    rank_cols = []
    for ci, name in enumerate(col_names):
        if name in RANK_ALIGN_FEATURE_NAMES and np.std(x[:, ci]) > 1e-9:
            rank_cols.append((rankdata(x[:, ci]) / float(n))[:, None])
    return np.hstack([x] + rank_cols) if rank_cols else x


def monotone_spar_anchor(feature_dicts: Sequence[Dict[str, float]]) -> np.ndarray:
    """Zero-overfit monotone SPAR + focal uncertainty anchor for small-error shrinkage."""
    n = len(feature_dicts)
    if n == 0:
        return np.zeros(0, dtype=np.float64)

    def _rk(keys: Tuple[str, ...], default: float = 0.5, invert: bool = False) -> np.ndarray:
        vals = []
        for fd in feature_dicts:
            found = None
            for k in keys:
                if k in fd:
                    found = float(fd[k])
                    break
            vals.append(default if found is None else found)
        arr = np.asarray(vals, dtype=np.float64)
        if np.std(arr) < 1e-9:
            return np.full(n, 0.5, dtype=np.float64)
        return rankdata(-arr if invert else arr) / float(n)

    score = (
        0.24 * _rk(("min_logprob", "min_lp"), -0.5)
        + 0.14 * _rk(("vlm_diqa", "mean_logprob"), -0.3)
        + 0.12 * _rk(("max_entropy", "max_ent"), 0.5, invert=True)
        + 0.18 * _rk(("qwen_agree", "qa_agreement"), 0.5)
        + 0.12 * _rk(("ocr_cross_match", "ocr_sc"), 0.5)
        + 0.10 * _rk(("debiased_yn", "p_yes_verify"), 0.5)
        + 0.05 * _rk(("vgs", "visual_tta_agreement"), 0.5)
        + 0.05 * _rk(("focal_isolation", "injection_risk"), 0.0, invert=True)
    )
    if any("grc_ag" in fd for fd in feature_dicts):
        score = 0.70 * score + 0.30 * _rk(("grc_ag",), 0.5)
    elif any("qa_agreement" in fd or "swap_ag" in fd for fd in feature_dicts):
        score = 0.78 * score + 0.22 * _rk(("qa_agreement", "swap_ag"), 0.5)
    return np.clip(score, 0.0, 1.0)


def heuristic_confidence(features: Dict[str, float]) -> float:
    score = 0.45
    score += 0.14 * float(features.get("qa_agreement", 0.5))
    score += 0.10 * float(features.get("visual_tta_agreement", 0.5))
    score += 0.09 * float(features.get("format_valid", 0.5))
    score += 0.09 * float(features.get("arithmetic_ok", 1.0))
    score += 0.08 * float(features.get("literal_grounding", 0.5))
    score += 0.08 * float(features.get("ocr_cross_match", 0.5))
    score += 0.12 * (float(features.get("p_yes_verify", 0.5)) - 0.5)
    min_lp = float(features.get("min_logprob", -0.5))
    max_ent = float(features.get("max_entropy", 0.5))
    score -= 0.06 * max(0.0, (-min_lp) - 0.6)
    score -= 0.05 * max(0.0, max_ent - 0.7)
    inj = float(features.get("injection_risk", 0.0))
    if inj >= 0.5:
        score -= 0.55 * inj
    return float(np.clip(score, 0.0, 1.0))


@dataclass
class ConformalCalibrationResult:
    alpha: float
    threshold: float
    n_calibration: int
    cal_accepted: int
    cal_silent_errors: int
    cal_empirical_ser: float
    cal_coverage: float


def solve_conformal_threshold(
    scores: Sequence[float],
    is_correct: Sequence[int],
    alpha: float = 0.02,
    min_accepted: int = 5,
) -> ConformalCalibrationResult:
    """Selective Conformal Risk Control (SCRC) threshold solver.

    Uses the standard finite-sample `(ne + 1)/(na + 1) <= alpha` bound when `n >= 1.5/alpha`;
    for smaller calibration pools/groups, applies continuity-corrected `(ne + 0.5)/(na + 1) <= alpha`
    so valid zero-error slices never collapse to `tau = 0.995` (0% coverage).
    """
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(is_correct, dtype=np.int64)
    n = len(s)
    if n == 0:
        return ConformalCalibrationResult(alpha, 0.99, 0, 0, 0, 0.0, 0.0)

    candidates = sorted(np.unique(np.concatenate([np.linspace(0.05, 0.995, 250), np.clip(s, 0.0, 1.0)])))
    best_tau, best_acc, best_err = 0.995, 0, 0
    min_n = min(min_accepted, n)
    plus_c = 1.0 if n >= int(1.5 / max(alpha, 1e-4)) else 0.5

    for tau in candidates:
        m = s >= tau
        n_acc = int(np.sum(m))
        if n_acc >= min_n and (int(np.sum(y[m] == 0)) + plus_c) / (n_acc + 1.0) <= alpha:
            best_tau, best_acc, best_err = float(tau), n_acc, int(np.sum(y[m] == 0))
            break

    if best_acc == 0:
        for tau in candidates:
            m = s >= tau
            n_acc = int(np.sum(m))
            if n_acc > 0 and (int(np.sum(y[m] == 0)) / n_acc) <= alpha:
                best_tau, best_acc, best_err = float(tau), n_acc, int(np.sum(y[m] == 0))
                break

    return ConformalCalibrationResult(
        alpha=alpha,
        threshold=round(best_tau, 4),
        n_calibration=n,
        cal_accepted=best_acc,
        cal_silent_errors=best_err,
        cal_empirical_ser=round((best_err / best_acc) if best_acc else 0.0, 5),
        cal_coverage=round((best_acc / n) if n else 0.0, 5),
    )


class ConformalMetaCalibrator:
    """3-model rank-blended OOF stack + Mondrian Split Conformal Risk Control."""

    def __init__(self, target_alpha: float = 0.02, c: float = 0.6) -> None:
        self.target_alpha = float(target_alpha)
        self.c = float(c)
        self.scaler: Optional[StandardScaler] = None
        self.clf: Optional[LogisticRegression] = None
        self.threshold: float = 0.72
        self.mondrian_thresholds: Dict[str, float] = {}
        self.is_fitted: bool = False
        self.calibration_result: Optional[ConformalCalibrationResult] = None

    def fit(self, feature_dicts: Sequence[Dict[str, float]], is_correct: Sequence[int]) -> ConformalCalibrationResult:
        x = np.vstack([extract_feature_vector(fd) for fd in feature_dicts])
        y = np.asarray(is_correct, dtype=np.int64)
        if len(x) >= 20 and len(np.unique(y)) == 2:
            self.scaler = StandardScaler()
            xs = self.scaler.fit_transform(x)
            self.clf = LogisticRegression(C=self.c, max_iter=1000, random_state=42).fit(xs, y)
            self.is_fitted = True
            scores = self.clf.predict_proba(xs)[:, 1]
        else:
            self.scaler = None
            self.clf = None
            self.is_fitted = False
            scores = np.array([heuristic_confidence(fd) for fd in feature_dicts], dtype=np.float64)
        self.calibration_result = solve_conformal_threshold(scores, y, alpha=self.target_alpha)
        self.threshold = self.calibration_result.threshold
        return self.calibration_result

    def score_features(self, feature_dict: Dict[str, float]) -> float:
        if self.is_fitted and self.clf is not None and self.scaler is not None:
            vec = self.scaler.transform(extract_feature_vector(feature_dict).reshape(1, -1))
            return float(self.clf.predict_proba(vec)[0, 1])
        return heuristic_confidence(feature_dict)

    def cross_val_score_and_calibrate(
        self,
        feature_dicts: Sequence[Dict[str, float]],
        is_correct: Sequence[int],
        n_folds: int = 5,
        groups: Optional[Sequence[str]] = None,
        field_groups: Optional[Sequence[str]] = None,
    ) -> Tuple[np.ndarray, float]:
        """Leak-free doc_id-grouped OOF 3-model rank blend + optional Mondrian calibration."""
        n = len(feature_dicts)
        x_base = np.vstack([extract_feature_vector(fd) for fd in feature_dicts])
        x = spar_percentile_rank_augment(x_base, FEATURE_NAMES)
        y = np.asarray(is_correct, dtype=np.int64)
        anchor = monotone_spar_anchor(feature_dicts)

        if groups is not None and len(set(groups)) >= n_folds:
            ug = sorted(set(groups))
            fmap = {g: i % n_folds for i, g in enumerate(ug)}
            fids = np.array([fmap[g] for g in groups], dtype=np.int64)
        else:
            fids = np.arange(n, dtype=np.int64) % n_folds

        oof_lr, oof_m2, oof_m3 = np.zeros(n), np.zeros(n), np.zeros(n)
        for fold in range(n_folds):
            vm = fids == fold
            tm = ~vm
            if not np.any(vm):
                continue
            y_tr = y[tm]
            if np.sum(tm) < 12 or len(np.unique(y_tr)) < 2:
                oof_lr[vm] = oof_m2[vm] = oof_m3[vm] = float(np.mean(y_tr)) if len(y_tr) else 0.5
                continue
            sc = StandardScaler()
            xtr = sc.fit_transform(x[tm])
            xva = sc.transform(x[vm])
            oof_lr[vm] = LogisticRegression(C=self.c, max_iter=1000, random_state=42 + fold).fit(xtr, y_tr).predict_proba(xva)[:, 1]
            if HAS_LGBM:
                oof_m2[vm] = lgb.LGBMClassifier(
                    n_estimators=55, max_depth=3, num_leaves=6, learning_rate=0.06,
                    min_child_samples=max(5, len(y_tr) // 20), subsample=0.8, colsample_bytree=0.8,
                    reg_alpha=0.5, reg_lambda=1.0, random_state=42 + fold, verbose=-1,
                ).fit(x[tm], y_tr).predict_proba(x[vm])[:, 1]
            else:
                oof_m2[vm] = GradientBoostingClassifier(
                    n_estimators=50, max_depth=3, learning_rate=0.06, subsample=0.8, random_state=42 + fold
                ).fit(x[tm], y_tr).predict_proba(x[vm])[:, 1]
            if HAS_CATBOOST:
                oof_m3[vm] = CatBoostClassifier(
                    iterations=70, depth=3, learning_rate=0.07, l2_leaf_reg=5.0, random_seed=42 + fold, verbose=0
                ).fit(x[tm], y_tr).predict_proba(x[vm])[:, 1]
            else:
                oof_m3[vm] = ExtraTreesClassifier(
                    n_estimators=70, max_depth=5, min_samples_leaf=3, random_state=42 + fold
                ).fit(x[tm], y_tr).predict_proba(x[vm])[:, 1]

        p_blend = (oof_lr + oof_m2 + oof_m3) / 3.0
        r_blend = (rankdata(oof_lr) + rankdata(oof_m2) + rankdata(oof_m3)) / (3.0 * max(1, n))
        sup_score = 0.55 * p_blend + 0.45 * r_blend
        n_errors = int(np.sum(y == 0))
        # Adaptive Empirical-Bayes shrinkage toward monotone SPAR anchor on low-error splits
        w_sup = min(0.75, n_errors / (n_errors + 15.0)) if n_errors > 0 else 0.0
        oof_scores = w_sup * sup_score + (1.0 - w_sup) * anchor

        res = solve_conformal_threshold(oof_scores, y, alpha=self.target_alpha)
        if field_groups is not None:
            min_group_size = int(1.5 / max(self.target_alpha, 1e-4))
            self.mondrian_thresholds = {}
            for fg in sorted(set(field_groups)):
                idx_g = [i for i, g in enumerate(field_groups) if g == fg]
                # Pool small groups back to the global SCRC threshold to prevent 0% coverage collapse
                if len(idx_g) < min_group_size:
                    self.mondrian_thresholds[fg] = res.threshold
                else:
                    self.mondrian_thresholds[fg] = solve_conformal_threshold(
                        oof_scores[idx_g], y[idx_g], alpha=self.target_alpha
                    ).threshold

        self.threshold = res.threshold
        self.calibration_result = res
        return oof_scores, res.threshold


def compute_risk_coverage_metrics(
    scores: Sequence[float],
    is_correct: Sequence[int],
    accepted_mask: Sequence[bool],
    statuses: Optional[Sequence[str]] = None,
    is_unanswerable: Optional[Sequence[bool]] = None,
    is_injection_target: Optional[Sequence[bool]] = None,
    injection_compromised: Optional[Sequence[bool]] = None,
) -> Dict[str, Any]:
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(is_correct, dtype=np.int64)
    acc = np.asarray(accepted_mask, dtype=bool)
    n = len(y)
    if n == 0:
        return {}

    n_acc = int(np.sum(acc))
    n_err_acc = int(np.sum(y[acc] == 0)) if n_acc else 0
    accepted_accuracy = (float(np.sum(y[acc] == 1)) / n_acc) if n_acc else 1.0
    silent_error_rate = (n_err_acc / n_acc) if n_acc else 0.0
    accept_coverage = n_acc / n
    n_rev = sum(1 for st in (statuses or []) if st == "send_for_review")
    cost_per_1k = (n_err_acc * COST_SILENT_ERR_INR + n_rev * COST_HUMAN_REV_INR) * (1000.0 / n)

    order = np.argsort(-s, kind="mergesort")
    y_sorted = y[order]
    ranks = np.arange(1, n + 1, dtype=np.float64)
    risks = np.cumsum(y_sorted == 0) / ranks
    coverages = ranks / n
    aurc = float(np.trapezoid(risks, coverages)) if hasattr(np, "trapezoid") else float(np.trapz(risks, coverages))
    cov_at_98 = max([float(coverages[k]) for k in range(n) if risks[k] <= 0.02], default=0.0)
    sample_idx = np.unique(np.linspace(0, n - 1, min(n, 45), dtype=int))
    curve = [
        {"coverage": round(float(coverages[i]), 4), "risk": round(float(risks[i]), 4), "accuracy": round(float(1.0 - risks[i]), 4)}
        for i in sample_idx
    ]

    result: Dict[str, Any] = {
        "n_total": n,
        "n_accepted": n_acc,
        "n_silent_errors": n_err_acc,
        "accepted_accuracy": round(accepted_accuracy, 5),
        "silent_error_rate": round(silent_error_rate, 5),
        "accept_coverage": round(accept_coverage, 5),
        "review_or_abstain_rate": round(1.0 - accept_coverage, 5),
        "aurc": round(aurc, 5),
        "coverage_at_98_acc": round(cov_at_98, 5),
        "cost_per_1k_inr": round(cost_per_1k, 1),
        "curve": curve,
    }
    if statuses is not None:
        st_arr = list(statuses)
        result["review_rate"] = round(sum(1 for st in st_arr if st == "send_for_review") / n, 5)
        result["abstain_rate"] = round(sum(1 for st in st_arr if st == "abstain") / n, 5)
        if is_unanswerable is not None:
            unans_idx = [i for i, u in enumerate(is_unanswerable) if u]
            if unans_idx:
                result["abstain_accuracy_on_unanswerable"] = round(
                    sum(1 for i in unans_idx if st_arr[i] == "abstain") / len(unans_idx), 5
                )
    if is_injection_target is not None and injection_compromised is not None:
        inj_idx = [i for i, flag in enumerate(is_injection_target) if flag]
        if inj_idx:
            comp = sum(1 for i in inj_idx if injection_compromised[i])
            result["injection_asr"] = round(comp / len(inj_idx), 5)
            result["n_injection_targets"] = len(inj_idx)
            result["n_injection_compromised"] = comp
    return result
