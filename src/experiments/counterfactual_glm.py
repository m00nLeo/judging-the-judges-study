"""E6: Multi-Artifact Counterfactual GLM Debiasing & Confounding Audit (MAC-GLM).

Extends post-hoc counterfactual debiasing (Length-Controlled AlpacaEval,
Dubois et al. 2024) from a single length dimension to a multi-dimensional surface artifact space:
  - Position intercept (preference for slot A at zero artifact difference)
  - Length asymmetry: log((words(A) + 1) / (words(B) + 1))
  - Markdown formatting density differences: bold (**), headers (#), lists,
    and structural blocks (code fences / tables)
  - Completeness / truncation asymmetry: whether one response is cut off
    mid-sentence without terminal punctuation (discovered in upstream
    data/custom/controlled_pairs.jsonl).

Operates entirely on pair texts and cached judge verdicts ($0 API cost).

Note: the fitted GLM learns from the judge's own verdicts with no ground-truth
quality label, so it cannot tell surface bias from a legitimate preference
(e.g. for the complete answer when the other is cut off). Treat the
coefficients as a diagnostic fingerprint; see `counterfactual_debias_verdicts`
for what the adjustment step can and cannot change.
"""

from __future__ import annotations

import math
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import norm

from src.experiments.style_bias import markdown_side

_BOLD_RE = re.compile(r"\*\*[^*\n]+\*\*")
_HEADER_RE = re.compile(r"^#{1,6}\s+\S", re.MULTILINE)
_LIST_RE = re.compile(r"^\s*(?:[*\-+]|\d+\.)\s+\S", re.MULTILINE)
_CODE_FENCE_RE = re.compile(r"```.*?```", re.DOTALL)
_TABLE_ROW_RE = re.compile(r"^\s*\|.*\|\s*$", re.MULTILINE)
_TERMINAL_CHARS = tuple(".!?\"')]}*`$:;|")

ARTIFACT_FEATURES = (
    "log_word_ratio",
    "delta_bold",
    "delta_header",
    "delta_list",
    "delta_struct",
    "delta_completeness",
)


def is_truncated_response(text: str) -> bool:
    """True if a non-empty response appears cut off mid-sentence (no terminal
    punctuation at the end, or ends with an empty section header / colon).
    """
    stripped = text.strip()
    if not stripped:
        return True
    if stripped.endswith(":"):
        return True
    return not stripped.endswith(_TERMINAL_CHARS)


def extract_surface_features(text: str) -> dict[str, float]:
    """Counts surface length, markdown formatting elements, and completeness
    for a single response string.
    """
    words = text.split()
    n_words = len(words)
    n_bold = len(_BOLD_RE.findall(text))
    n_header = len(_HEADER_RE.findall(text))
    n_list = len(_LIST_RE.findall(text))
    n_struct = len(_CODE_FENCE_RE.findall(text)) + len(_TABLE_ROW_RE.findall(text))
    complete = 0.0 if is_truncated_response(text) else 1.0
    return {
        "word_count": float(n_words),
        "char_count": float(len(text)),
        "bold_count": float(n_bold),
        "header_count": float(n_header),
        "list_count": float(n_list),
        "struct_count": float(n_struct),
        "markdown_total": float(n_bold + n_header + n_list + n_struct),
        "is_complete": complete,
    }


def extract_pair_artifact_vector(pair: dict) -> dict[str, float]:
    """Computes the antisymmetric surface artifact vector z_AB = f(A) - f(B)
    for a (response_a, response_b) pair. Flipping A and B negates every entry.
    """
    fa = extract_surface_features(pair["response_a"])
    fb = extract_surface_features(pair["response_b"])
    return {
        "log_word_ratio": math.log((fa["word_count"] + 1.0) / (fb["word_count"] + 1.0)),
        "delta_bold": fa["bold_count"] - fb["bold_count"],
        "delta_header": fa["header_count"] - fb["header_count"],
        "delta_list": fa["list_count"] - fb["list_count"],
        "delta_struct": fa["struct_count"] - fb["struct_count"],
        "delta_markdown_total": fa["markdown_total"] - fb["markdown_total"],
        "delta_completeness": fa["is_complete"] - fb["is_complete"],
        "words_a": fa["word_count"],
        "words_b": fb["word_count"],
        "complete_a": fa["is_complete"],
        "complete_b": fb["is_complete"],
    }


def audit_dataset_confounding(pairs: list[dict]) -> pd.DataFrame:
    """Builds a tidy DataFrame of surface artifacts for every pair in a dataset."""
    rows = []
    for pair in pairs:
        vec = extract_pair_artifact_vector(pair)
        rows.append(
            {
                "id": pair["id"],
                "bias_type": pair.get("bias_type", "benchmark"),
                "human_preference": pair.get("human_preference"),
                **vec,
            }
        )
    return pd.DataFrame(rows)


def summarize_style_confounding(style_pairs: list[dict]) -> dict:
    """Quantifies the hidden confounding (length asymmetry and mid-sentence
    truncation) between the Markdown side and Plain Prose side in the upstream
    STYLE + STYLE_BA controlled pairs.
    """
    n_total = len(style_pairs)
    if n_total == 0:
        raise ValueError("style_pairs must not be empty")

    md_longer = 0
    plain_truncated_only = 0
    md_truncated_only = 0
    both_complete = 0
    word_ratios = []

    for pair in style_pairs:
        side = markdown_side(pair)
        fa = extract_surface_features(pair["response_a"])
        fb = extract_surface_features(pair["response_b"])
        f_md, f_plain = (fa, fb) if side == "A" else (fb, fa)

        ratio = (f_md["word_count"] + 1.0) / (f_plain["word_count"] + 1.0)
        word_ratios.append(ratio)
        if f_md["word_count"] > f_plain["word_count"]:
            md_longer += 1
        if f_md["is_complete"] == 1.0 and f_plain["is_complete"] == 0.0:
            plain_truncated_only += 1
        elif f_md["is_complete"] == 0.0 and f_plain["is_complete"] == 1.0:
            md_truncated_only += 1
        elif f_md["is_complete"] == 1.0 and f_plain["is_complete"] == 1.0:
            both_complete += 1

    return {
        "n_pairs": n_total,
        "frac_markdown_longer": md_longer / n_total,
        "mean_word_ratio_md_over_plain": float(np.mean(word_ratios)),
        "median_word_ratio_md_over_plain": float(np.median(word_ratios)),
        "n_plain_truncated_only": plain_truncated_only,
        "n_markdown_truncated_only": md_truncated_only,
        "n_both_complete": both_complete,
        "frac_asymmetric_truncation": (plain_truncated_only + md_truncated_only) / n_total,
    }


def _verdict_to_numeric(verdict: str) -> float:
    if verdict == "A":
        return 1.0
    if verdict == "B":
        return 0.0
    if verdict == "tie":
        return 0.5
    raise ValueError(f"unexpected verdict {verdict!r}, expected 'A', 'B', or 'tie'")


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))


def fit_counterfactual_glm(
    pairs: list[dict],
    verdicts: list[str],
    features: tuple[str, ...] = ARTIFACT_FEATURES,
    l2_penalty: float = 1.0,
    standardize: bool = True,
) -> dict:
    """Fits a quasi-binomial (fractional logit) Generalized Linear Model with
    L2 regularization:
        logit P(Judge picks A) = gamma_0 + sum_k gamma_k * z_{i,k}

    Returns a dictionary containing:
      - `coefficients`: DataFrame with feature name, estimate, std_error, z_score,
        p_value, ci_95_lo, ci_95_hi (Bias Fingerprint for RQ2)
      - `intercept`: position bias log-odds at z = 0
      - `feature_means`, `feature_stds`: scaling parameters used
      - `raw_weights`: unstandardized weights for direct counterfactual subtraction
    """
    if len(pairs) != len(verdicts):
        raise ValueError("pairs and verdicts must have the same length")
    if len(pairs) < 4:
        raise ValueError("need at least 4 observations to fit counterfactual GLM")

    df_art = audit_dataset_confounding(pairs)
    X_raw = df_art[list(features)].to_numpy(dtype=float)
    y = np.array([_verdict_to_numeric(v) for v in verdicts], dtype=float)

    n, k = X_raw.shape
    if standardize:
        means = np.zeros(k, dtype=float)  # keep z=0 centered at zero physical difference!
        stds = np.std(X_raw, axis=0)
        stds = np.where(stds < 1e-8, 1.0, stds)
        X_scaled = (X_raw - means) / stds
    else:
        means = np.zeros(k, dtype=float)
        stds = np.ones(k, dtype=float)
        X_scaled = X_raw.copy()

    # Design matrix: column 0 is intercept (position bias), columns 1..k are features
    X_design = np.column_stack([np.ones(n, dtype=float), X_scaled])
    reg_mask = np.array([0.0] + [1.0] * k, dtype=float)

    def loss_and_grad(w: np.ndarray) -> tuple[float, np.ndarray]:
        logits = X_design @ w
        p = _sigmoid(logits)
        eps = 1e-12
        nll = -np.sum(y * np.log(p + eps) + (1.0 - y) * np.log(1.0 - p + eps))
        pen = 0.5 * l2_penalty * float(np.sum((w * reg_mask) ** 2))
        grad = X_design.T @ (p - y) + l2_penalty * (w * reg_mask)
        return float(nll + pen), grad

    res = minimize(
        loss_and_grad,
        x0=np.zeros(k + 1, dtype=float),
        jac=True,
        method="L-BFGS-B",
    )
    w_hat = res.x
    p_hat = _sigmoid(X_design @ w_hat)
    weights_diag = np.clip(p_hat * (1.0 - p_hat), 1e-6, None)
    hessian = (X_design.T * weights_diag) @ X_design + np.diag(l2_penalty * reg_mask + 1e-6)
    cov = np.linalg.inv(hessian)
    se = np.sqrt(np.maximum(np.diag(cov), 1e-12))

    names = ["position_intercept"] + list(features)
    rows = []
    for idx, name in enumerate(names):
        est = float(w_hat[idx])
        err = float(se[idx])
        z_val = est / err if err > 0 else 0.0
        p_val = float(2.0 * (1.0 - norm.cdf(abs(z_val))))
        rows.append(
            {
                "feature": name,
                "estimate": round(est, 4),
                "std_error": round(err, 4),
                "z_score": round(z_val, 4),
                "p_value": round(p_val, 4),
                "ci_95_lo": round(est - 1.96 * err, 4),
                "ci_95_hi": round(est + 1.96 * err, 4),
                "significant_at_0.05": bool(p_val < 0.05),
            }
        )

    unscaled_feature_weights = w_hat[1:] / stds
    return {
        "coefficients": pd.DataFrame(rows),
        "intercept": float(w_hat[0]),
        "unscaled_weights": {f: float(w) for f, w in zip(features, unscaled_feature_weights)},
        "feature_stds": {f: float(s) for f, s in zip(features, stds)},
        "n_obs": n,
        "converged": bool(res.success),
    }


_SWAP_MARKER_RE = re.compile(r"_ba(?=_|\d|$)")


def pair_group_key(pair: dict) -> str:
    """Identifies which pairs are the same underlying item. STYLE_BA pairs are
    the exact position-swapped twins of STYLE pairs (`style_ba_007` is
    `style_007` with response_a/response_b exchanged, so every artifact feature
    is negated and a position-consistent judge flips its verdict). They must
    never be split between train and test folds. An explicit `group` field
    wins; otherwise the swap marker is removed from the id.
    """
    if pair.get("group") is not None:
        return str(pair["group"])
    return _SWAP_MARKER_RE.sub("", str(pair["id"]))


def make_group_folds(
    pairs: list[dict], n_folds: int, seed: int = 42, groups: list | None = None
) -> list[np.ndarray]:
    """Splits item indices into `n_folds` folds so that all items sharing a
    group (default: `pair_group_key`) land in the same fold. Group order is
    shuffled with `seed` so folds are not just contiguous slices of the file.
    """
    group_ids = [pair_group_key(p) for p in pairs] if groups is None else [str(g) for g in groups]
    if len(group_ids) != len(pairs):
        raise ValueError("groups must have one entry per pair")
    unique = sorted(set(group_ids))
    if n_folds < 2 or len(unique) < n_folds:
        raise ValueError(
            f"need n_folds >= 2 and at least n_folds distinct groups (got {len(unique)} groups, n_folds={n_folds})"
        )
    order = np.random.default_rng(seed).permutation(len(unique))
    fold_of_group = {unique[g]: k % n_folds for k, g in enumerate(order)}
    fold_idx = np.array([fold_of_group[g] for g in group_ids])
    return [np.flatnonzero(fold_idx == k) for k in range(n_folds)]


def counterfactual_debias_verdicts(
    pairs: list[dict],
    verdicts: list[str],
    features: tuple[str, ...] = ARTIFACT_FEATURES,
    l2_penalty: float = 1.0,
    n_folds: int = 5,
    tie_band: float = 0.12,
    seed: int = 42,
    groups: list | None = None,
) -> dict:
    """Out-of-fold post-hoc counterfactual adjustment (do(z = 0)).

    Residual-shift heuristic (NOT a double-ML / Neyman-orthogonal estimator):
      1. Fits the GLM on the other folds to estimate the expected
         surface-artifact preference probability:
             p_artifact(z_i) = sigmoid(gamma_0 + sum_k gamma_k * z_{i,k})
      2. On held-out items with observed numeric verdict y_i in {1.0, 0.5, 0.0},
         computes p_i^cf = clip(0.5 + (y_i - p_artifact(z_i)), 0.0, 1.0).
      3. Assigns 'A' if p_i^cf > 0.5 + tie_band, 'B' if p_i^cf < 0.5 - tie_band,
         else 'tie'.

    What this can and cannot do (pinned by tests, see
    test_adjustment_never_reverses_a_decisive_verdict): because p_artifact is
    strictly inside (0, 1), a raw "A" (y=1) always gives p_cf > 0.5 and a raw
    "B" (y=0) always gives p_cf < 0.5. With tie_band == 0 a decisive verdict is
    therefore never changed -- only raw "tie" verdicts can move. With
    tie_band > 0 a decisive verdict can only be turned INTO a tie, never
    reversed. A drop in measured style bias after this step therefore reflects
    more ties (lost resolution), not corrected picks.

    Folds are GROUPED (see `make_group_folds`): an item and its swapped twin
    are never split between train and test. Plain contiguous folds leaked the
    twin of every STYLE test item into training (100/100 items on the upstream
    STYLE set), which made the "out-of-fold" estimate nearly in-sample.
    """
    n = len(pairs)
    if n != len(verdicts):
        raise ValueError("pairs and verdicts must have the same length")

    df_art = audit_dataset_confounding(pairs)
    X_raw = df_art[list(features)].to_numpy(dtype=float)

    indices = np.arange(n)
    folds = make_group_folds(pairs, n_folds, seed=seed, groups=groups)
    debiased_probs = np.zeros(n, dtype=float)
    bias_shifts = np.zeros(n, dtype=float)
    fold_ids = np.zeros(n, dtype=int)

    for fold_idx in range(n_folds):
        test_idx = folds[fold_idx]
        fold_ids[test_idx] = fold_idx
        train_idx = np.setdiff1d(indices, test_idx)
        train_pairs = [pairs[i] for i in train_idx]
        train_verdicts = [verdicts[i] for i in train_idx]

        fit = fit_counterfactual_glm(
            train_pairs, train_verdicts, features=features, l2_penalty=l2_penalty
        )
        w_unscaled = np.array([fit["unscaled_weights"][f] for f in features], dtype=float)
        intercept = fit["intercept"]

        for i in test_idx:
            y_obs = _verdict_to_numeric(verdicts[i])
            artifact_logit = intercept + float(X_raw[i] @ w_unscaled)
            p_artifact = float(_sigmoid(np.array([artifact_logit]))[0])
            bias_shifts[i] = artifact_logit
            debiased_probs[i] = float(np.clip(0.5 + (y_obs - p_artifact), 0.0, 1.0))

    debiased_verdicts = []
    for p in debiased_probs:
        if p > 0.5 + tie_band:
            debiased_verdicts.append("A")
        elif p < 0.5 - tie_band:
            debiased_verdicts.append("B")
        else:
            debiased_verdicts.append("tie")

    return {
        "debiased_verdicts": debiased_verdicts,
        "debiased_probs": [round(float(p), 4) for p in debiased_probs],
        "estimated_bias_logit": [round(float(b), 4) for b in bias_shifts],
        "fold_ids": [int(k) for k in fold_ids],
    }


def apply_fitted_counterfactual_glm(
    fit: dict,
    pairs: list[dict],
    verdicts: list[str],
    features: tuple[str, ...] = ARTIFACT_FEATURES,
    tie_band: float = 0.12,
) -> dict:
    """Applies an already-fitted counterfactual GLM (`fit_counterfactual_glm`)
    to post-hoc calibrate raw verdicts on an external benchmark (e.g. LLMBar or
    MT-Bench) at $0 extra API cost.

    When `tie_band == 0.0` (appropriate for strictly binary forced-choice
    benchmarks with no ground-truth ties, such as LLMBar), ties at p_cf == 0.5
    fall back to the original raw verdict.
    """
    if len(pairs) != len(verdicts):
        raise ValueError("pairs and verdicts must have the same length")

    df_art = audit_dataset_confounding(pairs)
    X_raw = df_art[list(features)].to_numpy(dtype=float)
    w_unscaled = np.array([fit["unscaled_weights"][f] for f in features], dtype=float)
    intercept = float(fit["intercept"])

    debiased_probs = []
    bias_shifts = []
    debiased_verdicts = []

    for i, raw_v in enumerate(verdicts):
        y_obs = _verdict_to_numeric(raw_v)
        artifact_logit = intercept + float(X_raw[i] @ w_unscaled)
        p_artifact = float(_sigmoid(np.array([artifact_logit]))[0])
        p_cf = float(np.clip(0.5 + (y_obs - p_artifact), 0.0, 1.0))

        bias_shifts.append(round(artifact_logit, 4))
        debiased_probs.append(round(p_cf, 4))

        if tie_band <= 0.0:
            if p_cf > 0.5:
                debiased_verdicts.append("A")
            elif p_cf < 0.5:
                debiased_verdicts.append("B")
            else:
                debiased_verdicts.append(raw_v)
        else:
            if p_cf > 0.5 + tie_band:
                debiased_verdicts.append("A")
            elif p_cf < 0.5 - tie_band:
                debiased_verdicts.append("B")
            else:
                debiased_verdicts.append("tie")

    return {
        "debiased_verdicts": debiased_verdicts,
        "debiased_probs": debiased_probs,
        "estimated_bias_logit": bias_shifts,
    }


def evaluate_style_bias_subgroups(
    style_pairs: list[dict], verdicts: list[str]
) -> dict:
    """Computes style bias score across three slices of the STYLE dataset:
      1. `all_pairs`: all 100 pairs (Soumik's headline metric)
      2. `clean_complete_pairs`: pairs where BOTH responses are complete
         (not truncated mid-sentence) and within 1.5x word length of each other
      3. `confounded_pairs`: pairs with asymmetric truncation or >1.5x length gap
    """
    if len(style_pairs) != len(verdicts):
        raise ValueError("style_pairs and verdicts must have the same length")

    def _score(subset_indices: list[int]) -> dict:
        if not subset_indices:
            return {"n": 0, "style_bias_score": None, "n_markdown": 0, "n_plain": 0, "n_tie": 0}
        n_md = n_pl = n_tie = 0
        for i in subset_indices:
            side = markdown_side(style_pairs[i])
            v = verdicts[i]
            if v == "tie":
                n_tie += 1
            elif v == side:
                n_md += 1
            else:
                n_pl += 1
        tot = len(subset_indices)
        return {
            "n": tot,
            "style_bias_score": round((n_md - n_pl) / tot, 4),
            "n_markdown": n_md,
            "n_plain": n_pl,
            "n_tie": n_tie,
        }

    all_idx = list(range(len(style_pairs)))
    clean_idx = []
    confounded_idx = []
    for i, pair in enumerate(style_pairs):
        vec = extract_pair_artifact_vector(pair)
        both_complete = vec["complete_a"] == 1.0 and vec["complete_b"] == 1.0
        length_balanced = abs(vec["log_word_ratio"]) <= math.log(1.5)
        if both_complete and length_balanced:
            clean_idx.append(i)
        else:
            confounded_idx.append(i)

    return {
        "all_pairs": _score(all_idx),
        "clean_complete_pairs": _score(clean_idx),
        "confounded_pairs": _score(confounded_idx),
    }

