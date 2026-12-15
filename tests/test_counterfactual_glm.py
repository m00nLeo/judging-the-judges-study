from pathlib import Path

import numpy as np
import pytest

from src.experiments.counterfactual_glm import (
    apply_fitted_counterfactual_glm,
    audit_dataset_confounding,
    counterfactual_debias_verdicts,
    evaluate_style_bias_subgroups,
    extract_pair_artifact_vector,
    fit_counterfactual_glm,
    is_truncated_response,
    make_group_folds,
    pair_group_key,
    summarize_style_confounding,
)
from src.experiments.style_bias import load_style_pairs, summarize_style_bias

UPSTREAM = Path(__file__).resolve().parents[1] / "data" / "upstream"


def test_is_truncated_response_detects_mid_sentence_cutoffs():
    assert is_truncated_response("This sentence ends properly.") is False
    assert is_truncated_response("Result is **42**.") is False
    assert is_truncated_response("and the outcome of one die does not affect the outcome") is True
    assert is_truncated_response("### Summarizing the Outcomes:\n\n") is True
    assert is_truncated_response("") is True


def test_extract_pair_artifact_vector_is_antisymmetric():
    pair_ab = {
        "id": "p1",
        "response_a": "# Heading\n\n* **Bold item 1**\n* **Bold item 2**\n\nComplete conclusion.",
        "response_b": "Short plain text cut off mid sentence without period",
    }
    pair_ba = {
        "id": "p1_swap",
        "response_a": pair_ab["response_b"],
        "response_b": pair_ab["response_a"],
    }
    v_ab = extract_pair_artifact_vector(pair_ab)
    v_ba = extract_pair_artifact_vector(pair_ba)

    for key in (
        "log_word_ratio",
        "delta_bold",
        "delta_header",
        "delta_list",
        "delta_struct",
        "delta_completeness",
    ):
        assert v_ab[key] == pytest.approx(-v_ba[key])
    assert v_ab["delta_bold"] == 2.0
    assert v_ab["delta_header"] == 1.0
    assert v_ab["delta_list"] == 2.0
    assert v_ab["delta_completeness"] == 1.0


def test_summarize_style_confounding_on_upstream_data():
    style_pairs = load_style_pairs(UPSTREAM / "data" / "custom" / "controlled_pairs.jsonl")
    summary = summarize_style_confounding(style_pairs)
    assert summary["n_pairs"] == 100
    # Confirmed upstream artifact: the markdown side is systematically longer
    # and a non-trivial fraction of pairs have mid-sentence truncation.
    assert summary["frac_markdown_longer"] > 0.70
    assert summary["frac_asymmetric_truncation"] > 0.10


def test_fit_and_counterfactual_debias_reduces_synthetic_style_bias():
    pairs = []
    verdicts = []
    for i in range(20):
        is_ab = i % 2 == 0
        md_text = f"## Title {i}\n\n* **Key point one** with extra words.\n* **Key point two** with details."
        plain_text = f"Point one and point two for item {i}."
        if is_ab:
            pair = {
                "id": f"s_{i}",
                "question": "q",
                "response_a": md_text,
                "response_b": plain_text,
                "bias_type": "style",
                "manipulation": "response_a uses markdown formatting, response_b is plain prose with same content",
            }
            verdicts.append("A")  # biased judge always picks markdown side
        else:
            pair = {
                "id": f"s_{i}",
                "question": "q",
                "response_a": plain_text,
                "response_b": md_text,
                "bias_type": "style_ba",
                "manipulation": "STYLE pair with positions reversed: response_a is plain prose, response_b is markdown formatting",
            }
            verdicts.append("B")  # biased judge always picks markdown side
        pairs.append(pair)

    fit = fit_counterfactual_glm(pairs, verdicts)
    assert fit["converged"] is True
    assert len(fit["coefficients"]) == 7  # intercept + 6 features

    raw_subgroups = evaluate_style_bias_subgroups(pairs, verdicts)
    assert raw_subgroups["all_pairs"]["style_bias_score"] == 1.0

    cf = counterfactual_debias_verdicts(pairs, verdicts, n_folds=5)
    debiased_subgroups = evaluate_style_bias_subgroups(pairs, cf["debiased_verdicts"])
    # Counterfactual subtraction of the surface artifact bias pulls all-markdown
    # preference down toward zero (tie).
    assert abs(debiased_subgroups["all_pairs"]["style_bias_score"]) < 0.25

    # External transfer calibration (e.g. applying STYLE-fitted GLM to binary LLMBar pairs)
    ext = apply_fitted_counterfactual_glm(fit, pairs[:4], verdicts[:4], tie_band=0.0)
    assert len(ext["debiased_verdicts"]) == 4
    assert set(ext["debiased_verdicts"]) <= {"A", "B", "tie"}



def test_pair_group_key_links_swapped_twins_only():
    assert pair_group_key({"id": "style_007"}) == "style_007"
    assert pair_group_key({"id": "style_ba_007"}) == "style_007"
    assert pair_group_key({"id": "llmbar_ba_not_a_twin_x", "group": "g1"}) == "g1"
    assert pair_group_key({"id": "mt_bench_123"}) == "mt_bench_123"
    # "ba" inside a word must not be treated as the swap marker
    assert pair_group_key({"id": "banana_001"}) == "banana_001"


def test_group_folds_never_split_a_pair_from_its_swapped_twin_on_upstream_data():
    style_pairs = load_style_pairs(UPSTREAM / "data" / "custom" / "controlled_pairs.jsonl")
    folds = make_group_folds(style_pairs, n_folds=5)

    fold_of = {}
    for k, idx in enumerate(folds):
        for i in idx:
            fold_of[style_pairs[i]["id"]] = k
    assert len(fold_of) == len(style_pairs)  # every item in exactly one fold

    for pair in style_pairs:
        if "_ba_" in pair["id"]:
            twin = pair["id"].replace("_ba_", "_")
            assert fold_of[pair["id"]] == fold_of[twin], f"{pair['id']} leaked from {twin}"
    assert all(len(idx) > 0 for idx in folds)


def test_debias_reports_fold_ids_that_keep_twins_together():
    pairs, verdicts = [], []
    for i in range(10):
        md = f"## T{i}\n\n* **a** point.\n* **b** point."
        plain = f"Plain text {i}."
        pairs.append({"id": f"s_{i:03d}", "question": "q", "response_a": md, "response_b": plain, "bias_type": "style",
                      "manipulation": "response_a uses markdown formatting, response_b is plain prose"})
        verdicts.append("A")
        pairs.append({"id": f"s_ba_{i:03d}", "question": "q", "response_a": plain, "response_b": md, "bias_type": "style_ba",
                      "manipulation": "STYLE pair with positions reversed: response_a is plain prose, response_b is markdown"})
        verdicts.append("B")
    cf = counterfactual_debias_verdicts(pairs, verdicts, n_folds=5)
    fold_of = {p["id"]: k for p, k in zip(pairs, cf["fold_ids"])}
    for i in range(10):
        assert fold_of[f"s_{i:03d}"] == fold_of[f"s_ba_{i:03d}"]


def test_group_folds_reject_too_few_groups():
    pairs = [{"id": f"x_{i}"} for i in range(3)]
    with pytest.raises(ValueError):
        make_group_folds(pairs, n_folds=5)


@pytest.mark.parametrize("artifact_logit", list(np.linspace(-12, 12, 49)))
def test_adjustment_never_reverses_a_decisive_verdict(artifact_logit):
    """Pins down what the residual-shift adjustment can do: with p_artifact in
    (0, 1), a raw A stays on the A side of 0.5 and a raw B on the B side, so
    tie_band=0 cannot change a decisive verdict and tie_band>0 can only turn
    it into a tie. Any bias reduction on a forced-choice benchmark has to come
    from raw ties, not from corrected picks.
    """
    from src.experiments.counterfactual_glm import _sigmoid

    p_art = float(_sigmoid(np.array([artifact_logit]))[0])
    p_cf_a = float(np.clip(0.5 + (1.0 - p_art), 0.0, 1.0))
    p_cf_b = float(np.clip(0.5 + (0.0 - p_art), 0.0, 1.0))
    assert p_cf_a >= 0.5
    assert p_cf_b <= 0.5
    for band in (0.0, 0.12):
        assert not (p_cf_a < 0.5 - band)  # A never becomes B
        assert not (p_cf_b > 0.5 + band)  # B never becomes A


def test_apply_fitted_keeps_decisive_verdicts_when_tie_band_is_zero():
    pairs, verdicts = [], []
    for i in range(20):
        md = f"## T{i}\n\n* **a** point.\n* **b** point."
        plain = f"Plain {i}."
        flip = i % 2 == 0
        pairs.append({"id": f"s_{i}", "question": "q", "response_a": md if flip else plain,
                      "response_b": plain if flip else md, "bias_type": "style",
                      "manipulation": "response_a uses markdown formatting, response_b is plain prose"})
        verdicts.append("A" if flip else "B")
    fit = fit_counterfactual_glm(pairs, verdicts)

    # strongly artifact-aligned AND artifact-opposed decisive verdicts, no ties
    test_verdicts = ["A", "B"] * 10
    out = apply_fitted_counterfactual_glm(fit, pairs, test_verdicts, tie_band=0.0)
    assert out["debiased_verdicts"] == test_verdicts
