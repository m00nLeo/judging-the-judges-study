import pytest
from pathlib import Path

from src.stats_checks import (
    check_mde_claim,
    ci_overlap,
    two_proportion_ztest,
    wald_ci_half_width,
)

UPSTREAM = Path(__file__).resolve().parents[1] / "data" / "upstream"
TABLE1 = UPSTREAM / "analysis" / "figures" / "table1_main_results.csv"
TABLE_LLMBAR = UPSTREAM / "analysis" / "figures" / "table_llmbar_with_ci.csv"


def test_wald_half_width_matches_paper_claim_of_4_to_5_points():
    # Master plan W2: "N=400 chi phat hien duoc muc chenh khoang 4-5 diem"
    hw = wald_ci_half_width(n=400, p=0.6)
    assert 0.04 <= hw <= 0.05


def test_mde_claim_reconciles_with_published_table1_cis():
    report = check_mde_claim(TABLE1, n=400, tolerance=0.015)
    assert len(report) == 25
    mismatches = report[~report["within_tolerance"]]
    assert mismatches.empty, (
        "theoretical N=400 Wald half-width diverges from the published "
        f"bootstrap CI by more than tolerance:\n{mismatches.to_string()}"
    )


def test_w7_flash_s8_vs_claude_s8_cis_overlap():
    # W7: the master plan's own claim that these two CIs overlap a lot.
    import pandas as pd

    df = pd.read_csv(TABLE1).set_index("Model")
    result = ci_overlap(
        df.loc["Gemini 2.5 Flash", "Combined Budget"],
        df.loc["Claude Sonnet 4", "Combined Budget"],
    )
    assert result["overlaps"] is True
    assert result["overlap_amount"] > 0.05


def test_w7_unpaired_proportion_test_finds_no_significant_difference():
    # Weaker substitute for the paired McNemar the master plan specifies;
    # see BLOCKED_ANALYSES in src/stats_checks.py for why.
    result = two_proportion_ztest(n1=400, p1=0.710, n2=400, p2=0.695)
    assert result["significant_at_0.05"] is False


def test_llmbar_s8_regression_is_real_for_most_models():
    # Sanity check unrelated to W7: S8 should sit below Baseline on LLMBar
    # for the models the master plan says regress (Pro, GPT-4o, Llama).
    import pandas as pd

    from src.stats_checks import parse_ci_cell

    df = pd.read_csv(TABLE_LLMBAR).set_index("Model")
    for model in ["Gemini 2.5 Pro", "GPT-4o", "Llama 3.3-70B"]:
        base_point, _, _ = parse_ci_cell(df.loc[model, "Baseline"])
        s8_point, _, _ = parse_ci_cell(df.loc[model, "Combined Budget"])
        assert s8_point < base_point, f"{model}: expected S8 < Baseline on LLMBar"


def test_llmbar_s8_significance_flags_only_the_clear_drops():
    import pandas as pd

    from src.stats_checks import llmbar_s8_significance

    rows = []
    for model, b0, s8 in (("m_big_drop", 0.70, 0.55), ("m_small_drop", 0.80, 0.78)):
        for strategy, rate in (("B0_naive", b0), ("S8_combined_budget", s8)):
            rows.append(
                {"model": model, "strategy": strategy, "benchmark": "llmbar", "n_instances": 200, "agreement_rate": rate}
            )
    # an MT-Bench row must be ignored
    rows.append({"model": "m_big_drop", "strategy": "B0_naive", "benchmark": "mt_bench", "n_instances": 400, "agreement_rate": 0.5})
    out = llmbar_s8_significance(pd.DataFrame(rows)).set_index("model_slug")
    assert out.loc["m_big_drop", "significant_at_0.05"]
    assert not out.loc["m_small_drop", "significant_at_0.05"]
    assert out.loc["m_big_drop", "delta_s8_minus_b0"] == pytest.approx(-0.15)


def test_holm_adjust_matches_hand_computation_and_keeps_input_order():
    from src.stats_checks import holm_adjust

    # sorted: 0.01*3=0.03, 0.03*2=0.06, 0.04*1=0.04 -> running max 0.06
    assert holm_adjust([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert holm_adjust([0.5]) == [0.5]
    assert holm_adjust([0.4, 0.9]) == pytest.approx([0.8, 0.9])  # capped at 1.0 elsewhere
    assert max(holm_adjust([0.6, 0.7, 0.8])) <= 1.0


def test_cluster_bootstrap_is_wider_than_item_bootstrap_when_items_come_in_twins():
    import numpy as np

    from src.stats_checks import cluster_bootstrap_ci

    rng = np.random.default_rng(0)
    base = rng.choice([-1.0, 0.0, 1.0], size=50)
    values = list(base) + list(base)  # each item duplicated, like STYLE + STYLE_BA
    groups = list(range(50)) + list(range(50))

    lo_c, hi_c = cluster_bootstrap_ci(values, groups, n_boot=4000, seed=1)
    # naive item-level bootstrap on the 100 duplicated values (each item its own group)
    lo_n, hi_n = cluster_bootstrap_ci(values, list(range(100)), n_boot=4000, seed=1)
    assert (hi_c - lo_c) > (hi_n - lo_n)
    assert lo_c <= float(np.mean(values)) <= hi_c

    with pytest.raises(ValueError):
        cluster_bootstrap_ci([1.0, 2.0], ["a"])
