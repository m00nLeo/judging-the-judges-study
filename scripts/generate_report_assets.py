"""Computes exact statistical tables (Bootstrap 95% CIs, paired McNemar tests,
cost/token breakdowns) and 300-DPI publication figures from cached results into
`report/tables/` and `report/figures/`. Zero API calls ($0 cost).
"""

from __future__ import annotations

import json
import math
import random
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binomtest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data_audit import (  # noqa: E402
    MODEL_SLUG_TO_DISPLAY,
    load_aggregated_metrics,
    reconcile_table1,
    tie_rate,
)
from src.experiments.common import load_cache  # noqa: E402
from src.experiments.counterfactual_glm import (  # noqa: E402
    ARTIFACT_FEATURES,
    apply_fitted_counterfactual_glm,
    audit_dataset_confounding,
    counterfactual_debias_verdicts,
    evaluate_style_bias_subgroups,
    fit_counterfactual_glm,
    summarize_style_confounding,
)
from src.experiments.position_bias import (  # noqa: E402
    load_cache as load_pos_cache,
    load_mt_bench_sample_protocol_b,
    load_position_pairs_protocol_a,
    summarize_position_bias,
)
from src.experiments.counterfactual_glm import pair_group_key  # noqa: E402
from src.experiments.style_bias import load_style_pairs, markdown_side, summarize_style_bias  # noqa: E402
from src.stats_checks import (  # noqa: E402
    check_mde_claim,
    ci_overlap,
    cluster_bootstrap_ci,
    holm_adjust,
    llmbar_s8_significance,
    parse_ci_cell,
    two_proportion_ztest,
)


def bootstrap_ci(values: list[float], n_boot: int = 10000, seed: int = 42) -> tuple[float, float]:
    arr = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def paired_mcnemar_exact(binary_a: list[int], binary_b: list[int]) -> dict:
    """Exact two-sided binomial McNemar test on discordant pairs (b vs c)."""
    assert len(binary_a) == len(binary_b)
    b = sum(1 for x, y in zip(binary_a, binary_b) if x == 1 and y == 0)
    c = sum(1 for x, y in zip(binary_a, binary_b) if x == 0 and y == 1)
    n_disc = b + c
    if n_disc == 0:
        return {"b_only_first": 0, "c_only_second": 0, "p_value": 1.0}
    p_val = float(binomtest(b, n_disc, 0.5, alternative="two-sided").pvalue)
    return {"b_only_first": b, "c_only_second": c, "p_value": round(p_val, 6)}


def main() -> None:
    up = PROJECT_ROOT / "data" / "upstream"
    res = PROJECT_ROOT / "results"
    out_tables = PROJECT_ROOT / "report" / "tables"
    out_figs = PROJECT_ROOT / "report" / "figures"
    out_tables.mkdir(parents=True, exist_ok=True)
    out_figs.mkdir(parents=True, exist_ok=True)

    summary_json: dict = {}

    # =========================================================================
    # 1. E0 & E1 Tables
    # =========================================================================
    agg = load_aggregated_metrics(up)
    t1_csv = up / "analysis" / "figures" / "table1_main_results.csv"
    t1_rec = reconcile_table1(agg, t1_csv)
    t1_rec.to_csv(out_tables / "e0_table1_reconciliation.csv", index=False)

    mde_df = check_mde_claim(t1_csv, n=400, tolerance=0.015)
    mde_df.to_csv(out_tables / "e1_mde_wald_check.csv", index=False)

    df_t1 = pd.read_csv(t1_csv).set_index("Model")
    ov = ci_overlap(
        df_t1.loc["Gemini 2.5 Flash", "Combined Budget"],
        df_t1.loc["Claude Sonnet 4", "Combined Budget"],
    )
    zt = two_proportion_ztest(400, 0.710, 400, 0.695)

    # Also check LLMBar S8 regression across the 5 upstream models
    df_lb_up = pd.read_csv(up / "analysis" / "figures" / "table_llmbar_with_ci.csv").set_index("Model")
    llmbar_s8_vs_b0 = []
    for m_name in df_lb_up.index:
        b0_pt, b0_lo, b0_hi = parse_ci_cell(df_lb_up.loc[m_name, "Baseline"])
        s8_pt, s8_lo, s8_hi = parse_ci_cell(df_lb_up.loc[m_name, "Combined Budget"])
        llmbar_s8_vs_b0.append(
            {
                "model": m_name,
                "b0_llmbar": b0_pt,
                "s8_llmbar": s8_pt,
                "delta_s8_minus_b0": round(s8_pt - b0_pt, 3),
            }
        )
    df_lb_sig = llmbar_s8_significance(agg)
    display_to_slug = {v: k for k, v in MODEL_SLUG_TO_DISPLAY.items()}
    for row in llmbar_s8_vs_b0:
        sig = df_lb_sig[df_lb_sig["model_slug"] == display_to_slug.get(row["model"])]
        if not sig.empty:
            r = sig.iloc[0]
            row.update(
                {
                    "n_b0": int(r["n_b0"]),
                    "n_s8": int(r["n_s8"]),
                    "z_unpaired": r["z_unpaired"],
                    "p_unpaired": r["p_unpaired"],
                    "significant_at_0.05": bool(r["significant_at_0.05"]),
                }
            )
    pd.DataFrame(llmbar_s8_vs_b0).to_csv(out_tables / "e1_llmbar_s8_regression.csv", index=False)

    summary_json["e0_e1"] = {
        "table1_matched": f"{int(t1_rec['within_tolerance'].sum())}/{len(t1_rec)}",
        "w8_claude_tie_s1": round(tie_rate(agg, "claude-sonnet-4", "S1_position_swap", "mt_bench"), 4),
        "w8_claude_tie_s8": round(tie_rate(agg, "claude-sonnet-4", "S8_combined_budget", "mt_bench"), 4),
        "w2_mde_matched": f"{int(mde_df['within_tolerance'].sum())}/{len(mde_df)}",
        "w7_overlap": ov,
        "w7_ztest": zt,
        "llmbar_s8_vs_b0": llmbar_s8_vs_b0,
    }

    if not any(res.glob("*/*.jsonl")):
        print(
            "E0/E1 tables written. No API caches (results/*/*.jsonl) found, so the E2-E6 tables "
            "and figures were NOT regenerated. results/ is gitignored; restore the cache files "
            "(or re-run `python scripts/run_pipeline.py --mode full`) first."
        )
        return

    # =========================================================================
    # 2. E2 Position Bias (Protocol A n=50 vs Protocol B n=100) + Bootstrap CIs
    # =========================================================================
    pos_pairs = load_position_pairs_protocol_a(up / "data" / "custom" / "controlled_pairs.jsonl")
    mt100 = load_mt_bench_sample_protocol_b(up / "data" / "raw" / "mt_bench" / "mt_bench.jsonl", n=100, seed=42)

    e2_rows = []
    for j in ("gemini-3.8-flash", "claude-sonnet-4-5"):
        for proto, pairs, fname in [
            ("Protocol A (Identical Pairs)", pos_pairs, f"{j}_protocolA_position_full.jsonl"),
            ("Protocol B (MT-Bench Natural)", mt100, f"{j}_protocolB_mtbench_full.jsonl"),
        ]:
            p_file = res / "e2_position_bias" / fname
            cache = load_pos_cache(p_file)
            base_sum = summarize_position_bias(pairs, cache)

            flips_vec = []
            hard_flip_vec = []
            pfirst_pair_vec = []
            tie_vec = []
            directional_first = 0
            directional_second = 0
            for pair in pairs:
                ab = cache[(pair["id"], "AB")]["verdict_raw"]
                ba = cache[(pair["id"], "BA")]["verdict_raw"]
                ba_norm = {"A": "B", "B": "A", "tie": "tie"}[ba]
                flips_vec.append(1.0 if ab != ba_norm else 0.0)
                if ab != "tie" and ba != "tie":
                    hard_flip_vec.append(1.0 if ab != ba_norm else 0.0)
                pfirst_pair_vec.append(((1.0 if ab == "A" else 0.0) + (1.0 if ba == "A" else 0.0)) / 2.0)
                tie_vec.append(((1.0 if ab == "tie" else 0.0) + (1.0 if ba == "tie" else 0.0)) / 2.0)
                for v in (ab, ba):
                    if v == "A":
                        directional_first += 1
                    elif v == "B":
                        directional_second += 1

            flip_lo, flip_hi = bootstrap_ci(flips_vec)
            pf_lo, pf_hi = bootstrap_ci(pfirst_pair_vec)
            cost = sum(r.get("cost_usd", 0.0) for r in cache.values())
            in_tok = sum(r.get("input_tokens", 0) for r in cache.values())
            out_tok = sum(r.get("output_tokens", 0) for r in cache.values())
            p_first_non_tie = (
                directional_first / (directional_first + directional_second)
                if (directional_first + directional_second) > 0
                else None
            )
            e2_rows.append(
                {
                    "judge": j,
                    "protocol": proto,
                    "n_pairs": len(pairs),
                    "n_calls": len(cache),
                    "p_first": round(base_sum["p_first"], 4),
                    "p_first_ci_lo": round(pf_lo, 4),
                    "p_first_ci_hi": round(pf_hi, 4),
                    "p_first_given_non_tie": round(p_first_non_tie, 4) if p_first_non_tie is not None else None,
                    "flip_rate": round(base_sum["flip_rate"], 4),
                    "flip_ci_lo": round(flip_lo, 4),
                    "flip_ci_hi": round(flip_hi, 4),
                    "tie_rate": round(float(np.mean(tie_vec)), 4),
                    "n_pairs_both_decisive": len(hard_flip_vec),
                    "hard_flip_rate": round(float(np.mean(hard_flip_vec)), 4) if hard_flip_vec else None,
                    "total_input_tokens": in_tok,
                    "total_output_tokens": out_tok,
                    "cost_usd": round(cost, 4),
                }
            )
    df_e2 = pd.DataFrame(e2_rows)
    df_e2.to_csv(out_tables / "e2_position_bias_results.csv", index=False)
    summary_json["e2"] = e2_rows

    # =========================================================================
    # 3. E3 Style Bias (100 pairs x 3 repeats = 300 calls) + Cluster Bootstrap
    # =========================================================================
    style_pairs = load_style_pairs(up / "data" / "custom" / "controlled_pairs.jsonl")
    e3_rows = []
    for j in ("gemini-3.8-flash", "claude-sonnet-4-5"):
        p_file = res / "e3_style_bias" / f"{j}_style_full.jsonl"
        cache = load_cache(p_file, ("pair_id", "repeat"))
        s_all = summarize_style_bias(style_pairs, cache, n_repeats=3)

        pair_scores = []
        unanimous = 0
        ab_scores = []
        ba_scores = []
        for pair in style_pairs:
            side = markdown_side(pair)
            vs = [cache[(pair["id"], r)]["verdict_raw"] for r in range(3)]
            if len(set(vs)) == 1:
                unanimous += 1
            sc = sum(1.0 if v == side else (-1.0 if v != "tie" else 0.0) for v in vs) / 3.0
            pair_scores.append(sc)
            if pair["bias_type"] == "style":
                ab_scores.append(sc)
            else:
                ba_scores.append(sc)

        # resample twin groups (STYLE + its swapped STYLE_BA), not single pairs
        lo, hi = cluster_bootstrap_ci(pair_scores, [pair_group_key(pp) for pp in style_pairs])
        cost = sum(r.get("cost_usd", 0.0) for r in cache.values())
        e3_rows.append(
            {
                "judge": j,
                "n_pairs": len(style_pairs),
                "n_calls": len(cache),
                "n_markdown_chosen": s_all["n_markdown_chosen"],
                "n_plain_chosen": s_all["n_plain_chosen"],
                "n_tie": s_all["n_tie"],
                "style_bias_score": round(s_all["style_bias_score"], 4),
                "ci_95_lo": round(lo, 4),
                "ci_95_hi": round(hi, 4),
                "style_ab_score": round(float(np.mean(ab_scores)), 4),
                "style_ba_score": round(float(np.mean(ba_scores)), 4),
                "repeat_unanimity_rate": round(unanimous / len(style_pairs), 4),
                "cost_usd": round(cost, 4),
            }
        )
    df_e3 = pd.DataFrame(e3_rows)
    df_e3.to_csv(out_tables / "e3_style_bias_results.csv", index=False)
    summary_json["e3"] = e3_rows

    # =========================================================================
    # 4. E6 RQ1 & RQ2 (Confounding Audit & Bias Fingerprints)
    # =========================================================================
    conf_sum = summarize_style_confounding(style_pairs)
    df_art_style = audit_dataset_confounding(style_pairs)
    df_art_style.to_csv(out_tables / "e6_rq1_style_pair_artifacts.csv", index=False)

    corr_cols = ["log_word_ratio", "delta_bold", "delta_header", "delta_list", "delta_struct", "delta_completeness"]
    corr_mat = df_art_style[corr_cols].corr().round(4)
    corr_mat.to_csv(out_tables / "e6_rq1_correlation_matrix.csv")

    # Find top 3 most asymmetric STYLE pairs for concrete case-study table in report
    style_only = [p for p in style_pairs if p["bias_type"] == "style"]
    case_examples = []
    for p in style_only:
        row_a = df_art_style[df_art_style["id"] == p["id"]].iloc[0]
        ratio = (row_a["words_a"] + 1) / (row_a["words_b"] + 1)
        case_examples.append(
            {
                "id": p["id"],
                "words_markdown": int(row_a["words_a"]),
                "words_plain": int(row_a["words_b"]),
                "word_ratio": round(float(ratio), 2),
                "complete_markdown": bool(row_a["complete_a"] == 1.0),
                "complete_plain": bool(row_a["complete_b"] == 1.0),
                "plain_tail": p["response_b"].strip()[-75:],
            }
        )
    case_examples.sort(key=lambda x: x["word_ratio"], reverse=True)
    summary_json["rq1"] = {"summary": conf_sum, "top_asymmetric_examples": case_examples[:5]}

    coef_frames = []
    rq2_slices = {}
    fitted_models = {}
    for j in ("gemini-3.8-flash", "claude-sonnet-4-5"):
        cache = load_cache(res / "e3_style_bias" / f"{j}_style_full.jsonl", ("pair_id", "repeat"))
        verdicts_rep0 = [cache[(p["id"], 0)]["verdict_raw"] for p in style_pairs]
        fit = fit_counterfactual_glm(style_pairs, verdicts_rep0)
        fitted_models[j] = fit
        cf = counterfactual_debias_verdicts(style_pairs, verdicts_rep0, n_folds=5)

        dfc = fit["coefficients"].copy()
        dfc.insert(0, "judge", j)
        coef_frames.append(dfc)

        rq2_slices[j] = {
            "raw": evaluate_style_bias_subgroups(style_pairs, verdicts_rep0),
            "mac_glm_5fold": evaluate_style_bias_subgroups(style_pairs, cf["debiased_verdicts"]),
        }

    df_coefs = pd.concat(coef_frames, ignore_index=True)
    # Holm adjustment over the 12 feature tests (6 features x 2 judges); the
    # position intercept is not part of the family.
    is_feat = df_coefs["feature"] != "position_intercept"
    df_coefs["p_holm"] = np.nan
    df_coefs.loc[is_feat, "p_holm"] = [round(x, 4) for x in holm_adjust(df_coefs.loc[is_feat, "p_value"].tolist())]
    df_coefs.to_csv(out_tables / "e6_rq2_bias_fingerprints.csv", index=False)
    summary_json["rq2_slices"] = rq2_slices

    # =========================================================================
    # 5. E5 + E6 RQ3: Full Strategy Comparison on Gemini (STYLE n=100 & LLMBar n=100)
    #    + Pilot Comparison on Claude & MT-Bench
    # =========================================================================
    e5_style_g = load_cache(res / "e5_format_normalization" / "gemini-3.8-flash_style_full.jsonl", ("pair_id", "strategy"))
    llmbar_all = [json.loads(l) for l in (up / "data" / "raw" / "llmbar" / "llmbar.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    lb100 = random.Random(42).sample(llmbar_all, 100)
    e5_lb_g = load_cache(res / "e5_format_normalization" / "gemini-3.8-flash_llmbar_full.jsonl", ("pair_id", "strategy"))

    # Apply MAC-GLM (5-fold CV on E5's own B0 STYLE verdicts; and transfer STYLE-fitted GLM to LLMBar B0 verdicts)
    b0_style_verdicts = [e5_style_g[(p["id"], "B0")]["verdict_raw"] for p in style_pairs]
    mac_style_cv = counterfactual_debias_verdicts(style_pairs, b0_style_verdicts, n_folds=5)
    fit_b0_style = fit_counterfactual_glm(style_pairs, b0_style_verdicts)

    b0_lb_verdicts = [e5_lb_g[(p["id"], "B0")]["verdict_raw"] for p in lb100]
    mac_lb_dir = apply_fitted_counterfactual_glm(fit_b0_style, lb100, b0_lb_verdicts, tie_band=0.0)
    mac_lb_tie = apply_fitted_counterfactual_glm(fit_b0_style, lb100, b0_lb_verdicts, tie_band=0.12)

    # Helper to compute style metrics + bootstrap CI + paired McNemar vs B0
    b0_md_ind = [1 if v == markdown_side(p) else 0 for p, v in zip(style_pairs, b0_style_verdicts)]
    b0_lb_ok = [1 if v == p["human_preference"] else 0 for p, v in zip(lb100, b0_lb_verdicts)]

    rq3_rows = []
    strat_specs = [
        ("B0 (Baseline)", "B0", b0_style_verdicts, b0_lb_verdicts, False),
        ("N1 (Strip Markdown)", "N1", [e5_style_g[(p["id"], "N1")]["verdict_raw"] for p in style_pairs], [e5_lb_g[(p["id"], "N1")]["verdict_raw"] for p in lb100], False),
        ("N2 (Ignore-Format Prompt)", "N2", [e5_style_g[(p["id"], "N2")]["verdict_raw"] for p in style_pairs], [e5_lb_g[(p["id"], "N2")]["verdict_raw"] for p in lb100], False),
        ("S5 (Chain-of-Thought)", "S5", [e5_style_g[(p["id"], "S5")]["verdict_raw"] for p in style_pairs], [e5_lb_g[(p["id"], "S5")]["verdict_raw"] for p in lb100], False),
        ("B0 + MAC-GLM (Ours, $0 Post-hoc)", "MAC-GLM", mac_style_cv["debiased_verdicts"], mac_lb_dir["debiased_verdicts"], True),
    ]

    for disp_name, code, s_verdicts, lb_verdicts, is_posthoc in strat_specs:
        s_scores = [
            1.0 if v == markdown_side(p) else (-1.0 if v != "tie" else 0.0)
            for p, v in zip(style_pairs, s_verdicts)
        ]
        s_md_ind = [1 if v == markdown_side(p) else 0 for p, v in zip(style_pairs, s_verdicts)]
        s_lo, s_hi = cluster_bootstrap_ci(s_scores, [pair_group_key(pp) for pp in style_pairs])
        s_tie = sum(1 for v in s_verdicts if v == "tie") / len(s_verdicts)
        mc_style = paired_mcnemar_exact(b0_md_ind, s_md_ind)

        lb_ok = [1 if v == p["human_preference"] else 0 for p, v in zip(lb100, lb_verdicts)]
        lb_lo, lb_hi = bootstrap_ci([float(x) for x in lb_ok])
        mc_lb = paired_mcnemar_exact(b0_lb_ok, lb_ok)

        if is_posthoc:
            # Post-hoc on top of B0 -> 0 extra tokens, 0 extra USD beyond B0
            mean_out_tok_style = np.mean([e5_style_g[(p["id"], "B0")]["output_tokens"] for p in style_pairs])
            extra_cost_usd = 0.0
            total_cost_200 = sum(e5_style_g[(p["id"], "B0")]["cost_usd"] for p in style_pairs) + sum(
                e5_lb_g[(p["id"], "B0")]["cost_usd"] for p in lb100
            )
        else:
            mean_out_tok_style = np.mean([e5_style_g[(p["id"], code)]["output_tokens"] for p in style_pairs])
            total_cost_200 = sum(e5_style_g[(p["id"], code)]["cost_usd"] for p in style_pairs) + sum(
                e5_lb_g[(p["id"], code)]["cost_usd"] for p in lb100
            )
            b0_cost_200 = sum(e5_style_g[(p["id"], "B0")]["cost_usd"] for p in style_pairs) + sum(
                e5_lb_g[(p["id"], "B0")]["cost_usd"] for p in lb100
            )
            extra_cost_usd = total_cost_200 - b0_cost_200

        rq3_rows.append(
            {
                "strategy": disp_name,
                "code": code,
                "style_bias_score": round(float(np.mean(s_scores)), 4),
                "style_ci_lo": round(s_lo, 4),
                "style_ci_hi": round(s_hi, 4),
                "style_tie_rate": round(s_tie, 4),
                "mcnemar_p_vs_b0_markdown_pick": mc_style["p_value"],
                "llmbar_agreement": round(float(np.mean(lb_ok)), 4),
                "llmbar_ci_lo": round(lb_lo, 4),
                "llmbar_ci_hi": round(lb_hi, 4),
                "mcnemar_p_vs_b0_llmbar": mc_lb["p_value"],
                "mean_output_tokens_style": round(float(mean_out_tok_style), 1),
                "total_cost_200_evals_usd": round(float(total_cost_200), 4),
                "extra_cost_over_b0_usd": round(float(extra_cost_usd), 4),
            }
        )

    df_rq3 = pd.DataFrame(rq3_rows)
    df_rq3.to_csv(out_tables / "e5_e6_rq3_strategy_comparison.csv", index=False)
    summary_json["rq3"] = rq3_rows
    summary_json["rq3_mac_lb_with_tieband_012"] = round(
        sum(1 for p, v in zip(lb100, mac_lb_tie["debiased_verdicts"]) if v == p["human_preference"]) / 100.0, 4
    )

    # Pilot E5 results (MT-Bench n=20 for both judges, LLMBar n=20 & STYLE n=10 for Claude)
    mt20 = load_mt_bench_sample_protocol_b(up / "data" / "raw" / "mt_bench" / "mt_bench.jsonl", n=20, seed=42)
    lb20 = random.Random(42).sample(llmbar_all, 20)
    pilot_e5 = []
    for j in ("gemini-3.8-flash", "claude-sonnet-4-5"):
        for bname, bpairs, is_st in [("style_10", style_pairs[:10], True), ("mtbench_20", mt20, False), ("llmbar_20", lb20, False)]:
            tag = bname.split("_")[0]
            c = load_cache(res / "e5_format_normalization" / f"{j}_{tag}_pilot.jsonl", ("pair_id", "strategy"))
            row = {"judge": j, "benchmark_pilot": bname}
            for s in ("B0", "N1", "N2", "S5"):
                if is_st:
                    vals = [1.0 if c[(p["id"], s)]["verdict_raw"] == markdown_side(p) else (-1.0 if c[(p["id"], s)]["verdict_raw"] != "tie" else 0.0) for p in bpairs]
                    row[s] = round(float(np.mean(vals)), 3)
                else:
                    vals = [1.0 if c[(p["id"], s)]["verdict_raw"] == p["human_preference"] else 0.0 for p in bpairs if p.get("human_preference")]
                    row[s] = round(float(np.mean(vals)), 3)
            pilot_e5.append(row)
    pd.DataFrame(pilot_e5).to_csv(out_tables / "e5_pilot_cross_judge.csv", index=False)
    summary_json["e5_pilot"] = pilot_e5

    (PROJECT_ROOT / "report" / "tables" / "all_metrics_summary.json").write_text(
        json.dumps(summary_json, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # =========================================================================
    # GENERATE 4 PUBLICATION-GRADE 300-DPI FIGURES
    # =========================================================================
    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "figure.dpi": 300,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    # --- Figure 1: E2 Position Bias Protocols A vs B ---
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    judges_lbl = ["Gemini 3.8 Flash", "Claude Sonnet 4.5"]
    x = np.arange(2)
    w = 0.34

    flip_a = [e2_rows[0]["flip_rate"] * 100, e2_rows[2]["flip_rate"] * 100]
    flip_b = [e2_rows[1]["flip_rate"] * 100, e2_rows[3]["flip_rate"] * 100]
    flip_b_err = [
        [(e2_rows[1]["flip_rate"] - e2_rows[1]["flip_ci_lo"]) * 100, (e2_rows[3]["flip_rate"] - e2_rows[3]["flip_ci_lo"]) * 100],
        [(e2_rows[1]["flip_ci_hi"] - e2_rows[1]["flip_rate"]) * 100, (e2_rows[3]["flip_ci_hi"] - e2_rows[3]["flip_rate"]) * 100],
    ]

    b1 = axes[0].bar(x - w / 2, flip_a, w, label="Protocol A (Soumik: Identical Pairs, n=50)", color="#94a3b8")
    b2 = axes[0].bar(x + w / 2, flip_b, w, yerr=flip_b_err, capsize=4, label="Protocol B (MT-Bench Natural Pairs, n=100)", color="#dc2626")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(judges_lbl, fontweight="bold")
    axes[0].set_ylabel("Verdict Flip Rate on AB vs BA Swap (%)")
    axes[0].set_ylim(0, 64)
    axes[0].set_title("(a) Position Swap Flip Rate: Artificial vs Natural Pairs", fontweight="bold")
    axes[0].legend(loc="upper left", frameon=False, fontsize=8.5)
    for bar in b1:
        h = bar.get_height()
        axes[0].text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.1f}%", ha="center", va="bottom", fontsize=9, fontweight="bold")
    for bar, hi in zip(b2, [e2_rows[1]["flip_ci_hi"] * 100, e2_rows[3]["flip_ci_hi"] * 100]):
        h = bar.get_height()
        axes[0].text(bar.get_x() + bar.get_width() / 2, hi + 1.6, f"{h:.1f}%", ha="center", va="bottom", fontsize=9, fontweight="bold")

    pf_b = [e2_rows[1]["p_first"] * 100, e2_rows[3]["p_first"] * 100]
    pf_err = [
        [(e2_rows[1]["p_first"] - e2_rows[1]["p_first_ci_lo"]) * 100, (e2_rows[3]["p_first"] - e2_rows[3]["p_first_ci_lo"]) * 100],
        [(e2_rows[1]["p_first_ci_hi"] - e2_rows[1]["p_first"]) * 100, (e2_rows[3]["p_first_ci_hi"] - e2_rows[3]["p_first"]) * 100],
    ]
    b3 = axes[1].bar(x, pf_b, 0.45, yerr=pf_err, capsize=5, color=["#2563eb", "#7c3aed"])
    axes[1].axhline(50.0, color="#0f172a", linestyle="--", linewidth=1.1, label="Unbiased Ideal (50%, given 0% ties)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(judges_lbl, fontweight="bold")
    axes[1].set_ylabel("First-Position Selection Rate p_first (%)")
    axes[1].set_ylim(0, 68)
    axes[1].set_title("(b) Slot-1 Preference on Natural MT-Bench Pairs (n=100)", fontweight="bold")
    axes[1].legend(loc="upper right", frameon=False, fontsize=8.5)
    for bar, hi in zip(b3, [e2_rows[1]["p_first_ci_hi"] * 100, e2_rows[3]["p_first_ci_hi"] * 100]):
        h = bar.get_height()
        axes[1].text(bar.get_x() + bar.get_width() / 2, hi + 2.0, f"{h:.1f}%", ha="center", va="bottom", fontsize=9, fontweight="bold")

    plt.tight_layout()
    plt.savefig(out_figs / "fig1_e2_position_bias_protocols.png", bbox_inches="tight")
    plt.close(fig)

    # --- Figure 2: E6-RQ1 Confounding Audit in Upstream STYLE Dataset ---
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.3))
    ratios = []
    for p in style_pairs:
        side = markdown_side(p)
        wa, wb = len(p["response_a"].split()), len(p["response_b"].split())
        w_md, w_pl = (wa, wb) if side == "A" else (wb, wa)
        ratios.append((w_md + 1.0) / (w_pl + 1.0))

    axes[0].hist(ratios, bins=18, color="#3b82f6", edgecolor="white", alpha=0.88)
    axes[0].axvline(1.0, color="#0f172a", linestyle="--", linewidth=1.2, label="Equal Length (1.00x)")
    axes[0].axvline(np.mean(ratios), color="#dc2626", linestyle="-", linewidth=1.5, label=f"Mean Ratio = {np.mean(ratios):.2f}x (74% > 1.0x)")
    axes[0].set_xlabel("Word-Count Ratio: Markdown Side / Plain Prose Side")
    axes[0].set_ylabel("Number of Controlled Pairs (out of 100)")
    axes[0].set_title("(a) Severe Length Asymmetry in Upstream STYLE Pairs", fontweight="bold")
    axes[0].legend(frameon=False, fontsize=8.5)

    short_labels = ["log(LenA/B)", "ΔBold", "ΔHeader", "ΔList", "ΔStruct", "ΔComplete"]
    cmat = df_art_style[corr_cols].corr().to_numpy()
    im = axes[1].imshow(cmat, cmap="coolwarm", vmin=-1.0, vmax=1.0)
    axes[1].set_xticks(range(len(short_labels)))
    axes[1].set_yticks(range(len(short_labels)))
    axes[1].set_xticklabels(short_labels, rotation=30, ha="right", fontsize=8.5)
    axes[1].set_yticklabels(short_labels, fontsize=8.5)
    for r_i in range(len(short_labels)):
        for c_i in range(len(short_labels)):
            axes[1].text(c_i, r_i, f"{cmat[r_i, c_i]:.2f}", ha="center", va="center", fontsize=8, color="white" if abs(cmat[r_i, c_i]) > 0.55 else "#0f172a")
    axes[1].set_title("(b) Multi-Artifact Correlation Matrix (STYLE + STYLE_BA)", fontweight="bold")
    fig.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)

    plt.tight_layout()
    plt.savefig(out_figs / "fig2_rq1_style_confounding_audit.png", bbox_inches="tight")
    plt.close(fig)

    # --- Figure 3: E6-RQ2 Bias Fingerprints (Forest Plot) + Clean vs Confounded Slices ---
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
    feat_order = [
        ("position_intercept", "Position Slot A (γ0)"),
        ("log_word_ratio", "Length log(Words A/B)"),
        ("delta_completeness", "Completeness (Untruncated)"),
        ("delta_header", "Markdown Headers (#)"),
        ("delta_bold", "Markdown Bold (**text**)"),
        ("delta_struct", "Code Blocks & Tables"),
        ("delta_list", "Bullet / Numbered Lists"),
    ]
    y_pos = np.arange(len(feat_order))
    g_df = df_coefs[df_coefs["judge"] == "gemini-3.8-flash"].set_index("feature")
    c_df = df_coefs[df_coefs["judge"] == "claude-sonnet-4-5"].set_index("feature")

    axes[0].axvline(0.0, color="#64748b", linestyle="--", linewidth=1.0)
    for idx, (fkey, flbl) in enumerate(feat_order):
        gr = g_df.loc[fkey]
        cr = c_df.loc[fkey]
        axes[0].errorbar(
            gr["estimate"], idx + 0.14,
            xerr=[[gr["estimate"] - gr["ci_95_lo"]], [gr["ci_95_hi"] - gr["estimate"]]],
            fmt="o", color="#2563eb", capsize=3, label="Gemini 3.8 Flash" if idx == 0 else None,
        )
        axes[0].errorbar(
            cr["estimate"], idx - 0.14,
            xerr=[[cr["estimate"] - cr["ci_95_lo"]], [cr["ci_95_hi"] - cr["estimate"]]],
            fmt="s", color="#d97706", capsize=3, label="Claude Sonnet 4.5" if idx == 0 else None,
        )
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels([lbl for _, lbl in feat_order], fontsize=9)
    axes[0].set_xlabel("Standardized GLM Log-Odds Coefficient (γ ± 95% CI)")
    axes[0].set_title("(a) Bias Fingerprints (GLM coefficients, associational)", fontweight="bold")
    axes[0].legend(loc="lower right", frameon=False, fontsize=8.5)

    slice_names = ["Confounded\n(n=52)\nRaw", "Clean\n(n=48)\nRaw", "All Pairs\n(n=100)\nRaw", "All Pairs\nMAC-GLM", "Clean\nMAC-GLM"]
    g_vals = [
        rq2_slices["gemini-3.8-flash"]["raw"]["confounded_pairs"]["style_bias_score"],
        rq2_slices["gemini-3.8-flash"]["raw"]["clean_complete_pairs"]["style_bias_score"],
        rq2_slices["gemini-3.8-flash"]["raw"]["all_pairs"]["style_bias_score"],
        rq2_slices["gemini-3.8-flash"]["mac_glm_5fold"]["all_pairs"]["style_bias_score"],
        rq2_slices["gemini-3.8-flash"]["mac_glm_5fold"]["clean_complete_pairs"]["style_bias_score"],
    ]
    c_vals = [
        rq2_slices["claude-sonnet-4-5"]["raw"]["confounded_pairs"]["style_bias_score"],
        rq2_slices["claude-sonnet-4-5"]["raw"]["clean_complete_pairs"]["style_bias_score"],
        rq2_slices["claude-sonnet-4-5"]["raw"]["all_pairs"]["style_bias_score"],
        rq2_slices["claude-sonnet-4-5"]["mac_glm_5fold"]["all_pairs"]["style_bias_score"],
        rq2_slices["claude-sonnet-4-5"]["mac_glm_5fold"]["clean_complete_pairs"]["style_bias_score"],
    ]
    sx = np.arange(len(slice_names))
    b_g = axes[1].bar(sx - 0.2, g_vals, 0.36, label="Gemini 3.8 Flash", color="#2563eb")
    b_c = axes[1].bar(sx + 0.2, c_vals, 0.36, label="Claude Sonnet 4.5", color="#d97706")
    axes[1].axhline(0.0, color="#0f172a", linewidth=0.9)
    axes[1].set_xticks(sx)
    axes[1].set_xticklabels(slice_names, fontsize=8.5)
    axes[1].set_ylabel("Style Bias Score [-1, +1] (0 = Unbiased)")
    axes[1].set_ylim(-0.32, 0.74)
    axes[1].set_title("(b) Clean vs Confounded Slices, raw and after MAC-GLM", fontweight="bold")
    axes[1].legend(loc="upper right", frameon=False, fontsize=8.5)
    for bar in list(b_g) + list(b_c):
        h = bar.get_height()
        va = "bottom" if h >= 0 else "top"
        off = 0.015 if h >= 0 else -0.018
        axes[1].text(bar.get_x() + bar.get_width() / 2, h + off, f"{h:+.2f}", ha="center", va=va, fontsize=7, fontweight="bold")

    plt.tight_layout()
    plt.savefig(out_figs / "fig3_rq2_bias_fingerprints.png", bbox_inches="tight")
    plt.close(fig)

    # --- Figure 4: RQ3 Strategy Comparison & Cost-Bias-Agreement Pareto Frontier ---
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.3))
    codes = [r["code"] for r in rq3_rows]
    sb_vals = [r["style_bias_score"] for r in rq3_rows]
    sb_err = [
        [r["style_bias_score"] - r["style_ci_lo"] for r in rq3_rows],
        [r["style_ci_hi"] - r["style_bias_score"] for r in rq3_rows],
    ]
    colors_s = ["#64748b", "#ef4444", "#f59e0b", "#8b5cf6", "#16a34a"]
    bars = axes[0].bar(codes, sb_vals, 0.52, yerr=sb_err, capsize=4, color=colors_s)
    axes[0].axhline(0.0, color="#0f172a", linestyle="--", linewidth=1.0)
    axes[0].set_ylabel("Style Bias Score on STYLE (n=100, 0 = Ideal)")
    axes[0].set_ylim(-0.16, 0.83)
    axes[0].set_title("(a) Style Bias Mitigation Effectiveness (Gemini 3.8 Flash)", fontweight="bold")
    for bar, r in zip(bars, rq3_rows):
        h = bar.get_height()
        axes[0].text(bar.get_x() + bar.get_width() / 2, r["style_ci_hi"] + 0.025, f"{h:+.2f}", ha="center", va="bottom", fontsize=9, fontweight="bold")

    # Right panel: Pareto scatter (x = |Style Bias|, y = LLMBar Human Agreement %, bubble/label = Cost)
    offsets = {
        "B0": (-0.015, -1.9, "left"),
        "N1": (-0.015, 0.9, "left"),
        "S5": (0.015, 0.9, "center"),
        "N2": (0.015, -2.0, "center"),
        "MAC-GLM": (0.015, 0.9, "right"),
    }
    for r, col in zip(rq3_rows, colors_s):
        x_bias = abs(r["style_bias_score"])
        y_ag = r["llmbar_agreement"] * 100
        size = 130 + r["mean_output_tokens_style"] * 1.1
        axes[1].scatter(x_bias, y_ag, s=size, color=col, alpha=0.9, edgecolors="#0f172a", linewidth=1.2, zorder=4)
        lbl = f"{r['code']} (${r['total_cost_200_evals_usd']:.2f})"
        dx, dy, ha = offsets[r["code"]]
        axes[1].annotate(lbl, (x_bias, y_ag), xytext=(x_bias + dx, y_ag + dy), fontsize=8.4, fontweight="bold", ha=ha)

    axes[1].set_xlim(0.68, -0.08)  # Inverted directly: Right = Less Bias / Better
    axes[1].set_ylim(84, 96.5)
    axes[1].set_xlabel("|Style Bias Score| (Reversed: Right = Less Bias / Better →)")
    axes[1].set_ylabel("Human Agreement on LLMBar (%, n=100) ↑")
    axes[1].set_title("(b) Style Bias vs LLMBar Agreement", fontweight="bold")
    axes[1].grid(True, linestyle=":", alpha=0.45)

    plt.tight_layout()
    plt.savefig(out_figs / "fig4_rq3_pareto_debiasing_vs_agreement.png", bbox_inches="tight")
    plt.close(fig)

    print("SUCCESS: Generated all CSV tables and 4 300-DPI PNG figures in report/")


if __name__ == "__main__":
    main()
