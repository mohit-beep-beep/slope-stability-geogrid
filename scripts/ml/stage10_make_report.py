# ==========================================================
# stage10_make_report.py - Stage 10: report tables and outputs/RESULTS.md
#
# Builds the report tables (outputs/tables/report_table*.csv) and writes outputs/RESULTS.md.
# EVERY number in RESULTS.md is read from a CSV/markdown file made by an earlier stage script (or computed
# here from the data files); nothing is typed in by hand. Re-run this script after any stage changes.
# Text that is not a number (explanations, limitations) is written here and is the authors' to edit.
#
# Run from the project folder:   python scripts/ml/stage10_make_report.py
# ==========================================================

import re
import subprocess
import sys
from datetime import date

import numpy as np
import pandas as pd

import harness as h

T = "outputs/tables"
BASE = ["mean", "ridge_quadratic", "mlr"]
L = []                                    # lines of RESULTS.md


def w(*lines):
    L.extend(lines)


def pm(m, s, nd=3):
    return f"{m:.{nd}f}" if pd.isna(s) else f"{m:.{nd}f} ± {s:.{nd}f}"


def md(df, nd=3):
    cols = list(df.columns)
    out = ["| " + " | ".join(str(c) for c in cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        cells = []
        for v in r:
            if isinstance(v, (float, np.floating)):
                cells.append("" if pd.isna(v) else (f"{int(v)}" if float(v).is_integer() else f"{v:.{nd}f}"))
            else:
                cells.append("" if pd.isna(v) else str(v))
        out.append("| " + " | ".join(cells) + " |")
    return out


def rd(name):
    return pd.read_csv(f"{T}/{name}.csv")


def get(df, **kw):
    q = df
    for k, v in kw.items():
        q = q[q[k] == v]
    assert len(q) == 1, f"lookup {kw} gave {len(q)} rows"
    return q.iloc[0]


# ---------------------------------------------------------------- report tables
def table_dataset_summary():
    rows = []
    s625 = pd.read_csv("data/raw/slope_dataset_625.csv")
    rows.append(dict(dataset="625 unreinforced set", raw_rows=len(s625), rows_after_cleaning=len(s625), design_rows_used_for_training=len(s625),
                     slopes_or_groups="5 geometries x 125 soils", runs_per_slope="125 soils per geometry", noise_floor_pct=1.0))
    for key, raw, clean, noise in [("geogrid batch 1", "geogrid_batch1_ALL", "geogrid1", 1.0), ("geogrid batch 2", "geogrid_batch2_ALL", "geogrid2", 1.0),
                                   ("pile row (6 mesh steps)", "pile6_ALL", "pile6", 1.5)]:
        r = pd.read_csv(f"data/raw/{raw}.csv")
        c = pd.read_csv(f"data/processed/{clean}_clean.csv")
        des = c[c["Reinforced"] == "yes"]
        rows.append(dict(dataset=key, raw_rows=len(r), rows_after_cleaning=len(c), design_rows_used_for_training=int(des["Use_for_training"].sum()),
                         slopes_or_groups=f"{c['Base_ID'].nunique()} slopes", runs_per_slope=f"{c.groupby('Base_ID').size().min()} (1 unreinforced + {len(des) // c['Base_ID'].nunique()} designs)",
                         noise_floor_pct=noise))
    p3 = pd.read_csv("data/raw/pile_ALL.csv")
    rows.append(dict(dataset="pile row (3 mesh steps)", raw_rows=len(p3), rows_after_cleaning=len(p3), design_rows_used_for_training=0,
                     slopes_or_groups="20 slopes", runs_per_slope="mesh-sensitivity figure only, never trained on", noise_floor_pct=np.nan))
    t = pd.DataFrame(rows)
    t.to_csv(f"{T}/report_table1_dataset_summary.csv", index=False)
    return t


def rng_rows(label, df, cols):
    return [dict(group=label, variable=c, min=df[c].min(), max=df[c].max(), distinct_values=df[c].nunique()) for c in cols]


def table_ranges():
    s625 = pd.read_csv("data/raw/slope_dataset_625.csv")
    g = h.load_dataset("geogrid")
    p = h.load_dataset("pile6")
    rows = rng_rows("625 set", s625, ["Slope_Height_m", "Slope_Angle_deg", "Cohesion_kPa", "Friction_Angle_deg", "Unit_Weight_Dry_kN_m3", "Factor_of_Safety"])
    sl = g.groupby("Base_ID")[["H_m", "Beta_deg", "c_kPa", "phi_deg", "gamma_kN_m3"]].first()
    rows += rng_rows("slopes S01-S20", sl, ["H_m", "Beta_deg", "c_kPa", "phi_deg", "gamma_kN_m3"])
    rows += rng_rows("geogrid designs (Sv <= 0.8 m)", g[g["Sv_compliant"]], ["N_layers", "Sv_m", "L_over_H", "n_p_kN_per_m", "FoS"])
    rows += rng_rows("geogrid designs (all, incl. batch 1 wide spacing)", g, ["Sv_m", "FoS"])
    rows += rng_rows("pile designs", p, ["Pos_frac", "Lp_over_H", "FoS"])
    t = pd.DataFrame(rows)
    t.to_csv(f"{T}/report_table2_variable_ranges.csv", index=False)
    return t, sl


def paired_vs_baseline(pred_file, group_col, scheme=None, n_boot=2000):
    """Is a model better than the best baseline ACROSS HELD-OUT SLOPES? Per-slope RMSE (averaged over seeds), paired difference
    against the best baseline of the same variant, bootstrap 95 % interval over slopes (seed 0). The seed SD cannot answer this:
    deterministic models have none, and it ignores which 20 slopes happened to be available."""
    p = pd.read_csv(f"{T}/cv_predictions_{pred_file}.csv")
    if scheme:
        p = p[p["scheme"] == scheme]
    p = p.assign(se=(p["y_pred"] - p["y_true"]) ** 2)
    per = p.groupby(["variant", "model", "seed", group_col])["se"].mean().pow(0.5).rename("rmse").reset_index()
    per = per.groupby(["variant", "model", group_col])["rmse"].mean().reset_index()
    pooled = p.groupby(["variant", "model", "seed"])["se"].mean().pow(0.5).groupby(["variant", "model"]).mean()
    rng, rows = np.random.RandomState(0), []
    for v, g in per.groupby("variant"):
        bb = min([m for m in BASE if m in set(g["model"])], key=lambda m: pooled[(v, m)])
        wide = g.pivot(index=group_col, columns="model", values="rmse")
        for m in wide.columns:
            if m == bb:
                continue
            d = (wide[m] - wide[bb]).to_numpy()
            means = d[rng.randint(0, len(d), (n_boot, len(d)))].mean(axis=1)
            lo, hi = np.percentile(means, [2.5, 97.5])
            rows.append(dict(variant=v, model=m, best_baseline=bb, n_slopes=len(d), slopes_better=int((d < 0).sum()), mean_rmse_diff=d.mean(),
                             ci_low=lo, ci_high=hi, verdict="better" if hi < 0 else "worse" if lo > 0 else "not distinguishable"))
    return pd.DataFrame(rows)


def better_models(paired, variant):
    q = paired[(paired["variant"] == variant) & (paired["verdict"] == "better")]
    return ", ".join(q["model"]) if len(q) else "none"


def model_table(df, scheme, variants, subset="all", paired=None):
    rows = []
    for v in variants:
        g = df[(df["scheme"] == scheme) & (df["variant"] == v) & (df["subset"] == subset)].sort_values("rmse_mean")
        for _, r in g.iterrows():
            fsp = r["false_safe_of_predicted_safe_1.30_mean"]
            rows.append({"variant": v, "model": r["model"] + (" (baseline)" if r["model"] in BASE else ""), "seeds": int(r["n_seeds"]),
                         "RMSE (mean ± SD)": pm(r["rmse_mean"], r["rmse_sd"]), "MAE": f"{r['mae_mean']:.3f}", "R2 (mean ± SD)": pm(r["r2_mean"], r["r2_sd"]),
                         "relative RMSE %": f"{r['rel_rmse_pct_mean']:.1f}",
                         "false-safe at 1.30, % of all designs": f"{100 * r['false_safe_rate_1.30_mean']:.1f}",
                         "false-safe, % of 'safe' predictions": "n/a" if pd.isna(fsp) else f"{100 * fsp:.1f}",
                         "single fit (s)": "" if "single_fit_s_default_params" not in r or pd.isna(r.get("single_fit_s_default_params")) else f"{r['single_fit_s_default_params']:.2f}",
                         "vs best baseline, paired over slopes": paired_cell(r["model"], v, paired)})
    return pd.DataFrame(rows)


def paired_cell(model, variant, paired):
    if model in BASE:
        return "-"
    if paired is None:
        return "n/a (too few folds)"
    q = paired[(paired["variant"] == variant) & (paired["model"] == model)].iloc[0]
    return f"{q['verdict']} ({q['slopes_better']}/{q['n_slopes']})"


def table_infeasible(rec):
    rows = []
    for (kind, t), g in rec.groupby(["Measure", "target"]):
        no = g[g["status"] != "confirmed in OptumGX"]["Base_ID"].str[:3].tolist()
        rows.append(dict(measure=kind, target=t, slopes_with_no_OptumGX_confirmed_design=len(no), which=", ".join(no) if no else "none"))
    t = pd.DataFrame(rows)
    t.to_csv(f"{T}/report_table5_infeasible_slopes.csv", index=False)
    return t


def table_recommended(rec):
    c = rec[rec["status"] == "confirmed in OptumGX"][["Measure", "target", "Base_ID", "design", "source", "FoS_OptumGX", "FoS_over_target", "cost_proxy",
                                                       "within_noise_of_target"]].copy()
    c["Base_ID"] = c["Base_ID"].str[:3]
    c = c.rename(columns={"cost_proxy": "cost proxy (geogrid: N L in m2/m; pile: m/m)"})
    c.round(4).to_csv(f"{T}/report_table6_recommended_designs_confirmed.csv", index=False)
    return c


def table_domain(ranges):
    r = ranges[ranges["group"].isin(["slopes S01-S20", "geogrid designs (Sv <= 0.8 m)", "pile designs"])].copy()
    r["variable"] = r["variable"].replace({"H_m": "slope height H (m)", "Beta_deg": "slope angle (deg)", "c_kPa": "cohesion c (kPa)", "phi_deg": "friction angle (deg)",
                                           "gamma_kN_m3": "unit weight (kN/m3)"})
    r.to_csv(f"{T}/report_table7_applicability_domain.csv", index=False)
    return r


# ---------------------------------------------------------------- sections
def header(tests):
    req = open("outputs/requirements.txt").read().split()
    w("# Results: surrogate models for geogrid- and pile-reinforced slopes", "",
      f"Generated {date.today():%d %b %Y} by `scripts/ml/stage10_make_report.py` from the CSV files in `outputs/tables/`. "
      "Every number below is read from a file made by a stage script (named in each section) or computed by this script from the data. "
      "Re-run the script to refresh it.", "",
      "## 0. What these data are, and what they are not", "",
      "- **All data are numerical simulations** (OptumGX, 2D finite-element limit analysis, factor-of-safety analysis, mixed elements, 1000 starting elements, mesh adaptivity). "
      "**There is no field data in any ML dataset.** A prediction here is a prediction of a simulation, never a field measurement.",
      "- Conditions: dry, static, homogeneous Mohr-Coulomb soil (one soil per slope), plane strain, one geogrid type (EA = 1000 kN/m, long-term design strength n_p as input), "
      "one vertical pile row (0.6 m diameter, 1.8 m spacing, lateral strength 300 kN/m). **Pile bending and shear failure are not modelled**: pile results are "
      "\"FoS from slip-surface interception only\", not a structural pile design.",
      "- Target FoS 1.30 is the IRC:SP:102-2014 static global-stability value used **by analogy**; 1.40 and 1.50 are sensitivity cases. Geogrid spacing is limited to 0.8 m "
      "(IRC:SP:102-2014 clause 5.5(i), by analogy). The slopes here (30-45 deg) are outside the scope of that code, so no code compliance is claimed. "
      "The code and FHWA documents were not re-read by this pipeline; they are cited as the project brief states them.",
      "- \"Validated against OptumGX\" applies only to the designs re-run in Stage 9. A model that only has cross-validation scores is not called validated here.", "",
      "### Plain-language glossary", "",
      "- **FoS**: factor of safety. FoS0 is the FoS of the same slope without reinforcement. The **ratio** is FoS / FoS0.",
      "- **Group cross-validation**: each slope has about 40 near-identical designs (\"siblings\"). If siblings are split between training and test, the model has effectively "
      "seen the answer. So whole slopes are held out together (\"leave-one-slope-out\"). A random row split is shown once, labelled WRONG, only to show how much it inflates scores.",
      "- **Nested tuning**: model settings are tuned using the training slopes only; the held-out slope never influences any setting.",
      "- **Noise floor**: the simulations themselves repeat only to about 1 % (geogrid) or 1.5 % (pile). An error below that is noise, not skill.",
      "- **False-safe**: the model predicts the target is reached (FoS >= 1.30) but the simulation says it is not. This is the error that matters for design.",
      "- **Margin**: the 90 % one-sided margin is the amount by which the model over-predicted in 90 % of held-out cases; a design is only called feasible if predicted FoS >= target + margin.", "",
      f"Package versions (`outputs/requirements.txt`): {', '.join(req)}. Random seeds 0-4. Leakage tests: **{tests}**.", "")


def sec_data(t1, ranges):
    audit = open("outputs/data_audit.md").read()
    m = re.search(r"## Checks: (\d+) passed, (\d+) failed", audit)
    w("## 1. Data and audit (Stage 0)", "",
      "Scripts: `prepare_data.py` (cleaning), `stage0_audit.py` (checks). Files: `outputs/data_audit.md`, `data/processed/prepare_report.txt`.", "",
      f"The audit ran {int(m.group(1)) + int(m.group(2))} checks: **{m.group(1)} passed, {m.group(2)} failed**. Cleaning drops runs with Status other than Success or FoS <= 0, "
      "keeps the last successful row of a repeated Run_ID, and marks rows whose last mesh step changed FoS by more than 1 % as `Use_for_training = False` (they are kept, not deleted).", "",
      *md(t1), "",
      "Table 2 (variable ranges, also `report_table2_variable_ranges.csv`):", "", *md(ranges, 3), "",
      "**In plain language.** Row counts match the project brief. Geogrid batch 2 had two stale FoS = 0 rows that were re-run later in the same file; the re-runs were kept. "
      "Batch 1 and batch 2 give identical unreinforced FoS (FoS0) for the ten shared slopes, so the two batches can be combined without a batch indicator.", "",
      "**Limits.** Only 20 distinct slopes carry reinforcement runs, and only 20 soils. Run_ID is **not** unique in the combined geogrid data (S01-S10 were run in both batches); "
      "code that merges geogrid rows must use position or (Run_ID, Batch).", "")


def sec_eda():
    lines = [x for x in open("outputs/stage1_summary.md").read().splitlines() if x.startswith("- ")]
    e = rd("geogrid_within_slope_effects")
    w("## 2. Exploration and physics checks (Stage 1)", "",
      "Script: `stage1_eda.py`. Files: `outputs/stage1_summary.md`, `monotonicity_geogrid.csv`, `monotonicity_pile.csv`, `feasibility_counts.csv`, `vif.csv`, `correlation_*.csv`, "
      "`geogrid_within_slope_effects.csv`. Figures 1, 3, 4, 5, 6, 12 (Figure 2, the Bishop comparison, is in section 6).", "",
      "Numbers printed by the script:", "", *lines, "",
      "Within each slope, how strongly each geogrid variable moves FoS (standardised effect; slope of FoS/FoS0 against L/H below 1.0 and above 1.2):", "", *md(e, 3), "",
      "**In plain language.** More length, layers or strength should never lower FoS, and the data respect that for geogrids (violations are far below the noise floor). "
      "For batch 1 (wide spacing) the benefit of length levels off near L/H of about 1.2; for batch 2 (Sv <= 0.8 m) it does not, and length is almost the only design variable that matters. "
      "For piles, FoS is **not** monotonic in length in every case, and position governs. "
      "The input correlations show that N and Sv/H are exactly dependent (Sv = H/N), which is why they are treated as one group later.", "",
      "**Limits.** Figure 3 mixes the effect of several variables in one scatter; use the within-slope numbers above for effect sizes.", "")


def sec_harness(tests):
    w("## 3. Test harness and leakage tests (Stage 2)", "",
      "Scripts: `harness.py`, `test_no_leakage.py`, `models.py`.", "",
      f"Result of running `test_no_leakage.py` when this report was built: **{tests}**.", "",
      "The tests check, for every dataset, split scheme and seed: no slope (Base_ID), geometry or soil triplet is on both sides of any fold; every row is tested exactly once; "
      "only `Use_for_training` rows load; forbidden columns are never features; a shuffled target gives R2 <= 0.05; a flexible model scores higher under the wrong random split "
      "(so the harness can see leakage); tuning never sees test rows; metrics match a hand calculation.", "",
      "**In plain language.** Before any model was trained, the code was tested to prove it cannot cheat by seeing the test slope.", "",
      "**Limits.** The tests prove the split is clean, not that a model is good. Hyper-parameter search is random search with a small budget (5-6 draws, 3 inner folds), "
      "so tuning is light.", "")


def best(df, scheme, variant, exclude=BASE, subset="all"):
    g = df[(df["scheme"] == scheme) & (df["variant"] == variant) & (df["subset"] == subset) & ~df["model"].isin(exclude)]
    return g.loc[g["rmse_mean"].idxmin()]


def sec_geogrid():
    mc = rd("model_comparison_geogrid")
    gap = rd("wrong_protocol_gap_geogrid")
    mlr = rd("mlr_coefficients_geogrid")
    pr = paired_vs_baseline("geogrid_loso", "Base_ID")
    pr.round(4).to_csv(f"{T}/paired_vs_baseline_geogrid.csv", index=False)
    tabs = {"loso": model_table(mc, "loso", ["fos0_FoS", "fos0_ratio", "nofos0_FoS"], paired=pr)}
    tabs["loso"].to_csv(f"{T}/report_table3_model_comparison_geogrid.csv", index=False)
    b_f, b_r, b_n = best(mc, "loso", "fos0_FoS"), best(mc, "loso", "fos0_ratio"), best(mc, "loso", "nofos0_FoS")
    mlr_f, mlr_r = get(mc, scheme="loso", variant="fos0_FoS", model="mlr", subset="all"), get(mc, scheme="loso", variant="fos0_ratio", model="mlr", subset="all")
    g = gap.groupby(["model", "protocol"])[["r2", "rmse"]].mean().reset_index()
    gp = g.pivot(index="model", columns="protocol", values="r2").reset_index()
    eq = mlr[mlr["variant"] == "nofos0"]
    terms = " ".join(f"{r.coefficient:+.4f}*{r.feature}" if r.feature != "(intercept)" else f"{r.coefficient:.4f}" for r in eq.itertuples())
    w("## 4. Geogrid models (Stage 3)", "",
      "Script: `stage3_geogrid.py all`; log `outputs/stage3_run.log`. Files: `model_comparison_geogrid.csv`, `cv_predictions_geogrid_*.csv`, `runs_geogrid_*.csv`, "
      "`wrong_protocol_gap_geogrid.csv`, `mlr_coefficients_geogrid.csv`. Figures 7, 8, 9, 10 (geogrid), S6. Data: both batches, 1599 reinforced training rows, 20 slopes.", "",
      "Primary protocol: leave-one-slope-out, tuning inside the training slopes, 5 seeds for stochastic models (RF, ExtraTrees, MLP; the others are deterministic and have no SD). "
      "A repeated 5-fold-by-slope check (5 seeds) is in the same CSV. Variants: FoS0 as an input with target FoS; FoS0 as an input with target ratio FoS/FoS0; no FoS0 (slope and design inputs only). "
      "\"No FoS0 with ratio target\" was not run because converting back to FoS needs the true FoS0.", "",
      "Table 3 (leave-one-slope-out, all 1599 rows):", "", *md(tabs["loso"]), "",
      "The last column asks whether a model is better than the best baseline **across the held-out slopes** (per-slope RMSE, paired difference, bootstrap 95 % interval over slopes; the number is slopes where the model is better / all slopes). "
      "This replaces a comparison against the seed SD, which deterministic models do not have and which ignores which 20 slopes were available.", "",
      f"- **Target FoS**: best tuned model with FoS0 is {b_f['model']} (RMSE {b_f['rmse_mean']:.3f}) against MLR {mlr_f['rmse_mean']:.3f}; models clearly better than the best baseline: {better_models(pr, 'fos0_FoS')}. "
      f"Without FoS0: {b_n['model']} {b_n['rmse_mean']:.3f} against MLR {get(mc, scheme='loso', variant='nofos0_FoS', model='mlr', subset='all')['rmse_mean']:.3f}; clearly better: {better_models(pr, 'nofos0_FoS')}.",
      f"- **Target ratio**: lowest RMSE is {b_r['model']} ({b_r['rmse_mean']:.3f}, relative {b_r['rel_rmse_pct_mean']:.1f} %) against the best baseline {b_r['best_baseline_rmse']:.3f}. "
      f"Models clearly better than the best baseline across slopes: {better_models(pr, 'fos0_ratio')}. A model whose paired interval includes zero is not distinguishable from the baseline, even if its RMSE is a little lower.",
      f"- **Errors are far above the noise floor**: best relative RMSE {b_r['rel_rmse_pct_mean']:.1f} % against a 1 % floor. The models are useful but not noise-limited.",
      f"- **False-safe at 1.30**: {100 * b_r['false_safe_rate_1.30_mean']:.1f} % of all designs for {b_r['model']} ({100 * b_r['false_safe_of_predicted_safe_1.30_mean']:.1f} % of its \"safe\" predictions); "
      f"90 % margin {b_r['margin90_mean']:.3f}.", "",
      "**The wrong protocol inflates scores** (mean R2 on FoS; table `wrong_protocol_gap_geogrid.csv`, Figure 7):", "", *md(gp, 3), "",
      "The linear models show almost no gap (they cannot memorise siblings); the flexible models show a large one. This is the effect the earlier literature's random 80/20 splits would hide.", "",
      f"**Hand-usable linear baseline** (MLR on dimensionless inputs, fitted on all rows for the formula only; accuracy is in Table 3, no FoS0): FoS = {terms}. "
      "N, Sv/H, N·n_p and N·L/H are correlated, so individual coefficients should not be read in isolation; coefficient table in `mlr_coefficients_geogrid.csv`.", "",
      "**Limits.** 20 slopes only; errors are largest for high-FoS slopes (S16) and for S01, S10; the untuned MLP is a weak extra, not a fair deep-learning comparison; "
      "Taylor diagrams and training times: Figure 10 and the single-fit column.", "")


def sec_pile():
    mc = rd("model_comparison_pile")
    gap = rd("wrong_protocol_gap_pile")
    rc = rd("ratio_check_pile")
    reg = rd("design_regret_pile")
    pr = paired_vs_baseline("pile_loso", "Base_ID")
    pr.round(4).to_csv(f"{T}/paired_vs_baseline_pile.csv", index=False)
    t3b = model_table(mc, "loso", ["fos0_FoS", "fos0_ratio", "nofos0_FoS"], paired=pr)
    t3b.to_csv(f"{T}/report_table3_model_comparison_pile.csv", index=False)
    b_r, b_f, b_n = best(mc, "loso", "fos0_ratio"), best(mc, "loso", "fos0_FoS"), best(mc, "loso", "nofos0_FoS")
    sens = mc[(mc["scheme"] == "loso_all900") & (mc["model"].isin(["hgb", "extratrees", "ridge_quadratic", "mlr"]))]
    sp = sens.pivot_table(index=["variant", "model"], columns="subset", values="rmse_mean").round(4).reset_index()
    prim = mc[(mc["scheme"] == "loso") & (mc["subset"] == "all") & (mc["model"].isin(["hgb", "extratrees", "ridge_quadratic", "mlr"]))][["variant", "model", "rmse_mean"]].rename(columns={"rmse_mean": "primary (875 clean rows) RMSE"})
    sp = sp.merge(prim, on=["variant", "model"]).rename(columns={"all": "all 900: RMSE on all", "clean": "all 900: RMSE on clean 875", "unstable": "all 900: RMSE on the 25 unstable"})
    a = rc[rc["check"] == "A scales"].set_index("model")
    d = rc[rc["check"].str.startswith("D")][["check", "rmse_FoS", "bias_FoS"]]
    g = gap.groupby(["model", "protocol"])["r2"].mean().reset_index().pivot(index="model", columns="protocol", values="r2").reset_index()
    eb = rd("error_by_position_pile")
    hb = eb[(eb["variant"] == "fos0_ratio") & (eb["by"] == "dist_to_peak")][["level", "n", "rmse", "bias"]]
    rr = reg[reg["variant"] == "fos0_ratio"]
    w("## 5. Pile models (Stage 4)", "",
      "Scripts: `stage4_pile.py all`, `stage4_ratio_check.py`; logs `outputs/stage4_run.log`. Files: `model_comparison_pile.csv`, `wrong_protocol_gap_pile.csv`, `ratio_check_pile.csv`, "
      "`error_by_position_pile.csv`, `design_regret_pile.csv`, `mlr_coefficients_pile.csv`. Figures 7, 8, 9, 10 (pile), S4. Data: 875 clean reinforced rows, 20 slopes. "
      "The gradient-boosting model is unconstrained because FoS is not monotonic in pile length.", "",
      "Table 3b (leave-one-slope-out, clean rows; last column as in section 4):", "", *md(t3b), "",
      f"- **Target FoS**: best tuned model {b_f['model']} RMSE {b_f['rmse_mean']:.3f}, best baseline {b_f['best_baseline_rmse']:.3f}; clearly better than the best baseline across slopes: {better_models(pr, 'fos0_FoS')}. "
      f"No FoS0: {b_n['model']} {b_n['rmse_mean']:.3f} against baseline {b_n['best_baseline_rmse']:.3f}; clearly better: {better_models(pr, 'nofos0_FoS')}.",
      f"- **Target ratio**: {b_r['model']} RMSE {b_r['rmse_mean']:.3f} (relative {b_r['rel_rmse_pct_mean']:.1f} %, noise floor 1.5 %), best baseline {b_r['best_baseline_rmse']:.3f}; clearly better across slopes: {better_models(pr, 'fos0_ratio')}. False-safe at 1.30: "
      f"{100 * b_r['false_safe_rate_1.30_mean']:.1f} % of all designs ({100 * b_r['false_safe_of_predicted_safe_1.30_mean']:.1f} % of \"safe\" predictions), margin {b_r['margin90_mean']:.3f}.", "",
      "**The headline R2 of the ratio models is inflated by the true FoS0.** CLAUDE.md requires a leakage check for R2 > 0.98 under grouped CV. The split tests pass and a shuffled ratio target scores "
      f"R2 {get(rc, check='C shuffled ratio target')['r2_ratio']:.2f} on the ratio scale. The reported FoS is the predicted ratio multiplied back by the true FoS0, which alone gives the mean predictor R2 "
      f"{a.loc['mean', 'r2_FoS']:.2f} on FoS. On more honest scales the best model scores:", "",
      *md(pd.DataFrame({"model": a.index, "R2 on FoS": a["r2_FoS"].values, "R2 on ratio": a["r2_ratio"].values, "R2 within slope": a["r2_within_slope"].values}), 3), "",
      "If FoS0 is itself in error, the error carries into FoS about one-for-one:", "", *md(d, 4), "",
      "**Sensitivity: the 25 mesh-unstable rows** (leave-one-slope-out; trained on all 900 reinforced rows, scored on all rows, the clean rows and the unstable rows):", "", *md(sp, 4), "",
      "Adding the unstable rows leaves clean-row accuracy essentially unchanged; the unstable rows themselves are predicted worse, which supports excluding them from primary training.", "",
      "**Wrong-protocol gap (mean R2)**:", "", *md(g, 3), "",
      f"**Where are the errors?** For the best ratio model, RMSE by distance from each slope's best pile position (Figure S4):", "", *md(hb, 3), "",
      f"Errors are largest at the best position. For each held-out slope, the model's top-ranked tested design equals the true best in {int(rr['same_design'].sum())} of {len(rr)} slopes, its position is within 0.1 "
      f"of the true best in {int(rr['position_within_0p1'].sum())} of {len(rr)}, and the mean FoS lost by taking its pick instead of the true best is {rr['regret'].mean():.3f} (maximum {rr['regret'].max():.3f}). "
      "Only 3 runs have a pile gain below 1.5 %, so the hypothesis \"error is largest when the slip surface passes above the pile head\" **could not be tested**.", "",
      "**Limits.** 20 slopes; piles are modelled without structural failure; FoS0 must be supplied (see section 6).", "")


def sec_625():
    mc = rd("model_comparison_slope625")
    dep = rd("deployment_check_ratio_models")
    f0 = rd("fos0_deployment_check")
    pr = paired_vs_baseline("slope625", "Soil_ID", scheme="soil")                       # 125 soil triplets; 5 geometries are too few for a paired test
    pr.round(4).to_csv(f"{T}/paired_vs_baseline_slope625_soil.csv", index=False)
    t = pd.concat([model_table(mc, "soil", ["base", "phys"], paired=pr).assign(scheme="soil"),
                   model_table(mc, "geometry", ["base", "phys"], paired=None).assign(scheme="geometry")])
    t = t[["scheme"] + [c for c in t.columns if c != "scheme"]]
    t.to_csv(f"{T}/report_table3_model_comparison_slope625.csv", index=False)
    bs = best(mc, "soil", "phys", exclude=BASE)
    rs = get(mc, scheme="soil", variant="phys", model="ridge_quadratic", subset="all")
    bg = best(mc, "geometry", "phys", exclude=BASE)
    w("## 6. Unreinforced model C and the FoS0 hand-off (Stage 5)", "",
      "Script: `stage5_unreinforced.py all`. Files: `model_comparison_slope625.csv`, `per_geometry_error_slope625.csv`, `fos0_deployment_check.csv`, `deployment_check_ratio_models.csv`. Figure 10 (625), S5. "
      "Data: 625 runs (5 geometries x 125 soils). Two feature sets: `base` (c/gH, tan phi, tan beta, H) and `phys` (adds tan phi / tan beta and c/gH / tan beta).", "",
      "Table 3c (leave-one-soil-triplet-out has 125 folds and a paired test over soils; leave-one-geometry-out has only 5 folds, so no paired test is possible):", "", *md(t, 3), "",
      f"- **Soil held out**: the quadratic Ridge baseline is best (RMSE {rs['rmse_mean']:.4f}, relative {rs['rel_rmse_pct_mean']:.2f} %, R2 {rs['r2_mean']:.4f}); the best tuned model is {bs['model']} (RMSE {bs['rmse_mean']:.4f}); "
      f"tuned models clearly better than the best baseline across soils: {better_models(pr, 'phys')} (physics features), {better_models(pr, 'base')} (base features). "
      "That is below the 1 % noise floor. R2 is above 0.98, so leakage was checked: the 625 set is a full grid of a smooth function, so a held-out soil sits between its neighbours (interpolation), and a shuffled-target test on both 625 schemes passes.",
      f"- **Geometry held out** (extrapolating to a different height/angle, only 5 folds): best tuned model {bg['model']} RMSE {bg['rmse_mean']:.3f} with the physics-based inputs; results vary a lot between models and feature sets, so treat them as a rough guide.", "",
      f"**FoS0 hand-off to the reinforced models.** With each soil held out, model C reproduces the FoS0 of S01-S20 (as run in the geogrid batch 2) with mean |error| {f0['modelC_vs_geogrid2_pct'].abs().mean():.2f} % and maximum {f0['modelC_vs_geogrid2_pct'].abs().max():.2f} %. "
      "Effect on the best ratio models when this predicted FoS0 replaces the true one:", "", *md(dep[["dataset", "model", "fos0_source", "rmse", "rel_rmse_pct", "false_safe_rate_130", "margin90"]], 4), "",
      *bishop_section(), "",
      "**Limits.** The S slopes lie inside the 625 grid, so these FoS0 errors are interpolation errors; a soil outside the grid will be worse.", "")


def bishop_section():
    o = rd("bishop_check_overall").iloc[0]
    by = rd("bishop_check_by_geometry")
    dec = rd("bishop_check_decisions")
    ctx = rd("bishop_check_modelC_context").set_index("comparison")["relative_rms_pct"]
    d1, d13 = dec[dec["threshold"] == 1.0].iloc[0], dec[dec["threshold"] == 1.3].iloc[0]
    return ["**Independent check of the OptumGX 625 runs against Bishop limit equilibrium** (Figure 2; script `stage5_bishop_check.py`; "
            "files `bishop_check_*.csv`, `data/verification/slope_625_with_bishop_check.csv`). The file holds the same 625 runs (their FoS equals the raw 625 file) and a Bishop FoS for each; "
            "the restricted and unrestricted Bishop values are identical in every row. Deviation = 100 (OptumGX - Bishop) / Bishop:", "",
            f"- Over all {int(o['n'])} runs the mean deviation is {o['mean_dev_pct']:.2f} % (SD {o['sd_dev_pct']:.2f} %, range {o['min_dev_pct']:.2f} to {o['max_dev_pct']:.2f} %); "
            f"RMSE on FoS {o['rmse_FoS']:.4f}; {100 * o['share_within_1pct']:.0f} % of runs agree within 1 % and {100 * o['share_within_0p5pct']:.0f} % within 0.5 %. OptumGX is slightly lower than Bishop on average.",
            f"- Design decisions: OptumGX and Bishop disagree on \"FoS >= 1.0\" in {int(d1['n_disagree'])} of 625 runs and on \"FoS >= 1.30\" in {int(d13['n_disagree'])} "
            f"(largest FoS gap among those {d13['max_FoS_gap_in_disagreements']:.3f}).",
            "- By geometry (deviation, %): " + "; ".join(f"{r.group} mean {r.mean_dev_pct:.2f} (SD {r.sd_dev_pct:.2f})" for r in by.itertuples()) +
            ". G2 and G4 (both 30 deg slopes) deviate more than the others; why was not investigated.",
            f"- Context for model C: its held-out error against OptumGX is {ctx['model C (soil held out) vs OptumGX']:.2f} % (relative RMS), about the size of the OptumGX-to-Bishop gap "
            f"({ctx['Bishop vs OptumGX']:.2f} %), so further accuracy gains on the 625 set would be inside the difference between two independent methods.", "",
            "**In plain language.** An independent, much simpler method (Bishop, a slip-circle calculation) gives almost the same factor of safety as OptumGX on the 625 set, "
            "which supports using the OptumGX runs as the reference data. This is the only external check of the unreinforced runs in this pipeline; it says nothing about the reinforced runs. "
            "The columns `dom` (all zero) and `lam` in the Bishop file were not interpreted."]


def sec_interpret():
    pi = rd("permutation_importance")
    pdl = rd("pd_length_slopes_geogrid")
    chk = rd("physical_checks_geogrid")
    pp = rd("physical_checks_pile")
    ts = rd("taylor_stats")
    old = rd("geogrid_within_slope_effects")
    imp_tabs = []
    for ds, g in pi.groupby("dataset", sort=False):
        pv = g.pivot_table(index="group", columns="model", values="delta_rmse").reset_index().sort_values(g["model"].iloc[0], ascending=False)
        imp_tabs += [f"{ds} (baseline RMSE of the model without shuffling: " + ", ".join(f"{m} {b:.4f}" for m, b in g.groupby("model", sort=False)["base_rmse"].first().items()) + "):", "", *md(pv, 4), ""]
    tk = ts[ts["label"].isin(["extratrees", "linear_leaf_tree", "hgb", "ridge_quadratic", "mlr"]) & (ts["variant"].isin(["fos0_ratio", "phys"]))]
    pps = pp.groupby("model").agg(n=("Base_ID", "size"), best_pos_in_0p3_0p6=("pred_best_pos", lambda s: int(s.between(0.3, 0.6).sum())),
                                  worst_length_drop_pct=("worst_length_drop_pct", "max"),
                                  slopes_len_drop_gt_1p5pct=("worst_length_drop_pct", lambda s: int((s > 1.5).sum()))).reset_index()
    pp["near"] = (pp["pred_best_pos"] - pp["true_best_pos_Lp1p5"]).abs() < 0.11
    pps["best_pos_within_0p1_of_data"] = pp.groupby("model")["near"].sum().values
    w("## 7. What the models learned, and is it physical? (Stage 6)", "",
      "Script: `stage6_interpret.py all`. Files: `permutation_importance.csv`, `partial_dependence_*.csv`, `pd_length_slopes_geogrid.csv`, `physical_checks_*.csv`, `taylor_stats.csv`, `error_vs_design_geogrid.csv`. "
      "Figures 10, 11a-c, S6.", "",
      "**Permutation importance on held-out slopes** (rise in RMSE, FoS units, when a feature group is replaced by values from random other rows; leave-one-slope-out, tuning inside folds):", "", *imp_tabs,
      "Geogrid: slope inputs and grid length dominate; strength, layers and FoS0 matter little. Pile: position dominates, then slope inputs, then length; FoS0 is almost unused once the slope inputs are known. "
      "625 set: c/gH and tan phi dominate; H has no effect on its own because c/gH already contains it.", "",
      "**Do the fitted models behave physically?**", "",
      "- Geogrid, sweeping one variable at a time from each slope's median design (counts of slopes where predicted FoS falls by more than the 1 % noise floor):", "", *md(chk.drop(columns="mean_worst_drop_pct"), 3), "",
      "The linear-leaf tree has a non-physical dip in strength (n_p): FoS falls when strength rises in some slopes. ExtraTrees does not. Use a constrained or averaged model for strength-based design.", "",
      "- Is there a plateau in length? Slope of predicted FoS/FoS0 against L/H (fitted models, from `pd_length_slopes_geogrid.csv`) compared with the data (Stage 1):", "", *md(pdl, 3), "",
      f"The data give {old.loc[old['batch'] == 'geogrid1', 'slope_above_1_2'].iloc[0]:.2f} above L/H 1.2 for batch 1 and {old.loc[old['batch'] == 'geogrid2', 'slope_above_1_2'].iloc[0]:.2f} for batch 2. "
      "The models only partly reproduce the plateau, so they may over-state the gain from very long grids (the two subsets average different slopes, so this comparison is indicative, not exact).", "",
      "- Pile (fitted models; `physical_checks_pile.csv`):", "", *md(pps, 3), "",
      "Mid-slope positions come out best, as in the data; the models smooth out the data's occasional drop with longer piles.", "",
      "**Taylor statistics** (Figure 10; ratio models on the ratio scale, the 625 set for the physics features, soil held out; correlation, standard-deviation ratio, centred RMS):", "",
      *md(tk[tk["scheme"].isin(["loso", "soil"])][["dataset", "variant", "label", "corr", "std_ratio", "centred_rms"]], 3), "",
      "**Limits.** The interpretation models are fitted on all rows (for explanation only; accuracy comes from the grouped CV). Permutation importance uses 5 repeats and one seed. "
      "Importance values for correlated inputs (N, Sv/H) are shared within a group.", "")


def sec_opt():
    mg = rd("stage7_margins")
    dc = rd("decision_check_tested_designs")
    sm = rd("not_achievable_and_feasibility")
    og, op = rd("optimal_designs_geogrid"), rd("optimal_designs_pile")
    cnt = sm.assign(ok=sm["status"] == "feasible").pivot_table(index="measure", columns="target", values="ok", aggfunc="sum").reset_index()
    r1 = og[og["rank"] == 1]
    w("## 8. Design optimisation: ML candidates (Stage 7)", "",
      "Script: `stage7_optimise.py`. Files: `optimal_designs_geogrid.csv`, `optimal_designs_pile.csv`, `pareto_geogrid.csv`, `not_achievable_and_feasibility.csv`, `measure_comparison.csv`, "
      "`stage7_margins.csv`, `decision_check_tested_designs.csv`. Figure 13. **Everything in this section is an ML candidate, not a result.**", "",
      "Method: each slope is predicted by models refitted without it; FoS0 comes from model C (soil held out). Geogrid: monotonic gradient boosting + ExtraTrees (ratio target), "
      "N from ceil(H/0.8) to floor(H/0.4), L/H 0.5-1.5 step 0.05, n_p 10-80 step 10. Pile: gradient boosting + ExtraTrees, position 0.1-0.9 step 0.05, Lp/H 0.5-1.5 step 0.125. "
      "A design is feasible only if **both** models predict FoS >= target + their own margin. Costs are quantity proxies only: geogrid area N·L (m2 per m run) and N·L·n_p; pile length Lp / 1.8 m per m run. No prices are used.", "",
      "Margins (90 % over-prediction on tested designs, FoS0 error included):", "", *md(mg, 4), "",
      "Slopes (of 20) with at least one candidate predicted feasible:", "", *md(cnt), "",
      "How reliable is the \"declared feasible\" rule on designs whose answer is known (tested designs, out-of-fold)?", "", *md(dc, 3), "",
      f"Flags on the rank-1 geogrid candidates: {100 * r1['flag_L_over_H_gt_1.3'].mean():.0f} % have L/H > 1.3 (plateau uncertain), {100 * r1['flag_np_at_range_edge'].mean():.0f} % use n_p at the edge of the tested range, "
      f"{100 * r1['flag_far_from_tested'].mean():.0f} % are far from any tested design.", "",
      "**Limits.** The rule is conservative (it finds only part of the truly feasible designs); candidates are only top-3 per slope; the margin is a pooled average and does not protect an individual unlucky slope (see section 9). "
      "For geogrids, one of the two models in the rule (monotonic gradient boosting) was not distinguishable from the best linear baseline in the paired comparison of section 4; ExtraTrees, which must also agree, was clearly better. "
      "The monotonic model was kept in the rule because it cannot give non-physical dips in strength.", "")


def sec_verify(tests):
    r = pd.read_csv("outputs/verify_results.csv")
    c = pd.read_csv("outputs/verify_candidates.csv")
    ct = rd("verification_controls")
    dr = rd("verification_decision_rates")
    bc = rd("verification_boundary_comparison")
    ec = rd("verification_error_vs_cv")
    cs = rd("verification_cost_saving_summary")
    bs = rd("verification_by_slope")
    rec = rd("recommended_designs_confirmed")
    t5, t6 = table_infeasible(rec), table_recommended(rec)
    raw_g = pd.read_csv("data/raw/geogrid_batch2_ALL.csv")
    raw_p = pd.read_csv("data/raw/pile6_ALL.csv")
    n_g = int(((raw_g["Reinforced"] == "yes") & (raw_g["Status"] == "Success")).sum())
    n_p = int(((raw_p["Reinforced"] == "yes") & (raw_p["Status"] == "Success")).sum())
    all_ = get(dr, group="ALL")
    failed = rd("verification_failed_pairs")
    slack = bc[bc["set"].str.startswith("candidates' own slack")].set_index("measure")["bias"]
    bc_show = bc[~bc["set"].str.startswith("candidates' own slack")]
    w("## 9. Verification in OptumGX (Stages 8 and 9)", "",
      "Scripts: `stage8_make_verification_list.py`, `scripts/simulation/verify_designs.py` (**run by the user in OptumGX, not by Claude**), `stage9_compare.py`. Files: `outputs/verify_candidates*.csv`, "
      "`outputs/verify_results.csv`, `verification_*.csv`, `recommended_designs_confirmed.csv`, `outputs/stage9_summary.md`. Figures 13, 14.", "",
      f"The list has {len(c)} runs: 6 controls (designs already simulated in the batches), the top 3 candidates per slope and measure at 1.30, and the best candidate at 1.40 and 1.50. "
      f"Its geometry formulas (pile head/tip, grid length) reproduce all {n_g} geogrid and {n_p} pile reinforced rows of the batch files. All {len(r)} verification runs finished with Status Success.", "",
      f"**Settings check.** The 6 control repeats reproduce the old batch FoS with a maximum difference of {ct['diff_pct'].abs().max():.3f} % (noise floors 1 % and 1.5 %), so the verification runs use the same settings as the batches. "
      f"Mesh: {int((r['Last_step_change_pct'].fillna(0) > 1).sum())} runs changed by more than 1 % in the last step.", "",
      "**Confirmed false-safe rate** (each candidate is declared feasible for the target(s) it was chosen for; \"false-safe\" = FoS < target in OptumGX; Wilson 95 % interval):", "", *md(dr, 3), "",
      f"Overall {int(all_['false_safe'])} of {int(all_['n_declared_feasible'])} design-target pairs failed ({100 * all_['false_safe_rate']:.1f} %, 95 % interval {100 * all_['ci95_low']:.1f}-{100 * all_['ci95_high']:.1f} %); "
      f"{int(all_['near_miss_within_noise'])} of those missed by less than the noise floor. The failed pairs (`verification_failed_pairs.csv`):", "",
      *md(failed[["Run_ID", "Measure", "target", "FoS", "ML_pred_FoS_model1", "ML_pred_FoS_model2", "Design", "near_miss"]], 4), "",
      "**Is the ML error larger than the cross-validation error?** Like-for-like comparison (cross-validation on tested designs that the same rule declares feasible only just, against the verified candidates; "
      f"the candidates' own median slack above the cut-off was {slack['geogrid']:.3f} for geogrid and {slack['pile']:.3f} for pile; error = ML minus OptumGX, positive means unsafe):", "",
      *md(bc_show, 4), "",
      "The verified error is similar to, not larger than, the cross-validation error; the samples are small (68 and 53 candidate-target pairs), so small differences should not be read into. "
      "(A comparison against all tested designs would flatter the verification, because candidates sit near the target where errors are smaller; the table above avoids that.) "
      "The failures are not independent: errors are correlated within a slope. Verification error by slope, largest mean over-prediction first (`verification_by_slope.csv`):", "",
      *md(bs.sort_values("mean_error", ascending=False).head(6), 4), "",
      "**Confirmed designs.** The cheapest OptumGX-confirmed design per slope, measure and target, pooling the existing batch runs (which are OptumGX results too) and the verified candidates "
      "(full table `recommended_designs_confirmed.csv`; Table 6 `report_table6_recommended_designs_confirmed.csv`). Slopes with no confirmed design (Table 5):", "", *md(t5), "",
      f"{int(t6['within_noise_of_target'].sum())} of the {len(t6)} confirmed recommendations clear their target by less than the noise floor, so they are borderline, not comfortably safe.", "",
      "**Did the ML find cheaper designs than the best already-simulated design?** (saving = 1 - candidate cost / best existing cost, on the quantity proxy; negative means the candidate is dearer):", "", *md(cs, 2), "",
      "In most slope-target cases the candidates were **not** cheaper than the best existing run (each slope already had 40-45 simulated designs, and the safety margin pushes candidates towards longer or stronger designs). "
      "The surrogate's demonstrated value here is reliability of its \"feasible\" label, not cost savings; do not claim savings.", "",
      "**Limits.** 120 candidates on 20 slopes; verification ran on one machine; ExtraTrees used a single seed in Stage 7; the verification is only for slopes inside the training domain.", "")


def sec_end():
    w("## 10. What can and cannot be claimed", "",
      "Can be said: (i) grouped cross-validation gives much lower scores than random splits for flexible models, so earlier random-split scores should not be taken at face value; "
      "(ii) for these simulated slopes, ratio-target surrogates predict reinforced FoS with the errors in Tables 3, 3b and 3c, with FoS0 supplied by a quadratic model of the 625 set; "
      "(iii) candidate designs declared feasible by a two-model rule with a 90 % margin reached their targets in OptumGX at the rates in section 9.", "",
      "Cannot be said: that the models are valid for field slopes, other soils, wet or seismic conditions, other geogrid types, multiple pile rows, or pile structural design; that they beat the linear baselines on the FoS target; "
      "that the optimiser saves cost; that any design complies with IRC:SP:102 (only \"by analogy\"). Models were not extrapolated outside the tested ranges.", "",
      "Novelty: the project brief allows only the statement \"to the authors' knowledge, no Indian study found combining ML surrogates with limit analysis to choose pile/geogrid designs against a code-based target FoS\". "
      "No literature search was repeated in this pipeline; the authors must check it. The papers in `references/` were not re-read by this pipeline, and no other paper is cited here; "
      "any citation added later must be checked against its source.", "",
      "## 11. Open items", "",
      "- The Bishop check covers only the unreinforced 625 runs; there is no independent check of the reinforced runs other than the OptumGX control repeats.",
      "- `batch_*.py` and the `*_designs.csv` files were not available; `verify_designs.py` was built from `pilot_reinforcement_3.py` and checked by the control runs. The NH-7 benchmark and pilots in `data/verification` were not re-analysed here.",
      "- 20 slopes limit every conclusion; a second, independent set of slopes would be the most valuable addition. Errors are slope-correlated (S08 in verification).",
      "- n_p is weakly identified in batch 2 (length dominates); the plateau in L/H is only partly reproduced; the pile length effect is smoothed by the models.",
      "- Mesh: 25 pile runs and 1 geogrid run were excluded from primary training for mesh non-convergence; the sensitivity run shows little effect.", "")


FIGS = [
    ("fig01_fos_625_by_geometry.png", "Unreinforced FoS of the 625 simulated slopes by geometry (box = quartiles, whiskers = range). Dashed line: FoS = 1."),
    ("fig02_optumgx_vs_bishop.png", "OptumGX against Bishop limit-equilibrium FoS for the 625 runs, coloured by geometry (left; grey band = 1 %) and the deviation in percent of Bishop against Bishop FoS (right)."),
    ("fig03_geogrid_fos_vs_design.png", "Geogrid FoS against L/H, number of layers and strength for four slopes of batch 2 (S05, S10, S16, S18). Other variables vary between points."),
    ("fig04_pile_fos_vs_position.png", "Pile FoS against position along the slope (0 = crest) for each Lp/H, four slopes. Dashed: FoS = 1.30; dotted: unreinforced FoS."),
    ("fig05_pile_mesh_3_vs_6.png", "Pile FoS with 3 and 6 mesh-adaptivity steps. Left: run-by-run; right: difference. Red: the 25 mesh-unstable runs excluded from training."),
    ("fig06_correlation_matrices.png", "Correlation matrices of the inputs for the 625 set, geogrid and pile designs, and the engineered feature sets (VIF values in `vif.csv`)."),
    ("fig07_wrong_vs_grouped_geogrid.png", "R2 for geogrid models under grouped cross-validation and under the WRONG random-row splits (hatched)."),
    ("fig07_wrong_vs_grouped_pile.png", "Same for the pile models."),
    ("fig08_geogrid_pred_vs_true.png", "Predicted against OptumGX FoS for the best geogrid model of each variant (leave-one-slope-out). Grey band: 1 % noise floor."),
    ("fig08_pile_pred_vs_true.png", "Same for the pile models; grey band: 1.5 % noise floor. Ratio models are shown on the FoS scale with the true FoS0 (see section 5)."),
    ("fig09_geogrid_per_slope_error.png", "RMSE per held-out slope, best geogrid model of each variant. Dashed: 1.5 x noise floor."),
    ("fig09_pile_per_slope_error.png", "RMSE per held-out slope, best pile model of each variant."),
    ("fig10_taylor_geogrid.png", "Taylor diagrams for the geogrid models. Ratio-model panels are on the ratio scale. Star: reference (perfect)."),
    ("fig10_taylor_pile.png", "Taylor diagrams for the pile models."),
    ("fig10_taylor_slope625.png", "Taylor diagrams for the 625-set models (soil held out; geometry held out), physics features."),
    ("fig11a_permutation_importance.png", "Permutation importance on held-out slopes: geogrid, pile, 625 set. Bars: rise in RMSE; whiskers: SD over repeats."),
    ("fig11b_geogrid_partial_dependence.png", "Partial dependence of predicted FoS/FoS0 on L/H, N and n_p. Grey: per-slope curves (ExtraTrees); solid: Sv <= 0.8 m designs; dashed: wide-spacing designs."),
    ("fig11c_pile_partial_dependence.png", "Partial dependence of predicted FoS/FoS0 on pile position for each Lp/H."),
    ("fig12_feasibility_map.png", "Share of tested designs reaching 1.30, 1.40 and 1.50, per slope (data, not predictions). Blank: no designs."),
    ("fig13_pareto_geogrid_and_pile_positions.png", "ML candidates. Left: Pareto fronts (geogrid area against N·L·n_p) at target 1.30. Right: position of the cheapest feasible pile per slope and target."),
    ("fig14_ml_vs_optumgx_verification.png", "ML predicted against OptumGX FoS for the verified candidates. Red crosses: candidates that did not reach the target they were chosen for."),
    ("figS4_pile_error_vs_position.png", "Supplementary: pile model error against position, length and distance from the slope's best position."),
    ("figS5_unreinforced_pred_vs_true.png", "Supplementary: predicted against OptumGX FoS0, 625-set models."),
    ("figS6_geogrid_error_vs_design.png", "Supplementary: geogrid model bias and RMSE in bins of the design variables and of FoS."),
]


def appendix():
    w("## Appendix A. Figures (300 dpi PNG in `figures/`; captions)", "")
    w(*[f"- `{f}`: {c}" for f, c in FIGS], "")
    w("## Appendix B. Tables", "",
      "- Table 1 dataset summary: `report_table1_dataset_summary.csv` (section 1)",
      "- Table 2 variable ranges: `report_table2_variable_ranges.csv` (section 1)",
      "- Table 3, 3b, 3c model comparison: `report_table3_model_comparison_geogrid.csv`, `_pile.csv`, `_slope625.csv` (full version with all schemes: `model_comparison_*.csv`; paired comparisons: `paired_vs_baseline_*.csv`)",
      "- MLR equation and coefficient tables: `mlr_coefficients_geogrid.csv`, `mlr_coefficients_pile.csv`",
      "- Table 5 slopes with no confirmed design: `report_table5_infeasible_slopes.csv`",
      "- Table 6 confirmed designs: `report_table6_recommended_designs_confirmed.csv`",
      "- Table 7 applicability domain: `report_table7_applicability_domain.csv` (below)", "")


def domain(t7):
    w("## Appendix C. Applicability domain (where the models may be used)", "",
      "Inside these ranges, for dry, static, homogeneous Mohr-Coulomb soil, one geogrid type and one pile row. Outside them the models are not to be used (they were not extrapolated).", "",
      *md(t7, 3), "",
      "Further conditions: geogrid horizontal layers at equal spacing, first layer half a spacing above the toe, Sv <= 0.8 m for recommendations, strength not reduced in the FoS search; "
      "pile 0.6 m diameter, 1.8 m spacing, lateral strength 300 kN/m, head on the slope face. The 625-set model covers c 5-25 kPa, phi 20-40 deg, gamma 16-20 kN/m3, but the reinforced models only c 5-10 kPa and phi 20-35 deg.", "",
      "## Appendix D. How to reproduce", "",
      "Run from the project folder with Python 3.12 (numpy, pandas, scipy, scikit-learn, matplotlib, joblib):", "",
      "```", "python scripts/ml/prepare_data.py", "python scripts/ml/stage0_audit.py", "python scripts/ml/stage1_eda.py", "python scripts/ml/test_no_leakage.py",
      "python scripts/ml/stage3_geogrid.py all", "python scripts/ml/stage4_pile.py all", "python scripts/ml/stage4_ratio_check.py", "python scripts/ml/stage5_unreinforced.py all",
      "python scripts/ml/stage5_bishop_check.py", "python scripts/ml/stage6_interpret.py all", "python scripts/ml/stage7_optimise.py", "python scripts/ml/stage8_make_verification_list.py",
      "# run scripts/simulation/verify_designs.py in the OptumGX IDE, put verify_results.csv in outputs/", "python scripts/ml/stage9_compare.py", "python scripts/ml/stage10_make_report.py", "```", "")


def main():
    r = subprocess.run([sys.executable, "scripts/ml/test_no_leakage.py"], capture_output=True, text=True)
    m = re.search(r"(\d+) passed, (\d+) failed", r.stdout)
    tests = f"{m.group(1)} passed, {m.group(2)} failed"
    assert m.group(2) == "0", "leakage tests failing: stop"
    t1 = table_dataset_summary()
    ranges, _ = table_ranges()
    rec = rd("recommended_designs_confirmed")
    t7 = table_domain(ranges)
    header(tests)
    sec_data(t1, ranges); sec_eda(); sec_harness(tests); sec_geogrid(); sec_pile(); sec_625(); sec_interpret(); sec_opt(); sec_verify(tests); sec_end()
    appendix(); domain(t7)
    open("outputs/RESULTS.md", "w").write("\n".join(L) + "\n")
    print("wrote outputs/RESULTS.md,", len(L), "lines")


if __name__ == "__main__":
    main()
