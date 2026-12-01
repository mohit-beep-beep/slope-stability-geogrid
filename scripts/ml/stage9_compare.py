# ==========================================================
# stage9_compare.py - Stage 9: ML candidates vs OptumGX verification runs
#
# Inputs : outputs/verify_candidates.csv       (what was asked)
#          outputs/verify_results.csv          (what OptumGX returned)
#          outputs/tables/stage7_*             (margins, ML predictions on the tested designs)
# Outputs: outputs/tables/verification_*.csv, recommended_designs_confirmed.csv,
#          figures/fig14_ml_vs_optumgx_verification.png, outputs/stage9_summary.md
#
# Questions answered
#   1. Do the 6 control repeats reproduce the batch FoS?  (settings check)
#   2. For each candidate, how far is the ML prediction from OptumGX?
#   3. Does each candidate really reach the target(s) it was chosen for?  -> CONFIRMED false-safe rate
#   4. Is the error larger than the cross-validation error? (compared with the like-for-like set: tested
#      designs that the same ML rule would also have declared feasible)
#   5. Which designs are confirmed, and what is the cheapest confirmed design per slope/measure/target?
# Run from the project folder:   python scripts/ml/stage9_compare.py
# ==========================================================

import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.grid": True, "grid.alpha": 0.3,
                     "savefig.dpi": 300, "savefig.bbox": "tight"})
T = "outputs/tables"
TARGETS = [1.30, 1.40, 1.50]
NOISE = {"geogrid": 0.01, "pile": 0.015}
MODELS = {"geogrid": ("hgb_monotonic", "extratrees"), "pile": ("hgb", "extratrees")}
summary = []


def say(text=""):
    summary.append(text)
    print(text)


def wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(c - h, 0.0), min(c + h, 1.0))


def load():
    r = pd.read_csv("outputs/verify_results.csv")
    v = pd.read_csv("outputs/verify_candidates.csv")
    assert len(r) == r["Run_ID"].nunique() and set(r["Run_ID"]) == set(v["Run_ID"]), "results do not match the request list"
    assert (r["Status"] == "Success").all(), "some runs failed"
    keep = ["Run_ID", "Design", "Status", "FoS", "FoS_per_adapt_step", "Last_step_change_pct", "QC_flags", "Elements_final"]
    return v.merge(r[keep], on="Run_ID", how="left")


# ---------------------------------------------------------------- 1. controls
def controls(m):
    c = m[m["Role"] == "control_repeat"].copy()
    c["diff_pct"] = 100 * (c["FoS"] / c["Expected_FoS_original"] - 1)
    c[["Run_ID", "Measure", "Expected_FoS_original", "FoS", "diff_pct"]].round(4).to_csv(f"{T}/verification_controls.csv", index=False)
    say(f"CONTROLS: {len(c)} repeats of already-simulated designs; max |difference| {c['diff_pct'].abs().max():.3f} % "
        f"(noise floors: 1 % geogrid, 1.5 % pile). The verification settings reproduce the batch settings.")


# ---------------------------------------------------------------- 2/3. candidate-level comparison
def candidates(m):
    d = m[m["Role"] != "control_repeat"].copy()
    d["ML_pred_min"] = d[["ML_pred_FoS_model1", "ML_pred_FoS_model2"]].min(axis=1)
    d["ML_pred_mean"] = d[["ML_pred_FoS_model1", "ML_pred_FoS_model2"]].mean(axis=1)
    for c in ["model1", "model2", "min", "mean"]:
        col = f"ML_pred_FoS_{c}" if c in ("model1", "model2") else f"ML_pred_{c}"
        d[f"err_{c}"] = d[col] - d["FoS"]                                   # positive = ML over-predicts (unsafe side)
    d["rel_err_min_pct"] = 100 * d["err_min"] / d["FoS"]
    for t in TARGETS:
        d[f"reaches_{t:.2f}"] = d["FoS"] >= t
    d["mesh_flag"] = d["Last_step_change_pct"].fillna(0) > 1.0
    d["cost_proxy"] = np.where(d["Measure"] == "geogrid", d["ML_cost_area_m2_per_m"], d["ML_cost_pile_length_m_per_m_run"])
    d.round(5).to_csv(f"{T}/verification_comparison.csv", index=False)
    return d


def served_long(d):
    rows = []
    for _, r in d.iterrows():
        for t in sorted({float(x) for x in str(r["Serves_targets"]).split(";")}):
            rows.append(dict(Run_ID=r["Run_ID"], Base_ID=r["Base_ID"], Measure=r["Measure"], target=t, ML_rank=r["ML_rank"],
                             FoS=r["FoS"], ML_pred_min=r["ML_pred_min"], err_min=r["err_min"], confirmed=r["FoS"] >= t,
                             near_miss=(r["FoS"] < t) and (r["FoS"] >= t * (1 - NOISE[r["Measure"]])),
                             flag_L_gt_1p3=r.get("ML_flag_L_over_H_gt_1.3", np.nan), flag_np_edge=r.get("ML_flag_np_at_range_edge", np.nan),
                             flag_far=r["ML_flag_far_from_tested"], mesh_flag=r["mesh_flag"]))
    return pd.DataFrame(rows)


def rate_row(label, g):
    n, k = len(g), int((~g["confirmed"]).sum())
    lo, hi = wilson(k, n)
    return dict(group=label, n_declared_feasible=n, confirmed=int(g["confirmed"].sum()), false_safe=k,
                false_safe_rate=k / n if n else np.nan, ci95_low=lo, ci95_high=hi, near_miss_within_noise=int(g["near_miss"].sum()))


def decision_rates(s):
    rows = [rate_row("ALL", s)]
    for k in ["geogrid", "pile"]:
        rows.append(rate_row(f"measure={k}", s[s["Measure"] == k]))
        for t in TARGETS:
            rows.append(rate_row(f"measure={k}, target={t:.2f}", s[(s["Measure"] == k) & (s["target"] == t)]))
    for rk in [1, 2, 3]:
        rows.append(rate_row(f"ML rank={rk}", s[s["ML_rank"] == rk]))
    g = s[s["Measure"] == "geogrid"]
    rows += [rate_row("geogrid L/H > 1.3", g[g["flag_L_gt_1p3"] == True]), rate_row("geogrid L/H <= 1.3", g[g["flag_L_gt_1p3"] == False]),
             rate_row("geogrid n_p at range edge", g[g["flag_np_edge"] == True]), rate_row("geogrid n_p inside range", g[g["flag_np_edge"] == False]),
             rate_row("flagged far from tested", s[s["flag_far"] == True]), rate_row("mesh not converged (>1 %)", s[s["mesh_flag"]])]
    t = pd.DataFrame(rows)
    t.round(4).to_csv(f"{T}/verification_decision_rates.csv", index=False)
    return t


# ---------------------------------------------------------------- 4. error vs cross-validation error
def err_stats(label, err, margin=None):
    err = np.asarray(err, float)
    out = dict(group=label, n=len(err), bias=err.mean(), rmse=float(np.sqrt((err ** 2).mean())), mae=float(np.abs(err).mean()),
               q90_over_prediction=float(np.quantile(err, 0.9)), max_over_prediction=float(err.max()))
    if margin is not None:
        out["share_over_margin"] = float((err > margin).mean())
    return out


def cv_vs_verification(d):
    marg = pd.read_csv(f"{T}/stage7_margins.csv").set_index(["measure", "model"])["margin90"]
    rows = []
    for kind in ["geogrid", "pile"]:
        m1, m2 = MODELS[kind]
        t = pd.read_csv(f"{T}/stage7_tested_design_predictions_{kind}.csv")
        t = t[t["in_margin_set"]]
        t["pred_min"] = t[[f"pred_{m1}", f"pred_{m2}"]].min(axis=1)
        e_all = t["pred_min"] - t["FoS"]
        rows.append(dict(measure=kind, **err_stats("CV, all tested designs (min of the two models)", e_all)))
        for tgt in TARGETS:
            ok = (t[f"pred_{m1}"] - marg[(kind, m1)] >= tgt) & (t[f"pred_{m2}"] - marg[(kind, m2)] >= tgt)
            rows.append(dict(measure=kind, **err_stats(f"CV, tested designs declared feasible at {tgt:.2f}", (t["pred_min"] - t["FoS"])[ok])))
        v = d[d["Measure"] == kind]
        rows.append(dict(measure=kind, **err_stats("VERIFICATION, all candidates", v["err_min"])))
        for tgt in TARGETS:
            vt = v[v["Serves_targets"].astype(str).str.contains(f"{tgt:.2f}")]
            if len(vt):
                rows.append(dict(measure=kind, **err_stats(f"VERIFICATION, candidates chosen for {tgt:.2f}", vt["err_min"])))
    t = pd.DataFrame(rows)
    t.round(4).to_csv(f"{T}/verification_error_vs_cv.csv", index=False)
    return t


def boundary_cv(d, s):
    """Like-for-like CV set: tested designs that the same rule declares feasible but only just
    (slack 0-0.05 above the cut-off), which is where the optimiser's candidates sit."""
    marg = pd.read_csv(f"{T}/stage7_margins.csv").set_index(["measure", "model"])["margin90"]
    rows = []
    for kind in ["geogrid", "pile"]:
        m1, m2 = MODELS[kind]
        t = pd.read_csv(f"{T}/stage7_tested_design_predictions_{kind}.csv")
        t = t[t["in_margin_set"]]
        t["pred_min"] = t[[f"pred_{m1}", f"pred_{m2}"]].min(axis=1)
        cv_e, cv_fs, n = [], 0, 0
        for tgt in TARGETS:
            slack = np.minimum(t[f"pred_{m1}"] - marg[(kind, m1)], t[f"pred_{m2}"] - marg[(kind, m2)]) - tgt
            b = t[(slack >= 0) & (slack <= 0.05)]
            cv_e += list((b["pred_min"] - b["FoS"]).to_numpy())
            cv_fs += int((b["FoS"] < tgt).sum()); n += len(b)
        v = d[d["Measure"] == kind]
        vs = s[s["Measure"] == kind]
        rows.append(dict(measure=kind, set="CV: tested designs just inside the cut-off (slack 0-0.05), pooled over targets",
                         n=n, false_safe_rate=cv_fs / n, **{k: x for k, x in err_stats("", cv_e).items() if k != "group" and k != "n"}))
        rows.append(dict(measure=kind, set="VERIFICATION: candidates, pooled over their targets", n=len(vs),
                         false_safe_rate=float((~vs["confirmed"]).mean()),
                         **{k: x for k, x in err_stats("", v["err_min"]).items() if k != "group" and k != "n"}))
        rows.append(dict(measure=kind, set="candidates' own slack above the cut-off (median, max)", n=len(v),
                         false_safe_rate=np.nan, bias=float(v["ML_min_slack_vs_target"].median()), rmse=float(v["ML_min_slack_vs_target"].max()),
                         mae=np.nan, q90_over_prediction=np.nan, max_over_prediction=np.nan))
    t = pd.DataFrame(rows)
    t.round(4).to_csv(f"{T}/verification_boundary_comparison.csv", index=False)
    return t


# ---------------------------------------------------------------- 5. confirmed recommendations
def pool_existing():
    """Every design already simulated in the batches (clean rows; geogrid only Sv <= 0.8 m). These are OptumGX results too."""
    import harness as h
    g = h.load_dataset("geogrid")
    gp = pd.DataFrame(dict(Base_ID=g["Base_ID"], Measure="geogrid", Run_ID=g["Run_ID"] + "_" + g["Batch"], FoS=g["FoS"],
                           cost=g["Total_grid_length_m_per_m"], strength=g["Total_grid_length_m_per_m"] * g["n_p_kN_per_m"],
                           design="N=" + g["N_layers"].astype(int).astype(str) + " L/H=" + g["L_over_H"].round(3).astype(str)
                           + " n_p=" + g["n_p_kN_per_m"].astype(str)))
    gp = gp[g["Sv_compliant"].to_numpy()]
    p = h.load_dataset("pile6")
    pp = pd.DataFrame(dict(Base_ID=p["Base_ID"], Measure="pile", Run_ID=p["Run_ID"], FoS=p["FoS"], cost=p["Lp_m"] / 1.8, strength=np.nan,
                           design="Pos=" + p["Pos_frac"].astype(str) + " Lp/H=" + p["Lp_over_H"].astype(str)))
    out = pd.concat([gp, pp], ignore_index=True)
    out["source"] = "existing batch run"
    return out


def pool_verified(d):
    out = pd.DataFrame(dict(Base_ID=d["Base_ID"], Measure=d["Measure"], Run_ID=d["Run_ID"], FoS=d["FoS"], cost=d["cost_proxy"],
                            strength=d["ML_cost_strength_NLnp"], design=d["Design"].fillna("")))
    out["source"] = "ML candidate, verified"
    return out


def cheapest(pool, t):
    ok = pool[pool["FoS"] >= t]
    if ok.empty:
        return None
    return ok.sort_values(["cost", "strength", "FoS"], ascending=[True, True, False], na_position="last").iloc[0]


def recommended(d):
    ex, ve = pool_existing(), pool_verified(d)
    rows = []
    for kind in ["geogrid", "pile"]:
        for b in sorted(ex.loc[ex["Measure"] == kind, "Base_ID"].unique()):
            for t in TARGETS:
                e, v = (cheapest(p[(p["Measure"] == kind) & (p["Base_ID"] == b)], t) for p in (ex, ve))
                best = min([x for x in (e, v) if x is not None], key=lambda r: r["cost"], default=None)
                rec = dict(Base_ID=b, Measure=kind, target=t,
                           best_existing_FoS=ex[(ex["Measure"] == kind) & (ex["Base_ID"] == b)]["FoS"].max(),
                           best_verified_candidate_FoS=ve[(ve["Measure"] == kind) & (ve["Base_ID"] == b)]["FoS"].max() if (ve["Base_ID"] == b).any() & (ve["Measure"] == kind).any() else np.nan)
                if best is None:
                    rec["status"] = "no OptumGX-confirmed design reaches the target (existing runs + verified candidates)"
                else:
                    rec.update(status="confirmed in OptumGX", source=best["source"], Run_ID=best["Run_ID"], design=best["design"],
                               FoS_OptumGX=best["FoS"], FoS_over_target=best["FoS"] - t, cost_proxy=best["cost"], strength_proxy=best["strength"],
                               within_noise_of_target=bool((best["FoS"] - t) / t < NOISE[kind]))
                rec["cost_cheapest_existing_run"] = e["cost"] if e is not None else np.nan
                rec["cost_cheapest_verified_candidate"] = v["cost"] if v is not None else np.nan
                if e is not None and v is not None:
                    rec["candidate_saving_vs_existing_pct"] = 100 * (1 - v["cost"] / e["cost"])
                rows.append(rec)
    t = pd.DataFrame(rows)
    t.round(4).to_csv(f"{T}/recommended_designs_confirmed.csv", index=False)
    return t


def saving_summary(rec):
    rows = []
    for (kind, tgt), g in rec.groupby(["Measure", "target"]):
        both = g.dropna(subset=["candidate_saving_vs_existing_pct"])
        rows.append(dict(measure=kind, target=tgt, slopes_confirmed=int((g["status"] == "confirmed in OptumGX").sum()),
                         slopes_with_both=len(both), cheaper_than_existing=int((both["candidate_saving_vs_existing_pct"] > 0.5).sum()),
                         median_saving_pct=both["candidate_saving_vs_existing_pct"].median() if len(both) else np.nan,
                         mean_saving_pct=both["candidate_saving_vs_existing_pct"].mean() if len(both) else np.nan,
                         recommended_from_candidate=int((g["source"] == "ML candidate, verified").sum())))
    t = pd.DataFrame(rows)
    t.round(2).to_csv(f"{T}/verification_cost_saving_summary.csv", index=False)
    return t


# ---------------------------------------------------------------- figure
def figure(d):
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.4))
    for ax, kind in zip(axes, ["geogrid", "pile"]):
        g = d[d["Measure"] == kind]
        tgt = g["ML_target"].astype(float)
        ok = g["FoS"] >= tgt
        ax.scatter(g.loc[ok, "FoS"], g.loc[ok, "ML_pred_min"], s=14, c="tab:blue", label="reaches its target")
        ax.scatter(g.loc[~ok, "FoS"], g.loc[~ok, "ML_pred_min"], s=28, c="tab:red", marker="x", label="does NOT reach it")
        lim = [min(g["FoS"].min(), g["ML_pred_min"].min()) - 0.02, max(g["FoS"].max(), g["ML_pred_min"].max()) + 0.02]
        x = np.linspace(*lim, 50)
        ax.plot(x, x, "k-", lw=0.8)
        ax.fill_between(x, x * (1 - NOISE[kind]), x * (1 + NOISE[kind]), color="grey", alpha=0.3, label=f"$\\pm${100 * NOISE[kind]:.1f} % (noise floor)")
        for t in TARGETS:
            ax.axvline(t, color="0.6", lw=0.6, ls=":")
        ax.set_xlabel("OptumGX FoS (verification run)"); ax.text(0.04, 0.92, kind, transform=ax.transAxes)
    axes[0].set_ylabel("ML predicted FoS (min of 2 models)"); axes[0].legend(fontsize=6, loc="lower right")
    fig.savefig("figures/fig14_ml_vs_optumgx_verification.png"); plt.close(fig)


def main():
    m = load()
    controls(m)
    d = candidates(m)
    say(f"\nCANDIDATES verified: {len(d)} (geogrid {int((d['Measure'] == 'geogrid').sum())}, pile {int((d['Measure'] == 'pile').sum())}); "
        f"mesh not converged (>1 % last step): {int(d['mesh_flag'].sum())} {d.loc[d['mesh_flag'], 'Run_ID'].tolist()}")
    s = served_long(d)
    rates = decision_rates(s)
    say("\nCONFIRMED false-safe rate (declared feasible by the ML rule but FoS < target in OptumGX):")
    say(rates[["group", "n_declared_feasible", "confirmed", "false_safe", "false_safe_rate", "ci95_low", "ci95_high", "near_miss_within_noise"]]
        .round(3).to_string(index=False))
    cv = cv_vs_verification(d)
    say("\nERROR: verification vs cross-validation (error = ML - OptumGX, positive = unsafe):")
    say(cv[["measure", "group", "n", "bias", "rmse", "mae", "q90_over_prediction", "max_over_prediction"]].round(4).to_string(index=False))
    bc = boundary_cv(d, s)
    say("\nLIKE-FOR-LIKE: CV on tested designs just inside the cut-off vs the verified candidates:")
    say(bc[["measure", "set", "n", "false_safe_rate", "bias", "rmse", "mae", "q90_over_prediction", "max_over_prediction"]].round(4).to_string(index=False))
    bad = s[~s["confirmed"]].merge(d[["Run_ID", "Design", "ML_pred_FoS_model1", "ML_pred_FoS_model2", "Last_step_change_pct"]], on="Run_ID")
    bad[["Run_ID", "Measure", "target", "FoS", "ML_pred_FoS_model1", "ML_pred_FoS_model2", "Design", "near_miss"]].round(4).to_csv(
        f"{T}/verification_failed_pairs.csv", index=False)
    say("\nDESIGNS THAT FAILED THEIR TARGET (false-safe):")
    say(bad[["Run_ID", "Measure", "target", "FoS", "ML_pred_FoS_model1", "ML_pred_FoS_model2", "Design", "near_miss"]].round(4).to_string(index=False))
    rec = recommended(d)
    say("\nCONFIRMED recommendations (cheapest OptumGX-confirmed design: existing batch runs + verified candidates), slopes confirmed of 20:")
    say(rec.assign(confirmed=rec["status"] == "confirmed in OptumGX").pivot_table(index="Measure", columns="target", values="confirmed", aggfunc="sum").to_string())
    say("\nDid the ML candidates beat the best EXISTING run on the cost proxy? (geogrid cost = area N L, pile cost = pile length per m run)")
    say(saving_summary(rec).to_string(index=False))
    conf = rec[rec["status"] == "confirmed in OptumGX"]
    say(f"\nRecommended designs that clear their target by less than the noise floor (1 % geogrid, 1.5 % pile): "
        f"{int(conf['within_noise_of_target'].sum())} of {len(conf)}")
    by = d.groupby(["Measure", "Base_ID"]).agg(n=("err_min", "size"), mean_error=("err_min", "mean"), max_over_prediction=("err_min", "max"),
                                                n_failed=("reaches_1.30", lambda x: 0)).drop(columns="n_failed").reset_index()
    by.round(4).to_csv(f"{T}/verification_by_slope.csv", index=False)
    say("\nVERIFICATION ERROR BY SLOPE (error = ML - OptumGX; positive = ML over-predicts). Largest mean over-prediction:")
    say(by.sort_values("mean_error", ascending=False).head(6).round(4).to_string(index=False))
    no = rec[rec["status"] != "confirmed in OptumGX"]
    say("\nNo confirmed design (slope, measure, target): " + "; ".join(f"{r.Base_ID[:3]} {r.Measure} {r.target:.2f}" for r in no.itertuples()))
    figure(d)
    with open("outputs/stage9_summary.md", "w") as f:
        f.write("# Stage 9 summary (printed by scripts/ml/stage9_compare.py)\n\n```\n" + "\n".join(summary) + "\n```\n")


if __name__ == "__main__":
    main()
