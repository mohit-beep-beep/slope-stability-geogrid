# ==========================================================
# stage7_optimise.py - Stage 7: cheapest feasible design per slope (CANDIDATES, not results)
#
# For each slope S01-S20 and each measure (geogrid, single pile row):
#   1. refit the models WITHOUT that slope (so predictions are for a genuinely new slope);
#      hyper-parameters tuned inside the training slopes only
#   2. FoS0 fed to the models is model C's prediction (soil held out), not the true FoS0
#   3. predict a dense candidate grid inside the tested ranges
#   4. margin = 90 % one-sided quantile of over-prediction on the tested designs of the held-out slopes
#      (includes the FoS0 error). A design is feasible only if BOTH models (monotonic/plain HGB and
#      ExtraTrees) predict FoS >= target + that model's margin.
#   5. cost: geogrid area N*L (m2 per m run) and strength N*L*n_p (Pareto front of both);
#      pile length per m run = Lp / 1.8 m. Quantity proxies only, no prices.
# Everything here is an ML candidate. Stage 8 lists them for OptumGX re-checking.
# Run from the project folder:   python scripts/ml/stage7_optimise.py
# ==========================================================

import itertools
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

import harness as h
import stage3_geogrid as s3
import stage4_pile as s4
import stage5_unreinforced as s5

T, N_JOBS = "outputs/tables", 8
TARGETS = [1.30, 1.40, 1.50]
PILE_SPACING = 1.8
FAR_GEOGRID, FAR_PILE = 0.30, 0.15       # nearest-tested-design distance (design space scaled to 0-1) above which a design is flagged
os.makedirs("figures", exist_ok=True)


# ---------------------------------------------------------------- candidates
def slope_table(d):
    return d.groupby("Base_ID")[["H_m", "Beta_deg", "c_kPa", "phi_deg", "gamma_kN_m3"]].first()


def add_slope_features(df):
    gh = df["gamma_kN_m3"] * df["H_m"]
    df["c_over_gH"] = df["c_kPa"] / gh
    df["tan_phi"] = np.tan(np.radians(df["phi_deg"]))
    df["tan_beta"] = np.tan(np.radians(df["Beta_deg"]))
    return gh


def geogrid_candidates(s, fos0):
    H = s["H_m"]
    ns = range(int(np.ceil(H / 0.8 - 1e-9)), int(np.floor(H / 0.4 + 1e-9)) + 1)          # Sv = H/N in 0.4-0.8 m
    g = pd.DataFrame(list(itertools.product(ns, np.round(np.arange(0.5, 1.5001, 0.05), 2), np.arange(10.0, 80.1, 10.0))),
                     columns=["N_layers", "L_over_H", "n_p_kN_per_m"])
    for k, v in s.items():
        g[k] = v
    gh = add_slope_features(g)
    g["Sv_m"] = H / g["N_layers"]
    g["Sv_over_H"] = 1.0 / g["N_layers"]
    g["np_over_gH"] = g["n_p_kN_per_m"] / gh
    g["N_np_over_gH"] = g["N_layers"] * g["n_p_kN_per_m"] / gh
    g["N_L_over_H"] = g["N_layers"] * g["L_over_H"]
    g["FoS_unreinforced"] = fos0
    g["L_m"] = g["L_over_H"] * H
    g["area_m2_per_m"] = g["N_layers"] * g["L_m"]
    g["strength_NLnp"] = g["area_m2_per_m"] * g["n_p_kN_per_m"]
    return g


def pile_candidates(s, fos0):
    g = pd.DataFrame(list(itertools.product(np.round(np.arange(0.1, 0.9001, 0.05), 2), np.arange(0.5, 1.5001, 0.125))),
                     columns=["Pos_frac", "Lp_over_H"])
    for k, v in s.items():
        g[k] = v
    add_slope_features(g)
    g["Pos_sq"], g["Pos_x_Lp"] = g["Pos_frac"] ** 2, g["Pos_frac"] * g["Lp_over_H"]
    g["FoS_unreinforced"] = fos0
    g["Lp_m"] = g["Lp_over_H"] * s["H_m"]
    g["pile_length_m_per_m_run"] = g["Lp_m"] / PILE_SPACING
    return g


def nearest_tested(cands, tested, cols, scales):
    c = cands[cols].to_numpy(float) / scales
    t = tested[cols].to_numpy(float) / scales
    return np.sqrt(((c[:, None, :] - t[None, :, :]) ** 2).sum(axis=2)).min(axis=1)


# ---------------------------------------------------------------- leave-one-slope-out fits
def _slope_job(sp, feats, X, y, groups, b, tested_X, fos0c, cand_X, seed=0):
    tr = groups != b
    m = h.seeded_clone(sp["est"], seed)
    if sp["tuning"]:
        m.set_params(**h.tune_inside_fold(m, X[tr], y[tr], groups[tr], sp["tuning"], seed))
    m.fit(X[tr], y[tr])
    return b, m.predict(tested_X) * fos0c, m.predict(cand_X) * fos0c


def run_kind(kind, d, feats, spec_funcs, cands, fos0c):
    """Returns tested predictions (aligned with d) and candidate predictions per model."""
    X, y = d[feats].to_numpy(float), h.make_target(d, "ratio")
    groups = d["Base_ID"].to_numpy()
    out = {}
    for model, specs in spec_funcs.items():
        sp = specs(feats)[model]
        jobs = []
        for b in cands:
            te = groups == b
            tX = d.loc[te, feats].copy()
            tX["FoS_unreinforced"] = fos0c[b]                      # deployment: model C's FoS0, not the true value
            jobs.append(delayed(_slope_job)(sp, feats, X, y, groups, b, tX.to_numpy(float), fos0c[b],
                                            cands[b][feats].to_numpy(float)))
        res = Parallel(n_jobs=N_JOBS)(jobs)
        tested = np.full(len(d), np.nan)
        for b, pt, pc in res:
            tested[groups == b] = pt
        out[model] = dict(tested=tested, cand={b: pc for b, _, pc in res})
        print(kind, model, "done", flush=True)
    return out


# ---------------------------------------------------------------- selection
def pareto(df, cols):
    s = df.sort_values(cols).reset_index(drop=True)
    keep, best = [], np.inf
    for i, r in s.iterrows():
        if r[cols[1]] < best - 1e-12:
            keep.append(i)
            best = r[cols[1]]
    return s.loc[keep]


def select(kind, b, tgt, cands, preds, margins, tested_b):
    c = cands.copy()
    slack = []
    for m, p in preds.items():
        c[f"pred_{m}"] = p
        c[f"slack_{m}"] = p - margins[m] - tgt                   # >= 0 means this model says feasible
        slack.append(c[f"slack_{m}"])
    c["min_slack"] = np.minimum.reduce(slack)
    c["feasible"] = c["min_slack"] >= 0
    far = FAR_GEOGRID if kind == "geogrid" else FAR_PILE
    if kind == "geogrid":
        cols, sc = ["N_layers", "L_over_H", "n_p_kN_per_m"], np.array([16.0, 1.0, 70.0])
    else:
        cols, sc = ["Pos_frac", "Lp_over_H"], np.array([0.8, 1.0])
    c["nearest_tested_dist"] = nearest_tested(c, tested_b, cols, sc)
    c["flag_far_from_tested"] = c["nearest_tested_dist"] > far
    if kind == "geogrid":
        c["flag_L_over_H_gt_1.3"] = c["L_over_H"] > 1.3
        c["flag_np_at_range_edge"] = c["n_p_kN_per_m"].isin([10.0, 80.0])
    return c


def top3_and_front(kind, c):
    f = c[c["feasible"]]
    if f.empty:
        return f, f
    if kind == "geogrid":
        top = f.sort_values(["area_m2_per_m", "strength_NLnp", "N_layers"]).drop_duplicates(["N_layers", "L_over_H"]).head(3)
        return top, pareto(f, ["area_m2_per_m", "strength_NLnp"])
    top = f.sort_values(["pile_length_m_per_m_run", "min_slack"], ascending=[True, False]).head(3)
    return top, top


def decision_check(kind, d, tested, margins, mask, rows):
    """On the tested designs: among those declared feasible, how many really reach the target?"""
    y = d["FoS"].to_numpy()
    for tgt in TARGETS:
        ok = np.logical_and.reduce([tested[m] - margins[m] >= tgt for m in tested]) & mask
        truth = (y >= tgt) & mask
        rows.append(dict(measure=kind, target=tgt, n_tested=int(mask.sum()), n_truly_feasible=int(truth.sum()),
                         n_declared_feasible=int(ok.sum()), declared_and_truly=int((ok & truth).sum()),
                         false_safe_declared=int((ok & ~truth).sum()),
                         false_safe_share_of_declared=float((ok & ~truth).sum() / ok.sum()) if ok.sum() else np.nan,
                         share_of_true_feasible_found=float((ok & truth).sum() / truth.sum()) if truth.sum() else np.nan))


# ---------------------------------------------------------------- main
def load_fos0c():
    p = pd.read_csv(f"{T}/cv_predictions_slope625.csv")
    f0 = s5.fos0_for_slopes(s5.mean_pred(p, "soil", "phys", "ridge_quadratic"))
    return f0.set_index("Base_ID")["FoS0_modelC"].to_dict(), f0


def optimise(kind, d, feats, make_cands, spec_funcs, fos0c, margin_mask, out_rows, decision_rows, cost_cols):
    slopes = slope_table(d)
    dom = h.domain_ranges(d)
    for b, s in slopes.iterrows():
        assert h.in_domain(s, dom), f"{b} outside the applicability domain"
    cands = {b: make_cands(s.to_dict(), fos0c[b]) for b, s in slopes.iterrows()}
    res = run_kind(kind, d, feats, spec_funcs, cands, fos0c)
    margins = {}
    for m, r in res.items():
        resid = r["tested"][margin_mask] - d["FoS"].to_numpy()[margin_mask]
        margins[m] = h.error_margin(d["FoS"].to_numpy()[margin_mask], r["tested"][margin_mask])
    print(kind, "margins (90 % over-prediction, FoS0 error included):", {k: round(v, 4) for k, v in margins.items()})
    decision_check(kind, d, {m: r["tested"] for m, r in res.items()}, margins, margin_mask, decision_rows)
    design_cols = ["N_layers", "L_over_H", "n_p_kN_per_m"] if kind == "geogrid" else ["Pos_frac", "Lp_over_H"]
    tested_df = d[["Base_ID", "FoS"] + design_cols].copy()            # saved for Stage 9 (CV error vs verification error)
    tested_df.insert(0, "measure", kind)
    tested_df["in_margin_set"] = margin_mask
    for m, r in res.items():
        tested_df[f"pred_{m}"] = r["tested"]
    fronts, summary = [], []
    for b in slopes.index:
        tb = d[(d["Base_ID"] == b) & (margin_mask if kind == "geogrid" else True)]
        for tgt in TARGETS:
            c = select(kind, b, tgt, cands[b], {m: r["cand"][b] for m, r in res.items()}, margins, tb)
            top, front = top3_and_front(kind, c)
            best_cons = float(c["min_slack"].max() + tgt)
            summary.append(dict(measure=kind, Base_ID=b, target=tgt, n_candidates=len(c), n_feasible=int(c["feasible"].sum()),
                                status="feasible" if len(top) else "not achievable with this measure in the tested range",
                                best_conservative_pred_FoS=best_cons,
                                data_max_tested_FoS=float(tb["FoS"].max()), data_has_feasible_tested=bool((tb["FoS"] >= tgt).any()),
                                **{f"min_{k}": (float(c.loc[c['feasible'], k].min()) if c["feasible"].any() else np.nan) for k in cost_cols}))
            for rank, (_, r) in enumerate(top.iterrows(), 1):
                out_rows.append(dict(measure=kind, Base_ID=b, target=tgt, rank=rank, **r.to_dict()))
            if kind == "geogrid" and len(front):
                fronts.append(front.assign(Base_ID=b, target=tgt))
    return pd.DataFrame(summary), (pd.concat(fronts) if fronts else pd.DataFrame()), margins, tested_df


def main():
    fos0c, f0tab = load_fos0c()
    f0tab.round(4).to_csv(f"{T}/stage7_fos0_from_modelC.csv", index=False)
    out_rows, dec_rows, margin_rows = [], [], []

    dg = h.load_dataset("geogrid")
    fg = h.feature_list("geogrid", True)
    sg, fr, mg, tg = optimise("geogrid", dg, fg, geogrid_candidates, {"hgb_monotonic": s3.specs, "extratrees": s3.specs}, fos0c,
                          dg["Sv_compliant"].to_numpy(bool), out_rows, dec_rows,
                          ["area_m2_per_m", "strength_NLnp"])
    og = pd.DataFrame([r for r in out_rows if r["measure"] == "geogrid"])
    og.round(4).to_csv(f"{T}/optimal_designs_geogrid.csv", index=False)
    fr.round(4).to_csv(f"{T}/pareto_geogrid.csv", index=False)
    margin_rows += [dict(measure="geogrid", model=k, margin90=v, rows_used="Sv<=0.8 tested designs, 20 slopes") for k, v in mg.items()]

    dp = h.load_dataset("pile6")
    fp = h.feature_list("pile6", True)
    sp_, _, mp, tp = optimise("pile", dp, fp, pile_candidates, {"hgb": s4.specs, "extratrees": s4.specs}, fos0c,
                              np.ones(len(dp), bool), out_rows, dec_rows, ["pile_length_m_per_m_run"])
    tg.round(5).to_csv(f"{T}/stage7_tested_design_predictions_geogrid.csv", index=False)
    tp.round(5).to_csv(f"{T}/stage7_tested_design_predictions_pile.csv", index=False)
    op = pd.DataFrame([r for r in out_rows if r["measure"] == "pile"])
    op.round(4).to_csv(f"{T}/optimal_designs_pile.csv", index=False)
    margin_rows += [dict(measure="pile", model=k, margin90=v, rows_used="all clean tested designs, 20 slopes") for k, v in mp.items()]

    pd.DataFrame(margin_rows).round(4).to_csv(f"{T}/stage7_margins.csv", index=False)
    pd.DataFrame(dec_rows).round(4).to_csv(f"{T}/decision_check_tested_designs.csv", index=False)
    summ = pd.concat([sg, sp_])
    summ.round(4).to_csv(f"{T}/not_achievable_and_feasibility.csv", index=False)
    compare(sg, sp_)
    figures(og, op, fr, summ)
    report(summ, pd.DataFrame(dec_rows), og, op)


def compare(sg, sp_):
    g = sg.rename(columns={"status": "geogrid_status", "min_area_m2_per_m": "geogrid_min_area_m2_per_m",
                           "min_strength_NLnp": "geogrid_min_strength_NLnp"})
    p = sp_.rename(columns={"status": "pile_status", "min_pile_length_m_per_m_run": "pile_min_length_m_per_m_run"})
    m = g[["Base_ID", "target", "geogrid_status", "geogrid_min_area_m2_per_m", "geogrid_min_strength_NLnp"]].merge(
        p[["Base_ID", "target", "pile_status", "pile_min_length_m_per_m_run"]], on=["Base_ID", "target"])
    m["both_feasible"] = (m["geogrid_status"] == "feasible") & (m["pile_status"] == "feasible")
    m["note"] = np.where(m["both_feasible"], "quantity proxies (m2/m of grid vs m/m of pile) are not directly comparable in cost", "")
    m.round(4).to_csv(f"{T}/measure_comparison.csv", index=False)


def figures(og, op, fr, summ):
    f = fr[fr["target"] == 1.30]
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.1))
    for i, (b, g) in enumerate(f.groupby("Base_ID")):
        axes[0].plot(g["area_m2_per_m"], g["strength_NLnp"], marker="o", ms=2.5, lw=0.9, color=plt.cm.tab20(i % 20), label=b[:3])
    axes[0].set_xlabel("Geogrid area N L (m$^2$ per m run)"); axes[0].set_ylabel("N L $n_p$ (kN$\\cdot$m per m run)")
    axes[0].legend(fontsize=5, ncol=3, title="Slope", title_fontsize=6)
    for tgt, mk in zip(TARGETS, ["o", "s", "^"]):
        t = op[(op["target"] == tgt) & (op["rank"] == 1)]
        axes[1].scatter(t["Base_ID"].str[1:3].astype(int), t["Pos_frac"], marker=mk, s=18, label=f"{tgt:.2f}")
    axes[1].set_xlabel("Slope number (S01-S20)"); axes[1].set_ylabel("Cheapest feasible pile position")
    axes[1].set_xticks(range(1, 21, 2)); axes[1].set_ylim(0, 1); axes[1].legend(title="Target FoS", fontsize=6, title_fontsize=6)
    fig.savefig("figures/fig13_pareto_geogrid_and_pile_positions.png", dpi=300, bbox_inches="tight"); plt.close(fig)


def report(summ, dec, og, op):
    print("\nfeasible slopes (of 20) by measure and target:")
    print(summ.assign(ok=summ["status"] == "feasible").pivot_table(index="measure", columns="target", values="ok", aggfunc="sum").to_string())
    mism = summ[(summ["status"] == "feasible") & ~summ["data_has_feasible_tested"]]
    print("\nML says feasible but no TESTED design reached the target:", mism[["measure", "Base_ID", "target"]].values.tolist())
    miss = summ[(summ["status"] != "feasible") & summ["data_has_feasible_tested"]]
    print("ML says not achievable although a tested design reached it:", miss[["measure", "Base_ID", "target"]].values.tolist())
    print("\ndecision check on the tested designs:\n", dec.round(3).to_string(index=False))
    print("\ngeogrid rank-1 designs: share with L/H > 1.3:", round(float(og[og['rank'] == 1]['flag_L_over_H_gt_1.3'].mean()), 2),
          "| n_p at range edge:", round(float(og[og['rank'] == 1]['flag_np_at_range_edge'].mean()), 2),
          "| far from tested:", round(float(og[og['rank'] == 1]['flag_far_from_tested'].mean()), 2))
    print("pile rank-1 designs far from tested:", round(float(op[op['rank'] == 1]['flag_far_from_tested'].mean()), 2))


if __name__ == "__main__":
    main()
