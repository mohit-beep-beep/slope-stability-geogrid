# ==========================================================
# stage4_pile.py - Stage 4: pile surrogate models (B), grouped CV
#
# Same model set, variants and protocol as Stage 3 (re-uses its helpers), on pile6_clean.csv.
# Differences from the geogrid stage:
#   * features are Pos_frac, Lp/H, Pos^2, Pos x Lp plus the slope inputs
#   * no monotonic constraint (Stage 1: a longer pile lowered FoS beyond noise in 10 of 695 steps),
#     so the gradient-boosting model is called "hgb"
#   * a sensitivity run on all 900 reinforced rows (895 clean + 25 mesh-unstable)
#   * position-wise error analysis and "regret" of the model's top-ranked design
# Stages: loso | rkfold | sens | gap | report | all
# Run from the project folder:   python scripts/ml/stage4_pile.py all
# ==========================================================

import os
import sys
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import harness as h
import stage3_geogrid as s3        # sets one-thread env vars and plot style

NAME, NOISE, N_JOBS, T = "pile6", h.NOISE_FLOOR["pile"], 8, "outputs/tables"
VARIANTS, BASELINES = s3.VARIANTS, s3.BASELINES


def specs(features):
    s = s3.specs(features)
    s["hgb"] = s.pop("hgb_monotonic")          # no pile feature is constrained, so this is plain HGB
    return s


def metric_rows(d, pred, scheme, variant, model, seed, time_s):
    subsets = [("all", np.ones(len(d), bool))]
    if (~d["Use_for_training"]).any():
        clean = d["Use_for_training"].to_numpy(bool)
        subsets += [("clean", clean), ("unstable", ~clean)]
    rows = []
    for subset, mask in subsets:
        y = d["FoS"].to_numpy()[mask]
        m = h.evaluate(y, pred[mask], NOISE)
        m["margin90"] = h.error_margin(y, pred[mask])
        rows.append(dict(scheme=scheme, variant=variant, model=model, seed=seed, subset=subset,
                         n=int(mask.sum()), cv_wall_s=time_s, **m))
    return rows


def run_scheme(scheme, use_all=False):
    d = h.load_dataset(NAME, use_all=use_all)
    tag = f"{scheme}_all900" if use_all else scheme
    runs, preds = [], []
    for variant, (fos0, target) in VARIANTS.items():
        feats = h.feature_list(NAME, fos0)
        for model, sp in specs(feats).items():
            seeds = h.SEEDS if (sp["stochastic"] or scheme == "rkfold") else [0]
            for s in seeds:
                out = h.run_cv(sp["est"], d, feats, scheme, seed=s, target=target, tuning=sp["tuning"], n_jobs=N_JOBS)
                new = metric_rows(d, out["pred"], tag, variant, model, s, out["time_s"])
                runs += new
                preds.append(pd.DataFrame({"row": np.arange(len(d)), "scheme": tag, "variant": variant,
                                           "model": model, "seed": s, "y_pred": out["pred"].round(5)}))
                print(f"{tag:12s} {variant:11s} {model:17s} seed{s} RMSE {new[0]['rmse']:.4f} R2 {new[0]['r2']:.3f} "
                      f"({out['time_s']:.0f}s)", flush=True)
    pd.DataFrame(runs).to_csv(f"{T}/runs_pile_{tag}.csv", index=False)
    info = d[["Run_ID", "Base_ID", "FoS", "FoS_unreinforced", "Use_for_training", "Pos_frac", "Lp_over_H"]]
    p = pd.concat(preds).merge(info.rename(columns={"FoS": "y_true"}).reset_index(names="row"), on="row")
    p.drop(columns="row").to_csv(f"{T}/cv_predictions_pile_{tag}.csv", index=False)


def gap():
    from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
    d = h.load_dataset(NAME)
    feats = h.feature_list(NAME, True)
    X, y = d[feats].to_numpy(float), d["FoS"].to_numpy()
    models = {"ridge_quadratic": h.baselines()["ridge_quadratic"], "mlr": h.baselines()["mlr"],
              "extratrees_untuned": ExtraTreesRegressor(n_estimators=200, n_jobs=N_JOBS),
              "rf_untuned": RandomForestRegressor(n_estimators=100, n_jobs=N_JOBS)}
    rows = []
    for name, m in models.items():
        for s in h.SEEDS:
            protocols = {"grouped: leave-one-slope-out": h.make_splits(d, "loso"),
                         "grouped: repeated 5-fold by slope": h.make_splits(d, "rkfold", s),
                         "WRONG: random 5-fold on rows": h.random_row_splits(len(d), 5, s),
                         "WRONG: random 80/20 on rows": s3.random_8020(len(d), s)}
            for proto, sp in protocols.items():
                p = s3.fit_predict(m, X, y, sp, s)
                mask = ~np.isnan(p)
                r = h.evaluate(y[mask], p[mask], NOISE, targets=[1.30])
                rows.append(dict(model=name, protocol=proto, seed=s, rmse=r["rmse"], r2=r["r2"],
                                 false_safe_rate_130=r["false_safe_rate_1.30"]))
            print("gap", name, "seed", s, flush=True)
    pd.DataFrame(rows).to_csv(f"{T}/wrong_protocol_gap_pile.csv", index=False)


# ---------------------------------------------------------------- position-wise analysis
def mean_predictions(best, tag="loso"):
    """Out-of-fold predictions of the best model per variant, averaged over seeds, one row per run."""
    p = pd.read_csv(f"{T}/cv_predictions_pile_{tag}.csv")
    out = {}
    for variant, model in best.items():
        q = p[(p["variant"] == variant) & (p["model"] == model)]
        out[variant] = q.groupby("Run_ID").agg(y_pred=("y_pred", "mean"), y_true=("y_true", "first"),
                                               Base_ID=("Base_ID", "first"), fos0=("FoS_unreinforced", "first"),
                                               Pos_frac=("Pos_frac", "first"), Lp_over_H=("Lp_over_H", "first")
                                               ).reset_index()
    return out


def _err(g):
    r = g["y_pred"] - g["y_true"]
    return pd.Series({"n": len(g), "rmse": np.sqrt((r ** 2).mean()), "bias": r.mean()})


def error_breakdown(q, variant, model):
    q = q.copy()
    q["pos_best"] = q.groupby("Base_ID")["y_true"].transform(lambda s: q.loc[s.idxmax(), "Pos_frac"])
    q["dist_to_peak"] = (q["Pos_frac"] - q["pos_best"]).abs().round(2).clip(upper=0.3)
    q["gain"] = pd.cut(q["y_true"] / q["fos0"] - 1, [-1, 0.015, 0.05, 0.15, 10],
                       labels=["<1.5% (pile does ~nothing)", "1.5-5%", "5-15%", ">15%"])
    rows = []
    for by in ["Pos_frac", "Lp_over_H", "dist_to_peak", "gain"]:
        t = q.groupby(by, observed=True).apply(_err, include_groups=False).reset_index().rename(columns={by: "level"})
        t.insert(0, "by", by); t.insert(0, "model", model); t.insert(0, "variant", variant)
        rows.append(t)
    return pd.concat(rows)


def regret(q, variant, model):
    """For each held-out slope: is the model's top-ranked tested design the true best, and what is lost if not?"""
    rows = []
    for b, g in q.groupby("Base_ID"):
        it, ip = g["y_true"].idxmax(), g["y_pred"].idxmax()
        rows.append(dict(variant=variant, model=model, Base_ID=b, true_best_FoS=g.loc[it, "y_true"],
                         true_best_pos=g.loc[it, "Pos_frac"], true_best_Lp=g.loc[it, "Lp_over_H"],
                         pred_best_pos=g.loc[ip, "Pos_frac"], pred_best_Lp=g.loc[ip, "Lp_over_H"],
                         FoS_of_pred_best=g.loc[ip, "y_true"], regret=g.loc[it, "y_true"] - g.loc[ip, "y_true"],
                         same_design=bool(it == ip), position_within_0p1=abs(g.loc[ip, "Pos_frac"] - g.loc[it, "Pos_frac"]) < 0.11))
    return pd.DataFrame(rows)


def position_analysis(best):
    qs = mean_predictions(best)
    eb = pd.concat([error_breakdown(q, v, best[v]) for v, q in qs.items()])
    rg = pd.concat([regret(q, v, best[v]) for v, q in qs.items()])
    eb.round(4).to_csv(f"{T}/error_by_position_pile.csv", index=False)
    rg.round(4).to_csv(f"{T}/design_regret_pile.csv", index=False)
    for v, g in rg.groupby("variant"):
        print(f"regret {v} ({best[v]}): mean {g['regret'].mean():.3f}, max {g['regret'].max():.3f}, "
              f"same design {int(g['same_design'].sum())}/{len(g)}, position within 0.1: "
              f"{int(g['position_within_0p1'].sum())}/{len(g)}")
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.7))
    for v, g in eb.groupby("variant"):
        for ax, by in zip(axes, ["Pos_frac", "Lp_over_H", "dist_to_peak"]):
            s = g[g["by"] == by]
            ax.plot(s["level"].astype(float), s["rmse"], marker="o", ms=3, label=f"{v} ({best[v]})")
    for ax, lab in zip(axes, ["Pile position (0 = crest)", "$L_p/H$", "Distance from slope's best position"]):
        ax.set_xlabel(lab); ax.axhline(1.5 * NOISE, color="k", ls="--", lw=0.8)
    axes[0].set_ylabel("RMSE on FoS (leave-one-slope-out)"); axes[0].legend(fontsize=5.5)
    fig.savefig("figures/figS4_pile_error_vs_position.png"); plt.close(fig)


# ---------------------------------------------------------------- report
def fit_times():
    d = h.load_dataset(NAME)
    feats = h.feature_list(NAME, True)
    X, y = d[feats].to_numpy(float), d["FoS"].to_numpy()
    rows = []
    for name, sp in specs(feats).items():
        t0 = time.time()
        h.seeded_clone(sp["est"], 0).fit(X, y)
        rows.append(dict(model=name, single_fit_s_default_params=round(time.time() - t0, 3)))
    return pd.DataFrame(rows)


def mlr_equation():
    from sklearn.linear_model import LinearRegression
    from sklearn.preprocessing import StandardScaler
    d = h.load_dataset(NAME)
    out = []
    for variant, fos0 in [("nofos0", False), ("fos0", True)]:
        feats = h.feature_list(NAME, fos0)
        X, y = d[feats].to_numpy(float), d["FoS"].to_numpy()
        m, zs = LinearRegression().fit(X, y), LinearRegression().fit(StandardScaler().fit_transform(X), y)
        out.append(pd.DataFrame({"variant": variant, "feature": ["(intercept)"] + feats,
                                 "coefficient": [m.intercept_] + list(m.coef_),
                                 "std_coefficient": [zs.intercept_] + list(zs.coef_)}))
    pd.concat(out).round(5).to_csv(f"{T}/mlr_coefficients_pile.csv", index=False)


def fig_gap():
    g = pd.read_csv(f"{T}/wrong_protocol_gap_pile.csv")
    t = g.groupby(["model", "protocol"])["r2"].agg(["mean", "std"]).reset_index()
    fig, ax = plt.subplots(figsize=(7, 3.2))
    for i, p in enumerate(g["protocol"].unique()):
        s = t[t["protocol"] == p].set_index("model").loc[list(g["model"].unique())]
        ax.bar(np.arange(len(s)) + (i - 1.5) * 0.2, s["mean"], 0.2, yerr=s["std"].fillna(0), label=p,
               hatch="//" if p.startswith("WRONG") else None)
    ax.set_xticks(range(len(s))); ax.set_xticklabels(s.index, fontsize=8)
    ax.set_ylabel("R$^2$ on FoS"); ax.legend(fontsize=6.5, loc="lower right")
    fig.savefig("figures/fig07_wrong_vs_grouped_pile.png"); plt.close(fig)


def fig_pred_vs_true(best):
    qs = mean_predictions(best)
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.6), sharex=True, sharey=True)
    for ax, (v, q) in zip(axes, qs.items()):
        ax.scatter(q["y_true"], q["y_pred"], s=4, alpha=0.5)
        x = np.linspace(q["y_true"].min(), q["y_true"].max(), 50)
        ax.plot(x, x, "k-", lw=0.8); ax.fill_between(x, x * 0.985, x * 1.015, color="grey", alpha=0.3, label="$\\pm$1.5 %")
        ax.set_xlabel("OptumGX FoS"); ax.text(0.03, 0.9, f"{v}\n{best[v]}", transform=ax.transAxes, fontsize=6.5)
    axes[0].set_ylabel("Predicted FoS (held-out slope)"); axes[0].legend(fontsize=6, loc="lower right")
    fig.savefig("figures/fig08_pile_pred_vs_true.png"); plt.close(fig)


def fig_per_slope(best):
    qs = mean_predictions(best)
    rows = []
    for v, q in qs.items():
        s = q.assign(res=q["y_pred"] - q["y_true"]).groupby("Base_ID")["res"].agg(
            rmse=lambda r: np.sqrt((r ** 2).mean()), bias="mean").reset_index()
        s["variant"], s["model"] = v, best[v]
        rows.append(s)
    t = pd.concat(rows)
    t.round(4).to_csv(f"{T}/per_slope_error_pile.csv", index=False)
    fig, ax = plt.subplots(figsize=(7, 2.8))
    for i, (v, g) in enumerate(t.groupby("variant")):
        ax.bar(np.arange(len(g)) + (i - 1) * 0.27, g["rmse"], 0.27, label=f"{v} ({g['model'].iloc[0]})")
    ids = sorted(t["Base_ID"].unique())
    ax.set_xticks(range(len(ids))); ax.set_xticklabels([b[:3] for b in ids], fontsize=7)
    ax.axhline(1.5 * NOISE, color="k", ls="--", lw=0.8)
    ax.set_xlabel("Slope held out"); ax.set_ylabel("RMSE on FoS"); ax.legend(fontsize=6.5)
    fig.savefig("figures/fig09_pile_per_slope_error.png"); plt.close(fig)


def report():
    names = ["loso", "rkfold", "loso_all900"]
    runs = pd.concat([pd.read_csv(f"{T}/runs_pile_{n}.csv") for n in names])
    t = s3.add_baseline_flags(s3.agg(runs)).merge(fit_times(), on="model", how="left")
    t.round(5).to_csv(f"{T}/model_comparison_pile.csv", index=False)
    c = t[(t["scheme"] == "loso") & (t["subset"] == "all") & ~t["model"].isin(BASELINES)]
    best = c.loc[c.groupby("variant")["rmse_mean"].idxmin()].set_index("variant")["model"].to_dict()
    print("best tuned model per variant (LOSO, clean rows):", best)
    position_analysis(best); fig_gap(); fig_pred_vs_true(best); fig_per_slope(best); mlr_equation()


if __name__ == "__main__":
    os.makedirs(T, exist_ok=True); os.makedirs("figures", exist_ok=True)
    stage = sys.argv[1] if len(sys.argv) > 1 else "all"
    if stage in ("loso", "all"):
        run_scheme("loso")
    if stage in ("rkfold", "all"):
        run_scheme("rkfold")
    if stage in ("sens", "all"):
        run_scheme("loso", use_all=True)
    if stage in ("gap", "all"):
        gap()
    if stage in ("report", "all"):
        report()
