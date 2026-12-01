# ==========================================================
# stage3_geogrid.py - Stage 3: geogrid surrogate models (A), grouped CV
#
# Data: both geogrid batches together (1599 reinforced rows, 20 slopes), Use_for_training only.
# Stages (run one at a time or "all"):
#   loso    leave-one-slope-out CV (PRIMARY), tuning inside the training folds
#   rkfold  repeated 5-fold CV by slope, 5 seeds (SECONDARY)
#   gap     the wrong-protocol comparison (random rows vs grouped), fixed untuned models
#   report  tables and figures from the saved results
# Variants: fos0_FoS (FoS0 is an input, target FoS), fos0_ratio (target FoS/FoS0),
#           nofos0_FoS (slope + design inputs only). "no FoS0 + ratio" is not run: converting a
#           ratio back to FoS needs the true FoS0, which a no-FoS0 model would not have.
# Stochastic models (RF, ExtraTrees, MLP) are run with 5 seeds, the rest once under LOSO.
#
# Run from the project folder:   python scripts/ml/stage3_geogrid.py all
# ==========================================================

import os
for _k in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ[_k] = "1"                         # one thread per worker; folds run in parallel instead

import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import harness as h
from models import LinearLeafTree

plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.grid": True, "grid.alpha": 0.3,
                     "savefig.dpi": 300, "savefig.bbox": "tight"})
NAME, NOISE, N_JOBS = "geogrid", h.NOISE_FLOOR["geogrid"], 8
T = "outputs/tables"
VARIANTS = {"fos0_FoS": (True, "FoS"), "fos0_ratio": (True, "ratio"), "nofos0_FoS": (False, "FoS")}
MONO_UP = ["N_layers", "L_over_H", "np_over_gH", "N_np_over_gH", "N_L_over_H"]     # more -> FoS must not fall
MONO_DOWN = ["Sv_over_H"]                                                         # wider spacing -> FoS must not rise
BASELINES = ["mean", "ridge_quadratic", "mlr"]
TREE_DIST = {"max_depth": [None, 6, 10, 16], "min_samples_leaf": [1, 2, 5, 10], "max_features": [0.4, 0.6, 0.8, 1.0]}


def specs(features):
    """name -> dict(est, tuning, stochastic). Tuning is random search inside each training fold."""
    cst = [1 if f in MONO_UP else -1 if f in MONO_DOWN else 0 for f in features]
    s = {k: dict(est=v, tuning=None, stochastic=False) for k, v in h.baselines().items()}
    s["rf"] = dict(est=RandomForestRegressor(n_estimators=100, n_jobs=1),
                   tuning=dict(param_dist=TREE_DIST, n_iter=5, n_inner=3), stochastic=True)
    s["extratrees"] = dict(est=ExtraTreesRegressor(n_estimators=100, n_jobs=1),
                           tuning=dict(param_dist=TREE_DIST, n_iter=5, n_inner=3), stochastic=True)
    s["hgb_monotonic"] = dict(est=HistGradientBoostingRegressor(early_stopping=False, monotonic_cst=cst),
                              tuning=dict(param_dist={"learning_rate": [0.03, 0.06, 0.1], "max_iter": [100, 200, 300],
                                                      "max_depth": [3, 4, 6], "min_samples_leaf": [10, 20, 40],
                                                      "l2_regularization": [0.0, 1.0, 10.0]}, n_iter=5, n_inner=3),
                              stochastic=False)
    s["linear_leaf_tree"] = dict(est=LinearLeafTree(),
                                 tuning=dict(param_dist={"max_depth": [2, 3, 4, 5], "min_samples_leaf": [30, 60, 100],
                                                         "alpha": [0.1, 1.0, 10.0]}, n_iter=6, n_inner=3),
                                 stochastic=False)
    s["mlp_extra"] = dict(est=make_pipeline(StandardScaler(), MLPRegressor((32, 32), alpha=1e-3, max_iter=1000)),
                          tuning=None, stochastic=True)
    return s


def metric_row(d, pred, scheme, variant, model, seed, time_s):
    rows = []
    for subset, mask in [("all", np.ones(len(d), bool)), ("sv_compliant", d["Sv_compliant"].to_numpy(bool))]:
        m = h.evaluate(d["FoS"].to_numpy()[mask], pred[mask], NOISE)
        m["margin90"] = h.error_margin(d["FoS"].to_numpy()[mask], pred[mask])
        rows.append(dict(scheme=scheme, variant=variant, model=model, seed=seed, subset=subset,
                         n=int(mask.sum()), cv_wall_s=time_s, **m))
    return rows


def run_scheme(scheme):
    d = h.load_dataset(NAME)
    runs, preds = [], []
    for variant, (fos0, target) in VARIANTS.items():
        feats = h.feature_list(NAME, fos0)
        for model, sp in specs(feats).items():
            seeds = h.SEEDS if (sp["stochastic"] or scheme == "rkfold") else [0]
            for s in seeds:
                out = h.run_cv(sp["est"], d, feats, scheme, seed=s, target=target, tuning=sp["tuning"], n_jobs=N_JOBS)
                runs += metric_row(d, out["pred"], scheme, variant, model, s, out["time_s"])
                preds.append(pd.DataFrame({"row": np.arange(len(d)), "scheme": scheme, "variant": variant,
                                           "model": model, "seed": s, "y_pred": out["pred"].round(5)}))
                r = runs[-2]
                print(f"{scheme:7s} {variant:11s} {model:17s} seed{s} RMSE {r['rmse']:.4f} R2 {r['r2']:.3f} "
                      f"({out['time_s']:.0f}s)", flush=True)
    pd.DataFrame(runs).to_csv(f"{T}/runs_geogrid_{scheme}.csv", index=False)
    p = pd.concat(preds).merge(d[["Run_ID", "Base_ID", "FoS", "FoS_unreinforced", "Sv_compliant"]]
                               .rename(columns={"FoS": "y_true"}).reset_index(names="row"), on="row")
    p.drop(columns="row").to_csv(f"{T}/cv_predictions_geogrid_{scheme}.csv", index=False)


# ---------------------------------------------------------------- wrong-protocol comparison
def random_8020(n, seed):
    idx = np.random.RandomState(seed).permutation(n)
    k = int(0.2 * n)
    return [(np.sort(idx[k:]), np.sort(idx[:k]))]


def fit_predict(model, X, y, splits, seed):
    pred = np.full(len(y), np.nan)
    for tr, te in splits:
        pred[te] = h.seeded_clone(model, seed).fit(X[tr], y[tr]).predict(X[te])
    return pred


def gap():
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
                         "WRONG: random 80/20 on rows": random_8020(len(d), s)}
            for proto, sp in protocols.items():
                p = fit_predict(m, X, y, sp, s)
                mask = ~np.isnan(p)
                r = h.evaluate(y[mask], p[mask], NOISE, targets=[1.30])
                rows.append(dict(model=name, protocol=proto, seed=s, rmse=r["rmse"], r2=r["r2"],
                                 false_safe_rate_130=r["false_safe_rate_1.30"]))
            print("gap", name, "seed", s, flush=True)
    pd.DataFrame(rows).to_csv(f"{T}/wrong_protocol_gap_geogrid.csv", index=False)


# ---------------------------------------------------------------- report
def agg(runs):
    keep = ["rmse", "mae", "r2", "rel_rmse_pct", "false_safe_rate_1.30", "false_safe_of_predicted_safe_1.30",
            "false_unsafe_rate_1.30", "false_safe_rate_1.40", "false_safe_rate_1.50", "margin90", "cv_wall_s"]
    g = runs.groupby(["scheme", "variant", "subset", "model"])[keep]
    t = g.mean().add_suffix("_mean").join(g.std(ddof=1).add_suffix("_sd")).join(g.size().rename("n_seeds"))
    return t.reset_index()


def add_baseline_flags(t):
    """Does a model beat the best baseline by more than its own SD? Is its error above the noise floor?"""
    out = []
    for _, g in t.groupby(["scheme", "variant", "subset"]):
        best = g[g["model"].isin(BASELINES)]["rmse_mean"].min()
        g = g.copy()
        g["best_baseline_rmse"] = best
        sd = g["rmse_sd"].fillna(0)
        g["beats_best_baseline"] = (g["rmse_mean"] + sd < best) & ~g["model"].isin(BASELINES)
        out.append(g)
    return pd.concat(out)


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
    d = h.load_dataset(NAME)
    lines = []
    for variant, fos0 in [("nofos0", False), ("fos0", True)]:
        feats = h.feature_list(NAME, fos0)
        m = LinearRegression().fit(d[feats].to_numpy(float), d["FoS"].to_numpy())
        z = StandardScaler().fit_transform(d[feats].to_numpy(float))
        zs = LinearRegression().fit(z, d["FoS"].to_numpy())
        tab = pd.DataFrame({"variant": variant, "feature": ["(intercept)"] + feats,
                            "coefficient": [m.intercept_] + list(m.coef_),
                            "std_coefficient": [zs.intercept_] + list(zs.coef_)})
        lines.append(tab)
    pd.concat(lines).round(5).to_csv(f"{T}/mlr_coefficients_geogrid.csv", index=False)


def fig_gap():
    g = pd.read_csv(f"{T}/wrong_protocol_gap_geogrid.csv")
    t = g.groupby(["model", "protocol"])["r2"].agg(["mean", "std"]).reset_index()
    protos = list(g["protocol"].unique())
    fig, ax = plt.subplots(figsize=(7, 3.2))
    w = 0.2
    for i, p in enumerate(protos):
        s = t[t["protocol"] == p].set_index("model").loc[list(g["model"].unique())]
        ax.bar(np.arange(len(s)) + (i - 1.5) * w, s["mean"], w, yerr=s["std"].fillna(0), label=p,
               hatch="//" if p.startswith("WRONG") else None)
    ax.set_xticks(range(len(s))); ax.set_xticklabels(s.index, fontsize=8)
    ax.set_ylabel("R$^2$ on FoS"); ax.legend(fontsize=6.5, loc="lower right")
    fig.savefig("figures/fig07_wrong_vs_grouped_geogrid.png"); plt.close(fig)


def best_models(t):
    c = t[(t["scheme"] == "loso") & (t["subset"] == "all") & ~t["model"].isin(BASELINES)]
    return c.loc[c.groupby("variant")["rmse_mean"].idxmin()].set_index("variant")["model"].to_dict()


def fig_pred_vs_true(best):
    p = pd.read_csv(f"{T}/cv_predictions_geogrid_loso.csv")
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.6), sharex=True, sharey=True)
    for ax, (variant, model) in zip(axes, best.items()):
        q = p[(p["variant"] == variant) & (p["model"] == model) & (p["seed"] == 0)]
        ax.scatter(q["y_true"], q["y_pred"], s=4, alpha=0.5)
        lim = [q["y_true"].min(), q["y_true"].max()]
        x = np.linspace(*lim, 50)
        ax.plot(x, x, "k-", lw=0.8); ax.fill_between(x, x * 0.99, x * 1.01, color="grey", alpha=0.3, label="$\\pm$1 %")
        ax.set_xlabel("OptumGX FoS"); ax.text(0.03, 0.9, f"{variant}\n{model}", transform=ax.transAxes, fontsize=6.5)
    axes[0].set_ylabel("Predicted FoS (held-out slope)"); axes[0].legend(fontsize=6, loc="lower right")
    fig.savefig("figures/fig08_geogrid_pred_vs_true.png"); plt.close(fig)


def per_slope(best):
    p = pd.read_csv(f"{T}/cv_predictions_geogrid_loso.csv")
    rows = []
    for variant, model in best.items():
        q = p[(p["variant"] == variant) & (p["model"] == model) & (p["seed"] == 0)].copy()
        q["res"] = q["y_pred"] - q["y_true"]
        s = q.groupby("Base_ID")["res"].agg(rmse=lambda r: np.sqrt((r ** 2).mean()), bias="mean").reset_index()
        s["variant"], s["model"] = variant, model
        rows.append(s)
    t = pd.concat(rows)
    t.round(4).to_csv(f"{T}/per_slope_error_geogrid.csv", index=False)
    fig, ax = plt.subplots(figsize=(7, 2.8))
    for i, (variant, g) in enumerate(t.groupby("variant")):
        ax.bar(np.arange(len(g)) + (i - 1) * 0.27, g["rmse"], 0.27, label=f"{variant} ({g['model'].iloc[0]})")
    ids = sorted(t["Base_ID"].unique())
    ax.set_xticks(range(len(ids))); ax.set_xticklabels([b[:3] for b in ids], fontsize=7)
    ax.axhline(NOISE * 1.5, color="k", ls="--", lw=0.8)
    ax.set_xlabel("Slope held out"); ax.set_ylabel("RMSE on FoS"); ax.legend(fontsize=6.5)
    fig.savefig("figures/fig09_geogrid_per_slope_error.png"); plt.close(fig)
    return t


def report():
    runs = pd.concat([pd.read_csv(f"{T}/runs_geogrid_{s}.csv") for s in ["loso", "rkfold"]])
    t = add_baseline_flags(agg(runs)).merge(fit_times(), on="model", how="left")
    t.round(5).to_csv(f"{T}/model_comparison_geogrid.csv", index=False)
    best = best_models(t)
    print("best tuned model per variant (LOSO, all rows):", best)
    per_slope(best); fig_gap(); fig_pred_vs_true(best); mlr_equation()


if __name__ == "__main__":
    os.makedirs(T, exist_ok=True); os.makedirs("figures", exist_ok=True)
    stage = sys.argv[1] if len(sys.argv) > 1 else "all"
    if stage in ("loso", "all"):
        run_scheme("loso")
    if stage in ("rkfold", "all"):
        run_scheme("rkfold")
    if stage in ("gap", "all"):
        gap()
    if stage in ("report", "all"):
        report()
