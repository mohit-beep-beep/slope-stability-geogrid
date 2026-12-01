# ==========================================================
# stage5_unreinforced.py - Stage 5: unreinforced slope model (C) on the 625 set
#
# Purpose: predict FoS0 (unreinforced FoS) of a new slope. The reinforced "ratio" models need it.
# CV (CLAUDE.md 6.1):  geometry = leave-one-geometry-out (5 folds)
#                      soil     = leave-one-soil-triplet-out, group by (c, phi, gamma) (125 folds)
#                      rkfold   = repeated 5-fold by soil triplet, 5 seeds
# Two feature sets: "base" (c/gH, tan phi, tan beta, H) and "phys" (= base + tan phi / tan beta
#                   + c/gH / tan beta, two stability-number style inputs).
# Then the DEPLOYMENT CHECK: with the soil triplet held out, how well does model C reproduce the FoS0
# of S01-S20 (as run in the geogrid and pile batches), and what happens to the ratio models of
# Stages 3-4 when this predicted FoS0 replaces the true one?
# Stages: run | report | all.   Run from the project folder:  python scripts/ml/stage5_unreinforced.py all
# ==========================================================

import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import harness as h
import stage3_geogrid as s3

T, N_JOBS, NOISE = "outputs/tables", 8, h.NOISE_FLOOR["slope625"]
TARGETS = [1.0, 1.3, 1.4, 1.5]
SCHEMES = ["geometry", "soil", "rkfold"]
BASELINES = s3.BASELINES


def load():
    d = h.load_dataset("slope625")
    d["tanphi_over_tanbeta"] = d["tan_phi"] / d["tan_beta"]
    d["c_over_gH_tanbeta"] = d["c_over_gH"] / d["tan_beta"]
    return d


def feature_sets():
    base = h.feature_list("slope625")
    return {"base": base, "phys": base + ["tanphi_over_tanbeta", "c_over_gH_tanbeta"]}


def specs(features):
    s = s3.specs(features)
    s["hgb"] = s.pop("hgb_monotonic")        # no monotonic constraints on soil inputs
    return s


def run():
    d = load()
    group_cols = {"geometry": "Geometry_ID", "soil": "Soil_ID", "rkfold": "Soil_ID"}
    runs, preds = [], []
    for fs_name, feats in feature_sets().items():
        for scheme in SCHEMES:
            for model, sp in specs(feats).items():
                seeds = h.SEEDS if (sp["stochastic"] or scheme == "rkfold") else [0]
                for s in seeds:
                    out = h.run_cv(sp["est"], d, feats, scheme, seed=s, tuning=sp["tuning"], n_jobs=N_JOBS)
                    m = h.evaluate(d["FoS"], out["pred"], NOISE, targets=TARGETS)
                    m["margin90"] = h.error_margin(d["FoS"], out["pred"])
                    runs.append(dict(scheme=scheme, variant=fs_name, model=model, seed=s, subset="all", n=len(d),
                                     cv_wall_s=out["time_s"], **m))
                    preds.append(pd.DataFrame({"row": np.arange(len(d)), "scheme": scheme, "variant": fs_name,
                                               "model": model, "seed": s, "y_pred": out["pred"].round(5)}))
                    print(f"{scheme:8s} {fs_name:5s} {model:17s} seed{s} RMSE {m['rmse']:.4f} R2 {m['r2']:.3f}", flush=True)
    pd.DataFrame(runs).to_csv(f"{T}/runs_slope625.csv", index=False)
    info = d[["Geometry_ID", "Soil_ID", "H_m", "Beta_deg", "c_kPa", "phi_deg", "gamma_kN_m3", "FoS"]]
    p = pd.concat(preds).merge(info.rename(columns={"FoS": "y_true"}).reset_index(names="row"), on="row")
    p.drop(columns="row").to_csv(f"{T}/cv_predictions_slope625.csv", index=False)


# ---------------------------------------------------------------- deployment check
def mean_pred(p, scheme, fs_name, model):
    q = p[(p["scheme"] == scheme) & (p["variant"] == fs_name) & (p["model"] == model)]
    return q.groupby(["Geometry_ID", "Soil_ID"]).agg(y_pred=("y_pred", "mean"), y_true=("y_true", "first"),
                                                     c=("c_kPa", "first"), phi=("phi_deg", "first"),
                                                     gamma=("gamma_kN_m3", "first")).reset_index()


def fos0_for_slopes(pc):
    """FoS0 predicted by model C (soil held out) and the FoS0 values actually run for S01-S20."""
    g2 = pd.read_csv("data/processed/geogrid2_clean.csv")
    g2 = g2[g2["Reinforced"] == "no"].set_index("Base_ID")
    pile = pd.read_csv("data/processed/pile6_clean.csv")
    pile = pile[pile["Reinforced"] == "no"].set_index("Base_ID")
    rows = []
    for b, r in g2.iterrows():
        geo = b.split("_")[1]
        m = pc[(pc["Geometry_ID"] == geo) & (pc["c"] == r["c_kPa"]) & (pc["phi"] == r["phi_deg"]) & (pc["gamma"] == r["gamma_kN_m3"])]
        assert len(m) == 1, f"no unique 625 row for {b}"
        rows.append(dict(Base_ID=b, FoS0_625_run=m["y_true"].iloc[0], FoS0_geogrid2=r["FoS"], FoS0_pile6=pile.loc[b, "FoS"],
                         FoS0_modelC=m["y_pred"].iloc[0]))
    t = pd.DataFrame(rows)
    t["modelC_vs_geogrid2_pct"] = 100 * (t["FoS0_modelC"] - t["FoS0_geogrid2"]) / t["FoS0_geogrid2"]
    t["run625_vs_geogrid2_pct"] = 100 * (t["FoS0_625_run"] - t["FoS0_geogrid2"]) / t["FoS0_geogrid2"]
    return t


def best_ratio_predictions(kind, model):
    """Out-of-fold ratio predictions (pred FoS / true FoS0) of a Stage 3/4 fos0_ratio model, averaged over seeds."""
    p = pd.read_csv(f"{T}/cv_predictions_{kind}_loso.csv")
    q = p[(p["variant"] == "fos0_ratio") & (p["model"] == model)].copy()
    q["ratio_pred"] = q["y_pred"] / q["FoS_unreinforced"]
    # Run_ID is NOT unique in the combined geogrid data (S01-S10 were run in both batches), so identify a
    # row by its position inside each seed's block (rows are saved in the same order for every seed).
    q["row"] = q.groupby("seed").cumcount()
    return q.groupby("row").agg(Base_ID=("Base_ID", "first"), y_true=("y_true", "first"),
                                fos0=("FoS_unreinforced", "first"), ratio_pred=("ratio_pred", "mean")).reset_index()


def deployment(f0):
    cases = [("geogrid", "linear_leaf_tree"), ("geogrid", "extratrees"), ("pile", "hgb"), ("pile", "extratrees")]
    rows = []
    for kind, model in cases:
        q = best_ratio_predictions(kind, model).merge(f0[["Base_ID", "FoS0_modelC"]], on="Base_ID")
        for label, fos0 in [("true FoS0 (as reported in Stages 3-4)", q["fos0"]), ("FoS0 from model C", q["FoS0_modelC"])]:
            pred = q["ratio_pred"] * fos0
            m = h.evaluate(q["y_true"], pred, h.NOISE_FLOOR[kind], targets=[1.30])
            rows.append(dict(dataset=kind, model=model, fos0_source=label, rmse=m["rmse"], rel_rmse_pct=m["rel_rmse_pct"],
                             bias=m["bias"], false_safe_rate_130=m["false_safe_rate_1.30"],
                             false_safe_of_predicted_safe_130=m["false_safe_of_predicted_safe_1.30"],
                             margin90=h.error_margin(q["y_true"], pred)))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- report
def per_group_errors(p, best):
    rows = []
    for (scheme, fs_name), model in best.items():
        q = mean_pred(p, scheme, fs_name, model)
        q["res"] = q["y_pred"] - q["y_true"]
        gcol = "Geometry_ID" if scheme == "geometry" else None
        if gcol:
            t = q.groupby(gcol)["res"].agg(rmse=lambda r: np.sqrt((r ** 2).mean()), bias="mean").reset_index()
            t.insert(0, "model", model); t.insert(0, "feature_set", fs_name); t.insert(0, "scheme", scheme)
            rows.append(t.rename(columns={gcol: "group"}))
    return pd.concat(rows)


def fig_pred_vs_true(p, best):
    keys = [k for k in best if k[1] == "phys"] or list(best)
    fig, axes = plt.subplots(1, len(keys), figsize=(2.6 * len(keys) + 0.6, 2.7), sharex=True, sharey=True)
    for ax, (scheme, fs_name) in zip(np.atleast_1d(axes), keys):
        q = mean_pred(p, scheme, fs_name, best[(scheme, fs_name)])
        ax.scatter(q["y_true"], q["y_pred"], s=5, alpha=0.6)
        x = np.linspace(q["y_true"].min(), q["y_true"].max(), 50)
        ax.plot(x, x, "k-", lw=0.8); ax.fill_between(x, x * 0.99, x * 1.01, color="grey", alpha=0.3, label="$\\pm$1 %")
        ax.set_xlabel("OptumGX FoS"); ax.text(0.03, 0.88, f"{scheme}\n{best[(scheme, fs_name)]}", transform=ax.transAxes, fontsize=6.5)
    np.atleast_1d(axes)[0].set_ylabel("Predicted FoS0 (held-out)"); np.atleast_1d(axes)[0].legend(fontsize=6, loc="lower right")
    fig.savefig("figures/figS5_unreinforced_pred_vs_true.png"); plt.close(fig)


def report():
    runs = pd.read_csv(f"{T}/runs_slope625.csv")
    t = s3.add_baseline_flags(s3.agg(runs))
    t.round(5).to_csv(f"{T}/model_comparison_slope625.csv", index=False)
    p = pd.read_csv(f"{T}/cv_predictions_slope625.csv")
    c = t[~t["model"].isin(BASELINES) & t["scheme"].isin(["geometry", "soil"])]
    best = {(s, v): g.loc[g["rmse_mean"].idxmin(), "model"] for (s, v), g in c.groupby(["scheme", "variant"])}
    print("best tuned model per (scheme, feature set):", best)
    per_group_errors(p, best).round(4).to_csv(f"{T}/per_geometry_error_slope625.csv", index=False)
    fig_pred_vs_true(p, best)
    keys = [("soil", fs) for fs in ["base", "phys"]]
    bm = min(keys, key=lambda k: t[(t.scheme == "soil") & (t.variant == k[1]) & (t.model == best[k])]["rmse_mean"].iloc[0])
    f0 = fos0_for_slopes(mean_pred(p, "soil", bm[1], best[bm]))
    f0.round(4).to_csv(f"{T}/fos0_deployment_check.csv", index=False)
    print(f"model C used for FoS0: {best[bm]} ({bm[1]} features, leave-one-soil-triplet-out)")
    print("FoS0 error vs geogrid2 run: mean |%.2f| %%, max |%.2f| %%; 625-run vs geogrid2: max |%.2f| %%" % (
        f0["modelC_vs_geogrid2_pct"].abs().mean(), f0["modelC_vs_geogrid2_pct"].abs().max(),
        f0["run625_vs_geogrid2_pct"].abs().max()))
    dep = deployment(f0)
    dep.round(4).to_csv(f"{T}/deployment_check_ratio_models.csv", index=False)
    print(dep.round(4).to_string(index=False))


if __name__ == "__main__":
    os.makedirs(T, exist_ok=True); os.makedirs("figures", exist_ok=True)
    stage = sys.argv[1] if len(sys.argv) > 1 else "all"
    if stage in ("run", "all"):
        run()
    if stage in ("report", "all"):
        report()
