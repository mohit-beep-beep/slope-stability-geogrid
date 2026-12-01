# ==========================================================
# stage6_interpret.py - Stage 6: what did the models learn, and is it physical?
#
# 1 importance   permutation importance on HELD-OUT slopes (leave-one-slope-out, tuning inside folds).
#                A feature group's values are replaced by values drawn from random other rows; the rise in
#                RMSE (FoS units) is its importance. Related features move together as one group.
# 2 pd           partial dependence of the final models (fitted on all rows, for interpretation only, not
#                for accuracy) + physics checks on the fitted surfaces
# 3 taylor       Taylor diagrams from the saved out-of-fold predictions (ratio models shown on the ratio scale)
# 4 errors       residuals against design variables and against true FoS (geogrid)
# Stages: importance | pd | taylor | errors | all.   Run:  python scripts/ml/stage6_interpret.py all
# ==========================================================

import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

import harness as h
import stage3_geogrid as s3
import stage4_pile as s4
import stage5_unreinforced as s5

T, N_JOBS, N_REP = "outputs/tables", 8, 5
os.makedirs("figures", exist_ok=True)

CFG = {
    "geogrid": dict(name="geogrid", specs=s3.specs, scheme="loso", target="ratio", noise=0.01,
                    models=["linear_leaf_tree", "extratrees"], pred_file="geogrid_loso",
                    groups={"slope inputs (c/gH, tan phi, tan beta, H)": ["c_over_gH", "tan_phi", "tan_beta", "H_m"],
                            "FoS0": ["FoS_unreinforced"],
                            "grid length (L/H, N L/H)": ["L_over_H", "N_L_over_H"],
                            "layers (N, Sv/H)": ["N_layers", "Sv_over_H"],
                            "strength (n_p/gH, N n_p/gH)": ["np_over_gH", "N_np_over_gH"]}),
    "pile": dict(name="pile6", specs=s4.specs, scheme="loso", target="ratio", noise=0.015,
                 models=["hgb", "extratrees"], pred_file="pile_loso",
                 groups={"slope inputs (c/gH, tan phi, tan beta, H)": ["c_over_gH", "tan_phi", "tan_beta", "H_m"],
                         "FoS0": ["FoS_unreinforced"],
                         "position (Pos, Pos^2, Pos x Lp)": ["Pos_frac", "Pos_sq", "Pos_x_Lp"],
                         "length (Lp/H)": ["Lp_over_H"]}),
    "slope625": dict(name="slope625", specs=s5.specs, scheme="soil", target="FoS", noise=0.01,
                     models=["ridge_quadratic", "extratrees"], pred_file="slope625",
                     groups={"c/gH": ["c_over_gH", "c_over_gH_tanbeta"], "tan phi": ["tan_phi", "tanphi_over_tanbeta"],
                             "tan beta": ["tan_beta"], "H": ["H_m"]}),
}


def setup(key):
    c = CFG[key]
    if key == "slope625":
        d, feats = s5.load(), s5.feature_sets()["phys"]
    else:
        d, feats = h.load_dataset(c["name"]), h.feature_list(c["name"], True)
    return c, d, feats


# ---------------------------------------------------------------- 1. permutation importance
def _fold(sp, X, y, fos_true, fos0, groups, tr, te, cols, seed, ratio):
    m = h.seeded_clone(sp["est"], seed)
    if sp["tuning"]:
        m.set_params(**h.tune_inside_fold(m, X[tr], y[tr], groups[tr], sp["tuning"], seed))
    m.fit(X[tr], y[tr])
    conv = (lambda p: p * fos0[te]) if ratio else (lambda p: p)
    base = ((conv(m.predict(X[te])) - fos_true[te]) ** 2).sum()
    rng = np.random.RandomState(seed)
    perm = {}
    for g, ix in cols.items():
        sse = []
        for _ in range(N_REP):
            Xp = X[te].copy()
            Xp[:, ix] = X[rng.randint(0, len(X), len(te))][:, ix]      # jointly replace the group's columns
            sse.append(((conv(m.predict(Xp)) - fos_true[te]) ** 2).sum())
        perm[g] = np.array(sse)
    return base, perm


def importance():
    rows = []
    for key in CFG:
        c, d, feats = setup(key)
        ratio = c["target"] == "ratio"
        X, y = d[feats].to_numpy(float), h.make_target(d, c["target"])
        fos_true = d["FoS"].to_numpy()
        fos0 = d["FoS_unreinforced"].to_numpy() if ratio else None
        g = d[h.group_column(d, c["scheme"])].to_numpy()
        cols = {k: [feats.index(f) for f in v if f in feats] for k, v in c["groups"].items()}
        for model in c["models"]:
            sp = c["specs"](feats)[model]
            outs = Parallel(n_jobs=N_JOBS)(delayed(_fold)(sp, X, y, fos_true, fos0, g, tr, te, cols, 0, ratio)
                                           for tr, te in h.make_splits(d, c["scheme"]))
            base = np.sqrt(sum(o[0] for o in outs) / len(d))
            for name in cols:
                per_rep = np.sqrt(sum(o[1][name] for o in outs) / len(d))        # one value per repeat
                rows.append(dict(dataset=key, model=model, group=name, base_rmse=base,
                                 delta_rmse=per_rep.mean() - base, delta_sd=per_rep.std(ddof=1),
                                 delta_rel_to_base=(per_rep.mean() - base) / base))
            print("importance", key, model, flush=True)
    t = pd.DataFrame(rows)
    t.round(5).to_csv(f"{T}/permutation_importance.csv", index=False)
    fig_importance(t)


def fig_importance(t):
    """Drawn from the saved table (stage 'importance_fig' redraws without refitting)."""
    fig, axes = plt.subplots(1, 3, figsize=(9.0, 3.0))
    fig.subplots_adjust(wspace=0.85)
    for ax, (key, g) in zip(axes, t.groupby("dataset", sort=False)):
        order = g[g["model"] == g["model"].iloc[0]].sort_values("delta_rmse")["group"].tolist()
        for i, (m, q) in enumerate(g.groupby("model", sort=False)):
            q = q.set_index("group").loc[order]
            ax.barh(np.arange(len(order)) + (i - 0.5) * 0.38, q["delta_rmse"], 0.38, xerr=q["delta_sd"], label=m)
        ax.set_yticks(range(len(order))); ax.set_yticklabels([o.split(" (")[0] for o in order], fontsize=6.5)
        ax.set_xlabel("Rise in RMSE when shuffled"); ax.text(0.5, 1.02, key, transform=ax.transAxes, ha="center", fontsize=8)
        ax.legend(fontsize=5.5, loc="lower right")
    fig.savefig("figures/fig11a_permutation_importance.png"); plt.close(fig)


# ---------------------------------------------------------------- 2. partial dependence and physics checks
def final_model(c, d, feats, model):
    """Fitted on ALL rows, hyper-parameters tuned by grouped inner CV on all rows. For interpretation only."""
    sp = c["specs"](feats)[model]
    X, y = d[feats].to_numpy(float), h.make_target(d, c["target"])
    m = h.seeded_clone(sp["est"], 0)
    if sp["tuning"]:
        g = d[h.group_column(d, c["scheme"])].to_numpy()
        m.set_params(**h.tune_inside_fold(m, X, y, g, sp["tuning"], 0))
    return m.fit(X, y)


def geogrid_design(df, N=None, L=None, npv=None):
    df = df.copy()
    if N is not None: df["N_layers"] = N
    if L is not None: df["L_over_H"] = L
    if npv is not None: df["n_p_kN_per_m"] = npv
    gh = df["gamma_kN_m3"] * df["H_m"]
    df["Sv_over_H"] = 1.0 / df["N_layers"]                       # exact in the data: Sv = H / N
    df["N_L_over_H"] = df["N_layers"] * df["L_over_H"]
    df["np_over_gH"] = df["n_p_kN_per_m"] / gh
    df["N_np_over_gH"] = df["N_layers"] * df["n_p_kN_per_m"] / gh
    return df


def pile_design(df, pos, lp):
    df = df.copy()
    df["Pos_frac"], df["Lp_over_H"] = pos, lp
    df["Pos_sq"], df["Pos_x_Lp"] = df["Pos_frac"] ** 2, df["Pos_frac"] * df["Lp_over_H"]
    return df


def predict_ratio(m, df, feats):
    return m.predict(df[feats].to_numpy(float))


def slope_of(x, y, lo, hi):
    k = (x >= lo) & (x <= hi)
    return float(np.polyfit(x[k], y[k], 1)[0]) if k.sum() > 2 else np.nan


def geogrid_pd(models, d, feats):
    rows, phys = [], []
    for name, m in models.items():
        for sub, mask in [("Sv<=0.8", d["Sv_compliant"]), ("Sv>0.8 (batch-1 style)", ~d["Sv_compliant"])]:
            s = d[mask]
            grids = {"L_over_H": np.linspace(0.5, 1.5, 21), "N_layers": np.arange(s["N_layers"].min(), s["N_layers"].max() + 1),
                     "n_p": np.linspace(10, 80, 15)}
            for var, grid in grids.items():
                for v in grid:
                    kw = {"L_over_H": dict(L=v), "N_layers": dict(N=v), "n_p": dict(npv=v)}[var]
                    rows.append(dict(model=name, subset=sub, variable=var, value=v,
                                     pd_ratio=predict_ratio(m, geogrid_design(s, **kw), feats).mean()))
                    if name == "extratrees" and sub == "Sv<=0.8":      # per-slope curves for the regime picture
                        for b, g in s.groupby("Base_ID"):
                            rows.append(dict(model="slope_curve", subset=b, variable=var, value=v,
                                             pd_ratio=predict_ratio(m, geogrid_design(g, **kw), feats).mean()))
        t = pd.DataFrame(rows)
        t = t[(t["model"] == name) & (t["variable"] == "L_over_H")]
        for sub, g in t.groupby("subset"):
            phys.append(dict(model=name, subset=sub, slope_L_0p5_to_1p0=slope_of(g["value"].to_numpy(), g["pd_ratio"].to_numpy(), 0.5, 1.0),
                             slope_L_1p2_to_1p5=slope_of(g["value"].to_numpy(), g["pd_ratio"].to_numpy(), 1.2, 1.5)))
    return pd.DataFrame(rows), pd.DataFrame(phys)


def geogrid_monotonic_check(models, d, feats, noise):
    """For every slope: start from its median design, sweep one variable, count predicted drops > noise."""
    rows = []
    for name, m in models.items():
        for var, grid in [("L_over_H", np.linspace(0.5, 1.5, 21)), ("N_layers", np.arange(9, 26)), ("n_p", np.linspace(10, 80, 15))]:
            worst, nviol = [], 0
            for b, g in d.groupby("Base_ID"):
                base = geogrid_design(g.iloc[[0]].assign(N_layers=g["N_layers"].median().round(), L_over_H=1.0,
                                                           n_p_kN_per_m=g["n_p_kN_per_m"].median()))
                kw = {"L_over_H": "L", "N_layers": "N", "n_p": "npv"}[var]
                p = np.array([predict_ratio(m, geogrid_design(base, **{kw: v}), feats)[0] for v in grid])
                drop = ((p[:-1] - p[1:]) / p[:-1]).max()
                worst.append(drop); nviol += int(drop > noise)
            rows.append(dict(model=name, variable=var, slopes=len(worst), slopes_with_drop_over_noise=nviol,
                             worst_drop_pct=100 * max(worst), mean_worst_drop_pct=100 * float(np.mean(worst))))
    return pd.DataFrame(rows)


def fig_geogrid_pd(pdt):
    fig, axes = plt.subplots(1, 3, figsize=(7.6, 2.7), sharey=True)
    for ax, (var, lab) in zip(axes, [("L_over_H", "L / H"), ("N_layers", "Number of layers N"), ("n_p", "Strength $n_p$ (kN/m)")]):
        for b, g in pdt[(pdt["model"] == "slope_curve") & (pdt["variable"] == var)].groupby("subset"):
            ax.plot(g["value"], g["pd_ratio"], color="0.8", lw=0.6)
        for (m, sub), g in pdt[(pdt["model"] != "slope_curve") & (pdt["variable"] == var)].groupby(["model", "subset"]):
            ax.plot(g["value"], g["pd_ratio"], lw=1.6, ls="-" if sub.startswith("Sv<=") else "--", label=f"{m}, {sub}")
        ax.set_xlabel(lab)
    axes[0].set_ylabel("Predicted FoS / FoS$_0$"); axes[0].legend(fontsize=5)
    fig.savefig("figures/fig11b_geogrid_partial_dependence.png"); plt.close(fig)


def pile_pd(models, d, feats):
    rows, phys = [], []
    pos_grid, lp_grid = np.round(np.arange(0.1, 0.91, 0.1), 2), [0.5, 0.75, 1.0, 1.25, 1.5]
    for name, m in models.items():
        for lp in lp_grid:
            for pos in pos_grid:
                rows.append(dict(model=name, Lp_over_H=lp, Pos_frac=pos,
                                 pd_ratio=predict_ratio(m, pile_design(d, pos, lp), feats).mean()))
        for b, g in d.groupby("Base_ID"):                             # per-slope curve at Lp/H = 1.5
            base = g.iloc[[0]]
            p = np.array([predict_ratio(m, pile_design(base, pos, 1.5), feats)[0] for pos in pos_grid])
            t_ = g[g["Lp_over_H"] == 1.5].sort_values("Pos_frac")
            true_best = float(t_.loc[t_["FoS"].idxmax(), "Pos_frac"]) if len(t_) else np.nan
            drops = []
            for pos in pos_grid:
                q = np.array([predict_ratio(m, pile_design(base, pos, lp), feats)[0] for lp in lp_grid])
                drops.append(((q[:-1] - q[1:]) / q[:-1]).max())
            phys.append(dict(model=name, Base_ID=b, pred_best_pos=float(pos_grid[p.argmax()]), true_best_pos_Lp1p5=true_best,
                             worst_length_drop_pct=100 * max(drops)))
    return pd.DataFrame(rows), pd.DataFrame(phys)


def fig_pile_pd(pdt):
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.8), sharey=True)
    for ax, (m, g) in zip(axes, pdt.groupby("model")):
        for lp, q in g.groupby("Lp_over_H"):
            ax.plot(q["Pos_frac"], q["pd_ratio"], marker="o", ms=3, label=f"{lp:g}")
        ax.set_xlabel("Pile position (0 = crest)"); ax.text(0.03, 0.9, m, transform=ax.transAxes, fontsize=8)
    axes[0].set_ylabel("Predicted FoS / FoS$_0$"); axes[0].legend(title="$L_p/H$", fontsize=6, title_fontsize=6)
    fig.savefig("figures/fig11c_pile_partial_dependence.png"); plt.close(fig)


def pd_stage():
    c, d, feats = setup("geogrid")
    models = {m: final_model(c, d, feats, m) for m in c["models"]}
    pdt, phys = geogrid_pd(models, d, feats)
    pdt.round(5).to_csv(f"{T}/partial_dependence_geogrid.csv", index=False)
    old = pd.read_csv(f"{T}/geogrid_within_slope_effects.csv")
    phys.round(4).to_csv(f"{T}/pd_length_slopes_geogrid.csv", index=False)
    print("data (Stage 1) slope of FoS/FoS0 vs L/H below 1.0 and above 1.2:\n", old[["batch", "slope_below_1_0", "slope_above_1_2"]].to_string(index=False))
    print("fitted models:\n", phys.round(3).to_string(index=False))
    chk = geogrid_monotonic_check(models, d, feats, c["noise"])
    chk.round(3).to_csv(f"{T}/physical_checks_geogrid.csv", index=False)
    print(chk.round(3).to_string(index=False))
    fig_geogrid_pd(pdt)

    c, d, feats = setup("pile")
    models = {m: final_model(c, d, feats, m) for m in c["models"]}
    pdt, phys = pile_pd(models, d, feats)
    pdt.round(5).to_csv(f"{T}/partial_dependence_pile.csv", index=False)
    phys.round(4).to_csv(f"{T}/physical_checks_pile.csv", index=False)
    for m, g in phys.groupby("model"):
        print(f"pile {m}: predicted best position in 0.3-0.6 for {int(g['pred_best_pos'].between(0.3, 0.6).sum())}/{len(g)} slopes; "
              f"matches data-best position within 0.1 for {int(((g['pred_best_pos'] - g['true_best_pos_Lp1p5']).abs() < 0.11).sum())}/{len(g)}; "
              f"worst predicted length drop {g['worst_length_drop_pct'].max():.2f} % "
              f"({int((g['worst_length_drop_pct'] > 100 * c['noise']).sum())} slopes above noise)")
    fig_pile_pd(pdt)


# ---------------------------------------------------------------- 3. Taylor diagrams
def oof(kind, variant, model, scheme=None):
    p = pd.read_csv(f"{T}/cv_predictions_{kind}.csv")
    q = p[(p["variant"] == variant) & (p["model"] == model)]
    if scheme: q = q[q["scheme"] == scheme]
    q = q.assign(row=q.groupby("seed").cumcount())                # Run_ID is not unique in the geogrid data
    return q.groupby("row").agg(y_true=("y_true", "first"), y_pred=("y_pred", "mean"),
                                fos0=("FoS_unreinforced", "first") if "FoS_unreinforced" in q else ("y_true", "first")).reset_index(drop=True)


def taylor_axes(ax):
    th = np.linspace(0, np.pi / 2, 100)
    for e in [0.25, 0.5, 0.75, 1.0]:
        phi = np.linspace(0, np.pi, 200)
        x, y = 1 + e * np.cos(phi), e * np.sin(phi)
        k = (x >= 0) & (y >= 0)
        ax.plot(np.arctan2(y[k], x[k]), np.hypot(x[k], y[k]), color="0.8", lw=0.6)
    ax.set_thetamin(0); ax.set_thetamax(90); ax.set_rmax(1.5)
    ax.set_xticks(np.arccos([1, 0.99, 0.95, 0.9, 0.8, 0.6, 0.3, 0]))
    ax.set_xticklabels(["1", "0.99", "0.95", "0.9", "0.8", "0.6", "0.3", "0"], fontsize=6)
    ax.tick_params(labelsize=6); ax.plot(0, 1, "k*", ms=8)


def taylor_stats(label, y, p):
    r = float(np.corrcoef(y, p)[0, 1])
    s = float(p.std() / y.std())
    return dict(label=label, corr=r, std_ratio=s, centred_rms=float(np.sqrt(1 + s ** 2 - 2 * s * r)))


def taylor_stage():
    panels = {
        "geogrid": [("fos0_FoS", "FoS scale"), ("fos0_ratio", "ratio scale"), ("nofos0_FoS", "FoS scale")],
        "pile": [("fos0_FoS", "FoS scale"), ("fos0_ratio", "ratio scale"), ("nofos0_FoS", "FoS scale")],
        "slope625": [("phys", "FoS scale")],
    }
    stats = []
    for ds, plist in panels.items():
        kind = {"geogrid": "geogrid_loso", "pile": "pile_loso", "slope625": "slope625"}[ds]
        models = [m for m in pd.read_csv(f"{T}/cv_predictions_{kind}.csv", usecols=["model"])["model"].unique() if m != "mean"]
        schemes = [("soil", "geometry") if ds == "slope625" else (None,)][0]
        fig = plt.figure(figsize=(2.7 * len(plist) * len(schemes) + 0.6, 3.0))
        k = 0
        for sch in schemes:
            for variant, scale in plist:
                ax = fig.add_subplot(1, len(plist) * len(schemes), k + 1, projection="polar"); k += 1
                taylor_axes(ax)
                for i, m in enumerate(models):
                    q = oof(kind, variant, m, scheme=sch)
                    y, p = (q["y_true"] / q["fos0"], q["y_pred"] / q["fos0"]) if scale == "ratio scale" else (q["y_true"], q["y_pred"])
                    st = taylor_stats(m, y.to_numpy(), p.to_numpy())
                    stats.append(dict(dataset=ds, variant=variant, scheme=sch or "loso", scale=scale, **st))
                    ax.plot(np.arccos(max(st["corr"], 0)), st["std_ratio"], "o", ms=5, color=plt.cm.tab10(i), label=m)
                ax.set_title(f"{variant}{' ' + sch if sch else ''}\n({scale})", fontsize=7, pad=14)
        handles, labels = fig.axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, fontsize=6, loc="lower center", ncol=len(labels), frameon=False,
                   bbox_to_anchor=(0.5, -0.06))
        fig.savefig(f"figures/fig10_taylor_{ds}.png"); plt.close(fig)
    pd.DataFrame(stats).round(4).to_csv(f"{T}/taylor_stats.csv", index=False)


# ---------------------------------------------------------------- 4. errors against design variables (geogrid)
def errors_stage():
    c, d, feats = setup("geogrid")
    rows = []
    fig, axes = plt.subplots(2, 5, figsize=(10, 4.2), sharey=True)
    for r, model in enumerate(["linear_leaf_tree", "extratrees"]):
        q = oof("geogrid_loso", "fos0_ratio", model)
        assert np.allclose(q["y_true"], d["FoS"]), "row order mismatch"
        d["res"] = (q["y_pred"] - q["y_true"]).to_numpy()
        d["true_FoS"] = d["FoS"]
        for ax, (var, lab) in zip(axes[r], [("L_over_H", "L / H"), ("N_layers", "N"), ("n_p_kN_per_m", "$n_p$ (kN/m)"),
                                              ("Sv_m", "Sv (m)"), ("true_FoS", "OptumGX FoS")]):
            b = pd.qcut(d[var], 5, duplicates="drop")
            t = d.groupby(b, observed=True).agg(x=(var, "mean"), bias=("res", "mean"), rmse=("res", lambda s: np.sqrt((s ** 2).mean())), n=("res", "size"))
            rows += [dict(model=model, variable=var, x_mean=a.x, bias=a.bias, rmse=a.rmse, n=a.n) for a in t.itertuples()]
            ax.plot(t["x"], t["bias"], "o-", ms=3, label="bias"); ax.plot(t["x"], t["rmse"], "s--", ms=3, label="RMSE")
            ax.axhline(0, color="k", lw=0.6); ax.set_xlabel(lab)
        axes[r][0].set_ylabel(f"{model}\nerror in FoS")
    axes[0][0].legend(fontsize=6)
    fig.savefig("figures/figS6_geogrid_error_vs_design.png"); plt.close(fig)
    pd.DataFrame(rows).round(4).to_csv(f"{T}/error_vs_design_geogrid.csv", index=False)


if __name__ == "__main__":
    stage = sys.argv[1] if len(sys.argv) > 1 else "all"
    for name, fn in [("importance", importance), ("pd", pd_stage), ("taylor", taylor_stage), ("errors", errors_stage)]:
        if stage in (name, "all"):
            fn()
    if stage == "importance_fig":
        fig_importance(pd.read_csv(f"{T}/permutation_importance.csv"))
