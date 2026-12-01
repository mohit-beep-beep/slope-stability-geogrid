# ==========================================================
# stage1_eda.py - Stage 1: exploratory analysis and physics checks
#
# Reads the cleaned data (no model is trained here) and writes
#   outputs/tables/*.csv   feasibility counts, monotonicity check, correlation, VIF
#   figures/*.png          Figures 1, 3, 4, 5, 6, 12 (300 dpi)
#   outputs/stage1_summary.md   the numbers quoted in the report
# Figure 2 (OptumGX vs Bishop) needs data/verification/slope_625_with_bishop_check.csv;
# it is skipped with a message if that file is missing.
#
# Only rows with Use_for_training == True are used for design analysis
# (the mesh figure uses all pile rows on purpose).
# Run from the project folder:   python scripts/ml/stage1_eda.py
# ==========================================================

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.grid": True,
                     "grid.alpha": 0.3, "savefig.dpi": 300, "savefig.bbox": "tight"})
TARGETS = [1.30, 1.40, 1.50]
NOISE = {"geogrid": 0.01, "pile": 0.015}      # relative noise floors (CLAUDE.md)
os.makedirs("figures", exist_ok=True)
os.makedirs("outputs/tables", exist_ok=True)
summary = []


def note(text):
    summary.append(text)
    print(text)


def load():
    d = {k: pd.read_csv(f"data/processed/{k}_clean.csv") for k in ["geogrid1", "geogrid2", "pile6"]}
    d["slope625"] = pd.read_csv("data/raw/slope_dataset_625.csv")
    d["pile3"] = pd.read_csv("data/raw/pile_ALL.csv")
    return d


def reinforced_train(d):
    return d[(d["Reinforced"] == "yes") & d["Use_for_training"]].copy()


# ---------- Figure 1: 625 set ----------
def fig1_625(d):
    geos = sorted(d["Geometry_ID"].unique())
    fig, ax = plt.subplots(figsize=(4.5, 3))
    ax.boxplot([d.loc[d["Geometry_ID"] == g, "Factor_of_Safety"] for g in geos], tick_labels=geos)
    ax.axhline(1.0, color="k", lw=0.8, ls="--")
    ax.set_xlabel("Geometry"); ax.set_ylabel("Factor of safety (unreinforced)")
    fig.savefig("figures/fig01_fos_625_by_geometry.png"); plt.close(fig)
    t = d.groupby("Geometry_ID").agg(H_m=("Slope_Height_m", "first"), beta_deg=("Slope_Angle_deg", "first"),
                                     fos_min=("Factor_of_Safety", "min"), fos_mean=("Factor_of_Safety", "mean"),
                                     fos_max=("Factor_of_Safety", "max"),
                                     n_below_1=("Factor_of_Safety", lambda s: int((s < 1).sum())))
    t.round(3).to_csv("outputs/tables/625_by_geometry.csv")
    note(f"625 set: FoS<1 in {int((d['Factor_of_Safety'] < 1).sum())} of {len(d)} runs")


def fig2_bishop():
    path = "data/verification/slope_625_with_bishop_check.csv"
    if not os.path.exists(path):
        note("Figure 2 SKIPPED: data/verification/slope_625_with_bishop_check.csv not found")
        return
    b = pd.read_csv(path)
    note(f"Bishop file found with columns {list(b.columns)}; plot not written (column names to confirm)")


# ---------- monotonicity ----------
def geogrid_monotonicity(d, name):
    """Pairs on the same slope where design A has N, L/H and n_p all >= design B's.
    Physics says FoS(A) >= FoS(B). A violation is counted only if A is lower by more than the noise floor."""
    r = reinforced_train(d)
    cols = ["N_layers", "L_over_H", "n_p_kN_per_m"]
    n_pairs = n_viol0 = n_violn = 0
    worst = 0.0
    for _, g in r.groupby("Base_ID"):
        x, f = g[cols].to_numpy(), g["FoS"].to_numpy()
        ge = (x[:, None, :] >= x[None, :, :] - 1e-9).all(axis=2)
        np.fill_diagonal(ge, False)
        drop = (f[None, :] - f[:, None]) / f[None, :]          # (f_B - f_A)/f_B for pair (A,B)
        n_pairs += int(ge.sum())
        n_viol0 += int((ge & (drop > 0)).sum())
        n_violn += int((ge & (drop > NOISE["geogrid"])).sum())
        worst = max(worst, float(np.where(ge, drop, 0).max()))
    note(f"{name}: {n_pairs} dominance pairs; FoS lower for the stronger design in {n_viol0} "
         f"(any size), in {n_violn} by more than the 1 % noise floor; worst drop {100 * worst:.2f} %")
    return dict(batch=name, pairs=n_pairs, violations_any=n_viol0, violations_gt_noise=n_violn,
                worst_drop_pct=round(100 * worst, 3))


def geogrid_within_slope_effects(d, name):
    """Inside each slope, regress standardised FoS on standardised L/H, N and n_p.
    A larger coefficient means that variable moves FoS more (the three are nearly uncorrelated by design).
    Also the slope of FoS/FoS0 against L/H below 1.0 and above 1.2 (is there a plateau?)."""
    r = reinforced_train(d)
    coefs, slopes = [], []
    for _, g in r.groupby("Base_ID"):
        x = g[["L_over_H", "N_layers", "n_p_kN_per_m"]]
        z = ((x - x.mean()) / x.std()).to_numpy()
        y = ((g["FoS"] - g["FoS"].mean()) / g["FoS"].std()).to_numpy()
        coefs.append(np.linalg.lstsq(np.c_[np.ones(len(z)), z], y, rcond=None)[0][1:])
        ratio = g["FoS"] / g["FoS_unreinforced"].iloc[0]
        lo, hi = g["L_over_H"] < 1.0, g["L_over_H"] >= 1.2
        slopes.append([np.polyfit(g.loc[m, "L_over_H"], ratio[m], 1)[0] if m.sum() > 3 else np.nan for m in (lo, hi)])
    c, s = np.array(coefs).mean(0), np.nanmean(np.array(slopes), axis=0)
    note(f"{name}: mean within-slope standardised effect on FoS - L/H {c[0]:.2f}, N {c[1]:.2f}, n_p {c[2]:.2f}; "
         f"d(FoS/FoS0)/d(L/H) = {s[0]:.2f} below L/H 1.0 and {s[1]:.2f} above 1.2")
    return dict(batch=name, coef_L_over_H=c[0], coef_N=c[1], coef_np=c[2], slope_below_1_0=s[0], slope_above_1_2=s[1])


def pile_monotonicity(p):
    r = reinforced_train(p)
    rows = []
    for (b, pos), g in r.groupby(["Base_ID", "Pos_frac"]):
        g = g.sort_values("Lp_over_H")
        drops = (g["FoS"].shift(1) - g["FoS"]) / g["FoS"].shift(1)
        rows.append(dict(Base_ID=b, Pos_frac=pos, max_drop_pct=100 * drops.max(),
                         n_steps=int(drops.notna().sum()), n_drops_gt_noise=int((drops > NOISE["pile"]).sum())))
    t = pd.DataFrame(rows)
    note(f"pile6: longer pile lowered FoS by more than 1.5 % in {int(t['n_drops_gt_noise'].sum())} of "
         f"{int(t['n_steps'].sum())} length steps; worst drop {t['max_drop_pct'].max():.2f} %")
    best = r.loc[r.groupby(["Base_ID", "Lp_over_H"])["FoS"].idxmax()].groupby("Base_ID")["Pos_frac"].agg(["min", "max"])
    note(f"pile6: best position (over Lp/H) lies between {best['min'].min():.1f} and {best['max'].max():.1f} of the run")
    return t


# ---------- feasibility ----------
def feasibility(g1, g2, p):
    rows = []
    sets = [("geogrid1 (all Sv)", reinforced_train(g1)), ("geogrid1 (Sv<=0.8 only)",
             reinforced_train(g1)[lambda x: x["Sv_compliant"]]),
            ("geogrid2", reinforced_train(g2)), ("pile6", reinforced_train(p))]
    for name, r in sets:
        slopes = sorted(set(g1["Base_ID"]) | set(g2["Base_ID"]) | set(p["Base_ID"])) \
            if name != "geogrid1 (all Sv)" else sorted(g1["Base_ID"].unique())
        for b in slopes:
            s = r[r["Base_ID"] == b]
            row = dict(measure=name, Base_ID=b, n_designs=len(s), max_FoS=s["FoS"].max() if len(s) else np.nan)
            for t in TARGETS:
                row[f"n_reach_{t:.2f}"] = int((s["FoS"] >= t).sum())
            rows.append(row)
    t = pd.DataFrame(rows)
    t.round(3).to_csv("outputs/tables/feasibility_counts.csv", index=False)
    return t


def fig12_feasibility(t):
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 4.6), sharey=True)
    for ax, name in zip(axes, ["geogrid1 (Sv<=0.8 only)", "geogrid2", "pile6"]):
        s = t[t["measure"] == name].set_index("Base_ID")
        slopes = sorted(t["Base_ID"].unique())
        frac = np.array([[s.loc[b, f"n_reach_{x:.2f}"] / s.loc[b, "n_designs"]
                          if b in s.index and s.loc[b, "n_designs"] > 0 else np.nan for x in TARGETS] for b in slopes])
        im = ax.imshow(frac, vmin=0, vmax=1, cmap="viridis", aspect="auto")
        ax.set_xticks(range(3)); ax.set_xticklabels([f"{x:.2f}" for x in TARGETS])
        ax.set_yticks(range(len(slopes))); ax.set_yticklabels([b[:3] for b in slopes])
        ax.set_xlabel("Target FoS"); ax.set_title(name.replace(" only", ""), fontsize=8); ax.grid(False)
    axes[0].set_ylabel("Slope")
    fig.colorbar(im, ax=axes, label="Share of tested designs reaching target", shrink=0.8)
    fig.savefig("figures/fig12_feasibility_map.png"); plt.close(fig)


# ---------- Figure 3: geogrid response ----------
def fig3_geogrid(g2):
    r = reinforced_train(g2)
    pick = ["S05", "S10", "S16", "S18"]
    base = {b[:3]: b for b in r["Base_ID"].unique()}
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.6), sharey=True)
    for ax, (col, lab) in zip(axes, [("L_over_H", "L / H"), ("N_layers", "Number of layers N"),
                                     ("n_p_kN_per_m", "Strength $n_p$ (kN/m)")]):
        for k in pick:
            s = r[r["Base_ID"] == base[k]]
            ax.scatter(s[col], s["FoS"], s=9, label=k)
        ax.set_xlabel(lab)
    axes[0].set_ylabel("FoS"); axes[0].legend(fontsize=7, title="Slope", title_fontsize=7)
    fig.savefig("figures/fig03_geogrid_fos_vs_design.png"); plt.close(fig)


# ---------- Figure 4: pile response ----------
def fig4_pile(p):
    r = reinforced_train(p)
    base = {b[:3]: b for b in r["Base_ID"].unique()}
    fig, axes = plt.subplots(2, 2, figsize=(6.4, 4.6), sharex=True)
    for ax, k in zip(axes.ravel(), ["S06", "S10", "S16", "S20"]):
        s = r[r["Base_ID"] == base[k]]
        for lp, g in s.groupby("Lp_over_H"):
            g = g.sort_values("Pos_frac")
            ax.plot(g["Pos_frac"], g["FoS"], marker="o", ms=3, lw=1, label=f"{lp:g}")
        ax.axhline(1.30, color="k", lw=0.8, ls="--")
        f0 = p[(p["Base_ID"] == base[k]) & (p["Reinforced"] == "no")]["FoS"].iloc[0]
        ax.axhline(f0, color="grey", lw=0.8, ls=":")
        ax.text(0.02, 0.92, k, transform=ax.transAxes, fontsize=8)
    axes[0, 0].legend(title="$L_p/H$", fontsize=7, title_fontsize=7, ncol=2)
    for ax in axes[1]: ax.set_xlabel("Pile position (fraction of run, 0 = crest)")
    for ax in axes[:, 0]: ax.set_ylabel("FoS")
    fig.savefig("figures/fig04_pile_fos_vs_position.png"); plt.close(fig)


# ---------- Figure 5: 3 vs 6 mesh steps ----------
def fig5_mesh(p6, p3):
    m = p6.merge(p3[["Run_ID", "FoS"]], on="Run_ID", suffixes=("_6", "_3"))
    m = m[m["Reinforced"] == "yes"]
    m["diff_pct"] = 100 * (m["FoS_3"] - m["FoS_6"]) / m["FoS_6"]
    bad = ~m["Use_for_training"]
    fig, axes = plt.subplots(1, 2, figsize=(7, 3))
    axes[0].scatter(m["FoS_6"][~bad], m["FoS_3"][~bad], s=6, label="used for training")
    axes[0].scatter(m["FoS_6"][bad], m["FoS_3"][bad], s=18, c="r", marker="x", label="unstable (excluded)")
    lim = [m[["FoS_3", "FoS_6"]].min().min(), m[["FoS_3", "FoS_6"]].max().max()]
    axes[0].plot(lim, lim, "k-", lw=0.8)
    axes[0].set_xlabel("FoS, 6 mesh steps"); axes[0].set_ylabel("FoS, 3 mesh steps"); axes[0].legend(fontsize=7)
    axes[1].hist(m["diff_pct"][~bad], bins=40, alpha=0.8, label="used for training")
    axes[1].hist(m["diff_pct"][bad], bins=40, alpha=0.8, color="r", label="unstable (excluded)")
    axes[1].set_xlabel("(FoS$_3$ $-$ FoS$_6$) / FoS$_6$ (%)"); axes[1].set_ylabel("Runs"); axes[1].legend(fontsize=7)
    fig.savefig("figures/fig05_pile_mesh_3_vs_6.png"); plt.close(fig)
    note(f"mesh: 3-step vs 6-step FoS differ by mean {m['diff_pct'].mean():.2f} %, "
         f"median |diff| {m['diff_pct'].abs().median():.2f} %, max |diff| {m['diff_pct'].abs().max():.2f} %; "
         f"{int(bad.sum())} unstable runs marked")


# ---------- correlation and VIF ----------
def vif(df):
    """VIF_j = 1 / (1 - R2_j) = diagonal of the inverse correlation matrix."""
    c = np.corrcoef(df.to_numpy().T)
    return pd.Series(np.diag(np.linalg.inv(c)), index=df.columns)


def feature_sets(g1, g2, p, s625):
    gg = pd.concat([reinforced_train(g1), reinforced_train(g2)])
    gH = gg["gamma_kN_m3"] * gg["H_m"]
    pr = reinforced_train(p)
    pH = pr["gamma_kN_m3"] * pr["H_m"]
    return {
        "625": s625[["Cohesion_kPa", "Friction_Angle_deg", "Unit_Weight_Dry_kN_m3", "Slope_Height_m", "Slope_Angle_deg"]],
        "geogrid_design": gg[["N_layers", "Sv_m", "L_over_H", "n_p_kN_per_m"]],
        "geogrid_features": pd.DataFrame({"c/gH": gg["c_kPa"] / gH, "tan_phi": np.tan(np.radians(gg["phi_deg"])),
                                          "tan_beta": np.tan(np.radians(gg["Beta_deg"])), "H": gg["H_m"],
                                          "N": gg["N_layers"], "Sv/H": gg["Sv_m"] / gg["H_m"], "L/H": gg["L_over_H"],
                                          "np/gH": gg["n_p_kN_per_m"] / gH}),
        "pile_design": pr[["Pos_frac", "Lp_over_H"]],
        "pile_features": pd.DataFrame({"c/gH": pr["c_kPa"] / pH, "tan_phi": np.tan(np.radians(pr["phi_deg"])),
                                       "tan_beta": np.tan(np.radians(pr["Beta_deg"])), "H": pr["H_m"],
                                       "Pos_frac": pr["Pos_frac"], "Lp/H": pr["Lp_over_H"]}),
    }


def corr_vif(sets):
    rows = []
    fig, axes = plt.subplots(2, 3, figsize=(11, 7.4))
    fig.subplots_adjust(hspace=0.7, wspace=0.6)
    for ax, (name, df) in zip(axes.ravel(), sets.items()):
        c = df.corr()
        v = vif(df)
        off = c.to_numpy()[~np.eye(len(c), dtype=bool)]
        note(f"corr/VIF {name}: n={len(df)}, max |r| = {np.abs(off).max():.2f}, max VIF = {v.max():.1f}")
        rows += [dict(dataset=name, variable=k, VIF=round(x, 2)) for k, x in v.items()]
        c.round(3).to_csv(f"outputs/tables/correlation_{name}.csv")
        ax.imshow(c, vmin=-1, vmax=1, cmap="RdBu_r"); ax.grid(False)
        ax.set_xticks(range(len(c))); ax.set_yticks(range(len(c)))
        ax.set_xticklabels(c.columns, rotation=60, ha="right", fontsize=6); ax.set_yticklabels(c.columns, fontsize=6)
        for i in range(len(c)):
            for j in range(len(c)):
                ax.text(j, i, f"{c.iloc[i, j]:.1f}", ha="center", va="center", fontsize=5)
        ax.set_xlabel(name, fontsize=8)
    axes.ravel()[-1].axis("off")
    fig.savefig("figures/fig06_correlation_matrices.png"); plt.close(fig)
    pd.DataFrame(rows).to_csv("outputs/tables/vif.csv", index=False)


def main():
    d = load()
    g1, g2, p = d["geogrid1"], d["geogrid2"], d["pile6"]
    fig1_625(d["slope625"]); fig2_bishop()
    mono = pd.DataFrame([geogrid_monotonicity(g1, "geogrid1"), geogrid_monotonicity(g2, "geogrid2")])
    mono.to_csv("outputs/tables/monotonicity_geogrid.csv", index=False)
    pd.DataFrame([geogrid_within_slope_effects(g1, "geogrid1"), geogrid_within_slope_effects(g2, "geogrid2")]
                 ).round(3).to_csv("outputs/tables/geogrid_within_slope_effects.csv", index=False)
    pile_monotonicity(p).round(3).to_csv("outputs/tables/monotonicity_pile.csv", index=False)
    t = feasibility(g1, g2, p)
    fig12_feasibility(t)
    for name in ["geogrid1 (Sv<=0.8 only)", "geogrid2", "pile6"]:
        s = t[(t["measure"] == name) & (t["n_designs"] > 0)]
        for x in TARGETS:
            none = s.loc[s[f"n_reach_{x:.2f}"] == 0, "Base_ID"].str[:3].tolist()
            note(f"{name}: no tested design reaches {x:.2f} on {len(none)} of {len(s)} slopes {none}")
    fig3_geogrid(g2); fig4_pile(p); fig5_mesh(p, d["pile3"])
    corr_vif(feature_sets(g1, g2, p, d["slope625"]))
    with open("outputs/stage1_summary.md", "w") as f:
        f.write("# Stage 1 summary (numbers printed by scripts/ml/stage1_eda.py)\n\n" +
                "\n".join(f"- {s}" for s in summary) + "\n")


if __name__ == "__main__":
    main()
