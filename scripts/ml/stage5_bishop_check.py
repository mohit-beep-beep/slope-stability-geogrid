# ==========================================================
# stage5_bishop_check.py - OptumGX vs Bishop limit equilibrium on the 625 set (Figure 2)
#
# Input : data/verification/slope_625_with_bishop_check.csv (625 runs, OptumGX FoS + Bishop FoS)
# Output: outputs/tables/bishop_check_overall.csv, bishop_check_by_geometry.csv, bishop_check_decisions.csv,
#         bishop_check_modelC_context.csv, figures/fig02_optumgx_vs_bishop.png
#
# What is checked
#   1. the file's OptumGX FoS equals data/raw/slope_dataset_625.csv (same runs)
#   2. the deviation dev = 100 (OptumGX - Bishop) / Bishop: mean, SD, range, share within 1 %
#   3. agreement on the design decisions "FoS >= 1.0" and "FoS >= 1.30"
#   4. how the held-out error of model C (soil held out, Stage 5) compares with this gap
# Columns `dom` (all zero) and `lam` are carried in the file but not interpreted here.
# Run from the project folder:   python scripts/ml/stage5_bishop_check.py
# ==========================================================

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.grid": True, "grid.alpha": 0.3,
                     "savefig.dpi": 300, "savefig.bbox": "tight"})
T = "outputs/tables"
PATH = "data/verification/slope_625_with_bishop_check.csv"


def r2(y, p):
    return float(1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum())


def load():
    b = pd.read_csv(PATH)
    raw = pd.read_csv("data/raw/slope_dataset_625.csv")
    m = b.merge(raw[["Run_ID", "Factor_of_Safety"]], on="Run_ID", suffixes=("", "_raw"))
    assert len(b) == 625 and len(m) == 625, "run lists differ"
    assert (m["Factor_of_Safety"] - m["Factor_of_Safety_raw"]).abs().max() < 1e-9, "FoS differs from the raw 625 file"
    assert (b["Bishop_restricted"] == b["Bishop_unrestricted"]).all()          # identical in this file; one column is used
    d = 100 * (b["Factor_of_Safety"] - b["Bishop_restricted"]) / b["Bishop_restricted"]
    assert (d - b["dev"]).abs().max() < 1e-9, "dev is not 100 (OptumGX - Bishop) / Bishop"
    return b


def stats(g, label):
    y, p = g["Factor_of_Safety"].to_numpy(), g["Bishop_restricted"].to_numpy()
    dev = g["dev"].to_numpy()
    return dict(group=label, n=len(g), mean_dev_pct=dev.mean(), sd_dev_pct=dev.std(ddof=1), min_dev_pct=dev.min(), max_dev_pct=dev.max(),
                rmse_FoS=float(np.sqrt(((y - p) ** 2).mean())), mae_FoS=float(np.abs(y - p).mean()), r2_OptumGX_vs_Bishop=r2(y, p),
                share_within_1pct=float((np.abs(dev) <= 1).mean()), share_within_0p5pct=float((np.abs(dev) <= 0.5).mean()),
                rms_dev_pct=float(np.sqrt((dev ** 2).mean())))


def decisions(b):
    rows = []
    for t in [1.0, 1.3]:
        o, k = b["Factor_of_Safety"] >= t, b["Bishop_restricted"] >= t
        rows.append(dict(threshold=t, n_OptumGX_ge=int(o.sum()), n_Bishop_ge=int(k.sum()), n_disagree=int((o != k).sum()),
                         OptumGX_says_safe_Bishop_not=int((o & ~k).sum()), Bishop_says_safe_OptumGX_not=int((~o & k).sum()),
                         max_FoS_gap_in_disagreements=float((b["Factor_of_Safety"] - b["Bishop_restricted"])[o != k].abs().max()) if (o != k).any() else np.nan))
    return pd.DataFrame(rows)


def model_c_context(b):
    """Model C (soil held out, ridge_quadratic, physics features) was trained to predict OptumGX; how far is it from Bishop,
    and is its error smaller than the OptumGX-Bishop gap?"""
    p = pd.read_csv(f"{T}/cv_predictions_slope625.csv")
    p = p[(p["scheme"] == "soil") & (p["variant"] == "phys") & (p["model"] == "ridge_quadratic")]
    p = p.groupby(["Geometry_ID", "Soil_ID"]).agg(pred=("y_pred", "mean"), y=("y_true", "first"), c=("c_kPa", "first"),
                                                 phi=("phi_deg", "first"), gamma=("gamma_kN_m3", "first")).reset_index()
    m = b.merge(p, left_on=["Geometry_ID", "Cohesion_kPa", "Friction_Angle_deg", "Unit_Weight_Dry_kN_m3"],
                right_on=["Geometry_ID", "c", "phi", "gamma"])
    assert len(m) == 625
    rel = lambda a, c: float(100 * np.sqrt((((a - c) / c) ** 2).mean()))
    rows = [dict(comparison="model C (soil held out) vs OptumGX", relative_rms_pct=rel(m["pred"], m["Factor_of_Safety"])),
            dict(comparison="Bishop vs OptumGX", relative_rms_pct=rel(m["Bishop_restricted"], m["Factor_of_Safety"])),
            dict(comparison="model C (soil held out) vs Bishop", relative_rms_pct=rel(m["pred"], m["Bishop_restricted"]))]
    return pd.DataFrame(rows)


def figure(b):
    fig, axes = plt.subplots(1, 2, figsize=(7.8, 3.2))
    fig.subplots_adjust(wspace=0.35)
    geos = sorted(b["Geometry_ID"].unique())
    ax = axes[0]
    for i, g in enumerate(geos):
        q = b[b["Geometry_ID"] == g]
        ax.scatter(q["Bishop_restricted"], q["Factor_of_Safety"], s=6, color=plt.cm.tab10(i), label=g)
    lim = [min(b["Bishop_restricted"].min(), b["Factor_of_Safety"].min()) - 0.05, max(b["Bishop_restricted"].max(), b["Factor_of_Safety"].max()) + 0.05]
    x = np.linspace(*lim, 50)
    ax.plot(x, x, "k-", lw=0.8)
    ax.fill_between(x, x * 0.99, x * 1.01, color="grey", alpha=0.3, label="$\\pm$1 %")
    ax.set_xlabel("Bishop limit-equilibrium FoS"); ax.set_ylabel("OptumGX FoS"); ax.legend(fontsize=6, ncol=2, loc="upper left")
    ax = axes[1]
    ax.scatter(b["Bishop_restricted"], b["dev"], s=6, c="tab:blue")
    ax.axhline(0, color="k", lw=0.8); ax.axhspan(-1, 1, color="grey", alpha=0.3)
    ax.set_xlabel("Bishop limit-equilibrium FoS"); ax.set_ylabel("OptumGX $-$ Bishop (%)")
    fig.savefig("figures/fig02_optumgx_vs_bishop.png"); plt.close(fig)


def main():
    b = load()
    overall = pd.DataFrame([stats(b, "all 625 runs")])
    by = pd.DataFrame([stats(g, k) for k, g in b.groupby("Geometry_ID")])
    dec = decisions(b)
    ctx = model_c_context(b)
    overall.round(5).to_csv(f"{T}/bishop_check_overall.csv", index=False)
    by.round(5).to_csv(f"{T}/bishop_check_by_geometry.csv", index=False)
    dec.round(5).to_csv(f"{T}/bishop_check_decisions.csv", index=False)
    ctx.round(4).to_csv(f"{T}/bishop_check_modelC_context.csv", index=False)
    figure(b)
    print(overall.round(4).T.to_string(header=False)); print(); print(by.round(3).to_string(index=False)); print(); print(dec.round(3).to_string(index=False)); print(); print(ctx.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
