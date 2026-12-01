# ==========================================================
# stage4_ratio_check.py - why does the pile ratio model reach R2 = 0.985 on FoS?
#
# CLAUDE.md section 10: R2 > 0.98 under grouped CV means "suspect leakage first".
# Checks, all on out-of-fold predictions already saved by stage4_pile.py:
#   A. R2 on three scales: FoS (as reported), the ratio FoS/FoS0 itself, and the
#      "within-slope" part of FoS (each slope's mean removed). The last one is what
#      matters when choosing a design on one slope.
#   B. the mean predictor on the ratio target, to show how much of the FoS variance
#      comes from the true FoS0 being multiplied back in.
#   C. target-shuffle test for the ratio target with the same model (R2 must be ~0).
#   D. how errors grow if the FoS0 supplied is itself uncertain (relative error e on FoS0
#      gives about the same relative error on predicted FoS).
# Writes outputs/tables/ratio_check_pile.csv
# Run from the project folder:   python scripts/ml/stage4_ratio_check.py
# ==========================================================

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

import harness as h

T = "outputs/tables"


def r2(y, p):
    return float(1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum())


def scales(q, variant, model):
    fos0 = q["FoS_unreinforced"].to_numpy()
    y, p = q["y_true"].to_numpy(), q["y_pred"].to_numpy()
    ym = q.groupby("Base_ID")["y_true"].transform("mean").to_numpy()
    pm = q.groupby("Base_ID")["y_pred"].transform("mean").to_numpy()
    return dict(check="A scales", variant=variant, model=model, r2_FoS=r2(y, p), r2_ratio=r2(y / fos0, p / fos0),
                r2_within_slope=r2(y - ym, p - pm),
                rmse_ratio=float(np.sqrt(((p / fos0 - y / fos0) ** 2).mean())),
                rmse_within_slope=float(np.sqrt((((p - pm) - (y - ym)) ** 2).mean())))


def main():
    p = pd.read_csv(f"{T}/cv_predictions_pile_loso.csv")
    rows = []
    for model in ["hgb", "extratrees", "mean", "ridge_quadratic", "mlr"]:
        q = p[(p["variant"] == "fos0_ratio") & (p["model"] == model)]
        q = q.groupby("Run_ID").agg(y_pred=("y_pred", "mean"), y_true=("y_true", "first"), Base_ID=("Base_ID", "first"),
                                    FoS_unreinforced=("FoS_unreinforced", "first")).reset_index()
        rows.append(scales(q, "fos0_ratio", model))

    d = h.load_dataset("pile6")                    # C: shuffle the ratio target, same model, leave-one-slope-out
    feats = h.feature_list("pile6", True)
    d2 = d.copy()
    ratio = (d["FoS"] / d["FoS_unreinforced"]).to_numpy()
    d2["FoS"] = np.random.RandomState(0).permutation(ratio) * d["FoS_unreinforced"].to_numpy()
    out = h.run_cv(HistGradientBoostingRegressor(early_stopping=False), d2, feats, "loso", target="ratio", n_jobs=8)
    rows.append(dict(check="C shuffled ratio target", variant="fos0_ratio", model="hgb (untuned)",
                     r2_FoS=r2(d2["FoS"].to_numpy(), out["pred"]),
                     r2_ratio=r2(d2["FoS"].to_numpy() / d["FoS_unreinforced"].to_numpy(),
                                 out["pred"] / d["FoS_unreinforced"].to_numpy())))

    q = p[(p["variant"] == "fos0_ratio") & (p["model"] == "hgb")].groupby("Run_ID").first()   # D
    for e in [0.0, 0.02, 0.05, 0.10]:
        res = q["y_pred"] * (1 + e) - q["y_true"]
        rows.append(dict(check=f"D FoS0 {100 * e:.0f} % too high (error carries into FoS)", variant="fos0_ratio",
                         model="hgb", rmse_FoS=float(np.sqrt((res ** 2).mean())),
                         bias_FoS=float(res.mean())))
    t = pd.DataFrame(rows)
    t.round(4).to_csv(f"{T}/ratio_check_pile.csv", index=False)
    print(t.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
