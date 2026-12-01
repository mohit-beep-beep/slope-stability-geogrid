# ==========================================================
# stage8_make_verification_list.py - Stage 8: the list of designs to re-run in OptumGX
#
# Writes
#   outputs/verify_candidates.csv            master list (both measures), in run order
#   outputs/verify_candidates_geogrid.csv    geogrid rows, design columns as in the batch ALL files
#   outputs/verify_candidates_pile.csv       pile rows, design columns as in the batch ALL files
#   outputs/verify_candidates_summary.txt    counts, expected run time
# Roles (run order):
#   control_repeat   designs ALREADY simulated in the batches, repeated as a check that the new script
#                    reproduces the old settings (the script aborts if they do not)
#   core_1.30        top 3 cheapest candidates per slope per measure at target 1.30
#   sens_1.40_1.50   best candidate at 1.40 and 1.50 (sensitivity cases), if not already in the list
# The geometry formulas (pile position/head/tip, grid length) are CHECKED against every existing row in
# geogrid_batch2_ALL.csv and pile6_ALL.csv before anything is written.
# The designs files batch_geogrid_2_designs.csv / pile_designs.csv were not available, so the design
# columns follow the ALL files; extra ML columns are marked ML_*.
# Run from the project folder:   python scripts/ml/stage8_make_verification_list.py
# ==========================================================

import math
import os

import numpy as np
import pandas as pd

import harness as h

T = "outputs/tables"
PILE_FIXED = dict(Diameter_saved="600 mm", Spacing_m=1.8, Lateral_kN_per_m=300.0)
CONTROL_SLOPES = ["S07", "S12", "S16"]
os.makedirs("outputs", exist_ok=True)


# ---------------------------------------------------------------- geometry formulas (checked against the data)
def pile_geometry(H, beta, pos, lp_over_h):
    run = H / math.tan(math.radians(beta))
    x = run * pos
    head = -H * x / run
    lp = lp_over_h * H
    tip = head - lp
    return dict(Pile_x_m=x, Head_y_m=head, Lp_m=lp, Tip_y_m=tip, Tip_below_toe_m=-H - tip)


def geogrid_geometry(H, N, lh):
    L = lh * H
    return dict(Sv_m=H / N, L_m=L, Total_grid_length_m_per_m=N * L)


def check_formats():
    """The formulas must reproduce every existing reinforced row of the two ALL files."""
    g = pd.read_csv("data/raw/geogrid_batch2_ALL.csv")
    g = g[(g["Reinforced"] == "yes") & (g["Status"] == "Success")]
    dev = {"Sv_m": 0, "L_m": 0, "Total_grid_length_m_per_m": 0}
    for _, r in g.iterrows():
        f = geogrid_geometry(r["H_m"], r["N_layers"], r["L_over_H"])
        for k in dev:
            tol = {"Sv_m": 1.5e-4, "L_m": 0.02, "Total_grid_length_m_per_m": 0.02 * r["N_layers"] + 0.01}[k]
            dev[k] = max(dev[k], abs(f[k] - r[k]) / tol)
    p = pd.read_csv("data/raw/pile6_ALL.csv")
    p = p[(p["Reinforced"] == "yes") & (p["Status"] == "Success")]
    devp = {k: 0 for k in ["Pile_x_m", "Head_y_m", "Lp_m", "Tip_y_m", "Tip_below_toe_m"]}
    for _, r in p.iterrows():
        f = pile_geometry(r["H_m"], r["Beta_deg"], r["Pos_frac"], r["Lp_over_H"])
        for k in devp:
            devp[k] = max(devp[k], abs(f[k] - r[k]) / 0.0051)       # data are rounded to 0.01 m or better
    bad = {k: v for k, v in {**dev, **devp}.items() if v > 1.0}
    assert not bad, f"geometry formulas do not reproduce the data: {bad} (ratio of deviation to tolerance)"
    return len(g), len(p)


# ---------------------------------------------------------------- selection
def slope_info():
    d = h.load_dataset("geogrid")
    return d.groupby("Base_ID")[["H_m", "Beta_deg", "c_kPa", "phi_deg", "gamma_kN_m3"]].first()


def pick(df, kind):
    """core = rank 1-3 at 1.30; sensitivity = rank 1 at 1.40 and 1.50. One row per distinct design."""
    key = ["N_layers", "L_over_H", "n_p_kN_per_m"] if kind == "geogrid" else ["Pos_frac", "Lp_over_H"]
    core = df[(df["target"] == 1.30) & (df["rank"] <= 3)].assign(role="core_1.30")
    sens = df[(df["target"].isin([1.40, 1.50])) & (df["rank"] == 1)].assign(role="sens_1.40_1.50")
    allr = pd.concat([core, sens])
    allr["design_key"] = allr[["Base_ID"] + key].round(4).astype(str).agg("|".join, axis=1)
    served = allr.groupby("design_key")["target"].apply(lambda s: ";".join(f"{x:.2f}" for x in sorted(set(s))))
    best_rank = allr.groupby("design_key")["rank"].min()
    allr = allr.sort_values(["role", "Base_ID", "target", "rank"])      # core_1.30 sorts before sens_...
    out = allr.drop_duplicates("design_key").copy()
    out["Serves_targets"] = out["design_key"].map(served)
    out["ML_rank_best"] = out["design_key"].map(best_rank)
    return out


def ml_columns(r, kind):
    m1, m2 = ("pred_hgb_monotonic", "pred_extratrees") if kind == "geogrid" else ("pred_hgb", "pred_extratrees")
    d = {"ML_pred_FoS_model1": r[m1], "ML_pred_FoS_model2": r[m2], "ML_min_slack_vs_target": r["min_slack"],
         "ML_nearest_tested_dist": r["nearest_tested_dist"], "ML_flag_far_from_tested": r["flag_far_from_tested"]}
    if kind == "geogrid":
        d.update({"ML_flag_L_over_H_gt_1.3": r["flag_L_over_H_gt_1.3"], "ML_flag_np_at_range_edge": r["flag_np_at_range_edge"]})
    return d


def candidate_rows(kind, slopes):
    f = f"{T}/optimal_designs_{kind}.csv"
    df = pd.read_csv(f)
    rows, counter = [], {}
    for _, r in pick(df, kind).iterrows():
        b = r["Base_ID"]
        s = slopes.loc[b]
        counter[b] = counter.get(b, 0) + 1
        tag = "VG" if kind == "geogrid" else "VP"
        did = f"{tag}{counter[b]:03d}"
        base = dict(Run_ID=f"{b}_{did}", Base_ID=b, Design_ID=did, Role=r["role"], Measure=kind,
                    ML_target=r["target"], Serves_targets=r["Serves_targets"], ML_rank=int(r["rank"]),
                    H_m=s["H_m"], Beta_deg=s["Beta_deg"], c_kPa=s["c_kPa"], phi_deg=s["phi_deg"],
                    gamma_kN_m3=s["gamma_kN_m3"], Expected_FoS_original="")
        if kind == "geogrid":
            n, lh = int(r["N_layers"]), float(r["L_over_H"])
            base.update(N_layers=n, L_over_H=lh, n_p_kN_per_m=float(r["n_p_kN_per_m"]), **geogrid_geometry(s["H_m"], n, lh),
                        ML_cost_area_m2_per_m=r["area_m2_per_m"], ML_cost_strength_NLnp=r["strength_NLnp"])
        else:
            pos, lp = float(r["Pos_frac"]), float(r["Lp_over_H"])
            base.update(Pos_frac=pos, Lp_over_H=lp, **pile_geometry(s["H_m"], s["Beta_deg"], pos, lp), **PILE_FIXED,
                        ML_cost_pile_length_m_per_m_run=r["pile_length_m_per_m_run"])
        base.update(ml_columns(r, kind))
        rows.append(base)
    return rows


def control_rows(kind, slopes):
    d = h.load_dataset("geogrid" if kind == "geogrid" else "pile6")
    if kind == "geogrid":
        d = d[d["Batch"] == "geogrid2"]
    rows = []
    for sid in CONTROL_SLOPES:
        g = d[d["Base_ID"].str.startswith(sid)]
        r = g.loc[(g["FoS"] - 1.30).abs().idxmin()]                 # the clean design closest to the target
        s = slopes.loc[r["Base_ID"]]
        base = dict(Run_ID=f"{r['Base_ID']}_{r['Design_ID']}_REPEAT", Base_ID=r["Base_ID"], Design_ID=f"{r['Design_ID']}_REPEAT",
                    Role="control_repeat", Measure=kind, ML_target="", Serves_targets="", ML_rank="",
                    H_m=s["H_m"], Beta_deg=s["Beta_deg"], c_kPa=s["c_kPa"], phi_deg=s["phi_deg"], gamma_kN_m3=s["gamma_kN_m3"],
                    Expected_FoS_original=r["FoS"])
        if kind == "geogrid":
            base.update(N_layers=int(r["N_layers"]), L_over_H=r["L_over_H"], n_p_kN_per_m=r["n_p_kN_per_m"],
                        Sv_m=r["Sv_m"], L_m=r["L_m"], Total_grid_length_m_per_m=r["Total_grid_length_m_per_m"])
        else:
            base.update(Pos_frac=r["Pos_frac"], Lp_over_H=r["Lp_over_H"], Pile_x_m=r["Pile_x_m"], Head_y_m=r["Head_y_m"],
                        Lp_m=r["Lp_m"], Tip_y_m=r["Tip_y_m"], Tip_below_toe_m=r["Tip_below_toe_m"], **PILE_FIXED)
        rows.append(base)
    return rows


def main():
    n_g, n_p = check_formats()
    print(f"geometry formulas reproduce all {n_g} geogrid and {n_p} pile reinforced rows of the batch files")
    slopes = slope_info()
    order = {"control_repeat": 0, "core_1.30": 1, "sens_1.40_1.50": 2}
    parts = {}
    for kind in ["geogrid", "pile"]:
        rows = control_rows(kind, slopes) + candidate_rows(kind, slopes)
        parts[kind] = pd.DataFrame(rows)
    allr = pd.concat(parts.values(), ignore_index=True)
    allr["_o"] = allr["Role"].map(order)
    allr = allr.sort_values(["_o", "Measure", "Base_ID", "ML_target", "ML_rank"], kind="stable").drop(columns="_o")
    allr["N_layers"] = allr["N_layers"].astype("Int64")                  # whole numbers, no "12.0"
    allr.round(5).to_csv("outputs/verify_candidates.csv", index=False)
    for kind, name in [("geogrid", "geogrid"), ("pile", "pile")]:
        q = parts[kind]
        cols = [c for c in q.columns if not c.startswith("ML_") and c not in ("Measure", "Serves_targets")]
        q = q.copy()
        q["_o"] = q["Role"].map(order)
        q.sort_values(["_o", "Base_ID"]).drop(columns="_o")[cols].dropna(axis=1, how="all").round(5).to_csv(
            f"outputs/verify_candidates_{name}.csv", index=False)
    summary(allr)


def summary(allr):
    g = pd.read_csv("data/raw/geogrid_batch2_ALL.csv")
    p = pd.read_csv("data/raw/pile6_ALL.csv")
    t_g, t_p = g["Run_time_s"].median(), p["Run_time_s"].median()
    c = allr.groupby(["Measure", "Role"]).size().unstack(fill_value=0)
    n_g, n_p = int(c.loc["geogrid"].sum()), int(c.loc["pile"].sum())
    far = int(allr["ML_flag_far_from_tested"].fillna(False).astype(bool).sum())
    L = ["VERIFICATION LIST (ML candidates to re-run in OptumGX)", "", c.to_string(), "",
         f"total runs: {n_g + n_p} (geogrid {n_g}, pile {n_p})",
         f"median run time in the batches: geogrid {t_g:.0f} s, pile {t_p:.0f} s -> about "
         f"{(n_g * t_g + n_p * t_p) / 3600:.1f} h in total on one machine (median times from {g['Machine'].nunique()} machines' data)",
         f"candidates flagged far from any tested design: {far}",
         "controls first (6 runs); verify_designs.py aborts if they do not reproduce the batch FoS within 3 %."]
    open("outputs/verify_candidates_summary.txt", "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
