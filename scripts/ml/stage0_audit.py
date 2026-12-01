# ==========================================================
# stage0_audit.py - Stage 0: load the data, run the checks, write the audit
#
# Loads six files:
#   data/raw/slope_dataset_625.csv           unreinforced set
#   data/processed/geogrid1_clean.csv        geogrid batch 1
#   data/processed/geogrid2_clean.csv        geogrid batch 2
#   data/processed/pile6_clean.csv           pile batch, 6 mesh steps (cleaned)
#   data/raw/pile6_ALL.csv                   same, raw (for a consistency check)
#   data/raw/pile_ALL.csv                    pile batch, 3 mesh steps (mesh figure only)
# Runs the checks listed in CLAUDE.md section 4 and writes outputs/data_audit.md.
# It only READS data. A failed check is written into the audit and the script
# exits with code 1, so nothing downstream runs on bad data.
#
# Run from the project folder:   python scripts/ml/stage0_audit.py
# ==========================================================

import os
import sys

import numpy as np
import pandas as pd

PATHS = {
    "slope625": "data/raw/slope_dataset_625.csv",
    "geogrid1": "data/processed/geogrid1_clean.csv",
    "geogrid2": "data/processed/geogrid2_clean.csv",
    "pile6": "data/processed/pile6_clean.csv",
    "pile6_raw": "data/raw/pile6_ALL.csv",
    "pile3_raw": "data/raw/pile_ALL.csv",
}
OUT = "outputs/data_audit.md"
checks = []          # (passed, text)


def check(ok, text):
    checks.append((bool(ok), text))


def load():
    data = {}
    for key, path in PATHS.items():
        if not os.path.exists(path):
            print(f"MISSING: {path}")
            sys.exit(1)
        data[key] = pd.read_csv(path)
    return data


def check_625(d):
    check(len(d) == 625, f"625 set has {len(d)} rows (expect 625)")
    check((d["Status"] == "Success").all(), "625 set: all Status == Success")
    g = d["Geometry_ID"].value_counts()
    check(sorted(g.index) == ["G1", "G2", "G3", "G4", "G5"] and (g == 125).all(),
          "625 set: five geometries x 125 soils")
    check(set(d["Slope_Height_m"].unique()) == {7, 10}, "625 set: H in {7, 10}")
    check(d["Cohesion_kPa"].between(5, 25).all(), "625 set: c in 5-25 kPa")
    check(d["Friction_Angle_deg"].between(20, 40).all(), "625 set: phi in 20-40 deg")
    check(d["Unit_Weight_Dry_kN_m3"].between(16, 20).all(), "625 set: gamma in 16-20")
    fos = d["Factor_of_Safety"]
    check(abs(fos.mean() - 1.88) < 0.01 and abs(fos.max() - 3.74) < 0.01,
          f"625 set: FoS mean {fos.mean():.3f} (expect 1.88), max {fos.max():.3f} (expect 3.74)")


def check_batch(d, name, n_rows, n_slopes, per_slope, n_train):
    check(len(d) == n_rows, f"{name}: {len(d)} rows (expect {n_rows})")
    check(d["Base_ID"].nunique() == n_slopes, f"{name}: {d['Base_ID'].nunique()} slopes (expect {n_slopes})")
    per = d.groupby("Base_ID").size()
    check((per == per_slope).all(), f"{name}: runs per slope {per.min()}-{per.max()} (expect {per_slope})")
    check(set(d["Reinforced"].unique()) <= {"yes", "no"}, f"{name}: Reinforced is yes/no strings")
    n_no = d[d["Reinforced"] == "no"].groupby("Base_ID").size()
    check(len(n_no) == n_slopes and (n_no == 1).all(), f"{name}: exactly one unreinforced run per slope")
    check((d["Status"] == "Success").all(), f"{name}: all Status == Success")
    check((d["FoS"] > 0).all(), f"{name}: all FoS > 0")
    n_ok = int(d["Use_for_training"].sum())
    check(n_ok == n_train, f"{name}: {n_ok} rows with Use_for_training (expect {n_train})")
    ref = d[d["Reinforced"] == "no"].set_index("Base_ID")["FoS"]
    rein = d[d["Reinforced"] == "yes"]
    gap = (rein["FoS_unreinforced"] - rein["Base_ID"].map(ref)).abs().max()
    check(gap < 1e-6, f"{name}: FoS_unreinforced column equals the 'no' run of its slope (max gap {gap:.2g})")


def check_geogrid_details(g1, g2):
    check(g1["N_layers"].notna()[g1["Reinforced"] == "yes"].all(), "geogrid1: N_layers filled for reinforced runs")
    sv2 = g2.loc[g2["Reinforced"] == "yes", "Sv_m"]
    check(sv2.max() <= 0.8, f"geogrid2: max Sv {sv2.max():.3f} m (expect <= 0.8)")
    sv1 = g1.loc[g1["Reinforced"] == "yes", "Sv_m"]
    check(0.7 <= sv1.min() and sv1.max() <= 3.35, f"geogrid1: Sv range {sv1.min():.2f}-{sv1.max():.2f} m (expect about 0.7-3.3)")
    off = g2[(~g2["Use_for_training"])]["Run_ID"].tolist()
    check(len(off) == 1 and "S17_G4_C5_P20_G19_D001" in off[0], f"geogrid2: Use_for_training False rows = {off}")
    both = set(g1["Base_ID"]) & set(g2["Base_ID"])
    check(len(both) == 10, f"{len(both)} Base_IDs appear in both geogrid batches (expect 10, S01-S10)")


def check_pile(p, raw6, raw3):
    check(len(raw6) == 920 and len(raw3) == 920, f"raw pile files: {len(raw6)} and {len(raw3)} rows (expect 920 each)")
    check(set(p["Run_ID"]) == set(raw6["Run_ID"]), "pile6_clean has the same Run_IDs as pile6_ALL")
    n_off = int((~p["Use_for_training"]).sum())
    check(n_off == 25, f"pile6: {n_off} rows with Use_for_training False (expect 25)")
    for col, val in [("Diameter_saved", 600), ("Spacing_m", 1.8), ("Lateral_kN_per_m", 300)]:
        # Diameter_saved is text such as "600 mm": keep the number part
        s = p.loc[p["Reinforced"] == "yes", col].dropna()
        u = pd.to_numeric(s.astype(str).str.extract(r"([\d.]+)")[0]).unique()
        unit = " mm" if col == "Diameter_saved" else ""
        check(len(u) == 1 and abs(u[0] - val) < 1e-9, f"pile6: {col} constant = {[float(x) for x in u]}{unit} (expect {val})")
    pr = p.loc[p["Reinforced"] == "yes"]
    check(pr["Pos_frac"].between(0.1, 0.9).all() and pr["Lp_over_H"].between(0.5, 1.5).all(),
          "pile6: Pos_frac in 0.1-0.9 and Lp/H in 0.5-1.5")
    n_big = int((raw3["Last_step_change_pct"].abs() > 2).sum())
    check(n_big == 141, f"pile_ALL (3 steps): {n_big} runs with > 2 % change in last step (expect 141)")


def fos0_agreement(g1, g2, p):
    """FoS_unreinforced per Base_ID in each batch; geogrid1 vs geogrid2 is the key check."""
    f = lambda d: d[d["Reinforced"] == "no"].set_index("Base_ID")["FoS"]
    t = pd.DataFrame({"geogrid1": f(g1), "geogrid2": f(g2), "pile6": f(p)})
    t["g1_vs_g2_pct"] = 100 * (t["geogrid1"] - t["geogrid2"]) / t["geogrid2"]
    t["pile_vs_g2_pct"] = 100 * (t["pile6"] - t["geogrid2"]) / t["geogrid2"]
    both = t.dropna(subset=["g1_vs_g2_pct"])
    worst = both["g1_vs_g2_pct"].abs().max()
    check(worst <= 1.0, f"FoS0 agreement geogrid1 vs geogrid2 on S01-S10: max |diff| {worst:.2f} % (limit 1 %)")
    return t


def md_table(df, floatfmt="{:.3f}"):
    cols = list(df.columns)
    lines = ["| " + " | ".join(str(c) for c in cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        cells = [floatfmt.format(v) if isinstance(v, (float, np.floating)) else str(v) for v in r]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def ranges_table(d, cols):
    rows = [(c, d[c].min(), d[c].max(), d[c].nunique()) for c in cols if c in d]
    return md_table(pd.DataFrame(rows, columns=["variable", "min", "max", "n_unique"]))


def missing_table(d):
    m = d.isna().sum()
    m = m[m > 0]
    if m.empty:
        return "none"
    return md_table(m.rename("missing").reset_index().rename(columns={"index": "column"}), "{:.0f}")


def slope_table(g1, g2, p):
    base = g2[g2["Reinforced"] == "no"].set_index("Base_ID")
    t = base[["H_m", "Beta_deg", "c_kPa", "phi_deg", "gamma_kN_m3"]].copy()
    t["FoS0_g2"] = base["FoS"]
    t["FoS0_g1"] = g1[g1["Reinforced"] == "no"].set_index("Base_ID")["FoS"]
    t["FoS0_pile"] = p[p["Reinforced"] == "no"].set_index("Base_ID")["FoS"]
    return t.reset_index()


def write_audit(data, fos0, slopes):
    g1, g2, p = data["geogrid1"], data["geogrid2"], data["pile6"]
    n_fail = sum(1 for ok, _ in checks if not ok)
    L = ["# Data audit (Stage 0)", "",
         "Made by `scripts/ml/stage0_audit.py`. Simulation data only; no field data.", "",
         f"## Checks: {len(checks) - n_fail} passed, {n_fail} failed", ""]
    L += [f"- {'PASS' if ok else '**FAIL**'}: {t}" for ok, t in checks]

    L += ["", "## Row counts and training rows", ""]
    rows = [(k, len(d), int(d["Use_for_training"].sum()) if "Use_for_training" in d else "n/a")
            for k, d in data.items()]
    L.append(md_table(pd.DataFrame(rows, columns=["file", "rows", "use_for_training"])))

    L += ["", "## Variable ranges", "", "### 625 set", "",
          ranges_table(data["slope625"], ["Slope_Height_m", "Slope_Angle_deg", "Cohesion_kPa",
                                          "Friction_Angle_deg", "Unit_Weight_Dry_kN_m3", "Factor_of_Safety"])]
    for name, d in [("geogrid1", g1), ("geogrid2", g2)]:
        L += ["", f"### {name} (reinforced runs)", "",
              ranges_table(d[d["Reinforced"] == "yes"], ["N_layers", "Sv_m", "L_over_H", "L_m", "n_p_kN_per_m",
                                                         "Total_grid_length_m_per_m", "FoS", "Improvement_ratio"])]
    L += ["", "### pile6 (reinforced runs)", "",
          ranges_table(p[p["Reinforced"] == "yes"], ["Pos_frac", "Lp_over_H", "Lp_m", "FoS", "Improvement_ratio"])]

    L += ["", "## Slopes S01-S20 (applicability domain)", "", ranges_table(slopes, ["H_m", "Beta_deg", "c_kPa", "phi_deg",
                                                                                   "gamma_kN_m3", "FoS0_g2"]),
          "", md_table(slopes)]

    L += ["", "## FoS_unreinforced by batch (each batch has its own domain)", "",
          "g1_vs_g2_pct is the check that matters (S01-S10 only). pile_vs_g2_pct is information only: "
          "the pile domain has a deeper base (2H), so a difference is expected.", "",
          md_table(fos0.reset_index(), "{:.3f}")]

    L += ["", "## Runs per slope", ""]
    for name, d in [("geogrid1", g1), ("geogrid2", g2), ("pile6", p)]:
        per = d.groupby("Base_ID").size()
        L.append(f"- {name}: {len(per)} slopes, {per.min()}-{per.max()} runs each")

    L += ["", "## Missing values", ""]
    for name, d in data.items():
        L += [f"### {name}", "", missing_table(d), ""]

    L += ["## QC flags still present in cleaned files", ""]
    for name in ["geogrid1", "geogrid2", "pile6"]:
        q = data[name]["QC_flags"].fillna("").value_counts()
        q = q[q.index != ""]
        L.append(f"- {name}: " + ("; ".join(f"{k} ({v})" for k, v in q.items()) if len(q) else "none"))

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as f:
        f.write("\n".join(L) + "\n")


def main():
    data = load()
    check_625(data["slope625"])
    check_batch(data["geogrid1"], "geogrid1", 810, 10, 81, 810)
    check_batch(data["geogrid2"], "geogrid2", 820, 20, 41, 819)
    check_batch(data["pile6"], "pile6", 920, 20, 46, 895)
    check_geogrid_details(data["geogrid1"], data["geogrid2"])
    check_pile(data["pile6"], data["pile6_raw"], data["pile3_raw"])
    fos0 = fos0_agreement(data["geogrid1"], data["geogrid2"], data["pile6"])
    slopes = slope_table(data["geogrid1"], data["geogrid2"], data["pile6"])
    write_audit(data, fos0, slopes)
    for ok, t in checks:
        print(("PASS  " if ok else "FAIL  ") + t)
    n_fail = sum(1 for ok, _ in checks if not ok)
    print(f"\n{len(checks) - n_fail} passed, {n_fail} failed -> {OUT}")
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
