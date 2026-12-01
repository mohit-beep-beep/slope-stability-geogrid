# ==========================================================
# prepare_data.py - make ML-ready copies of the batch CSVs
#
# Reads the raw CSVs (never changes them) and writes cleaned copies to
# data/processed/:
#   geogrid1_clean.csv  batch 1 (810 runs)
#   geogrid2_clean.csv  batch 2 (820 runs; the 2 FoS = 0 rows are replaced
#                       by their successful re-runs)
#   pile6_clean.csv     pile batch, 6 mesh steps (920 runs)
# plus prepare_report.txt listing every row removed or flagged and why.
#
# Added columns
#   Mesh_noise_pct      spread of FoS over the last 3 mesh steps, % of mean
#                       (pile batch only; geogrid runs have 3 steps)
#   Mesh_flag           True if the last mesh step changed FoS by > 1 %
#   Use_for_training    True for clean rows (primary model)
#   Sv_compliant        geogrid spacing <= 0.8 m
#   Batch               geogrid1 / geogrid2 / pile6
#
# Run from the project folder:
#   python scripts/ml/prepare_data.py
# Expects the raw files in data/raw/ with the names below.
# ==========================================================

import os
import sys

import numpy as np
import pandas as pd

RAW = os.path.join("data", "raw")
OUT = os.path.join("data", "processed")
FILES = {
    "geogrid1": "geogrid_batch1_ALL.csv",
    "geogrid2": "geogrid_batch2_ALL.csv",
    "pile6": "pile6_ALL.csv",
}
os.makedirs(OUT, exist_ok=True)
report = []


def mesh_noise(steps):
    try:
        v = [float(x) for x in str(steps).split(">")]
        if len(v) < 5:          # 3-step runs: no plateau to measure noise on
            return np.nan
        v = v[-3:]
        return round(100 * (max(v) - min(v)) / np.mean(v), 3)
    except ValueError:
        return np.nan


for batch, name in FILES.items():
    path = os.path.join(RAW, name)
    if not os.path.exists(path):
        print(f"MISSING: {path}")
        sys.exit(1)
    d = pd.read_csv(path)
    n0 = len(d)
    report.append(f"\n== {batch}: {name} - {n0} rows read")

    bad = d[(d["Status"] != "Success") | (d["FoS"].fillna(0) <= 0) | d["FoS_log"].isna()]
    for rid in bad["Run_ID"]:
        report.append(f"   removed {rid}: failed run or FoS <= 0 (no final mesh step)")
    d = d.drop(bad.index)

    dup = d[d["Run_ID"].duplicated(keep="last")]
    for rid in dup["Run_ID"]:
        report.append(f"   removed older duplicate of {rid}")
    d = d.drop(dup.index)

    d["Batch"] = batch
    d["Mesh_noise_pct"] = d["FoS_per_adapt_step"].apply(mesh_noise)
    d["Mesh_flag"] = d["Last_step_change_pct"].fillna(0) > 1.0
    other = d["QC_flags"].fillna("").str.replace(
        r"mesh not converged \(>[12]% last step\)", "", regex=True).str.strip("; ")
    d["Use_for_training"] = ~d["Mesh_flag"] & (other == "")
    if "Sv_m" in d:
        d["Sv_compliant"] = (d["Sv_m"] <= 0.8) | (d["Reinforced"] == "no")

    for _, r in d[~d["Use_for_training"]].iterrows():
        report.append(f"   kept but Use_for_training=False: {r['Run_ID']} "
                      f"(last step {r['Last_step_change_pct']} %, noise "
                      f"{r['Mesh_noise_pct']} %, flags: {r['QC_flags']})")

    n_bases = d["Base_ID"].nunique()
    per = d.groupby("Base_ID").size()
    report.append(f"   {len(d)} rows kept, {int(d['Use_for_training'].sum())} for training, "
                  f"{n_bases} slopes, runs per slope {per.min()}-{per.max()}")
    if d["Mesh_noise_pct"].notna().any():
        report.append(f"   mesh noise (last 3 steps): median {d['Mesh_noise_pct'].median():.2f} %, "
                      f"max {d['Mesh_noise_pct'].max():.2f} %")
    out = os.path.join(OUT, f"{batch}_clean.csv")
    d.to_csv(out, index=False)
    report.append(f"   written: {out}")

txt = "\n".join(report)
print(txt)
with open(os.path.join(OUT, "prepare_report.txt"), "w") as f:
    f.write(txt + "\n")
