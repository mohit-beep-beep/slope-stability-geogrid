# ==========================================================
# verify_designs.py - re-run the ML candidate designs in OptumGX (Stage 8 -> Stage 9)
#
# NOT RUN BY CLAUDE (needs an OptumGX licence). Run it yourself in the OptumGX IDE:
#     python verify_designs.py
# Put verify_candidates.csv (from outputs/) in the folder you run it from.
#
# What it does
#   * reads verify_candidates.csv and runs the rows whose Role is in ROLES_TO_RUN, in file order
#     (controls first, then core, then sensitivity)
#   * CONTROL RUNS are designs that were already simulated in the batches. They must reproduce the old
#     FoS within GATE_TOL; if not, the script stops before any candidate is run (it means the settings
#     here differ from the batch script that made the data)
#   * every finished run is appended to Verification_Runs/verify_results.csv straight away; re-running the
#     script skips Run_IDs that already succeeded, so it can be stopped and restarted
#
# Built from pilot_reinforcement_3.py (the only OptumGX script that was available when this was written;
# batch_geogrid_2.py and batch_pile_v2.py were NOT available). Settings follow CLAUDE.md:
#   OptumGX 2D FELA, factor of safety, mixed elements, 1000 starting elements, mesh adaptivity,
#   3 adaptivity steps (geogrid) / 6 (pile).
#   Geogrid: horizontal layers, equal spacing, first layer half a spacing above the toe, from the face into
#            the slope, EA = 1000 kN/m, roughness 1, strength not reduced in the FoS search.
#            Domain: left 3H, right 2H, base 1H.
#   Pile:    one vertical row, head on the slope face, 0.6 m diameter, 1.8 m spacing, lateral strength 300 kN/m,
#            E = 25 GPa. Domain: left 3H, right 2H, base 2H. Pile bending/shear failure is NOT modelled.
#
# !! CHECK BEFORE THE FIRST REAL RUN (values I could not read from the batch scripts) !!
#   PILE["axial_strength"] = 100 and PILE["base_strength"] = 500 are the pilot values. If batch_pile_v2.py used
#   other numbers, edit them here. The control runs will show a mismatch if it matters.
#   SOIL E = 20 and nu = 0.3 are the pilot values (FoS does not depend on E in limit analysis).
# ==========================================================

from OptumGX import *
import csv
import math
import os
import re
import socket
import time
import traceback
import zipfile
from datetime import datetime

# ---------------- what to run ----------------
CANDIDATES_CSV = os.path.join(os.getcwd(), "verify_candidates.csv")
ROLES_TO_RUN = ["control_repeat", "core_1.30", "sens_1.40_1.50"]   # remove a role to skip it
GATE_TOL = 0.03                 # controls must reproduce the batch FoS within 3 %
KEEP_PROJECTS = True            # keep the .gxx files (they can be large); False deletes them after reading FoS
MACHINE = socket.gethostname()

# ---------------- fixed settings ----------------
SOIL_E, SOIL_NU = 20, 0.3
GEOGRID = dict(EA=1000.0, nu=0.3, roughness=1, reducible_strength="no")
PILE = dict(diameter_mm=600.0, spacing=1.8, young_modulus=2.5e7,          # kPa = 25 GPa
            axial_strength=100.0, lateral_strength=300.0, base_strength=500.0, reducible_strength="no")
ADAPT = {"geogrid": 3, "pile": 6}
BASE_DEPTH = {"geogrid": 1.0, "pile": 2.0}                                # base depth in multiples of H
L_LEFT_H, L_RIGHT_H = 3.0, 2.0

OUT_DIR = os.path.join(os.getcwd(), "Verification_Runs")
os.makedirs(OUT_DIR, exist_ok=True)
RESULTS_CSV = os.path.join(OUT_DIR, "verify_results.csv")

LINE = re.compile(r"^\d+:(\d+)\s+(\d+)\s+([\d.]+)\s+(Stable|Unstable)\s+(\d+)")
FINAL = re.compile(r"FACTOR OF SAFETY\s*=\s*([\d.]+),\s*MOBILIZED VOLUME\s*=\s*([\d.]+)")


def parse_log(path):
    """FoS at the end of every adaptivity step, final element count, volume (same as the pilots)."""
    out = {}
    try:
        with zipfile.ZipFile(path) as z:
            log = z.read("run_log.txt").decode("utf-8", "replace")
    except Exception as e:
        return {"log_error": str(e)}
    m = FINAL.search(log)
    if m:
        out["fos_log"], out["volume"] = float(m.group(1)), float(m.group(2))
    steps = {}
    for line in log.splitlines():
        m = LINE.match(line.strip())
        if m:
            steps.setdefault(int(m.group(1)), []).append((float(m.group(3)), m.group(4), int(m.group(5))))
    if steps:
        last = steps[max(steps)]
        out["elements"] = last[-1][2]
        out["fos_steps"] = [v[-1][0] for _, v in sorted(steps.items())]
    return out


def qc_flags(steps, wanted_steps):
    """Same wording as the batch data: 'mesh not converged (>1% last step)' / '(>2% last step)'."""
    if not steps or len(steps) < 2:
        return "", None
    change = 100 * abs(steps[-1] - steps[-2]) / steps[-2]
    flag = "mesh not converged (>2% last step)" if change > 2 else "mesh not converged (>1% last step)" if change > 1 else ""
    if len(steps) < wanted_steps:
        flag = (flag + "; " if flag else "") + f"only {len(steps)} adaptivity steps logged"
    return flag, round(change, 3)


def build_and_run(row, path):
    """Builds one OptumGX project for the row, runs it, returns the FoS."""
    kind = row["Measure"]
    H, beta = float(row["H_m"]), float(row["Beta_deg"])
    run = H / math.tan(math.radians(beta))
    l_left, l_right, d_base = L_LEFT_H * H, L_RIGHT_H * H, BASE_DEPTH[kind] * H
    # crest edge at (0, 0), toe at (run, -H)
    poly = [[-l_left, 0.0], [0.0, 0.0], [run, -H], [run + l_right, -H],
            [run + l_right, -H - d_base], [-l_left, -H - d_base]]
    inside = [run + l_right / 2, -H - d_base / 2]
    left_point = [-l_left / 2, -H - d_base / 2]

    def x_face(y):
        return run * (-y) / H

    gx = GX()
    prj = gx.create_project(f"Verify_{row['Run_ID']}")
    soil = prj.MohrCoulomb(name="Soil", E=SOIL_E, nu=SOIL_NU, c=float(row["c_kPa"]), phi=float(row["phi_deg"]),
                           gamma_dry=float(row["gamma_kN_m3"]), gamma_sat=float(row["gamma_kN_m3"]))
    model = prj.get_model()[0]
    stage = model.create_stage("Stage_1")
    model.add_polygon(points=poly)

    mids = []
    if kind == "geogrid":
        n, length = int(float(row["N_layers"])), float(row["L_m"])        # CSV may hold "12" or "12.0"
        sv = H / n
        for i in range(n):                                   # first layer half a spacing above the toe
            y = -H + sv * (i + 0.5)
            xf = x_face(y)
            p0, p1 = [xf - length, y], [xf, y]
            model.add_line(p0, p1)
            mids.append([(p0[0] + p1[0]) / 2, y])
    else:
        xp = run * float(row["Pos_frac"])
        ytop = -H * xp / run                                 # pile head on the slope face
        tip = float(row["Tip_y_m"])
        p0, p1 = [xp, ytop], [xp, tip]
        model.add_line(p0, p1)
        mids.append([xp, (p0[1] + p1[1]) / 2])

    for pt in (inside, left_point):                          # soil in every region (a pile line may split the domain)
        model.set_solid(shapes=model.select(p0=pt, types="face"), material=soil)

    if kind == "geogrid":
        gg = prj.Geogrid(name="Geogrid", n_p=float(row["n_p_kN_per_m"]), EA=GEOGRID["EA"], nu=GEOGRID["nu"],
                         gamma_dry=0, gamma_sat=0, permeable="yes", reducible_strength=GEOGRID["reducible_strength"])
        for mid in mids:
            model.set_geogrid(shapes=model.select(p0=mid, types="edge"), material=gg, roughness=GEOGRID["roughness"],
                              tension_cutoff=False, compression_cutoff=False)
    else:
        pr = prj.PileRow(name="PileRow", pile_type="massive_circular", diameter=PILE["diameter_mm"],
                         young_modulus=PILE["young_modulus"], spacing=PILE["spacing"],
                         axial_strength=PILE["axial_strength"], lateral_strength=PILE["lateral_strength"],
                         base_strength=PILE["base_strength"], reducible_strength=PILE["reducible_strength"])
        model.set_pilerow(shapes=model.select(p0=mids[0], types="edge"), material=pr)

    model.set_standard_fixities()
    model.zoom_all()
    stage.set_analysis_properties(analysis_type="factor_of_safety", element_type="mixed", no_of_elements=1000,
                                  mesh_adaptivity=True, adaptivity_iterations=ADAPT[kind])
    prj.run_analysis()
    fos = stage.output.global_results.factor_of_safety
    gx.save_project(file_path=path)
    return fos


def load_done():
    done = {}
    if os.path.exists(RESULTS_CSV):
        with open(RESULTS_CSV, newline="") as f:
            for r in csv.DictReader(f):
                if r["Status"] == "Success" and r["FoS"]:
                    done[r["Run_ID"]] = float(r["FoS"])
    return done


def append_result(rec):
    new = not os.path.exists(RESULTS_CSV) or os.path.getsize(RESULTS_CSV) == 0
    with open(RESULTS_CSV, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rec.keys()))
        if new:
            w.writeheader()
        w.writerow(rec)


def run_one(row):
    path = os.path.join(OUT_DIR, f"Verify_{row['Run_ID']}.gxx")
    status, fos, step_note = "Failed", None, ""
    t0 = time.perf_counter()
    try:
        fos = build_and_run(row, path)
        status = "Success"
    except Exception:
        step_note = traceback.format_exc().strip().splitlines()[-1]
        traceback.print_exc()
    log = parse_log(path) if status == "Success" else {}
    flags, change = qc_flags(log.get("fos_steps"), ADAPT[row["Measure"]])
    rec = dict(Run_ID=row["Run_ID"], Base_ID=row["Base_ID"], Design_ID=row["Design_ID"], Role=row["Role"],
               Measure=row["Measure"], ML_target=row.get("ML_target", ""),
               Design=(f"N={row['N_layers']} L/H={row['L_over_H']} n_p={row['n_p_kN_per_m']}" if row["Measure"] == "geogrid"
                       else f"Pos={row['Pos_frac']} Lp/H={row['Lp_over_H']}"),
               Status=status, FoS=fos, FoS_log=log.get("fos_log"),
               FoS_per_adapt_step=" > ".join(f"{v:.4f}" for v in log.get("fos_steps", [])),
               Last_step_change_pct=change, Elements_final=log.get("elements"),
               Mobilized_volume_m3_per_m=log.get("volume"), QC_flags=flags + (" | " + step_note if step_note else ""),
               ML_pred_FoS_model1=row.get("ML_pred_FoS_model1", ""), ML_pred_FoS_model2=row.get("ML_pred_FoS_model2", ""),
               Expected_FoS_original=row.get("Expected_FoS_original", ""),
               Run_time_s=round(time.perf_counter() - t0, 2), Machine=MACHINE,
               Timestamp=datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    append_result(rec)
    if not KEEP_PROJECTS and os.path.exists(path):
        os.remove(path)
    return rec


def gate_controls(done, rows):
    """Stop if the control runs do not reproduce the batch FoS."""
    bad = []
    for r in rows:
        if r["Role"] != "control_repeat":
            continue
        exp, got = float(r["Expected_FoS_original"]), done.get(r["Run_ID"])
        if got is None:
            bad.append(f"{r['Run_ID']}: no result")
        elif abs(got / exp - 1) > GATE_TOL:
            bad.append(f"{r['Run_ID']}: FoS {got:.4f} vs batch {exp:.4f} ({100 * (got / exp - 1):+.1f} %)")
    return bad


def main():
    with open(CANDIDATES_CSV, newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["Role"] in ROLES_TO_RUN]
    done = load_done()
    print(f"{len(rows)} runs requested, {sum(1 for r in rows if r['Run_ID'] in done)} already done")
    gate_checked = False
    for i, row in enumerate(rows, 1):
        if row["Role"] != "control_repeat" and not gate_checked and "control_repeat" in ROLES_TO_RUN:
            bad = gate_controls(done, rows)
            if bad:
                print("\nSTOP: control runs do not reproduce the batch results:\n  " + "\n  ".join(bad) +
                      "\nCheck PILE / GEOGRID settings against the batch scripts before running candidates.")
                return
            print("\nControl runs reproduce the batch FoS within", f"{100 * GATE_TOL:.0f} %: continuing with candidates")
            gate_checked = True
        if row["Run_ID"] in done:
            continue
        print(f"\n[{i}/{len(rows)}] {row['Run_ID']}  ({row['Role']}, {row['Measure']})")
        rec = run_one(row)
        if rec["Status"] == "Success":
            done[rec["Run_ID"]] = float(rec["FoS"])
            print(f"   FoS = {float(rec['FoS']):.4f}   steps {rec['FoS_per_adapt_step']}   {rec['QC_flags']}")
    print("\nDone. Results in", RESULTS_CSV, "- send this file back for Stage 9.")


main()
