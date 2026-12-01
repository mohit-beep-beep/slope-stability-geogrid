# ==========================================================
# OPTUMGX PILOT 3: PILE-ROW SENSITIVITY (8 runs)
#
# Pilot 3 question: how much does the pile-row FoS depend on the assumed
# soil-pile lateral strength (no pile bending failure is modelled), and is
# the pile mesh converged? Pile at mid-slope (best position in pilot 2).
#   R1-R5: lateral_strength 30, 100, 300, 1000, 3000 kN/m
#          (Broms-type estimates for a 0.6 m pile: ~27 kN/m from cohesion
#           c = 5 kPa alone, ~370 kN/m from friction at 5 m depth)
#   R6:    lateral 300 kN/m with 5 adaptivity iterations (mesh check)
#   R7:    lateral 300 kN/m, pile 1.2 m spacing (2D) instead of 1.8 m
#
# Pilot 1 findings: grids at 0.8H/1.2H fail by pull-out (mechanism behind
# the grid ends), so strength and reducible_strength made no difference;
# the pile run was invalid (pile line to the base split the domain and the
# left part had no soil; diameter is read in mm, stored as 0.6 mm).
#
# Pilot 2 checks:
#   Q1/Q2 long weak grids (rupture governs): does reducible_strength matter?
#   Q3/Q4 long grids 40 kN/m at 1.6H and 2.0H: strength and length effects.
#   Q5-Q7 pile row at upper third / middle / lower third of the slope,
#         soil assigned on BOTH sides, tip 0.5H below toe level (not at the
#         base), diameter entered in mm; all stored pile settings read back.
#
# Original pilot-1 purpose: check, before any large batch, that
#   1. geogrids and pile rows are built and assigned correctly,
#   2. FoS rises with reinforcement and responds sensibly to
#      length, strength and number of layers,
#   3. the effect of reducible_strength (is the geogrid strength
#      reduced together with the soil in the FoS search?),
#   4. the reinforced mechanism stays inside the (enlarged) domain.
#
# Slope: G5 (H = 10 m, beta = 45 deg), soil c = 5 kPa, phi = 20 deg,
#        gamma = 20 kN/m3 (case C3; FoS 0.699 unreinforced in the 625 runs).
# Domain enlarged for reinforcement: left 3H, right 2H, base 1H.
#
# ASSUMED VALUES (to be replaced by datasheet values before batches):
#   Geogrid long-term design strength n_p = 40 kN/m, EA = 1000 kN/m
#   (FoS does not depend on EA), interface roughness = 1.
#   Pile row: API smoke test only (values from the OptumGX example,
#   scaled to a 0.6 m bored pile at 1.8 m spacing).
#
# Run in the OptumGX IDE:   python pilot_reinforcement.py
# Writes ONLY to the new folder "Pilot_Reinforcement".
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

# ---------------- slope, soil, domain ----------------
H, BETA = 10.0, 45.0
RUN = H / math.tan(math.radians(BETA))
SOIL = dict(c=5.0, phi=20.0, gamma=20.0)
L_LEFT, L_RIGHT, D_BASE = 3 * H, 2 * H, 1 * H
FOS_625 = 0.6994365453720093          # same slope and soil, 625-run domain

# crest edge at (0,0), toe at (RUN, -H)
POLY = [[-L_LEFT, 0.0], [0.0, 0.0], [RUN, -H], [RUN + L_RIGHT, -H],
        [RUN + L_RIGHT, -H - D_BASE], [-L_LEFT, -H - D_BASE]]
INSIDE = [RUN + L_RIGHT / 2, -H - D_BASE / 2]   # below the toe bench


def x_face(y):
    """x of the slope face at elevation y (0 at crest, -H at toe)."""
    return RUN * (-y) / H


ANALYSIS = dict(analysis_type="factor_of_safety", element_type="mixed",
                no_of_elements=1000, mesh_adaptivity=True,
                adaptivity_iterations=3)

# ---------------- pilot runs ----------------
# kind, n_layers, L/H, n_p (kN/m), reducible, pile position (fraction of run from crest)
RUNS = [
    ("R0_unreinforced", "none", 0, 0, 0, None, None),
    ("R1_pile_lat30", "pile", 0, 0, 0, "no", 0.5),
    ("R2_pile_lat100", "pile", 0, 0, 0, "no", 0.5),
    ("R3_pile_lat300", "pile", 0, 0, 0, "no", 0.5),
    ("R4_pile_lat1000", "pile", 0, 0, 0, "no", 0.5),
    ("R5_pile_lat3000", "pile", 0, 0, 0, "no", 0.5),
    ("R6_pile_lat300_adapt5", "pile", 0, 0, 0, "no", 0.5),
    ("R7_pile_lat300_s1.2", "pile", 0, 0, 0, "no", 0.5),
]
LATERAL = {"R1": 30.0, "R2": 100.0, "R3": 300.0, "R4": 1000.0, "R5": 3000.0,
           "R6": 300.0, "R7": 300.0}
SPACING = {"R7": 1.2}
ADAPT = {"R6": 5}

# Pile row: 0.6 m bored RCC piles at 1.8 m spacing (3 diameters).
# Diameter is entered in mm (OptumGX stored 0.6 -> "0.6 mm" in pilot 1).
# Soil-interaction strengths are still the OptumGX example values:
# replace with computed values before any batch.
PILE = dict(diameter_mm=600.0, spacing=1.8, young_modulus=2.5e7,  # kPa
            axial_strength=100.0, lateral_strength=1000.0,
            base_strength=500.0)
PILE_TIP_Y = -H - 0.5 * H          # 0.5H below toe level, above the base
LEFT_POINT = [-L_LEFT / 2, -H - D_BASE / 2]    # soil left of any pile

# ---------------- output ----------------
out_dir = os.path.join(os.getcwd(), "Pilot_Reinforcement_3")
os.makedirs(out_dir, exist_ok=True)
csv_path = os.path.join(out_dir, "pilot_results.csv")
report_path = os.path.join(out_dir, "pilot_report.txt")

LINE = re.compile(r"^\d+:(\d+)\s+(\d+)\s+([\d.]+)\s+(Stable|Unstable)\s+(\d+)")
FINAL = re.compile(r"FACTOR OF SAFETY\s*=\s*([\d.]+),\s*MOBILIZED VOLUME\s*=\s*([\d.]+)")


def parse_log(path):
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
            steps.setdefault(int(m.group(1)), []).append(
                (float(m.group(3)), m.group(4), int(m.group(5))))
    if steps:
        last = steps[max(steps)]
        out["elements"] = last[-1][2]
        # FoS at the end of each adaptivity step (convergence check)
        out["fos_per_step"] = " > ".join(f"{v[-1][0]:.3f}" for _, v in sorted(steps.items()))
    return out


def grid_layers(n):
    """Elevations of n equally spaced layers, first at Sv/2 above the toe."""
    sv = H / n
    return [-H + sv * (i + 0.5) for i in range(n)]


gx = GX()
rows = []

for rid, kind, n_layers, LH, n_p, reducible, pile_pos in RUNS:
    print("\n" + "=" * 60 + f"\nRUN {rid}")
    path = os.path.join(out_dir, f"Pilot_{rid}.gxx")
    status, fos, step = "Failed", None, "start"
    t0 = time.perf_counter()
    try:
        step = "create_project"
        prj = gx.create_project(f"Pilot_{rid}")
        soil = prj.MohrCoulomb(name="Soil", E=20, nu=0.3, c=SOIL["c"],
                               phi=SOIL["phi"], gamma_dry=SOIL["gamma"],
                               gamma_sat=SOIL["gamma"])
        model = prj.get_model()[0]
        stage = model.create_stage("Stage_1")
        step = "geometry"
        model.add_polygon(points=POLY)

        lines = []
        if kind == "grid":
            L = LH * H
            for y in grid_layers(n_layers):
                xf = x_face(y)
                p0, p1 = [xf - L, y], [xf, y]
                model.add_line(p0, p1)
                lines.append(([(p0[0] + p1[0]) / 2, y]))
        elif kind == "pile":
            xp = RUN * pile_pos
            ytop = -H * xp / RUN                      # on the slope face
            p0, p1 = [xp, ytop], [xp, PILE_TIP_Y]
            model.add_line(p0, p1)
            lines.append([xp, (p0[1] + p1[1]) / 2])

        step = "soil"
        # assign soil to every region (a pile line may split the domain)
        for pt in (INSIDE, LEFT_POINT):
            model.set_solid(shapes=model.select(p0=pt, types="face"),
                            material=soil)

        if kind == "grid":
            step = "geogrid material"
            gg = prj.Geogrid(name="Geogrid", n_p=n_p, EA=1000.0, nu=0.3,
                             gamma_dry=0, gamma_sat=0, permeable="yes",
                             reducible_strength=reducible)
            step = "set_geogrid"
            for mid in lines:
                model.set_geogrid(shapes=model.select(p0=mid, types="edge"),
                                  material=gg, roughness=1,
                                  tension_cutoff=False,
                                  compression_cutoff=False)
        elif kind == "pile":
            step = "pilerow material"
            pr = prj.PileRow(name="PileRow", pile_type="massive_circular",
                             diameter=PILE["diameter_mm"],
                             young_modulus=PILE["young_modulus"],
                             spacing=SPACING.get(rid[:2], PILE["spacing"]),
                             axial_strength=PILE["axial_strength"],
                             lateral_strength=LATERAL[rid[:2]],
                             base_strength=PILE["base_strength"],
                             reducible_strength=reducible)
            step = "set_pilerow"
            model.set_pilerow(shapes=model.select(p0=lines[0], types="edge"),
                              material=pr)

        step = "fixities/analysis"
        model.set_standard_fixities()
        model.zoom_all()
        stage.set_analysis_properties(**dict(ANALYSIS, adaptivity_iterations=ADAPT.get(rid[:2], 3)))
        step = "run_analysis"
        prj.run_analysis()
        fos = stage.output.global_results.factor_of_safety
        step = "save"
        gx.save_project(file_path=path)
        status = "Success"
        print("FoS =", fos)
    except Exception:
        status = f"Failed at {step}"
        print(status)
        traceback.print_exc()

    log = parse_log(path) if status == "Success" else {}
    pile_saved = ""
    if status == "Success" and kind == "pile":
        try:
            with zipfile.ZipFile(path) as z:
                x = z.read("Project.xml").decode("utf-8", "replace")
            i = x.find('MaterialName="PileRow"')
            j = x.rfind("<Material", 0, i)
            tag = x[j:x.find(">", i) + 1]
            body = x[j:x.find("</Material>", i)]
            attrs = re.findall(r'(\w+)="([^"]*)"', tag)
            keep = [f"{k}={v}" for k, v in attrs
                    if k in ("PileType", "Diameter", "Width", "WallThickness",
                             "MomentOfInertia", "Spacing", "ElasticZone",
                             "ElasticZoneSize", "MaterialReduce")]
            consts = re.findall(r'Constant="([^"]*)"', body)
            pile_saved = "; ".join(keep) + " | values: " + "; ".join(consts)
        except Exception as e:
            pile_saved = f"read-back failed: {e}"
    rows.append(dict(Run_ID=rid, Kind=kind, N_layers=n_layers,
                     Length_over_H=LH, n_p_kN_per_m=n_p,
                     Reducible_strength=reducible or "",
                     Status=status, FoS=fos, FoS_log=log.get("fos_log"),
                     FoS_per_adapt_step=log.get("fos_per_step"),
                     Elements_final=log.get("elements"),
                     Mobilized_volume=log.get("volume"),
                     Run_time_s=round(time.perf_counter() - t0, 2),
                     Pile_position=("" if pile_pos is None else round(pile_pos, 3)),
                     Pile_settings_as_saved=pile_saved,
                     Project_file=path if status == "Success" else "",
                     Hostname=socket.gethostname(),
                     Timestamp=datetime.now().strftime("%Y-%m-%d %H:%M:%S")))

with open(csv_path, "a", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    if f.tell() == 0:
        w.writeheader()
    w.writerows(rows)

# ---------------- report ----------------
base = next((r["FoS"] for r in rows if r["Run_ID"].startswith("R0") and r["FoS"]), None)
R = ["PILOT 3 - PILE-ROW SENSITIVITY on G5, c=5 kPa, phi=20 deg, gamma=20",
     f"Run {datetime.now():%Y-%m-%d %H:%M} on {socket.gethostname()}",
     f"Domain: left {L_LEFT} m, right {L_RIGHT} m, base {D_BASE} m "
     f"(625-run domain FoS was {FOS_625:.4f})", "=" * 66]
for r in rows:
    line = f"{r['Run_ID']:32s} {r['Status']:22s}"
    if r["FoS"]:
        f_ = float(r["FoS"])
        line += f" FoS {f_:.4f}"
        if base:
            line += f"  ratio {f_ / base:.3f}"
        line += f"  vol {r['Mobilized_volume']}  steps {r['FoS_per_adapt_step']}"
    R.append(line)
R.append("")
checks = {r["Run_ID"][:2]: (float(r["FoS"]) if r["FoS"] else None) for r in rows}
def cmp(a, b, text):
    if checks.get(a) and checks.get(b):
        ok = checks[a] > checks[b]
        R.append(f"[{'OK ' if ok else 'CHECK'}] {text}: {checks[a]:.4f} vs {checks[b]:.4f}")
for q in ("R1", "R2", "R3", "R4", "R5"):
    if checks.get(q) and checks.get("R0"):
        R.append(f"[INFO] lateral {LATERAL[q]:>6.0f} kN/m: FoS {checks[q]:.4f}  "
                 f"(x{checks[q] / checks['R0']:.3f} unreinforced)")
if checks.get("R3") and checks.get("R6"):
    R.append(f"[INFO] mesh check, 3 vs 5 adaptivity steps: {checks['R3']:.4f} vs "
             f"{checks['R6']:.4f} ({100 * (checks['R6'] / checks['R3'] - 1):+.1f} %)")
cmp("R7", "R3", "closer pile spacing (1.2 vs 1.8 m) raises FoS")
if base:
    R.append(f"[INFO] enlarged-domain baseline vs 625-run value: "
             f"{100 * (base / FOS_625 - 1):+.2f} %")
R.append("")
for r in rows:
    if r["Kind"] == "pile":
        R.append(f"{r['Run_ID']} pile settings as saved: {r['Pile_settings_as_saved']}")
        m = re.search(r"Diameter=([\d.]+)\s*(\w+)", r["Pile_settings_as_saved"] or "")
        if not m or not (abs(float(m.group(1)) - 600) < 1e-6 and m.group(2) == "mm"):
            R.append("  WARNING: diameter not stored as 600 mm - check units!")
        if r["Elements_final"] and int(r["Elements_final"]) > 5000:
            R.append(f"  WARNING: {r['Elements_final']} elements - mesh exploded")
R.append("")
R.append("Next: screenshot the |U| mechanism for R1, R3 and R5.")
with open(report_path, "w") as f:
    f.write("\n".join(R))
print("\n" + "\n".join(R))
