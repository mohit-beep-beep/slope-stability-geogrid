# Slope stability + reinforcement design: OptumGX simulations + ML

Project brief for Claude Code. Read all of it before touching any file. When in doubt, stop and ask.

## 1. Goal

All data are numerical simulations (OptumGX 2D finite-element limit analysis). There is no field data in any ML dataset. Never call a prediction a field measurement. The NH-7 benchmark (data/verification) is the only real-site anchor.

1. Build surrogate models that predict the factor of safety (FoS) for:
   - A. geogrid-reinforced slopes (geogrid1 + geogrid2)
   - B. pile-stabilised slopes (pile6)
   - C. unreinforced slopes (625 set)
2. Use them to find the best (cheapest feasible) reinforcement for each slope at FoS >= 1.30 (also report 1.40 and 1.50 as sensitivity cases).
3. Re-check the top designs in OptumGX. ML-only designs are "candidates", not results.

Target FoS 1.30 = IRC:SP:102-2014 static global stability value, used by analogy. Geogrid vertical spacing Sv <= 0.8 m (IRC:SP:102 clause 5.5(i), by analogy). The slopes here (30-45 deg) are outside IRC:SP:102's scope (reinforced soil slopes < 70 deg), so FHWA NHI-10-024/025 is the main RSS reference. Do not claim code compliance beyond "by analogy".

## 2. Working rules (apply to every task)

1. data/raw/ is read-only. Never edit, overwrite or re-save a raw CSV. Write derived files to data/processed/ or outputs/.
2. Before writing any script, say in 3-5 lines what it will do. Before overwriting or deleting anything, ask.
3. Do not invent numbers, results or citations. Every number in outputs/RESULTS.md must come from a script that can be re-run. If a reference cannot be checked, say so.
4. A model that runs is not a validated model. Every reported accuracy comes from group cross-validation (section 6).
5. Fix all random seeds. Write package versions to outputs/requirements.txt (pip freeze of what was used).
6. Explain technical concepts in plain language in RESULTS.md and in chat. The user is an undergraduate and will have to defend this work.
7. Do not install packages or use the network without asking. Installed here: numpy, pandas, scipy, scikit-learn, matplotlib, joblib. Not installed: xgboost, lightgbm, shap, statsmodels. Use scikit-learn equivalents (HistGradientBoosting, RandomForest, ExtraTrees, permutation importance, own VIF with numpy). If a library is missing on the user's machine, say so and fall back.
8. Never run OptumGX scripts. They need a licence and run on the user's laptops. You may write them; the user runs them.
9. Keep the code simple and readable (one file per stage, functions under 60 lines, no framework gymnastics). The user must be able to read it.

## 3. Project layout

```
slope-ml/
  CLAUDE.md
  data/
    raw/                      READ-ONLY
      slope_dataset_625.csv         625 unreinforced runs
      geogrid_batch1_ALL.csv        810 rows (10 slopes x (1 unreinforced + 80 designs)); old spacing 0.7-3.3 m
      geogrid_batch2_ALL.csv        822 rows incl. 2 stale FoS=0 rows (20 slopes x (1 + 40)); Sv <= 0.8 m
      pile6_ALL.csv                 920 rows (20 slopes x (1 + 45)); 6 mesh steps. USE THIS
      pile_ALL.csv                  920 rows, 3 mesh steps. Mesh-sensitivity figure ONLY, never train
      geogrid_batch1_designs.csv, geogrid_batch2_designs.csv, pile_designs.csv
    verification/             evidence the simulations are trustworthy (do not train on these)
      slope_625_with_bishop_check.csv, domain_v2_*.csv/txt, benchmark_L1_*, pilot*_results.csv/report
    processed/                made by scripts/ml/prepare_data.py (already run once; re-run only if raw changes)
      geogrid1_clean.csv  (810 rows, 810 train)
      geogrid2_clean.csv  (820 rows, 819 train)
      pile6_clean.csv     (920 rows, 895 train)
      prepare_report.txt
  scripts/
    simulation/               reference only: the OptumGX scripts (batch_geogrid.py, batch_geogrid_2.py,
                              batch_pile_v2.py, bishop_check.py, ...). Do not run.
    ml/                       prepare_data.py + all ML code you write
  references/                 IRC SP-102, FHWA, papers (Bui 2020, Pandey 2022, ...)
  figures/                    PNG 300 dpi, one per report figure
  outputs/                    RESULTS.md, tables/, models/, requirements.txt
```

If the uploaded file names carry hash prefixes (e.g. 4c273eef-pile6_clean.csv), rename to the names above first. Do not rename anything inside data/raw without asking: copy instead.

## 4. The datasets (verified facts)

Check these with asserts in the loader. Stop and report if any assertion fails.

### 4.1 slope_dataset_625.csv (unreinforced)
- 625 rows, all Status Success. Columns: Geometry_ID (G1-G5, 125 each), Slope_Height_m (7 or 10), Slope_Angle_deg (30, 41.19, 45), Cohesion_kPa (5-25), Friction_Angle_deg (20-40), Unit_Weight_Dry_kN_m3 (16-20), Factor_of_Safety (mean 1.88, max 3.74).
- 5 geometries x 125 soils (5 values each of c, phi, gamma). Fixed domain: crest 8 m, toe bench 5 m, base 2 m.
- Verified: domain-independent (domain_v2), consistent with Bishop limit equilibrium (slope_625_with_bishop_check.csv).
- Ignore constant columns (Youngs_Modulus_kPa, Poissons_Ratio, Unit_Weight_Saturated) and Element_Count, Run_Time_sec, Timestamp, Run_ID.

### 4.2 Geogrid (geogrid1_clean.csv, geogrid2_clean.csv)
- One row per OptumGX run. `Reinforced` is the string "yes"/"no" (not boolean). Each slope (Base_ID, e.g. S01_G5_C5_P20_G20) has exactly one "no" row (unreinforced reference) plus its reinforced designs: geogrid1 = 10 slopes x 80 designs, geogrid2 = 20 slopes x 40 designs.
- S01-S10 appear in BOTH batches (same Base_ID). Group by Base_ID so a slope's batch-1 and batch-2 rows never end up on opposite sides of a split.
- Design variables: N_layers, Sv_m, L_over_H (0.5-1.5), L_m, n_p_kN_per_m (10-80; long-term design strength), Total_grid_length_m_per_m (= N x L, geogrid per metre run).
- Batch 1 spacing is 0.7-3.3 m (mostly > 0.8, so mostly NOT code-compliant). Batch 2 spacing is <= 0.78 m (all compliant, Sv_target 0.4-0.8). Use batch 1 to learn the physics, but recommend only Sv_compliant designs.
- Fixed: horizontal layers, equal spacing, first layer half a spacing above the toe, EA = 1000 kN/m, interface roughness 1, geogrid strength not reduced in the FoS search. Domain: left 3H, right 2H, base 1H.
- Slope variables: H_m (7 or 10), Beta_deg (30, 41.19, 45), c_kPa, phi_deg, gamma_kN_m3, c_over_gammaH.
- Target: FoS (also FoS_unreinforced and Improvement_ratio = FoS / FoS_unreinforced of the same batch).
- Physics (do not fight it): more layers, longer grids and higher n_p must not lower FoS. Short grids fail by pull-out, long ones by rupture/face failure; FoS plateaus beyond L/H ~ 1.2. Batch 2 shows 0 monotonicity violations among 3979 dominance pairs.
- Noise floor ~1 % of FoS (search tolerance + mesh).
- geogrid2 has one row with Use_for_training False (S17 D001, last-step change 1.021 %). Everything else is trainable.

### 4.3 Pile (pile6_clean.csv; raw pile6_ALL.csv)
- 20 slopes x (1 unreinforced "no" + 45 designs) = 920 rows; Reinforced = "yes"/"no".
- One vertical pile row with head on the slope face. Design variables: Pos_frac (0.1-0.9, position along the slope from crest to toe), Lp_over_H (0.5-1.5). Pile_x_m, Head_y_m, Lp_m, Tip_y_m, Tip_below_toe_m are derived from these and the slope: do not use them as extra features beside Pos_frac/Lp_over_H unless you test that they add information.
- Fixed: diameter 0.6 m, spacing 1.8 m, lateral strength 300 kN/m, E = 25 GPa. Domain: left 3H, right 2H, base 2H (different from geogrid, so never mix pile and geogrid baselines).
- Pilot 3 showed FoS changes < 0.2 % for lateral strength 30-3000 kN/m and spacing 1.2 vs 1.8 m, so those are constants here. Pile bending/shear failure is NOT modelled: results are "FoS from slip-surface interception only", not structural pile design.
- Behaviour: position governs (mid-slope best); a slip surface above the pile head means the pile does nothing; FoS is NOT monotonic in position, only roughly in length.
- 25 runs oscillate by 1-3 % between mesh steps 3-6 (slip near the pile head, 1000-element cap). They have Use_for_training False and QC flag "mesh not converged (>1% last step)". Primary models train on the 895 clean rows; repeat the final model with all 920 as a sensitivity check. Noise floor for piles ~1.5 %.
- pile_ALL.csv (3 steps): 141 runs changed > 2 % in the last mesh step. Only for the "3 vs 6 mesh steps" figure.

### 4.4 Columns that must NEVER be features (leakage or bookkeeping)
FoS_log, FoS_per_adapt_step, Last_step_change_pct, Improvement_ratio, Mobilized_volume_m3_per_m, Elements_final, Run_time_s, Mesh_noise_pct, Mesh_flag, Use_for_training, QC_flags, Status, Run_ID, Design_ID, Base_ID (grouping only), Machine, Hostname, Timestamp, Project_kept, Batch, Reduce_strength_in, Reinforced, Diameter_saved, Spacing_m, Lateral_kN_per_m (constants). For the 625 set: Factor_of_Safety is the target; Run_ID, Timestamp, Element_Count, Run_Time_sec are bookkeeping.

### 4.5 Infeasible cases (these are results, not bugs)
- Geogrid: S01 reaches 1.30 with no design tested.
- Pile (single row): S01, S02, S04, S05, S11 and S19 reach 1.30 with no design tested.
The optimiser must report these as "not achievable with this measure in the tested range". Never extrapolate outside the tested ranges to force a feasible answer.

## 5. Features

Use dimensionless inputs where possible; keep the physical ones for comparison.
- Slope: c/(gamma H), tan(phi), tan(beta), H (for scale), optionally phi, beta in degrees.
- FoS_unreinforced: use it as a feature only in the "with FoS0" model. Report a second, "no FoS0" model too (slope variables only), because at deployment FoS0 must come from model C or OptumGX/LE. When deploying, feed model C's prediction (not the true value) and add its error to the margin.
- Geogrid: N_layers, Sv/H, L/H, n_p/(gamma H), N x n_p/(gamma H), N x L/H.
- Pile: Pos_frac, Lp/H (Pos_frac^2 and Pos_frac x Lp/H allowed).
- Targets to try for A and B: FoS directly, and ratio FoS/FoS_unreinforced. Convert back to FoS to report errors. State which is better by group CV.
- Combine geogrid1 + geogrid2 for the main geogrid model with a Batch indicator ONLY if the baselines (FoS_unreinforced) are from the same domain; check that FoS_unreinforced for the same Base_ID agrees between batches (they were run in separate OptumGX domains). If they differ by more than 1 %, model on the ratio or train separately and say so.

## 6. Validation protocol (non-negotiable; this is what the papers got wrong)

The papers we read used a random 80/20 split on rows. That leaks: each slope has ~40 near-identical siblings, so a random split puts siblings in both train and test and R2 looks excellent for the wrong reason.

1. Primary: leave-one-slope-out CV, grouped by Base_ID (geogrid1 10 folds, geogrid2 / pile 20 folds, geogrid combined 20 folds). For the 625 set: leave-one-geometry-out (5 folds) AND leave-one-soil-triplet-out (group by c, phi, gamma) as a second view.
2. Secondary: repeated GroupKFold (5 folds, 5 seeds, different group assignment per seed).
3. Tuning only inside the training folds (nested CV, random search; no GA/PSO unless it beats random search by more than the seed spread).
4. 5 seeds on all stochastic models; report mean +/- SD. Do not rank models whose difference is smaller than the SD.
5. Show the random 80/20 (and random 5-fold) score next to the grouped score once, to demonstrate the inflation. Label it "WRONG PROTOCOL, shown only for comparison". Never use it for model choice.
6. Leakage test (scripts/ml/test_no_leakage.py, run before any training): assert no Base_ID is in both train and test in any fold; assert forbidden columns (4.4) are not in the feature list; assert Use_for_training is respected; assert the group-shuffle sanity check fails (shuffling group labels or targets drives R2 to <= ~0). If any test fails, stop.
7. Baselines every model must beat: mean predictor; Ridge on quadratic features; multiple linear regression on the dimensionless inputs (publish its equation + coefficient table as a hand-usable formula). Then Random Forest, ExtraTrees, HistGradientBoosting with monotonic constraints (N_layers, L_over_H, n_p must not lower FoS for geogrids; length not lowering FoS for piles only if a check on the data supports it), one interpretable piecewise model (small regression tree with linear leaves or a depth-limited tree), and a small MLP only as an extra (no GA-tuned deep nets).
8. Metrics: RMSE, MAE, R2 on FoS; relative error (%) against the noise floor (~1 % geogrid, ~1.5 % pile). RMSE below noise is not skill. Also the design-decision metrics: accuracy of "does this design reach FoS 1.30 (and 1.40, 1.50)?", false-safe rate (predicted >= target but true < target; most important), false-unsafe rate. Report per-slope errors and the worst slope.
9. Report training time, Taylor diagram plus table, input correlation matrix and VIF (LHS designs should give |r| < 0.1).
10. Applicability domain: H 7-10 m, beta 30-45 deg, c 5-10 kPa for reinforced runs (check actual ranges of S01-S20 in the data), phi 20-35 deg, dry, static, homogeneous Mohr-Coulomb, single geogrid type, single pile row. Predictions outside the training convex hull / ranges must be flagged "out of domain" and not used.
11. Uncertainty: from the leave-one-slope-out residuals get an empirical 90 % one-sided margin (conformal style). Designs are only declared feasible when predicted FoS >= target + margin.

## 7. Stages (do them in order; stop for approval where marked)

Stage 0. Setup. Read this file, load the six data files, run the asserts (row counts above), write outputs/data_audit.md (counts, ranges, per-slope counts, missing values, FoS0 agreement between batches). STOP: show the audit.

Stage 1. EDA + physics checks. Distributions, correlation/VIF, FoS vs each design variable per slope, monotonicity check, feasibility counts at 1.30/1.40/1.50 per slope, 3-vs-6 mesh figure. Figures to figures/.

Stage 2. Harness. One module with the CV code, metrics, baselines and the leakage test. Do not build real models yet. STOP: show the plan and the leakage test passing.

Stage 3. Geogrid models (A): baselines, then RF, ExtraTrees, monotonic HGB, linear-leaf tree, MLP; with-FoS0 and no-FoS0 variants; target FoS vs ratio. Save the CV predictions for every model (outputs/tables/cv_predictions_*.csv). STOP: show the comparison table and the wrong-protocol gap.

Stage 4. Pile models (B): same set; 895-vs-920 sensitivity run; position-wise error analysis (is error biggest where the slip is near the pile head?).

Stage 5. Unreinforced model (C): leave-one-geometry-out and soil-triplet CV; compare with Bishop LE; this model supplies FoS0 for new slopes.

Stage 6. Interpretation: permutation importance, partial dependence, per-slope error, Taylor diagrams, error vs design variables. Check that behaviour is physical (grids longer than ~1.2H add little; mid-slope piles best). Anything non-physical is reported, not hidden.

Stage 7. Design optimisation (per slope S01-S20, per measure, targets 1.30 / 1.40 / 1.50):
- Candidate set: dense grid inside the tested ranges only. Geogrid: Sv in 0.4-0.8 (N = ceil(H/Sv)), L/H 0.5-1.5, n_p 10-80; only Sv_compliant. Pile: Pos_frac 0.1-0.9, Lp/H 0.5-1.5.
- Feasible = predicted FoS >= target + margin (section 6.11) and inside the applicability domain.
- Cost: quantity proxies only. Geogrid: area per metre run N x L (m2/m), plus total strength N x L x n_p as a second axis; report the Pareto front (area vs strength), not an invented rupee price. Pile: pile length per metre run = Lp / spacing (1.8 m). If rupee rates are used, cite the source (e.g. a state PWD Schedule of Rates) and flag them as assumptions.
- Output per slope: top 3 designs (lowest cost), the Pareto front, "not achievable" where applicable, and which measure (geogrid vs pile) is cheaper where both are feasible (compare on quantity proxies and say they are not directly comparable in rupees).
- Save to outputs/tables/optimal_designs_*.csv.

Stage 8. Verification list. Write outputs/verify_candidates.csv (top 3 per slope per measure, in the same column format as batch_geogrid_2_designs.csv / pile_designs.csv) and a script scripts/simulation/verify_designs.py adapted from batch_geogrid_2.py / batch_pile_v2.py (same OptumGX settings: 1000 starting elements, mixed elements, 3 adaptivity steps for geogrid, 6 for pile). DO NOT RUN IT. The user runs it in OptumGX and returns the CSV.

Stage 9. Compare ML vs OptumGX on the verification runs: error per design, whether each design truly reaches the target, final recommended designs (only those confirmed in OptumGX). Report the confirmed false-safe rate. If ML-vs-OptumGX error exceeds the CV error, say so; do not hide it.

Stage 10. Report assets (figures and tables listed in section 9), then outputs/RESULTS.md final.

## 8. Reporting

- outputs/RESULTS.md: for each stage, what was run (script name), key numbers, what they mean in plain language, limitations. Append, do not rewrite old sections. Every number cites the script and CSV it came from.
- State plainly: simulation data, one soil type per slope, dry static condition, Mohr-Coulomb, plane strain, one geogrid type, one pile row without structural failure. This limits where the models apply.
- Never write "validated" for a model that has only CV scores; "validated against OptumGX" only for designs re-run in Stage 9.
- Do not claim novelty beyond "to the authors' knowledge, no Indian study found combining ML surrogates with limit analysis to choose pile/geogrid designs against a code-based target FoS".
- Do not fabricate citations. Papers available in references/: Bui et al. 2020 (Sci Rep), Pandey et al. 2022 (Env Earth Sci), IRC:SP:102-2014, FHWA NHI-10-024/025, Komadja 2021 (NH-7). Other papers mentioned in earlier chats (Das 2011, Samui 2008, Ray 2020, Menon & Kolathayar 2024, Bardhan & Samui 2022, Ragam 2024, Koopialipoor 2019, Phoon & Zhang 2023) must be checked before being cited; Rukhaiyar 2018 was not verified.

## 9. Figures and tables to produce (for the project report)

Figures (300 dpi PNG, serif font, readable at half page width, consistent colours, axis units, no titles inside the image, captions come from the report):
1. FoS distribution of the 625 set by geometry.
2. 625: OptumGX vs Bishop LE scatter with 1:1 line.
3. Geogrid FoS vs L/H, vs N_layers, vs n_p (several slopes).
4. Pile FoS vs Pos_frac for several Lp/H (several slopes).
5. 3-step vs 6-step pile FoS (mesh sensitivity) with the 25 unstable runs marked.
6. Correlation matrix / VIF heatmap per dataset.
7. Random-split vs grouped-CV scores (wrong vs right protocol).
8. Predicted vs true FoS (grouped CV) for the best geogrid and pile model, with +/-1 % noise band.
9. Per-slope error bars (worst slopes highlighted).
10. Taylor diagram per dataset.
11. Permutation importance + partial dependence plots.
12. Feasibility map per slope (which designs reach 1.30/1.40/1.50).
13. Pareto front (geogrid) and best pile positions per slope.
14. ML-predicted vs OptumGX-verified FoS for the recommended designs.

Tables: dataset summary; variable ranges; model comparison (RMSE, MAE, R2, false-safe, time, mean +/- SD); MLR coefficient table and equation; infeasible slopes; recommended designs with OptumGX confirmation; applicability domain.

## 10. Stop-and-ask points
- Any assert, leakage test, or monotonicity check fails.
- FoS_unreinforced for the same slope differs by > 1 % between batches.
- A model beats the baselines by less than the noise floor or SD.
- You want to drop rows, change the CV scheme, add a feature from the forbidden list, or change a target.
- You want to install a package or use the network.
- A result looks too good (R2 > 0.98 under grouped CV): suspect leakage first and look for it before reporting.

## 11. Status (1 Dec 2026)
Done before the ML stages: 625-run verification, NH-7 benchmark (OptumGX within 1.4-1.7 % of LE), pilots 1-3, geogrid batches 1 and 2 (810 + 820 clean rows), pile6 batch (920 rows, 895 clean), prepare_data.py run once.
Stages 0-9 done (scripts in scripts/ml/, one per stage; numbers in outputs/tables/, summaries outputs/data_audit.md, stage1_summary.md, stage9_summary.md). 126 OptumGX verification runs returned (outputs/verify_results.csv): 6 controls reproduce the batch FoS within 0.04 %; 5 of 121 candidate/target pairs failed their target (4.1 %).
Bishop check done (scripts/ml/stage5_bishop_check.py, Figure 2): OptumGX vs Bishop on the 625 set, mean deviation -0.27 %, 94 % of runs within 1 %.
Known gaps: batch_*.py and the designs CSVs were not available (verify_designs.py was built from pilot_reinforcement_3.py and validated by the control runs); Run_ID is NOT unique in the combined geogrid data (S01-S10 in both batches), identify rows by position or (Run_ID, Batch).
Stage 10 done: outputs/RESULTS.md and the report tables are generated by scripts/ml/stage10_make_report.py (every number is read from a stage CSV; re-run it after any stage changes; to add a later stage, add a section to that script). All 14 listed figures and all listed tables now exist.
PROJECT COMPLETE (1 Dec 2026). Possible future work, not started: a second independent set of slopes (20 slopes limit every conclusion); investigate why the 30 deg geometries (G2, G4) deviate more from Bishop; re-verify with batch scripts if they become available.
