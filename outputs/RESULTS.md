# Results: surrogate models for geogrid- and pile-reinforced slopes

Generated 01 Dec 2026 by `scripts/ml/stage10_make_report.py` from the CSV files in `outputs/tables/`. Every number below is read from a file made by a stage script (named in each section) or computed by this script from the data. Re-run the script to refresh it.

## 0. What these data are, and what they are not

- **All data are numerical simulations** (OptumGX, 2D finite-element limit analysis, factor-of-safety analysis, mixed elements, 1000 starting elements, mesh adaptivity). **There is no field data in any ML dataset.** A prediction here is a prediction of a simulation, never a field measurement.
- Conditions: dry, static, homogeneous Mohr-Coulomb soil (one soil per slope), plane strain, one geogrid type (EA = 1000 kN/m, long-term design strength n_p as input), one vertical pile row (0.6 m diameter, 1.8 m spacing, lateral strength 300 kN/m). **Pile bending and shear failure are not modelled**: pile results are "FoS from slip-surface interception only", not a structural pile design.
- Target FoS 1.30 is the IRC:SP:102-2014 static global-stability value used **by analogy**; 1.40 and 1.50 are sensitivity cases. Geogrid spacing is limited to 0.8 m (IRC:SP:102-2014 clause 5.5(i), by analogy). The slopes here (30-45 deg) are outside the scope of that code, so no code compliance is claimed. The code and FHWA documents were not re-read by this pipeline; they are cited as the project brief states them.
- "Validated against OptumGX" applies only to the designs re-run in Stage 9. A model that only has cross-validation scores is not called validated here.

### Plain-language glossary

- **FoS**: factor of safety. FoS0 is the FoS of the same slope without reinforcement. The **ratio** is FoS / FoS0.
- **Group cross-validation**: each slope has about 40 near-identical designs ("siblings"). If siblings are split between training and test, the model has effectively seen the answer. So whole slopes are held out together ("leave-one-slope-out"). A random row split is shown once, labelled WRONG, only to show how much it inflates scores.
- **Nested tuning**: model settings are tuned using the training slopes only; the held-out slope never influences any setting.
- **Noise floor**: the simulations themselves repeat only to about 1 % (geogrid) or 1.5 % (pile). An error below that is noise, not skill.
- **False-safe**: the model predicts the target is reached (FoS >= 1.30) but the simulation says it is not. This is the error that matters for design.
- **Margin**: the 90 % one-sided margin is the amount by which the model over-predicted in 90 % of held-out cases; a design is only called feasible if predicted FoS >= target + margin.

Package versions (`outputs/requirements.txt`): python==3.12.8, numpy==2.2.1, pandas==2.2.3, scipy==1.15.2, scikit-learn==1.6.1, matplotlib==3.10.1. Random seeds 0-4. Leakage tests: **11 passed, 0 failed**.

## 1. Data and audit (Stage 0)

Scripts: `prepare_data.py` (cleaning), `stage0_audit.py` (checks). Files: `outputs/data_audit.md`, `data/processed/prepare_report.txt`.

The audit ran 49 checks: **49 passed, 0 failed**. Cleaning drops runs with Status other than Success or FoS <= 0, keeps the last successful row of a repeated Run_ID, and marks rows whose last mesh step changed FoS by more than 1 % as `Use_for_training = False` (they are kept, not deleted).

| dataset | raw_rows | rows_after_cleaning | design_rows_used_for_training | slopes_or_groups | runs_per_slope | noise_floor_pct |
|---|---|---|---|---|---|---|
| 625 unreinforced set | 625 | 625 | 625 | 5 geometries x 125 soils | 125 soils per geometry | 1 |
| geogrid batch 1 | 810 | 810 | 800 | 10 slopes | 81 (1 unreinforced + 80 designs) | 1 |
| geogrid batch 2 | 822 | 820 | 799 | 20 slopes | 41 (1 unreinforced + 40 designs) | 1 |
| pile row (6 mesh steps) | 920 | 920 | 875 | 20 slopes | 46 (1 unreinforced + 45 designs) | 1.500 |
| pile row (3 mesh steps) | 920 | 920 | 0 | 20 slopes | mesh-sensitivity figure only, never trained on |  |

Table 2 (variable ranges, also `report_table2_variable_ranges.csv`):

| group | variable | min | max | distinct_values |
|---|---|---|---|---|
| 625 set | Slope_Height_m | 7 | 10 | 2 |
| 625 set | Slope_Angle_deg | 30 | 45 | 3 |
| 625 set | Cohesion_kPa | 5 | 25 | 5 |
| 625 set | Friction_Angle_deg | 20 | 40 | 5 |
| 625 set | Unit_Weight_Dry_kN_m3 | 16 | 20 | 5 |
| 625 set | Factor_of_Safety | 0.699 | 3.741 | 589 |
| slopes S01-S20 | H_m | 7 | 10 | 2 |
| slopes S01-S20 | Beta_deg | 30 | 45 | 3 |
| slopes S01-S20 | c_kPa | 5 | 10 | 2 |
| slopes S01-S20 | phi_deg | 20 | 35 | 4 |
| slopes S01-S20 | gamma_kN_m3 | 16 | 20 | 5 |
| geogrid designs (Sv <= 0.8 m) | N_layers | 9 | 25 | 17 |
| geogrid designs (Sv <= 0.8 m) | Sv_m | 0.389 | 0.778 | 22 |
| geogrid designs (Sv <= 0.8 m) | L_over_H | 0.507 | 1.495 | 59 |
| geogrid designs (Sv <= 0.8 m) | n_p_kN_per_m | 10.600 | 78.500 | 59 |
| geogrid designs (Sv <= 0.8 m) | FoS | 0.830 | 2.424 | 899 |
| geogrid designs (all, incl. batch 1 wide spacing) | Sv_m | 0.389 | 3.333 | 35 |
| geogrid designs (all, incl. batch 1 wide spacing) | FoS | 0.787 | 2.424 | 1599 |
| pile designs | Pos_frac | 0.100 | 0.900 | 9 |
| pile designs | Lp_over_H | 0.500 | 1.500 | 5 |
| pile designs | FoS | 0.735 | 1.871 | 875 |

**In plain language.** Row counts match the project brief. Geogrid batch 2 had two stale FoS = 0 rows that were re-run later in the same file; the re-runs were kept. Batch 1 and batch 2 give identical unreinforced FoS (FoS0) for the ten shared slopes, so the two batches can be combined without a batch indicator.

**Limits.** Only 20 distinct slopes carry reinforcement runs, and only 20 soils. Run_ID is **not** unique in the combined geogrid data (S01-S10 were run in both batches); code that merges geogrid rows must use position or (Run_ID, Batch).

## 2. Exploration and physics checks (Stage 1)

Script: `stage1_eda.py`. Files: `outputs/stage1_summary.md`, `monotonicity_geogrid.csv`, `monotonicity_pile.csv`, `feasibility_counts.csv`, `vif.csv`, `correlation_*.csv`, `geogrid_within_slope_effects.csv`. Figures 1, 3, 4, 5, 6, 12 (Figure 2, the Bishop comparison, is in section 6).

Numbers printed by the script:

- 625 set: FoS<1 in 31 of 625 runs
- Figure 2 (OptumGX vs Bishop) is made by scripts/ml/stage5_bishop_check.py
- geogrid1: 7570 dominance pairs; FoS lower for the stronger design in 5 (any size), in 0 by more than the 1 % noise floor; worst drop 0.05 %
- geogrid2: 3964 dominance pairs; FoS lower for the stronger design in 0 (any size), in 0 by more than the 1 % noise floor; worst drop 0.00 %
- geogrid1: mean within-slope standardised effect on FoS - L/H 0.91, N 0.17, n_p 0.16; d(FoS/FoS0)/d(L/H) = 0.47 below L/H 1.0 and 0.02 above 1.2
- geogrid2: mean within-slope standardised effect on FoS - L/H 0.98, N 0.06, n_p 0.03; d(FoS/FoS0)/d(L/H) = 0.45 below L/H 1.0 and 0.30 above 1.2
- pile6: longer pile lowered FoS by more than 1.5 % in 10 of 695 length steps; worst drop 8.35 %
- pile6: best position (over Lp/H) lies between 0.4 and 0.8 of the run
- geogrid1 (Sv<=0.8 only): no tested design reaches 1.30 on 0 of 5 slopes []
- geogrid1 (Sv<=0.8 only): no tested design reaches 1.40 on 2 of 5 slopes ['S02', 'S03']
- geogrid1 (Sv<=0.8 only): no tested design reaches 1.50 on 3 of 5 slopes ['S02', 'S03', 'S06']
- geogrid2: no tested design reaches 1.30 on 1 of 20 slopes ['S01']
- geogrid2: no tested design reaches 1.40 on 7 of 20 slopes ['S01', 'S02', 'S03', 'S05', 'S11', 'S15', 'S17']
- geogrid2: no tested design reaches 1.50 on 9 of 20 slopes ['S01', 'S02', 'S03', 'S05', 'S06', 'S11', 'S13', 'S15', 'S17']
- pile6: no tested design reaches 1.30 on 6 of 20 slopes ['S01', 'S02', 'S04', 'S05', 'S11', 'S19']
- pile6: no tested design reaches 1.40 on 9 of 20 slopes ['S01', 'S02', 'S03', 'S04', 'S05', 'S11', 'S15', 'S17', 'S19']
- pile6: no tested design reaches 1.50 on 11 of 20 slopes ['S01', 'S02', 'S03', 'S04', 'S05', 'S06', 'S10', 'S11', 'S15', 'S17', 'S19']
- mesh: 3-step vs 6-step FoS differ by mean 0.38 %, median |diff| 0.36 %, max |diff| 7.52 %; 25 unstable runs marked
- corr/VIF 625: n=625, max |r| = 0.09, max VIF = 1.0
- corr/VIF geogrid_design: n=1599, max |r| = 0.77, max VIF = 2.5
- corr/VIF geogrid_features: n=1599, max |r| = 0.84, max VIF = 3.9
- corr/VIF pile_design: n=875, max |r| = 0.01, max VIF = 1.0
- corr/VIF pile_features: n=875, max |r| = 0.45, max VIF = 1.3

Within each slope, how strongly each geogrid variable moves FoS (standardised effect; slope of FoS/FoS0 against L/H below 1.0 and above 1.2):

| batch | coef_L_over_H | coef_N | coef_np | slope_below_1_0 | slope_above_1_2 |
|---|---|---|---|---|---|
| geogrid1 | 0.906 | 0.173 | 0.157 | 0.474 | 0.020 |
| geogrid2 | 0.984 | 0.057 | 0.031 | 0.448 | 0.304 |

**In plain language.** More length, layers or strength should never lower FoS, and the data respect that for geogrids (violations are far below the noise floor). For batch 1 (wide spacing) the benefit of length levels off near L/H of about 1.2; for batch 2 (Sv <= 0.8 m) it does not, and length is almost the only design variable that matters. For piles, FoS is **not** monotonic in length in every case, and position governs. The input correlations show that N and Sv/H are exactly dependent (Sv = H/N), which is why they are treated as one group later.

**Limits.** Figure 3 mixes the effect of several variables in one scatter; use the within-slope numbers above for effect sizes.

## 3. Test harness and leakage tests (Stage 2)

Scripts: `harness.py`, `test_no_leakage.py`, `models.py`.

Result of running `test_no_leakage.py` when this report was built: **11 passed, 0 failed**.

The tests check, for every dataset, split scheme and seed: no slope (Base_ID), geometry or soil triplet is on both sides of any fold; every row is tested exactly once; only `Use_for_training` rows load; forbidden columns are never features; a shuffled target gives R2 <= 0.05; a flexible model scores higher under the wrong random split (so the harness can see leakage); tuning never sees test rows; metrics match a hand calculation.

**In plain language.** Before any model was trained, the code was tested to prove it cannot cheat by seeing the test slope.

**Limits.** The tests prove the split is clean, not that a model is good. Hyper-parameter search is random search with a small budget (5-6 draws, 3 inner folds), so tuning is light.

## 4. Geogrid models (Stage 3)

Script: `stage3_geogrid.py all`; log `outputs/stage3_run.log`. Files: `model_comparison_geogrid.csv`, `cv_predictions_geogrid_*.csv`, `runs_geogrid_*.csv`, `wrong_protocol_gap_geogrid.csv`, `mlr_coefficients_geogrid.csv`. Figures 7, 8, 9, 10 (geogrid), S6. Data: both batches, 1599 reinforced training rows, 20 slopes.

Primary protocol: leave-one-slope-out, tuning inside the training slopes, 5 seeds for stochastic models (RF, ExtraTrees, MLP; the others are deterministic and have no SD). A repeated 5-fold-by-slope check (5 seeds) is in the same CSV. Variants: FoS0 as an input with target FoS; FoS0 as an input with target ratio FoS/FoS0; no FoS0 (slope and design inputs only). "No FoS0 with ratio target" was not run because converting back to FoS needs the true FoS0.

Table 3 (leave-one-slope-out, all 1599 rows):

| variant | model | seeds | RMSE (mean ± SD) | MAE | R2 (mean ± SD) | relative RMSE % | false-safe at 1.30, % of all designs | false-safe, % of 'safe' predictions | single fit (s) | vs best baseline, paired over slopes |
|---|---|---|---|---|---|---|---|---|---|---|
| fos0_FoS | mlr (baseline) | 1 | 0.063 | 0.043 | 0.939 | 4.8 | 3.6 | 7.5 | 0.01 | - |
| fos0_FoS | extratrees | 5 | 0.075 ± 0.002 | 0.043 | 0.914 ± 0.005 | 6.1 | 2.5 | 5.4 | 0.38 | not distinguishable (16/20) |
| fos0_FoS | hgb_monotonic | 1 | 0.079 | 0.057 | 0.906 | 6.1 | 3.8 | 8.1 | 0.18 | not distinguishable (6/20) |
| fos0_FoS | ridge_quadratic (baseline) | 1 | 0.083 | 0.051 | 0.894 | 6.2 | 3.3 | 7.6 | 0.01 | - |
| fos0_FoS | rf | 5 | 0.095 ± 0.004 | 0.065 | 0.862 ± 0.012 | 7.5 | 4.5 | 9.5 | 0.64 | worse (7/20) |
| fos0_FoS | linear_leaf_tree | 1 | 0.101 | 0.073 | 0.843 | 8.2 | 5.3 | 11.3 | 0.01 | worse (6/20) |
| fos0_FoS | mlp_extra | 5 | 0.172 ± 0.036 | 0.127 | 0.531 ± 0.188 | 13.6 | 8.7 | 20.6 | 0.14 | worse (0/20) |
| fos0_FoS | mean (baseline) | 1 | 0.267 | 0.203 | -0.086 | 20.3 | 53.2 | 57.5 | 0.00 | - |
| fos0_ratio | linear_leaf_tree | 1 | 0.049 | 0.029 | 0.963 | 3.5 | 1.3 | 2.9 | 0.01 | better (14/20) |
| fos0_ratio | extratrees | 5 | 0.053 ± 0.008 | 0.035 | 0.957 ± 0.013 | 3.4 | 3.2 | 6.6 | 0.38 | better (15/20) |
| fos0_ratio | rf | 5 | 0.061 ± 0.001 | 0.043 | 0.944 ± 0.002 | 4.0 | 4.3 | 8.7 | 0.64 | not distinguishable (11/20) |
| fos0_ratio | hgb_monotonic | 1 | 0.062 | 0.046 | 0.941 | 4.3 | 3.0 | 6.3 | 0.18 | not distinguishable (14/20) |
| fos0_ratio | ridge_quadratic (baseline) | 1 | 0.063 | 0.044 | 0.940 | 4.7 | 3.6 | 7.6 | 0.01 | - |
| fos0_ratio | mlr (baseline) | 1 | 0.066 | 0.050 | 0.933 | 5.1 | 3.7 | 8.1 | 0.01 | - |
| fos0_ratio | mlp_extra | 5 | 0.178 ± 0.057 | 0.129 | 0.478 ± 0.320 | 12.8 | 7.2 | 17.7 | 0.14 | worse (0/20) |
| fos0_ratio | mean (baseline) | 1 | 0.203 | 0.164 | 0.367 | 14.7 | 21.8 | 34.9 | 0.00 | - |
| nofos0_FoS | mlr (baseline) | 1 | 0.064 | 0.045 | 0.938 | 4.9 | 4.1 | 8.3 | 0.01 | - |
| nofos0_FoS | ridge_quadratic (baseline) | 1 | 0.099 | 0.054 | 0.850 | 7.0 | 2.9 | 7.2 | 0.01 | - |
| nofos0_FoS | extratrees | 5 | 0.109 ± 0.002 | 0.074 | 0.819 ± 0.008 | 8.1 | 3.7 | 8.7 | 0.38 | not distinguishable (10/20) |
| nofos0_FoS | linear_leaf_tree | 1 | 0.125 | 0.066 | 0.760 | 7.6 | 4.7 | 10.2 | 0.01 | not distinguishable (11/20) |
| nofos0_FoS | hgb_monotonic | 1 | 0.133 | 0.091 | 0.730 | 9.2 | 8.0 | 17.0 | 0.18 | worse (8/20) |
| nofos0_FoS | rf | 5 | 0.146 ± 0.006 | 0.100 | 0.676 ± 0.027 | 10.5 | 8.3 | 18.2 | 0.64 | worse (9/20) |
| nofos0_FoS | mlp_extra | 5 | 0.177 ± 0.023 | 0.124 | 0.515 ± 0.121 | 12.8 | 7.7 | 18.7 | 0.14 | worse (0/20) |
| nofos0_FoS | mean (baseline) | 1 | 0.267 | 0.203 | -0.086 | 20.3 | 53.2 | 57.5 | 0.00 | - |

The last column asks whether a model is better than the best baseline **across the held-out slopes** (per-slope RMSE, paired difference, bootstrap 95 % interval over slopes; the number is slopes where the model is better / all slopes). This replaces a comparison against the seed SD, which deterministic models do not have and which ignores which 20 slopes were available.

- **Target FoS**: best tuned model with FoS0 is extratrees (RMSE 0.075) against MLR 0.063; models clearly better than the best baseline: none. Without FoS0: extratrees 0.109 against MLR 0.064; clearly better: none.
- **Target ratio**: lowest RMSE is linear_leaf_tree (0.049, relative 3.5 %) against the best baseline 0.063. Models clearly better than the best baseline across slopes: extratrees, linear_leaf_tree. A model whose paired interval includes zero is not distinguishable from the baseline, even if its RMSE is a little lower.
- **Errors are far above the noise floor**: best relative RMSE 3.5 % against a 1 % floor. The models are useful but not noise-limited.
- **False-safe at 1.30**: 1.3 % of all designs for linear_leaf_tree (2.9 % of its "safe" predictions); 90 % margin 0.025.

**The wrong protocol inflates scores** (mean R2 on FoS; table `wrong_protocol_gap_geogrid.csv`, Figure 7):

| model | WRONG: random 5-fold on rows | WRONG: random 80/20 on rows | grouped: leave-one-slope-out | grouped: repeated 5-fold by slope |
|---|---|---|---|---|
| extratrees_untuned | 0.992 | 0.991 | 0.920 | 0.908 |
| mlr | 0.945 | 0.946 | 0.939 | 0.939 |
| rf_untuned | 0.991 | 0.990 | 0.864 | 0.825 |
| ridge_quadratic | 0.981 | 0.982 | 0.894 | 0.812 |

The linear models show almost no gap (they cannot memorise siblings); the flexible models show a large one. This is the effect the earlier literature's random 80/20 splits would hide.

**Hand-usable linear baseline** (MLR on dimensionless inputs, fitted on all rows for the formula only; accuracy is in Table 3, no FoS0): FoS = 0.0072 +6.2736*c_over_gH +2.5053*tan_phi -0.4276*tan_beta -0.0023*H_m -0.0033*N_layers -0.3090*Sv_over_H +0.3534*L_over_H +0.1965*np_over_gH -0.0107*N_np_over_gH +0.0075*N_L_over_H. N, Sv/H, N·n_p and N·L/H are correlated, so individual coefficients should not be read in isolation; coefficient table in `mlr_coefficients_geogrid.csv`.

**Limits.** 20 slopes only; errors are largest for high-FoS slopes (S16) and for S01, S10; the untuned MLP is a weak extra, not a fair deep-learning comparison; Taylor diagrams and training times: Figure 10 and the single-fit column.

## 5. Pile models (Stage 4)

Scripts: `stage4_pile.py all`, `stage4_ratio_check.py`; logs `outputs/stage4_run.log`. Files: `model_comparison_pile.csv`, `wrong_protocol_gap_pile.csv`, `ratio_check_pile.csv`, `error_by_position_pile.csv`, `design_regret_pile.csv`, `mlr_coefficients_pile.csv`. Figures 7, 8, 9, 10 (pile), S4. Data: 875 clean reinforced rows, 20 slopes. The gradient-boosting model is unconstrained because FoS is not monotonic in pile length.

Table 3b (leave-one-slope-out, clean rows; last column as in section 4):

| variant | model | seeds | RMSE (mean ± SD) | MAE | R2 (mean ± SD) | relative RMSE % | false-safe at 1.30, % of all designs | false-safe, % of 'safe' predictions | single fit (s) | vs best baseline, paired over slopes |
|---|---|---|---|---|---|---|---|---|---|---|
| fos0_FoS | ridge_quadratic (baseline) | 1 | 0.055 | 0.037 | 0.941 | 4.1 | 1.5 | 4.0 | 0.00 | - |
| fos0_FoS | extratrees | 5 | 0.057 ± 0.005 | 0.036 | 0.936 ± 0.012 | 5.3 | 2.0 | 5.3 | 0.18 | not distinguishable (14/20) |
| fos0_FoS | mlr (baseline) | 1 | 0.063 | 0.047 | 0.922 | 4.9 | 4.7 | 10.8 | 0.00 | - |
| fos0_FoS | rf | 5 | 0.064 ± 0.002 | 0.046 | 0.918 ± 0.004 | 5.8 | 3.9 | 9.4 | 0.21 | not distinguishable (10/20) |
| fos0_FoS | hgb | 1 | 0.065 | 0.048 | 0.917 | 5.9 | 4.5 | 10.4 | 0.10 | not distinguishable (9/20) |
| fos0_FoS | linear_leaf_tree | 1 | 0.076 | 0.054 | 0.885 | 6.3 | 4.6 | 11.2 | 0.00 | worse (2/20) |
| fos0_FoS | mlp_extra | 5 | 0.181 ± 0.028 | 0.126 | 0.344 ± 0.187 | 13.7 | 3.4 | 11.4 | 0.07 | worse (0/20) |
| fos0_FoS | mean (baseline) | 1 | 0.235 | 0.197 | -0.085 | 21.3 | 0.0 | n/a | 0.00 | - |
| fos0_ratio | hgb | 1 | 0.028 | 0.017 | 0.985 | 1.9 | 1.4 | 3.4 | 0.10 | better (20/20) |
| fos0_ratio | extratrees | 5 | 0.029 ± 0.001 | 0.016 | 0.984 ± 0.001 | 1.9 | 1.8 | 4.4 | 0.18 | better (18/20) |
| fos0_ratio | rf | 5 | 0.032 ± 0.001 | 0.020 | 0.980 ± 0.001 | 2.2 | 2.1 | 5.1 | 0.21 | better (17/20) |
| fos0_ratio | ridge_quadratic (baseline) | 1 | 0.041 | 0.030 | 0.967 | 3.1 | 3.2 | 7.7 | 0.00 | - |
| fos0_ratio | linear_leaf_tree | 1 | 0.047 | 0.029 | 0.957 | 3.4 | 1.9 | 4.7 | 0.00 | not distinguishable (6/20) |
| fos0_ratio | mlr (baseline) | 1 | 0.062 | 0.046 | 0.925 | 4.8 | 4.8 | 11.1 | 0.00 | - |
| fos0_ratio | mean (baseline) | 1 | 0.112 | 0.087 | 0.755 | 8.5 | 14.9 | 26.9 | 0.00 | - |
| fos0_ratio | mlp_extra | 5 | 0.197 ± 0.031 | 0.132 | 0.222 ± 0.228 | 14.3 | 3.4 | 11.3 | 0.07 | worse (0/20) |
| nofos0_FoS | mlr (baseline) | 1 | 0.070 | 0.052 | 0.903 | 5.5 | 3.8 | 9.0 | 0.00 | - |
| nofos0_FoS | ridge_quadratic (baseline) | 1 | 0.095 | 0.058 | 0.821 | 7.2 | 1.5 | 4.2 | 0.00 | - |
| nofos0_FoS | extratrees | 5 | 0.100 ± 0.004 | 0.072 | 0.802 ± 0.017 | 8.2 | 0.8 | 2.9 | 0.18 | not distinguishable (12/20) |
| nofos0_FoS | linear_leaf_tree | 1 | 0.134 | 0.082 | 0.648 | 10.2 | 3.1 | 9.3 | 0.00 | not distinguishable (14/20) |
| nofos0_FoS | rf | 5 | 0.138 ± 0.013 | 0.096 | 0.624 ± 0.071 | 11.4 | 5.5 | 16.5 | 0.21 | not distinguishable (11/20) |
| nofos0_FoS | hgb | 1 | 0.139 | 0.095 | 0.617 | 11.0 | 5.0 | 15.5 | 0.10 | worse (10/20) |
| nofos0_FoS | mlp_extra | 5 | 0.180 ± 0.036 | 0.127 | 0.344 ± 0.260 | 13.4 | 5.0 | 16.3 | 0.07 | worse (1/20) |
| nofos0_FoS | mean (baseline) | 1 | 0.235 | 0.197 | -0.085 | 21.3 | 0.0 | n/a | 0.00 | - |

- **Target FoS**: best tuned model extratrees RMSE 0.057, best baseline 0.055; clearly better than the best baseline across slopes: none. No FoS0: extratrees 0.100 against baseline 0.070; clearly better: none.
- **Target ratio**: hgb RMSE 0.028 (relative 1.9 %, noise floor 1.5 %), best baseline 0.041; clearly better across slopes: extratrees, hgb, rf. False-safe at 1.30: 1.4 % of all designs (3.4 % of "safe" predictions), margin 0.029.

**The headline R2 of the ratio models is inflated by the true FoS0.** CLAUDE.md requires a leakage check for R2 > 0.98 under grouped CV. The split tests pass and a shuffled ratio target scores R2 -0.26 on the ratio scale. The reported FoS is the predicted ratio multiplied back by the true FoS0, which alone gives the mean predictor R2 0.75 on FoS. On more honest scales the best model scores:

| model | R2 on FoS | R2 on ratio | R2 within slope |
|---|---|---|---|
| hgb | 0.985 | 0.942 | 0.937 |
| extratrees | 0.984 | 0.946 | 0.938 |
| mean | 0.755 | -0.015 | 0 |
| ridge_quadratic | 0.967 | 0.867 | 0.855 |
| mlr | 0.925 | 0.694 | 0.656 |

If FoS0 is itself in error, the error carries into FoS about one-for-one:

| check | rmse_FoS | bias_FoS |
|---|---|---|
| D FoS0 0 % too high (error carries into FoS) | 0.0276 | 0.0005 |
| D FoS0 2 % too high (error carries into FoS) | 0.0380 | 0.0250 |
| D FoS0 5 % too high (error carries into FoS) | 0.0693 | 0.0618 |
| D FoS0 10 % too high (error carries into FoS) | 0.1288 | 0.1230 |

**Sensitivity: the 25 mesh-unstable rows** (leave-one-slope-out; trained on all 900 reinforced rows, scored on all rows, the clean rows and the unstable rows):

| variant | model | all 900: RMSE on all | all 900: RMSE on clean 875 | all 900: RMSE on the 25 unstable | primary (875 clean rows) RMSE |
|---|---|---|---|---|---|
| fos0_FoS | extratrees | 0.0575 | 0.0564 | 0.0872 | 0.0568 |
| fos0_FoS | hgb | 0.0660 | 0.0648 | 0.0989 | 0.0650 |
| fos0_FoS | mlr | 0.0632 | 0.0629 | 0.0742 | 0.0629 |
| fos0_FoS | ridge_quadratic | 0.0555 | 0.0549 | 0.0748 | 0.0548 |
| fos0_ratio | extratrees | 0.0293 | 0.0289 | 0.0405 | 0.0287 |
| fos0_ratio | hgb | 0.0281 | 0.0277 | 0.0384 | 0.0276 |
| fos0_ratio | mlr | 0.0622 | 0.0618 | 0.0731 | 0.0618 |
| fos0_ratio | ridge_quadratic | 0.0410 | 0.0406 | 0.0533 | 0.0408 |
| nofos0_FoS | extratrees | 0.1010 | 0.0998 | 0.1344 | 0.1001 |
| nofos0_FoS | hgb | 0.1399 | 0.1375 | 0.2072 | 0.1394 |
| nofos0_FoS | mlr | 0.0704 | 0.0703 | 0.0752 | 0.0702 |
| nofos0_FoS | ridge_quadratic | 0.0949 | 0.0942 | 0.1170 | 0.0954 |

Adding the unstable rows leaves clean-row accuracy essentially unchanged; the unstable rows themselves are predicted worse, which supports excluding them from primary training.

**Wrong-protocol gap (mean R2)**:

| model | WRONG: random 5-fold on rows | WRONG: random 80/20 on rows | grouped: leave-one-slope-out | grouped: repeated 5-fold by slope |
|---|---|---|---|---|
| extratrees_untuned | 0.986 | 0.982 | 0.946 | 0.938 |
| mlr | 0.926 | 0.923 | 0.922 | 0.920 |
| rf_untuned | 0.980 | 0.977 | 0.923 | 0.891 |
| ridge_quadratic | 0.969 | 0.966 | 0.941 | 0.887 |

**Where are the errors?** For the best ratio model, RMSE by distance from each slope's best pile position (Figure S4):

| level | n | rmse | bias |
|---|---|---|---|
| 0.0 | 94 | 0.048 | 0.002 |
| 0.1 | 189 | 0.035 | 0.002 |
| 0.2 | 194 | 0.025 | 0.001 |
| 0.3 | 398 | 0.016 | -0.000 |

Errors are largest at the best position. For each held-out slope, the model's top-ranked tested design equals the true best in 12 of 20 slopes, its position is within 0.1 of the true best in 20 of 20, and the mean FoS lost by taking its pick instead of the true best is 0.010 (maximum 0.075). Only 3 runs have a pile gain below 1.5 %, so the hypothesis "error is largest when the slip surface passes above the pile head" **could not be tested**.

**Limits.** 20 slopes; piles are modelled without structural failure; FoS0 must be supplied (see section 6).

## 6. Unreinforced model C and the FoS0 hand-off (Stage 5)

Script: `stage5_unreinforced.py all`. Files: `model_comparison_slope625.csv`, `per_geometry_error_slope625.csv`, `fos0_deployment_check.csv`, `deployment_check_ratio_models.csv`. Figure 10 (625), S5. Data: 625 runs (5 geometries x 125 soils). Two feature sets: `base` (c/gH, tan phi, tan beta, H) and `phys` (adds tan phi / tan beta and c/gH / tan beta).

Table 3c (leave-one-soil-triplet-out has 125 folds and a paired test over soils; leave-one-geometry-out has only 5 folds, so no paired test is possible):

| scheme | variant | model | seeds | RMSE (mean ± SD) | MAE | R2 (mean ± SD) | relative RMSE % | false-safe at 1.30, % of all designs | false-safe, % of 'safe' predictions | single fit (s) | vs best baseline, paired over slopes |
|---|---|---|---|---|---|---|---|---|---|---|---|
| soil | base | ridge_quadratic (baseline) | 1 | 0.011 | 0.009 | 1.000 | 0.6 | 0.2 | 0.2 |  | - |
| soil | base | extratrees | 5 | 0.022 ± 0.006 | 0.013 | 0.999 ± 0.001 | 1.0 | 0.2 | 0.2 |  | worse (30/125) |
| soil | base | linear_leaf_tree | 1 | 0.022 | 0.017 | 0.999 | 1.2 | 0.5 | 0.6 |  | worse (13/125) |
| soil | base | hgb | 1 | 0.024 | 0.018 | 0.998 | 1.3 | 1.0 | 1.2 |  | worse (19/125) |
| soil | base | rf | 5 | 0.037 ± 0.005 | 0.027 | 0.996 ± 0.001 | 1.8 | 0.5 | 0.6 |  | worse (3/125) |
| soil | base | mlp_extra | 5 | 0.075 ± 0.006 | 0.059 | 0.983 ± 0.003 | 4.4 | 1.3 | 1.6 |  | worse (0/125) |
| soil | base | mlr (baseline) | 1 | 0.077 | 0.064 | 0.982 | 5.1 | 1.8 | 2.1 |  | - |
| soil | base | mean (baseline) | 1 | 0.588 | 0.477 | -0.012 | 40.6 | 17.4 | 17.4 |  | - |
| soil | phys | ridge_quadratic (baseline) | 1 | 0.010 | 0.007 | 1.000 | 0.5 | 0.3 | 0.4 |  | - |
| soil | phys | extratrees | 5 | 0.016 ± 0.003 | 0.009 | 0.999 ± 0.000 | 0.7 | 0.2 | 0.2 |  | worse (52/125) |
| soil | phys | linear_leaf_tree | 1 | 0.017 | 0.013 | 0.999 | 1.1 | 0.3 | 0.4 |  | worse (13/125) |
| soil | phys | hgb | 1 | 0.022 | 0.017 | 0.999 | 1.2 | 0.6 | 0.8 |  | worse (8/125) |
| soil | phys | rf | 5 | 0.025 ± 0.003 | 0.017 | 0.998 ± 0.000 | 1.2 | 0.6 | 0.7 |  | worse (4/125) |
| soil | phys | mlr (baseline) | 1 | 0.036 | 0.028 | 0.996 | 2.1 | 0.6 | 0.8 |  | - |
| soil | phys | mlp_extra | 5 | 0.077 ± 0.013 | 0.061 | 0.982 ± 0.006 | 4.6 | 1.0 | 1.2 |  | worse (0/125) |
| soil | phys | mean (baseline) | 1 | 0.588 | 0.477 | -0.012 | 40.6 | 17.4 | 17.4 |  | - |
| geometry | base | hgb | 1 | 0.100 | 0.071 | 0.971 | 4.8 | 1.8 | 2.1 |  | n/a (too few folds) |
| geometry | base | mlr (baseline) | 1 | 0.102 | 0.083 | 0.969 | 6.9 | 1.6 | 2.0 |  | - |
| geometry | base | linear_leaf_tree | 1 | 0.126 | 0.089 | 0.954 | 5.8 | 1.4 | 1.8 |  | n/a (too few folds) |
| geometry | base | rf | 5 | 0.169 ± 0.042 | 0.131 | 0.912 ± 0.044 | 8.0 | 2.3 | 2.8 |  | n/a (too few folds) |
| geometry | base | extratrees | 5 | 0.179 ± 0.050 | 0.134 | 0.900 ± 0.049 | 9.0 | 3.0 | 3.6 |  | n/a (too few folds) |
| geometry | base | ridge_quadratic (baseline) | 1 | 0.279 | 0.213 | 0.773 | 19.1 | 6.4 | 7.5 |  | - |
| geometry | base | mlp_extra | 5 | 0.287 ± 0.083 | 0.233 | 0.743 ± 0.132 | 17.8 | 3.8 | 4.8 |  | n/a (too few folds) |
| geometry | base | mean (baseline) | 1 | 0.621 | 0.503 | -0.130 | 42.8 | 17.4 | 17.4 |  | - |
| geometry | phys | linear_leaf_tree | 1 | 0.027 | 0.020 | 0.998 | 1.5 | 0.3 | 0.4 |  | n/a (too few folds) |
| geometry | phys | mlr (baseline) | 1 | 0.043 | 0.030 | 0.995 | 2.4 | 0.5 | 0.6 |  | - |
| geometry | phys | ridge_quadratic (baseline) | 1 | 0.077 | 0.059 | 0.983 | 4.6 | 1.6 | 1.9 |  | - |
| geometry | phys | extratrees | 5 | 0.080 ± 0.004 | 0.038 | 0.981 ± 0.002 | 3.4 | 0.7 | 0.9 |  | n/a (too few folds) |
| geometry | phys | hgb | 1 | 0.084 | 0.048 | 0.980 | 4.0 | 0.8 | 1.0 |  | n/a (too few folds) |
| geometry | phys | rf | 5 | 0.092 ± 0.008 | 0.051 | 0.975 ± 0.004 | 4.2 | 1.2 | 1.4 |  | n/a (too few folds) |
| geometry | phys | mlp_extra | 5 | 0.336 ± 0.170 | 0.267 | 0.601 ± 0.410 | 18.5 | 3.0 | 4.1 |  | n/a (too few folds) |
| geometry | phys | mean (baseline) | 1 | 0.621 | 0.503 | -0.130 | 42.8 | 17.4 | 17.4 |  | - |

- **Soil held out**: the quadratic Ridge baseline is best (RMSE 0.0096, relative 0.54 %, R2 0.9997); the best tuned model is extratrees (RMSE 0.0158); tuned models clearly better than the best baseline across soils: none (physics features), none (base features). That is below the 1 % noise floor. R2 is above 0.98, so leakage was checked: the 625 set is a full grid of a smooth function, so a held-out soil sits between its neighbours (interpolation), and a shuffled-target test on both 625 schemes passes.
- **Geometry held out** (extrapolating to a different height/angle, only 5 folds): best tuned model linear_leaf_tree RMSE 0.027 with the physics-based inputs; results vary a lot between models and feature sets, so treat them as a rough guide.

**FoS0 hand-off to the reinforced models.** With each soil held out, model C reproduces the FoS0 of S01-S20 (as run in the geogrid batch 2) with mean |error| 0.75 % and maximum 2.25 %. Effect on the best ratio models when this predicted FoS0 replaces the true one:

| dataset | model | fos0_source | rmse | rel_rmse_pct | false_safe_rate_130 | margin90 |
|---|---|---|---|---|---|---|
| geogrid | linear_leaf_tree | true FoS0 (as reported in Stages 3-4) | 0.0492 | 3.5352 | 0.0131 | 0.0247 |
| geogrid | linear_leaf_tree | FoS0 from model C | 0.0465 | 3.4435 | 0.0188 | 0.0294 |
| geogrid | extratrees | true FoS0 (as reported in Stages 3-4) | 0.0507 | 3.2810 | 0.0275 | 0.0590 |
| geogrid | extratrees | FoS0 from model C | 0.0537 | 3.5371 | 0.0450 | 0.0685 |
| pile | hgb | true FoS0 (as reported in Stages 3-4) | 0.0276 | 1.9405 | 0.0137 | 0.0287 |
| pile | hgb | FoS0 from model C | 0.0309 | 2.3118 | 0.0240 | 0.0399 |
| pile | extratrees | true FoS0 (as reported in Stages 3-4) | 0.0281 | 1.8893 | 0.0183 | 0.0283 |
| pile | extratrees | FoS0 from model C | 0.0319 | 2.3041 | 0.0263 | 0.0396 |

**Independent check of the OptumGX 625 runs against Bishop limit equilibrium** (Figure 2; script `stage5_bishop_check.py`; files `bishop_check_*.csv`, `data/verification/slope_625_with_bishop_check.csv`). The file holds the same 625 runs (their FoS equals the raw 625 file) and a Bishop FoS for each; the restricted and unrestricted Bishop values are identical in every row. Deviation = 100 (OptumGX - Bishop) / Bishop:

- Over all 625 runs the mean deviation is -0.27 % (SD 0.37 %, range -1.33 to 0.41 %); RMSE on FoS 0.0099; 94 % of runs agree within 1 % and 77 % within 0.5 %. OptumGX is slightly lower than Bishop on average.
- Design decisions: OptumGX and Bishop disagree on "FoS >= 1.0" in 0 of 625 runs and on "FoS >= 1.30" in 2 (largest FoS gap among those 0.008).
- By geometry (deviation, %): G1 mean -0.06 (SD 0.19); G2 mean -0.58 (SD 0.31); G3 mean -0.11 (SD 0.29); G4 mean -0.55 (SD 0.33); G5 mean -0.04 (SD 0.29). G2 and G4 (both 30 deg slopes) deviate more than the others; why was not investigated.
- Context for model C: its held-out error against OptumGX is 0.54 % (relative RMS), about the size of the OptumGX-to-Bishop gap (0.46 %), so further accuracy gains on the 625 set would be inside the difference between two independent methods.

**In plain language.** An independent, much simpler method (Bishop, a slip-circle calculation) gives almost the same factor of safety as OptumGX on the 625 set, which supports using the OptumGX runs as the reference data. This is the only external check of the unreinforced runs in this pipeline; it says nothing about the reinforced runs. The columns `dom` (all zero) and `lam` in the Bishop file were not interpreted.

**Limits.** The S slopes lie inside the 625 grid, so these FoS0 errors are interpolation errors; a soil outside the grid will be worse.

## 7. What the models learned, and is it physical? (Stage 6)

Script: `stage6_interpret.py all`. Files: `permutation_importance.csv`, `partial_dependence_*.csv`, `pd_length_slopes_geogrid.csv`, `physical_checks_*.csv`, `taylor_stats.csv`, `error_vs_design_geogrid.csv`. Figures 10, 11a-c, S6.

**Permutation importance on held-out slopes** (rise in RMSE, FoS units, when a feature group is replaced by values from random other rows; leave-one-slope-out, tuning inside folds):

geogrid (baseline RMSE of the model without shuffling: linear_leaf_tree 0.0492, extratrees 0.0660):

| group | extratrees | linear_leaf_tree |
|---|---|---|
| grid length (L/H, N L/H) | 0.1230 | 0.1568 |
| slope inputs (c/gH, tan phi, tan beta, H) | 0.1297 | 0.1450 |
| FoS0 | 0.0077 | 0.0394 |
| strength (n_p/gH, N n_p/gH) | 0.0089 | 0.0240 |
| layers (N, Sv/H) | 0.0034 | 0.0136 |

pile (baseline RMSE of the model without shuffling: hgb 0.0276, extratrees 0.0305):

| group | extratrees | hgb |
|---|---|---|
| position (Pos, Pos^2, Pos x Lp) | 0.0931 | 0.1062 |
| slope inputs (c/gH, tan phi, tan beta, H) | 0.0487 | 0.0513 |
| length (Lp/H) | 0.0437 | 0.0280 |
| FoS0 | 0.0014 | 0.0039 |

slope625 (baseline RMSE of the model without shuffling: ridge_quadratic 0.0096, extratrees 0.0209):

| group | extratrees | ridge_quadratic |
|---|---|---|
| c/gH | 0.5017 | 0.5083 |
| tan phi | 0.4074 | 0.4065 |
| tan beta | 0.0145 | 0.0730 |
| H | 0.0027 | 0.0001 |

Geogrid: slope inputs and grid length dominate; strength, layers and FoS0 matter little. Pile: position dominates, then slope inputs, then length; FoS0 is almost unused once the slope inputs are known. 625 set: c/gH and tan phi dominate; H has no effect on its own because c/gH already contains it.

**Do the fitted models behave physically?**

- Geogrid, sweeping one variable at a time from each slope's median design (counts of slopes where predicted FoS falls by more than the 1 % noise floor):

| model | variable | slopes | slopes_with_drop_over_noise | worst_drop_pct |
|---|---|---|---|---|
| linear_leaf_tree | L_over_H | 20 | 0 | 0.881 |
| linear_leaf_tree | N_layers | 20 | 0 | 0.243 |
| linear_leaf_tree | n_p | 20 | 5 | 8.533 |
| extratrees | L_over_H | 20 | 0 | 0.220 |
| extratrees | N_layers | 20 | 0 | 0.951 |
| extratrees | n_p | 20 | 0 | 0.387 |

The linear-leaf tree has a non-physical dip in strength (n_p): FoS falls when strength rises in some slopes. ExtraTrees does not. Use a constrained or averaged model for strength-based design.

- Is there a plateau in length? Slope of predicted FoS/FoS0 against L/H (fitted models, from `pd_length_slopes_geogrid.csv`) compared with the data (Stage 1):

| model | subset | slope_L_0p5_to_1p0 | slope_L_1p2_to_1p5 |
|---|---|---|---|
| linear_leaf_tree | Sv<=0.8 | 0.445 | 0.425 |
| linear_leaf_tree | Sv>0.8 (batch-1 style) | 0.439 | 0.331 |
| extratrees | Sv<=0.8 | 0.379 | 0.215 |
| extratrees | Sv>0.8 (batch-1 style) | 0.372 | 0.117 |

The data give 0.02 above L/H 1.2 for batch 1 and 0.30 for batch 2. The models only partly reproduce the plateau, so they may over-state the gain from very long grids (the two subsets average different slopes, so this comparison is indicative, not exact).

- Pile (fitted models; `physical_checks_pile.csv`):

| model | n | best_pos_in_0p3_0p6 | worst_length_drop_pct | slopes_len_drop_gt_1p5pct | best_pos_within_0p1_of_data |
|---|---|---|---|---|---|
| extratrees | 20 | 20 | 1.861 | 3 | 20 |
| hgb | 20 | 20 | 2.276 | 4 | 20 |

Mid-slope positions come out best, as in the data; the models smooth out the data's occasional drop with longer piles.

**Taylor statistics** (Figure 10; ratio models on the ratio scale, the 625 set for the physics features, soil held out; correlation, standard-deviation ratio, centred RMS):

| dataset | variant | label | corr | std_ratio | centred_rms |
|---|---|---|---|---|---|
| geogrid | fos0_ratio | ridge_quadratic | 0.950 | 1.032 | 0.324 |
| geogrid | fos0_ratio | mlr | 0.937 | 0.949 | 0.349 |
| geogrid | fos0_ratio | extratrees | 0.973 | 0.912 | 0.241 |
| geogrid | fos0_ratio | linear_leaf_tree | 0.969 | 0.992 | 0.247 |
| pile | fos0_ratio | ridge_quadratic | 0.931 | 0.928 | 0.365 |
| pile | fos0_ratio | mlr | 0.833 | 0.847 | 0.554 |
| pile | fos0_ratio | extratrees | 0.973 | 0.959 | 0.232 |
| pile | fos0_ratio | linear_leaf_tree | 0.909 | 0.930 | 0.418 |
| pile | fos0_ratio | hgb | 0.971 | 0.971 | 0.241 |
| slope625 | phys | ridge_quadratic | 1.000 | 0.999 | 0.017 |
| slope625 | phys | mlr | 0.998 | 0.998 | 0.062 |
| slope625 | phys | extratrees | 1.000 | 0.992 | 0.024 |
| slope625 | phys | linear_leaf_tree | 1.000 | 0.996 | 0.029 |
| slope625 | phys | hgb | 0.999 | 0.996 | 0.038 |

**Limits.** The interpretation models are fitted on all rows (for explanation only; accuracy comes from the grouped CV). Permutation importance uses 5 repeats and one seed. Importance values for correlated inputs (N, Sv/H) are shared within a group.

## 8. Design optimisation: ML candidates (Stage 7)

Script: `stage7_optimise.py`. Files: `optimal_designs_geogrid.csv`, `optimal_designs_pile.csv`, `pareto_geogrid.csv`, `not_achievable_and_feasibility.csv`, `measure_comparison.csv`, `stage7_margins.csv`, `decision_check_tested_designs.csv`. Figure 13. **Everything in this section is an ML candidate, not a result.**

Method: each slope is predicted by models refitted without it; FoS0 comes from model C (soil held out). Geogrid: monotonic gradient boosting + ExtraTrees (ratio target), N from ceil(H/0.8) to floor(H/0.4), L/H 0.5-1.5 step 0.05, n_p 10-80 step 10. Pile: gradient boosting + ExtraTrees, position 0.1-0.9 step 0.05, Lp/H 0.5-1.5 step 0.125. A design is feasible only if **both** models predict FoS >= target + their own margin. Costs are quantity proxies only: geogrid area N·L (m2 per m run) and N·L·n_p; pile length Lp / 1.8 m per m run. No prices are used.

Margins (90 % over-prediction on tested designs, FoS0 error included):

| measure | model | margin90 | rows_used |
|---|---|---|---|
| geogrid | hgb_monotonic | 0.0567 | Sv<=0.8 tested designs, 20 slopes |
| geogrid | extratrees | 0.0478 | Sv<=0.8 tested designs, 20 slopes |
| pile | hgb | 0.0317 | all clean tested designs, 20 slopes |
| pile | extratrees | 0.0355 | all clean tested designs, 20 slopes |

Slopes (of 20) with at least one candidate predicted feasible:

| measure | 1.3 | 1.4 | 1.5 |
|---|---|---|---|
| geogrid | 16 | 11 | 9 |
| pile | 11 | 11 | 9 |

How reliable is the "declared feasible" rule on designs whose answer is known (tested designs, out-of-fold)?

| measure | target | n_tested | n_truly_feasible | n_declared_feasible | declared_and_truly | false_safe_declared | false_safe_share_of_declared | share_of_true_feasible_found |
|---|---|---|---|---|---|---|---|---|
| geogrid | 1.300 | 899 | 460 | 353 | 352 | 1 | 0.003 | 0.765 |
| geogrid | 1.400 | 899 | 303 | 228 | 227 | 1 | 0.004 | 0.749 |
| geogrid | 1.500 | 899 | 208 | 139 | 137 | 2 | 0.014 | 0.659 |
| pile | 1.300 | 875 | 357 | 282 | 282 | 0 | 0 | 0.790 |
| pile | 1.400 | 875 | 186 | 153 | 147 | 6 | 0.039 | 0.790 |
| pile | 1.500 | 875 | 95 | 67 | 64 | 3 | 0.045 | 0.674 |

Flags on the rank-1 geogrid candidates: 31 % have L/H > 1.3 (plateau uncertain), 25 % use n_p at the edge of the tested range, 3 % are far from any tested design.

**Limits.** The rule is conservative (it finds only part of the truly feasible designs); candidates are only top-3 per slope; the margin is a pooled average and does not protect an individual unlucky slope (see section 9). For geogrids, one of the two models in the rule (monotonic gradient boosting) was not distinguishable from the best linear baseline in the paired comparison of section 4; ExtraTrees, which must also agree, was clearly better. The monotonic model was kept in the rule because it cannot give non-physical dips in strength.

## 9. Verification in OptumGX (Stages 8 and 9)

Scripts: `stage8_make_verification_list.py`, `scripts/simulation/verify_designs.py` (**run by the user in OptumGX, not by Claude**), `stage9_compare.py`. Files: `outputs/verify_candidates*.csv`, `outputs/verify_results.csv`, `verification_*.csv`, `recommended_designs_confirmed.csv`, `outputs/stage9_summary.md`. Figures 13, 14.

The list has 126 runs: 6 controls (designs already simulated in the batches), the top 3 candidates per slope and measure at 1.30, and the best candidate at 1.40 and 1.50. Its geometry formulas (pile head/tip, grid length) reproduce all 802 geogrid and 900 pile reinforced rows of the batch files. All 126 verification runs finished with Status Success.

**Settings check.** The 6 control repeats reproduce the old batch FoS with a maximum difference of 0.037 % (noise floors 1 % and 1.5 %), so the verification runs use the same settings as the batches. Mesh: 2 runs changed by more than 1 % in the last step.

**Confirmed false-safe rate** (each candidate is declared feasible for the target(s) it was chosen for; "false-safe" = FoS < target in OptumGX; Wilson 95 % interval):

| group | n_declared_feasible | confirmed | false_safe | false_safe_rate | ci95_low | ci95_high | near_miss_within_noise |
|---|---|---|---|---|---|---|---|
| ALL | 121 | 116 | 5 | 0.041 | 0.018 | 0.093 | 3 |
| measure=geogrid | 68 | 65 | 3 | 0.044 | 0.015 | 0.122 | 2 |
| measure=geogrid, target=1.30 | 48 | 47 | 1 | 0.021 | 0.004 | 0.109 | 1 |
| measure=geogrid, target=1.40 | 11 | 10 | 1 | 0.091 | 0.016 | 0.377 | 1 |
| measure=geogrid, target=1.50 | 9 | 8 | 1 | 0.111 | 0.020 | 0.435 | 0 |
| measure=pile | 53 | 51 | 2 | 0.038 | 0.010 | 0.128 | 1 |
| measure=pile, target=1.30 | 33 | 33 | 0 | 0 | 0 | 0.104 | 0 |
| measure=pile, target=1.40 | 11 | 10 | 1 | 0.091 | 0.016 | 0.377 | 0 |
| measure=pile, target=1.50 | 9 | 8 | 1 | 0.111 | 0.020 | 0.435 | 1 |
| ML rank=1 | 67 | 63 | 4 | 0.060 | 0.024 | 0.144 | 2 |
| ML rank=2 | 27 | 26 | 1 | 0.037 | 0.007 | 0.183 | 1 |
| ML rank=3 | 27 | 27 | 0 | 0 | 0 | 0.125 | 0 |
| geogrid L/H > 1.3 | 21 | 21 | 0 | 0 | 0 | 0.155 | 0 |
| geogrid L/H <= 1.3 | 47 | 44 | 3 | 0.064 | 0.022 | 0.172 | 2 |
| geogrid n_p at range edge | 27 | 26 | 1 | 0.037 | 0.007 | 0.183 | 1 |
| geogrid n_p inside range | 41 | 39 | 2 | 0.049 | 0.013 | 0.161 | 1 |
| flagged far from tested | 1 | 1 | 0 | 0 | 0 | 0.793 | 0 |
| mesh not converged (>1 %) | 2 | 2 | 0 | 0 | 0 | 0.658 | 0 |

Overall 5 of 121 design-target pairs failed (4.1 %, 95 % interval 1.8-9.3 %); 3 of those missed by less than the noise floor. The failed pairs (`verification_failed_pairs.csv`):

| Run_ID | Measure | target | FoS | ML_pred_FoS_model1 | ML_pred_FoS_model2 | Design | near_miss |
|---|---|---|---|---|---|---|---|
| S08_G5_C10_P25_G16_VG002 | geogrid | 1.3000 | 1.2980 | 1.3637 | 1.3618 | N=14 L/H=0.6 n_p=10.0 | True |
| S08_G5_C10_P25_G16_VG004 | geogrid | 1.4000 | 1.3873 | 1.4778 | 1.4628 | N=13 L/H=0.75 n_p=20.0 | True |
| S08_G5_C10_P25_G16_VG005 | geogrid | 1.5000 | 1.4759 | 1.5847 | 1.5932 | N=13 L/H=0.9 n_p=20.0 | False |
| S08_G5_C10_P25_G16_VP004 | pile | 1.4000 | 1.3789 | 1.4873 | 1.4431 | Pos=0.5 Lp/H=0.75 | False |
| S10_G4_C5_P25_G20_VP005 | pile | 1.5000 | 1.4968 | 1.5406 | 1.5800 | Pos=0.5 Lp/H=1.5 | True |

**Is the ML error larger than the cross-validation error?** Like-for-like comparison (cross-validation on tested designs that the same rule declares feasible only just, against the verified candidates; the candidates' own median slack above the cut-off was 0.006 for geogrid and 0.025 for pile; error = ML minus OptumGX, positive means unsafe):

| measure | set | n | false_safe_rate | bias | rmse | mae | q90_over_prediction | max_over_prediction |
|---|---|---|---|---|---|---|---|---|
| geogrid | CV: tested designs just inside the cut-off (slack 0-0.05), pooled over targets | 139 | 0.0288 | -0.0172 | 0.0474 | 0.0389 | 0.0447 | 0.0960 |
| geogrid | VERIFICATION: candidates, pooled over their targets | 68 | 0.0441 | -0.0227 | 0.0496 | 0.0393 | 0.0282 | 0.1088 |
| pile | CV: tested designs just inside the cut-off (slack 0-0.05), pooled over targets | 152 | 0.0592 | -0.0081 | 0.0378 | 0.0293 | 0.0375 | 0.0816 |
| pile | VERIFICATION: candidates, pooled over their targets | 53 | 0.0377 | 0.0001 | 0.0308 | 0.0242 | 0.0351 | 0.0707 |

The verified error is similar to, not larger than, the cross-validation error; the samples are small (68 and 53 candidate-target pairs), so small differences should not be read into. (A comparison against all tested designs would flatter the verification, because candidates sit near the target where errors are smaller; the table above avoids that.) The failures are not independent: errors are correlated within a slope. Verification error by slope, largest mean over-prediction first (`verification_by_slope.csv`):

| Measure | Base_ID | n | mean_error | max_over_prediction |
|---|---|---|---|---|
| geogrid | S08_G5_C10_P25_G16 | 5 | 0.0734 | 0.1088 |
| pile | S12_G1_C10_P20_G17 | 5 | 0.0296 | 0.0707 |
| pile | S08_G5_C10_P25_G16 | 5 | 0.0287 | 0.0642 |
| pile | S07_G1_C10_P20_G20 | 5 | 0.0237 | 0.0490 |
| geogrid | S12_G1_C10_P20_G17 | 5 | 0.0222 | 0.0435 |
| pile | S18_G4_C10_P20_G20 | 5 | 0.0210 | 0.0466 |

**Confirmed designs.** The cheapest OptumGX-confirmed design per slope, measure and target, pooling the existing batch runs (which are OptumGX results too) and the verified candidates (full table `recommended_designs_confirmed.csv`; Table 6 `report_table6_recommended_designs_confirmed.csv`). Slopes with no confirmed design (Table 5):

| measure | target | slopes_with_no_OptumGX_confirmed_design | which |
|---|---|---|---|
| geogrid | 1.300 | 1 | S01 |
| geogrid | 1.400 | 7 | S01, S02, S03, S05, S11, S15, S17 |
| geogrid | 1.500 | 9 | S01, S02, S03, S05, S06, S11, S13, S15, S17 |
| pile | 1.300 | 6 | S01, S02, S04, S05, S11, S19 |
| pile | 1.400 | 9 | S01, S02, S03, S04, S05, S11, S15, S17, S19 |
| pile | 1.500 | 11 | S01, S02, S03, S04, S05, S06, S10, S11, S15, S17, S19 |

29 of the 77 confirmed recommendations clear their target by less than the noise floor, so they are borderline, not comfortably safe.

**Did the ML find cheaper designs than the best already-simulated design?** (saving = 1 - candidate cost / best existing cost, on the quantity proxy; negative means the candidate is dearer):

| measure | target | slopes_confirmed | slopes_with_both | cheaper_than_existing | median_saving_pct | mean_saving_pct | recommended_from_candidate |
|---|---|---|---|---|---|---|---|
| geogrid | 1.30 | 19 | 16 | 4 | -7.86 | -10.09 | 7 |
| geogrid | 1.40 | 13 | 12 | 8 | 4.72 | 6.64 | 8 |
| geogrid | 1.50 | 11 | 9 | 3 | -0.39 | -1.60 | 4 |
| pile | 1.30 | 14 | 11 | 0 | 0 | -10.61 | 3 |
| pile | 1.40 | 11 | 11 | 2 | 0 | -6.44 | 6 |
| pile | 1.50 | 9 | 8 | 1 | 0 | 2.08 | 5 |

In most slope-target cases the candidates were **not** cheaper than the best existing run (each slope already had 40-45 simulated designs, and the safety margin pushes candidates towards longer or stronger designs). The surrogate's demonstrated value here is reliability of its "feasible" label, not cost savings; do not claim savings.

**Limits.** 120 candidates on 20 slopes; verification ran on one machine; ExtraTrees used a single seed in Stage 7; the verification is only for slopes inside the training domain.

## 10. What can and cannot be claimed

Can be said: (i) grouped cross-validation gives much lower scores than random splits for flexible models, so earlier random-split scores should not be taken at face value; (ii) for these simulated slopes, ratio-target surrogates predict reinforced FoS with the errors in Tables 3, 3b and 3c, with FoS0 supplied by a quadratic model of the 625 set; (iii) candidate designs declared feasible by a two-model rule with a 90 % margin reached their targets in OptumGX at the rates in section 9.

Cannot be said: that the models are valid for field slopes, other soils, wet or seismic conditions, other geogrid types, multiple pile rows, or pile structural design; that they beat the linear baselines on the FoS target; that the optimiser saves cost; that any design complies with IRC:SP:102 (only "by analogy"). Models were not extrapolated outside the tested ranges.

Novelty: the project brief allows only the statement "to the authors' knowledge, no Indian study found combining ML surrogates with limit analysis to choose pile/geogrid designs against a code-based target FoS". No literature search was repeated in this pipeline; the authors must check it. The papers in `references/` were not re-read by this pipeline, and no other paper is cited here; any citation added later must be checked against its source.

## 11. Open items

- The Bishop check covers only the unreinforced 625 runs; there is no independent check of the reinforced runs other than the OptumGX control repeats.
- `batch_*.py` and the `*_designs.csv` files were not available; `verify_designs.py` was built from `pilot_reinforcement_3.py` and checked by the control runs. The NH-7 benchmark and pilots in `data/verification` were not re-analysed here.
- 20 slopes limit every conclusion; a second, independent set of slopes would be the most valuable addition. Errors are slope-correlated (S08 in verification).
- n_p is weakly identified in batch 2 (length dominates); the plateau in L/H is only partly reproduced; the pile length effect is smoothed by the models.
- Mesh: 25 pile runs and 1 geogrid run were excluded from primary training for mesh non-convergence; the sensitivity run shows little effect.

## Appendix A. Figures (300 dpi PNG in `figures/`; captions)

- `fig01_fos_625_by_geometry.png`: Unreinforced FoS of the 625 simulated slopes by geometry (box = quartiles, whiskers = range). Dashed line: FoS = 1.
- `fig02_optumgx_vs_bishop.png`: OptumGX against Bishop limit-equilibrium FoS for the 625 runs, coloured by geometry (left; grey band = 1 %) and the deviation in percent of Bishop against Bishop FoS (right).
- `fig03_geogrid_fos_vs_design.png`: Geogrid FoS against L/H, number of layers and strength for four slopes of batch 2 (S05, S10, S16, S18). Other variables vary between points.
- `fig04_pile_fos_vs_position.png`: Pile FoS against position along the slope (0 = crest) for each Lp/H, four slopes. Dashed: FoS = 1.30; dotted: unreinforced FoS.
- `fig05_pile_mesh_3_vs_6.png`: Pile FoS with 3 and 6 mesh-adaptivity steps. Left: run-by-run; right: difference. Red: the 25 mesh-unstable runs excluded from training.
- `fig06_correlation_matrices.png`: Correlation matrices of the inputs for the 625 set, geogrid and pile designs, and the engineered feature sets (VIF values in `vif.csv`).
- `fig07_wrong_vs_grouped_geogrid.png`: R2 for geogrid models under grouped cross-validation and under the WRONG random-row splits (hatched).
- `fig07_wrong_vs_grouped_pile.png`: Same for the pile models.
- `fig08_geogrid_pred_vs_true.png`: Predicted against OptumGX FoS for the best geogrid model of each variant (leave-one-slope-out). Grey band: 1 % noise floor.
- `fig08_pile_pred_vs_true.png`: Same for the pile models; grey band: 1.5 % noise floor. Ratio models are shown on the FoS scale with the true FoS0 (see section 5).
- `fig09_geogrid_per_slope_error.png`: RMSE per held-out slope, best geogrid model of each variant. Dashed: 1.5 x noise floor.
- `fig09_pile_per_slope_error.png`: RMSE per held-out slope, best pile model of each variant.
- `fig10_taylor_geogrid.png`: Taylor diagrams for the geogrid models. Ratio-model panels are on the ratio scale. Star: reference (perfect).
- `fig10_taylor_pile.png`: Taylor diagrams for the pile models.
- `fig10_taylor_slope625.png`: Taylor diagrams for the 625-set models (soil held out; geometry held out), physics features.
- `fig11a_permutation_importance.png`: Permutation importance on held-out slopes: geogrid, pile, 625 set. Bars: rise in RMSE; whiskers: SD over repeats.
- `fig11b_geogrid_partial_dependence.png`: Partial dependence of predicted FoS/FoS0 on L/H, N and n_p. Grey: per-slope curves (ExtraTrees); solid: Sv <= 0.8 m designs; dashed: wide-spacing designs.
- `fig11c_pile_partial_dependence.png`: Partial dependence of predicted FoS/FoS0 on pile position for each Lp/H.
- `fig12_feasibility_map.png`: Share of tested designs reaching 1.30, 1.40 and 1.50, per slope (data, not predictions). Blank: no designs.
- `fig13_pareto_geogrid_and_pile_positions.png`: ML candidates. Left: Pareto fronts (geogrid area against N·L·n_p) at target 1.30. Right: position of the cheapest feasible pile per slope and target.
- `fig14_ml_vs_optumgx_verification.png`: ML predicted against OptumGX FoS for the verified candidates. Red crosses: candidates that did not reach the target they were chosen for.
- `figS4_pile_error_vs_position.png`: Supplementary: pile model error against position, length and distance from the slope's best position.
- `figS5_unreinforced_pred_vs_true.png`: Supplementary: predicted against OptumGX FoS0, 625-set models.
- `figS6_geogrid_error_vs_design.png`: Supplementary: geogrid model bias and RMSE in bins of the design variables and of FoS.

## Appendix B. Tables

- Table 1 dataset summary: `report_table1_dataset_summary.csv` (section 1)
- Table 2 variable ranges: `report_table2_variable_ranges.csv` (section 1)
- Table 3, 3b, 3c model comparison: `report_table3_model_comparison_geogrid.csv`, `_pile.csv`, `_slope625.csv` (full version with all schemes: `model_comparison_*.csv`; paired comparisons: `paired_vs_baseline_*.csv`)
- MLR equation and coefficient tables: `mlr_coefficients_geogrid.csv`, `mlr_coefficients_pile.csv`
- Table 5 slopes with no confirmed design: `report_table5_infeasible_slopes.csv`
- Table 6 confirmed designs: `report_table6_recommended_designs_confirmed.csv`
- Table 7 applicability domain: `report_table7_applicability_domain.csv` (below)

## Appendix C. Applicability domain (where the models may be used)

Inside these ranges, for dry, static, homogeneous Mohr-Coulomb soil, one geogrid type and one pile row. Outside them the models are not to be used (they were not extrapolated).

| group | variable | min | max | distinct_values |
|---|---|---|---|---|
| slopes S01-S20 | slope height H (m) | 7 | 10 | 2 |
| slopes S01-S20 | slope angle (deg) | 30 | 45 | 3 |
| slopes S01-S20 | cohesion c (kPa) | 5 | 10 | 2 |
| slopes S01-S20 | friction angle (deg) | 20 | 35 | 4 |
| slopes S01-S20 | unit weight (kN/m3) | 16 | 20 | 5 |
| geogrid designs (Sv <= 0.8 m) | N_layers | 9 | 25 | 17 |
| geogrid designs (Sv <= 0.8 m) | Sv_m | 0.389 | 0.778 | 22 |
| geogrid designs (Sv <= 0.8 m) | L_over_H | 0.507 | 1.495 | 59 |
| geogrid designs (Sv <= 0.8 m) | n_p_kN_per_m | 10.600 | 78.500 | 59 |
| geogrid designs (Sv <= 0.8 m) | FoS | 0.830 | 2.424 | 899 |
| pile designs | Pos_frac | 0.100 | 0.900 | 9 |
| pile designs | Lp_over_H | 0.500 | 1.500 | 5 |
| pile designs | FoS | 0.735 | 1.871 | 875 |

Further conditions: geogrid horizontal layers at equal spacing, first layer half a spacing above the toe, Sv <= 0.8 m for recommendations, strength not reduced in the FoS search; pile 0.6 m diameter, 1.8 m spacing, lateral strength 300 kN/m, head on the slope face. The 625-set model covers c 5-25 kPa, phi 20-40 deg, gamma 16-20 kN/m3, but the reinforced models only c 5-10 kPa and phi 20-35 deg.

## Appendix D. How to reproduce

Run from the project folder with Python 3.12 (numpy, pandas, scipy, scikit-learn, matplotlib, joblib):

```
python scripts/ml/prepare_data.py
python scripts/ml/stage0_audit.py
python scripts/ml/stage1_eda.py
python scripts/ml/test_no_leakage.py
python scripts/ml/stage3_geogrid.py all
python scripts/ml/stage4_pile.py all
python scripts/ml/stage4_ratio_check.py
python scripts/ml/stage5_unreinforced.py all
python scripts/ml/stage5_bishop_check.py
python scripts/ml/stage6_interpret.py all
python scripts/ml/stage7_optimise.py
python scripts/ml/stage8_make_verification_list.py
# run scripts/simulation/verify_designs.py in the OptumGX IDE, put verify_results.csv in outputs/
python scripts/ml/stage9_compare.py
python scripts/ml/stage10_make_report.py
```

