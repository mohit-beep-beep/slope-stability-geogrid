# Data audit (Stage 0)

Made by `scripts/ml/stage0_audit.py`. Simulation data only; no field data.

## Checks: 49 passed, 0 failed

- PASS: 625 set has 625 rows (expect 625)
- PASS: 625 set: all Status == Success
- PASS: 625 set: five geometries x 125 soils
- PASS: 625 set: H in {7, 10}
- PASS: 625 set: c in 5-25 kPa
- PASS: 625 set: phi in 20-40 deg
- PASS: 625 set: gamma in 16-20
- PASS: 625 set: FoS mean 1.877 (expect 1.88), max 3.741 (expect 3.74)
- PASS: geogrid1: 810 rows (expect 810)
- PASS: geogrid1: 10 slopes (expect 10)
- PASS: geogrid1: runs per slope 81-81 (expect 81)
- PASS: geogrid1: Reinforced is yes/no strings
- PASS: geogrid1: exactly one unreinforced run per slope
- PASS: geogrid1: all Status == Success
- PASS: geogrid1: all FoS > 0
- PASS: geogrid1: 810 rows with Use_for_training (expect 810)
- PASS: geogrid1: FoS_unreinforced column equals the 'no' run of its slope (max gap 0)
- PASS: geogrid2: 820 rows (expect 820)
- PASS: geogrid2: 20 slopes (expect 20)
- PASS: geogrid2: runs per slope 41-41 (expect 41)
- PASS: geogrid2: Reinforced is yes/no strings
- PASS: geogrid2: exactly one unreinforced run per slope
- PASS: geogrid2: all Status == Success
- PASS: geogrid2: all FoS > 0
- PASS: geogrid2: 819 rows with Use_for_training (expect 819)
- PASS: geogrid2: FoS_unreinforced column equals the 'no' run of its slope (max gap 0)
- PASS: pile6: 920 rows (expect 920)
- PASS: pile6: 20 slopes (expect 20)
- PASS: pile6: runs per slope 46-46 (expect 46)
- PASS: pile6: Reinforced is yes/no strings
- PASS: pile6: exactly one unreinforced run per slope
- PASS: pile6: all Status == Success
- PASS: pile6: all FoS > 0
- PASS: pile6: 895 rows with Use_for_training (expect 895)
- PASS: pile6: FoS_unreinforced column equals the 'no' run of its slope (max gap 0)
- PASS: geogrid1: N_layers filled for reinforced runs
- PASS: geogrid2: max Sv 0.778 m (expect <= 0.8)
- PASS: geogrid1: Sv range 0.70-3.33 m (expect about 0.7-3.3)
- PASS: geogrid2: Use_for_training False rows = ['S17_G4_C5_P20_G19_D001']
- PASS: 10 Base_IDs appear in both geogrid batches (expect 10, S01-S10)
- PASS: raw pile files: 920 and 920 rows (expect 920 each)
- PASS: pile6_clean has the same Run_IDs as pile6_ALL
- PASS: pile6: 25 rows with Use_for_training False (expect 25)
- PASS: pile6: Diameter_saved constant = [600.0] mm (expect 600)
- PASS: pile6: Spacing_m constant = [1.8] (expect 1.8)
- PASS: pile6: Lateral_kN_per_m constant = [300.0] (expect 300)
- PASS: pile6: Pos_frac in 0.1-0.9 and Lp/H in 0.5-1.5
- PASS: pile_ALL (3 steps): 141 runs with > 2 % change in last step (expect 141)
- PASS: FoS0 agreement geogrid1 vs geogrid2 on S01-S10: max |diff| 0.00 % (limit 1 %)

## Row counts and training rows

| file | rows | use_for_training |
|---|---|---|
| slope625 | 625 | n/a |
| geogrid1 | 810 | 810 |
| geogrid2 | 820 | 819 |
| pile6 | 920 | 895 |
| pile6_raw | 920 | n/a |
| pile3_raw | 920 | n/a |

## Variable ranges

### 625 set

| variable | min | max | n_unique |
|---|---|---|---|
| Slope_Height_m | 7.000 | 10.000 | 2 |
| Slope_Angle_deg | 30.000 | 45.000 | 3 |
| Cohesion_kPa | 5.000 | 25.000 | 5 |
| Friction_Angle_deg | 20.000 | 40.000 | 5 |
| Unit_Weight_Dry_kN_m3 | 16.000 | 20.000 | 5 |
| Factor_of_Safety | 0.699 | 3.741 | 589 |

### geogrid1 (reinforced runs)

| variable | min | max | n_unique |
|---|---|---|---|
| N_layers | 3.000 | 10.000 | 8 |
| Sv_m | 0.700 | 3.333 | 15 |
| L_over_H | 0.507 | 1.495 | 80 |
| L_m | 3.549 | 14.950 | 160 |
| n_p_kN_per_m | 10.800 | 79.700 | 80 |
| Total_grid_length_m_per_m | 11.487 | 149.500 | 159 |
| FoS | 0.787 | 2.049 | 800 |
| Improvement_ratio | 1.013 | 1.836 | 792 |

### geogrid2 (reinforced runs)

| variable | min | max | n_unique |
|---|---|---|---|
| N_layers | 9.000 | 25.000 | 17 |
| Sv_m | 0.389 | 0.778 | 22 |
| L_over_H | 0.522 | 1.483 | 40 |
| L_m | 3.654 | 14.830 | 80 |
| n_p_kN_per_m | 10.600 | 78.500 | 40 |
| Total_grid_length_m_per_m | 33.390 | 328.000 | 80 |
| FoS | 0.830 | 2.424 | 800 |
| Improvement_ratio | 1.017 | 1.950 | 796 |

### pile6 (reinforced runs)

| variable | min | max | n_unique |
|---|---|---|---|
| Pos_frac | 0.100 | 0.900 | 9 |
| Lp_over_H | 0.500 | 1.500 | 5 |
| Lp_m | 3.500 | 15.000 | 10 |
| FoS | 0.735 | 1.871 | 900 |
| Improvement_ratio | 0.998 | 1.682 | 893 |

## Slopes S01-S20 (applicability domain)

| variable | min | max | n_unique |
|---|---|---|---|
| H_m | 7.000 | 10.000 | 2 |
| Beta_deg | 30.000 | 45.000 | 3 |
| c_kPa | 5.000 | 10.000 | 2 |
| phi_deg | 20.000 | 35.000 | 4 |
| gamma_kN_m3 | 16.000 | 20.000 | 5 |
| FoS0_g2 | 0.701 | 1.252 | 20 |

| Base_ID | H_m | Beta_deg | c_kPa | phi_deg | gamma_kN_m3 | FoS0_g2 | FoS0_g1 | FoS0_pile |
|---|---|---|---|---|---|---|---|---|
| S01_G5_C5_P20_G20 | 10.000 | 45.000 | 5 | 20 | 20 | 0.701 | 0.701 | 0.699 |
| S02_G1_C5_P20_G20 | 7.000 | 41.186 | 5 | 20 | 20 | 0.857 | 0.857 | 0.856 |
| S03_G3_C5_P20_G17 | 7.000 | 45.000 | 5 | 20 | 17 | 0.847 | 0.847 | 0.845 |
| S04_G5_C5_P25_G18 | 10.000 | 45.000 | 5 | 25 | 18 | 0.859 | 0.859 | 0.856 |
| S05_G4_C5_P20_G20 | 10.000 | 30.000 | 5 | 20 | 20 | 1.005 | 1.005 | 1.005 |
| S06_G2_C5_P20_G20 | 7.000 | 30.000 | 5 | 20 | 20 | 1.114 | 1.114 | 1.112 |
| S07_G1_C10_P20_G20 | 7.000 | 41.186 | 10 | 20 | 20 | 1.142 | 1.142 | 1.141 |
| S08_G5_C10_P25_G16 | 10.000 | 45.000 | 10 | 25 | 16 | 1.152 | 1.152 | 1.151 |
| S09_G3_C5_P30_G16 | 7.000 | 45.000 | 5 | 30 | 16 | 1.159 | 1.159 | 1.155 |
| S10_G4_C5_P25_G20 | 10.000 | 30.000 | 5 | 25 | 20 | 1.211 | 1.211 | 1.210 |
| S11_G1_C5_P20_G19 | 7.000 | 41.186 | 5 | 20 | 19 | 0.873 | nan | 0.872 |
| S12_G1_C10_P20_G17 | 7.000 | 41.186 | 10 | 20 | 17 | 1.234 | nan | 1.234 |
| S13_G2_C5_P20_G19 | 7.000 | 30.000 | 5 | 20 | 19 | 1.132 | nan | 1.130 |
| S14_G2_C5_P20_G16 | 7.000 | 30.000 | 5 | 20 | 16 | 1.197 | nan | 1.196 |
| S15_G3_C5_P20_G19 | 7.000 | 45.000 | 5 | 20 | 19 | 0.811 | nan | 0.809 |
| S16_G3_C5_P35_G19 | 7.000 | 45.000 | 5 | 35 | 19 | 1.249 | nan | 1.245 |
| S17_G4_C5_P20_G19 | 10.000 | 30.000 | 5 | 20 | 19 | 1.019 | nan | 1.018 |
| S18_G4_C10_P20_G20 | 10.000 | 30.000 | 10 | 20 | 20 | 1.246 | nan | 1.244 |
| S19_G5_C5_P25_G20 | 10.000 | 45.000 | 5 | 25 | 20 | 0.832 | nan | 0.830 |
| S20_G5_C10_P30_G18 | 10.000 | 45.000 | 10 | 30 | 18 | 1.252 | nan | 1.248 |

## FoS_unreinforced by batch (each batch has its own domain)

g1_vs_g2_pct is the check that matters (S01-S10 only). pile_vs_g2_pct is information only: the pile domain has a deeper base (2H), so a difference is expected.

| Base_ID | geogrid1 | geogrid2 | pile6 | g1_vs_g2_pct | pile_vs_g2_pct |
|---|---|---|---|---|---|
| S01_G5_C5_P20_G20 | 0.701 | 0.701 | 0.699 | 0.000 | -0.349 |
| S02_G1_C5_P20_G20 | 0.857 | 0.857 | 0.856 | 0.000 | -0.114 |
| S03_G3_C5_P20_G17 | 0.847 | 0.847 | 0.845 | 0.000 | -0.259 |
| S04_G5_C5_P25_G18 | 0.859 | 0.859 | 0.856 | 0.000 | -0.401 |
| S05_G4_C5_P20_G20 | 1.005 | 1.005 | 1.005 | 0.000 | -0.068 |
| S06_G2_C5_P20_G20 | 1.114 | 1.114 | 1.112 | 0.000 | -0.141 |
| S07_G1_C10_P20_G20 | 1.142 | 1.142 | 1.141 | 0.000 | -0.081 |
| S08_G5_C10_P25_G16 | 1.152 | 1.152 | 1.151 | 0.000 | -0.094 |
| S09_G3_C5_P30_G16 | 1.159 | 1.159 | 1.155 | 0.000 | -0.391 |
| S10_G4_C5_P25_G20 | 1.211 | 1.211 | 1.210 | 0.000 | -0.060 |
| S11_G1_C5_P20_G19 | nan | 0.873 | 0.872 | nan | -0.112 |
| S12_G1_C10_P20_G17 | nan | 1.234 | 1.234 | nan | -0.029 |
| S13_G2_C5_P20_G19 | nan | 1.132 | 1.130 | nan | -0.148 |
| S14_G2_C5_P20_G16 | nan | 1.197 | 1.196 | nan | -0.124 |
| S15_G3_C5_P20_G19 | nan | 0.811 | 0.809 | nan | -0.251 |
| S16_G3_C5_P35_G19 | nan | 1.249 | 1.245 | nan | -0.324 |
| S17_G4_C5_P20_G19 | nan | 1.019 | 1.018 | nan | -0.115 |
| S18_G4_C10_P20_G20 | nan | 1.246 | 1.244 | nan | -0.138 |
| S19_G5_C5_P25_G20 | nan | 0.832 | 0.830 | nan | -0.256 |
| S20_G5_C10_P30_G18 | nan | 1.252 | 1.248 | nan | -0.308 |

## Runs per slope

- geogrid1: 10 slopes, 81-81 runs each
- geogrid2: 20 slopes, 41-41 runs each
- pile6: 20 slopes, 46-46 runs each

## Missing values

### slope625

none

### geogrid1

| column | missing |
|---|---|
| QC_flags | 810 |
| Mesh_noise_pct | 810 |

### geogrid2

| column | missing |
|---|---|
| QC_flags | 820 |
| Mesh_noise_pct | 820 |

### pile6

| column | missing |
|---|---|
| Pos_frac | 20 |
| Pile_x_m | 20 |
| Head_y_m | 20 |
| Lp_over_H | 20 |
| Lp_m | 20 |
| Tip_y_m | 20 |
| Tip_below_toe_m | 20 |
| Diameter_saved | 20 |
| Spacing_m | 20 |
| Lateral_kN_per_m | 20 |
| QC_flags | 895 |

### pile6_raw

| column | missing |
|---|---|
| Pos_frac | 20 |
| Pile_x_m | 20 |
| Head_y_m | 20 |
| Lp_over_H | 20 |
| Lp_m | 20 |
| Tip_y_m | 20 |
| Tip_below_toe_m | 20 |
| Diameter_saved | 20 |
| Spacing_m | 20 |
| Lateral_kN_per_m | 20 |
| QC_flags | 895 |

### pile3_raw

| column | missing |
|---|---|
| Pos_frac | 20 |
| Pile_x_m | 20 |
| Head_y_m | 20 |
| Lp_over_H | 20 |
| Lp_m | 20 |
| Tip_y_m | 20 |
| Tip_below_toe_m | 20 |
| Diameter_saved | 20 |
| Spacing_m | 20 |
| Lateral_kN_per_m | 20 |
| QC_flags | 779 |

## QC flags still present in cleaned files

- geogrid1: none
- geogrid2: none
- pile6: mesh not converged (>1% last step) (25)
