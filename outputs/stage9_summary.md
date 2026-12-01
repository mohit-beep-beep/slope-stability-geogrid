# Stage 9 summary (printed by scripts/ml/stage9_compare.py)

```
CONTROLS: 6 repeats of already-simulated designs; max |difference| 0.037 % (noise floors: 1 % geogrid, 1.5 % pile). The verification settings reproduce the batch settings.

CANDIDATES verified: 120 (geogrid 68, pile 52); mesh not converged (>1 % last step): 2 ['S12_G1_C10_P20_G17_VP004', 'S20_G5_C10_P30_G18_VP005']

CONFIRMED false-safe rate (declared feasible by the ML rule but FoS < target in OptumGX):
                       group  n_declared_feasible  confirmed  false_safe  false_safe_rate  ci95_low  ci95_high  near_miss_within_noise
                         ALL                  121        116           5            0.041     0.018      0.093                       3
             measure=geogrid                   68         65           3            0.044     0.015      0.122                       2
measure=geogrid, target=1.30                   48         47           1            0.021     0.004      0.109                       1
measure=geogrid, target=1.40                   11         10           1            0.091     0.016      0.377                       1
measure=geogrid, target=1.50                    9          8           1            0.111     0.020      0.435                       0
                measure=pile                   53         51           2            0.038     0.010      0.128                       1
   measure=pile, target=1.30                   33         33           0            0.000     0.000      0.104                       0
   measure=pile, target=1.40                   11         10           1            0.091     0.016      0.377                       0
   measure=pile, target=1.50                    9          8           1            0.111     0.020      0.435                       1
                   ML rank=1                   67         63           4            0.060     0.023      0.144                       2
                   ML rank=2                   27         26           1            0.037     0.007      0.183                       1
                   ML rank=3                   27         27           0            0.000     0.000      0.125                       0
           geogrid L/H > 1.3                   21         21           0            0.000     0.000      0.155                       0
          geogrid L/H <= 1.3                   47         44           3            0.064     0.022      0.172                       2
   geogrid n_p at range edge                   27         26           1            0.037     0.007      0.183                       1
    geogrid n_p inside range                   41         39           2            0.049     0.013      0.161                       1
     flagged far from tested                    1          1           0            0.000     0.000      0.793                       0
   mesh not converged (>1 %)                    2          2           0            0.000     0.000      0.658                       0

ERROR: verification vs cross-validation (error = ML - OptumGX, positive = unsafe):
measure                                          group   n    bias   rmse    mae  q90_over_prediction  max_over_prediction
geogrid CV, all tested designs (min of the two models) 899 -0.0246 0.0619 0.0432               0.0298               0.1283
geogrid   CV, tested designs declared feasible at 1.30 353 -0.0360 0.0860 0.0681               0.0670               0.1283
geogrid   CV, tested designs declared feasible at 1.40 228 -0.0446 0.1021 0.0860               0.0973               0.1283
geogrid   CV, tested designs declared feasible at 1.50 139 -0.0530 0.1205 0.1058               0.1103               0.1283
geogrid                   VERIFICATION, all candidates  68 -0.0227 0.0496 0.0393               0.0282               0.1088
geogrid       VERIFICATION, candidates chosen for 1.30  48 -0.0201 0.0377 0.0305               0.0159               0.0638
geogrid       VERIFICATION, candidates chosen for 1.40  11 -0.0293 0.0630 0.0541               0.0303               0.0755
geogrid       VERIFICATION, candidates chosen for 1.50   9 -0.0285 0.0788 0.0684               0.0566               0.1088
   pile CV, all tested designs (min of the two models) 875 -0.0055 0.0309 0.0199               0.0251               0.2168
   pile   CV, tested designs declared feasible at 1.30 282 -0.0060 0.0462 0.0347               0.0475               0.2168
   pile   CV, tested designs declared feasible at 1.40 153 -0.0046 0.0569 0.0447               0.0614               0.2168
   pile   CV, tested designs declared feasible at 1.50  67 -0.0026 0.0685 0.0554               0.0762               0.2168
   pile                   VERIFICATION, all candidates  52  0.0001 0.0308 0.0242               0.0351               0.0707
   pile       VERIFICATION, candidates chosen for 1.30  33 -0.0064 0.0250 0.0199               0.0270               0.0308
   pile       VERIFICATION, candidates chosen for 1.40  11  0.0020 0.0402 0.0349               0.0466               0.0642
   pile       VERIFICATION, candidates chosen for 1.50   9  0.0170 0.0374 0.0286               0.0534               0.0707

LIKE-FOR-LIKE: CV on tested designs just inside the cut-off vs the verified candidates:
measure                                                                            set   n  false_safe_rate    bias   rmse    mae  q90_over_prediction  max_over_prediction
geogrid CV: tested designs just inside the cut-off (slack 0-0.05), pooled over targets 139           0.0288 -0.0172 0.0474 0.0389               0.0447               0.0960
geogrid                            VERIFICATION: candidates, pooled over their targets  68           0.0441 -0.0227 0.0496 0.0393               0.0282               0.1088
geogrid                          candidates' own slack above the cut-off (median, max)  68              NaN  0.0062 0.0877    NaN                  NaN                  NaN
   pile CV: tested designs just inside the cut-off (slack 0-0.05), pooled over targets 152           0.0592 -0.0081 0.0378 0.0293               0.0375               0.0816
   pile                            VERIFICATION: candidates, pooled over their targets  53           0.0377  0.0001 0.0308 0.0242               0.0351               0.0707
   pile                          candidates' own slack above the cut-off (median, max)  52              NaN  0.0253 0.1566    NaN                  NaN                  NaN

DESIGNS THAT FAILED THEIR TARGET (false-safe):
                  Run_ID Measure  target    FoS  ML_pred_FoS_model1  ML_pred_FoS_model2                 Design  near_miss
S08_G5_C10_P25_G16_VG002 geogrid     1.3 1.2980              1.3637              1.3618  N=14 L/H=0.6 n_p=10.0       True
S08_G5_C10_P25_G16_VG004 geogrid     1.4 1.3873              1.4778              1.4628 N=13 L/H=0.75 n_p=20.0       True
S08_G5_C10_P25_G16_VG005 geogrid     1.5 1.4759              1.5847              1.5932  N=13 L/H=0.9 n_p=20.0      False
S08_G5_C10_P25_G16_VP004    pile     1.4 1.3789              1.4873              1.4431      Pos=0.5 Lp/H=0.75      False
 S10_G4_C5_P25_G20_VP005    pile     1.5 1.4968              1.5406              1.5800       Pos=0.5 Lp/H=1.5       True

CONFIRMED recommendations (cheapest OptumGX-confirmed design: existing batch runs + verified candidates), slopes confirmed of 20:
target   1.3  1.4  1.5
Measure               
geogrid   19   13   11
pile      14   11    9

Did the ML candidates beat the best EXISTING run on the cost proxy? (geogrid cost = area N L, pile cost = pile length per m run)
measure  target  slopes_confirmed  slopes_with_both  cheaper_than_existing  median_saving_pct  mean_saving_pct  recommended_from_candidate
geogrid     1.3                19                16                      4          -7.864387       -10.093024                           7
geogrid     1.4                13                12                      8           4.720223         6.643197                           8
geogrid     1.5                11                 9                      3          -0.386100        -1.596327                           4
   pile     1.3                14                11                      0          -0.000800       -10.605948                           3
   pile     1.4                11                11                      2           0.000229        -6.439127                           6
   pile     1.5                 9                 8                      1           0.000229         2.083544                           5

Recommended designs that clear their target by less than the noise floor (1 % geogrid, 1.5 % pile): 29 of 77

VERIFICATION ERROR BY SLOPE (error = ML - OptumGX; positive = ML over-predicts). Largest mean over-prediction:
Measure            Base_ID  n  mean_error  max_over_prediction
geogrid S08_G5_C10_P25_G16  5      0.0734               0.1088
   pile S12_G1_C10_P20_G17  5      0.0296               0.0707
   pile S08_G5_C10_P25_G16  5      0.0287               0.0642
   pile S07_G1_C10_P20_G20  5      0.0237               0.0490
geogrid S12_G1_C10_P20_G17  5      0.0222               0.0435
   pile S18_G4_C10_P20_G20  5      0.0210               0.0466

No confirmed design (slope, measure, target): S01 geogrid 1.30; S01 geogrid 1.40; S01 geogrid 1.50; S02 geogrid 1.40; S02 geogrid 1.50; S03 geogrid 1.40; S03 geogrid 1.50; S05 geogrid 1.40; S05 geogrid 1.50; S06 geogrid 1.50; S11 geogrid 1.40; S11 geogrid 1.50; S13 geogrid 1.50; S15 geogrid 1.40; S15 geogrid 1.50; S17 geogrid 1.40; S17 geogrid 1.50; S01 pile 1.30; S01 pile 1.40; S01 pile 1.50; S02 pile 1.30; S02 pile 1.40; S02 pile 1.50; S03 pile 1.40; S03 pile 1.50; S04 pile 1.30; S04 pile 1.40; S04 pile 1.50; S05 pile 1.30; S05 pile 1.40; S05 pile 1.50; S06 pile 1.50; S10 pile 1.50; S11 pile 1.30; S11 pile 1.40; S11 pile 1.50; S15 pile 1.40; S15 pile 1.50; S17 pile 1.40; S17 pile 1.50; S19 pile 1.30; S19 pile 1.40; S19 pile 1.50
```
