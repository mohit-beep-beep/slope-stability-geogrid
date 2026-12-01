# ==========================================================
# test_no_leakage.py - Stage 2 leakage test (run before ANY training)
#
# Checks (CLAUDE.md section 6.6):
#   1. data loaders return the expected rows, and only Use_for_training rows
#   2. in every fold of every split scheme and seed, no group is on both sides
#      (Base_ID for geogrid/pile; geometry or soil triplet for the 625 set)
#   3. every row is in exactly one test fold per scheme/seed
#   4. forbidden columns are never in a feature list; FoS0 only when asked for
#   5. a model fitted on SHUFFLED targets scores R2 <= ~0 under grouped CV
#   6. the harness can SEE leakage: a flexible model scores higher under the wrong
#      random-row split than under grouped CV (if it did not, the test is blind)
#   7. tuning inside a fold never sees that fold's test rows
#   8. metric functions give the right answer on a hand-made example
# If any test fails the script exits with code 1: stop and fix before training.
# It prints PASS/FAIL only; none of these numbers are results.
#
# Run from the project folder:   python scripts/ml/test_no_leakage.py
# ==========================================================

import sys

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score

import harness as h

DATASETS = {"geogrid1": 800, "geogrid2": 799, "geogrid": 1599, "pile6": 875, "slope625": 625}
FOLDS = {("geogrid1", "loso"): 10, ("geogrid2", "loso"): 20, ("geogrid", "loso"): 20, ("pile6", "loso"): 20,
         ("slope625", "geometry"): 5, ("slope625", "soil"): 125}
results = []


def test(fn):
    try:
        fn()
        results.append((True, fn.__name__))
    except AssertionError as e:
        results.append((False, f"{fn.__name__}: {e}"))
    return fn


def schemes_for(name):
    return ["geometry", "soil", "rkfold"] if name == "slope625" else ["loso", "rkfold"]


@test
def loaders_return_expected_rows():
    for name, n in DATASETS.items():
        d = h.load_dataset(name)
        assert len(d) == n, f"{name}: {len(d)} rows, expected {n}"
        if name != "slope625":
            assert (d["Reinforced"] == "yes").all(), f"{name}: unreinforced reference rows leaked into the design set"
            assert d["Use_for_training"].all(), f"{name}: Use_for_training False rows present"
    assert len(h.load_dataset("pile6", use_all=True)) == 900, "sensitivity run should give all 900 reinforced pile rows"
    assert len(h.load_dataset("geogrid2", use_all=True)) == 800


@test
def excluded_rows_are_not_loaded():
    import pandas as pd
    for name, f in [("pile6", "pile6"), ("geogrid2", "geogrid2")]:
        raw = pd.read_csv(f"data/processed/{f}_clean.csv")
        bad = set(raw.loc[~raw["Use_for_training"], "Run_ID"])
        assert bad, "expected some excluded rows"
        assert not (bad & set(h.load_dataset(name)["Run_ID"])), f"{name}: an excluded run was loaded"


@test
def no_group_on_both_sides_of_any_fold():
    for name in DATASETS:
        d = h.load_dataset(name)
        for scheme in schemes_for(name):
            for seed in (h.SEEDS if scheme == "rkfold" else [0]):
                col = h.group_column(d, scheme)
                g = d[col].to_numpy()
                splits = h.make_splits(d, scheme, seed)
                seen = np.zeros(len(d), int)
                for tr, te in splits:
                    assert not (set(g[tr]) & set(g[te])), f"{name}/{scheme}/seed{seed}: group in both train and test"
                    assert not (set(tr) & set(te)), f"{name}/{scheme}: a row is in both train and test"
                    assert len(tr) + len(te) == len(d), f"{name}/{scheme}: train+test != all rows"
                    if "Base_ID" in d:      # always check the real slope id too, not only the chosen column
                        assert not (set(d["Base_ID"].iloc[tr]) & set(d["Base_ID"].iloc[te]))
                    seen[te] += 1
                assert (seen == 1).all(), f"{name}/{scheme}/seed{seed}: a row is not in exactly one test fold"
                if scheme != "rkfold":
                    assert len(splits) == FOLDS[(name, scheme)], f"{name}/{scheme}: {len(splits)} folds"
                else:
                    assert len(splits) == 5


@test
def combined_geogrid_keeps_both_batches_of_a_slope_together():
    d = h.load_dataset("geogrid")
    both = d.groupby("Base_ID")["Batch"].nunique()
    assert (both == 2).sum() == 10, "expected S01-S10 in both batches"
    for tr, te in h.make_splits(d, "loso"):
        assert len(set(d["Base_ID"].iloc[te])) == 1 and not (set(d["Base_ID"].iloc[te]) & set(d["Base_ID"].iloc[tr]))


@test
def different_seeds_give_different_folds():
    d = h.load_dataset("pile6")
    a = [tuple(te) for _, te in h.make_splits(d, "rkfold", 0)]
    b = [tuple(te) for _, te in h.make_splits(d, "rkfold", 1)]
    assert a != b, "seeds 0 and 1 gave identical folds"


@test
def forbidden_columns_are_never_features():
    for name in DATASETS:
        for fos0 in ([False] if name == "slope625" else [False, True]):
            f = h.feature_list(name, fos0)
            bad = set(f) & set(h.FORBIDDEN)
            assert not bad, f"{name}: forbidden features {bad}"
            assert ("FoS_unreinforced" in f) == fos0, f"{name}: FoS0 presence does not match with_fos0={fos0}"
            d = h.load_dataset(name)
            assert set(f) <= set(d.columns), f"{name}: feature missing from data {set(f) - set(d.columns)}"
            assert not d[f].isna().any().any(), f"{name}: NaN in features"


@test
def shuffled_targets_score_nothing():
    for name, scheme in [("geogrid", "loso"), ("pile6", "loso"), ("slope625", "soil"), ("slope625", "geometry")]:
        d = h.load_dataset(name)
        d["FoS"] = np.random.RandomState(0).permutation(d["FoS"].to_numpy())
        out = h.run_cv(h.baselines()["ridge_quadratic"], d, h.feature_list(name), scheme, target="FoS")
        r2 = r2_score(d["FoS"], out["pred"])
        assert r2 <= 0.05, f"{name}: R2 {r2:.3f} on shuffled targets (should be <= ~0)"


@test
def harness_can_see_leakage():
    d = h.load_dataset("geogrid")
    f = h.feature_list("geogrid")
    model = ExtraTreesRegressor(n_estimators=60, random_state=0, n_jobs=1)
    grouped = h.run_cv(model, d, f, "loso")["pred"]
    X, y = d[f].to_numpy(float), d["FoS"].to_numpy()
    wrong = np.full(len(d), np.nan)
    for tr, te in h.random_row_splits(len(d), 5, 0):
        wrong[te] = model.fit(X[tr], y[tr]).predict(X[te])
    r2_g, r2_w = r2_score(y, grouped), r2_score(y, wrong)
    assert r2_w > r2_g, f"random-row split ({r2_w:.3f}) not higher than grouped ({r2_g:.3f}): leakage would go unseen"


class IdSpy(Ridge):
    """Ridge that records which rows it was fitted on (last column of X is a row id and is dropped)."""
    seen = set()

    def fit(self, X, y):
        IdSpy.seen.update(X[:, -1].astype(int).tolist())
        return super().fit(X[:, :-1], y)

    def predict(self, X):
        return super().predict(X[:, :-1])


@test
def tuning_inside_fold_never_sees_test_rows():
    d = h.load_dataset("pile6")
    d["row_id"] = np.arange(len(d))
    f = h.feature_list("pile6") + ["row_id"]
    tuning = {"param_dist": {"alpha": [0.01, 0.1, 1.0, 10.0]}, "n_iter": 3}
    for tr, te in h.make_splits(d, "rkfold", 0):
        IdSpy.seen = set()
        X, y, g = d[f].to_numpy(float), d["FoS"].to_numpy(), d["Base_ID"].to_numpy()
        h.tune_inside_fold(IdSpy(), X[tr], y[tr], g[tr], tuning, 0)
        assert IdSpy.seen <= set(tr.tolist()), "tuning saw rows outside the training fold"
        assert not (IdSpy.seen & set(te.tolist())), "tuning saw test rows"
    # and the full run_cv with tuning works end to end
    out = h.run_cv(IdSpy(), d, f, "rkfold", seed=0, tuning=tuning)
    assert len(out["pred"]) == len(d)


@test
def metrics_give_hand_checked_answers():
    y = np.array([1.0, 1.2, 1.4, 1.6])
    p = np.array([1.1, 1.4, 1.2, 1.6])                   # errors +0.1, +0.2, -0.2, 0
    m = h.evaluate(y, p, 0.01, targets=[1.30])
    assert abs(m["rmse"] - np.sqrt((0.01 + 0.04 + 0.04) / 4)) < 1e-12
    assert abs(m["mae"] - 0.125) < 1e-12
    # target 1.30: true safe = [F,F,T,T]; predicted safe = [F,T,F,T]
    assert m["false_safe_rate_1.30"] == 0.25 and m["false_unsafe_rate_1.30"] == 0.25
    assert m["false_safe_of_predicted_safe_1.30"] == 0.5 and m["accuracy_1.30"] == 0.5
    assert abs(h.error_margin(y, p, 0.9) - np.quantile(p - y, 0.9)) < 1e-12
    base = h.load_dataset("pile6")
    ratio_pred = h.make_target(base, "ratio")
    assert np.allclose(h.to_fos(ratio_pred, base, "ratio"), base["FoS"]), "ratio -> FoS round trip failed"


@test
def mean_predictor_is_not_skilful_under_grouped_cv():
    for name in ["geogrid", "pile6"]:
        d = h.load_dataset(name)
        out = h.run_cv(h.baselines()["mean"], d, h.feature_list(name), "loso")
        assert r2_score(d["FoS"], out["pred"]) <= 0.0, f"{name}: mean predictor has R2 > 0"


if __name__ == "__main__":
    for ok, msg in results:
        print(("PASS  " if ok else "FAIL  ") + msg)
    n_fail = sum(1 for ok, _ in results if not ok)
    print(f"\n{len(results) - n_fail} passed, {n_fail} failed")
    h.write_requirements()
    print("package versions written to outputs/requirements.txt")
    sys.exit(1 if n_fail else 0)
