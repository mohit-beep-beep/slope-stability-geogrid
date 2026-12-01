# ==========================================================
# harness.py - Stage 2: shared code for every model (data, CV, metrics, baselines)
#
# Nothing here trains a "real" model. Every later stage imports this file so that
# all models are scored the same way:
#   * load_dataset()    cleaned data, Use_for_training rows only, engineered features
#   * make_splits()     group CV splitters (leave-one-slope-out etc.). The only
#                       random-row splitter is random_row_splits(), labelled WRONG.
#   * run_cv()          fit/predict over the folds, optional tuning inside each fold
#   * evaluate()        RMSE, MAE, R2, relative error, false-safe rate, per-slope error
#   * baselines()       mean predictor, quadratic Ridge, multiple linear regression
#   * error_margin()    one-sided 90 % margin from the out-of-fold residuals
#
# Plain-language reminder: every slope has ~40 near-identical designs ("siblings").
# If siblings land on both sides of a split, the model has effectively seen the
# test answer. So whole slopes (groups) are held out together.
# ==========================================================

import os
import sys
import time

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import ParameterSampler
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

SEEDS = [0, 1, 2, 3, 4]
TARGET_FOS = [1.30, 1.40, 1.50]
NOISE_FLOOR = {"geogrid": 0.01, "pile": 0.015, "slope625": 0.01}     # relative, CLAUDE.md

# CLAUDE.md section 4.4: never features
FORBIDDEN = ["FoS", "FoS_log", "FoS_per_adapt_step", "Last_step_change_pct", "Improvement_ratio",
             "Mobilized_volume_m3_per_m", "Elements_final", "Run_time_s", "Mesh_noise_pct", "Mesh_flag",
             "Use_for_training", "QC_flags", "Status", "Run_ID", "Design_ID", "Base_ID", "Machine", "Hostname",
             "Timestamp", "Project_kept", "Batch", "Reduce_strength_in", "Reinforced", "Diameter_saved",
             "Spacing_m", "Lateral_kN_per_m", "Factor_of_Safety", "Element_Count", "Run_Time_sec",
             "Geometry_ID", "Soil_ID"]

SLOPE_FEATURES = ["c_over_gH", "tan_phi", "tan_beta", "H_m"]
DESIGN_FEATURES = {
    "geogrid": ["N_layers", "Sv_over_H", "L_over_H", "np_over_gH", "N_np_over_gH", "N_L_over_H"],
    "pile": ["Pos_frac", "Lp_over_H", "Pos_sq", "Pos_x_Lp"],
    "slope625": [],
}
KIND = {"geogrid1": "geogrid", "geogrid2": "geogrid", "geogrid": "geogrid", "pile6": "pile", "slope625": "slope625"}


# ---------------------------------------------------------------- data
def _add_slope_features(d):
    gh = d["gamma_kN_m3"] * d["H_m"]
    d["c_over_gH"] = d["c_kPa"] / gh
    d["tan_phi"] = np.tan(np.radians(d["phi_deg"]))
    d["tan_beta"] = np.tan(np.radians(d["Beta_deg"]))
    return gh


def _load_625():
    r = pd.read_csv("data/raw/slope_dataset_625.csv")
    r = r[r["Status"] == "Success"]
    d = pd.DataFrame({"H_m": r["Slope_Height_m"], "Beta_deg": r["Slope_Angle_deg"], "c_kPa": r["Cohesion_kPa"],
                      "phi_deg": r["Friction_Angle_deg"], "gamma_kN_m3": r["Unit_Weight_Dry_kN_m3"],
                      "FoS": r["Factor_of_Safety"], "Geometry_ID": r["Geometry_ID"]})
    d["Soil_ID"] = d["c_kPa"].astype(str) + "_" + d["phi_deg"].astype(str) + "_" + d["gamma_kN_m3"].astype(str)
    _add_slope_features(d)
    return d.reset_index(drop=True)


def load_dataset(name, use_all=False):
    """name: geogrid1, geogrid2, geogrid (both batches), pile6, slope625.
    Returns reinforced rows (the unreinforced reference row of each slope is a baseline, not a design)
    with Use_for_training == True, unless use_all=True (sensitivity run)."""
    if name == "slope625":
        return _load_625()
    files = {"geogrid1": ["geogrid1"], "geogrid2": ["geogrid2"], "geogrid": ["geogrid1", "geogrid2"],
             "pile6": ["pile6"]}[name]
    d = pd.concat([pd.read_csv(f"data/processed/{f}_clean.csv") for f in files], ignore_index=True)
    d = d[d["Reinforced"] == "yes"]
    if not use_all:
        d = d[d["Use_for_training"]]
    d = d.reset_index(drop=True)
    gh = _add_slope_features(d)
    if KIND[name] == "geogrid":
        d["Sv_over_H"] = d["Sv_m"] / d["H_m"]
        d["np_over_gH"] = d["n_p_kN_per_m"] / gh
        d["N_np_over_gH"] = d["N_layers"] * d["n_p_kN_per_m"] / gh
        d["N_L_over_H"] = d["N_layers"] * d["L_over_H"]
    else:
        d["Pos_sq"] = d["Pos_frac"] ** 2
        d["Pos_x_Lp"] = d["Pos_frac"] * d["Lp_over_H"]
    return d


def feature_list(name, with_fos0=False):
    f = SLOPE_FEATURES + DESIGN_FEATURES[KIND[name]]
    if with_fos0:
        if name == "slope625":
            raise ValueError("the unreinforced model has no FoS0 input")
        f = f + ["FoS_unreinforced"]
    return f


def make_target(d, target="FoS"):
    if target == "FoS":
        return d["FoS"].to_numpy(float)
    if target == "ratio":
        return (d["FoS"] / d["FoS_unreinforced"]).to_numpy(float)
    raise ValueError(target)


def to_fos(pred, d, target="FoS"):
    return pred if target == "FoS" else pred * d["FoS_unreinforced"].to_numpy(float)


# ---------------------------------------------------------------- splitters
def group_column(d, scheme):
    if "Base_ID" in d:                       # geogrid / pile data
        if scheme in ("loso", "rkfold"):
            return "Base_ID"
        raise ValueError(f"scheme {scheme} is only for the 625 set")
    return {"geometry": "Geometry_ID", "soil": "Soil_ID", "rkfold": "Soil_ID"}[scheme]


def leave_one_group_out(groups):
    groups = np.asarray(groups)
    return [(np.where(groups != g)[0], np.where(groups == g)[0]) for g in sorted(set(groups))]


def repeated_group_kfold(groups, n_splits=5, seed=0):
    """Shuffle the group labels with this seed, deal them into n_splits folds. Different seed = different folds."""
    groups = np.asarray(groups)
    uniq = np.array(sorted(set(groups)))
    order = np.random.RandomState(seed).permutation(len(uniq))
    fold_of = {uniq[i]: k % n_splits for k, i in enumerate(order)}
    fold = np.array([fold_of[g] for g in groups])
    return [(np.where(fold != k)[0], np.where(fold == k)[0]) for k in range(n_splits)]


def make_splits(d, scheme, seed=0):
    """scheme: loso | rkfold (repeated 5-fold by group) | geometry | soil (625 set)."""
    g = d[group_column(d, scheme)].to_numpy()
    return repeated_group_kfold(g, 5, seed) if scheme == "rkfold" else leave_one_group_out(g)


def random_row_splits(n, n_splits=5, seed=0):
    """WRONG PROTOCOL: splits rows at random, so siblings of a slope sit in train and test.
    Only for the 'wrong vs right' comparison figure. Never use for model choice."""
    rng = np.random.RandomState(seed)
    fold = rng.permutation(n) % n_splits
    return [(np.where(fold != k)[0], np.where(fold == k)[0]) for k in range(n_splits)]


# ---------------------------------------------------------------- baselines
def baselines():
    return {
        "mean": DummyRegressor(strategy="mean"),
        "ridge_quadratic": make_pipeline(StandardScaler(), PolynomialFeatures(2, include_bias=False), Ridge(alpha=1.0)),
        "mlr": make_pipeline(StandardScaler(), LinearRegression()),
    }


# ---------------------------------------------------------------- CV with optional inner tuning
def inner_score(est, X, y, groups, seed, n_inner=5):
    """RMSE of est under group k-fold on the TRAINING rows only."""
    err = []
    for tr, te in repeated_group_kfold(groups, n_inner, seed):
        m = clone(est).fit(X[tr], y[tr])
        err.append((m.predict(X[te]) - y[te]) ** 2)
    return float(np.sqrt(np.concatenate(err).mean()))


def tune_inside_fold(est, X_train, y_train, g_train, tuning, seed):
    """Random search. tuning = {"param_dist": {...}, "n_iter": 20}. Sees only the training rows it is given."""
    best, best_score = None, np.inf
    for p in ParameterSampler(tuning["param_dist"], tuning["n_iter"], random_state=seed):
        s = inner_score(clone(est).set_params(**p), X_train, y_train, g_train, seed, tuning.get("n_inner", 5))
        if s < best_score:
            best, best_score = p, s
    return best


def seeded_clone(model, seed):
    """Clone and give every random_state parameter (also inside pipelines) this seed."""
    m = clone(model)
    names = [k for k in m.get_params() if k == "random_state" or k.endswith("__random_state")]
    return m.set_params(**{k: seed for k in names}) if names else m


def _one_fold(model, X, y, groups, tr, te, seed, tuning):
    m = seeded_clone(model, seed)
    if tuning:
        m.set_params(**tune_inside_fold(m, X[tr], y[tr], groups[tr], tuning, seed))
    return te, m.fit(X[tr], y[tr]).predict(X[te])


def run_cv(model, d, features, scheme, seed=0, target="FoS", tuning=None, n_jobs=1):
    """Out-of-fold predictions (always returned as FoS). Every row is predicted exactly once.
    The CV seed also seeds the model. n_jobs > 1 runs folds in parallel (same answers)."""
    from joblib import Parallel, delayed
    splits = make_splits(d, scheme, seed)
    groups = d[group_column(d, scheme)].to_numpy()
    X, y = d[features].to_numpy(float), make_target(d, target)
    pred = np.full(len(d), np.nan)
    t0 = time.time()
    outs = Parallel(n_jobs=n_jobs)(delayed(_one_fold)(model, X, y, groups, tr, te, seed, tuning) for tr, te in splits)
    for te, p in outs:
        pred[te] = p
    assert not np.isnan(pred).any(), "some rows were never in a test fold"
    return dict(pred=to_fos(pred, d, target), time_s=time.time() - t0, n_folds=len(splits), seed=seed)


# ---------------------------------------------------------------- metrics
def design_decision_metrics(y_true, y_pred, target):
    safe_true, safe_pred = y_true >= target, y_pred >= target
    n_pred_safe = int(safe_pred.sum())
    return {
        f"accuracy_{target:.2f}": float((safe_true == safe_pred).mean()),
        f"false_safe_rate_{target:.2f}": float((safe_pred & ~safe_true).mean()),          # of all designs
        f"false_safe_of_predicted_safe_{target:.2f}": float((safe_pred & ~safe_true).sum() / n_pred_safe)
        if n_pred_safe else np.nan,                                                       # share of "safe" claims that are wrong
        f"false_unsafe_rate_{target:.2f}": float((~safe_pred & safe_true).mean()),
    }


def evaluate(y_true, y_pred, noise_rel, targets=TARGET_FOS):
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    res = y_pred - y_true
    rmse = float(np.sqrt((res ** 2).mean()))
    out = {"rmse": rmse, "mae": float(np.abs(res).mean()),
           "r2": float(1 - (res ** 2).sum() / ((y_true - y_true.mean()) ** 2).sum()),
           "rel_rmse_pct": float(100 * np.sqrt(((res / y_true) ** 2).mean())),
           "noise_floor_pct": 100 * noise_rel,
           "bias": float(res.mean())}
    for t in targets:
        out.update(design_decision_metrics(y_true, y_pred, t))
    return out


def per_group_error(d, y_pred, group_col):
    r = pd.DataFrame({"group": d[group_col].to_numpy(), "res": np.asarray(y_pred) - d["FoS"].to_numpy(),
                      "true": d["FoS"].to_numpy()})
    t = r.groupby("group").apply(lambda g: pd.Series({"n": len(g), "rmse": np.sqrt((g["res"] ** 2).mean()),
                                                      "mae": g["res"].abs().mean(), "bias": g["res"].mean()}),
                                 include_groups=False)
    return t.sort_values("rmse", ascending=False)


def summarise_seeds(metric_dicts):
    """mean and SD over seeds for every metric (SD with ddof=1)."""
    t = pd.DataFrame(metric_dicts)
    return pd.DataFrame({"mean": t.mean(), "sd": t.std(ddof=1)})


def error_margin(y_true, y_pred, q=0.90):
    """One-sided empirical margin: the q-quantile of OVER-prediction (pred - true) in the out-of-fold residuals.
    A design is declared feasible only if predicted FoS >= target + margin."""
    return float(max(np.quantile(np.asarray(y_pred) - np.asarray(y_true), q), 0.0))


# ---------------------------------------------------------------- applicability domain
def domain_ranges(d, cols=("H_m", "Beta_deg", "c_kPa", "phi_deg", "gamma_kN_m3")):
    return {c: (float(d[c].min()), float(d[c].max())) for c in cols}


def in_domain(row, ranges):
    return all(lo <= row[c] <= hi for c, (lo, hi) in ranges.items())


# ---------------------------------------------------------------- bookkeeping
def write_requirements(path="outputs/requirements.txt"):
    import matplotlib, scipy, sklearn
    os.makedirs(os.path.dirname(path), exist_ok=True)
    pkgs = {"numpy": np, "pandas": pd, "scipy": scipy, "scikit-learn": sklearn, "matplotlib": matplotlib}
    lines = [f"python=={sys.version.split()[0]}"] + [f"{k}=={m.__version__}" for k, m in pkgs.items()]
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
