# ==========================================================
# models.py - model classes that scikit-learn does not provide
#
# LinearLeafTree: the "interpretable piecewise model" (CLAUDE.md 6.7).
#   1. a shallow regression tree cuts the design space into a few regions
#      (these are the regimes: e.g. short grids that pull out vs long grids that do not)
#   2. inside each region a small ridge-regression line is fitted
# Few leaves -> the whole model can be written down and read.
# ==========================================================

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor


class LinearLeafTree(RegressorMixin, BaseEstimator):
    def __init__(self, max_depth=3, min_samples_leaf=40, alpha=1.0, random_state=None):
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.alpha = alpha
        self.random_state = random_state

    def fit(self, X, y):
        X, y = np.asarray(X, float), np.asarray(y, float)
        self.scaler_ = StandardScaler().fit(X)
        Z = self.scaler_.transform(X)
        self.tree_ = DecisionTreeRegressor(max_depth=self.max_depth, min_samples_leaf=self.min_samples_leaf,
                                           random_state=self.random_state).fit(Z, y)
        leaf = self.tree_.apply(Z)
        self.leaf_models_ = {l: Ridge(alpha=self.alpha).fit(Z[leaf == l], y[leaf == l]) for l in np.unique(leaf)}
        return self

    def predict(self, X):
        Z = self.scaler_.transform(np.asarray(X, float))
        leaf = self.tree_.apply(Z)
        out = np.empty(len(Z))
        for l, m in self.leaf_models_.items():
            idx = leaf == l
            if idx.any():
                out[idx] = m.predict(Z[idx])
        return out

    @property
    def n_leaves_(self):
        return len(self.leaf_models_)
