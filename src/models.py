"""The 11 algorithms: pipelines, small hyperparameter grids, subsample caps.

Baseline setting (step 6): NO imbalance handling (no class weights, no resampling);
the models see the natural fraud ratio. Imbalance methods are compared in step 7.
Every scaler sits inside the pipeline, so it is fit on the training fold only.

`max_train` caps the rows a model is trained on (random subsample that keeps the
natural class ratio), for algorithms that do not scale to ~1M rows (SVM, KNN,
AdaBoost on Sparkov) and for the autoencoder. Validation and test are always scored on ALL their rows.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
from sklearn.base import BaseEstimator
from sklearn.ensemble import AdaBoostClassifier, IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from common import SEED


class IsoForestDetector(BaseEstimator):
    """Isolation Forest; labels are ignored. Score = -score_samples (higher = more anomalous)."""

    def __init__(self, n_estimators=200, max_samples=256, n_jobs=-1, random_state=SEED):
        self.n_estimators, self.max_samples, self.n_jobs, self.random_state = n_estimators, max_samples, n_jobs, random_state

    def fit(self, X, y=None):
        self.model_ = IsolationForest(n_estimators=self.n_estimators, max_samples=self.max_samples,
                                      n_jobs=self.n_jobs, random_state=self.random_state).fit(X)
        return self

    def decision_function(self, X):
        return -self.model_.score_samples(X)


class AutoencoderDetector(BaseEstimator):
    """MLPRegressor trained to reconstruct NORMAL rows only (y == 0).

    Score = mean squared reconstruction error (higher = more anomalous). Early
    stopping uses a random 10% of the normal training rows (training fold only).
    """

    def __init__(self, hidden=16, bottleneck=8, alpha=1e-4, max_iter=100, random_state=SEED):
        self.hidden, self.bottleneck, self.alpha, self.max_iter, self.random_state = hidden, bottleneck, alpha, max_iter, random_state

    def fit(self, X, y):
        Xn = X[np.asarray(y) == 0]
        self.net_ = MLPRegressor(hidden_layer_sizes=(self.hidden, self.bottleneck, self.hidden), alpha=self.alpha,
                                 batch_size=1024, max_iter=self.max_iter, early_stopping=True,
                                 n_iter_no_change=5, random_state=self.random_state).fit(Xn, Xn)
        return self

    def decision_function(self, X):
        return np.mean((self.net_.predict(X) - X) ** 2, axis=1)


@dataclass
class ModelSpec:
    key: str
    label: str
    kind: str                                  # "supervised" | "unsupervised"
    build: Callable[..., object]               # build(**params) -> estimator
    grid: list[dict]
    max_train: dict = field(default_factory=dict)  # dataset -> row cap (None = all rows)
    parallel_folds: bool = True                # False when the model itself uses all cores


def _scaled(est):
    return Pipeline([("scale", StandardScaler()), ("model", est)])


MODELS: dict[str, ModelSpec] = {m.key: m for m in [
    ModelSpec("lr", "Logistic Regression", "supervised",
              lambda C: _scaled(LogisticRegression(C=C, max_iter=2000)),
              [{"C": 0.01}, {"C": 1.0}]),
    ModelSpec("nb", "Naive Bayes", "supervised",
              lambda var_smoothing: GaussianNB(var_smoothing=var_smoothing),
              [{"var_smoothing": 1e-9}, {"var_smoothing": 1e-3}]),
    ModelSpec("knn", "KNN", "supervised",
              lambda n_neighbors: _scaled(KNeighborsClassifier(n_neighbors=n_neighbors, weights="distance", algorithm="brute")),
              [{"n_neighbors": 5}, {"n_neighbors": 25}],
              max_train={"sparkov": 200_000, "paysim": 200_000}),
    ModelSpec("dt", "Decision Tree", "supervised",
              lambda max_depth: DecisionTreeClassifier(max_depth=max_depth, min_samples_leaf=20, random_state=SEED),
              [{"max_depth": 6}, {"max_depth": 12}, {"max_depth": 20}]),
    ModelSpec("svm", "SVM (RBF)", "supervised",
              lambda C: _scaled(SVC(C=C, kernel="rbf", gamma="scale", cache_size=1000, random_state=SEED)),
              [{"C": 0.1}, {"C": 1.0}],
              max_train={"ulb": 50_000, "sparkov": 50_000, "paysim": 50_000}),
    ModelSpec("rf", "Random Forest", "supervised",
              lambda min_samples_leaf: RandomForestClassifier(n_estimators=200, min_samples_leaf=min_samples_leaf,
                                                              max_features="sqrt", n_jobs=-1, random_state=SEED),
              [{"min_samples_leaf": 1}, {"min_samples_leaf": 10}],
              parallel_folds=False),
    ModelSpec("ada", "AdaBoost", "supervised",
              lambda max_depth: AdaBoostClassifier(DecisionTreeClassifier(max_depth=max_depth, random_state=SEED),
                                                   n_estimators=200, learning_rate=0.5, random_state=SEED),
              [{"max_depth": 1}, {"max_depth": 3}],
              max_train={"sparkov": 300_000, "paysim": 300_000}),  # sequential boosting; ~18 min per config already on ULB
    ModelSpec("xgb", "XGBoost", "supervised",
              lambda max_depth: XGBClassifier(n_estimators=300, learning_rate=0.1, max_depth=max_depth, subsample=0.8,
                                              colsample_bytree=0.8, tree_method="hist", n_jobs=-1,
                                              random_state=SEED),
              [{"max_depth": 4}, {"max_depth": 8}],
              parallel_folds=False),
    ModelSpec("mlp", "MLP", "supervised",
              lambda alpha: _scaled(MLPClassifier(hidden_layer_sizes=(64, 32), alpha=alpha, batch_size=1024,
                                                  max_iter=30, random_state=SEED)),
              [{"alpha": 1e-4}, {"alpha": 1e-2}]),
    ModelSpec("iforest", "Isolation Forest", "unsupervised",
              lambda max_samples: IsoForestDetector(max_samples=max_samples),
              [{"max_samples": 256}, {"max_samples": 4096}],
              parallel_folds=False),
    ModelSpec("ae", "Autoencoder", "unsupervised",
              lambda bottleneck: _scaled(AutoencoderDetector(bottleneck=bottleneck)),
              [{"bottleneck": 4}, {"bottleneck": 8}],
              max_train={"sparkov": 300_000, "paysim": 300_000}),
]}
