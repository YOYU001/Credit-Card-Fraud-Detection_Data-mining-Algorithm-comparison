"""Shared helpers for model experiments: data loading, CV folds, metrics.

Rules followed (AGENTS.md §4):
- Features come from the explicit lists (ULB: results/preprocess/ulb_preprocess.json,
  Sparkov: SPARKOV_NUMERIC + SPARKOV_CATEGORICAL, PaySim: PAYSIM_NUMERIC). `y`, `t`, `cc_num`, `dest`
  and PaySim's `demo_*` balance columns are never features.
- Rows stay in time order; CV = TimeSeriesSplit on that order.
- Sparkov `category` is one-hot encoded here with the FIXED category list stored in
  the parquet dtype (a schema, nothing is learned from the data). Scaling, which
  does learn from data, stays inside the model pipelines.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    matthews_corrcoef,
    precision_recall_curve,
    roc_auc_score,
)
from sklearn.model_selection import TimeSeriesSplit

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
PRED = ROOT / "data" / "predictions"   # row-level scores (git-ignored, used for case studies / stacking)
RESULTS = ROOT / "results"
SEED = 42
N_SPLITS = 5
MIN_VAL_FRAUDS = 30


@dataclass
class Dataset:
    name: str
    X_train: np.ndarray
    y_train: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    features: list[str]


def _design_matrix(df: pd.DataFrame, numeric: list[str], categorical: list[str]) -> tuple[np.ndarray, list[str]]:
    parts = [df[numeric].to_numpy(dtype=np.float32)]
    names = list(numeric)
    for col in categorical:
        cats = list(df[col].cat.categories)
        codes = df[col].cat.codes.to_numpy()
        if (codes < 0).any():
            raise ValueError(f"missing / unknown category in {col}")
        onehot = np.zeros((len(df), len(cats)), dtype=np.float32)
        onehot[np.arange(len(df)), codes] = 1.0
        parts.append(onehot)
        names += [f"{col}={c}" for c in cats]
    return np.hstack(parts), names


def load_dataset(name: str) -> Dataset:
    if name == "ulb":
        meta = json.loads((RESULTS / "preprocess" / "ulb_preprocess.json").read_text())
        numeric, categorical = meta["features"], []
    elif name == "sparkov":
        from preprocess import SPARKOV_CATEGORICAL, SPARKOV_NUMERIC
        numeric, categorical = SPARKOV_NUMERIC, SPARKOV_CATEGORICAL
    elif name == "paysim":
        from preprocess import PAYSIM_NUMERIC
        numeric, categorical = PAYSIM_NUMERIC, []   # demo_* balance columns are never features
    else:
        raise ValueError(name)
    out = {}
    for split in ("train", "test"):
        df = pd.read_parquet(PROC / f"{name}_{split}.parquet")
        if not df["t"].is_monotonic_increasing:
            raise ValueError(f"{name}_{split} is not sorted by time")
        X, feats = _design_matrix(df, numeric, categorical)
        out[split] = (X, df["y"].to_numpy(dtype=np.int8), feats)
    if out["train"][2] != out["test"][2]:
        raise ValueError("train/test feature columns differ")
    return Dataset(name, out["train"][0], out["train"][1], out["test"][0], out["test"][1], out["train"][2])


def time_folds(y: np.ndarray, n_splits: int = N_SPLITS) -> tuple[list[tuple[np.ndarray, np.ndarray]], pd.DataFrame]:
    """TimeSeriesSplit folds; reduce n_splits until every validation fold has >= MIN_VAL_FRAUDS frauds."""
    for k in range(n_splits, 2, -1):
        folds = list(TimeSeriesSplit(n_splits=k).split(np.zeros(len(y))))
        if all(y[va].sum() >= MIN_VAL_FRAUDS for _, va in folds):
            break
    else:
        raise ValueError("fewer than MIN_VAL_FRAUDS frauds even with 3 folds")
    rows = [{
        "fold": i + 1,
        "train_rows": len(tr), "train_frauds": int(y[tr].sum()), "train_fraud_pct": 100 * y[tr].mean(),
        "val_rows": len(va), "val_frauds": int(y[va].sum()), "val_fraud_pct": 100 * y[va].mean(),
    } for i, (tr, va) in enumerate(folds)]
    return folds, pd.DataFrame(rows)


def stratified_cap(y: np.ndarray, cap: int | None, seed: int) -> np.ndarray:
    """Indices of a random subsample of at most `cap` rows that keeps the class ratio (natural ratio)."""
    idx = np.arange(len(y))
    if cap is None or len(y) <= cap:
        return idx
    rng = np.random.default_rng(seed)
    frac = cap / len(y)
    keep = [rng.choice(idx[y == c], size=max(1, int(round(frac * (y == c).sum()))), replace=False) for c in (0, 1)]
    return np.sort(np.concatenate(keep))


def best_f1_threshold(y: np.ndarray, score: np.ndarray) -> float:
    """Threshold (predict fraud if score >= thr) with the highest F1; on an exact F1 tie the LOWER threshold wins."""
    p, r, thr = precision_recall_curve(y, score)
    f1 = np.divide(2 * p * r, p + r, out=np.zeros_like(p), where=(p + r) > 0)
    return float(thr[np.argmax(f1[:-1])])


def ranking_metrics(y: np.ndarray, score: np.ndarray) -> dict:
    return {"pr_auc": float(average_precision_score(y, score)),
            "roc_auc": float(roc_auc_score(y, score)),
            "prevalence": float(y.mean())}


def threshold_metrics(y: np.ndarray, score: np.ndarray, thr: float) -> dict:
    pred = (score >= thr).astype(np.int8)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    return {"threshold": float(thr), "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
            "precision": float(prec), "recall": float(rec),
            "f1": float(2 * prec * rec / (prec + rec)) if prec + rec else 0.0,
            "mcc": float(matthews_corrcoef(y, pred)),
            "accuracy": float((tp + tn) / len(y))}


def model_scores(model, X: np.ndarray) -> np.ndarray:
    """Higher = more likely fraud. predict_proba if the model has it, else decision_function."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return model.decision_function(X)
