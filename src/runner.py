"""Shared fit / score / CV helpers for steps 6 and 7.

`make(*args)` must be a module-level function (picklable by reference) that returns a fresh
unfitted estimator, so folds can be fitted in parallel joblib workers.
"""
from __future__ import annotations

import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed
from sklearn.exceptions import ConvergenceWarning

SRC = str(Path(__file__).resolve().parent)
if SRC not in sys.path:
    sys.path.insert(0, SRC)
os.environ["PYTHONPATH"] = SRC + os.pathsep + os.environ.get("PYTHONPATH", "")  # joblib workers import src modules
from common import SEED, model_scores, ranking_metrics, stratified_cap  # noqa: E402

TRAIN_SCORE_CAP = 200_000   # rows used to measure PR-AUC on the training rows (speed)
FOLD_JOBS = 3               # folds fitted in parallel for single-core models (RAM limit)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _n_iter(model):
    final = model.steps[-1][1] if hasattr(model, "steps") else model
    n_iter = getattr(final, "n_iter_", None)
    if n_iter is None and hasattr(final, "net_"):
        n_iter = final.net_.n_iter_
    return None if n_iter is None else np.asarray(n_iter).max().item()


def fit_and_score(make, args: tuple, cap, X, y, tr, eval_sets: dict, seed: int, train_score: bool = True):
    """Fit make(*args) on rows `tr` (capped to `cap` rows, class ratio kept); score each eval set."""
    fit_idx = tr[stratified_cap(y[tr], cap, seed)]
    model = make(*args)
    t0 = time.time()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.fit(X[fit_idx], y[fit_idx])
    fit_s = time.time() - t0
    fit_info = {"convergence_warnings": sum(issubclass(w.category, ConvergenceWarning) for w in caught),
                "other_warnings": sorted({str(w.message)[:120] for w in caught
                                          if not issubclass(w.category, ConvergenceWarning)}),
                "n_iter": _n_iter(model)}
    train_pr = None
    if train_score:
        sub = fit_idx[stratified_cap(y[fit_idx], TRAIN_SCORE_CAP, seed + 1)]
        train_pr = ranking_metrics(y[sub], model_scores(model, X[sub]))["pr_auc"]
    t0 = time.time()
    scores = {name: model_scores(model, Xe) for name, Xe in eval_sets.items()}
    return {"fit_s": fit_s, "predict_s": time.time() - t0, "fit_rows": len(fit_idx),
            "train_pr_auc": train_pr, "fit_info": fit_info, "scores": scores}


def cross_validate(make, args: tuple, cap, X, y, folds, n_jobs: int) -> dict:
    """Fit on every fold's training rows, score its validation rows (fold i uses seed SEED + i)."""
    res = Parallel(n_jobs=min(n_jobs, len(folds)))(
        delayed(fit_and_score)(make, args, cap, X, y, tr, {"val": X[va]}, SEED + i)
        for i, (tr, va) in enumerate(folds))
    fold_rows = []
    for i, ((tr, va), r) in enumerate(zip(folds, res)):
        fold_rows.append({"fold": i + 1, **ranking_metrics(y[va], r["scores"]["val"]),
                          "train_pr_auc": r["train_pr_auc"], "fit_rows": r["fit_rows"], "fit_s": r["fit_s"],
                          **r["fit_info"]})
    pr = np.array([f["pr_auc"] for f in fold_rows])
    return {"folds": fold_rows, "cv_pr_auc_mean": float(pr.mean()), "cv_pr_auc_std": float(pr.std(ddof=1)),
            "oof": np.concatenate([r["scores"]["val"] for r in res])}
