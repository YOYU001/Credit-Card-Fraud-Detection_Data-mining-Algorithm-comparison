"""Step 7a: class-imbalance handling compared with the natural-ratio baseline.

Models: LR, RF, XGBoost, MLP, each with its step-6 best hyperparameters held FIXED, so the
only change is the imbalance method (the effect is not confounded with re-tuning).

Methods (training side only; validation and test keep their natural ratio):
    none    step-6 baseline result (read from results/baselines, not re-run)
    weight  balanced sample weights (fraud weight = n / (2 * n_fraud)); for LR/RF this equals
            class_weight="balanced"; for XGBoost it matches scale_pos_weight = n_legit / n_fraud
            only up to a global weight scale (which interacts with min_child_weight / reg_lambda)
    under   RandomUnderSampler, legit rows reduced until fraud : legit = 1 : 10
    smote   SMOTE (k = 5), synthetic frauds added until fraud : legit = 1 : 10
    adasyn  ADASYN (k = 5), same target ratio, more synthetics near hard (mixed) regions
Samplers sit in an imblearn Pipeline after a StandardScaler (SMOTE/ADASYN distances need
scaled features), so they are fit on the training fold only. On Sparkov the 14 one-hot
`category` columns are interpolated like numeric ones (a synthetic row between two different
categories gets fractional values); noted in the report.

Protocol = step 6: TimeSeriesSplit CV, OOF max-F1 threshold, refit on the full train
period, test scored once.

Usage:
    python src/imbalance.py --dataset ulb|sparkov|paysim [--models lr,rf,xgb,mlp] [--methods weight,under,smote,adasyn] [--force]
    python src/imbalance.py --dataset ulb --report
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from imblearn.over_sampling import ADASYN, SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.under_sampling import RandomUnderSampler
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (PRED, PROC, RESULTS, SEED, best_f1_threshold, load_dataset, ranking_metrics,  # noqa: E402
                    threshold_metrics, time_folds)
from models import MODELS  # noqa: E402
from runner import FOLD_JOBS, cross_validate, fit_and_score, log  # noqa: E402

KEYS = ["lr", "rf", "xgb", "mlp"]
METHODS = ["weight", "under", "smote", "adasyn"]
LABELS = {"none": "None (natural ratio)", "weight": "Class weight", "under": "Undersampling",
          "smote": "SMOTE", "adasyn": "ADASYN"}
RATIO = 0.1  # fraud : legit after resampling


class BalancedWeight(ClassifierMixin, BaseEstimator):
    """Fit a clone of `estimator` with balanced sample weights (passed to the last step of a Pipeline)."""

    def __init__(self, estimator):
        self.estimator = estimator

    def fit(self, X, y):
        w = compute_sample_weight("balanced", y)
        self.estimator_ = clone(self.estimator)
        if isinstance(self.estimator_, Pipeline):
            self.estimator_.fit(X, y, **{f"{self.estimator_.steps[-1][0]}__sample_weight": w})
        else:
            self.estimator_.fit(X, y, sample_weight=w)
        final = self.estimator_.steps[-1][1] if isinstance(self.estimator_, Pipeline) else self.estimator_
        self.n_iter_ = getattr(final, "n_iter_", None)
        self.classes_ = final.classes_
        return self

    def predict_proba(self, X):
        return self.estimator_.predict_proba(X)

    def predict(self, X):
        return self.estimator_.predict(X)


def sampler(method: str):
    return {"under": RandomUnderSampler(sampling_strategy=RATIO, random_state=SEED),
            "smote": SMOTE(sampling_strategy=RATIO, k_neighbors=5, random_state=SEED),
            "adasyn": ADASYN(sampling_strategy=RATIO, n_neighbors=5, random_state=SEED)}[method]


def make_imb(key: str, method: str, params: dict):
    base = MODELS[key].build(**params)
    if method == "weight":
        return BalancedWeight(base)
    est = base.steps[-1][1] if isinstance(base, Pipeline) else base
    return ImbPipeline([("scale", StandardScaler()), ("sampler", sampler(method)), ("model", est)])


def baseline_json(ds_name: str, key: str) -> dict:
    return json.loads((RESULTS / "baselines" / ds_name / "models" / f"{key}.json").read_text())


def protocol(ds, key, method, params, folds, data_sha1) -> dict:
    est = make_imb(key, method, params)
    p = {"model": key, "method": method, "params": params, "ratio": RATIO, "seed": SEED,
         "estimator": repr(est), "features": ds.features, "data_sha1": data_sha1,
         "threshold_rule": "max_f1_pooled_oof",
         "folds": [[int(tr[-1]) + 1, int(va[0]), int(va[-1]) + 1] for tr, va in folds]}
    return json.loads(json.dumps(p))


def run_one(ds, key, method, folds, out_dir: Path, data_sha1: str) -> dict:
    params = baseline_json(ds.name, key)["best_params"]
    cap = MODELS[key].max_train.get(ds.name)
    n_jobs = FOLD_JOBS if MODELS[key].parallel_folds else 1
    X, y = ds.X_train, ds.y_train
    cv = cross_validate(make_imb, (key, method, params), cap, X, y, folds, n_jobs)
    oof_idx = np.concatenate([va for _, va in folds])
    oof_y = y[oof_idx]
    thr = best_f1_threshold(oof_y, cv["oof"])
    r = fit_and_score(make_imb, (key, method, params), cap, X, y, np.arange(len(y)), {"test": ds.X_test},
                      SEED + 100)
    test = r["scores"]["test"]
    (PRED / ds.name / "imbalance").mkdir(parents=True, exist_ok=True)
    np.savez_compressed(PRED / ds.name / "imbalance" / f"{key}__{method}.npz", oof_idx=oof_idx,
                        oof_score=cv["oof"], test_score=test)
    result = {"model": key, "label": MODELS[key].label, "method": method, "dataset": ds.name,
              "protocol": protocol(ds, key, method, params, folds, data_sha1), "params": params,
              "cv_pr_auc_mean": cv["cv_pr_auc_mean"], "cv_pr_auc_std": cv["cv_pr_auc_std"], "folds": cv["folds"],
              "oof": {**ranking_metrics(oof_y, cv["oof"]), **threshold_metrics(oof_y, cv["oof"], thr)},
              "refit": {"fit_rows": r["fit_rows"], "fit_s": r["fit_s"], "train_pr_auc": r["train_pr_auc"],
                        **r["fit_info"]},
              "test": {**ranking_metrics(ds.y_test, test), **threshold_metrics(ds.y_test, test, thr)}}
    (out_dir / "models").mkdir(parents=True, exist_ok=True)
    (out_dir / "models" / f"{key}__{method}.json").write_text(json.dumps(result, indent=2))
    t = result["test"]
    log(f"  {key}/{method}: CV {cv['cv_pr_auc_mean']:.4f} ± {cv['cv_pr_auc_std']:.4f} | TEST PR-AUC "
        f"{t['pr_auc']:.4f} P {t['precision']:.3f} R {t['recall']:.3f} F1 {t['f1']:.3f} (refit {r['fit_s']:.0f}s)")
    return result


# --------------------------------------------------------------------------- report
def _row(ds_name, key, method, r, base_test, base_cv):
    t = r["test"]
    return {"model": MODELS[key].label, "method": LABELS[method],
            "cv_pr_auc": f"{r['cv_pr_auc_mean']:.3f} ± {r['cv_pr_auc_std']:.3f}",
            "cv_per_fold": " / ".join(f"{f['pr_auc']:.3f}" for f in r["folds"]),
            "train_pr_auc": f"{r['refit']['train_pr_auc']:.3f}",
            "test_pr_auc": f"{t['pr_auc']:.3f}", "d_test_vs_none": f"{t['pr_auc'] - base_test:+.3f}",
            "d_cv_vs_none": f"{r['cv_pr_auc_mean'] - base_cv:+.3f}",
            "precision": f"{t['precision']:.3f}", "recall": f"{t['recall']:.3f}", "f1": f"{t['f1']:.3f}",
            "mcc": f"{t['mcc']:.3f}", "tp/fp/fn/tn": f"{t['tp']}/{t['fp']}/{t['fn']}/{t['tn']}",
            "refit_s": f"{r['refit']['fit_s']:.0f}"}


def report(ds_name: str) -> None:
    import matplotlib.pyplot as plt

    import plot_style as ps

    out = RESULTS / "imbalance" / ds_name
    rows, plot = [], []
    for key in KEYS:
        b = baseline_json(ds_name, key)
        base = {"cv_pr_auc_mean": b["cv_pr_auc_mean"], "cv_pr_auc_std": b["cv_pr_auc_std"],
                "folds": next(c for c in b["configs"] if c["params"] == b["best_params"])["folds"],
                "refit": b["refit"], "test": b["test"]}
        for method in ["none"] + METHODS:
            r = base if method == "none" else None
            if r is None:
                p = out / "models" / f"{key}__{method}.json"
                if not p.exists():
                    continue
                r = json.loads(p.read_text())
            rows.append(_row(ds_name, key, method, r, b["test"]["pr_auc"], b["cv_pr_auc_mean"]))
            plot.append((key, method, r["cv_pr_auc_mean"], r["cv_pr_auc_std"], r["test"]["pr_auc"]))
    df = pd.DataFrame(rows)
    df.to_csv(out / "summary.csv", index=False)
    cols = list(df.columns)
    md = [f"# Imbalance handling: {ds_name}", "",
          "Hyperparameters fixed at the step-6 best values; only the training-side imbalance method changes. "
          f"Resamplers target fraud : legit = 1 : {round(1 / RATIO)} on the training fold only. "
          "'None' rows are the step-6 baseline results. Test metrics at the max-F1 threshold chosen on "
          "pooled out-of-fold scores. d_* = difference to 'None' for the same model. Methods are compared on CV "
          "(5 periods); test differences of a few hundredths are within the noise of the test set (ULB has only "
          "97 test frauds), and test was not used to pick a method.", "",
          "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    md += ["| " + " | ".join(str(v) for v in row) + " |" for row in df.itertuples(index=False)]
    (out / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    ps.apply()
    methods = ["none"] + METHODS
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.4), sharey=True)
    for ax, (title, idx) in zip(axes, [("CV mean ± std", 2), ("Test", 4)]):
        for mi, m in enumerate(methods):
            pts = [(KEYS.index(k), v[idx], v[3]) for v in plot for k in [v[0]] if v[1] == m]
            if not pts:
                continue
            yy = np.array([p[0] for p in pts]) + (mi - 2) * 0.14
            xs = [p[1] for p in pts]
            if idx == 2:
                ax.errorbar(xs, yy, xerr=[p[2] for p in pts], fmt="o", ms=4.5, color=ps.SERIES[mi], elinewidth=1,
                            capsize=0, label=LABELS[m])
            else:
                ax.scatter(xs, yy, s=22, color=ps.SERIES[mi], label=LABELS[m], zorder=3)
        ax.set_title(title)
        ax.set_xlabel("PR-AUC")
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(range(len(KEYS)), [MODELS[k].label for k in KEYS])
    axes[0].invert_yaxis()
    axes[1].legend(fontsize=7, loc="lower left")
    fig.suptitle(f"{ds_name.upper()}: imbalance handling (fixed step-6 hyperparameters)", y=1.04)
    ps.save(fig, out / "imbalance_pr_auc.png")
    log(f"report written to {out}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["ulb", "sparkov", "paysim"])
    ap.add_argument("--models", default=",".join(KEYS))
    ap.add_argument("--methods", default=",".join(METHODS))
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--report", action="store_true")
    args = ap.parse_args()
    out = RESULTS / "imbalance" / args.dataset
    out.mkdir(parents=True, exist_ok=True)
    if args.report:
        report(args.dataset)
        return
    keys = [k for k in args.models.split(",") if k]
    methods = [m for m in args.methods.split(",") if m]
    if set(keys) - set(KEYS) or set(methods) - set(METHODS):
        raise SystemExit(f"models must be in {KEYS}, methods in {METHODS}")
    ds = load_dataset(args.dataset)
    folds, _ = time_folds(ds.y_train)
    h = hashlib.sha1()
    for a in (ds.X_train, ds.y_train, ds.X_test, ds.y_test):
        h.update(np.ascontiguousarray(a).tobytes())
    data_sha1 = h.hexdigest()
    log(f"{args.dataset}: train {ds.X_train.shape}, {len(folds)} folds")
    for key in keys:
        for method in methods:
            path = out / "models" / f"{key}__{method}.json"
            params = baseline_json(ds.name, key)["best_params"]
            if path.exists() and not args.force and \
                    json.loads(path.read_text()).get("protocol") == protocol(ds, key, method, params, folds, data_sha1):
                log(f"skip {key}/{method} (done with the same protocol)")
                continue
            t0 = time.time()
            log(f"== {key}/{method}")
            run_one(ds, key, method, folds, out, data_sha1)
            log(f"== {key}/{method} done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
