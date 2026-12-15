"""Step 7d: learning curves on a FIXED validation period.

Validation = the last TimeSeriesSplit fold's validation rows (always after all training rows);
training pool = every train-period row before it. Models LR, RF, XGBoost, MLP at their step-6
best params. Training sets of 5, 10, 25, 50, 100% of the pool, two ways:
    random  stratified random subsample of the whole pool (3 seeds below 100%): isolates the
            effect of data SIZE at a constant fraud ratio
    recent  the most recent rows just before validation: same size, but newest data only; if it
            beats `random` at equal size, recency (temporal drift) matters
Train PR-AUC (on the rows fitted) vs validation PR-AUC shows over/under-fitting per size.
The test set is not used.

Usage:
    python src/learning_curves.py --dataset ulb|sparkov|paysim [--models lr,rf,xgb,mlp] [--force]
    python src/learning_curves.py --dataset ulb --report
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).resolve().parent))
from baselines import build_baseline  # noqa: E402
from common import RESULTS, SEED, load_dataset, ranking_metrics, stratified_cap, time_folds  # noqa: E402
from models import MODELS  # noqa: E402
from runner import FOLD_JOBS, fit_and_score, log  # noqa: E402

KEYS = ["lr", "rf", "xgb", "mlp"]
FRACS = [0.05, 0.10, 0.25, 0.50, 1.00]
N_SEEDS = 3
MIN_TRAIN_FRAUDS = 5


def tasks(y, pool):
    out = []
    for frac in FRACS:
        n = int(round(frac * len(pool)))
        for s in range(N_SEEDS if frac < 1 else 1):
            out.append(("random", frac, s, pool[stratified_cap(y[pool], n, SEED + 1000 + s)]))
        if frac < 1:
            out.append(("recent", frac, 0, pool[-n:]))
    return out


def one(key, params, X, y, strategy, frac, seed, idx, va):
    if y[idx].sum() < MIN_TRAIN_FRAUDS:
        return {"strategy": strategy, "frac": frac, "seed": seed, "fit_rows": len(idx),
                "train_frauds": int(y[idx].sum()), "skipped": True}
    r = fit_and_score(build_baseline, (key, params), None, X, y, idx, {"val": X[va]}, SEED + seed)
    return {"strategy": strategy, "frac": frac, "seed": seed, "fit_rows": r["fit_rows"],
            "train_frauds": int(y[idx].sum()), "train_pr_auc": r["train_pr_auc"],
            **{f"val_{k}": v for k, v in ranking_metrics(y[va], r["scores"]["val"]).items()},
            "fit_s": r["fit_s"], **r["fit_info"], "skipped": False}


def run(ds_name, keys, force) -> None:
    out = RESULTS / "learning_curves" / ds_name
    (out / "models").mkdir(parents=True, exist_ok=True)
    ds = load_dataset(ds_name)
    folds, _ = time_folds(ds.y_train)
    pool, va = folds[-1]
    log(f"{ds_name}: pool {len(pool):,} rows ({int(ds.y_train[pool].sum())} frauds), validation {len(va):,} rows "
        f"({int(ds.y_train[va].sum())} frauds)")
    for key in keys:
        path = out / "models" / f"{key}.json"
        if path.exists() and not force:
            log(f"skip {key} (exists; --force to redo)")
            continue
        params = json.loads((RESULTS / "baselines" / ds_name / "models" / f"{key}.json").read_text())["best_params"]
        t0 = time.time()
        rows = Parallel(n_jobs=FOLD_JOBS if MODELS[key].parallel_folds else 1)(
            delayed(one)(key, params, ds.X_train, ds.y_train, st, fr, s, idx, va) for st, fr, s, idx in tasks(ds.y_train, pool))
        res = {"model": key, "params": params, "pool_rows": int(len(pool)), "val_rows": int(len(va)),
               "val_frauds": int(ds.y_train[va].sum()), "val_prevalence": float(ds.y_train[va].mean()), "runs": rows}
        path.write_text(json.dumps(res, indent=2))
        log(f"{key}: done in {time.time() - t0:.0f}s")


def report(ds_name) -> None:
    import matplotlib.pyplot as plt

    import plot_style as ps
    out = RESULTS / "learning_curves" / ds_name
    recs = []
    for key in KEYS:
        p = out / "models" / f"{key}.json"
        if not p.exists():
            continue
        r = json.loads(p.read_text())
        for run_ in r["runs"]:
            if not run_["skipped"]:
                recs.append({"model": MODELS[key].label, "key": key, "val_prevalence": r["val_prevalence"], **run_})
    df = pd.DataFrame(recs)
    # 100% of the pool is the same training set for both strategies: show it on both curves
    full = df[(df.strategy == "random") & (df.frac == 1.0)].assign(strategy="recent")
    df = pd.concat([df, full], ignore_index=True)
    agg = (df.groupby(["model", "strategy", "frac"], sort=False)
             .agg(fit_rows=("fit_rows", "mean"), train_frauds=("train_frauds", "mean"),
                  train_pr_auc=("train_pr_auc", "mean"), val_pr_auc=("val_pr_auc", "mean"),
                  val_min=("val_pr_auc", "min"), val_max=("val_pr_auc", "max"), n=("seed", "size")).reset_index())
    agg.round(4).to_csv(out / "learning_curves.csv", index=False)
    tbl = agg.pivot_table(index=["model", "frac"], columns="strategy", values="val_pr_auc", sort=False).round(3)
    tr = agg[agg.strategy == "random"].set_index(["model", "frac"])["train_pr_auc"].round(3)
    tbl["train (random)"] = tr
    fr = agg.pivot_table(index=["model", "frac"], columns="strategy", values="train_frauds", sort=False).round(0)
    tbl["train frauds random / recent"] = [f"{a:.0f} / {b:.0f}" if b == b else f"{a:.0f} / skipped (<{MIN_TRAIN_FRAUDS})"
                                           for a, b in zip(fr["random"], fr["recent"])]
    tbl = tbl.reset_index()
    cols = list(tbl.columns)
    md = [f"# Learning curves: {ds_name}", "",
          f"Fixed validation = last TimeSeriesSplit fold ({100 * df.val_prevalence.iloc[0]:.2f}% fraud). "
          f"`random` = stratified subsample of the whole pool (mean of {N_SEEDS} seeds below 100%), `recent` = the "
          "newest rows before validation (its fraud count is NOT controlled; see last column). Values = validation "
          "PR-AUC; `train (random)` = PR-AUC on the rows fitted. Hyperparameters are the step-6 best, chosen with a CV "
          "that includes this validation period, so the absolute values are slightly optimistic; the shape of the "
          "curves is the point.", "",
          "| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    md += ["| " + " | ".join(str(v) for v in r) + " |" for r in tbl.itertuples(index=False)]
    (out / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    ps.apply()
    keys = [k for k in KEYS if k in set(df.key)]
    fig, axes = plt.subplots(1, len(keys), figsize=(2.6 * len(keys), 2.9), sharey=True)
    for ax, key in zip(np.atleast_1d(axes), keys):
        a = agg[agg.model == MODELS[key].label]
        rnd, rec = a[a.strategy == "random"], a[a.strategy == "recent"]
        ax.fill_between(rnd.fit_rows, rnd.val_min, rnd.val_max, color=ps.SERIES[0], alpha=0.15, lw=0)
        ax.plot(rnd.fit_rows, rnd.val_pr_auc, "-o", ms=4, lw=2, color=ps.SERIES[0], label="Validation, random rows")
        ax.plot(rec.fit_rows, rec.val_pr_auc, "-s", ms=4, lw=2, color=ps.SERIES[1], label="Validation, most recent rows")
        ax.plot(rnd.fit_rows, rnd.train_pr_auc, "--", lw=1.5, color=ps.SERIES[2], label="Train (rows fitted, random)")
        ax.set_xscale("log")
        ax.set_title(MODELS[key].label)
        ax.set_xlabel("Training rows")
    np.atleast_1d(axes)[0].set_ylabel("PR-AUC")
    handles, labels = np.atleast_1d(axes)[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=7.5, frameon=False, bbox_to_anchor=(0.5, -0.14))
    fig.suptitle(f"{ds_name.upper()}: learning curves (fixed last-fold validation period)", y=1.04)
    ps.save(fig, out / "learning_curves.png")
    log(f"report written to {out}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["ulb", "sparkov", "paysim"])
    ap.add_argument("--models", default=",".join(KEYS))
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    if a.report:
        report(a.dataset)
    else:
        run(a.dataset, [k for k in a.models.split(",") if k], a.force)


if __name__ == "__main__":
    main()
