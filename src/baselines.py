"""Step 6: baseline comparison of the 11 algorithms (natural class ratio, no imbalance handling).

Protocol per model and dataset (AGENTS.md §4):
1. Inner CV on the TRAIN period only: TimeSeriesSplit (5 folds, fewer if a validation
   fold had < 30 frauds). Every grid config is scored on every fold (PR-AUC, ROC-AUC,
   plus PR-AUC on the rows it was trained on, for the overfitting check).
2. Best config = highest mean CV PR-AUC.
3. Decision threshold = the one maximising F1 on the pooled out-of-fold (validation)
   scores of the best config. The test set is not used for any choice.
4. Refit the best config on the whole train period, score the locked test set once.

Outputs:
    results/baselines/<ds>/models/<model>.json    per-model details (all configs, folds, test)
    results/baselines/<ds>/folds.csv              fraud count / ratio of every fold
    results/baselines/<ds>/summary.csv, summary.md, *.png   (written by --report)
    data/predictions/<ds>/<model>.npz             OOF + test scores (git-ignored; case studies, stacking)

Usage:
    python src/baselines.py --dataset ulb|sparkov|paysim [--models lr,nb,...] [--force]
    python src/baselines.py --dataset ulb --report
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (PRED, PROC, RESULTS, SEED, Dataset, best_f1_threshold, load_dataset,  # noqa: E402
                    ranking_metrics, threshold_metrics, time_folds)
from models import MODELS  # noqa: E402
from runner import FOLD_JOBS, TRAIN_SCORE_CAP, cross_validate, fit_and_score, log  # noqa: E402

SELF_SCORE_MODELS = {"knn"}  # train PR-AUC is trivially 1 (each row is its own nearest neighbour)


def build_baseline(key: str, params: dict):
    return MODELS[key].build(**params)


def protocol(ds: Dataset, key: str, folds) -> dict:
    """What a result depends on; a saved result is reused only if this matches."""
    spec = MODELS[key]
    h = hashlib.sha1()
    for a in (ds.X_train, ds.y_train, ds.X_test, ds.y_test):
        h.update(np.ascontiguousarray(a).tobytes())
    fixed = {f"{k}": repr(v) for k, v in spec.build(**spec.grid[0]).get_params().items()}
    p = {"grid": spec.grid, "max_train": spec.max_train.get(ds.name), "n_train": len(ds.y_train),
         "n_test": len(ds.y_test), "features": ds.features, "data_sha1": h.hexdigest(),
         "estimator_params": fixed, "seed": SEED, "train_score_cap": TRAIN_SCORE_CAP,
         "threshold_rule": "max_f1_pooled_oof",
         "folds": [[int(tr[-1]) + 1, int(va[0]), int(va[-1]) + 1] for tr, va in folds]}
    return json.loads(json.dumps(p))


def run_model(ds: Dataset, key: str, folds, out_dir: Path, pred_dir: Path | None = None) -> dict:
    """pred_dir: where the OOF/test score npz goes (default data/predictions/<ds>/)."""
    spec = MODELS[key]
    cap = spec.max_train.get(ds.name)
    X, y = ds.X_train, ds.y_train
    n_jobs = min(FOLD_JOBS, len(folds)) if spec.parallel_folds else 1
    configs = []
    for params in spec.grid:
        t0 = time.time()
        cv = cross_validate(build_baseline, (key, params), cap, X, y, folds, n_jobs)
        pr = np.array([f["pr_auc"] for f in cv["folds"]])
        configs.append({"params": params, **cv})
        log(f"  {key} {params}: CV PR-AUC {pr.mean():.4f} ± {pr.std(ddof=1):.4f} "
            f"folds {np.round(pr, 3).tolist()} ({time.time() - t0:.0f}s)")

    best = max(configs, key=lambda c: c["cv_pr_auc_mean"])
    oof_idx = np.concatenate([va for _, va in folds])
    oof_fold = np.concatenate([np.full(len(va), i + 1) for i, (_, va) in enumerate(folds)])
    oof_y, oof = y[oof_idx], best["oof"]
    thr = best_f1_threshold(oof_y, oof)

    log(f"  {key}: refit {best['params']} on full train, score test")
    r = fit_and_score(build_baseline, (key, best["params"]), cap, X, y, np.arange(len(y)), {"test": ds.X_test},
                      SEED + 100)
    test = r["scores"]["test"]

    pred_dir = PRED / ds.name if pred_dir is None else pred_dir
    pred_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(pred_dir / f"{key}.npz", oof_idx=oof_idx, oof_fold=oof_fold, oof_score=oof,
                        test_score=test)
    result = {
        "model": key, "label": spec.label, "kind": spec.kind, "dataset": ds.name,
        "protocol": protocol(ds, key, folds),
        "max_train": cap, "best_params": best["params"],
        "cv_pr_auc_mean": best["cv_pr_auc_mean"], "cv_pr_auc_std": best["cv_pr_auc_std"],
        "configs": [{k: v for k, v in c.items() if k != "oof"} for c in configs],
        "oof": {**ranking_metrics(oof_y, oof), **threshold_metrics(oof_y, oof, thr)},
        "refit": {"fit_rows": r["fit_rows"], "fit_s": r["fit_s"], "predict_s": r["predict_s"],
                  "train_pr_auc": r["train_pr_auc"], **r["fit_info"]},
        "test": {**ranking_metrics(ds.y_test, test), **threshold_metrics(ds.y_test, test, thr)},
    }
    (out_dir / "models").mkdir(parents=True, exist_ok=True)
    (out_dir / "models" / f"{key}.json").write_text(json.dumps(result, indent=2))
    t = result["test"]
    log(f"  {key}: TEST PR-AUC {t['pr_auc']:.4f} ROC-AUC {t['roc_auc']:.4f} "
        f"P {t['precision']:.3f} R {t['recall']:.3f} F1 {t['f1']:.3f}")
    return result


# --------------------------------------------------------------------------- report
def _fmt(x, nd=3):
    return f"{x:.{nd}f}"


def df_md(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(str(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)


def report(ds_name: str) -> None:
    import matplotlib.pyplot as plt
    from sklearn.metrics import precision_recall_curve

    import plot_style as ps

    out = RESULTS / "baselines" / ds_name
    res = [json.loads(p.read_text()) for p in sorted((out / "models").glob("*.json"))]
    res = [r for r in res if r["model"] in MODELS]
    order = [k for k in MODELS if any(r["model"] == k for r in res)]
    res = sorted(res, key=lambda r: order.index(r["model"]))
    folds = pd.read_csv(out / "folds.csv")

    rows = []
    for r in res:
        best = next(c for c in r["configs"] if c["params"] == r["best_params"])
        t = r["test"]
        rows.append({
            "model": r["label"], "kind": r["kind"],
            "best_params": ", ".join(f"{k}={v}" for k, v in r["best_params"].items()),
            "train_rows_cap": r["max_train"] or "all",
            "cv_pr_auc": f"{r['cv_pr_auc_mean']:.3f} ± {r['cv_pr_auc_std']:.3f}",
            "cv_per_fold": " / ".join(_fmt(f["pr_auc"]) for f in best["folds"]),
            "oof_p/r/f1": f"{r['oof']['precision']:.3f}/{r['oof']['recall']:.3f}/{r['oof']['f1']:.3f}",
            "train_pr_auc": _fmt(r["refit"]["train_pr_auc"]) + ("*" if r["model"] in SELF_SCORE_MODELS else ""),
            "test_pr_auc": _fmt(t["pr_auc"]), "test_roc_auc": _fmt(t["roc_auc"]),
            "threshold": f"{t['threshold']:.4g}",
            "precision": _fmt(t["precision"]), "recall": _fmt(t["recall"]), "f1": _fmt(t["f1"]),
            "mcc": _fmt(t["mcc"]), "accuracy": f"{t['accuracy']:.4f}",
            "tp/fp/fn/tn": f"{t['tp']}/{t['fp']}/{t['fn']}/{t['tn']}",
            "refit_s": f"{r['refit']['fit_s']:.0f}",
        })
    summary = pd.DataFrame(rows)
    summary.to_csv(out / "summary.csv", index=False)

    test_prev = res[0]["test"]["prevalence"]
    folds_md = folds.assign(train_fraud_pct=folds.train_fraud_pct.round(3), val_fraud_pct=folds.val_fraud_pct.round(3))
    grid_rows = [{"model": r["label"], "params": ", ".join(f"{k}={v}" for k, v in c["params"].items()),
                  "cv_pr_auc": f"{c['cv_pr_auc_mean']:.3f} ± {c['cv_pr_auc_std']:.3f}",
                  "chosen": "✓" if c["params"] == r["best_params"] else ""}
                 for r in res for c in r["configs"]]
    md = [f"# Baselines: {ds_name}", "",
          "Natural class ratio (no imbalance handling). CV = TimeSeriesSplit on the train period; "
          "best config by mean CV PR-AUC; threshold = max-F1 on out-of-fold scores; "
          "refit on the full train period; test scored once.", "",
          f"Test prevalence (no-skill PR-AUC) = {test_prev:.4f}. "
          "Validation-fold prevalences are in the folds table.", "",
          "## Folds", "", df_md(folds_md), "",
          "## Results (test metrics at the OOF threshold)", "", df_md(summary), "",
          "\\* KNN (distance-weighted) scores its own training rows with distance 0, so its train "
          "PR-AUC is 1 by construction and is not evidence of overfitting. "
          "No-skill PR-AUC of each CV fold = its `val_fraud_pct` / 100 (folds table).", "",
          "## All grid configs", "", df_md(pd.DataFrame(grid_rows)), ""]
    (out / "summary.md").write_text("\n".join(md), encoding="utf-8")

    # ---- figure 1: train vs CV vs test PR-AUC (overfitting view)
    ps.apply()
    srt = sorted(res, key=lambda r: r["test"]["pr_auc"])
    yy = np.arange(len(srt))
    fig, ax = plt.subplots(figsize=(6.2, 0.32 * len(srt) + 1.0))
    ax.scatter([r["refit"]["train_pr_auc"] for r in srt], yy + 0.2, s=28, color=ps.SERIES[0], label="Train (refit)", zorder=3)
    ax.errorbar([r["cv_pr_auc_mean"] for r in srt], yy, xerr=[r["cv_pr_auc_std"] for r in srt], fmt="o", ms=5,
                color=ps.SERIES[2], elinewidth=1.2, capsize=0, label="CV mean ± std", zorder=3)
    ax.scatter([r["test"]["pr_auc"] for r in srt], yy - 0.2, s=28, color=ps.SERIES[3], marker="D", label="Test", zorder=3)
    ax.axvline(test_prev, color=ps.INK_2, lw=1, ls="--")
    ax.text(test_prev + 0.01, len(srt) - 0.4, "no-skill (test prevalence)", color=ps.INK_2, fontsize=7.5, va="top")
    ax.set_yticks(yy, [r["label"] + ("*" if r["model"] in SELF_SCORE_MODELS else "") for r in srt])
    if any(r["model"] in SELF_SCORE_MODELS for r in srt):
        ax.text(0, -0.13, "* train PR-AUC = 1 by construction (each row is its own nearest neighbour)",
                transform=ax.transAxes, fontsize=7, color=ps.INK_2)
    ax.set_xlim(0, 1.02)
    ax.set_xlabel("PR-AUC (average precision)")
    ax.set_title(f"{ds_name.upper()}: PR-AUC on train, CV and test")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right", fontsize=7.5)
    ps.save(fig, out / "pr_auc_train_cv_test.png")

    # ---- figure 2: test PR curves of the 5 best models by CV
    top = sorted(res, key=lambda r: -r["cv_pr_auc_mean"])[:5]
    y_test = pd.read_parquet(PROC / f"{ds_name}_test.parquet", columns=["y"])["y"].to_numpy()
    fig, ax = plt.subplots(figsize=(4.6, 3.6))
    for i, r in enumerate(top):
        s = np.load(PRED / ds_name / f"{r['model']}.npz")["test_score"]
        p, rc, _ = precision_recall_curve(y_test, s)
        ax.plot(rc, p, color=ps.SERIES[i], lw=1.6, label=f"{r['label']} ({r['test']['pr_auc']:.3f})")
    ax.axhline(test_prev, color=ps.INK_2, lw=1, ls="--", label=f"No skill ({test_prev:.4f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.set_title(f"{ds_name.upper()}: test PR curves (top 5 by CV)")
    ax.legend(fontsize=7, loc="lower left")
    ps.save(fig, out / "pr_curves_test.png")
    log(f"report written to {out}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["ulb", "sparkov", "paysim"])
    ap.add_argument("--models", default=",".join(MODELS), help="comma-separated keys: " + ",".join(MODELS))
    ap.add_argument("--force", action="store_true", help="re-run models whose result json already exists")
    ap.add_argument("--report", action="store_true", help="only build summary tables and figures")
    args = ap.parse_args()
    out = RESULTS / "baselines" / args.dataset
    if args.report:
        report(args.dataset)
        return

    keys = [k.strip() for k in args.models.split(",") if k.strip()]
    unknown = [k for k in keys if k not in MODELS]
    if unknown:
        raise SystemExit(f"unknown models: {unknown}")
    ds = load_dataset(args.dataset)
    folds, fold_table = time_folds(ds.y_train)
    out.mkdir(parents=True, exist_ok=True)
    fold_table.to_csv(out / "folds.csv", index=False)
    log(f"{args.dataset}: train {ds.X_train.shape}, test {ds.X_test.shape}, {len(folds)} folds, "
        f"val frauds {fold_table.val_frauds.tolist()}")
    for k in keys:
        path = out / "models" / f"{k}.json"
        if path.exists() and not args.force:
            saved = json.loads(path.read_text()).get("protocol")
            if saved is None:
                log(f"skip {k} (done, saved before protocol tracking; --force to redo)")
                continue
            if saved == protocol(ds, k, folds):
                log(f"skip {k} (done with the same protocol; --force to redo)")
                continue
            log(f"re-run {k}: saved result used a different grid / folds / data")
        log(f"== {k} ({MODELS[k].label})")
        t0 = time.time()
        run_model(ds, k, folds, out)
        log(f"== {k} done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
