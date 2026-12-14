"""Step 8b: feature-group ablation on Sparkov: remove the 8 per-card history features.

Question: are the high Sparkov scores due to the per-card history features (built from
strictly earlier transactions of the same card), or is the simulated fraud pattern already
easy from amount / hour / category / demographics alone? SHAP (step 8a) only shows what the
fitted model uses; re-training without the group measures what the group is worth.

Protocol: identical to step 6 (`baselines.run_model`): same TimeSeriesSplit folds, grid,
caps, seeds, natural class ratio, max-F1 OOF threshold, refit on the full train period,
one score of the locked test set. Only the feature list changes.

Outputs:
    results/ablation/sparkov/no_history/models/<model>.json
    results/ablation/sparkov/summary.md, summary.csv, ablation.png
    data/predictions/sparkov/ablation_no_history/<model>.npz   (git-ignored)

Usage:
    python src/ablation.py [--models xgb,rf,mlp,lr] [--force] [--report]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plot_style as ps  # noqa: E402
from baselines import protocol, run_model  # noqa: E402
from common import PRED, RESULTS, Dataset, load_dataset, time_folds  # noqa: E402
from models import MODELS  # noqa: E402
from runner import log  # noqa: E402

HISTORY = ["is_first_txn", "log_secs_since_prev", "n_txn_1h", "n_txn_24h", "n_txn_7d",
           "amt_sum_24h", "card_mean_amt_past", "amt_to_card_mean"]
KEYS = ["xgb", "rf", "mlp", "lr"]
VARIANT = "no_history"
OUT = RESULTS / "ablation" / "sparkov"


def drop_features(ds: Dataset, drop: list[str]) -> Dataset:
    missing = [f for f in drop if f not in ds.features]
    if missing:
        raise ValueError(f"features not found: {missing}")
    keep = [i for i, f in enumerate(ds.features) if f not in drop]
    return Dataset(ds.name, ds.X_train[:, keep], ds.y_train, ds.X_test[:, keep], ds.y_test,
                   [ds.features[i] for i in keep])


def run(keys: list[str], force: bool) -> None:
    full = load_dataset("sparkov")
    ds = drop_features(full, HISTORY)
    del full
    folds, _ = time_folds(ds.y_train)
    out = OUT / VARIANT
    log(f"sparkov without history: {len(ds.features)} features, {len(folds)} folds")
    for k in keys:
        path = out / "models" / f"{k}.json"
        if path.exists() and not force and json.loads(path.read_text()).get("protocol") == protocol(ds, k, folds):
            log(f"skip {k} (done with the same protocol; --force to redo)")
            continue
        log(f"== {k} ({MODELS[k].label}) without history features")
        t0 = time.time()
        run_model(ds, k, folds, out, pred_dir=PRED / "sparkov" / f"ablation_{VARIANT}")
        log(f"== {k} done in {time.time() - t0:.0f}s")


def _best_folds(j: dict) -> list[float]:
    return [f["pr_auc"] for f in next(c for c in j["configs"] if c["params"] == j["best_params"])["folds"]]


def report() -> None:
    rows = []
    for k in KEYS:
        p = OUT / VARIANT / "models" / f"{k}.json"
        if not p.exists():
            continue
        a = json.loads(p.read_text())
        b = json.loads((RESULTS / "baselines" / "sparkov" / "models" / f"{k}.json").read_text())
        fa, fb = np.array(_best_folds(a)), np.array(_best_folds(b))
        rows.append({
            "model": MODELS[k].label,
            "best params (all / no history)": f"{b['best_params']} / {a['best_params']}",
            "CV all": f"{b['cv_pr_auc_mean']:.3f} ± {b['cv_pr_auc_std']:.3f}",
            "CV no history": f"{a['cv_pr_auc_mean']:.3f} ± {a['cv_pr_auc_std']:.3f}",
            "CV drop": round(b["cv_pr_auc_mean"] - a["cv_pr_auc_mean"], 3),
            "folds worse": f"{int((fa < fb).sum())}/{len(fa)}",
            "test all": round(b["test"]["pr_auc"], 3), "test no history": round(a["test"]["pr_auc"], 3),
            "test drop": round(b["test"]["pr_auc"] - a["test"]["pr_auc"], 3),
            "test F1 all / no history": f"{b['test']['f1']:.3f} / {a['test']['f1']:.3f}",
            "test recall all / no history": f"{b['test']['recall']:.3f} / {a['test']['recall']:.3f}",
            "_k": k, "_cv": (b["cv_pr_auc_mean"], a["cv_pr_auc_mean"]), "_test": (b["test"]["pr_auc"], a["test"]["pr_auc"]),
            "_folds": (fb.tolist(), fa.tolist()),
        })
    if not rows:
        raise SystemExit("no ablation results yet")
    df = pd.DataFrame(rows)
    pub = df[[c for c in df.columns if not c.startswith("_")]]
    pub.to_csv(OUT / "summary.csv", index=False)
    cols = list(pub.columns)
    md = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    md += ["| " + " | ".join(str(v) for v in r) + " |" for r in pub.itertuples(index=False)]
    per_fold = ["| model | " + " | ".join(f"fold {i + 1}" for i in range(len(rows[0]["_folds"][0]))) + " |",
                "|---|" + "---|" * len(rows[0]["_folds"][0])]
    per_fold += [f"| {r['model']} | " + " | ".join(f"{x:.3f} → {y:.3f}" for x, y in zip(*r["_folds"])) + " |" for r in rows]
    text = ["# Sparkov ablation: per-card history features removed", "",
            f"Removed ({len(HISTORY)}): " + ", ".join(f"`{f}`" for f in HISTORY) + ". Same protocol as step 6 "
            "(TimeSeriesSplit CV, same grid / caps / seeds, natural ratio, max-F1 OOF threshold, refit, one test "
            "score). Drop = all features − no history (positive = the history features help).", "",
            "\n".join(md), "", "## Per-fold CV PR-AUC (all → no history)", "", "\n".join(per_fold), ""]
    (OUT / "summary.md").write_text("\n".join(text), encoding="utf-8")

    ps.apply()
    fig, ax = plt.subplots(figsize=(6.4, 2.6))
    for i, r in enumerate(rows):
        full_t, no_t = r["_test"]
        ax.plot([no_t, full_t], [i, i], color=ps.GRID, lw=2, zorder=1)
        ax.scatter([full_t], [i], color=ps.SERIES[0], s=36, zorder=3, label="All features" if i == 0 else None)
        ax.scatter([no_t], [i], color=ps.SERIES[1], s=36, zorder=3, label="No history features" if i == 0 else None)
        ax.annotate(f"{no_t - full_t:+.3f}", (max(full_t, no_t), i), xytext=(6, 0), textcoords="offset points",
                    va="center", fontsize=7, color=ps.INK_2)
    ax.set_yticks(range(len(rows)), [r["model"] for r in rows])
    ax.invert_yaxis()
    ax.set_xlabel("Test PR-AUC")
    ax.set_xlim(right=1.06)
    ax.grid(axis="y", visible=False)
    ax.legend(fontsize=7, loc="upper left")
    ax.set_title("Sparkov: test PR-AUC with and without the per-card history features")
    ps.save(fig, OUT / "ablation.png")
    log(f"written {OUT}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=",".join(KEYS))
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--report", action="store_true", help="only rebuild the summary table and figure")
    args = ap.parse_args()
    if not args.report:
        keys = [k.strip() for k in args.models.split(",") if k.strip()]
        bad = [k for k in keys if k not in MODELS]
        if bad:
            raise SystemExit(f"unknown models: {bad}")
        run(keys, args.force)
    report()


if __name__ == "__main__":
    main()
