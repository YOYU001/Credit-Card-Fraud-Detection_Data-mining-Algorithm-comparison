"""Feature-group ablations (step 8b Sparkov, step 10 PaySim), all with the step-6 protocol.

Variants:
- sparkov / no_history: remove the 8 per-card history features. Are the high Sparkov scores due to the
  history features, or is the simulated pattern already easy from amount / hour / category / demographics?
- paysim / no_history: remove the 7 destination-account history features (same question on PaySim).
- paysim / with_balances: ADD the four balance columns (+ the two balance-error columns) that the PaySim
  dataset note forbids (detected frauds are cancelled). Not a candidate model: it quantifies how much the
  forbidden columns would inflate the score, i.e. why they are excluded.

SHAP (step 8a) only shows what a fitted model uses; re-training with / without a group measures its worth.

Protocol: identical to step 6 (`baselines.run_model`): same TimeSeriesSplit folds, grid, caps, seeds,
natural class ratio, max-F1 OOF threshold, refit on the full train period, one score of the locked test set.
Only the feature list changes.

Outputs:
    results/ablation/<ds>/<variant>/models/<model>.json
    results/ablation/<ds>/summary.md, summary.csv, ablation.png
    data/predictions/<ds>/ablation_<variant>/<model>.npz   (git-ignored)

Usage:
    python src/ablation.py [--dataset sparkov|paysim] [--variant no_history|with_balances]
                           [--models xgb,rf,mlp,lr] [--force] [--report]
    (no --variant = every variant of the dataset)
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
from common import PRED, PROC, RESULTS, Dataset, load_dataset, time_folds  # noqa: E402
from models import MODELS  # noqa: E402
from preprocess import PAYSIM_DEMO  # noqa: E402
from runner import log  # noqa: E402

SPARKOV_HISTORY = ["is_first_txn", "log_secs_since_prev", "n_txn_1h", "n_txn_24h", "n_txn_7d",
                   "amt_sum_24h", "card_mean_amt_past", "amt_to_card_mean"]
PAYSIM_HISTORY = ["dest_is_new", "log_dest_n_past", "dest_n_24h", "log_dest_amt_sum_24h", "log_dest_mean_amt_past",
                  "log_amt_to_dest_mean", "log_steps_since_dest_prev"]
# (dataset, variant) -> ("drop" | "add", columns, label)
VARIANTS = {
    ("sparkov", "no_history"): ("drop", SPARKOV_HISTORY, "No history features"),
    ("paysim", "no_history"): ("drop", PAYSIM_HISTORY, "No destination history"),
    ("paysim", "with_balances"): ("add", PAYSIM_DEMO, "+ forbidden balance columns"),
}
KEYS = ["xgb", "rf", "mlp", "lr"]
HISTORY = SPARKOV_HISTORY   # backwards-compatible name


def drop_features(ds: Dataset, drop: list[str]) -> Dataset:
    missing = [f for f in drop if f not in ds.features]
    if missing:
        raise ValueError(f"features not found: {missing}")
    keep = [i for i, f in enumerate(ds.features) if f not in drop]
    return Dataset(ds.name, ds.X_train[:, keep], ds.y_train, ds.X_test[:, keep], ds.y_test,
                   [ds.features[i] for i in keep])


def add_features(ds: Dataset, add: list[str]) -> Dataset:
    """Append extra columns stored in the processed parquet (same row order as load_dataset)."""
    extra = {}
    for split in ("train", "test"):
        df = pd.read_parquet(PROC / f"{ds.name}_{split}.parquet", columns=add + ["y", "t"])
        y = ds.y_train if split == "train" else ds.y_test
        if not (np.array_equal(df["y"].to_numpy(), y) and df["t"].is_monotonic_increasing):
            raise RuntimeError(f"{ds.name}_{split}: row order differs from load_dataset")
        extra[split] = df[add].to_numpy(np.float32)
    return Dataset(ds.name, np.hstack([ds.X_train, extra["train"]]), ds.y_train,
                   np.hstack([ds.X_test, extra["test"]]), ds.y_test, ds.features + add)


def variant_dataset(ds_name: str, variant: str) -> Dataset:
    how, cols, _ = VARIANTS[(ds_name, variant)]
    full = load_dataset(ds_name)
    return drop_features(full, cols) if how == "drop" else add_features(full, cols)


def run(ds_name: str, variant: str, keys: list[str], force: bool) -> None:
    ds = variant_dataset(ds_name, variant)
    folds, _ = time_folds(ds.y_train)
    out = RESULTS / "ablation" / ds_name / variant
    log(f"{ds_name} / {variant}: {len(ds.features)} features, {len(folds)} folds")
    for k in keys:
        path = out / "models" / f"{k}.json"
        if path.exists() and not force and json.loads(path.read_text()).get("protocol") == protocol(ds, k, folds):
            log(f"skip {k} (done with the same protocol; --force to redo)")
            continue
        log(f"== {k} ({MODELS[k].label}) {ds_name} / {variant}")
        t0 = time.time()
        run_model(ds, k, folds, out, pred_dir=PRED / ds_name / f"ablation_{variant}")
        log(f"== {k} done in {time.time() - t0:.0f}s")


def _best_folds(j: dict) -> list[float]:
    return [f["pr_auc"] for f in next(c for c in j["configs"] if c["params"] == j["best_params"])["folds"]]


def report(ds_name: str) -> None:
    out_dir = RESULTS / "ablation" / ds_name
    variants = [v for (d, v) in VARIANTS if d == ds_name]
    rows, text = [], [f"# {ds_name} feature-group ablation", "",
                      "Same protocol as step 6 (TimeSeriesSplit CV, same grid / caps / seeds, natural ratio, max-F1 "
                      "OOF threshold, refit, one test score). Change = variant − all features "
                      "(negative = the variant scores lower).", ""]
    for v in variants:
        how, cols, label = VARIANTS[(ds_name, v)]
        vr = []
        for k in KEYS:
            p = out_dir / v / "models" / f"{k}.json"
            if not p.exists():
                continue
            a = json.loads(p.read_text())
            b = json.loads((RESULTS / "baselines" / ds_name / "models" / f"{k}.json").read_text())
            fa, fb = np.array(_best_folds(a)), np.array(_best_folds(b))
            vr.append({
                "variant": v, "model": MODELS[k].label,
                "best params (all / variant)": f"{b['best_params']} / {a['best_params']}",
                "CV all": f"{b['cv_pr_auc_mean']:.3f} ± {b['cv_pr_auc_std']:.3f}",
                "CV variant": f"{a['cv_pr_auc_mean']:.3f} ± {a['cv_pr_auc_std']:.3f}",
                "CV change": round(a["cv_pr_auc_mean"] - b["cv_pr_auc_mean"], 3),
                "folds lower": f"{int((fa < fb).sum())}/{len(fa)}",
                "test all": round(b["test"]["pr_auc"], 3), "test variant": round(a["test"]["pr_auc"], 3),
                "test change": round(a["test"]["pr_auc"] - b["test"]["pr_auc"], 3),
                "test F1 all / variant": f"{b['test']['f1']:.3f} / {a['test']['f1']:.3f}",
                "test recall all / variant": f"{b['test']['recall']:.3f} / {a['test']['recall']:.3f}",
                "_label": label, "_test": (b["test"]["pr_auc"], a["test"]["pr_auc"]),
                "_folds": (fb.tolist(), fa.tolist()),
            })
        if not vr:
            continue
        rows += vr
        pub = pd.DataFrame(vr)[[c for c in vr[0] if not c.startswith("_")]]
        cols_md = list(pub.columns)
        md = ["| " + " | ".join(cols_md) + " |", "|" + "---|" * len(cols_md)]
        md += ["| " + " | ".join(str(x) for x in r) + " |" for r in pub.itertuples(index=False)]
        nf = len(vr[0]["_folds"][0])
        per_fold = ["| model | " + " | ".join(f"fold {i + 1}" for i in range(nf)) + " |", "|---|" + "---|" * nf]
        per_fold += [f"| {r['model']} | " + " | ".join(f"{x:.3f} → {y:.3f}" for x, y in zip(*r["_folds"])) + " |"
                     for r in vr]
        verb = "Removed" if how == "drop" else "Added"
        text += [f"## {v}: {label}", "", f"{verb} ({len(cols)}): " + ", ".join(f"`{c}`" for c in cols) + ".", "",
                 "\n".join(md), "", "Per-fold CV PR-AUC (all → variant):", "", "\n".join(per_fold), ""]
    if not rows:
        raise SystemExit(f"no ablation results yet for {ds_name}")
    pd.DataFrame(rows)[[c for c in rows[0] if not c.startswith("_")]].to_csv(out_dir / "summary.csv", index=False)
    (out_dir / "summary.md").write_text("\n".join(text), encoding="utf-8")

    ps.apply()
    models = list(dict.fromkeys(r["model"] for r in rows))
    labels = list(dict.fromkeys(r["_label"] for r in rows))
    fig, ax = plt.subplots(figsize=(6.6, 0.55 * len(models) + 1.3))
    full = {r["model"]: r["_test"][0] for r in rows}
    for i, m in enumerate(models):
        vals = [full[m]] + [r["_test"][1] for r in rows if r["model"] == m]
        ax.plot([min(vals), max(vals)], [i, i], color=ps.GRID, lw=2, zorder=1)
        ax.scatter([full[m]], [i], color=ps.SERIES[0], s=36, zorder=3, label="All features" if i == 0 else None)
    for j, lab in enumerate(labels):
        pts = [(models.index(r["model"]), r["_test"][1], r["_test"][0]) for r in rows if r["_label"] == lab]
        ax.scatter([p[1] for p in pts], [p[0] for p in pts], color=ps.SERIES[1 + j], s=36, zorder=3, label=lab)
        for yi, v, f in pts:
            ax.annotate(f"{v - f:+.3f}", (v, yi), xytext=(0, 7 if j else -11), textcoords="offset points",
                        ha="center", fontsize=7, color=ps.INK_2)
    ax.set_yticks(range(len(models)), models)
    ax.set_ylim(len(models) - 0.4, -0.7)
    ax.set_xlabel("Test PR-AUC")
    ax.set_xlim(right=min(1.06, ax.get_xlim()[1] + 0.05))
    ax.grid(axis="y", visible=False)
    ax.legend(fontsize=7, loc="best")
    ax.set_title(f"{ds_name}: test PR-AUC by feature set")
    ps.save(fig, out_dir / "ablation.png")
    log(f"written {out_dir}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="sparkov", choices=sorted({d for d, _ in VARIANTS}))
    ap.add_argument("--variant", choices=sorted({v for _, v in VARIANTS}))
    ap.add_argument("--models", default=",".join(KEYS))
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--report", action="store_true", help="only rebuild the summary table and figure")
    args = ap.parse_args()
    variants = [args.variant] if args.variant else [v for d, v in VARIANTS if d == args.dataset]
    if any((args.dataset, v) not in VARIANTS for v in variants):
        raise SystemExit(f"no variant {args.variant} for {args.dataset}")
    if not args.report:
        keys = [k.strip() for k in args.models.split(",") if k.strip()]
        bad = [k for k in keys if k not in MODELS]
        if bad:
            raise SystemExit(f"unknown models: {bad}")
        for v in variants:
            run(args.dataset, v, keys, args.force)
    report(args.dataset)


if __name__ == "__main__":
    main()
