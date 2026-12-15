"""Step 9: stacking. Does a meta-learner on diverse base-model scores beat the best single model?

Level-1 data = the step-6 out-of-fold scores (`data/predictions/<ds>/<key>.npz`; every model shares the
same TimeSeriesSplit folds 1..5 of the training period). No base model is re-trained.

Protocol (training period only, test used once at the end):
- Score transform per base model: probabilities -> logit (clipped to [1e-9, 1-1e-9]); autoencoder
  reconstruction error -> log; other scores unchanged. A StandardScaler inside the meta pipeline.
- Meta-learner = logistic regression (natural class ratio). Its C is chosen by a time-ordered CV on the
  OOF rows: train on OOF folds 1..k, validate on fold k+1 (k = 1..4), mean PR-AUC.
- Threshold = cost_global at C_a = 5 on the pooled meta-OOF scores (folds 2..5), as for the final model.
- Refit the meta-learner on all OOF rows, apply it to the test scores of the refit base models.

Stacks (fixed before looking at test): "xgb+mlp+ae" is the main stack (three different model families:
boosted trees, a neural network, an unsupervised anomaly score); "xgb+mlp" shows what the autoencoder adds;
"all 11" is the kitchen-sink version; "mean z (xgb+mlp+ae)" is a no-fit average of the standardised scores.
Reference = XGBoost, the best single model by mean CV PR-AUC on both datasets (the step-8 final model).

Caveats: the OOF scores come from base models trained on fewer rows than the refit models that give the
test scores, so the meta-learner sees slightly different score distributions at test time. Likewise the
threshold is chosen on meta-OOF scores pooled from 4 meta-models (trained on folds 1, 1-2, 1-3, 1-4) and
applied to the meta-model refit on folds 1-5. The meta-CV score is a model-selection score: C is chosen on
the same folds, and so were the base models' hyper-parameters in step 6.

Usage: python src/stacking.py --dataset ulb|sparkov|paysim   ->  results/stacking/<ds>/
       python src/stacking.py --figure                 ->  results/stacking/stacking.png (every dataset with results)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plot_style as ps  # noqa: E402
from common import PRED, PROC, RESULTS, SEED, best_f1_threshold, ranking_metrics, threshold_metrics  # noqa: E402
from runner import log  # noqa: E402
from thresholds import AMOUNT_COL, COST_SCALE, PROB_MODELS, evaluate, min_cost_threshold  # noqa: E402

ALL_KEYS = ["lr", "nb", "knn", "dt", "svm", "rf", "ada", "xgb", "mlp", "iforest", "ae"]
STACKS = {"xgb+mlp+ae": ["xgb", "mlp", "ae"], "xgb+mlp": ["xgb", "mlp"], "all 11": ALL_KEYS}
MAIN = "xgb+mlp+ae"
REF = "xgb"
C_GRID = [0.01, 0.1, 1.0, 10.0]
C_A = 5.0
N_BOOT = 500
EPS = 1e-9
# bootstrap clusters: rows of one account are not independent (Sparkov: card bursts; PaySim: mule destinations)
CLUSTER_COL = {"sparkov": "cc_num", "paysim": "dest"}
CLUSTER_TEXT = {"sparkov": "cluster bootstrap over cards", "paysim": "cluster bootstrap over destination accounts"}


def transform(key: str, s: np.ndarray) -> np.ndarray:
    s = s.astype(np.float64)
    if key in PROB_MODELS:
        p = np.clip(s, EPS, 1 - EPS)
        return np.log(p / (1 - p))
    if key == "ae":
        return np.log(np.maximum(s, 1e-12))
    return s


def load_level1(ds_name: str):
    ref = np.load(PRED / ds_name / f"{REF}.npz")
    idx, fold = ref["oof_idx"], ref["oof_fold"]
    oof, test, raw = {}, {}, {}
    for k in ALL_KEYS:
        z = np.load(PRED / ds_name / f"{k}.npz")
        if not (np.array_equal(z["oof_idx"], idx) and np.array_equal(z["oof_fold"], fold)):
            raise ValueError(f"{ds_name}/{k}: OOF rows or folds differ from {REF}")
        oof[k], test[k] = transform(k, z["oof_score"]), transform(k, z["test_score"])
        raw[k] = (z["oof_score"].astype(np.float64), z["test_score"].astype(np.float64))
    return idx, fold, oof, test, raw


def meta_model(c: float):
    return make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=2000, random_state=SEED))


def meta_cv(X, y, fold, c):
    """Time-ordered CV on the OOF rows: train on folds < k, predict fold k (k = 2..5). Returns pooled scores."""
    out = np.full(len(y), np.nan)
    for k in range(2, fold.max() + 1):
        tr, va = fold < k, fold == k
        out[va] = meta_model(c).fit(X[tr], y[tr]).predict_proba(X[va])[:, 1]
    return out


def per_fold_pr(y, s, fold):
    return [float(average_precision_score(y[fold == k], s[fold == k])) for k in range(2, fold.max() + 1)]


def paired_bootstrap(y, a, b, clusters):
    """Cluster bootstrap of the test PR-AUC difference a - b.

    Resamples whole clusters with replacement (Sparkov: cards, because a card's frauds come in bursts and are
    not independent; PaySim: destination accounts, frauds go to mule accounts; ULB has no account id, so
    every row is its own cluster). A drawn cluster's rows get a weight
    = number of times it was drawn. A fresh rng with the same seed per call: every candidate sees the same draws.
    """
    rng = np.random.default_rng(SEED)
    n_cl, d = clusters.max() + 1, []
    for _ in range(N_BOOT):
        w = np.bincount(rng.integers(0, n_cl, n_cl), minlength=n_cl)[clusters]
        m = w > 0
        if y[m].sum() == 0:
            continue
        d.append(average_precision_score(y[m], a[m], sample_weight=w[m])
                 - average_precision_score(y[m], b[m], sample_weight=w[m]))
    d = np.asarray(d)
    return float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5)), float((d > 0).mean())


def run(ds_name: str) -> None:
    C_A = globals()["C_A"] * COST_SCALE[ds_name]   # noqa: N806 (dataset-scaled, see thresholds.COST_SCALE)
    out = RESULTS / "stacking" / ds_name
    out.mkdir(parents=True, exist_ok=True)
    idx, fold, oof, test, raw = load_level1(ds_name)
    tr = pd.read_parquet(PROC / f"{ds_name}_train.parquet", columns=["y", AMOUNT_COL[ds_name]])
    te = pd.read_parquet(PROC / f"{ds_name}_test.parquet", columns=["y", AMOUNT_COL[ds_name]])
    yo = tr["y"].to_numpy()[idx].astype(int)
    ao = np.expm1(tr[AMOUNT_COL[ds_name]].to_numpy(np.float64))[idx]
    yt = te["y"].to_numpy().astype(int)
    if ds_name in CLUSTER_COL:
        col = CLUSTER_COL[ds_name]
        clusters = pd.factorize(pd.read_parquet(PROC / f"{ds_name}_test.parquet", columns=[col])[col])[0]
    else:
        clusters = np.arange(len(yt))
    at = np.expm1(te[AMOUNT_COL[ds_name]].to_numpy(np.float64))
    meta_rows = fold >= 2
    log(f"{ds_name}: {len(yo):,} OOF rows ({yo.sum()} frauds), meta-validation folds 2..{fold.max()}")

    candidates = {}   # name -> (oof-level score for meta-CV, test score, info)
    # single models: their own raw OOF scores on the same folds 2..5 (raw, not clipped: the clipping in
    # `transform` creates ties for NB and would change its PR-AUC; it only feeds the meta-learner)
    for k in ALL_KEYS:
        candidates[k] = (raw[k][0], raw[k][1], {"kind": "single"})
    # learned stacks
    for name, keys in STACKS.items():
        X, Xt = np.column_stack([oof[k] for k in keys]), np.column_stack([test[k] for k in keys])
        grid = {}
        for c in C_GRID:
            s = meta_cv(X, yo, fold, c)
            grid[c] = float(np.mean(per_fold_pr(yo, s, fold)))
        c_best = max(C_GRID, key=lambda c: (grid[c], -c))   # tie -> smaller C (stronger regularisation)
        s_cv = meta_cv(X, yo, fold, c_best)
        final = meta_model(c_best).fit(X, yo)
        lr = final[-1]
        info = {"kind": "stack", "bases": keys, "C": c_best, "cv_grid": grid,
                "coef_std": dict(zip(keys, map(float, lr.coef_[0]))), "intercept": float(lr.intercept_[0])}
        candidates[name] = (s_cv, final.predict_proba(Xt)[:, 1], info)
        log(f"  {name}: C={c_best}, meta-CV PR-AUC {grid[c_best]:.4f}, coef {info['coef_std']}")
    # no-fit average of standardised scores. mu/sd come from all OOF rows of folds 1..5, including the
    # folds it is evaluated on (no labels used, so no leakage; just not strictly time-ordered)
    keys = STACKS[MAIN]
    mu = {k: oof[k].mean() for k in keys}
    sd = {k: oof[k].std() for k in keys}
    zo = np.mean([(oof[k] - mu[k]) / sd[k] for k in keys], axis=0)
    zt = np.mean([(test[k] - mu[k]) / sd[k] for k in keys], axis=0)
    candidates["mean z (xgb+mlp+ae)"] = (zo, zt, {"kind": "average", "bases": keys})

    rows, ref_test = [], candidates[REF][1]
    ref_folds = np.array(per_fold_pr(yo, candidates[REF][0], fold))
    for name, (s_cv, s_t, info) in candidates.items():
        ys, as_, ss = yo[meta_rows], ao[meta_rows], s_cv[meta_rows]
        folds_pr = per_fold_pr(yo, s_cv, fold)
        thr = min_cost_threshold(ys, as_, ss, C_A)
        t_f1 = best_f1_threshold(ys, ss)
        rk = ranking_metrics(yt, s_t)
        ev = evaluate(yt, at, s_t >= thr, C_A)
        tm = threshold_metrics(yt, s_t, thr)
        ev_f1 = evaluate(yt, at, s_t >= t_f1, C_A)
        row = {"model": name, "kind": info["kind"], "metacv_pr_auc": float(np.mean(folds_pr)),
               "metacv_pr_auc_std": float(np.std(folds_pr)),
               **{f"fold{k}_pr_auc": v for k, v in zip(range(2, fold.max() + 1), folds_pr)},
               "test_pr_auc": rk["pr_auc"], "test_roc_auc": rk["roc_auc"],
               "cost_thr": thr, "alerts": ev["alerts"], "tp": ev["tp"], "fp": ev["fp"], "fn": ev["fn"],
               "precision": ev["precision"], "recall": ev["recall"], "f1": ev["f1"], "mcc": tm["mcc"],
               "savings": ev["savings"], "f1_rule_f1": ev_f1["f1"], "f1_rule_savings": ev_f1["savings"]}
        if info["kind"] != "single":
            lo, hi, p_win = paired_bootstrap(yt, s_t, ref_test, clusters)
            row.update({"diff_vs_xgb": rk["pr_auc"] - float(average_precision_score(yt, ref_test)),
                        "diff_ci_lo": lo, "diff_ci_hi": hi, "boot_share_better": p_win,
                        "folds_better_than_xgb": int(np.sum(np.array(folds_pr) > ref_folds)),
                        "n_meta_folds": len(folds_pr)})
        rows.append(row)
    res = pd.DataFrame(rows)
    res.to_csv(out / "results.csv", index=False)
    meta = {k: v[2] for k, v in candidates.items() if v[2]["kind"] != "single"}
    (out / "stacking.json").write_text(json.dumps({"dataset": ds_name, "c_a": C_A, "c_grid": C_GRID, "n_boot": N_BOOT,
                                                   "main_stack": MAIN, "reference": REF, "stacks": meta},
                                                  indent=2, default=float))
    write_summary(ds_name, res, meta, out)
    log(f"  done -> {out}")


def write_summary(ds_name, res, meta, out):
    show = res[res["model"].isin([REF, "mlp", "ae"] + list(STACKS) + ["mean z (xgb+mlp+ae)"])].copy()
    cols = ["model", "metacv_pr_auc", "metacv_pr_auc_std", "test_pr_auc", "diff_vs_xgb", "diff_ci_lo", "diff_ci_hi",
            "folds_better_than_xgb", "alerts", "tp", "fp", "fn", "f1", "savings"]
    t = show[cols].copy()
    n_f = int(res["n_meta_folds"].max())
    t["folds_better_than_xgb"] = t["folds_better_than_xgb"].map(lambda v: "" if pd.isna(v) else f"{int(v)}/{n_f}")
    for c in t.columns:
        if t[c].dtype.kind == "f":
            t[c] = t[c].map(lambda v: "" if pd.isna(v) else f"{v:.4f}" if abs(v) < 10 else f"{v:,.0f}")
    lines = [f"# Stacking: {ds_name}", "",
             f"Meta-CV = time-ordered CV on the OOF rows (train folds 1..k, validate fold k+1; folds 2..5). "
             f"Threshold = cost_global at C_a = {C_A * COST_SCALE[ds_name]:g} on the pooled meta-OOF scores. "
             f"Test PR-AUC difference vs XGBoost with a paired bootstrap 95% CI ({N_BOOT} resamples; "
             f"{CLUSTER_TEXT.get(ds_name, 'row bootstrap (no account id)')}). "
             "meta-CV PR-AUC is a model-selection score (C and the base models' hyper-parameters were chosen on "
             "the same folds), not an unbiased estimate.", "",
             "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(str(v) for v in r) + " |" for r in t.itertuples(index=False)]
    lines += ["", "## Meta-learners (coefficients on standardised transformed scores)", ""]
    for name, m in meta.items():
        if m["kind"] == "stack":
            coef = ", ".join(f"{k} {v:+.2f}" for k, v in m["coef_std"].items())
            grid = ", ".join(f"C={c}: {v:.4f}" for c, v in m["cv_grid"].items())
            lines.append(f"- **{name}**: C = {m['C']}; {coef}. Grid (meta-CV PR-AUC): {grid}.")
    lines += ["", "All single models (same folds 2..5):", "",
              "| model | meta-CV PR-AUC | test PR-AUC |", "|---|---|---|"]
    lines += [f"| {r.model} | {r.metacv_pr_auc:.4f} | {r.test_pr_auc:.4f} |"
              for r in res[res["kind"] == "single"].itertuples()]
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def figure() -> None:
    ps.apply()
    names = [REF, "mlp", "ae", "xgb+mlp", "xgb+mlp+ae", "all 11", "mean z (xgb+mlp+ae)"]
    dsets = [d for d in ["sparkov", "paysim", "ulb"] if (RESULTS / "stacking" / d / "results.csv").exists()]
    fig, axes = plt.subplots(1, len(dsets), figsize=(5.5 * len(dsets), 4.0), squeeze=False)
    axes = axes[0]
    for ax, ds_name in zip(axes, dsets):
        res = pd.read_csv(RESULTS / "stacking" / ds_name / "results.csv").set_index("model").loc[names]
        ypos = np.arange(len(names))[::-1]
        ax.scatter(res["metacv_pr_auc"], ypos + 0.12, color=ps.SERIES[0], s=36, label="meta-CV (folds 2-5)", zorder=3)
        ax.scatter(res["test_pr_auc"], ypos - 0.12, color=ps.SERIES[1], s=36, marker="D", label="test", zorder=3)
        ref = res.loc[REF, "test_pr_auc"]
        ax.axvline(ref, color=ps.INK_2, lw=1, ls="--", zorder=1)
        ax.set_yticks(ypos, names)
        ax.set_xlabel("PR-AUC")
        ax.set_title(ds_name)
        ax.grid(axis="x", color=ps.GRID)
        lo = min(res.loc[names[:2] + names[3:], ["metacv_pr_auc", "test_pr_auc"]].min().min(), ref) - 0.03
        ax.set_xlim(max(lo, 0), min(1, max(res[["metacv_pr_auc", "test_pr_auc"]].max().max(), ref) + 0.02))
        for n in ["ae"]:
            v = res.loc[n, ["metacv_pr_auc", "test_pr_auc"]].max()
            if v < ax.get_xlim()[0]:
                ax.annotate(f"AE (off scale, {v:.2f})", (ax.get_xlim()[0], ypos[names.index(n)]),
                            xytext=(4, -3), textcoords="offset points", fontsize=8, color=ps.INK_2)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, frameon=False, fontsize=8)
    fig.suptitle("Stacking vs single models (dashed = XGBoost test PR-AUC)")
    fig.subplots_adjust(wspace=0.55, bottom=0.22)
    ps.save(fig, RESULTS / "stacking" / "stacking.png")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["ulb", "sparkov", "paysim"])
    ap.add_argument("--figure", action="store_true")
    a = ap.parse_args()
    if a.dataset:
        run(a.dataset)
    if a.figure:
        figure()
    if not (a.dataset or a.figure):
        ap.error("give --dataset and/or --figure")


if __name__ == "__main__":
    main()
