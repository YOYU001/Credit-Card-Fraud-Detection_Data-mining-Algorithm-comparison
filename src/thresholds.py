"""Step 7b: decision-threshold rules, computed from the saved step-6 scores (no retraining).

Every rule is fixed on the out-of-fold (OOF, validation) scores of the train period; the
test set is only scored. `oracle` is the exception: it is the best cost achievable on test
with one global threshold, shown only as a reference, never as a usable rule.

Cost model (example-dependent, after Bahnsen et al. 2014): a missed fraud costs its
transaction amount; every alert (TP or FP) costs a fixed review cost C_a. Doing nothing
costs the total fraud amount; savings = 1 - cost / cost(no alerts). Amount = expm1 of the
log-amount feature (ULB `log_amount`, Sparkov `log_amt`).

Rules
    f1_pooled          max-F1 threshold on pooled OOF scores (step 6)
    f1_fold_median     median of the per-fold max-F1 thresholds (their spread = stability)
    cost_global        one threshold minimising the OOF cost at C_a
    cost_amount_aware  alert when score * amount >= t, t minimising the OOF cost (Bayes
                       minimum-risk rule p * amount > C_a with t absorbing miscalibration);
                       probability models only
    alert_budget       review capacity of 0.5% of transactions: threshold = the 99.5th percentile
                       of the OOF scores, applied to test as a fixed score (the realised test
                       alert rate is reported; a model with large score ties, e.g. saturated
                       Naive Bayes probabilities, can exceed the budget)
    oracle             minimum test cost over ONE global score threshold (reference only; the
                       amount-aware rule is a different rule family and can beat it)

Usage:
    python src/thresholds.py --dataset ulb|sparkov|paysim
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import PRED, PROC, RESULTS, best_f1_threshold, threshold_metrics  # noqa: E402
from models import MODELS  # noqa: E402
from runner import log  # noqa: E402

AMOUNT_COL = {"ulb": "log_amount", "sparkov": "log_amt", "paysim": "log_amount"}
PROB_MODELS = {"lr", "nb", "knn", "dt", "rf", "ada", "xgb", "mlp"}  # scores are predict_proba
C_A_MAIN = 5.0
C_A_SENS = [1.0, 5.0, 25.0]
# Review cost per alert in each dataset's currency. C_a = 5 was set for card amounts (ULB, Sparkov). PaySim
# amounts are ~3,600x larger (median legit train amount 172,162 vs Sparkov 47.3), so C_a = 5 would make an
# alert worthwhile for almost any score. PaySim keeps the Sparkov ratio C_a / median legit train amount
# (5 / 47.3 = 10.6%): C_a = 5 x 3,600 = 18,000. Fixed from train-period amounts only, before any PaySim
# threshold result was seen. Every C_a (main value and sensitivity grids) is multiplied by this factor.
COST_SCALE = {"ulb": 1.0, "sparkov": 1.0, "paysim": 3600.0}
BUDGET = 0.005
RULES = ["f1_pooled", "f1_fold_median", "cost_global", "cost_amount_aware", "alert_budget", "oracle"]


def cost(y, amt, pred, c_a) -> float:
    return float(c_a * pred.sum() + (y * amt * (1 - pred)).sum())


def min_cost_threshold(y, amt, key, c_a) -> float:
    """Threshold on `key` (alert if key >= thr) minimising cost; +inf = alert on nothing."""
    o = np.argsort(-key, kind="stable")
    s = key[o]
    caught = np.cumsum(y[o] * amt[o])
    total = float((y * amt).sum())
    c = c_a * np.arange(1, len(s) + 1) + total - caught
    can_cut = np.r_[s[:-1] != s[1:], True]  # ties must be alerted together
    c = np.where(can_cut, c, np.inf)
    i = int(np.argmin(c))
    return float(s[i]) if c[i] < total else float("inf")


def evaluate(y, amt, pred, c_a) -> dict:
    tp = int((pred & (y == 1)).sum())
    fp = int((pred & (y == 0)).sum())
    fn = int(((~pred) & (y == 1)).sum())
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    c = cost(y, amt, pred.astype(np.int8), c_a)
    nothing = float((y * amt).sum())
    return {"alerts": int(pred.sum()), "alert_rate": float(pred.mean()), "tp": tp, "fp": fp, "fn": fn, "precision": p, "recall": r,
            "f1": 2 * p * r / (p + r) if p + r else 0.0, "cost": c, "savings": 1 - c / nothing}


def run(ds_name: str) -> None:
    C_A_MAIN = globals()["C_A_MAIN"] * COST_SCALE[ds_name]          # noqa: N806 (dataset-scaled)
    C_A_SENS = [c * COST_SCALE[ds_name] for c in globals()["C_A_SENS"]]  # noqa: N806
    out = RESULTS / "thresholds" / ds_name
    out.mkdir(parents=True, exist_ok=True)
    tr = pd.read_parquet(PROC / f"{ds_name}_train.parquet", columns=["y", AMOUNT_COL[ds_name]])
    te = pd.read_parquet(PROC / f"{ds_name}_test.parquet", columns=["y", AMOUNT_COL[ds_name]])
    y_tr, a_tr = tr["y"].to_numpy(), np.expm1(tr[AMOUNT_COL[ds_name]].to_numpy(np.float64))
    y_te, a_te = te["y"].to_numpy(), np.expm1(te[AMOUNT_COL[ds_name]].to_numpy(np.float64))

    results, rows, sens_rows = {}, [], []
    for key in MODELS:
        f = PRED / ds_name / f"{key}.npz"
        if not f.exists():
            continue
        z = np.load(f)
        idx, fold, oof, test = z["oof_idx"], z["oof_fold"], z["oof_score"], z["test_score"]
        yo, ao = y_tr[idx], a_tr[idx]
        fold_thr = [best_f1_threshold(yo[fold == k], oof[fold == k]) for k in np.unique(fold)]
        thr = {"f1_pooled": best_f1_threshold(yo, oof), "f1_fold_median": float(np.median(fold_thr)),
               "cost_global": min_cost_threshold(yo, ao, oof, C_A_MAIN)}
        preds = {r: test >= t for r, t in thr.items()}
        if key in PROB_MODELS:
            thr["cost_amount_aware"] = min_cost_threshold(yo, ao, oof * ao, C_A_MAIN)
            preds["cost_amount_aware"] = test * a_te >= thr["cost_amount_aware"]
        thr["alert_budget"] = float(np.quantile(oof, 1 - BUDGET))
        preds["alert_budget"] = test >= thr["alert_budget"]
        thr["oracle"] = min_cost_threshold(y_te, a_te, test, C_A_MAIN)
        preds["oracle"] = test >= thr["oracle"]

        res = {"thresholds": thr, "fold_f1_thresholds": fold_thr,
               "fold_thr_spread": [float(np.min(fold_thr)), float(np.max(fold_thr))],
               "test": {r: evaluate(y_te, a_te, p, C_A_MAIN) for r, p in preds.items()}}
        # sensitivity of the cost rule to the review cost C_a
        for c_a in C_A_SENS:
            t_g = min_cost_threshold(yo, ao, oof, c_a)
            e = evaluate(y_te, a_te, test >= t_g, c_a)
            o = evaluate(y_te, a_te, test >= min_cost_threshold(y_te, a_te, test, c_a), c_a)
            sens_rows.append({"model": MODELS[key].label, "C_a": c_a, "rule": "cost_global",
                              "alerts": e["alerts"], "recall": round(e["recall"], 3),
                              "precision": round(e["precision"], 3), "savings": round(e["savings"], 3),
                              "oracle_savings": round(o["savings"], 3)})
        res["thresholds"] = {r: (t if np.isfinite(t) else None) for r, t in thr.items()}  # JSON: no Infinity
        results[key] = res
        for r in RULES:
            if r not in res["test"]:
                continue
            e = res["test"][r]
            rows.append({"model": MODELS[key].label, "rule": r,
                         "threshold": f"{thr[r]:.4g}" if np.isfinite(thr[r]) else "none (no alerts)",
                         "alerts": e["alerts"], "alert_rate_%": round(100 * e["alert_rate"], 3), "tp/fp/fn": f"{e['tp']}/{e['fp']}/{e['fn']}",
                         "precision": round(e["precision"], 3), "recall": round(e["recall"], 3),
                         "f1": round(e["f1"], 3), "savings": round(e["savings"], 3)})
        log(f"{ds_name}/{key}: " + ", ".join(f"{r} F1 {res['test'][r]['f1']:.3f} sav {res['test'][r]['savings']:.3f}"
                                            for r in RULES if r in res["test"]))

    df, sens = pd.DataFrame(rows), pd.DataFrame(sens_rows)
    df.to_csv(out / "summary.csv", index=False)
    sens.to_csv(out / "cost_sensitivity.csv", index=False)
    meta = {"c_a_main": C_A_MAIN, "c_a_sensitivity": C_A_SENS, "alert_budget": BUDGET,
            "test_fraud_amount_total": float((y_te * a_te).sum()), "test_frauds": int(y_te.sum()),
            "test_rows": int(len(y_te)), "train_fraud_amount_median": float(np.median(a_tr[y_tr == 1]))}
    (out / "thresholds.json").write_text(json.dumps({"meta": meta, "models": results}, indent=2))

    def md(d):
        cols = list(d.columns)
        return "\n".join(["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)] +
                         ["| " + " | ".join(str(v) for v in row) + " |" for row in d.itertuples(index=False)])
    spread = pd.DataFrame([{"model": MODELS[k].label,
                            "per-fold max-F1 thresholds": " / ".join(f"{t:.3g}" for t in v["fold_f1_thresholds"]),
                            "pooled": f"{v['thresholds']['f1_pooled']:.3g}"} for k, v in results.items()])
    text = [f"# Threshold rules: {ds_name}", "",
            f"Test: {meta['test_rows']:,} rows, {meta['test_frauds']} frauds, total fraud amount "
            f"{meta['test_fraud_amount_total']:,.0f} (= cost of raising no alerts). Cost = missed fraud amount + "
            f"C_a × alerts, C_a = {C_A_MAIN:g}; savings = 1 − cost / cost(no alerts). All thresholds except "
            f"`oracle` are fixed on out-of-fold scores only (no test labels or test score distribution); `alert_budget` = "
            f"the OOF score at the top {BUDGET:.1%}, so its realised test alert rate can differ (column alert_rate_%). "
            f"`oracle` = lowest test cost with one global score threshold (reference only, not a usable rule); "
            f"`cost_amount_aware` uses score × amount and can beat it.", "",
            "## Test results per rule", "", md(df), "",
            "## Stability: per-fold max-F1 thresholds", "", md(spread), "",
            "## Cost-rule sensitivity to the review cost C_a", "", md(sens), ""]
    (out / "summary.md").write_text("\n".join(text), encoding="utf-8")
    figure(ds_name, results, out)
    log(f"written {out}")


def figure(ds_name, results, out) -> None:
    import matplotlib.pyplot as plt

    import plot_style as ps
    ps.apply()
    keys = [k for k in MODELS if k in results]
    rules = ["f1_pooled", "f1_fold_median", "cost_global", "cost_amount_aware", "alert_budget"]
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 0.34 * len(keys) + 1.3), sharey=True)
    for ax, metric, title in [(axes[0], "f1", "Test F1"), (axes[1], "savings", f"Test cost savings (C_a = {C_A_MAIN * COST_SCALE[ds_name]:g})")]:
        for ri, r in enumerate(rules):
            pts = [(i, results[k]["test"][r][metric]) for i, k in enumerate(keys) if r in results[k]["test"]]
            ax.scatter([p[1] for p in pts], [p[0] + (ri - 2) * 0.13 for p in pts], s=18, color=ps.SERIES[ri],
                       label=r, zorder=3)
        orc = [(i, results[k]["test"]["oracle"][metric]) for i, k in enumerate(keys)]
        ax.scatter([p[1] for p in orc], [p[0] for p in orc], s=40, marker="|", color=ps.INK_2, label="oracle (test)", zorder=2)
        ax.set_title(title)
        ax.grid(axis="y", visible=False)
    axes[1].axvline(0, color=ps.INK_2, lw=0.8)
    axes[0].set_yticks(range(len(keys)), [MODELS[k].label for k in keys])
    axes[0].invert_yaxis()
    axes[1].legend(fontsize=6.5, loc="lower left")
    fig.suptitle(f"{ds_name.upper()}: decision-threshold rules (chosen on OOF scores, evaluated on test)")
    ps.save(fig, out / "threshold_rules.png")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["ulb", "sparkov", "paysim"])
    run(ap.parse_args().dataset)


if __name__ == "__main__":
    main()
