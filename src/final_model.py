"""Step 8a: the final model, its cost threshold, SHAP explanations and case studies.

Final model (fixed BEFORE looking at any case): XGBoost with the step-6 best
hyperparameters, natural class ratio (no resampling / weights), refit on the whole train
period exactly as in step 6, with the cost-minimising global threshold at review cost
C_a = 5 (x thresholds.COST_SCALE per dataset) chosen on the out-of-fold (OOF) scores (step-7b rule `cost_global`).
Why (a-priori / validation-based reasons): XGBoost has the best or near-best CV PR-AUC on
both datasets; step 7a found no large CV gain from imbalance handling; a cost threshold
optimises the business objective directly, with C_a = 5 (scaled per dataset) an assumption fixed in advance.
Disclosure: the step-7b rule comparison was scored on test, so it is a post-hoc confirmation
of this choice, not the basis for it; the threshold VALUE comes from OOF scores only.
`oracle` is the best single SCORE threshold on test: an upper bound for score-threshold
rules only (the amount-aware rule is a different family and can beat it).

Parts
1. Reproducibility: the refit model's test scores are compared with the saved step-6 scores.
2. Cost sensitivity: review cost C_a in {1, 5, 20, 50}; for each, thresholds fixed on OOF
   scores (max-F1, cost_global, cost_amount_aware) and the test oracle (reference only).
   Checked for XGBoost, RF, MLP and LR from the saved step-6 scores (no retraining).
   Also the per-fold OOF cost-optimal thresholds vs the test-optimal one (drift of the
   best threshold over time = why it must be re-calibrated in production).
3. Explanations on the locked test set (analysis only, no choice is made from it):
   - exact TreeSHAP contributions from XGBoost (`pred_contribs`, log-odds units);
     the one-hot `category=*` columns are summed into one `category` group, and
     `hour`, `hour_sin`, `hour_cos` into one `hour` group (time of day);
   - grouped permutation importance (drop in test PR-AUC, 3 repeats);
   - XGBoost built-in total gain.
4. Case studies under the final rule: per confusion-matrix cell (TP, FP, FN, TN) the most
   confident and the median-score example; the 10 largest-amount false negatives; profile
   of FN vs TP. PaySim: `dest_frauds_before` = earlier-step frauds sent to the same destination (analysis
   column only, uses labels, never a feature). Sparkov only: `card_frauds_before` = earlier frauds of the same card (uses
   labels, so it is an analysis column, never a feature).

Outputs: results/final_model/<ds>/ (summary.md, final_model.json, *.csv, *.png)

Usage:
    python src/final_model.py --dataset ulb|sparkov|paysim
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plot_style as ps  # noqa: E402
from baselines import build_baseline  # noqa: E402
from common import PRED, PROC, RESULTS, SEED, best_f1_threshold, load_dataset, ranking_metrics, threshold_metrics  # noqa: E402
from models import MODELS  # noqa: E402
from runner import log  # noqa: E402
from thresholds import AMOUNT_COL, COST_SCALE, evaluate, min_cost_threshold  # noqa: E402

FINAL_KEY = "xgb"
C_A_MAIN = 5.0
C_A_GRID = [1.0, 5.0, 20.0, 50.0]
SENS_KEYS = ["xgb", "rf", "mlp", "lr"]
N_SHAP_SAMPLE = 20_000      # random test rows for global SHAP (natural class ratio)
N_BEESWARM_LEGIT = 3_000    # legit rows added to the frauds for the beeswarm plot
N_PERM_REPEATS = 3
N_LARGE_FN = 10
TOP_SHAP = 3


# --------------------------------------------------------------------------- helpers
def feature_groups(features: list[str]) -> dict[str, list[int]]:
    """Each numeric feature is its own group, except: one-hot columns `col=value` are merged
    into `col`, and the three time-of-day encodings (hour, hour_sin, hour_cos) into `hour`,
    so correlated encodings of one quantity do not split its importance."""
    groups: dict[str, list[int]] = {}
    for i, f in enumerate(features):
        g = "hour" if f in ("hour", "hour_sin", "hour_cos") else f.split("=")[0]
        groups.setdefault(g, []).append(i)
    return groups


def group_contribs(contrib: np.ndarray, groups: dict[str, list[int]]) -> np.ndarray:
    return np.column_stack([contrib[:, idx].sum(axis=1) for idx in groups.values()])


def readable(ds_name: str, df: pd.DataFrame) -> pd.DataFrame:
    """Human-readable columns for case tables (inverse of the log transforms)."""
    if ds_name == "sparkov":
        return pd.DataFrame({
            "time": df["t"].astype(str), "amt": np.expm1(df["log_amt"]).round(2), "category": df["category"].astype(str),
            "hour": df["hour"].round(1), "day_of_week": df["day_of_week"], "age": df["age"].round(0),
            "distance_km": df["distance_km"].round(0), "is_first_txn": df["is_first_txn"],
            "mins_since_prev": (np.expm1(df["log_secs_since_prev"]) / 60).round(1),
            "n_txn_1h": df["n_txn_1h"], "n_txn_24h": df["n_txn_24h"], "n_txn_7d": df["n_txn_7d"],
            "amt_sum_24h": df["amt_sum_24h"].round(0), "card_mean_amt_past": df["card_mean_amt_past"].round(1),
            "amt_to_card_mean": df["amt_to_card_mean"].round(2)}, index=df.index)
    if ds_name == "paysim":
        return pd.DataFrame({
            "step": df["t"], "type": np.where(df["is_transfer"] == 1, "TRANSFER", "CASH_OUT"),
            "amount": np.expm1(df["log_amount"]).round(2), "hour": df["hour"],
            "dest_is_new": df["dest_is_new"], "dest_n_past": np.expm1(df["log_dest_n_past"]).round(0),
            "dest_n_24h": df["dest_n_24h"], "dest_amt_sum_24h": np.expm1(df["log_dest_amt_sum_24h"]).round(0),
            "dest_mean_amt_past": np.expm1(df["log_dest_mean_amt_past"]).round(0),
            "amt_to_dest_mean": np.expm1(df["log_amt_to_dest_mean"]).round(2),
            "steps_since_dest_prev": np.expm1(df["log_steps_since_dest_prev"]).round(0)}, index=df.index)
    return pd.DataFrame({"time_s": df["t"], "amount": np.expm1(df["log_amount"]).round(2),
                         "hour": df["hour"].round(1)}, index=df.index)


def shap_text(row_contrib: np.ndarray, names: list[str], values: list[str], k: int, sign: int) -> str:
    """Top-k contributions of one sign (sign=+1: pushes toward fraud)."""
    o = np.argsort(-sign * row_contrib)[:k]
    return "; ".join(f"{names[i]}={values[i]} ({row_contrib[i]:+.2f})" for i in o if sign * row_contrib[i] > 0)


def group_values(ds_name: str, df_row: pd.Series, names: list[str]) -> list[str]:
    out = []
    for n in names:
        v = df_row[n]
        if n == "log_amt" or n == "log_amount":
            out.append(f"{np.expm1(v):.2f}$")
        elif n == "log_secs_since_prev":
            out.append(f"{np.expm1(v) / 60:.0f}min")
        elif n in ("log_dest_n_past", "log_dest_amt_sum_24h", "log_dest_mean_amt_past", "log_steps_since_dest_prev",
                   "log_amt_to_dest_mean"):
            out.append(f"{np.expm1(v):.3g}")
        elif isinstance(v, (float, np.floating)):
            out.append(f"{v:.3g}")
        else:
            out.append(str(v))
    return out


def md_table(d: pd.DataFrame) -> str:
    cols = list(d.columns)
    return "\n".join(["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)] +
                     ["| " + " | ".join(str(v) for v in r) + " |" for r in d.itertuples(index=False)])


# --------------------------------------------------------------------------- parts
def cost_sensitivity(ds_name, y_tr, a_tr, y_te, a_te):
    C_A_GRID = [c * COST_SCALE[ds_name] for c in globals()["C_A_GRID"]]  # noqa: N806 (dataset-scaled)
    rows, fold_rows = [], []
    for key in SENS_KEYS:
        f = PRED / ds_name / f"{key}.npz"
        if not f.exists():
            continue
        z = np.load(f)
        idx, fold, oof, test = z["oof_idx"], z["oof_fold"], z["oof_score"], z["test_score"]
        yo, ao = y_tr[idx], a_tr[idx]
        t_f1 = best_f1_threshold(yo, oof)
        for c_a in C_A_GRID:
            t_cost = min_cost_threshold(yo, ao, oof, c_a)
            t_aa = min_cost_threshold(yo, ao, oof * ao, c_a)
            t_or = min_cost_threshold(y_te, a_te, test, c_a)
            preds = {"max_f1": test >= t_f1, "cost_global": test >= t_cost,
                     "cost_amount_aware": test * a_te >= t_aa, "oracle": test >= t_or}
            for rule, p in preds.items():
                e = evaluate(y_te, a_te, p, c_a)
                rows.append({"model": MODELS[key].label, "key": key, "C_a": c_a, "rule": rule,
                             "threshold": {"max_f1": t_f1, "cost_global": t_cost, "cost_amount_aware": t_aa,
                                           "oracle": t_or}[rule],
                             **{k: e[k] for k in ("alerts", "alert_rate", "tp", "fp", "fn", "precision", "recall",
                                                  "f1", "cost", "savings")}})
            if key == FINAL_KEY:
                per_fold = [min_cost_threshold(yo[fold == k], ao[fold == k], oof[fold == k], c_a)
                            for k in np.unique(fold)]
                fold_rows.append({"C_a": c_a, **{f"fold {k}": t for k, t in zip(np.unique(fold), per_fold)},
                                  "pooled OOF (used)": t_cost, "test oracle": t_or})
    return pd.DataFrame(rows), pd.DataFrame(fold_rows)


def sensitivity_checks(sens: pd.DataFrame) -> list[str]:
    """Is the conclusion stable across C_a? Return plain-text findings."""
    lines = []
    for c_a, g in sens.groupby("C_a"):
        piv = g.pivot(index="model", columns="rule", values="savings")
        beat = (piv["cost_global"] >= piv["max_f1"]).sum()
        aa = (piv["cost_amount_aware"] >= piv["cost_global"]).sum()
        rank = piv["cost_global"].sort_values(ascending=False).index.tolist()
        gap = (piv["oracle"] - piv["cost_global"])
        lines.append(f"C_a = {c_a:g}: cost_global ≥ max-F1 savings for {beat}/{len(piv)} models; "
                     f"amount-aware ≥ cost_global for {aa}/{len(piv)}; ranking by cost_global savings: "
                     f"{' > '.join(rank)}; cost_global gap to test oracle: "
                     + ", ".join(f"{m} {v:.3f}" for m, v in gap.items()))
    return lines


def explain(model, ds, groups, rng):
    names = list(groups)
    booster = model.get_booster()

    def contribs(rows):
        c = booster.predict(xgb.DMatrix(ds.X_test[rows]), pred_contribs=True)
        return group_contribs(c[:, :-1], groups), c[:, -1]

    sample = np.sort(rng.choice(len(ds.y_test), size=min(N_SHAP_SAMPLE, len(ds.y_test)), replace=False))
    frauds = np.flatnonzero(ds.y_test == 1)
    c_s, _ = contribs(sample)
    c_f, _ = contribs(frauds)
    c_s, c_f = c_s.astype(np.float64), c_f.astype(np.float64)
    imp = pd.DataFrame({"group": names,
                        "mean_abs_shap_random_test": np.abs(c_s).mean(axis=0),
                        "mean_abs_shap_frauds": np.abs(c_f).mean(axis=0),
                        "mean_shap_frauds": c_f.mean(axis=0)})

    # grouped permutation importance on the whole test set (drop in PR-AUC)
    base = ranking_metrics(ds.y_test, model.predict_proba(ds.X_test)[:, 1])["pr_auc"]
    drops = []
    for g, idx in groups.items():
        d = []
        for r in range(N_PERM_REPEATS):
            Xp = ds.X_test.copy()
            perm = np.random.default_rng(SEED + r).permutation(len(Xp))
            Xp[:, idx] = Xp[perm][:, idx]
            d.append(base - ranking_metrics(ds.y_test, model.predict_proba(Xp)[:, 1])["pr_auc"])
        drops.append((float(np.mean(d)), float(np.std(d))))
    imp["perm_pr_auc_drop"] = [d[0] for d in drops]
    imp["perm_pr_auc_drop_std"] = [d[1] for d in drops]
    gain = booster.get_score(importance_type="total_gain")
    total = sum(gain.values())
    imp["gain_share"] = [sum(gain.get(f"f{i}", 0.0) for i in idx) / total for idx in groups.values()]
    imp = imp.sort_values("mean_abs_shap_random_test", ascending=False).reset_index(drop=True)

    # beeswarm sample: all frauds + random legit
    legit = rng.choice(np.flatnonzero(ds.y_test == 0), size=N_BEESWARM_LEGIT, replace=False)
    bs = np.concatenate([frauds, legit])
    c_b, _ = contribs(bs)
    # colour = feature value; one-hot groups have no single value (grey); `hour` uses the hour column
    vals = np.column_stack([np.full(len(bs), np.nan) if "=" in ds.features[idx[0]] else ds.X_test[bs][:, idx[0]]
                            for idx in groups.values()])
    return imp, base, (c_b, vals, names), contribs


def figures(ds_name, imp, bees, sens, out):
    import shap
    ps.apply()
    top = imp.head(15)
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 4.2), sharey=True)
    for ax, col, title in zip(axes, ["mean_abs_shap_random_test", "mean_abs_shap_frauds", "perm_pr_auc_drop"],
                              ["Mean |SHAP|, random test rows", "Mean |SHAP|, test frauds",
                               "Permutation: PR-AUC drop"]):
        ax.barh(range(len(top)), top[col], color=ps.SERIES[0], height=0.6)
        if col == "perm_pr_auc_drop":
            ax.errorbar(top[col], range(len(top)), xerr=top["perm_pr_auc_drop_std"], fmt="none",
                        ecolor=ps.INK_2, elinewidth=1)
        ax.set_title(title, fontsize=9)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(range(len(top)), top["group"])
    axes[0].invert_yaxis()
    fig.suptitle(f"{ds_name.upper()} final XGBoost: feature importance (top 15 by SHAP)", y=1.02)
    ps.save(fig, out / "importance.png")

    c_b, vals, names = bees
    plt.figure()
    shap.summary_plot(c_b, vals, feature_names=names, max_display=15, show=False, plot_size=(6.4, 4.8))
    fig = plt.gcf()
    fig.axes[0].set_title(f"{ds_name.upper()} final XGBoost: SHAP (all test frauds + {N_BEESWARM_LEGIT:,} legit)",
                          fontsize=9)
    ps.save(fig, out / "shap_beeswarm.png")

    g = sens[sens["key"] == FINAL_KEY]
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    for i, rule in enumerate(["max_f1", "cost_global", "cost_amount_aware", "oracle"]):
        s = g[g["rule"] == rule]
        ax.plot(s["C_a"], s["savings"], marker="o", ms=5, lw=2, color=ps.SERIES[i],
                ls="--" if rule == "oracle" else "-", label=rule + (" (test, reference)" if rule == "oracle" else ""))
    ax.set_xscale("log")
    grid = [c * COST_SCALE[ds_name] for c in C_A_GRID]
    ax.set_xticks(grid, [f"{c:g}" for c in grid])
    ax.set_xlabel("Review cost per alert C_a (log scale)")
    ax.set_ylabel("Savings on test")
    ax.legend(fontsize=7)
    ax.set_title(f"{ds_name.upper()} final XGBoost: savings vs review cost (thresholds fixed on OOF)")
    ps.save(fig, out / "cost_sensitivity.png")


def case_studies(ds_name, ds, test_df, score, pred, amt, t_aa, contribs, groups):
    names = list(groups)
    y = ds.y_test
    cell = np.where(pred & (y == 1), "TP", np.where(pred, "FP", np.where(y == 1, "FN", "TN")))
    extra = pd.DataFrame(index=test_df.index)
    if ds_name == "sparkov":
        full = pd.concat([pd.read_parquet(PROC / "sparkov_train.parquet", columns=["cc_num", "t", "y"]).assign(test=False),
                          test_df[["cc_num", "t", "y"]].assign(test=True)], ignore_index=True)
        full["pos"] = np.r_[np.full(len(full) - len(test_df), -1), np.arange(len(test_df))]
        full = full.sort_values(["cc_num", "t"], kind="stable")
        # same-second rows of a card are not "before" each other (AGENTS.md §5)
        same_ts_before = full.groupby(["cc_num", "t"])["y"].cumsum() - full["y"]
        full["card_frauds_before"] = full.groupby("cc_num")["y"].cumsum() - full["y"] - same_ts_before
        cfb = full[full["test"]].sort_values("pos")["card_frauds_before"].to_numpy()
        extra["card_frauds_before"] = cfb
    if ds_name == "paysim":
        # analysis column only (uses labels, never a feature): frauds sent to the same destination at a
        # strictly earlier step, within the modelling rows (TRANSFER + CASH_OUT)
        full = pd.concat([pd.read_parquet(PROC / "paysim_train.parquet", columns=["dest", "t", "y"]).assign(test=False),
                          test_df[["dest", "t", "y"]].assign(test=True)], ignore_index=True)
        full["pos"] = np.r_[np.full(len(full) - len(test_df), -1), np.arange(len(test_df))]
        full = full.sort_values(["dest", "t"], kind="stable")
        same_step_before = full.groupby(["dest", "t"])["y"].cumsum() - full["y"]
        full["dest_frauds_before"] = full.groupby("dest")["y"].cumsum() - full["y"] - same_step_before
        extra["dest_frauds_before"] = full[full["test"]].sort_values("pos")["dest_frauds_before"].to_numpy()
    base = readable(ds_name, test_df)
    base = pd.concat([base, extra], axis=1)
    base["score"] = [f"{s:.3g}" for s in score.astype(np.float64)]
    base["cell"] = cell

    picks = []
    # most extreme: TP / FP = highest score (most confident alert), FN = lowest (most confidently missed),
    # TN = highest (the near miss just below the threshold; the lowest-score TN says little)
    for c, sign in [("TP", 1), ("FP", 1), ("FN", -1), ("TN", 1)]:
        ids = np.flatnonzero(cell == c)
        if len(ids) == 0:
            continue
        s = score[ids]
        most = ids[np.argmax(sign * s)]
        med = ids[np.argsort(s)[len(s) // 2]]
        picks += [(c, "highest score" if sign > 0 else "lowest score", most), (c, "median score", med)]
    case_rows = []
    rows = np.array([p[2] for p in picks])
    c_rows, _ = contribs(rows)
    for (c, kind, r), cr in zip(picks, c_rows):
        vals = group_values(ds_name, test_df.iloc[r], names)
        case_rows.append({"cell": c, "pick": kind, **base.iloc[r].drop(["cell"]).to_dict(),
                          "toward fraud": shap_text(cr, names, vals, TOP_SHAP, +1),
                          "toward legit": shap_text(cr, names, vals, TOP_SHAP, -1)})
    cases = pd.DataFrame(case_rows)

    fn = np.flatnonzero(cell == "FN")
    big = fn[np.argsort(-amt[fn], kind="stable")[:N_LARGE_FN]]
    c_big, _ = contribs(big)
    big_rows = []
    for r, cr in zip(big, c_big):
        vals = group_values(ds_name, test_df.iloc[r], names)
        big_rows.append({**base.iloc[r].drop(["cell"]).to_dict(),
                         "caught by amount-aware rule": bool(score[r] * amt[r] >= t_aa),
                         "toward legit": shap_text(cr, names, vals, TOP_SHAP, -1),
                         "toward fraud": shap_text(cr, names, vals, TOP_SHAP, +1)})
    large_fn = pd.DataFrame(big_rows)

    # profile: TP vs FN vs large FN vs FP vs TN
    def prof(name, ids):
        b = base.iloc[ids]
        d = {"group": name, "n": len(ids), "median score": f"{float(np.median(score[ids])):.3g}"}
        if ds_name == "sparkov":
            night = ((b["hour"] >= 22) | (b["hour"] < 4)).mean()
            top_cat = b["category"].value_counts(normalize=True)
            d.update({"median amt": round(float(b["amt"].median()), 1), "share amt > 500": round(float((b["amt"] > 500).mean()), 3),
                      "median amt_sum_24h": round(float(b["amt_sum_24h"].median()), 1),
                      "median amt / card mean": round(float(b["amt_to_card_mean"].median()), 2),
                      "share night (22-04h)": round(float(night), 3),
                      "median n_txn_24h": float(b["n_txn_24h"].median()),
                      "share: no earlier fraud on card": round(float((b["card_frauds_before"] == 0).mean()), 3),
                      "share first txn of card": round(float(b["is_first_txn"].mean()), 3),
                      "top categories": ", ".join(f"{k} {v:.0%}" for k, v in top_cat.head(3).items())})
        elif ds_name == "paysim":
            night = (b["hour"] < 8).mean()
            d.update({"median amount": round(float(b["amount"].median()), 0),
                      "share amount >= 1e6": round(float((b["amount"] >= 1e6).mean()), 3),
                      "share TRANSFER": round(float((b["type"] == "TRANSFER").mean()), 3),
                      "share hour 0-7": round(float(night), 3),
                      "share new destination": round(float(b["dest_is_new"].mean()), 3),
                      "median dest_n_24h": float(b["dest_n_24h"].median()),
                      "share: no earlier fraud to dest": round(float((b["dest_frauds_before"] == 0).mean()), 3)})
        else:
            d.update({"median amount": round(float(b["amount"].median()), 2),
                      "share amount > 500": round(float((b["amount"] > 500).mean()), 3),
                      "median hour": round(float(b["hour"].median()), 1)})
        return d
    tn = np.flatnonzero(cell == "TN")
    tn = np.random.default_rng(SEED).choice(tn, size=min(20_000, len(tn)), replace=False)
    profile = pd.DataFrame([prof("TP", np.flatnonzero(cell == "TP")), prof("FN", fn),
                            prof(f"FN, {N_LARGE_FN} largest amount", big),
                            prof("FP", np.flatnonzero(cell == "FP")), prof("TN (random 20k)", tn)])

    # mean SHAP per group: FN vs TP (what pulled the missed frauds down)
    if (cell == "TP").sum() == 0 or len(fn) == 0:
        raise ValueError("no TP or no FN under the final rule: FN-vs-TP comparison undefined")
    c_tp = contribs(np.flatnonzero(cell == "TP"))[0].astype(np.float64)
    c_fn = contribs(fn)[0].astype(np.float64)
    fn_vs_tp = pd.DataFrame({"group": names, "mean SHAP TP": c_tp.mean(axis=0), "mean SHAP FN": c_fn.mean(axis=0)})
    fn_vs_tp["FN − TP"] = fn_vs_tp["mean SHAP FN"] - fn_vs_tp["mean SHAP TP"]
    fn_vs_tp = fn_vs_tp.reindex(fn_vs_tp["FN − TP"].abs().sort_values(ascending=False).index).round(3)
    return cases, large_fn, profile, fn_vs_tp, cell


# --------------------------------------------------------------------------- main
def run(ds_name: str) -> None:
    C_A_MAIN = globals()["C_A_MAIN"] * COST_SCALE[ds_name]   # noqa: N806 (dataset-scaled, see thresholds.COST_SCALE)
    out = RESULTS / "final_model" / ds_name
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    ds = load_dataset(ds_name)
    test_df = pd.read_parquet(PROC / f"{ds_name}_test.parquet").reset_index(drop=True)
    tr_df = pd.read_parquet(PROC / f"{ds_name}_train.parquet", columns=["y", AMOUNT_COL[ds_name]])
    y_tr, a_tr = tr_df["y"].to_numpy(), np.expm1(tr_df[AMOUNT_COL[ds_name]].to_numpy(np.float64))
    y_te, a_te = ds.y_test, np.expm1(test_df[AMOUNT_COL[ds_name]].to_numpy(np.float64))
    groups = feature_groups(ds.features)

    # 1. refit the final model exactly as in step 6, check the test scores
    b = json.loads((RESULTS / "baselines" / ds_name / "models" / f"{FINAL_KEY}.json").read_text())
    log(f"{ds_name}: refit {FINAL_KEY} {b['best_params']} on {len(ds.y_train):,} rows")
    if MODELS[FINAL_KEY].max_train.get(ds_name) is not None:
        raise ValueError("final model has a training cap: refit must go through runner.fit_and_score")
    model = build_baseline(FINAL_KEY, b["best_params"]).fit(ds.X_train, ds.y_train)
    score = model.predict_proba(ds.X_test)[:, 1]
    z = np.load(PRED / ds_name / f"{FINAL_KEY}.npz")
    max_diff = float(np.abs(score - z["test_score"]).max())
    log(f"  max |score - saved step-6 score| = {max_diff:.2e}")
    if max_diff > 1e-6:
        raise RuntimeError(f"refit does not reproduce the step-6 test scores (max diff {max_diff:.2e})")

    # 2. thresholds (OOF only) + sensitivity
    yo, ao, oof = y_tr[z["oof_idx"]], a_tr[z["oof_idx"]], z["oof_score"]
    thr = min_cost_threshold(yo, ao, oof, C_A_MAIN)
    t_aa = min_cost_threshold(yo, ao, oof * ao, C_A_MAIN)
    t_f1 = best_f1_threshold(yo, oof)
    pred = score >= thr
    final_eval = {**threshold_metrics(y_te, score, thr), **evaluate(y_te, a_te, pred, C_A_MAIN),
                  **ranking_metrics(y_te, score)}
    f1_eval = evaluate(y_te, a_te, score >= t_f1, C_A_MAIN)
    sens, fold_thr = cost_sensitivity(ds_name, y_tr, a_tr, y_te, a_te)
    checks = sensitivity_checks(sens)
    sens.to_csv(out / "cost_sensitivity.csv", index=False)
    fold_thr.to_csv(out / "cost_threshold_drift.csv", index=False)
    log(f"  final rule: threshold {thr:.4f}, test F1 {final_eval['f1']:.3f}, savings {final_eval['savings']:.3f}")

    # 3. explanations, 4. cases
    imp, base_pr, bees, contribs = explain(model, ds, groups, rng)
    imp.round(5).to_csv(out / "importance.csv", index=False)
    cases, large_fn, profile, fn_vs_tp, cell = case_studies(ds_name, ds, test_df, score, pred, a_te, t_aa,
                                                            contribs, groups)
    cases.to_csv(out / "case_studies.csv", index=False)
    large_fn.to_csv(out / "large_fn.csv", index=False)
    profile.to_csv(out / "cell_profile.csv", index=False)
    fn_vs_tp.to_csv(out / "fn_vs_tp_shap.csv", index=False)
    figures(ds_name, imp, bees, sens, out)

    hist_share = None
    if ds_name in ("sparkov", "paysim"):
        from ablation import PAYSIM_HISTORY, SPARKOV_HISTORY
        h = imp["group"].isin(SPARKOV_HISTORY if ds_name == "sparkov" else PAYSIM_HISTORY)
        hist_share = {c: float(imp.loc[h, c].sum() / imp[c].sum())
                      for c in ["mean_abs_shap_random_test", "mean_abs_shap_frauds", "gain_share"]}
    meta = {"model": FINAL_KEY, "params": b["best_params"], "class_ratio": "natural (no resampling, no weights)",
            "rule": "cost_global", "c_a": C_A_MAIN, "threshold": thr, "threshold_amount_aware": t_aa,
            "threshold_max_f1": t_f1, "refit_vs_step6_max_abs_diff": max_diff,
            "test": final_eval, "test_max_f1_rule": f1_eval, "test_pr_auc_for_permutation": base_pr,
            "history_group_share": hist_share, "cells": {c: int((cell == c).sum()) for c in ["TP", "FP", "FN", "TN"]},
            "sensitivity_checks": checks}
    (out / "final_model.json").write_text(json.dumps(meta, indent=2, default=float))

    s_tab = sens[sens["key"] == FINAL_KEY].copy()
    s_tab = s_tab.assign(threshold=s_tab["threshold"].map(lambda t: f"{t:.4g}" if np.isfinite(t) else "none"),
                         alert_rate=(100 * s_tab["alert_rate"]).round(3), precision=s_tab["precision"].round(3),
                         recall=s_tab["recall"].round(3), f1=s_tab["f1"].round(3), cost=s_tab["cost"].round(0),
                         savings=s_tab["savings"].round(3)).rename(columns={"alert_rate": "alert_rate_%"})
    s_tab = s_tab[["C_a", "rule", "threshold", "alerts", "alert_rate_%", "tp", "fp", "fn", "precision", "recall",
                   "f1", "cost", "savings"]]
    piv = sens.pivot_table(index=["model", "C_a"], columns="rule", values="savings").round(3).reset_index()
    piv = piv[["model", "C_a", "max_f1", "cost_global", "cost_amount_aware", "oracle"]]
    fe = final_eval
    text = [
        f"# Final model: {ds_name}", "",
        f"XGBoost {b['best_params']}, natural class ratio, refit on the whole train period (as step 6). "
        f"Decision rule: alert if score ≥ {thr:.4f}, the threshold minimising the OOF cost at C_a = {C_A_MAIN:g} "
        f"(missed fraud = its amount, alert = C_a). Refit vs saved step-6 test scores: max |diff| = {max_diff:.1e}.", "",
        f"Test: PR-AUC {fe['pr_auc']:.3f}, ROC-AUC {fe['roc_auc']:.3f}, alerts {fe['alerts']:,} ({100 * fe['alert_rate']:.2f}%), "
        f"TP {fe['tp']}, FP {fe['fp']}, FN {fe['fn']}, precision {fe['precision']:.3f}, recall {fe['recall']:.3f}, "
        f"F1 {fe['f1']:.3f}, MCC {fe['mcc']:.3f}, cost {fe['cost']:,.0f}, savings {fe['savings']:.3f} "
        f"(max-F1 rule: F1 {f1_eval['f1']:.3f}, savings {f1_eval['savings']:.3f}).", "",
        "## Cost sensitivity (final model)", "", md_table(s_tab), "",
        "## Savings by rule, all checked models", "", md_table(piv), "",
        "Stability checks:", "", *[f"- {c}" for c in checks], "",
        "## Drift of the cost-optimal threshold (final model)", "",
        "Per-fold OOF cost-optimal thresholds, the pooled OOF threshold used, and the test-optimal one:", "",
        md_table(fold_thr.round(4)), "",
        "## Feature importance", "",
        "SHAP = exact TreeSHAP (log-odds); permutation = drop in test PR-AUC when the group is shuffled "
        f"({N_PERM_REPEATS} repeats, base {base_pr:.3f}); gain_share = XGBoost total gain share.", "",
        md_table(imp.head(20).round(4)), "",
    ]
    text += ["`oracle` = best single score threshold on test (reference only; an upper bound for score-threshold "
             f"rules, not for the amount-aware rule). Rule choice: a-priori (cost objective, C_a = {C_A_MAIN:g} assumed); "
             "the step-7b test comparison only confirms it post hoc.", ""]
    if hist_share:
        what = "8 per-card" if ds_name == "sparkov" else "7 destination-account"
        text += [f"Share of the {what} history features: " + ", ".join(f"{k} {v:.1%}" for k, v in hist_share.items()), ""]
    text += ["## Case studies (final rule)", "", md_table(cases), "",
             f"## The {N_LARGE_FN} largest-amount false negatives", "", md_table(large_fn), "",
             "## Profile of the confusion-matrix cells", "", md_table(profile), "",
             "## Mean SHAP, FN vs TP (what held the missed frauds back)", "", md_table(fn_vs_tp.head(12)), ""]
    (out / "summary.md").write_text("\n".join(text), encoding="utf-8")
    log(f"written {out}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["ulb", "sparkov", "paysim"])
    run(ap.parse_args().dataset)


if __name__ == "__main__":
    main()
