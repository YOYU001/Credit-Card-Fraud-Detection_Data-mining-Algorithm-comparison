"""Step 7c (labelled bonus experiment): how much does shuffling inflate the CV score on Sparkov?

This is the ONLY place the project shuffles time-ordered data (AGENTS.md §4.2). Its purpose is
to quantify the optimism of a shuffled CV, not to select anything.

Schemes on the Sparkov train period (models LR, RF, XGBoost, MLP at their step-6 best params):
    tss               TimeSeriesSplit (step-6 result, read from results/baselines)
    shuffled          StratifiedKFold(5, shuffle=True): random rows, future rows in training
    shuffled_grouped  StratifiedGroupKFold(5, shuffle=True) with groups = card (cc_num): still
                      shuffled in time, but every card is in exactly one fold, so other
                      transactions of the same card (e.g. the rest of a fraud burst) are never
                      in training. Separates "future data" from "same-card leakage".
Locked test score (step 6) is the reference for the inflation ("x - test"). Caveat: the
5-fold shuffled CVs train on 80% of the period in every fold, while TimeSeriesSplit folds train
on 1/6 ... 5/6 of it (mean 50%), so "shuffled - TSS mean" also contains a training-size effect.
The report therefore also shows the last TSS fold (5/6 of the period, closest in size).

Usage:
    python src/cv_shuffle.py [--models lr,rf,xgb,mlp] [--force]
    python src/cv_shuffle.py --report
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
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
from baselines import build_baseline  # noqa: E402
from common import N_SPLITS, PROC, RESULTS, SEED, load_dataset  # noqa: E402
from models import MODELS  # noqa: E402
from runner import FOLD_JOBS, cross_validate, log  # noqa: E402

DS = "sparkov"
KEYS = ["lr", "rf", "xgb", "mlp"]
SCHEMES = ["shuffled", "shuffled_grouped"]
LABELS = {"tss": "TimeSeriesSplit", "tss_last": "TSS last fold (5/6 of period)", "shuffled": "Shuffled StratifiedKFold",
          "shuffled_grouped": "Shuffled, grouped by card", "test": "Locked test"}
OUT = RESULTS / "cv_shuffle" / DS


def baseline_json(key):
    return json.loads((RESULTS / "baselines" / DS / "models" / f"{key}.json").read_text())


def make_folds(scheme, y, cards):
    if scheme == "shuffled":
        return list(StratifiedKFold(N_SPLITS, shuffle=True, random_state=SEED).split(np.zeros(len(y)), y))
    return list(StratifiedGroupKFold(N_SPLITS, shuffle=True, random_state=SEED).split(np.zeros(len(y)), y, cards))


def protocol(key, scheme, params, folds, data_sha1) -> dict:
    return json.loads(json.dumps({"model": key, "scheme": scheme, "params": params, "seed": SEED,
                                  "max_train": MODELS[key].max_train.get(DS), "data_sha1": data_sha1,
                                  "folds_sha1": hashlib.sha1(np.concatenate([va for _, va in folds]).tobytes()).hexdigest()}))


def run(keys, force) -> None:
    ds = load_dataset(DS)
    h = hashlib.sha1()
    for a in (ds.X_train, ds.y_train):
        h.update(np.ascontiguousarray(a).tobytes())
    data_sha1 = h.hexdigest()
    cards = pd.read_parquet(PROC / f"{DS}_train.parquet", columns=["cc_num"])["cc_num"].to_numpy()
    if len(cards) != len(ds.y_train):
        raise ValueError("cc_num and training rows are not aligned")
    (OUT / "models").mkdir(parents=True, exist_ok=True)
    for scheme in SCHEMES:
        folds = make_folds(scheme, ds.y_train, cards)
        fold_info = [{"fold": i + 1, "train_rows": len(tr), "val_rows": len(va),
                      "val_frauds": int(ds.y_train[va].sum()),
                      "val_cards_also_in_train": int(np.isin(np.unique(cards[va]), cards[tr]).sum()),
                      "val_cards": int(len(np.unique(cards[va])))} for i, (tr, va) in enumerate(folds)]
        for key in keys:
            path = OUT / "models" / f"{key}__{scheme}.json"
            params = baseline_json(key)["best_params"]
            prot = protocol(key, scheme, params, folds, data_sha1)
            if path.exists() and not force and json.loads(path.read_text()).get("protocol") == prot:
                log(f"skip {key}/{scheme} (done with the same protocol; --force to redo)")
                continue
            t0 = time.time()
            cv = cross_validate(build_baseline, (key, params), MODELS[key].max_train.get(DS), ds.X_train,
                                ds.y_train, folds, FOLD_JOBS if MODELS[key].parallel_folds else 1)
            res = {"model": key, "scheme": scheme, "protocol": prot, "params": params, "seed": SEED, "fold_info": fold_info,
                   "cv_pr_auc_mean": cv["cv_pr_auc_mean"], "cv_pr_auc_std": cv["cv_pr_auc_std"], "folds": cv["folds"]}
            path.write_text(json.dumps(res, indent=2))
            log(f"{key}/{scheme}: CV PR-AUC {cv['cv_pr_auc_mean']:.4f} ± {cv['cv_pr_auc_std']:.4f} "
                f"({time.time() - t0:.0f}s)")


def report() -> None:
    import matplotlib.pyplot as plt

    import plot_style as ps
    rows, pts = [], []
    for key in KEYS:
        b = baseline_json(key)
        best_folds = next(c for c in b["configs"] if c["params"] == b["best_params"])["folds"]
        vals = {"tss": (b["cv_pr_auc_mean"], b["cv_pr_auc_std"]), "tss_last": (best_folds[-1]["pr_auc"], None),
                "test": (b["test"]["pr_auc"], None)}
        for s in SCHEMES:
            p = OUT / "models" / f"{key}__{s}.json"
            if p.exists():
                r = json.loads(p.read_text())
                vals[s] = (r["cv_pr_auc_mean"], r["cv_pr_auc_std"])
        test = vals["test"][0]
        row = {"model": MODELS[key].label}
        for s in ["tss", "tss_last"] + SCHEMES:
            if s in vals:
                m, sd = vals[s]
                row[LABELS[s]] = f"{m:.3f}" + (f" ± {sd:.3f}" if sd is not None else "")
                row[f"{s} − test"] = f"{m - test:+.3f}"
        row["Locked test"] = f"{test:.3f}"
        rows.append(row)
        pts.append((key, vals))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "summary.csv", index=False)
    info = {s: json.loads((OUT / "models" / f"{KEYS[0]}__{s}.json").read_text())["fold_info"]
            for s in SCHEMES if (OUT / "models" / f"{KEYS[0]}__{s}.json").exists()}
    cols = list(df.columns)
    md = ["# Shuffled CV vs TimeSeriesSplit (Sparkov, labelled bonus experiment)", "",
          "Same models and hyperparameters (step-6 best). CV PR-AUC mean ± std over 5 folds; "
          "'x − test' = optimism of that CV relative to the locked test score (the main measure). "
          "Shuffled folds train on 80% of the period, TimeSeriesSplit folds on 1/6 … 5/6 (mean 50%), so a part of "
          "'shuffled − TSS mean' is a training-size effect; the TSS last fold (5/6) is the closest-size comparison. "
          "Hyperparameters were chosen with the TSS CV, which slightly favours the TSS columns.", "",
          "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    md += ["| " + " | ".join(str(v) for v in r) + " |" for r in df.itertuples(index=False)]
    for s, fi in info.items():
        md += ["", f"Folds of `{s}`: " + "; ".join(
            f"fold {f['fold']}: {f['val_frauds']} frauds, {f['val_cards_also_in_train']}/{f['val_cards']} "
            f"validation cards also in training" for f in fi)]
    (OUT / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    ps.apply()
    order = ["tss", "tss_last", "shuffled", "shuffled_grouped", "test"]
    fig, ax = plt.subplots(figsize=(6.4, 3.3))
    for si, s in enumerate(order):
        xs, ys, es = [], [], []
        for ki, (key, vals) in enumerate(pts):
            if s in vals:
                xs.append(vals[s][0])
                ys.append(ki + (si - (len(order) - 1) / 2) * 0.15)
                es.append(vals[s][1] or 0)
        ax.errorbar(xs, ys, xerr=es, fmt="D" if s == "test" else "o", ms=5, color=ps.SERIES[si], elinewidth=1,
                    capsize=0, label=LABELS[s])
    ax.set_yticks(range(len(pts)), [MODELS[k].label for k, _ in pts])
    ax.invert_yaxis()
    ax.set_xlabel("PR-AUC")
    ax.grid(axis="y", visible=False)
    ax.legend(fontsize=7, loc="lower left")
    ax.set_title("Sparkov: shuffled CV vs time-ordered CV vs locked test")
    ps.save(fig, OUT / "cv_shuffle.png")
    log(f"report written to {OUT}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=",".join(KEYS))
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.report:
        report()
    else:
        run([k for k in a.models.split(",") if k], a.force)


if __name__ == "__main__":
    main()
