"""Step 10 EDA for PaySim (Kaggle ealaxi/paysim1, simulated mobile-money transactions, 30 days).

Writes tables, figures and a markdown summary to results/eda/paysim/. Also previews the planned split
(TRANSFER + CASH_OUT only; time-ordered cut at 80% of those rows, on a whole `step`) and the
TimeSeriesSplit folds on the train part.

Facts this EDA checks, because they drive the design (see Progress.md, step 10):
- Fraud occurs only in TRANSFER and CASH_OUT.
- `step` = hour since the start of the simulation (1..743); volume is very uneven over time.
- The balance columns (oldbalanceOrg, newbalanceOrig, oldbalanceDest, newbalanceDest) almost reveal the
  label (the dataset note says detected frauds are cancelled and these columns must not be used).
- `isFlaggedFraud` is a simulator rule (16 rows), not an observed attribute.
- Account ids: origin accounts almost never repeat; destination accounts do (history features possible).

Usage: python src/eda_paysim.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import plot_style as ps
from eda import class_split_summary, fold_plot, fold_table
from preprocess import PAYSIM_FRAUD_TYPES as FRAUD_TYPES
from preprocess import paysim_split_step as split_step

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "results" / "eda" / "paysim"
BALANCES = ["oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest"]


def df_md(d: pd.DataFrame) -> str:
    d = d.reset_index()
    return "\n".join(["| " + " | ".join(map(str, d.columns)) + " |", "|" + "---|" * len(d.columns)]
                     + ["| " + " | ".join(map(str, r)) + " |" for r in d.itertuples(index=False)])


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    ps.apply()
    df = pd.read_parquet(DATA / "paysim" / "paysim.parquet")
    if not df["step"].is_monotonic_increasing:
        df = df.sort_values("step", kind="stable").reset_index(drop=True)
    y = df["isFraud"]

    by_type = df.groupby("type")["isFraud"].agg(rows="size", fraud="sum")
    by_type["fraud_rate_pct"] = (100 * by_type["fraud"] / by_type["rows"]).round(4)
    by_type.to_csv(OUT / "fraud_by_type.csv")

    tc = df[df["type"].isin(FRAUD_TYPES)].reset_index(drop=True)
    cut = split_step(tc["step"])
    tr, te = tc[tc["step"] <= cut], tc[tc["step"] > cut]
    # whole data split at the same step: fraud only in TRANSFER/CASH_OUT also in the train period?
    tr_all = df[df["step"] <= cut]
    fraud_types_train = sorted(tr_all.loc[tr_all["isFraud"] == 1, "type"].unique().tolist())

    # balance artifacts (descriptive; they are the reason the columns are dropped)
    f = tc["isFraud"] == 1
    err_orig = (tc["oldbalanceOrg"] - tc["amount"] - tc["newbalanceOrig"]).abs() < 0.01
    dest_zero = (tc["oldbalanceDest"] == 0) & (tc["newbalanceDest"] == 0)
    empties = (tc["amount"] == tc["oldbalanceOrg"])
    balance = pd.DataFrame({
        "legit": [err_orig[~f].mean(), empties[~f].mean(), dest_zero[~f].mean()],
        "fraud": [err_orig[f].mean(), empties[f].mean(), dest_zero[f].mean()]},
        index=["origin balance adds up (old - amount = new)", "amount = full origin balance",
               "destination balances both 0"]).mul(100).round(2)
    balance.to_csv(OUT / "balance_artifacts.csv")

    # account ids
    orig_rep = int((df["nameOrig"].value_counts() > 1).sum())
    first_dest_step = df.groupby("nameDest")["step"].transform("min")
    dest_seen_before = tc.assign(seen=(first_dest_step.loc[df["type"].isin(FRAUD_TYPES)].to_numpy() < tc["step"]))
    dest_hist = dest_seen_before.groupby("isFraud")["seen"].mean().mul(100).round(2)

    # time patterns (train period only for anything that may guide modelling)
    per_step = tc.groupby("step")["isFraud"].agg(rows="size", fraud="sum")
    hour = (tr["step"] % 24).rename("hour_of_day")
    hour_rate = tr.groupby(hour)["isFraud"].agg(rows="size", fraud="sum")
    hour_rate["fraud_rate_pct"] = (100 * hour_rate["fraud"] / hour_rate["rows"]).round(3)
    hour_rate.to_csv(OUT / "fraud_by_hour_train.csv")

    folds = fold_table(tr["isFraud"].to_numpy())
    folds.to_csv(OUT / "timeseries_folds.csv", index=False)

    s = {
        "shape": list(df.shape), "columns": list(df.columns),
        "missing_values": int(df.isna().sum().sum()),
        "steps": [int(df["step"].min()), int(df["step"].max())],
        "all": class_split_summary(y),
        "flagged_fraud_rows": int(df["isFlaggedFraud"].sum()),
        "flagged_and_fraud": int(df.loc[df["isFlaggedFraud"] == 1, "isFraud"].sum()),
        "transfer_cashout": class_split_summary(tc["isFraud"]),
        "fraud_types_in_train_period": fraud_types_train,
        "split_last_train_step": cut,
        "train": {**class_split_summary(tr["isFraud"]), "steps": [int(tr["step"].min()), int(tr["step"].max())]},
        "test": {**class_split_summary(te["isFraud"]), "steps": [int(te["step"].min()), int(te["step"].max())]},
        "split_if_80pct_time": {"last_train_step": int(1 + 0.8 * 742),
                                "test": class_split_summary(tc.loc[tc["step"] > int(1 + 0.8 * 742), "isFraud"])},
        "orig_accounts_repeating": orig_rep, "orig_accounts": int(df["nameOrig"].nunique()),
        "dest_accounts": int(df["nameDest"].nunique()),
        "tc_dest_prefix": sorted(tc["nameDest"].str[0].unique().tolist()),
        "tc_dest_seen_in_earlier_step_pct": {"legit": float(dest_hist.get(0, np.nan)),
                                             "fraud": float(dest_hist.get(1, np.nan))},
        "amount_by_class_tc": tc.groupby("isFraud")["amount"].describe().round(2).to_dict(orient="index"),
        "fraud_amount_at_cap_1e7_pct": round(100 * float((tc.loc[f, "amount"] == 1e7).mean()), 2),
    }
    (OUT / "eda_paysim.json").write_text(json.dumps(s, indent=2))

    # figures
    fig, ax = plt.subplots(2, 1, figsize=(10, 5.5), sharex=True)
    ax[0].plot(per_step.index, per_step["rows"] - per_step["fraud"], color=ps.LEGIT, lw=1.2)
    ax[0].set_ylabel("Legit rows / step")
    ax[0].set_title("PaySim TRANSFER + CASH_OUT over time (step = 1 hour)")
    ax[1].plot(per_step.index, per_step["fraud"], color=ps.FRAUD, lw=1.2)
    ax[1].set_ylabel("Frauds / step")
    ax[1].set_xlabel("step (hour since start)")
    for a in ax:
        a.axvline(cut + 0.5, color=ps.INK_2, ls="--", lw=1)
        a.grid(axis="y", color=ps.GRID)
    ax[0].text(cut + 5, ax[0].get_ylim()[1] * 0.85, f"train | test (cut after step {cut})", fontsize=8, color=ps.INK_2)
    ps.save(fig, OUT / "volume_over_time.png")

    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    # density over log10(amount) (equal-width bins in log space; the shared amount_hist uses a linear density)
    la = np.log10(tr["amount"].clip(lower=0.01))
    bins = np.linspace(la.min(), la.max(), 50)
    for lab, col, name in ((0, ps.LEGIT, "Legitimate"), (1, ps.FRAUD, "Fraud")):
        ax[0].hist(la[tr["isFraud"] == lab], bins=bins, density=True, histtype="step", lw=2, color=col, label=name)
    ax[0].set_xlabel("log10(amount)")
    ax[0].set_ylabel("Density")
    ax[0].set_title("Amount, train period (TRANSFER + CASH_OUT)")
    ax[0].legend()
    ax[1].bar(hour_rate.index, hour_rate["fraud_rate_pct"], color=ps.FRAUD, width=0.7)
    ax[1].set_xlabel("hour of day (step mod 24)")
    ax[1].set_ylabel("Fraud rate (%)")
    ax[1].set_title("Fraud rate by hour, train period")
    fold_plot(ax[2], folds, 5, "TimeSeriesSplit(5) on train")
    ps.save(fig, OUT / "eda_paysim.png")

    md = ["# EDA summary: PaySim (simulated mobile money, 30 days)", "",
          f"- Rows × columns: {s['shape'][0]:,} × {s['shape'][1]}; missing values: {s['missing_values']}; "
          f"steps {s['steps'][0]}–{s['steps'][1]} (1 step = 1 hour)",
          f"- Fraud: {s['all']['fraud']:,} / {s['all']['rows']:,} = {s['all']['fraud_ratio_pct']}%",
          f"- Fraud only in TRANSFER and CASH_OUT (also in the train period: {fraud_types_train}). "
          f"Modelling set = those two types: {s['transfer_cashout']['rows']:,} rows, "
          f"{s['transfer_cashout']['fraud_ratio_pct']}% fraud",
          f"- isFlaggedFraud: {s['flagged_fraud_rows']} rows (all fraud): a simulator rule, not used",
          f"- Split: time order, cut after step {cut} (80% of the modelling rows). "
          f"Train steps {s['train']['steps']}: {s['train']['rows']:,} rows, {s['train']['fraud']:,} frauds "
          f"({s['train']['fraud_ratio_pct']}%); test steps {s['test']['steps']}: {s['test']['rows']:,} rows, "
          f"{s['test']['fraud']:,} frauds ({s['test']['fraud_ratio_pct']}%)",
          f"- Alternative (80% of the time range, cut after step {s['split_if_80pct_time']['last_train_step']}) "
          f"would leave {s['split_if_80pct_time']['test']['rows']:,} test rows at "
          f"{s['split_if_80pct_time']['test']['fraud_ratio_pct']}% fraud: legit volume collapses late in the month "
          "while frauds per step stay flat (figure `volume_over_time.png`)",
          f"- Origin accounts repeating: {orig_rep:,} of {s['orig_accounts']:,} (no origin history possible); "
          f"destination accounts: {s['dest_accounts']:,}; TRANSFER/CASH_OUT destinations seen in an earlier step: "
          f"legit {s['tc_dest_seen_in_earlier_step_pct']['legit']}%, fraud {s['tc_dest_seen_in_earlier_step_pct']['fraud']}%",
          f"- Fraud amount capped at 10,000,000 in {s['fraud_amount_at_cap_1e7_pct']}% of frauds", "",
          "## Balance columns (why they are dropped)", "",
          "The dataset note says detected frauds are cancelled, so the balance columns must not be used. "
          "They nearly reveal the label (% of rows, TRANSFER + CASH_OUT, full data, descriptive):", "",
          df_md(balance), "",
          "## Fraud by type (full data)", "", df_md(by_type), "",
          "## TimeSeriesSplit folds on the train part", "",
          df_md(folds.set_index(["n_splits", "fold"])), ""]
    (OUT / "eda_summary.md").write_text("\n".join(md), encoding="utf-8")
    print(f"EDA written to {OUT}")


if __name__ == "__main__":
    main()
