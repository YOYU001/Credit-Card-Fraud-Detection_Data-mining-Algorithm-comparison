"""Exploratory data analysis for ULB and Sparkov.

Writes tables (CSV/JSON), figures (PNG) and a markdown summary to results/eda/.
Also previews the planned time-based split and the TimeSeriesSplit folds
(fraud count and ratio per validation fold for n_splits = 3, 4, 5), which is
used to choose n_splits (each validation fold should hold >= 30 frauds).

Usage:
    python src/eda.py [--only ulb|sparkov]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit

import plot_style as ps

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "results" / "eda"

ULB_TEST_FRACTION = 0.20      # last 20% of the time range -> test
MIN_FRAUD_PER_FOLD = 30


# --------------------------------------------------------------------------- helpers
def fold_table(y_sorted: np.ndarray, splits=(3, 4, 5)) -> pd.DataFrame:
    """Fraud count/ratio of every TimeSeriesSplit validation fold (data already time-sorted)."""
    rows = []
    for k in splits:
        for i, (tr, va) in enumerate(TimeSeriesSplit(n_splits=k).split(y_sorted), start=1):
            rows.append({
                "n_splits": k, "fold": i,
                "train_rows": len(tr), "train_fraud": int(y_sorted[tr].sum()),
                "val_rows": len(va), "val_fraud": int(y_sorted[va].sum()),
                "val_fraud_ratio_pct": round(100 * y_sorted[va].mean(), 4),
            })
    df = pd.DataFrame(rows)
    df["enough_fraud"] = df["val_fraud"] >= MIN_FRAUD_PER_FOLD
    return df


def class_split_summary(y: pd.Series) -> dict:
    return {"rows": int(len(y)), "fraud": int(y.sum()), "legit": int((y == 0).sum()),
            "fraud_ratio_pct": round(100 * float(y.mean()), 4)}


def amount_hist(ax, amount: pd.Series, y: pd.Series, title: str) -> None:
    bins = np.logspace(np.log10(max(amount[amount > 0].min(), 0.01)), np.log10(amount.max()), 50)
    for label, color, name in ((0, ps.LEGIT, "Legitimate"), (1, ps.FRAUD, "Fraud")):
        ax.hist(amount[(y == label) & (amount > 0)], bins=bins, density=True, histtype="step",
                linewidth=2, color=color, label=name)
    ax.set_xscale("log")
    ax.set_xlabel("Transaction amount (log scale; amount = 0 excluded)")
    ax.set_ylabel("Density")
    ax.set_title(title)
    ax.legend()


def fold_plot(ax, folds: pd.DataFrame, k: int, title: str) -> None:
    f = folds[folds["n_splits"] == k]
    bars = ax.bar(f["fold"].astype(str), f["val_fraud"], color=ps.FRAUD, width=0.55)
    ax.axhline(MIN_FRAUD_PER_FOLD, color=ps.INK_2, linewidth=1, linestyle="--",
               label=f"minimum {MIN_FRAUD_PER_FOLD} frauds per fold")
    ax.legend(loc="upper left", fontsize=8)
    for b, (_, r) in zip(bars, f.iterrows()):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height(), f"{r.val_fraud}\n({r.val_fraud_ratio_pct:.2f}%)",
                ha="center", va="bottom", fontsize=8, color=ps.INK)
    ax.set_xlabel(f"Validation fold (TimeSeriesSplit, n_splits={k})")
    ax.set_ylabel("Frauds in validation fold")
    ax.set_title(title)
    ax.margins(y=0.25)


# --------------------------------------------------------------------------- ULB
def eda_ulb() -> dict:
    df = pd.read_parquet(DATA / "ulb" / "creditcard.parquet").sort_values("Time", kind="stable")
    out = OUT / "ulb"
    y = df["Class"]

    cutoff = df["Time"].min() + (1 - ULB_TEST_FRACTION) * (df["Time"].max() - df["Time"].min())
    train, test = df[df["Time"] <= cutoff], df[df["Time"] > cutoff]

    s = {
        "shape": list(df.shape),
        "missing_values": int(df.isna().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "time_span_hours": round(float(df["Time"].max() - df["Time"].min()) / 3600, 2),
        "all": class_split_summary(y),
        "split_cutoff_seconds": float(cutoff),
        "train": class_split_summary(train["Class"]),
        "test": class_split_summary(test["Class"]),
        "amount_by_class": df.groupby("Class")["Amount"].describe().round(2).to_dict(orient="index"),
    }

    out.mkdir(parents=True, exist_ok=True)
    # Train part only: this table may guide feature choices, so it must not see the test period.
    corr = train.drop(columns="Class").corrwith(train["Class"]).sort_values(key=np.abs, ascending=False)
    corr.rename("corr_with_class").to_csv(out / "feature_corr_with_class.csv")
    s["top_corr_features"] = corr.head(8).round(3).to_dict()

    folds = fold_table(train["Class"].to_numpy())
    folds.to_csv(out / "timeseries_folds.csv", index=False)

    # Figures
    ps.apply()
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5.5, 3.2))
    amount_hist(ax, df["Amount"], y, "ULB: amount distribution by class")
    ps.save(fig, out / "amount_by_class.png")

    hour = (df["Time"] // 3600).astype(int)
    rate = df.groupby(hour)["Class"].mean() * 100
    fig, ax = plt.subplots(figsize=(6.5, 3.0))
    ax.plot(rate.index, rate.values, color=ps.FRAUD, marker="o", markersize=3)
    ax.axvline(cutoff / 3600, color=ps.INK_2, linewidth=1, linestyle="--")
    ax.text(cutoff / 3600, ax.get_ylim()[1], " train | test", va="top", color=ps.INK_2, fontsize=8)
    ax.set_xlabel("Hours since first transaction")
    ax.set_ylabel("Fraud rate (%)")
    ax.set_title("ULB: fraud rate per hour over the 2 days")
    ps.save(fig, out / "fraud_rate_by_hour.png")

    top = corr.head(10)[::-1]
    fig, ax = plt.subplots(figsize=(5.0, 3.2))
    ax.barh(top.index, top.values, color=[ps.FRAUD if v > 0 else ps.LEGIT for v in top.values], height=0.6)
    ax.axvline(0, color=ps.AXIS, linewidth=0.8)
    ax.set_xlabel("Pearson correlation with Class (orange = positive, blue = negative)")
    ax.set_title("ULB (train part): 10 features most correlated with fraud")
    ps.save(fig, out / "top_feature_corr.png")

    fig, ax = plt.subplots(figsize=(5.0, 3.0))
    fold_plot(ax, folds, 5, "ULB: frauds per validation fold")
    ps.save(fig, out / "timeseries_folds.png")

    (out / "summary.json").write_text(json.dumps(s, indent=2))
    return {"summary": s, "folds": folds}


# --------------------------------------------------------------------------- Sparkov
def eda_sparkov() -> dict:
    tr = pd.read_parquet(DATA / "sparkov" / "fraudTrain.parquet").assign(source_split="train")
    te = pd.read_parquet(DATA / "sparkov" / "fraudTest.parquet").assign(source_split="test")
    df = pd.concat([tr, te], ignore_index=True)
    raw_columns = [c for c in df.columns if c != "source_split"]
    df["ts"] = pd.to_datetime(df["trans_date_trans_time"])
    df = df.sort_values("ts", kind="stable").reset_index(drop=True)
    out = OUT / "sparkov"
    out.mkdir(parents=True, exist_ok=True)
    y = df["is_fraud"]

    # unix_time and trans_date_trans_time should give the same ordering (sanity check).
    order_agree = float(df["unix_time"].diff().dropna().ge(0).mean())
    unix_offset_days = sorted(((df["unix_time"] - (df["ts"] - pd.Timestamp("1970-01-01")).dt.total_seconds())
                               / 86400).round(3).unique().tolist())
    # Walk each card's transactions in true time order and count steps where unix_time goes backwards.
    order = np.lexsort((df["ts"].to_numpy(), df["cc_num"].to_numpy()))
    card_sorted, unix_sorted = df["cc_num"].to_numpy()[order], df["unix_time"].to_numpy()[order]
    same_card = card_sorted[1:] == card_sorted[:-1]
    card_order_inversions = int((same_card & (np.diff(unix_sorted) < 0)).sum())
    same_second_ties = int(df.duplicated(["cc_num", "ts"]).sum())
    age = ((df["ts"] - pd.to_datetime(df["dob"])).dt.days / 365.25).astype(int)

    s = {
        "shape": [len(df), len(raw_columns)],
        "columns": raw_columns,
        "missing_values": int(df.drop(columns=["ts", "source_split"]).isna().sum().sum()),
        "duplicate_trans_num": int(df["trans_num"].duplicated().sum()),
        "n_cards": int(df["cc_num"].nunique()),
        "n_merchants": int(df["merchant"].nunique()),
        "n_categories": int(df["category"].nunique()),
        "n_states": int(df["state"].nunique()),
        "date_range": {k: [str(g["ts"].min()), str(g["ts"].max())] for k, g in df.groupby("source_split")},
        "unix_time_order_agreement": round(order_agree, 6),
        "unix_time_offset_days": unix_offset_days,
        "unix_time_backward_steps_within_card": card_order_inversions,
        "same_second_ties_within_card": same_second_ties,
        "all": class_split_summary(y),
        "train": class_split_summary(df.loc[df["source_split"] == "train", "is_fraud"]),
        "test": class_split_summary(df.loc[df["source_split"] == "test", "is_fraud"]),
        "amount_by_class": df.groupby("is_fraud")["amt"].describe().round(2).to_dict(orient="index"),
        "age_range": [int(age.min()), int(age.max())],
        "test_cards_seen_in_train_pct": round(100 * float(
            df.loc[df["source_split"] == "test", "cc_num"].drop_duplicates()
            .isin(set(df.loc[df["source_split"] == "train", "cc_num"])).mean()), 2),
    }

    by_cat = df.groupby("category")["is_fraud"].agg(["count", "sum", "mean"]).rename(
        columns={"count": "rows", "sum": "fraud", "mean": "fraud_rate"}).sort_values("fraud_rate", ascending=False)
    by_cat["fraud_rate_pct"] = (100 * by_cat.pop("fraud_rate")).round(3)
    by_cat.to_csv(out / "fraud_by_category.csv")

    hour_rate = df.groupby(df["ts"].dt.hour.rename("hour"))["is_fraud"].mean() * 100
    hour_rate.rename("fraud_rate_pct").to_csv(out / "fraud_by_hour.csv")

    month = df["ts"].dt.to_period("M").rename("month")
    month_tbl = df.groupby(month).agg(rows=("is_fraud", "size"), fraud=("is_fraud", "sum"))
    month_tbl["fraud_rate_pct"] = (100 * month_tbl["fraud"] / month_tbl["rows"]).round(3)
    month_tbl.to_csv(out / "fraud_by_month.csv")

    age_bins = pd.cut(age, [0, 25, 35, 45, 55, 65, 75, 120], right=False,
                      labels=["<25", "25-34", "35-44", "45-54", "55-64", "65-74", "75+"])
    age_bins = age_bins.rename("age_group")
    age_tbl = df.groupby(age_bins, observed=True)["is_fraud"].agg(rows="size", fraud="sum")
    age_tbl["fraud_rate_pct"] = (100 * age_tbl["fraud"] / age_tbl["rows"]).round(3)
    age_tbl.to_csv(out / "fraud_by_age.csv")

    train_y = df.loc[df["source_split"] == "train", "is_fraud"].to_numpy()
    folds = fold_table(train_y)
    folds.to_csv(out / "timeseries_folds.csv", index=False)

    # Figures
    ps.apply()
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5.5, 3.2))
    amount_hist(ax, df["amt"], y, "Sparkov: amount distribution by class")
    ps.save(fig, out / "amount_by_class.png")

    c = by_cat["fraud_rate_pct"][::-1]
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    ax.barh(c.index, c.values, color=ps.FRAUD, height=0.6)
    for i, v in enumerate(c.values):
        ax.text(v, i, f" {v:.2f}%", va="center", fontsize=8, color=ps.INK)
    ax.set_xlabel("Fraud rate (%)")
    ax.set_title("Sparkov: fraud rate by merchant category")
    ax.margins(x=0.15)
    ps.save(fig, out / "fraud_by_category.png")

    fig, ax = plt.subplots(figsize=(5.5, 3.0))
    ax.bar(hour_rate.index, hour_rate.values, color=ps.FRAUD, width=0.7)
    ax.set_xticks(range(0, 24, 2))
    ax.set_xlabel("Hour of day")
    ax.set_ylabel("Fraud rate (%)")
    ax.set_title("Sparkov: fraud rate by hour of day")
    ps.save(fig, out / "fraud_by_hour.png")

    fig, ax = plt.subplots(figsize=(6.5, 3.0))
    x = month_tbl.index.to_timestamp()
    ax.plot(x, month_tbl["fraud_rate_pct"], color=ps.FRAUD, marker="o", markersize=4)
    boundary = df.loc[df["source_split"] == "test", "ts"].min()
    ax.axvline(boundary, color=ps.INK_2, linewidth=1, linestyle="--")
    ax.text(boundary, ax.get_ylim()[1], " train | test", va="top", color=ps.INK_2, fontsize=8)
    ax.set_ylabel("Fraud rate (%)")
    ax.set_title("Sparkov: monthly fraud rate (drift over time)")
    ps.save(fig, out / "fraud_by_month.png")

    fig, ax = plt.subplots(figsize=(5.0, 3.0))
    ax.bar(age_tbl.index.astype(str), age_tbl["fraud_rate_pct"], color=ps.FRAUD, width=0.6)
    ax.set_xlabel("Card holder age at transaction")
    ax.set_ylabel("Fraud rate (%)")
    ax.set_title("Sparkov: fraud rate by age group")
    ps.save(fig, out / "fraud_by_age.png")

    fig, ax = plt.subplots(figsize=(5.0, 3.0))
    fold_plot(ax, folds, 5, "Sparkov: frauds per validation fold")
    ps.save(fig, out / "timeseries_folds.png")

    (out / "summary.json").write_text(json.dumps(s, indent=2, default=str))
    return {"summary": s, "folds": folds, "by_cat": by_cat, "hour": hour_rate, "month": month_tbl, "age": age_tbl}


# --------------------------------------------------------------------------- report
def df_md(df: pd.DataFrame) -> str:
    """DataFrame -> markdown table without needing the `tabulate` package."""
    df = df.reset_index()
    head = "| " + " | ".join(map(str, df.columns)) + " |"
    sep = "|" + "---|" * len(df.columns)
    body = ["| " + " | ".join(map(str, r)) + " |" for r in df.itertuples(index=False)]
    return "\n".join([head, sep, *body])


def fold_md(folds: pd.DataFrame) -> str:
    lines = ["| n_splits | fold | train rows | val rows | val frauds | val fraud % | >= 30 frauds |",
             "|---|---|---|---|---|---|---|"]
    for r in folds.itertuples():
        lines.append(f"| {r.n_splits} | {r.fold} | {r.train_rows:,} | {r.val_rows:,} | {r.val_fraud} | "
                     f"{r.val_fraud_ratio_pct:.3f} | {'yes' if r.enough_fraud else '**no**'} |")
    return "\n".join(lines)


HEADER = ["Generated by `src/eda.py`. Figures and CSV tables are in the same folder.", ""]
FOLD_NOTE = ("TimeSeriesSplit cuts by row count, so a few rows sharing the same timestamp can fall on both sides "
             "of a fold boundary; this affects only a handful of rows and no fraud counts.")


def write_markdown(ulb: dict | None, spk: dict | None) -> None:
    """One summary file per dataset, so `--only` never erases the other dataset's summary."""
    if ulb:
        s = ulb["summary"]
        md = ["# EDA summary: ULB (real, 2013)", "", *HEADER,
               f"- Rows × columns: {s['shape'][0]:,} × {s['shape'][1]}; missing values: {s['missing_values']}; "
               f"duplicate rows: {s['duplicate_rows']:,}",
               f"- Time span: {s['time_span_hours']} hours",
               f"- Fraud: {s['all']['fraud']} / {s['all']['rows']:,} = {s['all']['fraud_ratio_pct']}%",
               f"- Time split (first 80% of time range = train): train {s['train']['rows']:,} rows, "
               f"{s['train']['fraud']} fraud ({s['train']['fraud_ratio_pct']}%); test {s['test']['rows']:,} rows, "
               f"{s['test']['fraud']} fraud ({s['test']['fraud_ratio_pct']}%)",
               f"- Amount (full data, descriptive only), legit: median {s['amount_by_class'][0]['50%']}, "
               f"mean {s['amount_by_class'][0]['mean']}; "
               f"fraud: median {s['amount_by_class'][1]['50%']}, mean {s['amount_by_class'][1]['mean']}",
               f"- Top correlated features with Class (train part only): {s['top_corr_features']}", "",
               "## TimeSeriesSplit folds on the train part", "", fold_md(ulb["folds"]), "", FOLD_NOTE, ""]
        (OUT / "ulb" / "eda_summary.md").write_text("\n".join(md), encoding="utf-8")
    if spk:
        s = spk["summary"]
        md = ["# EDA summary: Sparkov (simulated, 2019–2020)", "", *HEADER,
               f"- Rows × columns: {s['shape'][0]:,} × {s['shape'][1]}; missing values: {s['missing_values']}; "
               f"duplicate trans_num: {s['duplicate_trans_num']}",
               f"- Cards: {s['n_cards']:,}; merchants: {s['n_merchants']:,}; categories: {s['n_categories']}; "
               f"states: {s['n_states']}; card holder age {s['age_range'][0]}–{s['age_range'][1]}",
               f"- Date range: {s['date_range']}",
               f"- `unix_time` = `trans_date_trans_time` shifted by {s['unix_time_offset_days']} days; walking each "
               f"card in true time order, `unix_time` steps backwards {s['unix_time_backward_steps_within_card']:,} "
               f"times, so `trans_date_trans_time` is the time column. Same-second transactions within a card: "
               f"{s['same_second_ties_within_card']}",
               f"- Fraud: {s['all']['fraud']:,} / {s['all']['rows']:,} = {s['all']['fraud_ratio_pct']}%; "
               f"train {s['train']['fraud_ratio_pct']}%, test {s['test']['fraud_ratio_pct']}%",
               f"- Test-period cards also seen in train: {s['test_cards_seen_in_train_pct']}%",
               f"- Amount (full data, descriptive only), legit: median {s['amount_by_class'][0]['50%']}, "
               f"mean {s['amount_by_class'][0]['mean']}; "
               f"fraud: median {s['amount_by_class'][1]['50%']}, mean {s['amount_by_class'][1]['mean']}", "",
               "> The breakdowns below use the full data (train + test periods) and are **descriptive only**. "
               "Feature design must not be tuned on them; use train-period statistics for any modelling choice.", "",
               "## Fraud rate by category", "", df_md(spk["by_cat"]), "",
               "## Fraud rate by age group", "", df_md(spk["age"]), "",
               "## Fraud rate by hour of day (%)", "", df_md(spk["hour"].round(3).to_frame("fraud_rate_pct")), "",
               "## Monthly fraud rate", "", df_md(spk["month"]), "",
               "## TimeSeriesSplit folds on the train part", "", fold_md(spk["folds"]), "", FOLD_NOTE, ""]
        (OUT / "sparkov" / "eda_summary.md").write_text("\n".join(md), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", choices=["ulb", "sparkov"])
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    ulb = eda_ulb() if args.only in (None, "ulb") else None
    spk = eda_sparkov() if args.only in (None, "sparkov") else None
    write_markdown(ulb, spk)
    print(f"EDA written to {OUT}")


if __name__ == "__main__":
    main()
