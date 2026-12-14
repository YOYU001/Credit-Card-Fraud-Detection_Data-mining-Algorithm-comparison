"""Preprocessing and feature engineering for ULB and Sparkov.

Outputs (git-ignored, under data/processed/):
    ulb_train.parquet, ulb_test.parquet
    sparkov_train.parquet, sparkov_test.parquet
Each file holds the feature columns, the label column `y`, and the time column
`t` (used later for ordering / TimeSeriesSplit). The feature lists and a short
report go to results/preprocess/.

Rules (AGENTS.md):
- Time-based train/test split. Scaling, imputation, encoding and resampling are
  NOT done here; they live inside the model pipelines so they are fit on
  training folds only.
- Sparkov per-card history features use only strictly earlier transactions of
  the same card (time windows closed="left"; same-second rows are not "past"),
  and are computed by `sparkov_features`, which never receives the label.
- `trans_date_trans_time` is the time column; `unix_time` is not used.

Usage:
    python src/preprocess.py [--only ulb|sparkov]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
PROC = DATA / "processed"
OUT = ROOT / "results" / "preprocess"

ULB_TEST_FRACTION = 0.20
FAR_PAST = "36500D"          # "all history" window for strictly-earlier expanding stats
NO_HISTORY_GAP_S = 30 * 86400  # time-since-previous for a card's first transaction (30 days, capped)


class LabelLeakError(ValueError):
    """Raised when the label reaches a feature builder."""


def hour_cyclic(hour: pd.Series) -> pd.DataFrame:
    """Hour of day as sin/cos so 23:00 and 00:00 are close for linear/distance models."""
    rad = 2 * np.pi * hour / 24
    return pd.DataFrame({"hour": hour, "hour_sin": np.sin(rad), "hour_cos": np.cos(rad)}, index=hour.index)


# --------------------------------------------------------------------------- ULB
def preprocess_ulb() -> dict:
    df = pd.read_parquet(DATA / "ulb" / "creditcard.parquet")
    n_raw = len(df)
    dup_mask = df.duplicated(keep="first")
    dup_fraud = int(df.loc[dup_mask, "Class"].sum())
    # Same features (incl. Time) but different label: such pairs are kept, only counted.
    feat_cols = [c for c in df.columns if c != "Class"]
    conflicting = int(df.loc[df.duplicated(feat_cols, keep=False)].groupby(feat_cols)["Class"].nunique().gt(1).sum())
    df = df.loc[~dup_mask].sort_values("Time", kind="stable").reset_index(drop=True)

    feats = df[[f"V{i}" for i in range(1, 29)]].copy()
    feats["log_amount"] = np.log1p(df["Amount"])
    # Time counts seconds from the first transaction. The dataset does not say what clock time
    # Time = 0 is, so this is a *relative* hour of day (approximate), not a wall-clock hour.
    feats = feats.join(hour_cyclic((df["Time"] % 86400) / 3600))
    out = feats.assign(y=df["Class"].astype(int), t=df["Time"])

    cutoff = df["Time"].min() + (1 - ULB_TEST_FRACTION) * (df["Time"].max() - df["Time"].min())
    train, test = out[out["t"] <= cutoff], out[out["t"] > cutoff]
    PROC.mkdir(parents=True, exist_ok=True)
    train.to_parquet(PROC / "ulb_train.parquet", index=False)
    test.to_parquet(PROC / "ulb_test.parquet", index=False)

    return {
        "raw_rows": n_raw,
        "duplicates_removed": int(dup_mask.sum()),
        "duplicate_frauds_removed": dup_fraud,
        "conflicting_label_groups": conflicting,
        "rows_after_dedup": len(df),
        "cutoff_seconds": float(cutoff),
        "train": {"rows": len(train), "fraud": int(train["y"].sum())},
        "test": {"rows": len(test), "fraud": int(test["y"].sum())},
        "features": list(feats.columns),
    }


# --------------------------------------------------------------------------- Sparkov
SPARKOV_NUMERIC = [
    "log_amt", "hour", "hour_sin", "hour_cos", "day_of_week", "age", "gender_male", "log_city_pop",
    "distance_km",
    # per-card history (strictly earlier transactions only)
    "is_first_txn", "log_secs_since_prev", "n_txn_1h", "n_txn_24h", "n_txn_7d",
    "amt_sum_24h", "card_mean_amt_past", "amt_to_card_mean",
]
SPARKOV_CATEGORICAL = ["category"]


def haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371.0 * 2 * np.arcsin(np.sqrt(a))


def sparkov_features(tx: pd.DataFrame) -> pd.DataFrame:
    """Build Sparkov features from raw transactions WITHOUT the label.

    `tx` must not contain `is_fraud` (asserted). Returns a frame aligned to
    tx.index with SPARKOV_NUMERIC + SPARKOV_CATEGORICAL columns.
    """
    # Explicit raises, not asserts: these guards must survive `python -O`.
    if "is_fraud" in tx.columns:
        raise LabelLeakError("feature builder must never see the label (is_fraud)")
    if not tx.index.is_unique:
        raise ValueError("tx.index must be unique")
    ts = pd.to_datetime(tx["trans_date_trans_time"])
    d = pd.DataFrame({"cc_num": tx["cc_num"].to_numpy(), "ts": ts.to_numpy(), "amt": tx["amt"].to_numpy()},
                     index=tx.index)
    # Per-card time order; stable sort keeps the file order for same-second rows.
    d = d.sort_values(["cc_num", "ts"], kind="stable")

    f = pd.DataFrame(index=d.index)
    f["log_amt"] = np.log1p(d["amt"])
    f = f.join(hour_cyclic(d["ts"].dt.hour + d["ts"].dt.minute / 60))
    f["day_of_week"] = d["ts"].dt.day_of_week
    dob = pd.to_datetime(tx.loc[d.index, "dob"])
    f["age"] = (d["ts"] - dob).dt.days / 365.25
    f["gender_male"] = (tx.loc[d.index, "gender"] == "M").astype(int)
    f["log_city_pop"] = np.log1p(tx.loc[d.index, "city_pop"])
    f["distance_km"] = haversine_km(tx.loc[d.index, "lat"], tx.loc[d.index, "long"],
                                    tx.loc[d.index, "merch_lat"], tx.loc[d.index, "merch_long"])

    # --- per-card history. Time windows with closed="left" cover [t - w, t): strictly earlier,
    #     so rows with the same timestamp (incl. the current row) are excluded.
    g = d.groupby("cc_num", sort=False)

    card_order, time_order = d["cc_num"].to_numpy(), d["ts"].to_numpy()

    def win(window: str, how: str) -> pd.Series:
        r = getattr(g.rolling(window, on="ts", closed="left")["amt"], how)()
        # d is sorted by (cc_num, ts) and groupby(sort=False) keeps that order, so the result
        # lines up with d row by row. The result index is (cc_num, ts): check both levels.
        if not (np.array_equal(r.index.get_level_values(0).to_numpy(), card_order)
                and np.array_equal(r.index.get_level_values(1).to_numpy(), time_order)):
            raise RuntimeError(f"rolling output misaligned ({window}, {how})")
        return pd.Series(r.to_numpy(), index=d.index)

    f["n_txn_1h"] = win("1h", "count").fillna(0)
    f["n_txn_24h"] = win("24h", "count").fillna(0)
    f["n_txn_7d"] = win("7D", "count").fillna(0)
    f["amt_sum_24h"] = win("24h", "sum").fillna(0)
    past_mean = win(FAR_PAST, "mean")
    f["is_first_txn"] = past_mean.isna().astype(int)
    # No history: compare the amount with itself (ratio 1) rather than with any other card's data.
    f["card_mean_amt_past"] = past_mean.fillna(d["amt"])
    f["amt_to_card_mean"] = d["amt"] / f["card_mean_amt_past"].clip(lower=0.01)

    # Time since the previous strictly-earlier timestamp of the same card (ties skipped).
    uniq = d[["cc_num", "ts"]].drop_duplicates()
    uniq = uniq.assign(prev_ts=uniq.groupby("cc_num", sort=False)["ts"].shift(1))
    prev = d[["cc_num", "ts"]].merge(uniq, on=["cc_num", "ts"], how="left")["prev_ts"].to_numpy()
    gap = (d["ts"].to_numpy() - prev) / np.timedelta64(1, "s")
    gap = np.where(np.isnan(gap), NO_HISTORY_GAP_S, np.minimum(gap, NO_HISTORY_GAP_S))
    f["log_secs_since_prev"] = np.log1p(gap)

    f["category"] = tx.loc[d.index, "category"].astype("category")
    return f[SPARKOV_NUMERIC + SPARKOV_CATEGORICAL].reindex(tx.index)


def load_sparkov_raw() -> pd.DataFrame:
    tr = pd.read_parquet(DATA / "sparkov" / "fraudTrain.parquet").assign(source_split="train")
    te = pd.read_parquet(DATA / "sparkov" / "fraudTest.parquet").assign(source_split="test")
    return pd.concat([tr, te], ignore_index=True)


def preprocess_sparkov() -> dict:
    raw = load_sparkov_raw()
    feats = sparkov_features(raw.drop(columns=["is_fraud"]))
    out = feats.assign(y=raw["is_fraud"].astype(int), t=pd.to_datetime(raw["trans_date_trans_time"]),
                       cc_num=raw["cc_num"], source_split=raw["source_split"])
    out = out.sort_values("t", kind="stable").reset_index(drop=True)

    PROC.mkdir(parents=True, exist_ok=True)
    split = {}
    for name in ("train", "test"):
        part = out[out["source_split"] == name].drop(columns="source_split")
        part.to_parquet(PROC / f"sparkov_{name}.parquet", index=False)
        split[name] = {"rows": len(part), "fraud": int(part["y"].sum()),
                       "time_range": [str(part["t"].min()), str(part["t"].max())]}

    train = out[out["source_split"] == "train"]
    desc = train[SPARKOV_NUMERIC].describe().T[["mean", "50%", "min", "max"]].round(3)
    by_class = train.groupby("y")[SPARKOV_NUMERIC].median().T.round(3)
    by_class.columns = ["median_legit", "median_fraud"]
    stats = desc.join(by_class)
    OUT.mkdir(parents=True, exist_ok=True)
    stats.to_csv(OUT / "sparkov_feature_stats_train.csv")

    return {
        "rows": len(out),
        "train": split["train"], "test": split["test"],
        "numeric_features": SPARKOV_NUMERIC, "categorical_features": SPARKOV_CATEGORICAL,
        "dropped_columns": ["first", "last", "street", "city", "state", "zip", "job", "trans_num", "merchant",
                            "unix_time", "lat", "long", "merch_lat", "merch_long", "dob", "cc_num (kept only as id)"],
        "feature_stats_train": stats.reset_index(names="feature").to_dict(orient="records"),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--only", choices=["ulb", "sparkov"])
    a = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.only in (None, "ulb"):
        r = preprocess_ulb()
        (OUT / "ulb_preprocess.json").write_text(json.dumps(r, indent=2))
        print("[ulb]", {k: r[k] for k in ("duplicates_removed", "duplicate_frauds_removed",
                                          "conflicting_label_groups", "train", "test")})
    if a.only in (None, "sparkov"):
        r = preprocess_sparkov()
        (OUT / "sparkov_preprocess.json").write_text(json.dumps(r, indent=2, default=str))
        print("[sparkov]", {k: r[k] for k in ("train", "test")})


if __name__ == "__main__":
    main()
