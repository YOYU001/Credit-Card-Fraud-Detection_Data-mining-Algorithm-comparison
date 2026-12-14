"""Automated future-leakage check for the Sparkov per-card history features.

Tests `sparkov_features` from src/preprocess.py with four independent checks:

  1. label isolation   - the feature builder refuses input that contains `is_fraud`.
  2. brute force       - for N random rows (plus every same-second tie row), recompute each
                          history feature by hand using ONLY the same card's rows with a
                          strictly earlier timestamp, and compare with the builder's output.
  3. future perturbation - change amounts and delete rows after a cutoff time T, rebuild the
                          features, and require every row at or before T to be unchanged.
  4. processed files   - data/processed/sparkov_{train,test}.parquet equal a fresh rebuild,
                          so the files the models read are the ones that were checked.

Exit code 0 = all PASS, 1 = any FAIL.

Usage (from the repo root):
    python .claude/skills/leakage-check/scripts/check_sparkov_leakage.py [--samples 300] [--seed 42]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "src"))
import preprocess as pp  # noqa: E402

HISTORY = ["is_first_txn", "log_secs_since_prev", "n_txn_1h", "n_txn_24h", "n_txn_7d",
           "amt_sum_24h", "card_mean_amt_past", "amt_to_card_mean"]
WINDOWS = {"n_txn_1h": pd.Timedelta("1h"), "n_txn_24h": pd.Timedelta("24h"), "n_txn_7d": pd.Timedelta("7D")}

results: list[tuple[str, bool, str]] = []


def report(name: str, ok: bool, detail: str) -> None:
    results.append((name, ok, detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")


def expected_row(card: pd.DataFrame, t: pd.Timestamp, amt: float) -> dict:
    """History features of one transaction from the card's strictly-earlier rows only."""
    past = card[card["ts"] < t]
    e = {name: float(((past["ts"] >= t - w)).sum()) for name, w in WINDOWS.items()}
    e["amt_sum_24h"] = float(past.loc[past["ts"] >= t - WINDOWS["n_txn_24h"], "amt"].sum())
    e["is_first_txn"] = float(past.empty)
    mean = amt if past.empty else float(past["amt"].mean())
    e["card_mean_amt_past"] = mean
    e["amt_to_card_mean"] = amt / max(mean, 0.01)
    gap = pp.NO_HISTORY_GAP_S if past.empty else min((t - past["ts"].max()).total_seconds(), pp.NO_HISTORY_GAP_S)
    e["log_secs_since_prev"] = float(np.log1p(gap))
    return e


def main() -> None:
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--samples", type=int, default=300)
    a.add_argument("--seed", type=int, default=42)
    args = a.parse_args()
    rng = np.random.default_rng(args.seed)

    raw = pp.load_sparkov_raw()
    tx = raw.drop(columns=["is_fraud"])
    ts = pd.to_datetime(raw["trans_date_trans_time"])

    # 1. label isolation
    try:
        pp.sparkov_features(raw)
        report("label isolation", False, "builder accepted a frame containing is_fraud")
    except pp.LabelLeakError:
        # Only the dedicated label error counts; any other failure propagates and stops the check.
        report("label isolation", True, "builder rejects input containing is_fraud")

    feats = pp.sparkov_features(tx)

    # 2. brute force on random rows + all same-second ties + each card's first two rows
    #    (no-history branch) + rows whose gap hits the 30-day cap.
    key = pd.DataFrame({"cc_num": raw["cc_num"], "ts": ts})
    ties = key.index[key.duplicated(["cc_num", "ts"], keep=False)].to_numpy()
    first_two = key.sort_values(["cc_num", "ts"], kind="stable").groupby("cc_num").head(2).index.to_numpy()
    capped = feats.index[feats["log_secs_since_prev"] >= np.log1p(pp.NO_HISTORY_GAP_S) - 1e-12].to_numpy()
    sample = np.unique(np.concatenate([rng.choice(len(raw), size=args.samples, replace=False),
                                       ties, first_two, capped]))
    cards = raw.loc[sample, "cc_num"].unique()
    sub = raw[raw["cc_num"].isin(cards)]
    by_card = {c: pd.DataFrame({"ts": ts[g.index], "amt": g["amt"]}) for c, g in sub.groupby("cc_num")}
    worst, bad = 0.0, []
    for i in sample:
        e = expected_row(by_card[raw.at[i, "cc_num"]], ts[i], float(raw.at[i, "amt"]))
        for col in HISTORY:
            got = float(feats.at[i, col])
            if not np.isclose(got, e[col], rtol=1e-9, atol=1e-6):
                bad.append((int(i), col, got, e[col]))
            worst = max(worst, abs(got - e[col]))
    report("brute force", not bad,
           f"{len(sample):,} rows ({len(ties)} same-second ties, {len(first_two):,} first/second card rows, "
           f"{len(capped):,} capped-gap rows) x {len(HISTORY)} features, "
           f"mismatches={len(bad)}, max abs diff={worst:.2e}" + (f", first: {bad[:3]}" if bad else ""))

    # 3. future perturbation, at the time median and at the official train/test boundary
    num = pp.SPARKOV_NUMERIC
    test_start = ts[raw["source_split"] == "test"].min()
    for label, cutoff, strict in (("time median", ts.quantile(0.5), False),
                                  ("train/test boundary", test_start, True)):
        future = (ts >= cutoff) if strict else (ts > cutoff)
        pert = tx.copy()
        pert.loc[future, "amt"] = pert.loc[future, "amt"] * 7.3 + 11
        drop = future & (rng.random(len(pert)) < 0.5)
        pert = pert.loc[~drop]
        feats_p = pp.sparkov_features(pert)
        keep = (~future).to_numpy()
        before = feats.loc[keep, num].to_numpy(dtype=float)
        after = feats_p.loc[feats.index[keep], num].to_numpy(dtype=float)
        diff = np.abs(before - after)
        report(f"future perturbation ({label})", bool(np.all(diff <= 1e-9)),
               f"changed amounts from {cutoff} on and dropped {int(drop.sum()):,} future rows; "
               f"{int(keep.sum()):,} earlier rows x {len(num)} features, max abs diff={diff.max():.2e}")

    # 4. processed files equal a fresh rebuild
    fresh = feats.assign(y=raw["is_fraud"].astype(int), t=ts, cc_num=raw["cc_num"],
                         source_split=raw["source_split"]).sort_values("t", kind="stable")
    ok_files, detail = True, []
    for name in ("train", "test"):
        f = pd.read_parquet(pp.PROC / f"sparkov_{name}.parquet")
        g = fresh[fresh["source_split"] == name].drop(columns="source_split").reset_index(drop=True)
        same = (f.shape == g.shape
                and np.allclose(f[num].to_numpy(float), g[num].to_numpy(float), rtol=0, atol=1e-9)
                and (f["y"].to_numpy() == g["y"].to_numpy()).all()
                and (f["t"].to_numpy() == g["t"].to_numpy()).all()
                and (f["cc_num"].to_numpy() == g["cc_num"].to_numpy()).all()
                and (f["category"].astype(str).to_numpy() == g["category"].astype(str).to_numpy()).all())
        ok_files &= bool(same)
        detail.append(f"{name} {'matches' if same else 'DIFFERS'} ({len(f):,} rows)")
    report("processed files", ok_files, "; ".join(detail))

    failed = [n for n, ok, _ in results if not ok]
    print("\nALL PASS" if not failed else f"\nFAILED: {failed}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
