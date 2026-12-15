"""Automated future-leakage check for the PaySim destination-account history features.

Tests `paysim_features` from src/preprocess.py with four independent checks:

  1. label isolation     - the feature builder refuses input that contains `isFraud` or `isFlaggedFraud`.
  2. brute force         - for N random modelling rows (plus first/second rows of destinations, rows whose
                           destination has several rows in the same step, and capped-gap rows), recompute
                           every history feature by hand from ONLY the same destination's rows at a strictly
                           earlier step, and compare with the builder's output.
  3. future perturbation - change amounts and delete rows after a step T, rebuild the features, and require
                           every row at or before T to be unchanged (T = median step and the train/test cut).
  4. processed files     - data/processed/paysim_{train,test}.parquet equal a fresh rebuild.

Exit code 0 = all PASS, 1 = any FAIL.

Usage (from the repo root):
    python .claude/skills/leakage-check/scripts/check_paysim_leakage.py [--samples 300] [--seed 42]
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

HISTORY = ["dest_is_new", "log_dest_n_past", "dest_n_24h", "log_dest_amt_sum_24h", "log_dest_mean_amt_past",
           "log_amt_to_dest_mean", "log_steps_since_dest_prev"]

results: list[tuple[str, bool, str]] = []


def report(name: str, ok: bool, detail: str) -> None:
    results.append((name, ok, detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")


def expected_row(dest_rows: pd.DataFrame, s: int, amt: float) -> dict:
    """History features of one transaction from its destination's strictly-earlier-step rows only."""
    past = dest_rows[dest_rows["step"] < s]
    win = past[past["step"] >= s - 24]
    mean = amt if past.empty else float(past["amount"].mean())
    gap = pp.PAYSIM_NO_HISTORY_STEPS if past.empty else min(s - int(past["step"].max()), pp.PAYSIM_NO_HISTORY_STEPS)
    return {"dest_is_new": float(past.empty), "log_dest_n_past": float(np.log1p(len(past))),
            "dest_n_24h": float(len(win)), "log_dest_amt_sum_24h": float(np.log1p(win["amount"].sum())),
            "log_dest_mean_amt_past": float(np.log1p(mean)),
            "log_amt_to_dest_mean": float(np.log1p(amt / max(mean, 0.01))),
            "log_steps_since_dest_prev": float(np.log1p(gap))}


def main() -> None:
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--samples", type=int, default=300)
    a.add_argument("--seed", type=int, default=42)
    args = a.parse_args()
    rng = np.random.default_rng(args.seed)

    raw = pd.read_parquet(pp.DATA / "paysim" / "paysim.parquet").sort_values("step", kind="stable")
    raw = raw.reset_index(drop=True)
    tx = raw.drop(columns=["isFraud", "isFlaggedFraud"])

    # 1. label isolation
    for col in ("isFraud", "isFlaggedFraud"):
        try:
            pp.paysim_features(raw.drop(columns=[c for c in ("isFraud", "isFlaggedFraud") if c != col]))
            report(f"label isolation ({col})", False, f"builder accepted a frame containing {col}")
        except pp.LabelLeakError:
            report(f"label isolation ({col})", True, f"builder rejects input containing {col}")

    # 0. forbidden columns can never be features (regression test for the explicit feature list)
    overlap = set(pp.PAYSIM_NUMERIC) & (set(pp.PAYSIM_DEMO) | {"dest", "t", "y", "isFraud", "isFlaggedFraud"} | set(pp.PAYSIM_BALANCES))
    report("feature list", not overlap, f"PAYSIM_NUMERIC shares no column with demo_* / balances / ids / label"
           + (f": {sorted(overlap)}" if overlap else ""))

    feats = pp.paysim_features(tx)
    model_rows = raw.index[raw["type"].isin(pp.PAYSIM_FRAUD_TYPES)].to_numpy()

    # 2. brute force on random modelling rows + edge cases
    dpos = raw.groupby("nameDest").cumcount()
    first_two = np.intersect1d(raw.index[dpos < 2].to_numpy(), model_rows)
    same_step = np.intersect1d(raw.index[raw.duplicated(["nameDest", "step"], keep=False)].to_numpy(), model_rows)
    capped = np.intersect1d(
        feats.index[feats["log_steps_since_dest_prev"] >= np.log1p(pp.PAYSIM_NO_HISTORY_STEPS) - 1e-12].to_numpy(),
        model_rows)
    edge = np.concatenate([rng.choice(x, size=min(len(x), 200), replace=False) for x in (first_two, same_step, capped)
                           if len(x)])
    sample = np.unique(np.concatenate([rng.choice(model_rows, size=args.samples, replace=False), edge]))
    dests = raw.loc[sample, "nameDest"].unique()
    sub = raw[raw["nameDest"].isin(dests)]
    by_dest = {d: g[["step", "amount"]] for d, g in sub.groupby("nameDest")}
    worst, bad = 0.0, []
    for i in sample:
        e = expected_row(by_dest[raw.at[i, "nameDest"]], int(raw.at[i, "step"]), float(raw.at[i, "amount"]))
        for col in HISTORY:
            got = float(feats.at[i, col])
            if not np.isclose(got, e[col], rtol=1e-9, atol=1e-6):
                bad.append((int(i), col, got, e[col]))
            worst = max(worst, abs(got - e[col]))
    report("brute force", not bad,
           f"{len(sample):,} rows (edge cases: first/second rows of a destination, same-step rows, capped gaps; "
           f"up to 200 each) x {len(HISTORY)} features, mismatches={len(bad)}, max abs diff={worst:.2e}"
           + (f", first: {bad[:3]}" if bad else ""))

    # 3. future perturbation
    num = pp.PAYSIM_NUMERIC
    tc_steps = raw.loc[model_rows, "step"]
    cut = pp.paysim_split_step(tc_steps)
    for label, t_cut in (("median step", int(raw["step"].median())), ("train/test cut", cut)):
        future = raw["step"] > t_cut
        pert = tx.copy()
        pert.loc[future, "amount"] = pert.loc[future, "amount"] * 7.3 + 11
        drop = future & (rng.random(len(pert)) < 0.5)
        pert = pert.loc[~drop]
        feats_p = pp.paysim_features(pert)
        keep = (~future).to_numpy()
        before = feats.loc[keep, num].to_numpy(dtype=float)
        after = feats_p.loc[feats.index[keep], num].to_numpy(dtype=float)
        diff = np.abs(before - after)
        report(f"future perturbation ({label})", bool(np.all(diff <= 1e-9)),
               f"changed amounts after step {t_cut} and dropped {int(drop.sum()):,} future rows; "
               f"{int(keep.sum()):,} earlier rows x {len(num)} features, max abs diff={diff.max():.2e}")

    # 4. processed files equal a fresh rebuild
    keep = raw["type"].isin(pp.PAYSIM_FRAUD_TYPES)
    fresh = feats.assign(y=raw["isFraud"].astype(int), t=raw["step"], dest=raw["nameDest"])[keep].reset_index(drop=True)
    ok_files, detail = True, []
    for name, part in (("train", fresh[fresh["t"] <= cut]), ("test", fresh[fresh["t"] > cut])):
        f = pd.read_parquet(pp.PROC / f"paysim_{name}.parquet")
        g = part.reset_index(drop=True)
        demo_ok = np.allclose(f[pp.PAYSIM_DEMO].to_numpy(float),
                              pp.paysim_demo_columns(raw)[keep].reset_index(drop=True)
                              .loc[f.index if name == "train" else f.index + int((fresh["t"] <= cut).sum()), pp.PAYSIM_DEMO]
                              .to_numpy(float), rtol=0, atol=1e-6)
        same = (len(f) == len(g) and demo_ok
                and np.allclose(f[num].to_numpy(float), g[num].to_numpy(float), rtol=0, atol=1e-9)
                and (f["y"].to_numpy() == g["y"].to_numpy()).all()
                and (f["t"].to_numpy() == g["t"].to_numpy()).all()
                and (f["dest"].to_numpy() == g["dest"].to_numpy()).all())
        ok_files &= bool(same)
        detail.append(f"{name} {'matches' if same else 'DIFFERS'} ({len(f):,} rows)")
    report("processed files", ok_files, "; ".join(detail))

    failed = [n for n, ok, _ in results if not ok]
    print("\nALL PASS" if not failed else f"\nFAILED: {failed}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
