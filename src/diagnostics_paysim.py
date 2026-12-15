"""PaySim diagnostics for the report (step 10). Reads saved scores only; trains nothing.

1. Fold-4 collapse: the burst of large legitimate TRANSFERs in steps 304-305 and how many of
   Random Forest's top-2000 fold-4 OOF scores are false positives from those steps.
2. Imbalance CV-vs-test disagreement: test PR-AUC with frauds re-weighted to the train
   prevalence, and per test half. Re-weighting is a monotone change of the prior, so if the
   gap between methods survives it, the gap is not caused by the prevalence shift itself.

Usage (repo root):
    python src/diagnostics_paysim.py [--root .] [--out results/diagnostics/paysim]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score as ap

BURST_STEPS = [304, 305]
TOP_K = 2000
HALF_CUT = 549   # test steps 355-549 / 550-743
SCORES = {
    "XGBoost / none": "xgb",
    "XGBoost / class weight": "imbalance/xgb__weight",
    "XGBoost / undersampling": "imbalance/xgb__under",
    "XGBoost / SMOTE": "imbalance/xgb__smote",
    "XGBoost / ADASYN": "imbalance/xgb__adasyn",
    "MLP / none": "mlp",
    "MLP / class weight": "imbalance/mlp__weight",
    "MLP / undersampling": "imbalance/mlp__under",
    "Random Forest / none": "rf",
    "Random Forest / undersampling": "imbalance/rf__under",
}


def md_table(df):
    cols = list(df.columns)
    rows = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    rows += ["| " + " | ".join(str(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(rows)


def main():
    ap_ = argparse.ArgumentParser()
    ap_.add_argument("--root", default=".")
    ap_.add_argument("--out", default="results/diagnostics/paysim")
    a = ap_.parse_args()
    root = Path(a.root)
    pred = root / "data/predictions/paysim"
    out = root / a.out
    out.mkdir(parents=True, exist_ok=True)

    tr = pd.read_parquet(root / "data/processed/paysim_train.parquet", columns=["y", "t", "log_amount", "is_transfer"])
    te = pd.read_parquet(root / "data/processed/paysim_test.parquet", columns=["y", "t"])
    text = ["# PaySim diagnostics (saved scores only, nothing re-trained)", ""]

    # 1. fold 4
    rf = np.load(pred / "rf.npz")
    folds = np.unique(rf["oof_fold"])
    m4 = rf["oof_fold"] == folds[3]
    rows4 = tr.iloc[rf["oof_idx"][m4]]
    amt = np.expm1(rows4.log_amount)
    legit_tr = (rows4.y == 0) & (rows4.is_transfer == 1)
    burst = rows4.t.isin(BURST_STEPS)
    all_amt = np.expm1(tr.log_amount)
    legit_all = (tr.y == 0) & (tr.is_transfer == 1) & ~tr.t.isin(BURST_STEPS)
    top = rows4.iloc[np.argsort(-rf["oof_score"][m4], kind="stable")[:TOP_K]]
    f4 = {
        "fold 4 steps": f"{rows4.t.min()}-{rows4.t.max()}",
        "legit TRANSFER median amount, steps 304-305": round(float(amt[legit_tr & burst].median())),
        "legit TRANSFER median amount, other fold-4 steps": round(float(amt[legit_tr & ~burst].median())),
        "legit TRANSFER median amount, whole train excl. 304-305": round(float(all_amt[legit_all].median())),
        "legit TRANSFER rows per burst step": rows4[legit_tr & burst].t.value_counts().sort_index().to_dict(),
        f"RF top-{TOP_K} fold-4 OOF rows: FP from steps 304-305": int(((top.y == 0) & top.t.isin(BURST_STEPS)).sum()),
        f"RF top-{TOP_K} fold-4 OOF rows: FP total": int((top.y == 0).sum()),
    }
    text += ["## Fold-4 collapse", ""] + [f"- {k}: {v}" for k, v in f4.items()] + [""]

    # 2. imbalance re-weighting
    y = te.y.to_numpy()
    pi, p0 = y.mean(), tr.y.mean()
    w = np.where(y == 1, (p0 / (1 - p0)) / (pi / (1 - pi)), 1.0)
    first = te.t.to_numpy() <= HALF_CUT
    res = []
    for name, key in SCORES.items():
        f = pred / f"{key}.npz"
        if not f.exists():
            continue
        s = np.load(f)["test_score"]
        res.append({"model / method": name, "test PR-AUC": round(ap(y, s), 3),
                    f"test PR-AUC at train prevalence ({p0:.3%})": round(ap(y, s, sample_weight=w), 3),
                    f"test steps <= {HALF_CUT}": round(ap(y[first], s[first]), 3),
                    f"test steps > {HALF_CUT}": round(ap(y[~first], s[~first]), 3)})
    res = pd.DataFrame(res)
    res.to_csv(out / "imbalance_reweighted.csv", index=False)
    text += ["## Imbalance methods: is the test gain a prevalence effect?", "",
             f"Test prevalence {pi:.3%}, train {p0:.3%}. Frauds re-weighted by the odds ratio so the test "
             "set has the train prevalence; the ranking of each model is unchanged by this.", "",
             md_table(res), ""]
    (out / "diagnostics.md").write_text("\n".join(text), encoding="utf-8")
    print("\n".join(text))


if __name__ == "__main__":
    main()
