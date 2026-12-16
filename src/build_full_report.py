"""Build the full-results report: fill table placeholders in a Markdown template from results/.

The prose lives in the template; every number table is generated here from the saved
result files, so the full report cannot drift from the experiments. Placeholders are
`{{name}}` on a line of their own, e.g. `{{base:ulb}}`; see TABLES below.

Usage (repo root):
  python src/build_full_report.py report/report_full_zh.template.md report/report_full_zh.md [--root results]
  python src/build_full_report.py report/report_full_en.template.md report/report_full_en.md --lang en
then convert with src/md_to_docx.py. With --lang en, table headers and labels are translated through EN.
"""
from __future__ import annotations

import argparse
import numbers
import re
from pathlib import Path

import pandas as pd

DS = ["ulb", "sparkov", "paysim"]
SHORT = {"Logistic Regression": "LR", "Random Forest": "RF"}
RULES = {"f1_pooled": "max-F1（合併 OOF）", "f1_fold_median": "max-F1（各折中位數）", "cost_global": "損失最小",
         "cost_amount_aware": "分數 × 金額", "alert_budget": "固定警示比例 0.5%", "oracle": "test oracle（參考）"}
FINAL_RULES = {"max_f1": "max-F1", "cost_global": "損失最小", "cost_amount_aware": "分數 × 金額", "oracle": "test oracle"}


CELL_COLS = {"group": "類別", "n": "筆數", "median score": "分數中位數", "median amt": "金額中位數",
             "median amount": "金額中位數", "share amt > 500": "金額 > 500 比例", "share amount > 500": "金額 > 500 比例",
             "share amount >= 1e6": "金額 ≥ 100 萬比例", "median amt_sum_24h": "過去 24h 消費中位數",
             "median amt / card mean": "金額 / 卡片平均（中位數）", "share night (22-04h)": "深夜（22–04 時）比例",
             "median n_txn_24h": "過去 24h 交易數中位數", "share: no earlier fraud on card": "該卡之前沒有詐騙的比例",
             "share first txn of card": "該卡第一筆交易的比例", "top categories": "最常見類別",
             "median hour": "小時中位數", "share TRANSFER": "TRANSFER 比例", "share hour 0-7": "0–7 時比例",
             "share new destination": "新收款帳戶比例", "median dest_n_24h": "收款帳戶過去 24h 筆數中位數",
             "share: no earlier fraud to dest": "收款帳戶之前沒有詐騙的比例"}
EN = {  # Chinese table labels -> English, used with --lang en
    "max-F1（合併 OOF）": "max-F1 (pooled OOF)", "max-F1（各折中位數）": "max-F1 (fold median)", "損失最小": "cost-min",
    "分數 × 金額": "score × amount", "固定警示比例 0.5%": "fixed alert rate 0.5%", "test oracle（參考）": "test oracle (ref.)",
    "折": "Fold", "訓練筆數": "Train rows", "訓練詐騙數": "Train frauds", "訓練詐騙比例": "Train fraud %",
    "驗證筆數": "Val rows", "驗證詐騙數": "Val frauds",
    "驗證詐騙比例（= 亂猜的 PR-AUC，以百分比表示）": "Val fraud % (= random-guess PR-AUC, in %)",
    "演算法": "Algorithm", "選定參數": "Chosen params", "抓到 / 誤報 / 漏掉": "Caught / false alarms / missed",
    "不處理": "None", "模型": "Model", "方法": "Method", "CV 變化": "CV change", "Test 變化": "Test change",
    "規則": "Rule", "警示數": "Alerts", "警示比例 %": "Alert rate %", "節省率": "Savings",
    "損失最小的警示數": "Alerts (cost-min)", "合併 OOF（採用）": "Pooled OOF (used)", "test 最佳": "Test best",
    "特徵（群組）": "Feature (group)", "平均 SHAP 絕對值（隨機交易）": "Mean abs. SHAP (random txns)",
    "平均 SHAP 絕對值（詐騙）": "Mean abs. SHAP (frauds)", "打亂後 PR-AUC 下降": "PR-AUC drop when permuted",
    "gain 佔比": "Gain share", "拿掉過去紀錄": "No history features", "加回餘額欄位": "+ balance columns",
    "版本": "Variant", "CV（全部特徵）": "CV (all features)", "CV（此版本）": "CV (variant)", "變差的折數": "Folds worse",
    "Test（全部）": "Test (all)", "Test（此版本）": "Test (variant)",
    "比 XGBoost 好的折數": "Folds better than XGBoost", "Test 差距 vs XGBoost（95% CI）": "Test diff vs XGBoost (95% CI)",
    "抓到 / 誤報 / 漏掉（損失最小）": "Caught / false alarms / missed (cost-min)",
    "依時間 CV": "Time-ordered CV", "依時間 − test": "Time-ordered − test", "依時間最後一折": "Time-ordered last fold",
    "打亂 CV": "Shuffled CV", "打亂 − test": "Shuffled − test", "打亂（同卡同組）": "Shuffled (grouped by card)",
    "同卡同組 − test": "Grouped − test", "隨機": "random", "最近": "recent", "抽樣方式": "Sampling",
    "模型 / 方法": "Model / method",
    "Test PR-AUC（詐騙加權回 train 比例 0.178%）": "Test PR-AUC (frauds reweighted to train rate 0.178%)",
    "Test 前半（第 549 小時以前）": "Test first half (before hour 549)",
    "Test 後半（第 549 小時之後）": "Test second half (after hour 549)",
}
LANG = "zh"


def tr(v):
    """Translate a Chinese label to English when --lang en; other values unchanged."""
    if LANG != "en" or not isinstance(v, str):
        return v
    v = EN.get(v, v)
    return re.sub(r"^第 (\d+) 折$", r"Fold \1", v)


NUM_STR = re.compile(r"^[+-]?0\.\d+( ± 0\.\d+)?$")


def fmt(v) -> str:
    if isinstance(v, str):
        return v.replace("0.", ".") if NUM_STR.match(v) else v
    if isinstance(v, numbers.Integral):
        return f"{int(v):,}"
    if isinstance(v, float):
        if v != v:  # NaN
            return "—"
        if v == 0:
            return "0"
        if abs(v) < 0.0005:
            return "<.001"
        if abs(v) >= 1000:
            return f"{v:,.0f}"
        if abs(v) >= 10:
            return f"{v:.1f}"
        return drop0(f"{v:.3f}")  # 3 decimals for every value below 10, so columns line up
    return str(v)


def drop0(s: str) -> str:
    """'0.123' -> '.123', '-0.123' -> '-.123', '+0.123' -> '+.123'; other numbers unchanged."""
    return re.sub(r"^([+-]?)0\.", r"\1.", s)


def md(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    out = ["| " + " | ".join(str(tr(c)) for c in cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(fmt(tr(r[c])) for c in cols) + " |")
    return "\n".join(out)


def t_folds(root: Path, ds: str) -> str:
    df = pd.read_csv(root / "baselines" / ds / "folds.csv")
    df["train_fraud_pct"] = df["train_fraud_pct"].map(lambda v: f"{v:.3f}%")
    df["val_fraud_pct"] = df["val_fraud_pct"].map(lambda v: f"{v:.3f}%")
    df = df.rename(columns={"fold": "折", "train_rows": "訓練筆數", "train_frauds": "訓練詐騙數",
                            "train_fraud_pct": "訓練詐騙比例", "val_rows": "驗證筆數", "val_frauds": "驗證詐騙數",
                            "val_fraud_pct": "驗證詐騙比例（= 亂猜的 PR-AUC，以百分比表示）"})
    return md(df)


def t_base(root: Path, ds: str) -> str:
    df = pd.read_csv(root / "baselines" / ds / "summary.csv")
    tpfn = df["tp/fp/fn/tn"].str.split("/")
    df["抓到 / 誤報 / 漏掉"] = tpfn.map(lambda x: f"{int(x[0]):,} / {int(x[1]):,} / {int(x[2]):,}")
    df = df[["model", "best_params", "cv_pr_auc", "train_pr_auc", "test_pr_auc", "test_roc_auc", "precision",
             "recall", "f1", "mcc", "抓到 / 誤報 / 漏掉"]]
    df.columns = ["演算法", "選定參數", "CV PR-AUC", "Train PR-AUC", "Test PR-AUC", "Test ROC-AUC", "Precision",
                  "Recall", "F1", "MCC", "抓到 / 誤報 / 漏掉"]
    return md(df)


def t_perfold(root: Path, ds: str) -> str:
    df = pd.read_csv(root / "baselines" / ds / "summary.csv")
    folds = df["cv_per_fold"].str.split(" / ", expand=True).astype(float)
    folds.columns = [f"第 {i + 1} 折" for i in range(folds.shape[1])]
    return md(pd.concat([df[["model"]].rename(columns={"model": "演算法"}), folds], axis=1))


def t_imb(root: Path, ds: str) -> str:
    df = pd.read_csv(root / "imbalance" / ds / "summary.csv")
    df["model"] = df["model"].replace(SHORT)
    df["method"] = df["method"].replace({"None (natural ratio)": "不處理"})
    df = df[["model", "method", "cv_pr_auc", "d_cv_vs_none", "test_pr_auc", "d_test_vs_none", "f1"]]
    df.columns = ["模型", "方法", "CV PR-AUC", "CV 變化", "Test PR-AUC", "Test 變化", "Test F1"]
    for c in ["CV 變化", "Test 變化"]:
        df[c] = df[c].map(lambda v: drop0(f"{float(v):+.3f}"))
    return md(df)


def t_thr_xgb(root: Path, ds: str) -> str:
    df = pd.read_csv(root / "thresholds" / ds / "summary.csv")
    df = df[df.model == "XGBoost"].copy()
    df["rule"] = df["rule"].map(RULES)
    df["tp/fp/fn"] = df["tp/fp/fn"].map(lambda x: " / ".join(f"{int(v):,}" for v in x.split("/")))
    df = df[["rule", "alerts", "alert_rate_%", "tp/fp/fn", "precision", "recall", "f1", "savings"]]
    df.columns = ["規則", "警示數", "警示比例 %", "抓到 / 誤報 / 漏掉", "Precision", "Recall", "F1", "節省率"]
    return md(df)


def t_thr_all(root: Path, ds: str) -> str:
    df = pd.read_csv(root / "thresholds" / ds / "summary.csv")
    p = df.pivot(index="model", columns="rule", values="savings").loc[df["model"].unique()]
    p = p[[c for c in RULES if c in p.columns]].rename(columns=RULES).reset_index().rename(columns={"model": "演算法"})
    return md(p)


def t_cost(root: Path, ds: str) -> str:
    df = pd.read_csv(root / "final_model" / ds / "cost_sensitivity.csv")
    df = df[df.model == "XGBoost"]
    p = df.pivot(index="C_a", columns="rule", values="savings").reset_index()
    alerts = df[df.rule == "cost_global"].set_index("C_a")["alerts"]
    p["損失最小的警示數"] = p["C_a"].map(alerts).map(lambda v: f"{int(v):,}")
    p = p[["C_a"] + list(FINAL_RULES) + ["損失最小的警示數"]].rename(columns=FINAL_RULES)
    p["C_a"] = p["C_a"].map(lambda v: f"{v:,.0f}")
    return md(p)


def t_drift(root: Path, ds: str) -> str:
    df = pd.read_csv(root / "final_model" / ds / "cost_threshold_drift.csv")
    df["C_a"] = df["C_a"].map(lambda v: f"{v:,.0f}")
    df = df.rename(columns={"pooled OOF (used)": "合併 OOF（採用）", "test oracle": "test 最佳"})
    df.columns = [c.replace("fold ", "第 ") + (" 折" if c.startswith("fold ") else "") for c in df.columns]
    for c in df.columns[1:]:
        df[c] = df[c].map(lambda v: f"{v:.4f}")
    return md(df)


def t_imp(root: Path, ds: str) -> str:
    df = pd.read_csv(root / "final_model" / ds / "importance.csv")
    df = df.sort_values("perm_pr_auc_drop", ascending=False).head(10)
    df = df[["group", "mean_abs_shap_random_test", "mean_abs_shap_frauds", "perm_pr_auc_drop", "gain_share"]]
    df.columns = ["特徵（群組）", "平均 SHAP 絕對值（隨機交易）", "平均 SHAP 絕對值（詐騙）", "打亂後 PR-AUC 下降", "gain 佔比"]
    return md(df)


def t_cell(root: Path, ds: str) -> str:
    df = pd.read_csv(root / "final_model" / ds / "cell_profile.csv")
    for c in df.columns:  # integer-valued medians (counts, hours) print without decimals
        if df[c].dtype.kind == "f" and (df[c].dropna() % 1 == 0).all() and df[c].abs().max() >= 1:
            df[c] = df[c].astype("Int64")
    return md(df if LANG == "en" else df.rename(columns=CELL_COLS))  # source columns are already English


def t_abl(root: Path, ds: str) -> str:
    df = pd.read_csv(root / "ablation" / ds / "summary.csv")
    df["model"] = df["model"].replace(SHORT)
    df["variant"] = df["variant"].replace({"no_history": "拿掉過去紀錄", "with_balances": "加回餘額欄位"})
    df = df[["variant", "model", "CV all", "CV variant", "CV change", "folds lower", "test all", "test variant",
             "test change"]]
    df.columns = ["版本", "模型", "CV（全部特徵）", "CV（此版本）", "CV 變化", "變差的折數", "Test（全部）",
                  "Test（此版本）", "Test 變化"]
    for c in ["CV 變化", "Test 變化"]:
        df[c] = df[c].map(lambda v: drop0(f"{float(v):+.3f}"))
    return md(df)


def t_stack(root: Path, ds: str) -> str:
    df = pd.read_csv(root / "stacking" / ds / "results.csv")
    keep = ["xgb", "mlp", "ae", "xgb+mlp+ae", "xgb+mlp", "all 11", "mean z (xgb+mlp+ae)"]
    df = df[df.model.isin(keep)].set_index("model").loc[keep].reset_index()
    df["vs XGBoost（95% CI）"] = [("—" if pd.isna(d) else
                                  f"{drop0(f'{d:+.3f}')} [{drop0(f'{lo:+.3f}')}, {drop0(f'{hi:+.3f}')}]")
                                 for d, lo, hi in zip(df.diff_vs_xgb, df.diff_ci_lo, df.diff_ci_hi)]
    df["抓到 / 誤報 / 漏掉"] = [f"{int(a):,} / {int(b):,} / {int(c):,}" for a, b, c in zip(df.tp, df.fp, df.fn)]
    df["比 XGBoost 好的折數"] = [("—" if pd.isna(v) else f"{int(v)}/{int(n)}")
                               for v, n in zip(df["folds_better_than_xgb"], df["n_meta_folds"])]
    df = df[["model", "metacv_pr_auc", "比 XGBoost 好的折數", "test_pr_auc", "vs XGBoost（95% CI）", "抓到 / 誤報 / 漏掉",
             "f1", "savings"]]
    df.columns = ["模型", "meta-CV PR-AUC", "比 XGBoost 好的折數", "Test PR-AUC", "Test 差距 vs XGBoost（95% CI）",
                  "抓到 / 誤報 / 漏掉（損失最小）", "F1", "節省率"]
    return md(df)


def t_shuffle(root: Path, ds: str) -> str:
    assert ds == "sparkov", "the shuffled-CV experiment exists for Sparkov only"
    df = pd.read_csv(root / "cv_shuffle" / "sparkov" / "summary.csv")
    df = df[["model", "TimeSeriesSplit", "tss − test", "TSS last fold (5/6 of period)", "Shuffled StratifiedKFold",
             "shuffled − test", "Shuffled, grouped by card", "shuffled_grouped − test", "Locked test"]]
    df.columns = ["模型", "依時間 CV", "依時間 − test", "依時間最後一折", "打亂 CV", "打亂 − test", "打亂（同卡同組）", "同卡同組 − test", "Test"]
    return md(df)


def t_lc(root: Path, ds: str) -> str:
    df = pd.read_csv(root / "learning_curves" / ds / "learning_curves.csv")
    df["model"] = df["model"].replace(SHORT)
    df["strategy"] = df["strategy"].replace({"random": "隨機", "recent": "最近"})
    order = list(dict.fromkeys(zip(df["model"], df["strategy"])))
    p = df.pivot(index=["model", "strategy"], columns="frac", values="val_pr_auc").loc[order]
    p.columns = [f"{c:.0%}" for c in p.columns]
    return md(p.reset_index().rename(columns={"model": "模型", "strategy": "抽樣方式"}))


def t_reweight(root: Path, ds: str) -> str:
    assert ds == "paysim", "the re-weighting diagnostic exists for PaySim only"
    df = pd.read_csv(root / "diagnostics" / "paysim" / "imbalance_reweighted.csv")
    df.columns = ["模型 / 方法", "Test PR-AUC", "Test PR-AUC（詐騙加權回 train 比例 0.178%）", "Test 前半（第 549 小時以前）",
                  "Test 後半（第 549 小時之後）"]
    return md(df)


TABLES = {"folds": t_folds, "base": t_base, "perfold": t_perfold, "imb": t_imb, "thrxgb": t_thr_xgb,
          "thrall": t_thr_all, "cost": t_cost, "drift": t_drift, "imp": t_imp, "cell": t_cell, "abl": t_abl,
          "stack": t_stack, "shuffle": t_shuffle, "lc": t_lc, "reweight": t_reweight}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("template", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--root", type=Path, default=Path("results"))
    ap.add_argument("--lang", choices=["zh", "en"], default="zh", help="language of table headers and labels")
    args = ap.parse_args()
    global LANG
    LANG = args.lang
    text = args.template.read_text(encoding="utf-8")

    def repl(m: re.Match) -> str:
        name, _, ds = m.group(1).partition(":")
        return TABLES[name](args.root, ds)

    out = re.sub(r"^\{\{([a-z]+(?::[a-z]+)?)\}\}[ \t]*$", repl, text, flags=re.M)
    left = re.findall(r"\{\{.*?\}\}", out)
    if left:
        raise SystemExit(f"unreplaced placeholders: {left}")
    args.out.write_text(out, encoding="utf-8")
    print(f"written {args.out}")


if __name__ == "__main__":
    main()
