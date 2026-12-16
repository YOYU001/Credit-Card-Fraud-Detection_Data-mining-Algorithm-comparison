"""Cross-dataset figures for the report (step 11).

Reads only saved result tables under results/ (no model is trained) and writes
PNG figures that put ULB, Sparkov and PaySim side by side:

  fig1_protocol.png    evaluation protocol (time split + TimeSeriesSplit), schematic
  fig2_algorithms.png  11 algorithms x 3 datasets: CV PR-AUC (mean +- std) and test PR-AUC
  fig3_imbalance.png   change in CV PR-AUC from imbalance handling (4 models x 4 methods x 3 datasets)
  fig4_threshold_features.png  (a) savings by threshold rule, final XGBoost, test
                               (b) feature ablations, CV PR-AUC
It also copies the per-dataset figures the report reuses (COPIED) into the same
folder, so every report figure is in one place.

Usage (repo root):
  python src/report_figures.py [--root results] [--out results/report_figures]
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle

import plot_style as ps

DATASETS = ["ulb", "sparkov", "paysim"]
DS_LABEL = {"ulb": "ULB", "sparkov": "Sparkov", "paysim": "PaySim"}
MODEL_ORDER = ["XGBoost", "MLP", "Random Forest", "AdaBoost", "Decision Tree", "SVM (RBF)", "KNN",
               "Logistic Regression", "Naive Bayes", "Isolation Forest", "Autoencoder"]
CV_COLOR = ps.INK
TEST_COLOR = ps.SERIES[2]  # green: not the legit/fraud class colours


def mean_std(s: str) -> tuple[float, float]:
    m, sd = s.split("±")
    return float(m), float(sd)


def fig_protocol(out: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 2.3))
    ax.set_xlim(0, 100)
    ax.set_ylim(-0.6, 6.6)
    ax.axis("off")
    # outer split
    ax.add_patch(Rectangle((0, 5.6), 80, 0.8, color=ps.LEGIT, alpha=0.25, lw=0))
    ax.add_patch(Rectangle((80, 5.6), 20, 0.8, color=ps.FRAUD, alpha=0.6, lw=0))
    ax.text(40, 6.0, "Train period (model selection only)", ha="center", va="center", fontsize=8)
    ax.text(90, 6.0, "Test period\n(scored once)", ha="center", va="center", fontsize=7.5)
    # inner TimeSeriesSplit(5): train grows, validation = next block
    blk = 80 / 6
    for k in range(1, 6):
        y = 5.6 - k
        ax.add_patch(Rectangle((0, y), blk * k, 0.7, color=ps.LEGIT, alpha=0.55, lw=0))
        ax.add_patch(Rectangle((blk * k, y), blk, 0.7, color=ps.SERIES[3], alpha=0.85, lw=0))
        ax.text(-1, y + 0.35, f"fold {k}", ha="right", va="center", fontsize=7.5, color=ps.INK_2)
    ax.text(81, 3.0, "1. grid search: best config = max mean CV PR-AUC\n"
                     "2. threshold chosen on out-of-fold scores\n"
                     "3. refit on the whole train period\n"
                     "4. score the test period once",
            ha="left", va="center", fontsize=7.2, color=ps.INK)
    ax.add_patch(Rectangle((0, -0.5), 3, 0.4, color=ps.LEGIT, alpha=0.55, lw=0))
    ax.text(4, -0.3, "CV training rows (resampling / scaling fit here only)", va="center", fontsize=7.2)
    ax.add_patch(Rectangle((45, -0.5), 3, 0.4, color=ps.SERIES[3], alpha=0.85, lw=0))
    ax.text(49, -0.3, "validation block (natural fraud ratio)", va="center", fontsize=7.2)
    ax.set_title("Evaluation protocol (same for all three datasets; block sizes are schematic)", fontsize=9.5)
    ps.save(fig, out / "fig1_protocol.png")


def fig_algorithms(root: Path, out: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 3.5), sharey=True)
    y = np.arange(len(MODEL_ORDER))[::-1]
    for ax, ds in zip(axes, DATASETS):
        df = pd.read_csv(root / "baselines" / ds / "summary.csv").set_index("model")
        folds = pd.read_csv(root / "baselines" / ds / "folds.csv")
        cv = np.array([mean_std(df.loc[m, "cv_pr_auc"]) for m in MODEL_ORDER])
        test = df.loc[MODEL_ORDER, "test_pr_auc"].astype(float).to_numpy()
        ax.axhspan(-0.5, 1.5, color=ps.GRID, alpha=0.5, lw=0)  # unsupervised band
        ax.errorbar(cv[:, 0], y + 0.13, xerr=cv[:, 1], fmt="o", ms=4.5, color=CV_COLOR, ecolor=ps.AXIS,
                    elinewidth=1.4, capsize=0, label="CV mean ± std (model selection)")
        ax.plot(test, y - 0.13, "D", ms=4.5, mfc="white", mec=TEST_COLOR, mew=1.6, ls="none",
                label="Test (scored once)")
        best = int(np.argmax(cv[:, 0]))
        ax.annotate("best CV", (cv[best, 0], y[best] + 0.13), xytext=(0, 7), textcoords="offset points",
                    ha="center", fontsize=6.8, color=ps.INK_2)
        prev = folds["val_fraud_pct"].astype(float).mean() / 100
        ax.axvline(prev, color=ps.INK_2, ls=":", lw=1)
        ax.set_xlim(-0.02, 1.02)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
        ax.set_title(DS_LABEL[ds])
        ax.set_xlabel("PR-AUC")
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(MODEL_ORDER, fontsize=8)
    axes[0].text(0.98, 0.5, "unsupervised", transform=axes[0].get_yaxis_transform(), ha="right",
                 va="center", fontsize=6.8, color=ps.INK_2)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, bbox_to_anchor=(0.55, -0.04), fontsize=7.5)
    fig.suptitle("11 algorithms on 3 datasets (dotted line: mean CV no-skill PR-AUC = fraud rate)",
                 fontsize=9.5, x=0.02, ha="left")
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    ps.save(fig, out / "fig2_algorithms.png")


def fig_imbalance(root: Path, out: Path) -> None:
    models = ["Logistic Regression", "Random Forest", "XGBoost", "MLP"]
    methods = ["Class weight", "Undersampling", "SMOTE", "ADASYN"]
    short = {"Class weight": "weight", "Undersampling": "under", "SMOTE": "SMOTE", "ADASYN": "ADASYN"}
    mat = np.zeros((len(models), len(methods) * 3))
    for j, ds in enumerate(DATASETS):
        df = pd.read_csv(root / "imbalance" / ds / "summary.csv")
        for i, m in enumerate(models):
            for k, meth in enumerate(methods):
                v = df[(df.model == m) & (df.method == meth)]["d_cv_vs_none"].iloc[0]
                mat[i, j * 4 + k] = float(v)
    lim = 0.12
    cmap = LinearSegmentedColormap.from_list("div", [ps.FRAUD, "#eeeeee", ps.LEGIT])
    fig, ax = plt.subplots(figsize=(7.4, 2.3))
    ax.imshow(np.clip(mat, -lim, lim), cmap=cmap, vmin=-lim, vmax=lim, aspect="auto")
    for i in range(mat.shape[0]):
        for c in range(mat.shape[1]):
            ax.text(c, i, f"{mat[i, c]:+.3f}".replace("0.", "."), ha="center", va="center", fontsize=6.6,
                    color=ps.INK)
    for j in (1, 2):
        ax.axvline(j * 4 - 0.5, color="white", lw=3)
    ax.set_xticks(range(12))
    ax.set_xticklabels([short[m] for m in methods] * 3, fontsize=7)
    ax.set_yticks(range(len(models)))
    ax.set_yticklabels(["LR", "RF", "XGBoost", "MLP"], fontsize=8)
    for j, ds in enumerate(DATASETS):
        ax.text(j * 4 + 1.5, -0.62, DS_LABEL[ds], ha="center", va="bottom", fontsize=8.5, weight="bold")
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    ax.set_title("Imbalance handling: change in CV PR-AUC vs natural ratio (blue = better, orange = worse)",
                 fontsize=9, pad=24)
    ps.save(fig, out / "fig3_imbalance.png")


def fig_threshold_features(root: Path, out: Path) -> None:
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.4, 3.3), gridspec_kw={"width_ratios": [1, 1.15]})
    rules = [("f1_pooled", "max-F1"), ("cost_global", "cost-min (used)"),
             ("cost_amount_aware", "amount-aware"), ("oracle", "test oracle (ref.)")]
    colors = [ps.AXIS, ps.SERIES[0], ps.SERIES[3], "white"]
    w = 0.2
    for j, ds in enumerate(DATASETS):
        df = pd.read_csv(root / "thresholds" / ds / "summary.csv")
        df = df[df.model == "XGBoost"].set_index("rule")
        for k, (r, lab) in enumerate(rules):
            v = float(df.loc[r, "savings"])
            a.bar(j + (k - 1.5) * w, v, w * 0.92, color=colors[k], edgecolor=ps.INK_2 if r == "oracle" else "none",
                  lw=0.8, ls="--" if r == "oracle" else "-", label=lab if j == 0 else None)
            if r == "cost_global":
                a.text(j + (k - 1.5) * w, v + 0.015, f"{v:.3f}", ha="center", fontsize=6.6)
    a.set_xticks(range(3))
    a.set_xticklabels([DS_LABEL[d] for d in DATASETS])
    a.set_ylim(0, 1.05)
    a.set_ylabel("Savings on test (1 − cost / fraud amount)")
    a.set_title("(a) Threshold rule, final XGBoost")
    a.legend(fontsize=6.6, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2)
    a.grid(axis="x", visible=False)

    models = ["XGBoost", "Random Forest", "MLP", "Logistic Regression"]
    abbr = ["XGB", "RF", "MLP", "LR"]
    rows = []
    for ds, var, lab, col in [("sparkov", "no_history", "Sparkov − card history", ps.SERIES[1]),
                              ("paysim", "no_history", "PaySim − destination history", ps.SERIES[4]),
                              ("paysim", "with_balances", "PaySim + forbidden balances", ps.SERIES[6])]:
        df = pd.read_csv(root / "ablation" / ds / "summary.csv")
        df = df[df.variant == var].set_index("model")
        rows.append((lab, col, [float(df.loc[m, "CV change"]) for m in models]))
    x = np.arange(len(models))
    for k, (lab, col, vals) in enumerate(rows):
        bars = b.bar(x + (k - 1) * 0.27, vals, 0.25, color=col, label=lab)
        for bx, v in zip(bars, vals):
            b.text(bx.get_x() + bx.get_width() / 2, v + (0.015 if v > 0 else -0.015), f"{v:+.2f}",
                   ha="center", va="bottom" if v > 0 else "top", fontsize=6.3)
    b.axhline(0, color=ps.AXIS, lw=0.8)
    b.set_xticks(x)
    b.set_xticklabels(abbr)
    b.set_ylim(-0.25, 0.8)
    b.set_ylabel("Change in CV PR-AUC")
    b.set_title("(b) Feature ablation")
    b.legend(fontsize=6.6, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2)
    b.grid(axis="x", visible=False)
    fig.tight_layout()
    ps.save(fig, out / "fig4_threshold_features.png")


COPIED = {  # report name: source under --root
    "fig5_paysim_volume.png": "eda/paysim/volume_over_time.png",
    "fig6_sparkov_shap.png": "final_model/sparkov/shap_beeswarm.png",
    "fig7_paysim_learning_curves.png": "learning_curves/paysim/learning_curves.png",
    "fig8_sparkov_learning_curves.png": "learning_curves/sparkov/learning_curves.png",
    "figA1_stacking.png": "stacking/stacking.png",
    "figA2_sparkov_cv_shuffle.png": "cv_shuffle/sparkov/cv_shuffle.png",
    "figA3_paysim_shap.png": "final_model/paysim/shap_beeswarm.png",
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=Path("results"))
    ap.add_argument("--out", type=Path, default=Path("results/report_figures"))
    args = ap.parse_args()
    ps.apply()
    fig_protocol(args.out)
    fig_algorithms(args.root, args.out)
    fig_imbalance(args.root, args.out)
    fig_threshold_features(args.root, args.out)
    for name, src in COPIED.items():
        shutil.copyfile(args.root / src, args.out / name)
    print(f"figures written to {args.out}")


if __name__ == "__main__":
    main()
