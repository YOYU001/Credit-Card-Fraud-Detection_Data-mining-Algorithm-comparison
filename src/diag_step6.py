"""Step-6 follow-up diagnostics (user questions 2026-12-14): LR on Sparkov, AE training rows, SVM ULB test > CV.

Usage: python src/diag_step6.py <repo_root> <out_json>   (output kept in results/baselines/diagnostics_step6.json)

Uses CV fold 5 (train = folds before it, validation = fold 5) for LR variants, so the
test set is not used for any comparison that could influence a choice.
"""
import sys, time, json, warnings
from sklearn.exceptions import ConvergenceWarning
import numpy as np
sys.path.insert(0, sys.argv[1]); sys.path.insert(0, sys.argv[1] + "/src")
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, SplineTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
import sklearn.neural_network as nn
from common import load_dataset, time_folds, stratified_cap, model_scores, SEED
from models import MODELS

out = {}

# ---------- 1. Autoencoder trains on normal rows only ----------
ds = load_dataset("ulb")
folds, _ = time_folds(ds.y_train)
tr, va = folds[0]
seen = {}
orig_fit = nn.MLPRegressor.fit
def spy_fit(self, X, y):
    seen["rows"] = len(X); seen["X_is_target"] = bool(np.array_equal(X, y))
    return orig_fit(self, X, y)
nn.MLPRegressor.fit = spy_fit
try:
    ae = MODELS["ae"].build(bottleneck=4)
    ae.fit(ds.X_train[tr], ds.y_train[tr])
finally:
    nn.MLPRegressor.fit = orig_fit
out["ae"] = {"fold1_train_rows": int(len(tr)), "fold1_train_frauds": int(ds.y_train[tr].sum()),
             "fold1_normal_rows": int((ds.y_train[tr] == 0).sum()),
             "rows_seen_by_MLPRegressor": seen["rows"], "target_equals_input": seen["X_is_target"]}
print("AE", out["ae"], flush=True)

# ---------- 2. SVM on ULB: sensitivity to which 50k rows are sampled ----------
def svm_run(train_idx, eval_X, eval_y, seed):
    idx = train_idx[stratified_cap(ds.y_train[train_idx], 50_000, seed)]
    m = MODELS["svm"].build(C=1.0).fit(ds.X_train[idx], ds.y_train[idx])
    return average_precision_score(eval_y, model_scores(m, eval_X))

seeds = range(10)
all_tr = np.arange(len(ds.y_train))
test_scores = [svm_run(all_tr, ds.X_test, ds.y_test, s) for s in seeds]
fold_scores = {f"fold{i + 1}": [svm_run(ftr, ds.X_train[fva], ds.y_train[fva], s) for s in seeds]
               for i, (ftr, fva) in enumerate(folds)}
# bootstrap CI of the saved test PR-AUC (97 frauds)
pred = np.load(sys.argv[1] + "/data/predictions/ulb/svm.npz")
rng = np.random.default_rng(SEED); yt = ds.y_test; st = pred["test_score"]
boot = []
for _ in range(1000):
    b = rng.integers(0, len(yt), len(yt))
    if yt[b].sum(): boot.append(average_precision_score(yt[b], st[b]))
out["svm_ulb"] = {"test_by_seed": [round(x, 3) for x in test_scores],
                  "test_mean_std": [round(float(np.mean(test_scores)), 3), round(float(np.std(test_scores)), 3)],
                  "folds_by_seed": {k: [round(x, 3) for x in v] for k, v in fold_scores.items()},
                  "folds_mean_std": {k: [round(float(np.mean(v)), 3), round(float(np.std(v)), 3)] for k, v in fold_scores.items()},
                  "cv_mean_over_seeds": round(float(np.mean([np.mean(v) for v in fold_scores.values()])), 3),
                  "saved_test_bootstrap_95ci": [round(float(np.percentile(boot, 2.5)), 3), round(float(np.percentile(boot, 97.5)), 3)],
                  "test_frauds": int(yt.sum())}
print("SVM", out["svm_ulb"], flush=True)

# ---------- 3. LR on Sparkov: preprocessing check + nonlinearity check ----------
ds = load_dataset("sparkov")
f = ds.features
cat_cols = [i for i, n in enumerate(f) if n.startswith("category=")]
num_cols = [i for i, n in enumerate(f) if not n.startswith("category=")]
folds, _ = time_folds(ds.y_train)
tr, va = folds[-1]
Xtr, ytr, Xva, yva = ds.X_train[tr], ds.y_train[tr], ds.X_train[va], ds.y_train[va]

lr = MODELS["lr"].build(C=1.0).fit(Xtr, ytr)
Z = lr.named_steps["scale"].transform(Xtr[stratified_cap(ytr, 200_000, SEED)])  # random rows, not the earliest
nonconst = Xtr.std(0) > 0
onehot_ok = bool(np.allclose(Xtr[:, cat_cols].sum(1), 1.0))
out["lr_preproc"] = {"n_features": len(f), "n_onehot_category_cols": len(cat_cols), "onehot_rows_sum_to_1": onehot_ok,
                     "scaled_mean_absmax_random200k": round(float(np.abs(Z[:, nonconst].mean(0)).max()), 3),
                     "scaled_std_range_random200k": [round(float(Z[:, nonconst].std(0).min()), 3), round(float(Z[:, nonconst].std(0).max()), 3)],
                     "unscaled_std_range": [round(float(Xtr.std(0).min()), 3), round(float(Xtr.std(0).max()), 3)]}
print("LR preproc", out["lr_preproc"], flush=True)

from sklearn.base import BaseEstimator, TransformerMixin
class CatInteract(BaseEstimator, TransformerMixin):
    """[splines(numeric), one-hot, one-hot x scaled numeric]; scaler/splines fit on training rows only."""
    def fit(self, X, y=None):
        self.s_ = StandardScaler().fit(X[:, num_cols]); self.sp_ = SplineTransformer(n_knots=6, degree=3).fit(self.s_.transform(X[:, num_cols])); return self
    def transform(self, X):
        z = self.s_.transform(X[:, num_cols]).astype(np.float32); c = X[:, cat_cols]
        inter = (c[:, :, None] * z[:, None, :]).reshape(len(X), -1)
        return np.hstack([self.sp_.transform(z).astype(np.float32), c, inter])

sub = stratified_cap(ytr, 400_000, SEED)
Xs, ys = Xtr[sub], ytr[sub]
def lr_variant(name, prep, X=None, y=None):
    X = Xs if X is None else X; y = ys if y is None else y
    t0 = time.time()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        m = Pipeline([("prep", prep), ("model", LogisticRegression(C=1.0, max_iter=3000))]).fit(X, y)
    r = {"n_iter": int(m.named_steps["model"].n_iter_.max()),
         "convergence_warnings": sum(issubclass(w.category, ConvergenceWarning) for w in caught),"train_rows": len(y), "val_pr_auc": round(average_precision_score(yva, m.predict_proba(Xva)[:, 1]), 3),
         "train_pr_auc": round(average_precision_score(y, m.predict_proba(X)[:, 1]), 3), "s": round(time.time() - t0)}
    print(name, r, flush=True); return r

sp_ct = lambda: ColumnTransformer([
        ("sp", Pipeline([("s", StandardScaler()), ("sp", SplineTransformer(n_knots=6, degree=3))]), num_cols),
        ("cat", "passthrough", cat_cols)])
out["lr_variants_fold5"] = {"val_frauds": int(yva.sum()), "val_prevalence": round(float(yva.mean()), 4)}
out["lr_variants_fold5"]["lr_plain_full_fold_train"] = lr_variant("plain full", StandardScaler(), Xtr, ytr)
for k, p in {"lr_plain": StandardScaler(), "lr_unscaled": "passthrough", "lr_splines": sp_ct(),
             "lr_splines+category_x_numeric": Pipeline([("ci", CatInteract()), ("s2", StandardScaler())])}.items():
    out["lr_variants_fold5"][k] = lr_variant(k, p)
# reference: XGB best-config fold-5 score from step 6
j = json.load(open(sys.argv[1] + "/results/baselines/sparkov/models/xgb.json"))
best_cfg = [cfg for cfg in j["configs"] if cfg["params"] == j["best_params"]][0]
out["lr_variants_fold5"]["xgb_step6_fold5"] = round(best_cfg["folds"][-1]["pr_auc"], 3)
json.dump(out, open(sys.argv[2], "w"), indent=2)
print(json.dumps(out, indent=2))
