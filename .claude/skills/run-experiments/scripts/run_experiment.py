"""Run one experiment of steps 6-10 for one or all datasets, with logging, then build its report.

Calls the experiment's script in src/ with the project's conda interpreter (not `conda run`,
which buffers output), appends to logs/<experiment>_<ds>.log, and finally builds the report.

Experiments:
    baselines        step 6: 11 algorithms (src/baselines.py)
    imbalance        step 7a: class weight / undersampling / SMOTE / ADASYN (src/imbalance.py)
    thresholds       step 7b: threshold rules from saved scores (src/thresholds.py; no training)
    cv_shuffle       step 7c: shuffled vs time-ordered CV, Sparkov only (src/cv_shuffle.py)
    learning_curves  step 7d: learning curves on a fixed validation period (src/learning_curves.py)
    final_model      step 8a: final XGBoost + cost threshold, cost sensitivity, SHAP, case studies (src/final_model.py)
    ablation         step 8b / 10: feature-group ablations (Sparkov no history; PaySim no history,
                     PaySim + forbidden balance columns) (src/ablation.py)
    stacking         step 9: LR meta-learner on the saved OOF scores vs XGBoost (src/stacking.py)

Usage:
    python .claude/skills/run-experiments/scripts/run_experiment.py --experiment baselines --dataset ulb [--models lr,xgb] [--force]
    python .claude/skills/run-experiments/scripts/run_experiment.py --experiment imbalance --dataset all --report-only
    python .claude/skills/run-experiments/scripts/run_experiment.py --experiment cv_shuffle
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]

# script, datasets it supports, whether it takes --dataset, whether training and report are separate
EXPERIMENTS = {
    "baselines": ("baselines.py", ["ulb", "sparkov", "paysim"], True, True),
    "imbalance": ("imbalance.py", ["ulb", "sparkov", "paysim"], True, True),
    "thresholds": ("thresholds.py", ["ulb", "sparkov", "paysim"], True, False),
    "cv_shuffle": ("cv_shuffle.py", ["sparkov"], False, True),
    "learning_curves": ("learning_curves.py", ["ulb", "sparkov", "paysim"], True, True),
    "final_model": ("final_model.py", ["ulb", "sparkov", "paysim"], True, False),
    "ablation": ("ablation.py", ["sparkov", "paysim"], True, True),
    "stacking": ("stacking.py", ["ulb", "sparkov", "paysim"], True, False),
}
# extra command run once after all datasets succeeded (cross-dataset figure)
POST = {
    "stacking": ["--figure"],
}


def run(cmd: list[str], log: Path) -> int:
    with log.open("a", encoding="utf-8") as fh:
        fh.write(f"\n$ {' '.join(cmd)}\n")
        fh.flush()
        env = {**os.environ, "PYTHONUTF8": "1"}  # children print "±"; keep the whole log UTF-8
        return subprocess.call(cmd, cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT, env=env)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--experiment", required=True, choices=list(EXPERIMENTS))
    ap.add_argument("--dataset", default="all", choices=["ulb", "sparkov", "paysim", "all"])
    ap.add_argument("--models", default=None, help="comma-separated model keys (default: the experiment's own list)")
    ap.add_argument("--force", action="store_true", help="re-run runs that already have results")
    ap.add_argument("--report-only", action="store_true", help="skip training, rebuild tables and figures")
    ap.add_argument("--python", default=sys.executable, help="interpreter (default: the one running this script)")
    args = ap.parse_args()

    script, supported, takes_ds, split_report = EXPERIMENTS[args.experiment]
    script = ROOT / "src" / script
    datasets = supported if args.dataset == "all" else [args.dataset]
    if any(d not in supported for d in datasets):
        print(f"{args.experiment} supports only {supported}")
        return 2
    (ROOT / "logs").mkdir(exist_ok=True)
    status = 0
    for ds in datasets:
        log = ROOT / "logs" / f"{args.experiment}_{ds}.log"
        base = [args.python, str(script)] + (["--dataset", ds] if takes_ds else [])
        if not split_report:  # computes and writes its report in one go
            if args.report_only:
                print(f"{args.experiment} has no report-only mode (it always recomputes everything); "
                      "run it without --report-only")
                return 2
            if args.models or args.force:
                print(f"note: {args.experiment} has no --models / --force (it always recomputes everything)")
            rc = run(base, log)
            print(f"{ds}: exit code {rc} (log: {log})")
            status |= rc
            continue
        if not args.report_only:
            cmd = base + (["--models", args.models] if args.models else []) + (["--force"] if args.force else [])
            rc = run(cmd, log)
            print(f"{ds}: training exit code {rc} (log: {log})")
            status |= rc
            if rc != 0:
                print(f"{ds}: TRAINING FAILED, report not rebuilt (old summary kept). See the log.")
                continue
        rc = run(base + ["--report"], log)
        print(f"{ds}: report exit code {rc} -> results/{args.experiment}/{ds}/summary.md")
        status |= rc
    post = POST.get(args.experiment)
    if post and status == 0 and args.dataset == "all":  # never mix a fresh run with stale results
        rc = run([args.python, str(script)] + post, ROOT / "logs" / f"{args.experiment}_figure.log")
        print(f"cross-dataset figure: exit code {rc}")
        status |= rc
    return 1 if status else 0


if __name__ == "__main__":
    raise SystemExit(main())
