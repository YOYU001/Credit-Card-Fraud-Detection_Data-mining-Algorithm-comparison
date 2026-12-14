"""Run the step-6 baseline experiment for one or both datasets, with logging, then build the report.

Calls src/baselines.py with the project's conda interpreter (not `conda run`, which
buffers output), writes logs/baselines_<ds>.log, and finally runs --report.

Usage:
    python .claude/skills/run-baselines/scripts/run_baselines.py --dataset ulb [--models lr,xgb] [--force]
    python .claude/skills/run-baselines/scripts/run_baselines.py --dataset all --report-only
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
SCRIPT = ROOT / "src" / "baselines.py"


def run(cmd: list[str], log: Path) -> int:
    with log.open("a", encoding="utf-8") as fh:
        fh.write(f"\n$ {' '.join(cmd)}\n")
        fh.flush()
        env = {**os.environ, "PYTHONUTF8": "1"}  # child prints "±"; keep the whole log UTF-8
        return subprocess.call(cmd, cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT, env=env)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["ulb", "sparkov", "all"])
    ap.add_argument("--models", default=None, help="comma-separated model keys (default: all 11)")
    ap.add_argument("--force", action="store_true", help="re-run models that already have results")
    ap.add_argument("--report-only", action="store_true", help="skip training, rebuild tables and figures")
    ap.add_argument("--python", default=sys.executable, help="interpreter (default: the one running this script)")
    args = ap.parse_args()

    (ROOT / "logs").mkdir(exist_ok=True)
    datasets = ["ulb", "sparkov"] if args.dataset == "all" else [args.dataset]
    status = 0
    for ds in datasets:
        log = ROOT / "logs" / f"baselines_{ds}.log"
        if not args.report_only:
            cmd = [args.python, str(SCRIPT), "--dataset", ds]
            if args.models:
                cmd += ["--models", args.models]
            if args.force:
                cmd.append("--force")
            rc = run(cmd, log)
            print(f"{ds}: training exit code {rc} (log: {log})")
            status |= rc
            if rc != 0:
                print(f"{ds}: TRAINING FAILED, report not rebuilt (old summary kept). See the log.")
                continue
        rc = run([args.python, str(SCRIPT), "--dataset", ds, "--report"], log)
        print(f"{ds}: report exit code {rc} -> results/baselines/{ds}/summary.md")
        status |= rc
    return 1 if status else 0


if __name__ == "__main__":
    raise SystemExit(main())
