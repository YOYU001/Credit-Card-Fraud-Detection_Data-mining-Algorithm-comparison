"""Stage, check for files that must never be committed, commit and push.

Refuses to commit when a staged path is a secret/ignored area (.env, data/,
background_info/, .claude/settings.local.json) or a file larger than the size
limit. Appends the Co-Authored-By trailer if the message lacks it.

Usage:
    python .claude/skills/step-wrapup/scripts/safe_commit_push.py -m "Title" [-m "body ..."]
        [--exclude PATH ...] [--no-push] [--max-mb 20] [--dry-run]
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

FORBIDDEN_PREFIXES = (".env", "data/", "background_info/", ".claude/settings.local.json")
TRAILER = "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"


def git(*args: str, check: bool = True) -> str:
    r = subprocess.run(["git", *args], capture_output=True, text=True, encoding="utf-8")
    if check and r.returncode != 0:
        sys.exit(f"git {' '.join(args)} failed:\n{r.stderr.strip()}")
    return r.stdout


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("-m", "--message", action="append", required=True, help="commit message paragraph (repeatable)")
    p.add_argument("--exclude", action="append", default=[], help="path to leave unstaged (repeatable)")
    p.add_argument("--no-push", action="store_true")
    p.add_argument("--max-mb", type=float, default=20.0, help="refuse files larger than this")
    p.add_argument("--dry-run", action="store_true", help="stage and check only; do not commit")
    a = p.parse_args()

    root = Path(git("rev-parse", "--show-toplevel").strip())
    git("add", "-A")
    for path in a.exclude:
        git("restore", "--staged", "--", path, check=False)

    staged = [s for s in git("diff", "--cached", "--name-only").splitlines() if s]
    if not staged:
        sys.exit("Nothing staged; nothing to commit.")

    bad = [s for s in staged if s == ".env" or s.startswith(FORBIDDEN_PREFIXES)]
    big = [s for s in staged if (root / s).is_file() and (root / s).stat().st_size > a.max_mb * 1024 ** 2]
    if bad or big:
        git("reset", "-q")
        msg = []
        if bad:
            msg.append("forbidden paths staged: " + ", ".join(bad))
        if big:
            msg.append(f"files over {a.max_mb} MB: " + ", ".join(big))
        sys.exit("REFUSED, staging undone. " + "; ".join(msg))

    print(f"Staged {len(staged)} file(s):")
    for s in staged:
        print("  " + s)
    if a.dry_run:
        print("Dry run: not committing.")
        return

    message = "\n\n".join(a.message)
    if TRAILER not in message:
        message += "\n\n" + TRAILER
    r = subprocess.run(["git", "commit", "-q", "-F", "-"], input=message, text=True, encoding="utf-8",
                       capture_output=True)
    if r.returncode != 0:
        sys.exit("git commit failed:\n" + r.stderr.strip())
    print(git("log", "--oneline", "-1").strip())

    if not a.no_push:
        r = subprocess.run(["git", "push"], capture_output=True, text=True, encoding="utf-8")
        if r.returncode != 0:
            sys.exit("git push failed:\n" + r.stderr.strip())
        print("Pushed: " + (r.stderr.strip().splitlines() or ["ok"])[-1])


if __name__ == "__main__":
    main()
