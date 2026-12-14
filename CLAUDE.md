# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

All project rules (datasets, algorithms, evaluation protocol, leakage rules, repo conventions) live in `AGENTS.md`, shared with other AI agents. Keep them there, not here. Current status and decisions: `Progress.md`.

@AGENTS.md

## User commands

- **「小插播」** = urgent new information from the user. Whenever a message contains「小插播」, stop what you are doing (whatever the task or step), read it first and handle it first. Then tell the user where you paused and resume the interrupted work.
- **Turn repeated work into skills**: when a procedure has been done (or clearly will be done) more than once in this project, e.g. running an experiment and saving results, the leakage check, the end-of-step "update Progress.md + code-review + qa + commit + push" routine, package it as a project skill, commit it, and tell the user what was added. Prefer updating an existing skill over creating a near-duplicate. A skill is always a **set** = description file + the code that does the work:
  ```
  .claude/skills/<name>/
  ├── SKILL.md      # description (frontmatter `name` + `description` saying when to use it)
  └── scripts/      # the code the skill runs (Python, R, shell, …); the logic lives here, not inline in SKILL.md
  ```
  Write `SKILL.md` so the user can reread it any time to recall the skill: written in Traditional Chinese, with sections 用途 / 什麼時候用 / 怎麼執行 (exact command) / 輸入與輸出 / 注意事項. Scripts must run on their own with the project's conda env, take arguments instead of hard-coded paths, and be referenced from `SKILL.md` by relative path.
- **Context reminder**: when the conversation's context usage exceeds about 100,000 tokens, remind the user to run `/compact` (say it at the end of your reply, once per crossing). Before suggesting it, make sure `Progress.md` is up to date so nothing is lost when the context is summarized.

## Claude Code specifics

- **Long-running Python** (pip installs, training on the 1.8M-row Sparkov data): call the env's interpreter directly, `C:\Users\User\anaconda3\envs\data_mining_final_project\python.exe`, and redirect output to a log file. `conda run` buffers all output until the process exits, so a stalled job looks identical to a working one.
- **Subagent workflow** (`.claude/agents/`): run `code-review` on changed code before each commit, and `qa` after each finished pipeline step or experiment. Both are read-only and report problems; the main session applies fixes. Use `research` for dataset docs and report citations.
- Pipeline entry points (run from repo root with the env's python): `src/download_data.py` → `src/eda.py` → `src/preprocess.py` (then skill `leakage-check`) → `src/baselines.py` (step 6) → step 7: `src/imbalance.py`, `src/thresholds.py`, `src/cv_shuffle.py`, `src/learning_curves.py` → step 8: `src/final_model.py`, `src/ablation.py` (all share `src/runner.py` / `baselines.run_model`; step 9 `src/stacking.py` only reads the saved step-6 scores in `data/predictions/` and re-trains no base model; run any of them via skill `run-experiments --experiment <name>`). No test suite or lint config; the leakage checker is the regression test for Sparkov features.
