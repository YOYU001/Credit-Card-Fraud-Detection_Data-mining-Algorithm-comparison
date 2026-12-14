# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

All project rules (datasets, algorithms, evaluation protocol, leakage rules, repo conventions) live in `AGENTS.md`, shared with other AI agents. Keep them there, not here. Current status and decisions: `Progress.md`.

@AGENTS.md

## User commands

- **「小插播」** = urgent new information from the user. Whenever a message contains「小插播」, stop what you are doing (whatever the task or step), read it first and handle it first. Then tell the user where you paused and resume the interrupted work.
- **Context reminder**: when the conversation's context usage exceeds about 100,000 tokens, remind the user to run `/compact` (say it at the end of your reply, once per crossing). Before suggesting it, make sure `Progress.md` is up to date so nothing is lost when the context is summarized.

## Claude Code specifics

- **Long-running Python** (pip installs, training on the 1.8M-row Sparkov data): call the env's interpreter directly, `C:\Users\User\anaconda3\envs\data_mining_final_project\python.exe`, and redirect output to a log file. `conda run` buffers all output until the process exits, so a stalled job looks identical to a working one.
- **Subagent workflow** (`.claude/agents/`): run `code-review` on changed code before each commit, and `qa` after each finished pipeline step or experiment. Both are read-only and report problems; the main session applies fixes. Use `research` for dataset docs and report citations.
- No source code, tests or lint config exist yet. When `src/` gains entry points or tests, add the run / single-test commands here.
