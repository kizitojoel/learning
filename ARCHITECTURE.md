# LearningOS — Engineering Overview

## How it works

When you run `learn start`, a session record is written to disk. When you run `learn stop`, seven collectors run in sequence, each scraping a different data source. The raw evidence is saved as JSON, passed to the summarizer, and the resulting markdown is written to your Obsidian vault.

```
learn start "topic"
      │
      ▼
data/sessions/active.json          ← session metadata (ID, topic, start time)

learn stop
      │
      ├── collect_all(session)
      │     ├── activitywatch  → stub (not installed)
      │     ├── browser        → Chrome SQLite history
      │     ├── files          → modified files under ~/Desktop/Projects
      │     ├── markdown       → .md files + 10-line previews
      │     ├── git            → commits + diffs across all repos
      │     ├── terminal       → ~/.zsh_history commands
      │     └── ai_chats       → Claude Code JSONL + drop folder
      │
      ├── data/raw/<session_id>.json   ← full evidence dump
      │
      ├── summarizer(session, evidence)
      │     └── Claude API (claude-haiku-4-5) or raw fallback
      │
      └── ~/learning/YYYY-MM-DD — Topic.md   ← Obsidian note
          data/summaries/<session_id>.md      ← local backup
```

---

## File structure

```
learningos/
  config.py           — all paths and constants; loads .env
  session.py          — read/write active.json
  collectors/
    __init__.py       — collect_all(): runs all collectors, saves raw JSON
    browser_history.py
    files.py
    git.py
    terminal.py
    ai_chats.py
    markdown.py
    activitywatch.py  — stub
  summarizer.py       — builds prompt, calls Claude API, raw fallback
  obsidian_writer.py  — writes .md to Obsidian vault + local backup
  cli.py              — argparse CLI (start / stop / status)
```

---

## Collectors

### browser_history.py
Chrome holds a write lock on its SQLite history DB while running. The collector copies it to a temp file first, then queries the `urls` and `visits` tables filtered to the session time window.

Chrome stores timestamps as microseconds since **1601-01-01** (Windows FILETIME), not Unix epoch. The conversion is:
```python
unix_ts = chrome_ts / 1_000_000 - 11_644_473_600
```

### files.py
Walks `~/Desktop/Projects` recursively, skipping `.git`, `node_modules`, `__pycache__`, `.venv`. Returns every file whose `mtime` is >= session start.

### git.py
Finds all `.git` directories up to 3 levels deep under `~/Desktop/Projects`. For each repo, runs:
- `git log --since=<start> --oneline` — commits made during session
- `git diff --name-only HEAD@{<start>}..HEAD` — files changed

### terminal.py
Parses `~/.zsh_history`. When `EXTENDED_HISTORY` is on (the common case), each line is:
```
: 1234567890:0;the command
```
The leading timestamp is used to filter to the session window. Without timestamps, falls back to the last 50 lines.

Sensitive commands are redacted with a regex that catches `password`, `token`, `secret`, `key`, `auth`, `bearer`, `api_key`.

### ai_chats.py
Two sources:
1. **Auto** — scans `~/.claude/projects/*/` for `.jsonl` files modified since session start. Each line is a JSON object; extracts `role` + `content` from messages within the time window.
2. **Manual drop folder** — any `.txt`, `.json`, or `.md` file placed in `imports/ai_chats/` is parsed once and logged to `.imported` so it isn't processed twice.

### markdown.py
Reuses `FilesCollector`, filters to `.md` files, and reads the first 10 lines of each as a preview.

---

## Summarizer

With `ANTHROPIC_API_KEY` set, the raw evidence dict is serialized to JSON (capped at 30,000 chars to stay within token budget) and sent to `claude-haiku-4-5` with a prompt that asks it to fill the note template.

Without an API key, the same template is filled with the raw evidence formatted as markdown lists, with placeholder text in the synthesis sections for manual completion.

---

## Session state

Only one session can be active at a time. State lives in `data/sessions/active.json`:

```json
{
  "session_id": "20260625-143012",
  "topic": "building learningos",
  "start_time": "2026-06-25T14:30:12+00:00",
  "end_time": null,
  "status": "active"
}
```

`learn stop` sets `end_time` and `status: "complete"`, then deletes the file after the note is written.

---

## Shell integration

A zsh function in `~/.zshrc` wraps the CLI in a subshell so the `cd` doesn't affect your working directory:

```zsh
learn() {
  (cd ~/Desktop/Projects/learning && python3 -m learningos.cli "$@")
}
```

---

## Configuration

All paths are derived from `config.py` relative to the project root — no hardcoded absolute paths in the collectors. Environment variables are loaded from `.env` at import time; real env vars take precedence over the file.
