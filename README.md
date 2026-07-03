# LearningOS

A local CLI session monitor for macOS that passively collects evidence of what you worked on and writes a structured markdown note to your Obsidian vault when you stop.

No manual note-taking required.

## Setup

### 1. Install dependencies

```zsh
cd ~/Desktop/Projects/learning
pip3 install anthropic   # optional — only needed for AI summarization
```

### 2. Activate the shell command

```zsh
source ~/.zshrc
```

The `learn` function was added to `~/.zshrc` automatically. It runs the CLI from the project directory without changing your current working directory.

### 3. (Optional) Enable AI summarization

Export your Anthropic API key before starting a session:

```zsh
export ANTHROPIC_API_KEY=sk-ant-...
```

Without a key, `learn stop` writes a raw evidence dump you can paste into Claude or ChatGPT to fill in the synthesis sections.

### 4. Grant Full Disk Access to Terminal (for Chrome history)

System Preferences → Privacy & Security → Full Disk Access → add your terminal app.

Without this, Chrome history collection is silently skipped.

---

## Usage

```zsh
learn start "topic"   # begin a session
learn status          # show elapsed time + recently modified files
learn stop            # collect evidence, summarize, write Obsidian note
```

### AI transcript imports

**Claude Code transcripts** are collected automatically from `~/.claude/projects/`.

For **Claude.ai or ChatGPT** conversations, export the chat as `.txt`, `.json`, or `.md` and drop it into:

```
~/Desktop/Projects/learning/imports/ai_chats/
```

Files in this folder are processed once (tracked via `.imported` log) and included in the next `learn stop`.

---

## What gets collected

| Source | How |
|--------|-----|
| Chrome browser history | SQLite query (session time window) |
| Files modified | `find` under `~/Desktop/Projects` |
| Git commits + diffs | `git log --since` across all repos |
| Terminal commands | `~/.zsh_history` (EXTENDED_HISTORY format) |
| Markdown files | `.md` files modified + 10-line preview |
| AI conversations | Claude Code JSONL + drop folder imports |
| App windows | Stub (ActivityWatch not installed) |

Sensitive terminal commands (passwords, tokens, API keys) are redacted automatically.

---

## Output

Notes are written to `~/learning/YYYY-MM-DD — Topic.md` (your Obsidian vault).

A backup copy is saved to `data/summaries/<session_id>.md`.

Raw collected evidence (for debugging or manual review) is saved to `data/raw/<session_id>.json`.

---

## Note template

```
# YYYY-MM-DD — Topic
## Session metadata
## Main focus
## Evidence collected
### Apps/windows
### Browser/pages
### Files modified
### Git/code activity
### Markdown notes
### AI conversations
### Other artifacts
## What I learned
## What I built or changed
## Stuck points / open questions
## Suggested next actions
## One-sentence website/public summary
```

---

## Data privacy

All data stays local. Nothing is sent anywhere unless `ANTHROPIC_API_KEY` is set, in which case collected evidence is sent to the Anthropic API for summarization. The API key is never stored on disk.
