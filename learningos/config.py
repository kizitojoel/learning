import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent


def _load_dotenv():
    env_file = PROJECT_ROOT / ".env"
    if not env_file.exists():
        return
    for line in env_file.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and value and key not in os.environ:
            os.environ[key] = value


_load_dotenv()

DATA_DIR = PROJECT_ROOT / "data"
SESSIONS_DIR = DATA_DIR / "sessions"
RAW_DIR = DATA_DIR / "raw"
SUMMARIES_DIR = DATA_DIR / "summaries"
IMPORTS_DIR = PROJECT_ROOT / "imports" / "ai_chats"

OBSIDIAN_VAULT = Path.home() / "learning"
WATCH_DIR = Path.home() / "Desktop" / "Projects"

ACTIVE_SESSION_FILE = SESSIONS_DIR / "active.json"

CHROME_HISTORY_DB = (
    Path.home()
    / "Library"
    / "Application Support"
    / "Google"
    / "Chrome"
    / "Default"
    / "History"
)
ZSH_HISTORY_FILE = Path.home() / ".zsh_history"
CLAUDE_PROJECTS_DIR = Path.home() / ".claude" / "projects"

ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY", "")
USE_API = bool(ANTHROPIC_API_KEY)
SUMMARIZER_MODEL = "claude-haiku-4-5-20251001"

EXCLUDE_DIRS = {".git", "node_modules", "__pycache__", ".venv", "venv", ".DS_Store"}
EXCLUDE_EXTENSIONS = {".pyc", ".pyo", ".o", ".class", ".so", ".dylib"}
