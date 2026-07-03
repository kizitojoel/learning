import re
from datetime import datetime, timezone
from pathlib import Path
from learningos.config import OBSIDIAN_VAULT, SUMMARIES_DIR


def _safe_filename(topic: str) -> str:
    safe = re.sub(r'[\\/:*?"<>|]', "-", topic)
    return safe.strip()


def write(session: dict, markdown: str) -> tuple[Path, Path]:
    start_dt = datetime.fromisoformat(session["start_time"])
    date_str = start_dt.strftime("%Y-%m-%d")
    topic = _safe_filename(session["topic"])
    filename = f"{date_str} — {topic}.md"

    OBSIDIAN_VAULT.mkdir(parents=True, exist_ok=True)
    obsidian_path = OBSIDIAN_VAULT / filename
    obsidian_path.write_text(markdown, encoding="utf-8")

    SUMMARIES_DIR.mkdir(parents=True, exist_ok=True)
    backup_path = SUMMARIES_DIR / f"{session['session_id']}.md"
    backup_path.write_text(markdown, encoding="utf-8")

    return obsidian_path, backup_path
