import os
import tempfile
from datetime import timezone
from pathlib import Path
from learningos.config import WATCH_DIR, EXCLUDE_DIRS, EXCLUDE_EXTENSIONS
from learningos.session import session_start_dt


def _should_exclude(path: Path) -> bool:
    for part in path.parts:
        if part in EXCLUDE_DIRS:
            return True
    return path.suffix in EXCLUDE_EXTENSIONS


class FilesCollector:
    name = "files"

    def collect(self, session: dict) -> dict:
        if not WATCH_DIR.exists():
            return {"error": f"{WATCH_DIR} not found", "data": []}

        start_dt = session_start_dt(session)
        start_ts = start_dt.timestamp()

        modified = []
        for root, dirs, files in os.walk(WATCH_DIR):
            dirs[:] = [d for d in dirs if d not in EXCLUDE_DIRS]
            for fname in files:
                fpath = Path(root) / fname
                if _should_exclude(fpath):
                    continue
                try:
                    mtime = fpath.stat().st_mtime
                    if mtime >= start_ts:
                        modified.append(
                            {
                                "path": str(fpath),
                                "mtime": fpath.stat().st_mtime,
                            }
                        )
                except (PermissionError, FileNotFoundError):
                    continue

        modified.sort(key=lambda x: x["mtime"])
        return {"data": modified, "count": len(modified)}
