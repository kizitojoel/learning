import shutil
import sqlite3
import tempfile
from datetime import datetime, timezone
from learningos.config import CHROME_HISTORY_DB
from learningos.session import session_start_dt

# Chrome timestamps: microseconds since 1601-01-01
_CHROME_EPOCH_DELTA = 11644473600  # seconds between 1601-01-01 and 1970-01-01


def _chrome_ts_to_dt(chrome_ts: int) -> datetime:
    unix_seconds = chrome_ts / 1_000_000 - _CHROME_EPOCH_DELTA
    return datetime.fromtimestamp(unix_seconds, tz=timezone.utc)


def _dt_to_chrome_ts(dt: datetime) -> int:
    unix_seconds = dt.timestamp()
    return int((unix_seconds + _CHROME_EPOCH_DELTA) * 1_000_000)


class BrowserHistoryCollector:
    name = "browser"

    def collect(self, session: dict) -> dict:
        if not CHROME_HISTORY_DB.exists():
            return {"error": "Chrome history DB not found", "data": []}

        start_dt = session_start_dt(session)
        start_chrome_ts = _dt_to_chrome_ts(start_dt)

        with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as tmp:
            tmp_path = tmp.name
        shutil.copy2(CHROME_HISTORY_DB, tmp_path)

        entries = []
        try:
            conn = sqlite3.connect(tmp_path)
            conn.row_factory = sqlite3.Row
            cur = conn.cursor()
            cur.execute(
                """
                SELECT u.url, u.title, v.visit_time
                FROM visits v
                JOIN urls u ON v.url = u.id
                WHERE v.visit_time >= ?
                ORDER BY v.visit_time ASC
                """,
                (start_chrome_ts,),
            )
            for row in cur.fetchall():
                entries.append(
                    {
                        "url": row["url"],
                        "title": row["title"],
                        "visit_time": _chrome_ts_to_dt(row["visit_time"]).isoformat(),
                    }
                )
            conn.close()
        finally:
            import os
            os.unlink(tmp_path)

        return {"data": entries, "count": len(entries)}
