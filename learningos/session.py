import json
import uuid
from datetime import datetime, timezone
from learningos.config import ACTIVE_SESSION_FILE, SESSIONS_DIR


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def start_session(topic: str) -> dict:
    if ACTIVE_SESSION_FILE.exists():
        raise RuntimeError(
            "A session is already active. Run `learn stop` first."
        )
    SESSIONS_DIR.mkdir(parents=True, exist_ok=True)
    session = {
        "session_id": datetime.now().strftime("%Y%m%d-%H%M%S"),
        "topic": topic,
        "start_time": _now_iso(),
        "end_time": None,
        "status": "active",
    }
    ACTIVE_SESSION_FILE.write_text(json.dumps(session, indent=2))
    return session


def get_active_session() -> dict | None:
    if not ACTIVE_SESSION_FILE.exists():
        return None
    return json.loads(ACTIVE_SESSION_FILE.read_text())


def end_session(session: dict) -> dict:
    session["end_time"] = _now_iso()
    session["status"] = "complete"
    ACTIVE_SESSION_FILE.write_text(json.dumps(session, indent=2))
    return session


def clear_active_session():
    if ACTIVE_SESSION_FILE.exists():
        ACTIVE_SESSION_FILE.unlink()


def session_start_dt(session: dict) -> datetime:
    return datetime.fromisoformat(session["start_time"])
