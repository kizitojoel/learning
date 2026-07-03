import re
from datetime import datetime, timezone
from learningos.config import ZSH_HISTORY_FILE
from learningos.session import session_start_dt

_EXTENDED_RE = re.compile(r"^: (\d+):\d+;(.+)$")
_SENSITIVE_RE = re.compile(
    r"(password|passwd|token|secret|key|auth|bearer|api_key)\s*[=:]?\s*\S+",
    re.IGNORECASE,
)


def _redact(cmd: str) -> str:
    return _SENSITIVE_RE.sub("[REDACTED]", cmd)


class TerminalCollector:
    name = "terminal"

    def collect(self, session: dict) -> dict:
        if not ZSH_HISTORY_FILE.exists():
            return {"error": "~/.zsh_history not found", "data": []}

        start_ts = session_start_dt(session).timestamp()
        commands = []
        has_timestamps = False

        try:
            raw = ZSH_HISTORY_FILE.read_bytes().decode("utf-8", errors="replace")
        except PermissionError:
            return {"error": "permission denied reading ~/.zsh_history", "data": []}

        for line in raw.splitlines():
            m = _EXTENDED_RE.match(line)
            if m:
                has_timestamps = True
                ts = int(m.group(1))
                if ts >= start_ts:
                    commands.append(
                        {
                            "timestamp": datetime.fromtimestamp(ts, tz=timezone.utc).isoformat(),
                            "command": _redact(m.group(2)),
                        }
                    )
            elif not has_timestamps:
                # No timestamps — include all recent lines as best-effort
                commands.append({"timestamp": None, "command": _redact(line)})

        if not has_timestamps:
            # Return only last 50 without timestamps
            commands = commands[-50:]

        return {"data": commands, "count": len(commands), "has_timestamps": has_timestamps}
