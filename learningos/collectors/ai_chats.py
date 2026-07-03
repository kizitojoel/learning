import json
import os
from datetime import datetime, timezone
from pathlib import Path
from learningos.config import CLAUDE_PROJECTS_DIR, IMPORTS_DIR
from learningos.session import session_start_dt


def _parse_jsonl_file(path: Path, start_ts: float) -> list[dict]:
    messages = []
    try:
        for line in path.read_text(errors="replace").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            # Claude Code JSONL: entries have a "timestamp" field
            ts_str = obj.get("timestamp") or obj.get("ts")
            if ts_str:
                try:
                    ts = datetime.fromisoformat(ts_str).timestamp()
                    if ts < start_ts:
                        continue
                except (ValueError, TypeError):
                    pass
            msg = obj.get("message", {})
            role = msg.get("role") or obj.get("role")
            content = msg.get("content") or obj.get("content") or ""
            if isinstance(content, list):
                # Extract text blocks
                text_parts = [
                    c.get("text", "") for c in content if isinstance(c, dict) and c.get("type") == "text"
                ]
                content = " ".join(text_parts)
            if role in ("user", "assistant") and content:
                messages.append({"role": role, "content": str(content)[:500]})
    except (PermissionError, FileNotFoundError):
        pass
    return messages


def _parse_drop_file(path: Path) -> list[dict]:
    try:
        raw = path.read_bytes()
    except (PermissionError, FileNotFoundError):
        return []

    # Skip binary files (images, executables, etc.)
    if b"\x00" in raw[:8192]:
        return [{"role": "imported", "content": f"[binary file: {path.name}]"}]

    text = raw.decode("utf-8", errors="replace")

    if path.suffix == ".json":
        try:
            data = json.loads(text)
            if isinstance(data, list):
                return [{"role": m.get("role", "unknown"), "content": str(m.get("content", ""))[:500]} for m in data if isinstance(m, dict)]
        except json.JSONDecodeError:
            pass

    return [{"role": "imported", "content": text[:2000]}]


class AiChatsCollector:
    name = "ai_chats"

    def collect(self, session: dict) -> dict:
        start_ts = session_start_dt(session).timestamp()
        results = []

        # Auto: Claude Code JSONL transcripts
        if CLAUDE_PROJECTS_DIR.exists():
            for proj_dir in CLAUDE_PROJECTS_DIR.iterdir():
                if not proj_dir.is_dir():
                    continue
                for jsonl_file in sorted(proj_dir.glob("*.jsonl")):
                    try:
                        mtime = jsonl_file.stat().st_mtime
                        if mtime < start_ts:
                            continue
                    except FileNotFoundError:
                        continue
                    msgs = _parse_jsonl_file(jsonl_file, start_ts)
                    if msgs:
                        results.append({"source": str(jsonl_file), "messages": msgs})

        # Manual: drop folder imports
        IMPORTS_DIR.mkdir(parents=True, exist_ok=True)
        imported_log = IMPORTS_DIR / ".imported"
        already_imported = set()
        if imported_log.exists():
            already_imported = set(imported_log.read_text().splitlines())

        newly_imported = []
        for drop_file in IMPORTS_DIR.iterdir():
            if drop_file.name.startswith(".") or not drop_file.is_file():
                continue
            if str(drop_file) in already_imported:
                continue
            msgs = _parse_drop_file(drop_file)
            if msgs:
                results.append({"source": str(drop_file), "messages": msgs})
                newly_imported.append(str(drop_file))

        if newly_imported:
            with imported_log.open("a") as f:
                f.write("\n".join(newly_imported) + "\n")

        return {"data": results, "count": len(results)}
