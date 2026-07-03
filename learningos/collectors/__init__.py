import json
from datetime import datetime
from learningos.config import RAW_DIR
from learningos.collectors.browser_history import BrowserHistoryCollector
from learningos.collectors.files import FilesCollector
from learningos.collectors.git import GitCollector
from learningos.collectors.terminal import TerminalCollector
from learningos.collectors.ai_chats import AiChatsCollector
from learningos.collectors.markdown import MarkdownCollector
from learningos.collectors.activitywatch import ActivityWatchCollector


ALL_COLLECTORS = [
    ActivityWatchCollector,
    BrowserHistoryCollector,
    FilesCollector,
    MarkdownCollector,
    GitCollector,
    TerminalCollector,
    AiChatsCollector,
]


def collect_all(session: dict) -> dict:
    results = {}
    for CollectorClass in ALL_COLLECTORS:
        name = CollectorClass.name
        print(f"  collecting {name}...", flush=True)
        try:
            collector = CollectorClass()
            results[name] = collector.collect(session)
        except Exception as e:
            results[name] = {"error": str(e), "data": []}

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    raw_path = RAW_DIR / f"{session['session_id']}.json"
    raw_path.write_text(json.dumps({"session": session, "evidence": results}, indent=2))
    print(f"  raw data saved to {raw_path}", flush=True)
    return results
