import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path


def _elapsed(start_iso: str) -> str:
    start = datetime.fromisoformat(start_iso)
    if start.tzinfo is None:
        start = start.replace(tzinfo=timezone.utc)
    delta = datetime.now(timezone.utc) - start
    h, rem = divmod(int(delta.total_seconds()), 3600)
    m = rem // 60
    if h:
        return f"{h}h {m}m"
    return f"{m}m"


def cmd_start(args):
    from learningos.session import start_session
    try:
        session = start_session(args.topic)
    except RuntimeError as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)
    print(f"Session started: [{session['session_id']}] {session['topic']}")
    print(f"Start time: {session['start_time']}")


def cmd_status(args):
    from learningos.session import get_active_session
    from learningos.config import WATCH_DIR

    session = get_active_session()
    if not session:
        print("No active session. Run `learn start \"topic\"` to begin.")
        return

    print(f"Topic:   {session['topic']}")
    print(f"ID:      {session['session_id']}")
    print(f"Started: {session['start_time']}")
    print(f"Elapsed: {_elapsed(session['start_time'])}")

    # Show last 3 recently modified files under WATCH_DIR
    if WATCH_DIR.exists():
        start = datetime.fromisoformat(session["start_time"])
        if start.tzinfo is None:
            start = start.replace(tzinfo=timezone.utc)
        start_ts = start.timestamp()
        recent = []
        for p in WATCH_DIR.rglob("*"):
            if not p.is_file():
                continue
            parts = set(p.parts)
            if ".git" in parts or "node_modules" in parts or "__pycache__" in parts:
                continue
            try:
                if p.stat().st_mtime >= start_ts:
                    recent.append((p.stat().st_mtime, p))
            except (PermissionError, FileNotFoundError):
                continue
        recent.sort(reverse=True)
        if recent:
            print("\nRecently modified:")
            for _, path in recent[:3]:
                print(f"  {path}")


def cmd_stop(args):
    from learningos.session import get_active_session, end_session, clear_active_session
    from learningos.collectors import collect_all
    from learningos.summarizer import summarize
    from learningos import obsidian_writer

    session = get_active_session()
    if not session:
        print("No active session.", file=sys.stderr)
        sys.exit(1)

    print(f"Stopping session: {session['topic']}")
    session = end_session(session)

    print("Collecting evidence...")
    collected = collect_all(session)

    for name, result in collected.items():
        count = result.get("count", len(result.get("data", [])))
        err = result.get("error", "")
        status = f"{count} items" if not err else f"skipped ({err})"
        print(f"  [{name}] {status}")

    print("Summarizing...")
    markdown = summarize(session, collected)

    obsidian_path, backup_path = obsidian_writer.write(session, markdown)
    clear_active_session()

    print(f"\nNote written to: {obsidian_path}")
    print(f"Backup at:       {backup_path}")


def main():
    parser = argparse.ArgumentParser(
        prog="learn",
        description="LearningOS — local session monitor",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_start = sub.add_parser("start", help="Start a new learning session")
    p_start.add_argument("topic", help="Topic or goal for this session")
    p_start.set_defaults(func=cmd_start)

    p_stop = sub.add_parser("stop", help="Stop the session and write an Obsidian note")
    p_stop.set_defaults(func=cmd_stop)

    p_status = sub.add_parser("status", help="Show current session status")
    p_status.set_defaults(func=cmd_status)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
