import json
from datetime import datetime, timezone
from learningos.config import ANTHROPIC_API_KEY, SUMMARIZER_MODEL, USE_API

_TEMPLATE = """\
# {date} — {topic}

## Session metadata
- **Session ID:** {session_id}
- **Start:** {start}
- **End:** {end}
- **Duration:** {duration}

## Main focus
{main_focus}

## Evidence collected

### Apps/windows
{apps}

### Browser/pages
{browser}

### Files modified
{files}

### Git/code activity
{git}

### Markdown notes
{markdown}

### AI conversations
{ai_chats}

### Other artifacts
{other}

## What I learned
{learned}

## What I built or changed
{built}

## Stuck points / open questions
{stuck}

## Suggested next actions
{next_actions}

## One-sentence website/public summary
{public_summary}
"""

_PROMPT = """You are a learning session summarizer. Given raw evidence from a coding/learning session, produce structured markdown notes.

Session topic: {topic}
Session data (JSON):
{data}

Fill in this template exactly. Be concise. Infer what was learned and built from the evidence.
For sections with no evidence, write "Nothing recorded."
For the public summary, write exactly one sentence suitable for a blog or Twitter.

Template:
{template}"""


def _fmt_duration(start: datetime, end: datetime) -> str:
    delta = end - start
    h, rem = divmod(int(delta.total_seconds()), 3600)
    m = rem // 60
    if h:
        return f"{h}h {m}m"
    return f"{m}m"


def _raw_fallback(session: dict, collected: dict) -> str:
    start_dt = datetime.fromisoformat(session["start_time"])
    end_dt = datetime.fromisoformat(session.get("end_time") or datetime.now(timezone.utc).isoformat())
    date_str = start_dt.strftime("%Y-%m-%d")
    topic = session["topic"]

    browser = collected.get("browser_history", {}).get("data", [])
    browser_md = "\n".join(f"- {v.get('title', '')} — {v.get('url', '')}" for v in browser[:20]) or "Nothing recorded."

    files = collected.get("files", {}).get("data", [])
    files_md = "\n".join(f"- {f['path']}" for f in files[:30]) or "Nothing recorded."

    git = collected.get("git", {}).get("data", [])
    git_lines = []
    for repo in git:
        git_lines.append(f"**{repo['repo']}**")
        for c in repo.get("commits", []):
            git_lines.append(f"  - {c}")
    git_md = "\n".join(git_lines) or "Nothing recorded."

    md_files = collected.get("markdown", {}).get("data", [])
    md_md = "\n".join(f"- {f['path']}" for f in md_files[:10]) or "Nothing recorded."

    ai = collected.get("ai_chats", {}).get("data", [])
    ai_md = f"{len(ai)} conversation(s) collected." if ai else "Nothing recorded."

    term = collected.get("terminal", {}).get("data", [])
    term_md = "\n".join(f"- `{c['command']}`" for c in term[:20]) or "Nothing recorded."

    return _TEMPLATE.format(
        date=date_str,
        topic=topic,
        session_id=session["session_id"],
        start=start_dt.strftime("%H:%M"),
        end=end_dt.strftime("%H:%M"),
        duration=_fmt_duration(start_dt, end_dt),
        main_focus=f"Topic: {topic}",
        apps="Not collected (ActivityWatch not installed).",
        browser=browser_md,
        files=files_md,
        git=git_md,
        markdown=md_md,
        ai_chats=ai_md,
        other=term_md,
        learned="*(Paste this into Claude/ChatGPT to generate this section.)*",
        built="*(Paste this into Claude/ChatGPT to generate this section.)*",
        stuck="*(Paste this into Claude/ChatGPT to generate this section.)*",
        next_actions="*(Paste this into Claude/ChatGPT to generate this section.)*",
        public_summary="*(Paste this into Claude/ChatGPT to generate this section.)*",
    )


def _api_summary(session: dict, collected: dict) -> str:
    import anthropic

    start_dt = datetime.fromisoformat(session["start_time"])
    end_dt = datetime.fromisoformat(session.get("end_time") or datetime.now(timezone.utc).isoformat())
    date_str = start_dt.strftime("%Y-%m-%d")
    topic = session["topic"]

    data_str = json.dumps(collected, indent=2, default=str)[:30000]

    template_filled = _TEMPLATE.format(
        date=date_str,
        topic=topic,
        session_id=session["session_id"],
        start=start_dt.strftime("%H:%M"),
        end=end_dt.strftime("%H:%M"),
        duration=_fmt_duration(start_dt, end_dt),
        main_focus="{main_focus}",
        apps="{apps}",
        browser="{browser}",
        files="{files}",
        git="{git}",
        markdown="{markdown}",
        ai_chats="{ai_chats}",
        other="{other}",
        learned="{learned}",
        built="{built}",
        stuck="{stuck}",
        next_actions="{next_actions}",
        public_summary="{public_summary}",
    )

    prompt = _PROMPT.format(
        topic=topic,
        data=data_str,
        template=template_filled,
    )

    client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
    response = client.messages.create(
        model=SUMMARIZER_MODEL,
        max_tokens=4096,
        messages=[{"role": "user", "content": prompt}],
    )
    return response.content[0].text


def summarize(session: dict, collected: dict) -> str:
    if USE_API:
        try:
            return _api_summary(session, collected)
        except Exception as e:
            print(f"  [warn] API summarization failed ({e}), falling back to raw dump")
    return _raw_fallback(session, collected)
