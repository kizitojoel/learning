import subprocess
from pathlib import Path
from learningos.config import WATCH_DIR
from learningos.session import session_start_dt


def _find_git_repos(base: Path, max_depth: int = 3) -> list[Path]:
    repos = []
    for root, dirs, _ in __import__("os").walk(base):
        root_path = Path(root)
        depth = len(root_path.relative_to(base).parts)
        if depth >= max_depth:
            dirs.clear()
            continue
        if ".git" in dirs:
            repos.append(root_path)
            dirs.remove(".git")
        dirs[:] = [d for d in dirs if not d.startswith(".")]
    return repos


def _run(cmd: list[str], cwd: Path) -> str:
    try:
        result = subprocess.run(
            cmd, cwd=cwd, capture_output=True, text=True, timeout=10
        )
        return result.stdout.strip()
    except (subprocess.TimeoutExpired, FileNotFoundError):
        return ""


class GitCollector:
    name = "git"

    def collect(self, session: dict) -> dict:
        if not WATCH_DIR.exists():
            return {"error": f"{WATCH_DIR} not found", "data": []}

        start_dt = session_start_dt(session)
        since = start_dt.strftime("%Y-%m-%dT%H:%M:%S")
        repos = _find_git_repos(WATCH_DIR)

        repo_data = []
        for repo in repos:
            log = _run(
                ["git", "log", f"--since={since}", "--oneline", "--no-walk=unsorted"],
                repo,
            )
            # --no-walk doesn't work with --since; use standard log
            log = _run(
                ["git", "log", f"--since={since}", "--oneline"],
                repo,
            )
            changed_files = _run(
                ["git", "diff", "--name-only", f"HEAD@{{'{since}'}}..HEAD"],
                repo,
            )
            if not log and not changed_files:
                continue
            repo_data.append(
                {
                    "repo": str(repo),
                    "commits": log.splitlines() if log else [],
                    "changed_files": changed_files.splitlines() if changed_files else [],
                }
            )

        return {"data": repo_data, "count": len(repo_data)}
