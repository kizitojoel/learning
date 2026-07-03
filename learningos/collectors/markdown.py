from pathlib import Path
from learningos.collectors.files import FilesCollector


class MarkdownCollector:
    name = "markdown"

    def collect(self, session: dict) -> dict:
        base = FilesCollector().collect(session)
        md_files = [f for f in base.get("data", []) if f["path"].endswith(".md")]

        enriched = []
        for f in md_files:
            entry = {"path": f["path"], "mtime": f["mtime"], "preview": []}
            try:
                lines = Path(f["path"]).read_text(errors="replace").splitlines()
                entry["preview"] = lines[:10]
            except (PermissionError, FileNotFoundError):
                pass
            enriched.append(entry)

        return {"data": enriched, "count": len(enriched)}
