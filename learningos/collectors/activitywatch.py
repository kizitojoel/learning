class ActivityWatchCollector:
    name = "activitywatch"

    def collect(self, session: dict) -> dict:
        return {"status": "not_installed", "data": []}
