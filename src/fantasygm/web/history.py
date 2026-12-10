"""Each day's title and playoff odds per league, so the page can show how they've moved.

One JSON file per league under .fantasygm/history (git-ignored, like the saved connections). The
newest outlook of a day replaces that day's entry; demo leagues don't change, so they aren't kept.
"""

from __future__ import annotations

import json
import re
from datetime import date
from pathlib import Path

from fantasygm.engine.simulator import SeasonOutlook

DIR = Path(".fantasygm/history")
KEEP = 365  # days


def _path(key: str, root: Path) -> Path:
    return root / f"{re.sub(r'[^A-Za-z0-9_.-]', '_', key)}.json"


def load(key: str, root: Path = DIR) -> list[dict]:
    try:
        return json.loads(_path(key, root).read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return []


def record(key: str, week: int, outlook: SeasonOutlook, root: Path = DIR, today: date | None = None) -> list[dict]:
    """Save today's odds for every team and return the league's history, oldest first."""
    day = (today or date.today()).isoformat()
    entry = {
        "date": day, "week": week,
        "title": {tid: round(o.title_odds, 4) for tid, o in outlook.teams.items()},
        "playoff": {tid: round(o.playoff_odds, 4) for tid, o in outlook.teams.items()},
    }
    entries = [e for e in load(key, root) if e.get("date") != day] + [entry]
    entries = sorted(entries, key=lambda e: e["date"])[-KEEP:]
    path = _path(key, root)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(entries))
    return entries
