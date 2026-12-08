"""Per-game NBA extras, downloaded once and cached as JSON lines under .cache/nba/:

- **Betting lines** from ESPN's public (undocumented) API: the scoreboard lists each day's games,
  and each game's summary keeps its spread and total (`pickcenter`) after it's played. Upcoming
  games carry odds on the scoreboard itself.
- **Rotations** from nba_api's `gamerotation`: every stint each player was on the court.

Both are append-only and resumable: rerunning fetches only games not already cached.
`python -m fantasygm.data.nbaextra odds 2023 2024 2025 2026` (or `rotations`) runs a download.
"""

from __future__ import annotations

import json
import logging
import re
import sys
import time
from datetime import date, timedelta
from pathlib import Path
from typing import Iterable

log = logging.getLogger(__name__)

ESPN = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba"
ESPN_PAUSE = 0.25
NBA_PAUSE = 0.6
ESPN_TEAMS = {"GS": "GSW", "NY": "NYK", "SA": "SAS", "NO": "NOP", "UTAH": "UTA", "WSH": "WAS", "BRK": "BKN",
              "PHO": "PHX", "CHO": "CHA"}


def nba_team(abbr: str) -> str:
    return ESPN_TEAMS.get(abbr.upper(), abbr.upper())


def _cached(path: Path, key: str) -> set[str]:
    if not path.exists():
        return set()
    out = set()
    for line in path.read_text().splitlines():
        try:
            out.add(str(json.loads(line)[key]))
        except (json.JSONDecodeError, KeyError):
            continue
    return out


def _append(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(json.dumps(row) + "\n")


def parse_line(home: str, away: str, details: str | None, spread: float | None,
               total: float | None) -> tuple[float | None, float | None]:
    """(expected home margin, total) from an ESPN odds entry. `details` reads like "BOS -5.5"."""
    margin = None
    m = re.match(r"\s*([A-Z]+)\s+(-?\d+(?:\.\d+)?)", details or "")
    if m:
        fav, pts = nba_team(m.group(1)), abs(float(m.group(2)))
        if fav == home:
            margin = pts
        elif fav == away:
            margin = -pts
    elif (details or "").strip().upper() in ("EVEN", "PK", "PICK"):
        margin = 0.0
    if margin is None and spread is not None:
        margin = -float(spread)  # ESPN's spread is the home team's line
    return margin, (float(total) if total is not None else None)


def season_days(season: int, today: date | None = None) -> list[date]:
    """Every day of a regular season (mid-October to mid-April), up to today."""
    today = today or date.today()
    d, end = date(season, 10, 15), min(date(season + 1, 4, 20), today + timedelta(days=7))
    out = []
    while d <= end:
        out.append(d)
        d += timedelta(days=1)
    return out


def fetch_odds(seasons: Iterable[int], cache_dir: str | Path = ".cache/nba", today: date | None = None,
               start: date | None = None) -> int:
    """Spread and total for every regular-season game of `seasons` (from `start`, if given).
    Returns games added."""
    import requests

    session = requests.Session()
    added = 0
    today = today or date.today()
    for season in seasons:
        path = Path(cache_dir) / f"odds-{season}.jsonl"
        have = _cached(path, "event")
        for day in season_days(season, today):
            if start and day < start:
                continue
            try:
                board = session.get(f"{ESPN}/scoreboard", params={"dates": day.strftime("%Y%m%d")}, timeout=30).json()
            except Exception as e:
                log.warning("ESPN scoreboard %s: %s", day, e)
                continue
            time.sleep(ESPN_PAUSE)
            for ev in board.get("events", []):
                comp = ev["competitions"][0]
                if comp.get("type", {}).get("abbreviation") not in (None, "STD", "RS") or str(ev["id"]) in have:
                    continue
                if ev.get("season", {}).get("type") not in (None, 2):  # 2 = regular season
                    continue
                teams = {c["homeAway"]: nba_team(c["team"]["abbreviation"]) for c in comp["competitors"]}
                final = comp.get("status", {}).get("type", {}).get("completed", False)
                odds = comp.get("odds") or []
                if final or not odds:
                    try:
                        summary = session.get(f"{ESPN}/summary", params={"event": ev["id"]}, timeout=30).json()
                        odds = summary.get("pickcenter") or odds
                    except Exception as e:
                        log.warning("ESPN summary %s: %s", ev["id"], e)
                        continue
                    time.sleep(ESPN_PAUSE)
                if not odds:
                    continue
                o = odds[0]
                margin, total = parse_line(teams.get("home", ""), teams.get("away", ""), o.get("details"),
                                           o.get("spread"), o.get("overUnder"))
                if margin is None and total is None:
                    continue
                if not final:  # upcoming lines move: don't cache them as final
                    continue
                _append(path, {"event": str(ev["id"]), "day": day.isoformat(), "home": teams.get("home"),
                               "away": teams.get("away"), "margin": margin, "total": total})
                have.add(str(ev["id"]))
                added += 1
    return added


def upcoming_odds(days: Iterable[date]) -> dict[tuple[date, str, str], tuple[float | None, float | None]]:
    """(day, home, away) -> (expected home margin, total) for games not yet played."""
    import requests

    out = {}
    for day in days:
        try:
            board = requests.get(f"{ESPN}/scoreboard", params={"dates": day.strftime("%Y%m%d")}, timeout=30).json()
        except Exception as e:
            log.warning("ESPN scoreboard %s: %s", day, e)
            continue
        for ev in board.get("events", []):
            comp = ev["competitions"][0]
            teams = {c["homeAway"]: nba_team(c["team"]["abbreviation"]) for c in comp["competitors"]}
            for o in (comp.get("odds") or [])[:1]:
                out[(day, teams.get("home"), teams.get("away"))] = parse_line(
                    teams.get("home", ""), teams.get("away", ""), o.get("details"), o.get("spread"), o.get("overUnder"))
        time.sleep(ESPN_PAUSE)
    return out


NO_RETURN_DAYS = 7  # an "Out" player without a return date: assume out this long
SUSPENSION_DAYS = 2


def fetch_injuries(today: date | None = None) -> list[dict]:
    """Every NBA player on ESPN's injury list: name, team, status (Out, Day-To-Day, Suspension),
    the first day he's expected back (`back`, a date), and ESPN's note."""
    import requests

    today = today or date.today()
    data = requests.get(f"{ESPN}/injuries", timeout=30).json()
    out = []
    for team in data.get("injuries", []):
        for e in team.get("injuries", []):
            a = e.get("athlete", {})
            status = e.get("status") or ""
            ret = (e.get("details") or {}).get("returnDate")
            if ret:
                back = date.fromisoformat(ret[:10])
            elif status == "Suspension":
                back = today + timedelta(days=SUSPENSION_DAYS)
            elif status == "Out":
                back = today + timedelta(days=NO_RETURN_DAYS)
            else:
                back = today
            out.append({
                "name": a.get("displayName", ""), "team": nba_team((a.get("team") or {}).get("abbreviation", "")),
                "status": status, "back": back, "note": e.get("shortComment", ""),
            })
    return out


def load_odds(seasons: Iterable[int], cache_dir: str | Path = ".cache/nba") -> dict[tuple[date, str, str], tuple]:
    """(day, home, away) -> (expected home margin, total), from the cache."""
    out = {}
    for season in seasons:
        path = Path(cache_dir) / f"odds-{season}.jsonl"
        if not path.exists():
            continue
        for line in path.read_text().splitlines():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            out[(date.fromisoformat(r["day"]), r["home"], r["away"])] = (r["margin"], r["total"])
    return out


def fetch_rotations(games: dict[str, int], cache_dir: str | Path = ".cache/nba", limit: int | None = None) -> int:
    """Every stint of every player for `games` (game id -> season), at most `limit` new games,
    oldest first. Returns games added."""
    from nba_api.stats.endpoints import gamerotation

    added = 0
    by_season: dict[int, list[str]] = {}
    for gid, season in games.items():
        by_season.setdefault(season, []).append(gid)
    for season, gids in sorted(by_season.items()):
        path = Path(cache_dir) / f"rotations-{season}.jsonl"
        have = _cached(path, "game")
        for gid in sorted(gids):
            if gid in have:
                continue
            if limit is not None and added >= limit:
                return added
            for attempt in range(3):
                try:
                    frames = gamerotation.GameRotation(game_id=gid, timeout=60).get_data_frames()
                    break
                except Exception as e:
                    log.warning("gamerotation %s (attempt %d): %s", gid, attempt + 1, e)
                    time.sleep(5 * (attempt + 1))
            else:
                continue
            stints = []
            for df in frames:
                for r in df.to_dict("records"):
                    stints.append([int(r["TEAM_ID"]), int(r["PERSON_ID"]), float(r["IN_TIME_REAL"] or 0) / 600,
                                   float(r["OUT_TIME_REAL"] or 0) / 600])  # tenths of seconds -> minutes
            _append(path, {"game": gid, "stints": stints})
            added += 1
            time.sleep(NBA_PAUSE)
    return added


def load_rotations(seasons: Iterable[int], cache_dir: str | Path = ".cache/nba") -> dict[str, list[list]]:
    """game id -> [[team id, player id, minute in, minute out], ...]."""
    out = {}
    for season in seasons:
        path = Path(cache_dir) / f"rotations-{season}.jsonl"
        if path.exists():
            for line in path.read_text().splitlines():
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                out[r["game"]] = r["stints"]
    return out


ROTATIONS_PER_UPDATE = 40  # bounds a first load's wait; the rest catch up on later days


def update_current(season: int, games: dict[str, int], cache_dir: str | Path = ".cache/nba",
                   rotations: bool = True) -> None:
    """Bring this season's cached lines (and rotations of `games`, game id -> season) up to date,
    at most once a day. Downloads only what's new since the last update."""
    cache_dir = Path(cache_dir)
    stamp = cache_dir / f"extras-{season}.updated"
    today = date.today()
    if stamp.exists() and stamp.read_text().strip() == today.isoformat():
        return
    have = [d for (d, _, _) in load_odds([season], cache_dir)]
    fetch_odds([season], cache_dir, today, start=max(have) - timedelta(days=1) if have else None)
    if rotations:
        fetch_rotations({g: s for g, s in games.items() if s == season}, cache_dir, ROTATIONS_PER_UPDATE)
    stamp.parent.mkdir(parents=True, exist_ok=True)
    stamp.write_text(today.isoformat())


def main(argv: list[str]) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    what, seasons = argv[0], [int(s) for s in argv[1:]]
    if what == "odds":
        print("odds: added", fetch_odds(seasons), "games", flush=True)
    elif what == "rotations":
        from fantasygm.data.nbalogs import load_game_logs
        from fantasygm.loader import current_season
        from fantasygm.models import Sport

        rows = load_game_logs(seasons, current=current_season(Sport.BASKETBALL))
        games = {r.game_id: r.season for r in rows}
        print(f"rotations: {len(games)} games", flush=True)
        print("rotations: added", fetch_rotations(games), "games", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
