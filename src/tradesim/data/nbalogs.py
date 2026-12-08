"""NBA box scores, one row per player per game, from nba_api (one request per season).

Past seasons are cached for good under .cache/nba/; the current season is refetched daily.
Every row carries its game date, so a backtest can ask what was known before any game.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import pandas as pd

log = logging.getLogger(__name__)

REQUEST_PAUSE = 0.6
COUNTING = ("MIN", "FGM", "FGA", "FG3M", "FG3A", "FTM", "FTA", "OREB", "DREB", "REB", "AST", "STL", "BLK", "TOV",
            "PF", "PTS")
# NBA.com listed positions -> the group a player's priors come from.
POSITION_GROUPS = {"G": "G", "G-F": "G", "F-G": "F", "F": "F", "F-C": "F", "C-F": "C", "C": "C"}


def season_string(start_year: int) -> str:
    return f"{start_year}-{(start_year + 1) % 100:02d}"


@dataclass
class GameRow:
    season: int  # start year
    game_id: str
    day: date
    player_id: int
    name: str
    team: str
    opp: str
    home: bool
    stats: dict[str, float]


def _fetch(path: Path, fetch, refresh: bool) -> pd.DataFrame:
    if path.exists() and not refresh:
        return pd.read_csv(path)
    df = fetch()
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    time.sleep(REQUEST_PAUSE)
    return df


def load_game_logs(seasons: list[int], current: int | None = None, cache_dir: str | Path = ".cache/nba",
                   refresh: bool = False) -> list[GameRow]:
    """Regular-season player game rows for `seasons` (start years), oldest first."""
    from nba_api.stats.endpoints import playergamelogs

    cache_dir = Path(cache_dir)
    rows: list[GameRow] = []
    for s in sorted(seasons):
        name = season_string(s)
        stamp = f"-{date.today().isoformat()}" if s == current else ""
        df = _fetch(
            cache_dir / f"gamelogs-{name}{stamp}.csv",
            lambda name=name: playergamelogs.PlayerGameLogs(
                season_nullable=name, season_type_nullable="Regular Season", timeout=60,
            ).get_data_frames()[0][["PLAYER_ID", "PLAYER_NAME", "TEAM_ABBREVIATION", "GAME_ID", "GAME_DATE",
                                    "MATCHUP", *COUNTING]],
            refresh and s == current,
        )
        for r in df.to_dict("records"):
            matchup = str(r["MATCHUP"])
            home = " vs. " in matchup
            opp = matchup.split(" vs. " if home else " @ ")[-1].strip()
            rows.append(GameRow(
                season=s, game_id=str(r["GAME_ID"]).split(".")[0].zfill(10), day=date.fromisoformat(str(r["GAME_DATE"])[:10]),
                player_id=int(r["PLAYER_ID"]), name=str(r["PLAYER_NAME"]), team=str(r["TEAM_ABBREVIATION"]),
                opp=opp, home=home, stats={k: float(r[k] or 0.0) for k in COUNTING},
            ))
    rows.sort(key=lambda r: (r.day, r.game_id, r.player_id))
    return rows


def load_positions(seasons: list[int], cache_dir: str | Path = ".cache/nba") -> dict[int, str]:
    """NBA id -> position group (G, F or C), latest season first."""
    from nba_api.stats.endpoints import playerindex

    out: dict[int, str] = {}
    for s in sorted(seasons):
        name = season_string(s)
        try:
            df = _fetch(
                Path(cache_dir) / f"positions-{name}.csv",
                lambda name=name: playerindex.PlayerIndex(season=name, league_id="00", timeout=60)
                .get_data_frames()[0][["PERSON_ID", "POSITION"]],
                False,
            )
        except Exception as e:  # positions only sharpen priors
            log.warning("Couldn't load NBA positions for %s: %s", name, e)
            continue
        for r in df.to_dict("records"):
            g = POSITION_GROUPS.get(str(r["POSITION"]))
            if g:
                out[int(r["PERSON_ID"])] = g
    return out
