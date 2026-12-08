"""NBA projections and schedule from nba_api, cached daily under .cache/nba/.

Projections come from the minutes x per-minute-rates model (tradesim.data.nbamodel), fed with
every game of the last few seasons. If the game logs can't be loaded, the older blend is used:
this season's per-game stats shrunk toward last season, blended with the last 15 games.
The rest of the app only sees the BasketballProjections interface.
"""

from __future__ import annotations

import difflib
import logging
import time
from collections import defaultdict
from datetime import date, datetime
from pathlib import Path
from typing import Callable, Iterable

import pandas as pd

from tradesim.ids.crosswalk import normalize_name
from tradesim.models import Player, StatLine

log = logging.getLogger(__name__)

STAT_COLUMNS = {
    "FGM": "FGM", "FGA": "FGA", "FTM": "FTM", "FTA": "FTA", "FG3M": "3PM",
    "PTS": "PTS", "REB": "REB", "AST": "AST", "STL": "STL", "BLK": "BLK", "TOV": "TO",
}

# Platform team abbreviations that differ from NBA.com tricodes.
TEAM_ALIASES = {
    "GS": "GSW", "NY": "NYK", "SA": "SAS", "NO": "NOP", "PHO": "PHX", "UTAH": "UTA",
    "WSH": "WAS", "BRK": "BKN", "CHO": "CHA", "NOR": "NOP",
}

# NBA.com listed positions -> fantasy positions.
POSITIONS = {
    "G": ("PG", "SG"), "F": ("SF", "PF"), "C": ("C",),
    "G-F": ("SG", "SF"), "F-G": ("SG", "SF"), "F-C": ("PF", "C"), "C-F": ("PF", "C"),
}

PRIOR_GAMES = 10  # weight of last season, in games, when shrinking this season's stats
RECENT_WEIGHT = 0.3  # weight of the last-15-games sample
MIN_RECENT_GAMES = 5
REQUEST_PAUSE = 0.6  # seconds between nba_api requests
MODEL_SEASONS = 3  # seasons of game logs behind the model (careers for shooting, priors for rates)


def season_string(start_year: int) -> str:
    return f"{start_year}-{(start_year + 1) % 100:02d}"


def nba_tricode(abbr: str | None) -> str | None:
    if not abbr:
        return None
    up = abbr.upper()
    return TEAM_ALIASES.get(up, up)


def blend_projection(
    current: StatLine | None,
    current_gp: float,
    prior: StatLine | None,
    recent: StatLine | None,
    recent_gp: float,
) -> StatLine | None:
    """Combine this season, last season and recent games into one per-game projection."""
    if current and prior:
        w = current_gp / (current_gp + PRIOR_GAMES)
        base = {k: w * current.get(k, 0.0) + (1 - w) * prior.get(k, 0.0) for k in current}
    else:
        base = current or prior
    if base is None:
        return None
    if recent and recent_gp >= MIN_RECENT_GAMES:
        base = {k: (1 - RECENT_WEIGHT) * v + RECENT_WEIGHT * recent.get(k, v) for k, v in base.items()}
    return base


def _rows(df: pd.DataFrame) -> dict[int, tuple[str, str, float, StatLine]]:
    """nba id -> (name, team, games played, per-game stats)."""
    out = {}
    for r in df.to_dict("records"):
        stats = {ours: float(r[col]) for col, ours in STAT_COLUMNS.items()}
        out[int(r["PLAYER_ID"])] = (r["PLAYER_NAME"], r["TEAM_ABBREVIATION"], float(r["GP"]), stats)
    return out


class NbaProjections:
    """BasketballProjections backed by nba_api. Call load(), then attach() the league's players."""

    def __init__(
        self,
        season_start_year: int,
        week_dates: dict[int, tuple[date, date]],
        cache_dir: str | Path = ".cache/nba",
        refresh: bool = False,
    ):
        self.season = season_start_year
        self.week_dates = week_dates
        self.cache_dir = Path(cache_dir)
        self.refresh = refresh
        self.projections: dict[int, StatLine] = {}
        self.team_of: dict[int, str] = {}
        self.names: dict[int, str] = {}
        self.team_dates: dict[str, list[date]] = defaultdict(list)
        self.player_map: dict[str, int] = {}  # our player id -> nba id
        self.source = "model"  # or "blend" when the game logs couldn't be loaded

    # --- Loading ---

    def _cached(self, name: str, fetch: Callable[[], pd.DataFrame]) -> pd.DataFrame:
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        path = self.cache_dir / f"{name}-{date.today().isoformat()}.csv"
        if path.exists() and not self.refresh:
            return pd.read_csv(path)
        df = fetch()
        df.to_csv(path, index=False)
        time.sleep(REQUEST_PAUSE)
        return df

    def load(self) -> "NbaProjections":
        from nba_api.stats.endpoints import leaguedashplayerstats, scheduleleaguev2

        cur, prev = season_string(self.season), season_string(self.season - 1)
        schedule = self._cached(
            f"schedule-{cur}",
            lambda: scheduleleaguev2.ScheduleLeagueV2(season=cur, timeout=60).get_data_frames()[0][
                ["gameDateEst", "weekNumber", "homeTeam_teamTricode", "awayTeam_teamTricode"]
            ],
        )
        regular = schedule[schedule["weekNumber"] > 0]  # week 0 is preseason
        for r in regular.to_dict("records"):
            day = datetime.fromisoformat(str(r["gameDateEst"])[:10]).date()
            for team in (r["homeTeam_teamTricode"], r["awayTeam_teamTricode"]):
                if isinstance(team, str) and team:
                    self.team_dates[team].append(day)

        try:
            self._load_model()
            return self
        except Exception as e:  # the model needs the game logs; the blend needs only season stats
            log.warning("Couldn't build the NBA model from game logs, using season averages: %s", e)
            self.source = "blend"

        def stats(season: str, **kw) -> Callable[[], pd.DataFrame]:
            return lambda: leaguedashplayerstats.LeagueDashPlayerStats(
                season=season, per_mode_detailed="PerGame", timeout=60, **kw
            ).get_data_frames()[0]

        current = _rows(self._cached(f"stats-{cur}", stats(cur)))
        recent = _rows(self._cached(f"stats-{cur}-last15", stats(cur, last_n_games=15)))
        prior = _rows(self._cached(f"stats-{prev}", stats(prev)))

        for nba_id in set(current) | set(prior):
            cur_row, prior_row, recent_row = current.get(nba_id), prior.get(nba_id), recent.get(nba_id)
            proj = blend_projection(
                cur_row[3] if cur_row else None, cur_row[2] if cur_row else 0.0,
                prior_row[3] if prior_row else None,
                recent_row[3] if recent_row else None, recent_row[2] if recent_row else 0.0,
            )
            if proj is None:
                continue
            row = cur_row or prior_row
            self.projections[nba_id] = proj
            self.names[nba_id] = row[0]
            self.team_of[nba_id] = row[1]
        return self

    def _load_model(self) -> None:
        from tradesim.data.nbalogs import load_game_logs, load_positions
        from tradesim.data.nbamodel import NbaModel

        seasons = list(range(self.season - MODEL_SEASONS + 1, self.season + 1))
        rows = load_game_logs(seasons, current=self.season, cache_dir=self.cache_dir, refresh=self.refresh)
        if not rows:
            raise ValueError("no game logs")
        positions = load_positions(seasons, cache_dir=self.cache_dir)
        team_days: dict[str, set[date]] = defaultdict(set)
        for r in rows:
            team_days[r.team].add(r.day)
        for team, days in self.team_dates.items():
            team_days[team].update(days)
        model = NbaModel(positions, {t: sorted(d) for t, d in team_days.items()})
        for r in rows:
            model.update(r)
            self.names[r.player_id] = r.name
            self.team_of[r.player_id] = r.team
        for nba_id in model.players:
            proj = model.project(nba_id)
            if proj is not None:
                proj.pop("MIN", None)
                self.projections[nba_id] = proj
        self.model = model

    def load_positions(self) -> dict[int, tuple[str, ...]]:
        """NBA id -> fantasy positions, from NBA.com's player index (used to build demo leagues)."""
        from nba_api.stats.endpoints import playerindex

        cur = season_string(self.season)
        df = self._cached(
            f"players-{cur}",
            lambda: playerindex.PlayerIndex(season=cur, league_id="00", timeout=60).get_data_frames()[0][
                ["PERSON_ID", "POSITION"]
            ],
        )
        return {
            int(r["PERSON_ID"]): POSITIONS[r["POSITION"]]
            for r in df.to_dict("records") if r["POSITION"] in POSITIONS
        }

    # --- Matching league players to NBA.com players ---

    def attach(self, players: Iterable[Player]) -> list[Player]:
        """Link platform players to NBA.com ids by name (team breaks ties). Returns the unmatched."""
        by_name: dict[str, list[int]] = defaultdict(list)
        for nba_id, name in self.names.items():
            by_name[normalize_name(name)].append(nba_id)

        unmatched = []
        for p in players:
            if p.id in self.player_map:
                continue
            key = normalize_name(p.name)
            hits = by_name.get(key) or [
                i for k in difflib.get_close_matches(key, list(by_name), n=1, cutoff=0.88) for i in by_name[k]
            ]
            if len(hits) > 1:
                team = nba_tricode(p.pro_team)
                hits = [i for i in hits if self.team_of.get(i) == team] or hits[:1]
            if hits:
                self.player_map[p.id] = hits[0]
            else:
                unmatched.append(p)
        return unmatched

    # --- BasketballProjections interface ---

    def per_game(self, player: Player) -> StatLine | None:
        nba_id = self.player_map.get(player.id)
        return self.projections.get(nba_id) if nba_id is not None else None

    def game_days(self, player: Player, week: int) -> set[date] | None:
        nba_id = self.player_map.get(player.id)
        team = self.team_of.get(nba_id) if nba_id is not None else nba_tricode(player.pro_team)
        span = self.week_dates.get(week)
        if not team or not span:
            return set()
        return {d for d in self.team_dates.get(team, ()) if span[0] <= d <= span[1]}

    def games_in_week(self, player: Player, week: int) -> int:
        return len(self.game_days(player, week) or ())
