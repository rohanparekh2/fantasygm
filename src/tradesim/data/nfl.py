"""NFL projections from nflverse game stats, in any league's scoring. Works for any platform.

Projection = a player's fantasy points per game, weighting recent games more
(half-life of a few weeks), shrunk toward last season when this season's
sample is small. Kickers come from field goal and extra point stats; team
defenses from team defensive stats and points allowed. Simple, but it's built
from real box scores in the league's own scoring, so it needs nothing from the
platform beyond rosters.

Scoring keys follow Sleeper's names (pass_yd, rec, fgm_40_49, pts_allow_7_13, ...),
which cover nearly every setting leagues use; other platforms map onto them.

nflverse player ids are linked to platform ids through its ff_playerids table
(sleeper_id, espn_id, yahoo_id, ...).
"""

from __future__ import annotations

import logging
import pickle
import time
from collections import defaultdict
from pathlib import Path
from typing import Callable, Iterable

from tradesim.data.static import StaticFootballProjections
from tradesim.models import Player, StatLine

log = logging.getLogger(__name__)

HALF_LIFE_WEEKS = 4.0  # a game this many weeks ago counts half as much as the latest
PRIOR_GAMES = 3.0  # weight of last season's average, in games
REGULAR_WEEKS = 18
CACHE_MINUTES = 30  # scores in the schedule mark which games are over

# Half-PPR defaults, used for any key a league doesn't set.
DEFAULT_SCORING: dict[str, float] = {
    "pass_yd": 0.04, "pass_td": 4, "pass_int": -1, "pass_2pt": 2,
    "rush_yd": 0.1, "rush_td": 6, "rush_2pt": 2,
    "rec": 0.5, "rec_yd": 0.1, "rec_td": 6, "rec_2pt": 2,
    "fum_lost": -2, "st_td": 6,
    "fgm_0_19": 3, "fgm_20_29": 3, "fgm_30_39": 3, "fgm_40_49": 4, "fgm_50p": 5, "fgmiss": -1,
    "xpm": 1, "xpmiss": -1,
    "sack": 1, "int": 2, "fum_rec": 2, "def_td": 6, "safe": 2, "blk_kick": 2,
    "pts_allow_0": 10, "pts_allow_1_6": 7, "pts_allow_7_13": 4, "pts_allow_14_20": 1,
    "pts_allow_21_27": 0, "pts_allow_28_34": -1, "pts_allow_35p": -4,
}

# Scoring key -> how to read it from an nflverse weekly player row.
PLAYER_STATS: dict[str, Callable[[dict], float]] = {
    "pass_yd": lambda r: r["passing_yards"],
    "pass_td": lambda r: r["passing_tds"],
    "pass_int": lambda r: r["passing_interceptions"],
    "pass_2pt": lambda r: r["passing_2pt_conversions"],
    "pass_cmp": lambda r: r["completions"],
    "pass_att": lambda r: r["attempts"],
    "rush_yd": lambda r: r["rushing_yards"],
    "rush_td": lambda r: r["rushing_tds"],
    "rush_2pt": lambda r: r["rushing_2pt_conversions"],
    "rush_att": lambda r: r["carries"],
    "rec": lambda r: r["receptions"],
    "rec_yd": lambda r: r["receiving_yards"],
    "rec_td": lambda r: r["receiving_tds"],
    "rec_2pt": lambda r: r["receiving_2pt_conversions"],
    "rec_tgt": lambda r: r["targets"],
    "bonus_rec_te": lambda r: r["receptions"] if r["position"] == "TE" else 0.0,
    "fum_lost": lambda r: r["sack_fumbles_lost"] + r["rushing_fumbles_lost"] + r["receiving_fumbles_lost"],
    "st_td": lambda r: r["special_teams_tds"],
    "fgm_0_19": lambda r: r["fg_made_0_19"],
    "fgm_20_29": lambda r: r["fg_made_20_29"],
    "fgm_30_39": lambda r: r["fg_made_30_39"],
    "fgm_40_49": lambda r: r["fg_made_40_49"],
    "fgm_50p": lambda r: r["fg_made_50_59"] + r["fg_made_60_"],
    "fgmiss": lambda r: r["fg_missed"],
    "xpm": lambda r: r["pat_made"],
    "xpmiss": lambda r: r["pat_missed"],
}

PLAYER_COLUMNS = [
    "player_id", "player_display_name", "position", "team", "season", "week", "season_type",
    "passing_yards", "passing_tds", "passing_interceptions", "passing_2pt_conversions", "completions", "attempts",
    "rushing_yards", "rushing_tds", "rushing_2pt_conversions", "carries",
    "receptions", "receiving_yards", "receiving_tds", "receiving_2pt_conversions", "targets",
    "sack_fumbles_lost", "rushing_fumbles_lost", "receiving_fumbles_lost", "special_teams_tds",
    "fg_made_0_19", "fg_made_20_29", "fg_made_30_39", "fg_made_40_49", "fg_made_50_59", "fg_made_60_",
    "fg_missed", "pat_made", "pat_missed",
]
TEAM_COLUMNS = [
    "team", "season", "week", "season_type", "def_sacks", "def_interceptions", "fumble_recovery_opp",
    "def_tds", "fumble_recovery_tds", "def_safeties", "def_punt_blocks", "def_fg_blocks", "def_pat_blocks",
    "special_teams_tds",
]

# Platform team abbreviations that differ from nflverse's.
TEAM_ALIASES = {"LAR": "LA", "JAC": "JAX", "WSH": "WAS", "OAK": "LV", "SD": "LAC", "STL": "LA"}


def nflverse_team(abbr: str | None) -> str | None:
    if not abbr:
        return None
    up = abbr.upper()
    return TEAM_ALIASES.get(up, up)


def points_allowed_bin(points: float) -> str:
    if points <= 0:
        return "pts_allow_0"
    for hi, key in ((6, "pts_allow_1_6"), (13, "pts_allow_7_13"), (20, "pts_allow_14_20"),
                    (27, "pts_allow_21_27"), (34, "pts_allow_28_34")):
        if points <= hi:
            return key
    return "pts_allow_35p"


def _clean(row: dict) -> dict:
    return {k: (0.0 if v is None else v) for k, v in row.items()}


def player_game_points(row: dict, scoring: dict[str, float]) -> float:
    r = _clean(row)
    return sum(scoring.get(key, 0.0) * float(read(r)) for key, read in PLAYER_STATS.items() if scoring.get(key))


def defense_game_points(row: dict, points_allowed: float | None, scoring: dict[str, float]) -> float:
    r = _clean(row)
    stats = {
        "sack": r["def_sacks"], "int": r["def_interceptions"], "fum_rec": r["fumble_recovery_opp"],
        "def_td": r["def_tds"] + r["fumble_recovery_tds"], "safe": r["def_safeties"],
        "blk_kick": r["def_punt_blocks"] + r["def_fg_blocks"] + r["def_pat_blocks"],
        "def_st_td": r["special_teams_tds"],
    }
    pts = sum(scoring.get(k, 0.0) * float(v) for k, v in stats.items())
    if points_allowed is not None:
        pts += scoring.get(points_allowed_bin(points_allowed), 0.0)
    return pts


def weighted_projection(games: list[tuple[int, float]], current_week: int, prior: float | None) -> float | None:
    """Recency-weighted points per game this season, shrunk toward last season's average."""
    total = weight = 0.0
    for week, pts in games:
        w = 0.5 ** (max(current_week - 1 - week, 0) / HALF_LIFE_WEEKS)
        total += w * pts
        weight += w
    if prior is not None:
        total += PRIOR_GAMES * prior
        weight += PRIOR_GAMES
    return total / weight if weight else None


class NflProjections:
    """Load nflverse data once, then build projections for any league's players and scoring."""

    def __init__(self, season: int, cache_dir: str | Path = ".cache/nfl", refresh: bool = False):
        self.season = season
        self.cache_dir = Path(cache_dir)
        self.refresh = refresh
        self.player_games: list[dict] = []  # weekly player rows, this season and last, regular season only
        self.team_games: list[dict] = []
        self.games: list[dict] = []  # this season's schedule
        self.ids: dict[str, dict[str, str]] = {}  # platform ("sleeper", "espn", "yahoo") -> platform id -> gsis id

    def load(self) -> "NflProjections":
        path = self.cache_dir / f"nflverse-{self.season}.pkl"
        if path.exists() and not self.refresh and time.time() - path.stat().st_mtime < CACHE_MINUTES * 60:
            with path.open("rb") as f:
                self.__dict__.update(pickle.load(f))
            return self

        import nflreadpy as nfl

        seasons = [self.season - 1, self.season]
        players = nfl.load_player_stats(seasons, summary_level="week").select(PLAYER_COLUMNS)
        teams = nfl.load_team_stats(seasons, summary_level="week").select(TEAM_COLUMNS)
        games = nfl.load_schedules([self.season - 1, self.season]).select(
            ["season", "game_type", "week", "gameday", "away_team", "home_team", "away_score", "home_score"]
        )
        ids = nfl.load_ff_playerids().select(["gsis_id", "sleeper_id", "espn_id", "yahoo_id"])

        self.player_games = [r for r in players.to_dicts() if r["season_type"] == "REG"]
        self.team_games = [r for r in teams.to_dicts() if r["season_type"] == "REG"]
        self.games = [g for g in games.to_dicts() if g["game_type"] == "REG"]
        for r in ids.to_dicts():
            for platform in ("sleeper", "espn", "yahoo"):
                pid = r[f"{platform}_id"]
                if pid is not None and r["gsis_id"]:
                    self.ids.setdefault(platform, {})[str(pid).split(".")[0]] = r["gsis_id"]

        self.cache_dir.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as f:
            pickle.dump({k: getattr(self, k) for k in ("player_games", "team_games", "games", "ids")}, f)
        return self

    # --- Schedule ---

    def byes(self) -> dict[str, set[int]]:
        """nflverse team -> regular-season weeks it doesn't play, this season."""
        playing: dict[str, set[int]] = defaultdict(set)
        for g in self.games:
            if g["season"] == self.season:
                playing[g["home_team"]].add(g["week"])
                playing[g["away_team"]].add(g["week"])
        last = max((w for weeks in playing.values() for w in weeks), default=REGULAR_WEEKS)
        return {t: set(range(1, last + 1)) - weeks for t, weeks in playing.items()}

    def finished_teams(self, week: int) -> set[str]:
        """nflverse teams whose game in `week` is over (it has a final score)."""
        out = set()
        for g in self.games:
            if g["season"] == self.season and g["week"] == week and g["home_score"] is not None:
                out |= {g["home_team"], g["away_team"]}
        return out

    def current_week(self) -> int:
        """The first regular-season week without every game final."""
        weeks = sorted({g["week"] for g in self.games if g["season"] == self.season})
        for w in weeks:
            if any(g["home_score"] is None for g in self.games if g["season"] == self.season and g["week"] == w):
                return w
        return (weeks[-1] + 1) if weeks else 1

    # --- Projections ---

    def player_points(self, scoring: dict[str, float]) -> dict[str, dict[int, list[tuple[int, float]]]]:
        """gsis id -> season -> [(week, fantasy points)]."""
        out: dict[str, dict[int, list[tuple[int, float]]]] = defaultdict(lambda: defaultdict(list))
        for r in self.player_games:
            out[r["player_id"]][r["season"]].append((r["week"], player_game_points(r, scoring)))
        return out

    def defense_points(self, scoring: dict[str, float]) -> dict[str, dict[int, list[tuple[int, float]]]]:
        """nflverse team -> season -> [(week, fantasy points)]."""
        allowed = {}
        for g in self.games:
            if g["home_score"] is not None:
                allowed[(g["season"], g["week"], g["home_team"])] = g["away_score"]
                allowed[(g["season"], g["week"], g["away_team"])] = g["home_score"]
        out: dict[str, dict[int, list[tuple[int, float]]]] = defaultdict(lambda: defaultdict(list))
        for r in self.team_games:
            pts = defense_game_points(r, allowed.get((r["season"], r["week"], r["team"])), scoring)
            out[r["team"]][r["season"]].append((r["week"], pts))
        return out

    def build(
        self,
        players: Iterable[Player],
        platform: str,
        scoring: dict[str, float] | None = None,
        current_week: int | None = None,
    ) -> StaticFootballProjections:
        """Projections for `players` (ids like "sleeper:4046"; team defenses by team, position DST)."""
        rules = {**DEFAULT_SCORING, **(scoring or {})}
        week = current_week or self.current_week()
        by_player, by_defense = self.player_points(rules), self.defense_points(rules)
        id_map = self.ids.get(platform, {})

        def project(history: dict[int, list[tuple[int, float]]] | None) -> float | None:
            if not history:
                return None
            this = [(w, p) for w, p in history.get(self.season, []) if w <= week]
            last = history.get(self.season - 1, [])
            prior = sum(p for _, p in last) / len(last) if last else None
            return weighted_projection(this, week, prior)

        weekly: dict[str, StatLine] = {}
        missing = 0
        for p in players:
            if "DST" in p.positions:
                pts = project(by_defense.get(nflverse_team(p.pro_team) or ""))
            else:
                gsis = id_map.get(p.id.split(":", 1)[-1])
                pts = project(by_player.get(gsis)) if gsis else None
            if pts is None:
                missing += 1
                continue
            weekly[p.id] = {"FPTS": round(max(pts, 0.0), 2)}
        if missing:
            log.info("No nflverse history for %d players (rookies without games, or unmatched ids)", missing)

        byes = self.byes()
        team_byes = {}
        for p in players:
            t = nflverse_team(p.pro_team)
            if p.pro_team and t in byes:
                team_byes[p.pro_team] = byes[t]
        return StaticFootballProjections(weekly, team_byes)

