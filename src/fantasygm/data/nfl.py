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
import math
import pickle
import time
from collections import defaultdict
from datetime import date
from pathlib import Path
from typing import Callable, Iterable

from fantasygm.data.static import StaticFootballProjections
from fantasygm.models import Player, StatLine

log = logging.getLogger(__name__)

HALF_LIFE_WEEKS = 4.0  # a game this many weeks ago counts half as much as the latest
PRIOR_GAMES = 3.0  # weight of last season's average, in games
REGULAR_WEEKS = 18
CACHE_MINUTES = 30  # scores in the schedule mark which games are over
AVAILABILITY_SEASONS = 6  # past seasons of injury reports behind each status's chance of playing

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
    "pass_inc": lambda r: r["attempts"] - r["completions"],
    "pass_att": lambda r: r["attempts"],
    "pass_sack": lambda r: r["sacks_suffered"],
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
    "bonus_rec_wr": lambda r: r["receptions"] if r["position"] == "WR" else 0.0,
    "bonus_rec_rb": lambda r: r["receptions"] if r["position"] in ("RB", "FB") else 0.0,
    "fum_lost": lambda r: r["sack_fumbles_lost"] + r["rushing_fumbles_lost"] + r["receiving_fumbles_lost"],
    "st_td": lambda r: r["special_teams_tds"],
    "fgm_0_19": lambda r: r["fg_made_0_19"],
    "fgm_20_29": lambda r: r["fg_made_20_29"],
    "fgm_30_39": lambda r: r["fg_made_30_39"],
    "fgm_40_49": lambda r: r["fg_made_40_49"],
    "fgm_50p": lambda r: r["fg_made_50_59"] + r["fg_made_60_"],
    "fgm_50_59": lambda r: r["fg_made_50_59"],
    "fgm_60p": lambda r: r["fg_made_60_"],
    "fgmiss": lambda r: r["fg_missed"],
    "xpm": lambda r: r["pat_made"],
    "xpmiss": lambda r: r["pat_missed"],
}

# Scoring keys the projection model covers (fantasygm.data.nflmodel); others are listed to the user.
MODELED_KEYS = {
    "pass_yd", "pass_td", "pass_int", "pass_2pt", "pass_cmp", "pass_inc", "pass_att",
    "rush_yd", "rush_td", "rush_2pt", "rush_att", "rec", "rec_yd", "rec_td", "rec_2pt", "rec_tgt",
    "bonus_rec_te", "bonus_rec_wr", "bonus_rec_rb", "fum_lost",
    "fgm_0_19", "fgm_20_29", "fgm_30_39", "fgm_40_49", "fgm_50p", "fgm_50_59", "fgm_60p", "fgmiss", "xpm", "xpmiss",
    "sack", "int", "fum_rec", "def_td", "safe", "blk_kick", "def_st_td", "ff", "yds_allow",
}
IDP_SLOTS = {"DL", "LB", "DB", "DE", "DT", "CB", "S", "IDP_FLEX"}
RULE_GROUPS = [  # (key test, how to describe it)
    (lambda k: k.startswith("bonus_"), "yardage and long-play bonuses"),
    (lambda k: k.endswith("_fd"), "first downs"),
    (lambda k: k.startswith(("pr_", "kr_", "st_", "def_st_", "def_pr_", "def_kr_")) or k == "fum_rec_td",
     "kick and punt returns, special-teams plays"),
    (lambda k: k == "pass_sack", "sacks taken by quarterbacks"),
    (lambda k: k in ("fum", "def_forced_fum", "ff"), "fumbles and forced fumbles"),
]


def unmodeled_rules(scoring: dict[str, float], slots: Iterable[str] = ()) -> list[str]:
    """Plain-language notes for scoring rules a league uses that the projections leave out."""
    idp = bool(IDP_SLOTS & set(slots))
    groups: dict[str, list[str]] = {}
    for key, pts in sorted(scoring.items()):
        if not pts or key in MODELED_KEYS or key.startswith(("pts_allow_", "yds_allow_")):
            continue
        if key.startswith("idp_"):
            if idp:
                groups.setdefault("individual defensive players (IDP)", []).append(key)
            continue
        label = next((label for test, label in RULE_GROUPS if test(key)), "other")
        groups.setdefault(label, []).append(key)
    notes = []
    for label, keys in groups.items():
        shown = ", ".join(keys[:4]) + (f" and {len(keys) - 4} more" if len(keys) > 4 else "")
        notes.append(f"{label} ({shown})" if label != "other" else shown)
    return notes


PLAYER_COLUMNS = [
    "player_id", "player_display_name", "position", "team", "opponent_team", "season", "week", "season_type",
    "passing_yards", "passing_tds", "passing_interceptions", "passing_2pt_conversions", "completions", "attempts",
    "passing_epa",
    "rushing_yards", "rushing_tds", "rushing_2pt_conversions", "carries",
    "receptions", "receiving_yards", "receiving_tds", "receiving_2pt_conversions", "targets",
    "sacks_suffered", "sack_fumbles_lost", "rushing_fumbles_lost", "receiving_fumbles_lost", "special_teams_tds",
    "fg_made_0_19", "fg_made_20_29", "fg_made_30_39", "fg_made_40_49", "fg_made_50_59", "fg_made_60_",
    "fg_missed", "pat_made", "pat_missed",
]
GAME_COLUMNS = [
    "season", "game_type", "week", "gameday", "away_team", "home_team", "away_score", "home_score",
    "spread_line", "total_line", "away_qb_id", "home_qb_id", "roof", "wind", "gametime",
]
TEAM_COLUMNS = [
    "team", "season", "week", "season_type", "def_sacks", "def_interceptions", "fumble_recovery_opp",
    "def_tds", "fumble_recovery_tds", "def_safeties", "def_punt_blocks", "def_fg_blocks", "def_pat_blocks",
    "special_teams_tds", "def_fumbles_forced", "opponent_team", "passing_yards", "sack_yards_lost", "rushing_yards",
]

# Platform team abbreviations that differ from nflverse's.
TEAM_ALIASES = {"LAR": "LA", "JAC": "JAX", "WSH": "WAS", "OAK": "LV", "SD": "LAC", "STL": "LA"}


def only_league(scoring: dict[str, float]) -> dict[str, float]:
    """A platform's full list of a league's rules, with every rule it doesn't list worth 0: ESPN and
    Sleeper score only what's listed, so the standard values mustn't fill the gaps. Points-allowed tiers
    are filled only when the league has none (its own tiers replace the standard ones). An empty list
    (nothing came back) stays empty, so the standard scoring applies instead of zeros."""
    if not scoring:
        return {}
    out = dict(scoring)
    own_tiers = any(k.startswith("pts_allow_") for k in out)
    for key in DEFAULT_SCORING:
        if not (own_tiers and key.startswith("pts_allow_")):
            out.setdefault(key, 0.0)
    return out


def league_scoring(scoring: dict[str, float] | None) -> dict[str, float]:
    """The league's scoring over the defaults, without counting 50+ yard field goals twice."""
    scoring = dict(scoring or {})
    if ("fgm_50_59" in scoring or "fgm_60p" in scoring) and "fgm_50p" not in scoring:
        scoring["fgm_50p"] = 0.0
    defaults = DEFAULT_SCORING
    if any(k.startswith("pts_allow_") for k in scoring):  # the league's own tiers, not a mix
        defaults = {k: v for k, v in defaults.items() if not k.startswith("pts_allow_")}
    return {**defaults, **scoring}


PRACTICE = {"Did Not Participate In Practice": "DNP", "Limited Participation in Practice": "Limited",
            "Full Participation in Practice": "Full"}


def load_nflverse(seasons: list[int], current: int | None = None) -> dict:
    """Regular-season rows from nflverse for `seasons`: player and team box scores, schedules,
    offensive snap shares, and injury reports (final game status and practice participation).
    For the `current` season also the latest depth charts (starting QBs, who's on each team)."""
    import nflreadpy as nfl
    import polars as pl

    players = nfl.load_player_stats(seasons, summary_level="week").select(PLAYER_COLUMNS)
    teams = nfl.load_team_stats(seasons, summary_level="week").select(TEAM_COLUMNS)
    games = nfl.load_schedules(seasons).select(GAME_COLUMNS)
    out = {
        "player_games": add_expected([r for r in players.to_dicts() if r["season_type"] == "REG"], seasons),
        "team_games": [r for r in teams.to_dicts() if r["season_type"] == "REG"],
        "games": [g for g in games.to_dicts() if g["game_type"] == "REG"],
        "starting_qbs": {}, "team_of": {},
    }
    out.update(load_reports(seasons))
    if current is None:
        return out
    try:
        dc = nfl.load_depth_charts([current])
        latest = dc.filter(pl.col("dt") == pl.col("dt").max().over("team")).filter(pl.col("gsis_id").is_not_null())
        for r in latest.select(["team", "gsis_id", "pos_abb", "pos_rank"]).to_dicts():
            out["team_of"][r["gsis_id"]] = r["team"]
            if r["pos_abb"] == "QB" and r["pos_rank"] == 1:
                out["starting_qbs"][r["team"]] = r["gsis_id"]
    except Exception as e:  # depth charts sharpen QB picks; the model works without them
        log.warning("Couldn't load nflverse depth charts: %s", e)
    return out


# Expected stats for each player-game (nflverse ff_opportunity: every target, carry and pass
# valued by its depth, field position and down) -> our column names.
EXPECTED_COLUMNS = {
    "x_tgt": "rec_attempt", "x_rec": "receptions_exp", "x_rec_yd": "rec_yards_gained_exp",
    "x_rec_td": "rec_touchdown_exp", "x_car": "rush_attempt", "x_rush_yd": "rush_yards_gained_exp",
    "x_rush_td": "rush_touchdown_exp", "x_att": "pass_attempt", "x_cmp": "pass_completions_exp",
    "x_pass_yd": "pass_yards_gained_exp", "x_pass_td": "pass_touchdown_exp", "x_int": "pass_interception_exp",
}


def add_expected(rows: list[dict], seasons: Iterable[int]) -> list[dict]:
    """Add each player-game's expected stats (EXPECTED_COLUMNS) where nflverse has them."""
    import nflreadpy as nfl

    try:
        ff = nfl.load_ff_opportunity(seasons=list(seasons), stat_type="weekly")
    except Exception as e:  # expected stats sharpen efficiency; the model works without them
        log.warning("Couldn't load nflverse expected fantasy points: %s", e)
        return rows
    cols = ["season", "week", "player_id", *EXPECTED_COLUMNS.values()]
    by_key = {(int(r["season"]), int(r["week"]), r["player_id"]): r for r in ff.select(cols).to_dicts()}
    for r in rows:
        x = by_key.get((r["season"], r["week"], r["player_id"]))
        if x is not None:
            r.update({ours: float(x[theirs] or 0.0) for ours, theirs in EXPECTED_COLUMNS.items()})
    return rows


def load_reports(seasons: Iterable[int]) -> dict:
    """Regular-season offensive snap shares ("snaps") and injury reports ("injuries") for `seasons`."""
    import nflreadpy as nfl
    import polars as pl

    seasons = list(seasons)
    out: dict = {"injuries": {}, "snaps": []}
    try:
        pfr = {r["pfr_id"]: r["gsis_id"] for r in nfl.load_players().select(["pfr_id", "gsis_id"]).to_dicts()
               if r["pfr_id"] and r["gsis_id"]}
        snaps = nfl.load_snap_counts(seasons).filter(pl.col("game_type") == "REG").select(
            ["season", "week", "pfr_player_id", "team", "position", "offense_snaps", "offense_pct",
             "defense_snaps", "defense_pct", "st_snaps"])
        for r in snaps.to_dicts():
            gsis = pfr.get(r["pfr_player_id"])
            if gsis:
                out["snaps"].append({
                    "season": r["season"], "week": r["week"], "player_id": gsis, "team": r["team"],
                    "position": r["position"], "offense_pct": r["offense_pct"] or 0.0,
                    "defense_pct": r["defense_pct"] or 0.0,
                    "played": bool((r["offense_snaps"] or 0) + (r["defense_snaps"] or 0) + (r["st_snaps"] or 0)),
                })
    except Exception as e:  # snap shares sharpen backup projections; the model works without them
        log.warning("Couldn't load nflverse snap counts: %s", e)
    try:
        inj = nfl.load_injuries(seasons).filter(pl.col("game_type") == "REG")
        for r in inj.select(["season", "week", "gsis_id", "team", "position", "report_status",
                             "practice_status"]).to_dicts():
            if r["gsis_id"]:
                out["injuries"][(r["season"], r["week"], r["gsis_id"])] = {
                    "status": r["report_status"] or "", "practice": PRACTICE.get(r["practice_status"] or "", ""),
                    "team": r["team"], "position": r["position"],
                }
    except Exception as e:
        log.warning("Couldn't load the nflverse injury reports: %s", e)
    return out


# Open-air stadiums by home team (domes and retractable roofs need no forecast): latitude, longitude.
OUTDOOR_STADIUMS = {
    "BUF": (42.774, -78.787), "MIA": (25.958, -80.239), "NE": (42.091, -71.264), "NYJ": (40.814, -74.074),
    "NYG": (40.814, -74.074), "BAL": (39.278, -76.623), "CIN": (39.095, -84.516), "CLE": (41.506, -81.700),
    "PIT": (40.447, -80.016), "JAX": (30.324, -81.637), "TEN": (36.166, -86.771), "KC": (39.049, -94.484),
    "DEN": (39.744, -105.020), "PHI": (39.901, -75.168), "WAS": (38.908, -76.864), "CHI": (41.862, -87.617),
    "GB": (44.501, -88.062), "CAR": (35.226, -80.853), "TB": (27.976, -82.503), "SF": (37.403, -121.970),
    "SEA": (47.595, -122.332),
}
FORECAST_DAYS = 7


def forecast_wind(games: list[dict], today, cache_dir: Path) -> int:
    """Fill in "wind" (mph at kickoff) for upcoming open-air games from Open-Meteo's forecast
    (free, no key; only stadium coordinates are sent). Cached per day. Returns games filled."""
    import json
    from datetime import timedelta

    import requests

    path = cache_dir / f"wind-{today.isoformat()}.json"
    cached = json.loads(path.read_text()) if path.exists() else {}
    filled = 0
    for g in games:
        if g.get("wind") is not None or (g.get("roof") or "outdoors") != "outdoors" or not g.get("gameday"):
            continue
        day = date.fromisoformat(str(g["gameday"])[:10])
        where = OUTDOOR_STADIUMS.get(g["home_team"])
        if where is None or not today <= day <= today + timedelta(days=FORECAST_DAYS):
            continue
        key = f"{g['home_team']}:{day.isoformat()}"
        if key not in cached:
            try:
                r = requests.get("https://api.open-meteo.com/v1/forecast", timeout=20, params={
                    "latitude": where[0], "longitude": where[1], "hourly": "wind_speed_10m",
                    "wind_speed_unit": "mph", "timezone": "America/New_York",
                    "start_date": day.isoformat(), "end_date": day.isoformat()}).json()
                cached[key] = r["hourly"]["wind_speed_10m"]
            except Exception as e:  # weather is a refinement
                log.warning("Couldn't get a wind forecast for %s: %s", key, e)
                continue
        hour = int(str(g.get("gametime") or "13:00")[:2])  # kickoff, Eastern
        hours = cached[key]
        window = [w for w in hours[hour:hour + 3] if w is not None]  # the game's three hours
        if window:
            g["wind"] = sum(window) / len(window)
            filled += 1
    cache_dir.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(cached))
    return filled


def nflverse_team(abbr: str | None) -> str | None:
    if not abbr:
        return None
    up = abbr.upper()
    return TEAM_ALIASES.get(up, up)


def points_allowed_tiers(scoring: dict[str, float], prefix: str = "pts_allow_") -> list[tuple[float, float, float]]:
    """(low, high, points) from keys like pts_allow_0, pts_allow_7_13 and pts_allow_35p (or, with
    prefix yds_allow_, yards-allowed tiers like yds_allow_0_99 and yds_allow_550p)."""
    tiers = []
    for key, pts in scoring.items():
        if not key.startswith(prefix):
            continue
        parts = key[len(prefix):].split("_")
        try:
            if len(parts) == 1 and parts[0].endswith("p"):
                tiers.append((float(parts[0][:-1]), math.inf, pts))
            elif len(parts) == 1:
                tiers.append((float(parts[0]), float(parts[0]), pts))
            else:
                tiers.append((float(parts[0]), float(parts[1]), pts))
        except ValueError:
            continue
    return tiers


def points_allowed_points(points: float, scoring: dict[str, float]) -> float:
    """Fantasy points for a defense that allowed `points`, under the league's tiers."""
    for lo, hi, pts in points_allowed_tiers(scoring):
        if lo <= points <= hi:
            return pts
    return 0.0


def tier_ranges(scoring: dict[str, float], prefix: str) -> list[tuple[float, float, float]]:
    """The tiers as [low, high) ranges over a continuous number, in order: each ends where the next
    begins (Sleeper's yds_allow_0_100 and yds_allow_100_199 share 100), the first reaches down to -inf
    (a defense can allow negative yards) and an inclusive whole-number top like 99 becomes 100."""
    tiers = sorted(points_allowed_tiers(scoring, prefix))
    out = []
    for i, (lo, hi, pts) in enumerate(tiers):
        top = hi + 1 if hi != math.inf else hi
        if i + 1 < len(tiers):
            top = min(top, tiers[i + 1][0])
        out.append((-math.inf if i == 0 and lo <= 0 else lo, top, pts))
    return out


def yards_allowed_points(yards: float, scoring: dict[str, float]) -> float:
    """Fantasy points for a defense that allowed `yards` (net passing plus rushing): tiers and per yard."""
    pts = scoring.get("yds_allow", 0.0) * yards
    for lo, hi, tier in tier_ranges(scoring, "yds_allow_"):
        if lo <= yards < hi:
            return pts + tier
    return pts


def net_yards(row: dict) -> float:
    """A team's offensive yards in a game from its nflverse team row: passing, less sacks, plus rushing."""
    return float(row.get("passing_yards") or 0) + float(row.get("sack_yards_lost") or 0) + float(
        row.get("rushing_yards") or 0)  # sack_yards_lost is negative


def yards_allowed_by_game(team_rows: Iterable[dict]) -> dict[tuple[int, int, str], float]:
    """(season, week, defense) -> net yards its opponent gained, from the opponent's own row."""
    return {(r["season"], r["week"], r["opponent_team"]): net_yards(r)
            for r in team_rows if r.get("opponent_team") and r.get("passing_yards") is not None}


def _clean(row: dict) -> dict:
    return {k: (0.0 if v is None else v) for k, v in row.items()}


def player_game_points(row: dict, scoring: dict[str, float]) -> float:
    r = _clean(row)
    return sum(scoring.get(key, 0.0) * float(read(r)) for key, read in PLAYER_STATS.items() if scoring.get(key))


def defense_game_points(row: dict, points_allowed: float | None, scoring: dict[str, float],
                        yards_allowed: float | None = None) -> float:
    r = _clean(row)
    stats = {
        "sack": r["def_sacks"], "int": r["def_interceptions"], "fum_rec": r["fumble_recovery_opp"],
        "def_td": r["def_tds"] + r["fumble_recovery_tds"], "safe": r["def_safeties"],
        "blk_kick": r["def_punt_blocks"] + r["def_fg_blocks"] + r["def_pat_blocks"],
        "def_st_td": r["special_teams_tds"], "ff": r.get("def_fumbles_forced", 0.0),
    }
    pts = sum(scoring.get(k, 0.0) * float(v) for k, v in stats.items())
    if points_allowed is not None:
        pts += points_allowed_points(points_allowed, scoring)
    if yards_allowed is not None:
        pts += yards_allowed_points(yards_allowed, scoring)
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


CACHED = ("player_games", "team_games", "games", "ids", "starting_qbs", "team_of", "injuries", "snaps")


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
        self.starting_qbs: dict[str, str] = {}  # team -> gsis id of its QB1 on the latest depth chart
        self.team_of: dict[str, str] = {}  # gsis id -> team, from the latest depth charts
        self.injuries: dict[tuple[int, int, str], dict] = {}  # (season, week, gsis id) -> report entry
        self.snaps: list[dict] = []  # offensive snap shares by player-game
        self._availability = None

    def load(self) -> "NflProjections":
        path = self.cache_dir / f"nflverse-{self.season}.pkl"
        if path.exists() and not self.refresh and time.time() - path.stat().st_mtime < CACHE_MINUTES * 60:
            with path.open("rb") as f:
                self.__dict__.update(pickle.load(f))
            return self

        import nflreadpy as nfl

        self.__dict__.update(load_nflverse([self.season - 1, self.season], current=self.season))
        ids = nfl.load_ff_playerids().select(["gsis_id", "sleeper_id", "espn_id", "yahoo_id"])
        for r in ids.to_dicts():
            for platform in ("sleeper", "espn", "yahoo"):
                pid = r[f"{platform}_id"]
                if pid is not None and r["gsis_id"]:
                    self.ids.setdefault(platform, {})[str(pid).split(".")[0]] = r["gsis_id"]

        self.cache_dir.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as f:
            pickle.dump({k: getattr(self, k) for k in CACHED}, f)
        return self

    def availability(self):
        """Each injury designation's chance of playing, fit on the previous AVAILABILITY_SEASONS
        seasons (cached for good: past seasons don't change) plus this season's earlier weeks.
        None if the reports can't be loaded; injured players are then simply in or out."""
        from fantasygm.data.nflavail import fit_availability

        if self._availability is not None:
            return self._availability or None
        past = range(self.season - AVAILABILITY_SEASONS, self.season)
        path = self.cache_dir / f"availability-{past.start}-{past.stop - 1}.pkl"
        try:
            if path.exists():
                with path.open("rb") as f:
                    reports = pickle.load(f)
            else:
                reports = load_reports(past)
                if not reports["injuries"]:
                    raise ValueError("no injury reports")
                self.cache_dir.mkdir(parents=True, exist_ok=True)
                with path.open("wb") as f:
                    pickle.dump(reports, f)
            injuries = {**reports["injuries"], **self.injuries}
            snaps = reports["snaps"] + [r for r in self.snaps if r["season"] == self.season]
            self._availability = fit_availability(injuries, snaps, [*past, self.season])
        except Exception as e:
            log.warning("Couldn't fit injury-report availability: %s", e)
            self._availability = False
        return self._availability or None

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
        yards = yards_allowed_by_game(self.team_games)
        out: dict[str, dict[int, list[tuple[int, float]]]] = defaultdict(lambda: defaultdict(list))
        for r in self.team_games:
            key = (r["season"], r["week"], r["team"])
            pts = defense_game_points(r, allowed.get(key), scoring, yards.get(key))
            out[r["team"]][r["season"]].append((r["week"], pts))
        return out

    def build(
        self,
        players: Iterable[Player],
        platform: str,
        scoring: dict[str, float] | None = None,
        current_week: int | None = None,
    ) -> StaticFootballProjections:
        """Week-by-week projections for `players` (ids like "sleeper:4046"; team defenses have position DST)
        for the rest of the NFL regular season, from the matchup model (fantasygm.data.nflmodel).

        Who plays each week: platform injury statuses (out_until_week), and the latest depth
        charts for who's on each team. This week, a player on the official injury report (or with
        a Questionable/Doubtful platform tag before it's out) gets his designation's learned chance
        of playing; his projection and his teammates' blend the games with and without him.
        A player out for a week has his share spread to his teammates that week. In later weeks he
        gets the learned chance of playing that many games after being listed so (Out this week:
        about a third for the next game), unless the platform gives his return week.
        """
        from fantasygm.data.nflavail import platform_status
        from fantasygm.data.nflmodel import NflModel, project_week, week_games

        players = list(players)
        rules = league_scoring(scoring)
        week = current_week or self.current_week()
        id_map = self.ids.get(platform, {})
        gsis_of = {p.id: id_map.get(p.id.split(":", 1)[-1]) for p in players if "DST" not in p.positions}
        known = {g: p for p in players if (g := gsis_of.get(p.id))}
        # Who's on which team: the latest depth charts, overridden by the platform (fresher after moves).
        team_of = dict(self.team_of)
        team_of.update({g: nflverse_team(p.pro_team) or "FA" for g, p in known.items()})

        report = {g: e for (s, w, g), e in self.injuries.items() if s == self.season and w == week}
        for g, p in known.items():  # platform tags fill in before the official report is out
            status = platform_status(p.injury_status)
            if not status or not p.available(week):
                continue
            if g not in report:
                report[g] = {"status": status, "practice": "", "position": (p.positions or ("",))[0]}
            elif not report[g]["status"] and report[g]["practice"] in ("DNP", "Limited"):
                # Midweek: practice so far, the game status comes Friday. (A full practice with no
                # status reads as cleared: the report wins over an older platform tag.)
                report[g] = {**report[g], "status": status}
        am = self.availability()
        chances = {}
        for g, e in report.items():
            if e["status"] == "Out":
                chances[g] = (0.0, 0.0)
            elif am is not None and e["status"]:
                chances[g] = am.chance(e["status"], e["practice"], e["position"])
            elif e["status"] == "Doubtful":
                chances[g] = (0.0, 0.0)

        team_weeks: dict[str, set[int]] = defaultdict(set)
        for gm in self.games:
            if gm["season"] == self.season:
                team_weeks[gm["home_team"]].add(gm["week"])
                team_weeks[gm["away_team"]].add(gm["week"])

        def chances_in(w: int) -> dict[str, tuple[float, float]] | None:
            """Injured players' chances in week `w`: this week's designations, or for a later week
            the chance of playing that many of his team's games after this report."""
            if w == week:
                return {g: c for g, c in chances.items() if c[0] > 0} or None
            if am is None:
                return None
            out = {}
            for g, e in report.items():
                p = known.get(g)
                if p is not None and p.out_until_week:  # the platform's return week says more
                    continue
                weeks = team_weeks.get(team_of.get(g, ""), set())
                if w not in weeks:
                    continue
                c = am.chance_ahead(e["status"], e["practice"], e["position"], sum(1 for x in weeks if week < x <= w))
                if c[0] < 0.999:
                    out[g] = c
            return out or None

        def available(w: int) -> Callable[[str], bool | None]:
            """Platform status for players it reports on (depth charts still list injured
            players); for the rest, the official injury report, else whether they've played lately."""
            def check(gsis: str) -> bool | None:
                if w == week and chances.get(gsis, (1.0,))[0] == 0.0:
                    return False
                p = known.get(gsis)
                return p.available(w) if p is not None else None
            return check

        try:
            forecast_wind(self.games, date.today(), self.cache_dir)
        except Exception as e:
            log.warning("Couldn't load wind forecasts: %s", e)
        model = NflModel(self.player_games, self.team_games, self.games, rules, self.snaps)
        now = model.as_of(self.season, week)  # before this week's games
        later = model.as_of(self.season, week + 1)  # including this week's finished games
        last_week = max((g["week"] for g in self.games if g["season"] == self.season), default=REGULAR_WEEKS)
        by_week: dict[int, dict[str, float]] = {}
        for w in range(week, last_week + 1):
            state = now if w == week else later
            by_week[w] = project_week(
                state, week_games(self.games, self.season, w), available(w), team_of,
                self.starting_qbs if w <= week + 1 else None,
                chances=chances_in(w),
            )

        weekly: dict[str, StatLine] = {}
        overrides: dict[tuple[str, int], StatLine] = {}
        fallback = None
        missing = 0
        for p in players:
            key = ("DST:" + (nflverse_team(p.pro_team) or "")) if "DST" in p.positions else gsis_of.get(p.id)
            pts = {w: proj[key] for w, proj in by_week.items() if key in proj}
            if pts:
                for w, v in pts.items():
                    overrides[(p.id, w)] = {"FPTS": round(max(v, 0.0), 2)}
                weekly[p.id] = {"FPTS": round(max(sum(pts.values()) / len(pts), 0.0), 2)}
                continue
            # Not expected to play this season per the model (no team, or out): fall back to his average.
            fallback = fallback or self._simple(rules, week)
            v = fallback(p, key)
            if v is None:
                missing += 1
            else:
                weekly[p.id] = {"FPTS": round(max(v, 0.0), 2)}
        if missing:
            log.info("No nflverse history for %d players (rookies without games, or unmatched ids)", missing)

        byes = self.byes()
        team_byes = {}
        for p in players:
            t = nflverse_team(p.pro_team)
            if p.pro_team and t in byes:
                team_byes[p.pro_team] = byes[t]
        return StaticFootballProjections(weekly, team_byes, overrides, self.opponents(players))

    def opponents(self, players: Iterable[Player]) -> dict[tuple[str, int], str]:
        """(platform team name, week) -> its opponent's platform name, this season."""
        name = {nflverse_team(p.pro_team): p.pro_team for p in players if p.pro_team}
        out = {}
        for g in self.games:
            if g["season"] != self.season:
                continue
            for a, b in ((g["home_team"], g["away_team"]), (g["away_team"], g["home_team"])):
                out[(name.get(a, a), g["week"])] = name.get(b, b)
        return out

    def _simple(self, rules: dict[str, float], week: int) -> Callable[[Player, str | None], float | None]:
        """The recency-weighted average of a player's games (the backtest's baseline)."""
        by_player, by_defense = self.player_points(rules), self.defense_points(rules)

        def project(p: Player, key: str | None) -> float | None:
            if key is None:
                return None
            history = by_defense.get(key[4:]) if key.startswith("DST:") else by_player.get(key)
            if not history:
                return None
            this = [(w, pts) for w, pts in history.get(self.season, []) if w <= week]
            last = history.get(self.season - 1, [])
            return weighted_projection(this, week, sum(pts for _, pts in last) / len(last) if last else None)
        return project

