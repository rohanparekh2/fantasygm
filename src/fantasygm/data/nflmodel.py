"""NFL projection model: opportunity x efficiency x matchup, from nflverse box scores.

For one game, a player's expected stats are

    team volume (pass attempts, targets, carries per game)
      x his share of it among the teammates who are playing
      x his efficiency per opportunity (shrunk toward his position's average)
      x matchup: yardage scaled by how the opponent defends his position,
                 touchdowns by the team's implied points for that game

Implied points come from the betting line when there is one (nflverse
schedules), otherwise from team offense and defense ratings. When a player is
out, he's dropped and his share goes to teammates, mostly at his position. The
starting QB comes from the depth chart (or, in backtests, who actually started).
Kickers scale with implied points. Team defenses come from their own sack and
turnover rates, the opponent offense's tendencies, and the opponent's implied
points (points-allowed tiers are scored over a distribution, not a point guess). Yards-allowed
tiers are scored the same way, around the yards the opponent's offense gains against an average
defense, scaled by what this defense gives up.

Everything is weighted toward recent games (half-life HALF_LIFE weeks); last
season counts at PRIOR_SEASON weight. `backtest` measures the model against the
simple recency-weighted average on past weeks.
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Callable, Iterable

import numpy as np

from fantasygm.data.nfl import (
    PLAYER_STATS, _clean, defense_game_points, league_scoring, net_yards, player_game_points, points_allowed_points,
    tier_ranges, weighted_projection, yards_allowed_by_game,
)

HALF_LIFE = 5.0  # weeks
PRIOR_SEASON = 0.5  # extra weight multiplier for last season's games
RECENT_WEEKS = 5  # a player counts as part of the team if he played within this many weeks (unless ruled out)
GROUP_PULL = 0.5  # share model only: how much of a position group's lost volume stays in the group (0..1)
USAGE_MODEL = "hybrid"  # "hybrid": strengths (multinomial fit) + position-group pull; "strength"; or "share" (average share)
USAGE_PRIOR = 1.0  # pulls strengths of players with little volume toward a backup's (0.01), in team-games
USAGE_ITERATIONS = 40
MIN_PRESENCE = 0.15
REGULAR_TOUCHES = 4.0  # targets + carries a game
SCORE_SD = 9.5  # spread of a team's points around its implied total
HOME_EDGE = 0.9  # points, each way, when there's no line
SNAP_SHRINK_GAMES = 2.0  # pulls a team's snap capacity at a position toward the league's
QB_EPA_PRIOR = -0.05  # a QB with few dropbacks looks like a backup (EPA per attempt)
QB_EPA_SHRINK = 150.0  # in (weighted) attempts
QB_RECEIVER_EFFECT = 0.7  # receivers' catch rate and yards per target move this much with the QB (log scale)
# Wind (mph, outdoors) above WIND_START cuts passing yardage and kicking beyond what the line's
# total already says: slopes per mph fit on training seasons (NflModel._fit_weather).
WEATHER = True
WIND_START = 10.0
WIND_SLOPES = {"pass": -0.0152, "rush": -0.0111, "kick": -0.0392}  # fit on 2022-2025, used live
# Kickers: "split" projects field goals (the team's FG attempts a game, scaled by expected
# scoring to the KICK_FG_POWER) and extra points (scaled with expected touchdowns) separately,
# each worth the kicker's own points per attempt; "simple" scales his recent points.
KICKER_MODEL = "split"
KICK_FG_POWER = 0.5
KICK_SHRINK = {"fg": 15.0, "xp": 20.0, "team": 25.0}  # attempts; team-games
# Injured defenders and offensive linemen: the expected share of a unit's usual snaps that's
# missing (from the injury report and each player's snaps in the team's last UNIT_GAMES games)
# raises the opponent's yardage (DEF_INJURY) or cuts the team's own (OL_INJURY), per unit missing.
DEF_INJURY = 0.0
OL_INJURY = 0.0
UNIT_GAMES = 4
UNIT_SIZE = {"def": 11.0, "ol": 5.0}
OL_POSITIONS = {"T", "G", "C", "OT", "OG", "OL", "LT", "RT", "LG", "RG"}
UNCERTAIN = 0.97  # players less likely than this to play get with/without scenarios
SNAP_GROUPS = ("RB", "WR", "TE")
RECENT_SNAP_GAMES = 3
# How strongly a change in snaps moves a player's share of targets and carries. Off: in the 2024-25
# realistic backtest, snap-share redistribution on top of the usage model made projections worse
# (the usage model's position-group pull already hands a starter's volume to his backups).
SNAP_POWER = 0.0
ROLE_POWER = 1.0  # how much a questionable player's expected snap share (if he plays) cuts his volume

# Shrinkage strength toward the position average, in (recency-weighted) opportunities.
SHRINK = {
    "catch": 30.0, "ypt": 50.0, "tdpt": 120.0, "ypc": 80.0, "tdpc": 150.0,
    "ypa": 150.0, "tdpa": 300.0, "intpa": 300.0, "cmppa": 150.0, "fum": 300.0, "sackpa": 150.0,
}
# Efficiency is shrunk toward the position average scaled by how valuable his opportunities were
# (his expected rate vs his position's, from nflverse expected stats). Off: plain position average.
EXPECTED_PRIOR = True
EXPECTED_SHRINK = 10.0  # pulls a player's expected rate toward his position's, in opportunities
# rate -> (expected numerator, expected opportunities). Not rushing: on 2024 it made RBs worse
# (expected rushing yards hardly vary between backs; the line, not the back, drives them).
EXPECTED_OF = {
    ("rec", "tgt"): ("x_rec", "x_tgt"), ("rec_yd", "tgt"): ("x_rec_yd", "x_tgt"), ("rec_td", "tgt"): ("x_rec_td", "x_tgt"),
    ("cmp", "att"): ("x_cmp", "x_att"), ("pass_yd", "att"): ("x_pass_yd", "x_att"),
    ("pass_td", "att"): ("x_pass_td", "x_att"), ("int", "att"): ("x_int", "x_att"),
}
X_KEYS = sorted({k for pair in EXPECTED_OF.values() for k in pair})
TEAM_SHRINK_GAMES = 3.0
# Tuned on 2024 with opponent adjustment on: matchups move yardage less than raw splits suggest.
DEF_SHRINK = {"tgt": 240.0, "car": 320.0, "att": 480.0}
# Rate defenses against the offenses they faced: offense and defense yardage factors solved
# together (alternating, OPP_ITERATIONS times). Off: raw yards allowed per opportunity.
OPP_ADJUST = True
OPP_ITERATIONS = 8
DST_SHRINK_GAMES = 4.0

PLAYER_KEYS = ("pass_yd", "pass_td", "pass_int", "pass_cmp", "pass_att", "rush_yd", "rush_td", "rush_att",
               "rec", "rec_yd", "rec_td", "rec_tgt", "fum_lost", "pass_2pt", "rush_2pt", "rec_2pt")
KICKER_KEYS = ("fgm_0_19", "fgm_20_29", "fgm_30_39", "fgm_40_49", "fgm_50p", "fgm_50_59", "fgm_60p",
               "fgmiss", "xpm", "xpmiss")


def tgt_group(pos: str) -> str:
    return {"FB": "RB", "RB": "RB", "WR": "WR", "TE": "TE"}.get(pos, "OTH")


def car_group(pos: str) -> str:
    return {"QB": "QB", "RB": "RB", "FB": "RB"}.get(pos, "OTH")


def snap_group(pos: str | None) -> str | None:
    return {"RB": "RB", "FB": "RB", "HB": "RB", "WR": "WR", "TE": "TE"}.get((pos or "").upper())


def tindex(season: int, week: int) -> int:
    return season * 18 + week


def implied_from_line(spread: float | None, total: float | None, home: bool) -> float | None:
    """nflverse spread_line is the home team's expected margin."""
    if spread is None or total is None:
        return None
    return (total + spread) / 2 if home else (total - spread) / 2


def expected_tier_points(mean: float, scoring: dict[str, float], sd: float = SCORE_SD) -> float:
    """Points-allowed scoring averaged over a normal distribution of points allowed."""
    total = norm = 0.0
    for pts in range(0, 71):
        p = math.exp(-0.5 * ((pts - mean) / sd) ** 2)
        total += p * points_allowed_points(pts, scoring)
        norm += p
    return total / norm if norm else 0.0


YARDS_SD = 80.0  # spread of a team's yards around what its offense and the defense predict (2024-25)
YARDS_SHRINK_GAMES = 6.0  # games of league average mixed into each offense's and defense's yards
LEAGUE_YARDS = 332.0  # net yards per team-game, 2024-25, when there's no history


def expected_yards_points(mean: float, scoring: dict[str, float], sd: float = YARDS_SD) -> float:
    """Yards-allowed scoring (tiers and per yard) averaged over a normal distribution of yards allowed."""
    cdf = lambda x: 0.0 if x == -math.inf else 1.0 if x == math.inf else 0.5 * (1 + math.erf((x - mean) / (sd * math.sqrt(2))))
    return scoring.get("yds_allow", 0.0) * mean + sum(
        pts * (cdf(hi) - cdf(lo)) for lo, hi, pts in tier_ranges(scoring, "yds_allow_"))


def _sum(d: dict, key, value: float, weight: float) -> None:
    d[key] = d.get(key, 0.0) + value * weight


@dataclass
class PlayerHistory:
    pos: str
    name: str
    team: str | None = None  # team in his most recent game
    last_t: int = 0
    s: dict[str, float] = field(default_factory=dict)  # weighted sums

    def get(self, k: str) -> float:
        return self.s.get(k, 0.0)


class NflModel:
    """Box-score history, ready to produce projections as of any week."""

    def __init__(self, player_games: Iterable[dict], team_games: Iterable[dict], games: Iterable[dict],
                 scoring: dict[str, float] | None = None, snaps: Iterable[dict] = (),
                 fit_seasons: Iterable[int] | None = None, weather_seasons: Iterable[int] | None = None):
        """`snaps`: offensive snap shares (fantasygm.data.nfl.load_nflverse). `fit_seasons`: seasons
        for the few league-wide coefficients (game script); keep backtest seasons out of it."""
        self.scoring = league_scoring(scoring)
        self.rows = sorted((_clean(r) for r in player_games if r.get("player_id") and r.get("team")),
                           key=lambda r: (r["season"], r["week"]))
        self.team_rows = [_clean(r) for r in team_games]
        self.games = list(games)
        # Per team-game totals, for shares.
        self.team_week: dict[tuple[int, int, str], dict[str, float]] = defaultdict(lambda: defaultdict(float))
        for r in self.rows:
            tw = self.team_week[(r["season"], r["week"], r["team"])]
            tw["tgt"] += r["targets"]
            tw["car"] += r["carries"]
            tw["att"] += r["attempts"]
            tw["tgt_" + tgt_group(r["position"])] += r["targets"]
            tw["car_" + car_group(r["position"])] += r["carries"]
            tw["sacks_taken"] += r.get("sacks_suffered", 0.0)
            tw["ints_thrown"] += r["passing_interceptions"]
        # Who played when, for presence rates.
        self.appearances: dict[str, list[tuple[int, str]]] = defaultdict(list)
        for r in self.rows:
            self.appearances[r["player_id"]].append((tindex(r["season"], r["week"]), r["team"]))
        self.team_game_t: dict[str, list[int]] = defaultdict(list)
        for s, w, tm in sorted(self.team_week):
            self.team_game_t[tm].append(tindex(s, w))
        # Arrays for fitting usage strengths (see ModelState.usage).
        pids = sorted({r["player_id"] for r in self.rows})
        self.pid_index = {p: i for i, p in enumerate(pids)}
        self.pids = pids
        gkeys = sorted(self.team_week)
        gindex = {k: i for i, k in enumerate(gkeys)}
        self.r_pid = np.array([self.pid_index[r["player_id"]] for r in self.rows], dtype=np.int64)
        self.r_game = np.array([gindex[(r["season"], r["week"], r["team"])] for r in self.rows], dtype=np.int64)
        self.r_t = np.array([tindex(r["season"], r["week"]) for r in self.rows], dtype=np.int64)
        self.r_season = np.array([r["season"] for r in self.rows], dtype=np.int64)
        self.r_x = {"tgt": np.array([r["targets"] for r in self.rows], dtype=float),
                    "car": np.array([r["carries"] for r in self.rows], dtype=float)}
        self.g_total = {k: np.array([self.team_week[g][k] for g in gkeys], dtype=float) for k in ("tgt", "car")}
        self.kicker_points = {
            id(r): sum(self.scoring.get(k, 0.0) * float(PLAYER_STATS[k](r)) for k in KICKER_KEYS if k in PLAYER_STATS)
            for r in self.rows if r["position"] == "K"
        }
        xp_keys = ("xpm", "xpmiss")
        # Kicker rows: (field-goal points, attempts, extra-point points, attempts) in this scoring.
        self.kicker_split = {
            id(r): (sum(self.scoring.get(k, 0.0) * float(PLAYER_STATS[k](r))
                        for k in KICKER_KEYS if k in PLAYER_STATS and k not in xp_keys),
                    sum(float(r.get(c) or 0.0) for c in ("fg_made_0_19", "fg_made_20_29", "fg_made_30_39",
                                                         "fg_made_40_49", "fg_made_50_59", "fg_made_60_", "fg_missed")),
                    sum(self.scoring.get(k, 0.0) * float(PLAYER_STATS[k](r)) for k in xp_keys if k in PLAYER_STATS),
                    float(r.get("pat_made") or 0.0) + float(r.get("pat_missed") or 0.0))
            for r in self.rows if r["position"] == "K"
        }
        # Snap shares: per player-game, per team-game by position group, and each group's ceiling.
        self.snap_rows = sorted(
            (r for r in snaps if r["offense_pct"] > 0 and snap_group(r["position"])),
            key=lambda r: (r["season"], r["week"]),
        )
        self.team_snaps: dict[tuple[int, int, str], dict[str, float]] = defaultdict(lambda: defaultdict(float))
        by_group: dict[str, list[float]] = defaultdict(list)
        for r in self.snap_rows:
            g = snap_group(r["position"])
            self.team_snaps[(r["season"], r["week"], r["team"])][g] += r["offense_pct"]
            by_group[g].append(r["offense_pct"])
        self.snap_cap = {g: float(np.percentile(v, 90)) if v else 1.0 for g, v in by_group.items()}
        # Defenders' and offensive linemen's snap shares: team -> [(time, player, unit, share)].
        self.unit_rows: dict[str, list[tuple[int, str, str, float]]] = defaultdict(list)
        for r in snaps:
            if r.get("defense_pct", 0.0) > 0:
                self.unit_rows[r["team"]].append((tindex(r["season"], r["week"]), r["player_id"], "def", r["defense_pct"]))
            elif r.get("position") in OL_POSITIONS and r["offense_pct"] > 0:
                self.unit_rows[r["team"]].append((tindex(r["season"], r["week"]), r["player_id"], "ol", r["offense_pct"]))
        self.script = self._fit_game_script(set(fit_seasons) if fit_seasons is not None else None)
        # Weather effects: refit on `weather_seasons` (backtests), else the 2022-2025 fit.
        self.weather = self._fit_weather(set(weather_seasons)) if weather_seasons is not None else dict(WIND_SLOPES)

    def _fit_game_script(self, seasons: set[int] | None) -> dict[str, float]:
        """How team pass attempts and carries move with the expected margin (from the line):
        the slope of (game volume / team's season average - 1) on expected margin."""
        season_avg: dict[tuple[int, str], dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
        for (s, w, tm), tw in self.team_week.items():
            for k in ("att", "car"):
                season_avg[(s, tm)][k].append(tw[k])
        xs, ys = [], {"att": [], "car": []}
        for g in self.games:
            if g.get("spread_line") is None or g.get("total_line") is None:
                continue
            if seasons is not None and g["season"] not in seasons:
                continue
            for home in (True, False):
                team = g["home_team"] if home else g["away_team"]
                tw = self.team_week.get((g["season"], g["week"], team))
                avg = season_avg.get((g["season"], team))
                if not tw or not avg:
                    continue
                margin = g["spread_line"] if home else -g["spread_line"]
                xs.append(margin)
                for k in ("att", "car"):
                    mean = sum(avg[k]) / len(avg[k])
                    ys[k].append(tw[k] / mean - 1 if mean else 0.0)
        if len(xs) < 50:
            return {"att": 0.0, "car": 0.0}
        x = np.array(xs)
        return {k: float(np.dot(x - x.mean(), np.array(v)) / np.dot(x - x.mean(), x - x.mean())) for k, v in ys.items()}

    def _fit_weather(self, seasons: set[int] | None) -> dict[str, float]:
        """Per mph of wind above WIND_START: the log change in a team's passing and rushing yards
        and its kicker's points, against its own season average (least squares through 0)."""
        season_avg: dict[tuple[int, str], dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
        k_pts: dict[tuple[int, int, str], float] = defaultdict(float)
        for r in self.rows:
            if r["position"] == "K":
                k_pts[(r["season"], r["week"], r["team"])] += self.kicker_points[id(r)]
        totals: dict[tuple[int, int, str], dict[str, float]] = defaultdict(lambda: defaultdict(float))
        for r in self.rows:
            t = totals[(r["season"], r["week"], r["team"])]
            t["pass"] += r["passing_yards"]
            t["rush"] += r["rushing_yards"]
        for key, t in totals.items():
            t["kick"] = k_pts.get(key, 0.0)
            for k, v in t.items():
                season_avg[(key[0], key[2])][k].append(v)
        xs, ys = [], defaultdict(list)
        for g in self.games:
            w = game_wind(g)
            if seasons is not None and g["season"] not in seasons or w is None:
                continue
            for team in (g["home_team"], g["away_team"]):
                t, avg = totals.get((g["season"], g["week"], team)), season_avg.get((g["season"], team))
                if not t or not avg:
                    continue
                xs.append(max(w - WIND_START, 0.0))
                for k in ("pass", "rush", "kick"):
                    mean = sum(avg[k]) / len(avg[k])
                    ys[k].append(math.log((max(t[k], 0.0) + 0.1 * mean) / (1.1 * mean)) if mean > 0 else 0.0)
        x = np.array(xs)
        if len(x) < 100 or not (x > 0).any():
            return {"pass": 0.0, "rush": 0.0, "kick": 0.0}
        return {k: float(np.clip(np.dot(x, np.array(v)) / np.dot(x, x), -0.05, 0.05)) for k, v in ys.items()}

    def game_points(self, row: dict) -> float:
        return player_game_points(row, self.scoring)

    def as_of(self, season: int, week: int) -> "ModelState":
        return ModelState(self, season, week)


class ModelState:
    """Everything known before (season, week): player histories, team and defense ratings."""

    def __init__(self, model: NflModel, season: int, week: int):
        self.model, self.season, self.week = model, season, week
        self.t = tindex(season, week)
        sc = model.scoring
        self.players: dict[str, PlayerHistory] = {}
        pos_sums: dict[str, dict[str, float]] = defaultdict(dict)
        team: dict[str, dict[str, float]] = defaultdict(dict)
        allowed: dict[str, dict[str, float]] = defaultdict(dict)  # by defense
        league: dict[str, float] = {}
        matchups: dict[tuple, dict[str, float]] = defaultdict(dict)  # (offense, defense, season, week) -> sums

        def weight(s: int, w: int) -> float:
            if s < season - 1:
                return 0.0
            wt = 0.5 ** ((self.t - tindex(s, w) - 1) / HALF_LIFE)
            return wt * (PRIOR_SEASON if s < season else 1.0)

        seen_team_weeks = set()
        for r in model.rows:
            s, w = r["season"], r["week"]
            if tindex(s, w) >= self.t:
                break
            wt = weight(s, w)
            if wt == 0.0:
                continue
            pos = r["position"]
            tw = model.team_week[(s, w, r["team"])]
            p = self.players.get(r["player_id"])
            if p is None:
                p = self.players[r["player_id"]] = PlayerHistory(pos, r["player_display_name"])
            p.team, p.last_t = r["team"], tindex(s, w)
            st = p.s
            _sum(st, "n", 1.0, wt)
            for k, col in (("tgt", "targets"), ("rec", "receptions"), ("rec_yd", "receiving_yards"),
                           ("rec_td", "receiving_tds"), ("car", "carries"), ("rush_yd", "rushing_yards"),
                           ("rush_td", "rushing_tds"), ("att", "attempts"), ("cmp", "completions"),
                           ("pass_yd", "passing_yards"), ("pass_td", "passing_tds"),
                           ("int", "passing_interceptions"), ("epa", "passing_epa"),
                           ("pass_2pt", "passing_2pt_conversions"),
                           ("rush_2pt", "rushing_2pt_conversions"), ("rec_2pt", "receiving_2pt_conversions")):
                _sum(st, k, r[col], wt)
            fum = r["sack_fumbles_lost"] + r["rushing_fumbles_lost"] + r["receiving_fumbles_lost"]
            _sum(st, "fum", fum, wt)
            if "x_tgt" in r:
                for k in X_KEYS:
                    _sum(st, k, r[k], wt)
                    _sum(pos_sums[pos], k, r[k], wt)
            touches = r["targets"] + r["carries"] + r["attempts"]
            _sum(st, "touches", touches, wt)
            _sum(st, "tgt_den", tw["tgt"], wt)
            _sum(st, "car_den", tw["car"], wt)
            _sum(st, "att_den", tw["att"], wt)
            if pos == "K":
                _sum(st, "k_pts", model.kicker_points[id(r)], wt)
                for k, v in zip(("k_fg_pts", "k_fga", "k_xp_pts", "k_xpa"), model.kicker_split[id(r)]):
                    _sum(st, k, v, wt)
                    _sum(pos_sums["K"], k, v, wt)
                    _sum(team[r["team"]], k, v, wt)
                    _sum(league, k, v, wt)
            # Position averages
            ps = pos_sums[pos]
            for k, v in (("tgt", r["targets"]), ("rec", r["receptions"]), ("rec_yd", r["receiving_yards"]),
                         ("rec_td", r["receiving_tds"]), ("car", r["carries"]), ("rush_yd", r["rushing_yards"]),
                         ("rush_td", r["rushing_tds"]), ("att", r["attempts"]), ("cmp", r["completions"]),
                         ("pass_yd", r["passing_yards"]), ("pass_td", r["passing_tds"]),
                         ("int", r["passing_interceptions"]), ("fum", fum), ("touches", touches), ("n", 1.0),
                         ("k_pts", model.kicker_points.get(id(r), 0.0))):
                _sum(ps, k, v, wt)
            # Defense allowed (by the opponent), and per game for opponent adjustment
            d = allowed[r["opponent_team"]]
            g = tgt_group(pos)
            ga = matchups[(r["team"], r["opponent_team"], s, w)]
            ga["wt"] = wt
            for k, v in (("tgt_" + g, r["targets"]), ("rec_yd_" + g, r["receiving_yards"]), ("car", r["carries"]),
                         ("rush_yd", r["rushing_yards"]), ("att", r["attempts"]), ("pass_yd", r["passing_yards"])):
                ga[k] = ga.get(k, 0.0) + v
            _sum(d, "tgt_" + g, r["targets"], wt)
            _sum(d, "rec_yd_" + g, r["receiving_yards"], wt)
            _sum(d, "car", r["carries"], wt)
            _sum(d, "rush_yd", r["rushing_yards"], wt)
            _sum(d, "att", r["attempts"], wt)
            _sum(d, "pass_yd", r["passing_yards"], wt)
            for k, v in (("tgt_" + g, r["targets"]), ("rec_yd_" + g, r["receiving_yards"]), ("car", r["carries"]),
                         ("rush_yd", r["rushing_yards"]), ("att", r["attempts"]), ("pass_yd", r["passing_yards"])):
                _sum(league, k, v, wt)
            # Team volume (once per team-game)
            key = (s, w, r["team"])
            if key not in seen_team_weeks:
                seen_team_weeks.add(key)
                ts = team[r["team"]]
                _sum(ts, "n", 1.0, wt)
                for k, v in tw.items():
                    _sum(ts, k, v, wt)
                _sum(league, "team_n", 1.0, wt)
                for k in ("tgt", "car", "att", "sacks_taken", "ints_thrown"):
                    _sum(league, "team_" + k, tw[k], wt)

        # Points for / against and team defense stats.
        for g in model.games:
            s, w = g["season"], g["week"]
            if tindex(s, w) >= self.t or g["home_score"] is None:
                continue
            wt = weight(s, w)
            if wt == 0.0:
                continue
            for tm, pf, pa in ((g["home_team"], g["home_score"], g["away_score"]),
                               (g["away_team"], g["away_score"], g["home_score"])):
                ts = team[tm]
                _sum(ts, "games", 1.0, wt)
                _sum(ts, "pf", pf, wt)
                _sum(ts, "pa", pa, wt)
                _sum(league, "games", 1.0, wt)
                _sum(league, "pf", pf, wt)
        for r in model.team_rows:
            s, w = r["season"], r["week"]
            if tindex(s, w) >= self.t:
                continue
            wt = weight(s, w)
            if wt == 0.0:
                continue
            ts = team[r["team"]]
            stats = {
                "sack": r["def_sacks"], "int": r["def_interceptions"], "fum_rec": r["fumble_recovery_opp"],
                "def_td": r["def_tds"] + r["fumble_recovery_tds"], "safe": r["def_safeties"],
                "blk_kick": r["def_punt_blocks"] + r["def_fg_blocks"] + r["def_pat_blocks"],
                "def_st_td": r["special_teams_tds"], "ff": r.get("def_fumbles_forced", 0.0),
            }
            _sum(ts, "dst_n", 1.0, wt)
            _sum(league, "dst_n", 1.0, wt)
            if r.get("opponent_team") and "passing_yards" in r:  # this offense's yards, the opponent's allowed
                y = net_yards(r)
                _sum(ts, "off_yds", y, wt)
                _sum(ts, "off_yds_n", 1.0, wt)
                _sum(team[r["opponent_team"]], "dst_yds", y, wt)
                _sum(team[r["opponent_team"]], "dst_yds_n", 1.0, wt)
                _sum(league, "yds", y, wt)
                _sum(league, "yds_n", 1.0, wt)
            for k, v in stats.items():
                _sum(ts, "dst_" + k, v, wt)
                _sum(league, "dst_" + k, v, wt)

        self.pos_sums, self.team, self.allowed, self.league = pos_sums, team, allowed, league
        self.def_factors = self._opponent_adjusted(matchups) if OPP_ADJUST else {}
        self.avg_pts = league.get("pf", 0.0) / league["games"] if league.get("games") else 22.0
        self.scoring = sc

        # Snap shares: each player's (in games he played) and each team's total by position group.
        self.snap: dict[str, list[float]] = {}  # pid -> [weighted pct sum, weight]
        self.snap_games: dict[str, set[int]] = defaultdict(set)  # pid -> times he took snaps
        self.team_games_t: dict[str, list[int]] = defaultdict(list)  # team -> its game times, in order
        team_snap: dict[str, dict[str, float]] = defaultdict(dict)
        league_snap: dict[str, float] = {}
        seen = set()
        for r in model.snap_rows:
            s, w = r["season"], r["week"]
            if tindex(s, w) >= self.t:
                break
            wt = weight(s, w)
            if wt == 0.0:
                continue
            acc = self.snap.setdefault(r["player_id"], [0.0, 0.0])
            acc[0] += wt * r["offense_pct"]
            acc[1] += wt
            self.snap_games[r["player_id"]].add(tindex(s, w))
            key = (s, w, r["team"])
            if key not in seen:
                seen.add(key)
                self.team_games_t[r["team"]].append(tindex(s, w))
                ts = team_snap[r["team"]]
                _sum(ts, "n", 1.0, wt)
                _sum(league_snap, "n", 1.0, wt)
                for g, v in model.team_snaps[key].items():
                    _sum(ts, g, v, wt)
                    _sum(league_snap, g, v, wt)
        self.team_snap, self.league_snap = team_snap, league_snap
        self._rosters: dict[int, dict[str, list[str]]] = {}
        self._team_of: dict[str, str] | None = None
        self._usage: dict[str, dict[str, float]] = {}
        self._wind = {"pass": 1.0, "rush": 1.0, "kick": 1.0}  # this game's weather multipliers
        self.missing: dict[str, dict[str, float]] = {}  # team -> unit -> expected share missing this week

    def usage(self, kind: str) -> dict[str, float]:
        """Each player's usage strength for targets or carries: his share of a game's volume is
        his strength over the total strength of the teammates who played in it (a multinomial
        choice model, fitted by minorize-maximize). Fill-ins who saw extra volume while a
        starter was out, and the starter himself, both come out right."""
        if kind in self._usage:
            return self._usage[kind]
        m = self.model
        mask = (m.r_t < self.t) & (m.r_season >= self.season - 1)
        p, g, t, x = m.r_pid[mask], m.r_game[mask], m.r_t[mask], m.r_x[kind][mask]
        w = 0.5 ** ((self.t - t - 1) / HALF_LIFE) * np.where(m.r_season[mask] < self.season, PRIOR_SEASON, 1.0)
        total = m.g_total[kind][g]
        n_p, n_g = len(m.pids), len(m.g_total[kind])
        num = np.bincount(p, weights=w * x, minlength=n_p) + USAGE_PRIOR * 0.01
        u = np.full(n_p, 0.05)
        for _ in range(USAGE_ITERATIONS):
            d = np.bincount(g, weights=u[p], minlength=n_g)
            den = np.bincount(p, weights=w * total / d[g], minlength=n_p) + USAGE_PRIOR
            u = num / den
        played = np.bincount(p, minlength=n_p) > 0
        self._usage[kind] = {m.pids[i]: float(u[i]) for i in np.nonzero(played)[0]}
        return self._usage[kind]

    # --- Ratings ---

    def team_rate(self, team: str, key: str) -> float:
        """Per-game team volume, shrunk toward the league average."""
        ts, lg = self.team.get(team, {}), self.league
        avg = lg.get("team_" + key, 0.0) / lg["team_n"] if lg.get("team_n") else 0.0
        return (ts.get(key, 0.0) + TEAM_SHRINK_GAMES * avg) / (ts.get("n", 0.0) + TEAM_SHRINK_GAMES)

    def points_for(self, team: str) -> float:
        ts = self.team.get(team, {})
        return (ts.get("pf", 0.0) + TEAM_SHRINK_GAMES * self.avg_pts) / (ts.get("games", 0.0) + TEAM_SHRINK_GAMES)

    def points_against(self, team: str) -> float:
        ts = self.team.get(team, {})
        return (ts.get("pa", 0.0) + TEAM_SHRINK_GAMES * self.avg_pts) / (ts.get("games", 0.0) + TEAM_SHRINK_GAMES)

    def implied(self, team: str, opp: str, home: bool) -> float:
        """Expected points without a betting line: offense + opponent defense - average, plus home field."""
        est = self.points_for(team) + self.points_against(opp) - self.avg_pts + (HOME_EDGE if home else -HOME_EDGE)
        return max(est, 6.0)

    @staticmethod
    def _kinds() -> list[tuple[str, str, float]]:
        """(opportunities, yards, shrinkage) for each matchup kind."""
        return [*((f"tgt_{g}", f"rec_yd_{g}", DEF_SHRINK["tgt"]) for g in ("RB", "WR", "TE")),
                ("car", "rush_yd", DEF_SHRINK["car"]), ("att", "pass_yd", DEF_SHRINK["att"])]

    def _opponent_adjusted(self, matchups: dict[tuple, dict[str, float]]) -> dict[tuple[str, str], float]:
        """(defense, yards key) -> yards allowed per opportunity vs what the offenses it faced
        usually gain, with offense and defense factors solved together and both shrunk to 1."""
        out = {}
        games = list(matchups.items())
        for opp, yds, k in self._kinds():
            rows = [(o, d, m["wt"], m.get(opp, 0.0), m.get(yds, 0.0)) for (o, d, _, _), m in games if m.get(opp)]
            tot_o = sum(w * x for _, _, w, x, _ in rows)
            if not tot_o:
                continue
            avg = sum(w * y for _, _, w, _, y in rows) / tot_o
            if avg <= 0:
                continue
            off: dict[str, float] = defaultdict(lambda: 1.0)
            dfn: dict[str, float] = defaultdict(lambda: 1.0)
            for _ in range(OPP_ITERATIONS):
                num, den = defaultdict(float), defaultdict(float)
                for o, d, w, x, y in rows:
                    num[o] += w * y
                    den[o] += w * x * avg * dfn[d]
                off = defaultdict(lambda: 1.0, {t: (num[t] + k * avg) / (den[t] + k * avg) for t in num})
                num, den = defaultdict(float), defaultdict(float)
                for o, d, w, x, y in rows:
                    num[d] += w * y
                    den[d] += w * x * avg * off[o]
                dfn = defaultdict(lambda: 1.0, {t: (num[t] + k * avg) / (den[t] + k * avg) for t in num})
            for t, f in dfn.items():
                out[(t, yds)] = f
        return out

    def defense_factor(self, defense: str, kind: str, group: str = "") -> float:
        """Yards the defense allows per opportunity, relative to average (1.0 = average), shrunk."""
        d, lg = self.allowed.get(defense, {}), self.league
        if kind == "rec":
            opp, yds, k = "tgt_" + group, "rec_yd_" + group, DEF_SHRINK["tgt"]
        elif kind == "rush":
            opp, yds, k = "car", "rush_yd", DEF_SHRINK["car"]
        else:
            opp, yds, k = "att", "pass_yd", DEF_SHRINK["att"]
        if self.def_factors:
            return self.def_factors.get((defense, yds), 1.0)
        if not lg.get(opp):
            return 1.0
        avg = lg[yds] / lg[opp]
        if avg <= 0:
            return 1.0
        return ((d.get(yds, 0.0) + k * avg) / (d.get(opp, 0.0) + k)) / avg

    def rate(self, p: PlayerHistory, num: str, den: str, shrink: str, group_pos: str | None = None) -> float:
        """Per-opportunity rate, shrunk toward the position average (scaled by the value of his
        opportunities, with EXPECTED_PRIOR)."""
        ps = self.pos_sums.get(group_pos or p.pos, {})
        prior = ps.get(num, 0.0) / ps[den] if ps.get(den) else 0.0
        xs = EXPECTED_OF.get((num, den)) if EXPECTED_PRIOR else None
        if xs and ps.get(xs[1]) and ps.get(xs[0]):
            pos_x = ps[xs[0]] / ps[xs[1]]
            his_x = (p.get(xs[0]) + EXPECTED_SHRINK * pos_x) / (p.get(xs[1]) + EXPECTED_SHRINK)
            prior *= his_x / pos_x
        k = SHRINK[shrink]
        return (p.get(num) + k * prior) / (p.get(den) + k)

    # --- Projection ---

    def roster(self, team: str, team_of: dict[str, str] | None) -> list[str]:
        """Players with history whose current team is `team` (team_of overrides their last game's team)."""
        key = id(team_of)
        if key not in self._rosters:
            by_team: dict[str, list[str]] = defaultdict(list)
            for pid, p in self.players.items():
                if p.pos in ("QB", "RB", "FB", "WR", "TE", "K"):
                    by_team[(team_of or {}).get(pid, p.team)].append(pid)
            self._rosters[key] = by_team
        return self._rosters[key].get(team, [])

    def project_game(
        self,
        team: str,
        opp: str,
        home: bool,
        implied: float | None = None,
        implied_opp: float | None = None,
        available: Callable[[str], bool | None] | None = None,
        team_of: dict[str, str] | None = None,
        starting_qb: str | None = None,
        presence: bool = True,
        chances: dict[str, tuple[float, float]] | None = None,
        wind: float | None = None,
    ) -> dict[str, float]:
        """Expected fantasy points for `team`'s players (by gsis id) and its defense ("DST:<team>").

        `available` says who's ruled out (False), surely in (True) or unknown (None: in if he played
        recently). `chances` gives players who might not play a (P(plays), role) pair: the game is
        projected with each of them in (at `role` times his usual snaps) and out, and the results are
        weighted by the chance. With `presence`, players are weighted by how often they play when
        healthy; turn it off when `available` already says exactly who plays, as in backtests."""
        line = implied is not None
        self._team_of = team_of
        gust = max((wind or 0.0) - WIND_START, 0.0) if WEATHER else 0.0
        self._wind = {k: math.exp(v * gust) for k, v in self.model.weather.items()}
        implied = implied if implied is not None else self.implied(team, opp, home)
        implied_opp = implied_opp if implied_opp is not None else self.implied(opp, team, not home)
        available = available or (lambda pid: None)
        chances = chances or {}

        active = []
        for pid in self.roster(team, team_of):
            a = available(pid)
            p = self.players[pid]
            if a is False or chances.get(pid, (1.0, 1.0))[0] <= 0.0:
                continue
            if a is None and self.t - p.last_t > RECENT_WEEKS and pid not in chances:
                continue
            active.append(pid)

        uncertain = [pid for pid in active if chances.get(pid, (1.0, 1.0))[0] < UNCERTAIN]
        roles = {pid: chances[pid][1] for pid in active if pid in chances}
        base = self._project_scenario(team, opp, home, implied, implied_opp, line, active, roles,
                                      starting_qb, presence)
        out = dict(base)
        for j in uncertain:
            p_j = chances[j][0]
            without = self._project_scenario(team, opp, home, implied, implied_opp, line,
                                             [pid for pid in active if pid != j], roles, starting_qb, presence)
            for pid in set(base) | set(without):
                if pid == j:
                    continue
                out[pid] = out.get(pid, 0.0) + (1 - p_j) * (without.get(pid, 0.0) - base.get(pid, 0.0))
            out[j] = out.get(j, 0.0) - (1 - p_j) * base.get(j, 0.0)
        return out

    def unit_missing(self, team: str, chances: dict[str, tuple[float, float]]) -> dict[str, float]:
        """Expected share of the team's defense and offensive line missing: each player's chance
        of sitting times his snap share over the team's last UNIT_GAMES games, over the unit's size.
        Players already out for weeks have little recent share, so they barely count."""
        rows = [r for r in self.model.unit_rows.get(team, ()) if r[0] < self.t]
        times = sorted({r[0] for r in rows})[-UNIT_GAMES:]
        if not times:
            return {"def": 0.0, "ol": 0.0}
        recent = set(times)
        share: dict[tuple[str, str], float] = defaultdict(float)
        for t, pid, unit, pct in rows:
            if t in recent:
                share[(pid, unit)] += pct / len(times)
        out = {"def": 0.0, "ol": 0.0}
        for (pid, unit), sh in share.items():
            out[unit] += (1.0 - chances.get(pid, (1.0, 1.0))[0]) * sh / UNIT_SIZE[unit]
        return out

    def usual_qb(self, team: str) -> str | None:
        """The QB who's thrown the most for `team` lately."""
        qbs = [pid for pid in self.roster(team, None) if self.players[pid].pos == "QB"]
        recent = [q for q in qbs if self.t - self.players[q].last_t <= 3] or qbs
        return max(recent, key=lambda q: self.players[q].get("att"), default=None)

    def qb_epa(self, pid: str | None) -> float:
        p = self.players.get(pid) if pid else None
        if p is None:
            return QB_EPA_PRIOR
        return (p.get("epa") + QB_EPA_SHRINK * QB_EPA_PRIOR) / (p.get("att") + QB_EPA_SHRINK)

    def recent_presence(self, pid: str, team: str) -> float:
        """Share of the team's last RECENT_SNAP_GAMES games in which he took snaps."""
        recent = self.team_games_t.get(team, [])[-RECENT_SNAP_GAMES:]
        if not recent:
            return 0.0
        mine = self.snap_games.get(pid, set())
        return sum(1 for t in recent if t in mine) / len(recent)

    def snap_roles(self, team: str, active: list[str], roles: dict[str, float],
                   team_of: dict[str, str] | None = None) -> dict[str, float]:
        """How each active player's snaps compare with his usual share, per position group.

        Snaps are freed up by regulars of the recent rotation who are out now (in proportion to
        how many recent games they played, since longer absences are already reflected in their
        backups' usual shares) and by players whose role is limited. Those go to the next men up,
        in order of usual share, each up to the position's ceiling. A regular coming back after
        missing recent games takes snaps back from the players who filled in."""
        out: dict[str, float] = {}
        active_set = set(active)
        for g in SNAP_GROUPS:
            group = [pid for pid in self.roster(team, team_of)
                     if snap_group(self.players[pid].pos) == g and self.snap.get(pid, [0, 0])[1] > 0]
            usual = {pid: self.snap[pid][0] / self.snap[pid][1] for pid in group}
            presence = {pid: self.recent_presence(pid, team) for pid in group}
            playing = sorted((pid for pid in group if pid in active_set), key=lambda pid: usual[pid], reverse=True)
            if not playing:
                continue
            freed = sum(usual[pid] * presence[pid] for pid in group if pid not in active_set)
            freed += sum(usual[pid] * (1 - roles.get(pid, 1.0)) for pid in playing)
            returning = sum(usual[pid] * (1 - presence[pid]) for pid in playing if roles.get(pid, 1.0) >= 1.0)
            alloc = {pid: usual[pid] * roles.get(pid, 1.0) for pid in playing}
            # Returning regulars take snaps back from those who filled in (most recent, least usual first).
            take = returning
            for pid in reversed(playing):
                if take <= 1e-9:
                    break
                if presence[pid] >= 1.0 and usual[pid] < max(usual.values()):
                    cut = min(take, alloc[pid] * 0.5)
                    alloc[pid] -= cut
                    take -= cut
            # Freed snaps go to the next men up.
            left = freed
            cap = min(self.model.snap_cap.get(g, 1.0), 1.0)
            for pid in playing:
                if left <= 1e-9:
                    break
                if roles.get(pid, 1.0) < 1.0:
                    continue
                extra = min(max(cap - alloc[pid], 0.0), left)
                alloc[pid] += extra
                left -= extra
            for pid in playing:
                out[pid] = alloc[pid] / usual[pid] if usual[pid] > 0 else 1.0
        return out

    def _project_scenario(
        self, team: str, opp: str, home: bool, implied: float, implied_opp: float, line: bool,
        active: list[str], roles: dict[str, float], starting_qb: str | None, presence: bool,
    ) -> dict[str, float]:
        sc = self.scoring
        # One starting QB: the given one, else whoever threw the most recently.
        qbs = [pid for pid in active if self.players[pid].pos == "QB"]
        if starting_qb not in qbs:
            starting_qb = max(qbs, key=lambda q: (self.players[q].last_t, self.players[q].get("att")), default=None)
        active = [pid for pid in active if self.players[pid].pos != "QB" or pid == starting_qb]
        kickers = [pid for pid in active if self.players[pid].pos == "K"]
        kicker = max(kickers, key=lambda k: (self.players[k].last_t, self.players[k].get("n")), default=None)
        skill = [pid for pid in active if self.players[pid].pos not in ("K",)]

        # A different QB than usual: the team scores differently (when the line doesn't already
        # say so) and his receivers catch and gain at his rates rather than the usual QB's.
        usual = self.usual_qb(team)
        qb_catch = qb_yards = 1.0
        if starting_qb and usual and starting_qb != usual:
            if not line:
                implied = max(implied + (self.qb_epa(starting_qb) - self.qb_epa(usual)) * self.team_rate(team, "att"), 6.0)
            new, old = self.players[starting_qb], self.players[usual]
            qb_catch = (self.rate(new, "cmp", "att", "cmppa", "QB") / self.rate(old, "cmp", "att", "cmppa", "QB")) ** QB_RECEIVER_EFFECT
            qb_yards = (self.rate(new, "pass_yd", "att", "ypa", "QB") / self.rate(old, "pass_yd", "att", "ypa", "QB")) ** QB_RECEIVER_EFFECT

        weight = {pid: self.presence(pid) for pid in skill} if presence else {pid: 1.0 for pid in skill}
        if SNAP_POWER > 0:
            for pid, r in self.snap_roles(team, skill, roles, self._team_of).items():
                weight[pid] *= r ** SNAP_POWER
        for pid in skill:
            if pid in roles and (SNAP_POWER == 0 or pid not in self.snap):  # limited role, applied directly
                weight[pid] *= roles[pid] ** ROLE_POWER
        tgt_share = self._shares(team, skill, "tgt", tgt_group, weight)
        car_share = self._shares(team, skill, "car", car_group, weight)
        miss_ol = self.missing.get(team, {}).get("ol", 0.0)
        miss_def = self.missing.get(opp, {}).get("def", 0.0)
        units = (1 + DEF_INJURY * miss_def) * (1 - OL_INJURY * miss_ol)  # yardage, from who's missing
        margin = implied - implied_opp
        team_att = self.team_rate(team, "att") * (1 + self.model.script["att"] * margin)
        team_tgt = self.team_rate(team, "tgt") * (1 + self.model.script["att"] * margin)
        team_car = self.team_rate(team, "car") * (1 + self.model.script["car"] * margin)
        td_scale = implied / max(self.points_for(team), 1.0)

        out: dict[str, float] = {}
        for pid in skill:
            p = self.players[pid]
            pos = "RB" if p.pos == "FB" else p.pos
            e: dict[str, float] = defaultdict(float)
            tgt = tgt_share.get(pid, 0.0) * team_tgt
            car = car_share.get(pid, 0.0) * team_car
            if tgt:
                e["rec_tgt"] = tgt
                e["rec"] = tgt * min(self.rate(p, "rec", "tgt", "catch", pos) * qb_catch, 1.0)
                e["rec_yd"] = (tgt * self.rate(p, "rec_yd", "tgt", "ypt", pos) * qb_yards
                               * self.defense_factor(opp, "rec", tgt_group(pos)) * self._wind["pass"] * units)
                e["rec_td"] = tgt * self.rate(p, "rec_td", "tgt", "tdpt", pos) * td_scale
            if car:
                e["rush_att"] = car
                e["rush_yd"] = (car * self.rate(p, "rush_yd", "car", "ypc", pos) * self.defense_factor(opp, "rush")
                                * self._wind["rush"] * units)
                e["rush_td"] = car * self.rate(p, "rush_td", "car", "tdpc", pos) * td_scale
            if pid == starting_qb:
                att = team_att
                e["pass_att"] = att
                e["pass_cmp"] = att * self.rate(p, "cmp", "att", "cmppa", "QB")
                e["pass_inc"] = att - e["pass_cmp"]
                e["pass_yd"] = (att * self.rate(p, "pass_yd", "att", "ypa", "QB") * self.defense_factor(opp, "pass")
                                * self._wind["pass"] * units)
                e["pass_td"] = att * self.rate(p, "pass_td", "att", "tdpa", "QB") * td_scale
                e["pass_int"] = att * self.rate(p, "int", "att", "intpa", "QB")
            touches = tgt + car + e["pass_att"]
            e["fum_lost"] = touches * self.rate(p, "fum", "touches", "fum", pos)
            n = p.get("n")
            for k in ("pass_2pt", "rush_2pt", "rec_2pt"):
                e[k] = p.get(k) / n * td_scale if n else 0.0
            pts = sum(sc.get(k, 0.0) * v for k, v in e.items())
            if pos == "TE":
                pts += sc.get("bonus_rec_te", 0.0) * e["rec"]
            elif pos == "WR":
                pts += sc.get("bonus_rec_wr", 0.0) * e["rec"]
            elif pos == "RB":
                pts += sc.get("bonus_rec_rb", 0.0) * e["rec"]
            out[pid] = pts

        if kicker is not None:
            p = self.players[kicker]
            ps = self.pos_sums.get("K", {})
            avg = ps.get("k_pts", 0.0) / ps["n"] if ps.get("n") else 0.0
            base = (p.get("k_pts") + 3.0 * avg) / (p.get("n") + 3.0)
            out[kicker] = base * td_scale ** 0.6 * self._wind["kick"]
            if KICKER_MODEL == "split" and ps.get("k_fga") and ps.get("k_xpa") and self.league.get("team_n"):
                ts, lg, ks = self.team.get(team, {}), self.league, KICK_SHRINK
                per_fg = (p.get("k_fg_pts") + ks["fg"] * ps["k_fg_pts"] / ps["k_fga"]) / (p.get("k_fga") + ks["fg"])
                per_xp = (p.get("k_xp_pts") + ks["xp"] * ps["k_xp_pts"] / ps["k_xpa"]) / (p.get("k_xpa") + ks["xp"])
                fga = (ts.get("k_fga", 0.0) + ks["team"] * lg["k_fga"] / lg["team_n"]) / (ts.get("n", 0.0) + ks["team"])
                xpa = (ts.get("k_xpa", 0.0) + ks["team"] * lg["k_xpa"] / lg["team_n"]) / (ts.get("n", 0.0) + ks["team"])
                out[kicker] = (fga * td_scale ** KICK_FG_POWER * per_fg * self._wind["kick"]
                               + xpa * td_scale * per_xp)
        out["DST:" + team] = self.defense_points(team, opp, implied_opp)
        return out

    def presence(self, pid: str) -> float:
        """How often the player plays (records a stat) when available: his games over his team's
        games from his first to his latest appearance this season. An absence after his latest
        game is an injury, which availability handles; for regulars (REGULAR_TOUCHES a game),
        so are gaps of two or more games. Players without games this season count as regulars."""
        apps = self.model.appearances.get(pid, [])
        mine = [(t, team) for t, team in apps if tindex(self.season, 0) < t < self.t]
        if not mine:
            return 1.0
        team = mine[-1][1]
        played_t = [t for t, tm in mine if tm == team]
        first, last = played_t[0], played_t[-1]
        team_t = [t for t in self.model.team_game_t.get(team, []) if first <= t <= last]
        p = self.players.get(pid)
        regular = p is not None and p.get("n") > 0 and (p.get("tgt") + p.get("car")) / p.get("n") >= REGULAR_TOUCHES
        if regular:  # drop multi-game gaps
            played = set(played_t)
            keep, run = [], []
            for t in team_t:
                if t in played:
                    keep += run if len(run) < 2 else []
                    keep.append(t)
                    run = []
                else:
                    run.append(t)
            team_t = keep
        return min(max(len(played_t) / len(team_t), MIN_PRESENCE), 1.0) if team_t else 1.0

    def _shares(self, team: str, active: list[str], kind: str, group: Callable[[str], str],
                weight: dict[str, float] | None = None) -> dict[str, float]:
        """Each active player's share of team volume, re-spread over who's playing.

        A group (e.g. WRs) that lost players keeps GROUP_PULL of its usual volume
        share in log terms; the rest spreads to the other groups.
        """
        ts = self.team.get(team, {})
        total = sum(ts.get(f"{kind}_{g}", 0.0) for g in ("QB", "RB", "WR", "TE", "OTH"))
        raw: dict[str, float] = {}
        by_group: dict[str, float] = defaultdict(float)
        if USAGE_MODEL == "share":
            for pid in active:
                p = self.players[pid]
                den = p.get(kind + "_den")
                if den > 0 and p.get(kind) > 0:
                    raw[pid] = p.get(kind) / den
        else:
            u = self.usage(kind)
            strength = {pid: u[pid] * (weight[pid] if weight else 1.0) for pid in active if u.get(pid, 0.0) > 0}
            total_u = sum(strength.values())
            raw = {pid: v / total_u for pid, v in strength.items()} if total_u else {}
            if USAGE_MODEL == "strength":
                return raw
        for pid, v in raw.items():
            by_group[group(self.players[pid].pos)] += v
        if not raw:
            return {}
        want: dict[str, float] = {}
        for g, r in by_group.items():
            usual = ts.get(f"{kind}_{g}", 0.0) / total if total else r
            want[g] = (usual ** GROUP_PULL) * (r ** (1 - GROUP_PULL)) if usual > 0 else r
        scale = 1.0 / sum(want.values())
        return {pid: s * want[group(self.players[pid].pos)] * scale / by_group[group(self.players[pid].pos)]
                for pid, s in raw.items()}

    def defense_points(self, team: str, opp: str, opp_implied: float) -> float:
        ts, os_, lg, sc = self.team.get(team, {}), self.team.get(opp, {}), self.league, self.scoring
        n = ts.get("dst_n", 0.0)
        exp = {}
        for k in ("sack", "int", "fum_rec", "def_td", "safe", "blk_kick", "def_st_td", "ff"):
            avg = lg.get("dst_" + k, 0.0) / lg["dst_n"] if lg.get("dst_n") else 0.0
            exp[k] = (ts.get("dst_" + k, 0.0) + DST_SHRINK_GAMES * avg) / (n + DST_SHRINK_GAMES)
        # Forced fumbles: the league average for everyone. Teams' own rates are noise (D/ST backtest,
        # 2025-26: correlation with actual points 0.320 with them, 0.327 without).
        exp["ff"] = lg.get("dst_ff", 0.0) / lg["dst_n"] if lg.get("dst_n") else 0.0
        # Opponent tendencies: sacks taken, interceptions thrown (relative to average, shrunk).
        for k, off in (("sack", "sacks_taken"), ("int", "ints_thrown")):
            avg = lg.get("team_" + off, 0.0) / lg["team_n"] if lg.get("team_n") else 0.0
            if avg > 0:
                opp_rate = (os_.get(off, 0.0) + DST_SHRINK_GAMES * avg) / (os_.get("n", 0.0) + DST_SHRINK_GAMES)
                exp[k] *= opp_rate / avg
        pts = sum(sc.get(k, 0.0) * v for k, v in exp.items())
        if any(v for k, v in sc.items() if k.startswith("yds_allow")):
            pts += expected_yards_points(self.yards_allowed(team, opp), sc)
        return pts + expected_tier_points(opp_implied, sc)

    def yards_allowed(self, team: str, opp: str) -> float:
        """Expected net yards `team`'s defense allows `opp`: the offense's yards per game times the
        defense's allowed per game over the league average, each shrunk toward that average."""
        lg = self.league
        avg = lg["yds"] / lg["yds_n"] if lg.get("yds_n") else LEAGUE_YARDS
        rate = lambda d, k: (d.get(k, 0.0) + YARDS_SHRINK_GAMES * avg) / (d.get(k + "_n", 0.0) + YARDS_SHRINK_GAMES)
        return rate(self.team.get(team, {}), "dst_yds") * rate(self.team.get(opp, {}), "off_yds") / avg


# --- Week-level helpers ---

def game_wind(g: dict) -> float | None:
    """Wind in mph at an outdoor game (0 under a roof), None if unknown."""
    if (g.get("roof") or "") in ("dome", "closed"):
        return 0.0
    w = g.get("wind")
    return float(w) if w is not None else None


def week_games(games: Iterable[dict], season: int, week: int) -> list[dict]:
    return [g for g in games if g["season"] == season and g["week"] == week and g.get("game_type", "REG") == "REG"]


def project_week(
    state: ModelState,
    games: Iterable[dict],
    available: Callable[[str], bool | None] | None = None,
    team_of: dict[str, str] | None = None,
    starters: dict[str, str] | None = None,
    presence: bool = True,
    chances: dict[str, tuple[float, float]] | None = None,
) -> dict[str, float]:
    """Expected fantasy points for every player and defense playing in the given games."""
    out: dict[str, float] = {}
    games = list(games)
    if chances and (DEF_INJURY or OL_INJURY):
        state.missing = {t: state.unit_missing(t, chances) for g in games for t in (g["home_team"], g["away_team"])}
    for g in games:
        for home in (True, False):
            team, opp = (g["home_team"], g["away_team"]) if home else (g["away_team"], g["home_team"])
            imp = implied_from_line(g.get("spread_line"), g.get("total_line"), home)
            imp_opp = implied_from_line(g.get("spread_line"), g.get("total_line"), not home)
            out.update(state.project_game(
                team, opp, home, imp, imp_opp, available, team_of, (starters or {}).get(team), presence, chances,
                wind=game_wind(g),
            ))
    return out


# --- Backtest ---

@dataclass
class BacktestResult:
    n: int
    model_mae: float
    baseline_mae: float
    model_corr: float
    baseline_corr: float
    by_position: dict[str, tuple[int, float, float]]  # position -> (n, model MAE, baseline MAE)
    slices: dict[str, tuple[int, float, float]] = field(default_factory=dict)  # e.g. "injury games"
    bias: float = 0.0  # mean (model - actual)
    model_rmse: float = 0.0  # root mean squared error: rewards right averages (what simulations need)
    baseline_rmse: float = 0.0
    # Calibration: band label -> (n, mean actual, mean model, mean baseline). Bands by the model's
    # projection (is a 15-point projection worth 15?) and by recent average (too much regression?).
    calibration: dict[str, tuple[int, float, float, float]] = field(default_factory=dict)
    # Every scored projection: (season, week, team, player id or "DST:team", position, actual, model).
    records: list[tuple] = field(default_factory=list)

    def summary(self) -> str:
        lines = [
            f"{self.n} player-games",
            f"  mean abs error   model {self.model_mae:.2f}   baseline {self.baseline_mae:.2f}  "
            f"({(1 - self.model_mae / self.baseline_mae) * 100:+.1f}% better)",
            f"  RMS error        model {self.model_rmse:.2f}   baseline {self.baseline_rmse:.2f}  "
            f"({(1 - self.model_rmse / self.baseline_rmse) * 100:+.1f}% better)",
            f"  correlation      model {self.model_corr:.3f}  baseline {self.baseline_corr:.3f}",
            f"  model bias       {self.bias:+.2f} pts",
        ]
        for pos, (n, m, b) in sorted(self.by_position.items()):
            lines.append(f"  {pos:<4} n={n:<5} model {m:.2f}  baseline {b:.2f}  ({(1 - m / b) * 100:+.1f}%)")
        for name, (n, m, b) in self.slices.items():
            lines.append(f"  {name}: n={n}  model {m:.2f}  baseline {b:.2f}  ({(1 - m / b) * 100:+.1f}%)")
        if self.calibration:
            lines.append("  calibration (mean actual / model / baseline):")
            for name, (n, a, m, b) in self.calibration.items():
                lines.append(f"    {name:<22} n={n:<5} actual {a:5.2f}  model {m:5.2f}  baseline {b:5.2f}")
        return "\n".join(lines)


def _corr(xs: list[float], ys: list[float]) -> float:
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    sxx = sum((x - mx) ** 2 for x in xs)
    syy = sum((y - my) ** 2 for y in ys)
    return sxy / math.sqrt(sxx * syy) if sxx and syy else 0.0


def backtest(
    model: NflModel,
    weeks: Iterable[tuple[int, int]],
    min_points: float = 5.0,
    realistic: bool = False,
    injuries: dict | None = None,
    snaps: Iterable[dict] = (),
    probabilistic: bool = True,
    fixed_set: bool = False,
) -> BacktestResult:
    """Project past weeks with only earlier data; compare to what happened.

    The baseline is each player's recency-weighted average (last season as a prior).

    Default mode: both are told who played that week, as if all injury news were certain
    before kickoff. With `realistic`, they only get that week's official injury report:
    players ruled Out are out; Doubtful and Questionable players get their learned chance of
    playing (fit on earlier seasons only), the model with with/without scenarios for teammates
    and the baseline as chance x average. Players projected who then didn't play count as zero.
    Both modes tell the model the starting QB, which is almost always known before kickoff.
    Scored on players either method projects at `min_points` or more (with `fixed_set`, the
    baseline alone: the same player-games for every model variant, to compare variants). The "injury games" slice
    is teammates of a top-two target or carry getter who was ruled out or doubtful.
    """
    from fantasygm.data.nflavail import fit_availability

    injuries = injuries or {}
    snaps = list(snaps)
    sc = model.scoring
    pairs: list[tuple[str, float, float, float, bool]] = []  # (position, actual, model, baseline, injury slice)
    records: list[tuple] = []
    history: dict[str, list[tuple[int, int, float]]] = defaultdict(list)  # pid -> (season, week, pts)
    for r in model.rows:
        history[r["player_id"]].append((r["season"], r["week"], model.game_points(r)))
    allowed = {}
    for g in model.games:
        if g["home_score"] is not None:
            allowed[(g["season"], g["week"], g["home_team"])] = g["away_score"]
            allowed[(g["season"], g["week"], g["away_team"])] = g["home_score"]
    yards = yards_allowed_by_game(model.team_rows)
    dst_history: dict[str, list[tuple[int, int, float]]] = defaultdict(list)
    for r in model.team_rows:
        key = (r["season"], r["week"], r["team"])
        dst_history[r["team"]].append((r["season"], r["week"], defense_game_points(r, allowed.get(key), sc, yards.get(key))))
    avail_models = {}

    def baseline(hist: list[tuple[int, int, float]], season: int, week: int) -> float | None:
        this = [(w, p) for s, w, p in hist if s == season and w < week]
        last = [p for s, w, p in hist if s == season - 1]
        return weighted_projection(this, week, sum(last) / len(last) if last else None)

    for season, week in weeks:
        played = [r for r in model.rows if r["season"] == season and r["week"] == week]
        if not played:
            continue
        state = model.as_of(season, week)
        games = [g for g in week_games(model.games, season, week) if g.get("home_score") is not None]  # played
        teams = {g["home_team"] for g in games} | {g["away_team"] for g in games}
        actual = {r["player_id"]: model.game_points(r) for r in played}
        starters = {}
        for g in games:
            for side in ("home", "away"):
                if g.get(f"{side}_qb_id"):
                    starters[g[f"{side}_team"]] = g[f"{side}_qb_id"]
        report = {pid: e for (s, w, pid), e in injuries.items() if s == season and w == week}

        if realistic:
            if season not in avail_models:
                avail_models[season] = fit_availability(injuries, snaps, range(season - 6, season))
            am = avail_models[season]
            chances = {}
            for pid, e in report.items():
                if e["status"] == "Out" or (not probabilistic and e["status"] == "Doubtful"):
                    chances[pid] = (0.0, 0.0)
                elif not probabilistic:
                    chances[pid] = (1.0, 1.0)
                else:
                    chances[pid] = am.chance(e["status"], e["practice"], e["position"])
            proj = project_week(state, games, None, None, starters, presence=True, chances=chances)
            candidates = {pid for t in teams for pid in state.roster(t, None)
                          if state.t - state.players[pid].last_t <= RECENT_WEEKS or pid in chances}
        else:
            active = set(actual)
            team_of = {r["player_id"]: r["team"] for r in played}
            proj = project_week(state, games, lambda pid: pid in active, team_of, starters, presence=False)
            chances = {}
            candidates = active

        kicker_of = {}
        for t in teams:
            ks = [pid for pid in state.roster(t, None) if state.players[pid].pos == "K"]
            kicker_of[t] = max(ks, key=lambda k: (state.players[k].last_t, state.players[k].get("n")), default=None)

        # Teams missing a top-two target or carry getter (ruled out or doubtful).
        hurt_teams = set()
        for t in teams:
            for kind in ("tgt", "car"):
                u = state.usage(kind)
                top = sorted((pid for pid in state.roster(t, None) if state.t - state.players[pid].last_t <= 3),
                             key=lambda pid: u.get(pid, 0.0), reverse=True)[:2]
                if any(report.get(pid, {}).get("status") in ("Out", "Doubtful") for pid in top):
                    hurt_teams.add(t)

        for pid in candidates:
            p = state.players.get(pid)
            pos = p.pos if p else None
            if pos not in ("QB", "RB", "WR", "TE", "K"):
                continue
            m = proj.get(pid, 0.0 if realistic else None)
            b = baseline(history[pid], season, week)
            if m is None or b is None:
                continue
            if realistic:
                b *= chances.get(pid, (1.0, 1.0))[0]
                # Same knowledge as the model: the starting QB, and one kicker per team.
                if pos == "QB" and starters.get(p.team) not in (None, pid):
                    b = 0.0
                if pos == "K" and kicker_of.get(p.team) != pid:
                    b = 0.0
            if (b if fixed_set else max(m, b)) < min_points:
                continue
            team = p.team
            pairs.append((pos, actual.get(pid, 0.0), m, b, team in hurt_teams and report.get(pid, {}).get("status") not in ("Out", "Doubtful")))
            records.append((season, week, team, pid, pos, actual.get(pid, 0.0), m))
        for g in games:
            for tm in (g["home_team"], g["away_team"]):
                act = next((p for s, w, p in dst_history[tm] if s == season and w == week), None)
                m, b = proj.get("DST:" + tm), baseline(dst_history[tm], season, week)
                if act is not None and m is not None and b is not None:
                    pairs.append(("DST", act, m, b, False))
                    records.append((season, week, tm, "DST:" + tm, "DST", act, m))

    def mae(rows, i):
        return sum(abs(r[1] - r[i]) for r in rows) / len(rows) if rows else float("nan")

    by_pos: dict[str, list] = defaultdict(list)
    for row in pairs:
        by_pos[row[0]].append(row)
    hurt = [r for r in pairs if r[4]]
    calibration = {}
    bands = ((5, 10), (10, 15), (15, 20), (20, math.inf))
    for i, label in ((2, "model"), (3, "average")):
        for lo, hi in bands:
            rows = [r for r in pairs if r[0] != "DST" and lo <= r[i] < hi]
            if rows:
                calibration[f"{label} {lo}-{hi if hi < math.inf else ''}"] = (
                    len(rows), *(sum(r[j] for r in rows) / len(rows) for j in (1, 2, 3)))
    return BacktestResult(
        n=len(pairs), records=records,
        model_mae=mae(pairs, 2),
        baseline_mae=mae(pairs, 3),
        model_corr=_corr([r[1] for r in pairs], [r[2] for r in pairs]),
        baseline_corr=_corr([r[1] for r in pairs], [r[3] for r in pairs]),
        by_position={pos: (len(v), mae(v, 2), mae(v, 3)) for pos, v in by_pos.items()},
        slices={"injury games (teammates)": (len(hurt), mae(hurt, 2), mae(hurt, 3))} if hurt else {},
        bias=sum(r[2] - r[1] for r in pairs) / len(pairs) if pairs else 0.0,
        model_rmse=math.sqrt(sum((r[1] - r[2]) ** 2 for r in pairs) / len(pairs)) if pairs else 0.0,
        baseline_rmse=math.sqrt(sum((r[1] - r[3]) ** 2 for r in pairs) / len(pairs)) if pairs else 0.0,
        calibration=calibration,
    )
