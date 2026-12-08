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
points (points-allowed tiers are scored over a distribution, not a point guess).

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

from tradesim.data.nfl import (
    PLAYER_STATS, _clean, defense_game_points, league_scoring, player_game_points, points_allowed_points,
    weighted_projection,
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

# Shrinkage strength toward the position average, in (recency-weighted) opportunities.
SHRINK = {
    "catch": 30.0, "ypt": 50.0, "tdpt": 120.0, "ypc": 80.0, "tdpc": 150.0,
    "ypa": 150.0, "tdpa": 300.0, "intpa": 300.0, "cmppa": 150.0, "fum": 300.0, "sackpa": 150.0,
}
TEAM_SHRINK_GAMES = 3.0
DEF_SHRINK = {"tgt": 60.0, "car": 80.0, "att": 120.0}
DST_SHRINK_GAMES = 4.0

PLAYER_KEYS = ("pass_yd", "pass_td", "pass_int", "pass_cmp", "pass_att", "rush_yd", "rush_td", "rush_att",
               "rec", "rec_yd", "rec_td", "rec_tgt", "fum_lost", "pass_2pt", "rush_2pt", "rec_2pt")
KICKER_KEYS = ("fgm_0_19", "fgm_20_29", "fgm_30_39", "fgm_40_49", "fgm_50p", "fgm_50_59", "fgm_60p",
               "fgmiss", "xpm", "xpmiss")


def tgt_group(pos: str) -> str:
    return {"FB": "RB", "RB": "RB", "WR": "WR", "TE": "TE"}.get(pos, "OTH")


def car_group(pos: str) -> str:
    return {"QB": "QB", "RB": "RB", "FB": "RB"}.get(pos, "OTH")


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
                 scoring: dict[str, float] | None = None):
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
                           ("int", "passing_interceptions"), ("pass_2pt", "passing_2pt_conversions"),
                           ("rush_2pt", "rushing_2pt_conversions"), ("rec_2pt", "receiving_2pt_conversions")):
                _sum(st, k, r[col], wt)
            fum = r["sack_fumbles_lost"] + r["rushing_fumbles_lost"] + r["receiving_fumbles_lost"]
            _sum(st, "fum", fum, wt)
            touches = r["targets"] + r["carries"] + r["attempts"]
            _sum(st, "touches", touches, wt)
            _sum(st, "tgt_den", tw["tgt"], wt)
            _sum(st, "car_den", tw["car"], wt)
            _sum(st, "att_den", tw["att"], wt)
            if pos == "K":
                _sum(st, "k_pts", model.kicker_points[id(r)], wt)
            # Position averages
            ps = pos_sums[pos]
            for k, v in (("tgt", r["targets"]), ("rec", r["receptions"]), ("rec_yd", r["receiving_yards"]),
                         ("rec_td", r["receiving_tds"]), ("car", r["carries"]), ("rush_yd", r["rushing_yards"]),
                         ("rush_td", r["rushing_tds"]), ("att", r["attempts"]), ("cmp", r["completions"]),
                         ("pass_yd", r["passing_yards"]), ("pass_td", r["passing_tds"]),
                         ("int", r["passing_interceptions"]), ("fum", fum), ("touches", touches), ("n", 1.0),
                         ("k_pts", model.kicker_points.get(id(r), 0.0))):
                _sum(ps, k, v, wt)
            # Defense allowed (by the opponent)
            d = allowed[r["opponent_team"]]
            g = tgt_group(pos)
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
                "def_st_td": r["special_teams_tds"],
            }
            _sum(ts, "dst_n", 1.0, wt)
            _sum(league, "dst_n", 1.0, wt)
            for k, v in stats.items():
                _sum(ts, "dst_" + k, v, wt)
                _sum(league, "dst_" + k, v, wt)

        self.pos_sums, self.team, self.allowed, self.league = pos_sums, team, allowed, league
        self.avg_pts = league.get("pf", 0.0) / league["games"] if league.get("games") else 22.0
        self.scoring = sc
        self._rosters: dict[int, dict[str, list[str]]] = {}
        self._usage: dict[str, dict[str, float]] = {}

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

    def defense_factor(self, defense: str, kind: str, group: str = "") -> float:
        """Yards the defense allows per opportunity, relative to average (1.0 = average), shrunk."""
        d, lg = self.allowed.get(defense, {}), self.league
        if kind == "rec":
            opp, yds, k = "tgt_" + group, "rec_yd_" + group, DEF_SHRINK["tgt"]
        elif kind == "rush":
            opp, yds, k = "car", "rush_yd", DEF_SHRINK["car"]
        else:
            opp, yds, k = "att", "pass_yd", DEF_SHRINK["att"]
        if not lg.get(opp):
            return 1.0
        avg = lg[yds] / lg[opp]
        if avg <= 0:
            return 1.0
        return ((d.get(yds, 0.0) + k * avg) / (d.get(opp, 0.0) + k)) / avg

    def rate(self, p: PlayerHistory, num: str, den: str, shrink: str, group_pos: str | None = None) -> float:
        """Per-opportunity rate, shrunk toward the position average."""
        ps = self.pos_sums.get(group_pos or p.pos, {})
        prior = ps.get(num, 0.0) / ps[den] if ps.get(den) else 0.0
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
    ) -> dict[str, float]:
        """Expected fantasy points for `team`'s players (by gsis id) and its defense ("DST:<team>").

        With `presence`, each available player is weighted by how often he plays when healthy
        (not everyone on the roster suits up). Turn it off when `available` already says
        exactly who plays, as in backtests."""
        implied = implied if implied is not None else self.implied(team, opp, home)
        implied_opp = implied_opp if implied_opp is not None else self.implied(opp, team, not home)
        available = available or (lambda pid: None)
        sc = self.scoring

        active = []
        for pid in self.roster(team, team_of):
            a = available(pid)
            p = self.players[pid]
            if a is False:
                continue
            if a is None and self.t - p.last_t > RECENT_WEEKS:
                continue
            active.append(pid)

        # One starting QB: the given one, else whoever threw the most recently.
        qbs = [pid for pid in active if self.players[pid].pos == "QB"]
        if starting_qb not in qbs:
            starting_qb = max(qbs, key=lambda q: (self.players[q].last_t, self.players[q].get("att")), default=None)
        active = [pid for pid in active if self.players[pid].pos != "QB" or pid == starting_qb]
        kickers = [pid for pid in active if self.players[pid].pos == "K"]
        kicker = max(kickers, key=lambda k: (self.players[k].last_t, self.players[k].get("n")), default=None)
        skill = [pid for pid in active if self.players[pid].pos not in ("K",)]

        weight = {pid: self.presence(pid) for pid in skill} if presence else None
        tgt_share = self._shares(team, skill, "tgt", tgt_group, weight)
        car_share = self._shares(team, skill, "car", car_group, weight)
        team_tgt, team_car, team_att = (self.team_rate(team, k) for k in ("tgt", "car", "att"))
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
                e["rec"] = tgt * self.rate(p, "rec", "tgt", "catch", pos)
                e["rec_yd"] = tgt * self.rate(p, "rec_yd", "tgt", "ypt", pos) * self.defense_factor(opp, "rec", tgt_group(pos))
                e["rec_td"] = tgt * self.rate(p, "rec_td", "tgt", "tdpt", pos) * td_scale
            if car:
                e["rush_att"] = car
                e["rush_yd"] = car * self.rate(p, "rush_yd", "car", "ypc", pos) * self.defense_factor(opp, "rush")
                e["rush_td"] = car * self.rate(p, "rush_td", "car", "tdpc", pos) * td_scale
            if pid == starting_qb:
                att = team_att
                e["pass_att"] = att
                e["pass_cmp"] = att * self.rate(p, "cmp", "att", "cmppa", "QB")
                e["pass_inc"] = att - e["pass_cmp"]
                e["pass_yd"] = att * self.rate(p, "pass_yd", "att", "ypa", "QB") * self.defense_factor(opp, "pass")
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
            out[kicker] = base * td_scale ** 0.6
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
        for k in ("sack", "int", "fum_rec", "def_td", "safe", "blk_kick", "def_st_td"):
            avg = lg.get("dst_" + k, 0.0) / lg["dst_n"] if lg.get("dst_n") else 0.0
            exp[k] = (ts.get("dst_" + k, 0.0) + DST_SHRINK_GAMES * avg) / (n + DST_SHRINK_GAMES)
        # Opponent tendencies: sacks taken, interceptions thrown (relative to average, shrunk).
        for k, off in (("sack", "sacks_taken"), ("int", "ints_thrown")):
            avg = lg.get("team_" + off, 0.0) / lg["team_n"] if lg.get("team_n") else 0.0
            if avg > 0:
                opp_rate = (os_.get(off, 0.0) + DST_SHRINK_GAMES * avg) / (os_.get("n", 0.0) + DST_SHRINK_GAMES)
                exp[k] *= opp_rate / avg
        pts = sum(sc.get(k, 0.0) * v for k, v in exp.items())
        return pts + expected_tier_points(opp_implied, sc)


# --- Week-level helpers ---

def week_games(games: Iterable[dict], season: int, week: int) -> list[dict]:
    return [g for g in games if g["season"] == season and g["week"] == week and g.get("game_type", "REG") == "REG"]


def project_week(
    state: ModelState,
    games: Iterable[dict],
    available: Callable[[str], bool | None] | None = None,
    team_of: dict[str, str] | None = None,
    starters: dict[str, str] | None = None,
    presence: bool = True,
) -> dict[str, float]:
    """Expected fantasy points for every player and defense playing in the given games."""
    out: dict[str, float] = {}
    for g in games:
        for home in (True, False):
            team, opp = (g["home_team"], g["away_team"]) if home else (g["away_team"], g["home_team"])
            imp = implied_from_line(g.get("spread_line"), g.get("total_line"), home)
            imp_opp = implied_from_line(g.get("spread_line"), g.get("total_line"), not home)
            out.update(state.project_game(
                team, opp, home, imp, imp_opp, available, team_of, (starters or {}).get(team), presence,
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

    def summary(self) -> str:
        lines = [
            f"{self.n} player-games",
            f"  mean abs error   model {self.model_mae:.2f}   baseline {self.baseline_mae:.2f}  "
            f"({(1 - self.model_mae / self.baseline_mae) * 100:+.1f}% better)",
            f"  correlation      model {self.model_corr:.3f}  baseline {self.baseline_corr:.3f}",
        ]
        for pos, (n, m, b) in sorted(self.by_position.items()):
            lines.append(f"  {pos:<4} n={n:<5} model {m:.2f}  baseline {b:.2f}  ({(1 - m / b) * 100:+.1f}%)")
        return "\n".join(lines)


def _corr(xs: list[float], ys: list[float]) -> float:
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    sxx = sum((x - mx) ** 2 for x in xs)
    syy = sum((y - my) ** 2 for y in ys)
    return sxy / math.sqrt(sxx * syy) if sxx and syy else 0.0


def backtest(
    model: NflModel, weeks: Iterable[tuple[int, int]], min_points: float = 5.0,
) -> BacktestResult:
    """Project past weeks with only earlier data; compare to what happened.

    Both the model and the baseline (each player's recency-weighted average,
    with last season as a prior: the simple projection) are told who played
    that week, as if injury news were known before kickoff. The model is also
    told the starting QB. Scored on players either method projects at
    `min_points` or more.
    """
    sc = model.scoring
    pairs: list[tuple[str, float, float, float]] = []  # (position, actual, model, baseline)
    history: dict[str, list[tuple[int, int, float]]] = defaultdict(list)  # pid -> (season, week, pts)
    for r in model.rows:
        history[r["player_id"]].append((r["season"], r["week"], model.game_points(r)))
    allowed = {}
    for g in model.games:
        if g["home_score"] is not None:
            allowed[(g["season"], g["week"], g["home_team"])] = g["away_score"]
            allowed[(g["season"], g["week"], g["away_team"])] = g["home_score"]
    dst_history: dict[str, list[tuple[int, int, float]]] = defaultdict(list)
    for r in model.team_rows:
        pa = allowed.get((r["season"], r["week"], r["team"]))
        dst_history[r["team"]].append((r["season"], r["week"], defense_game_points(r, pa, sc)))

    def baseline(hist: list[tuple[int, int, float]], season: int, week: int) -> float | None:
        this = [(w, p) for s, w, p in hist if s == season and w < week]
        last = [p for s, w, p in hist if s == season - 1]
        return weighted_projection(this, week, sum(last) / len(last) if last else None)

    for season, week in weeks:
        played = [r for r in model.rows if r["season"] == season and r["week"] == week]
        if not played:
            continue
        state = model.as_of(season, week)
        games = week_games(model.games, season, week)
        active = {r["player_id"] for r in played}
        team_of = {r["player_id"]: r["team"] for r in played}
        starters = {}
        for g in games:
            for side in ("home", "away"):
                if g.get(f"{side}_qb_id"):
                    starters[g[f"{side}_team"]] = g[f"{side}_qb_id"]
        proj = project_week(state, games, lambda pid: pid in active, team_of, starters, presence=False)
        for r in played:
            pos = r["position"]
            if pos not in ("QB", "RB", "WR", "TE", "K"):
                continue
            m = proj.get(r["player_id"])
            b = baseline(history[r["player_id"]], season, week)
            if m is None or b is None or max(m, b) < min_points:
                continue
            pairs.append((pos, model.game_points(r), m, b))
        for g in games:
            for tm in (g["home_team"], g["away_team"]):
                actual = next((p for s, w, p in dst_history[tm] if s == season and w == week), None)
                m, b = proj.get("DST:" + tm), baseline(dst_history[tm], season, week)
                if actual is not None and m is not None and b is not None:
                    pairs.append(("DST", actual, m, b))

    by_pos: dict[str, list[tuple[float, float, float]]] = defaultdict(list)
    for pos, a, m, b in pairs:
        by_pos[pos].append((a, m, b))
    actual = [a for _, a, _, _ in pairs]
    return BacktestResult(
        n=len(pairs),
        model_mae=sum(abs(a - m) for _, a, m, _ in pairs) / len(pairs),
        baseline_mae=sum(abs(a - b) for _, a, _, b in pairs) / len(pairs),
        model_corr=_corr(actual, [m for _, _, m, _ in pairs]),
        baseline_corr=_corr(actual, [b for _, _, _, b in pairs]),
        by_position={
            pos: (len(v), sum(abs(a - m) for a, m, _ in v) / len(v), sum(abs(a - b) for a, _, b in v) / len(v))
            for pos, v in by_pos.items()
        },
    )

