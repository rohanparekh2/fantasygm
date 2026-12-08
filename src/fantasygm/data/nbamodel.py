"""NBA per-game projections: minutes x per-minute rates, with shooting split into attempts and makes.

    stat(player, game) = minutes(player) x rate(player, stat)

- **Minutes:** a recency-weighted average over the games he played (half-life of a few games,
  since roles change fast), carrying part of last season into the new one. A game he left early
  and then missed the following games for is treated as an injury, not a role change, and dropped.
- **Per-minute rates:** recency-weighted per stat, each shrunk toward his position group's rate
  by its own number of minutes. Rebounds and blocks stabilize quickly, steals and turnovers slowly.
- **Shooting:** attempts per minute like any rate; make percentage separately, recent makes shrunk
  toward his career percentage, which is shrunk toward his position's. Points follow from makes
  (2 x FGM + 3PM + FTM), so they move consistently with the shooting categories.

Everything updates one game at a time, so the backtest replays seasons in order and projects each
game with only what was known before it. Teammate injuries, opponents, pace and rest come in M4.
"""

from __future__ import annotations

import math
from collections import defaultdict, deque
from bisect import bisect_left
from dataclasses import dataclass, field
from datetime import date
from typing import Iterable

import numpy as np

from fantasygm.data.nbalogs import GameRow

# Per-minute rates, and the shooting percentages built from them.
RATES = ("FGA", "FG3A", "FTA", "OREB", "DREB", "AST", "STL", "BLK", "TOV")
PCTS = (("FGM", "FGA"), ("FG3M", "FG3A"), ("FTM", "FTA"))

MIN_HALF_LIFE = 2.0  # games: roles change fast...
MIN_LONG_HALF_LIFE = 20.0  # ...but a few games are noisy, so a slower average is mixed in
MIN_LONG_WEIGHT = 0.5
RATE_HALF_LIFE = 30.0
PCT_HALF_LIFE = 80.0
CARRY_MIN = 0.35  # share of last season's minutes evidence kept into a new season
CARRY_RATE = 0.7
EARLY_EXIT = 0.5  # under this share of his usual minutes, then missing 2+ games: an injury exit
# Shrinkage toward the position group, in minutes (rates) or attempts (percentages).
RATE_PRIOR = {"FGA": 40, "FG3A": 20, "FTA": 120, "OREB": 20, "DREB": 20, "AST": 60, "STL": 250, "BLK": 40,
              "TOV": 60}
CAREER_PRIOR = {"FGM": 100, "FG3M": 150, "FTM": 60}  # career % toward position %
RECENT_PRIOR = {"FGM": 250, "FG3M": 400, "FTM": 500}  # recent % toward career %
POSITION_DECAY = 0.9999  # per game row, for the league-wide position rates

# Points leagues: ESPN's default basketball points.
DEFAULT_POINTS = {"PTS": 1, "3PM": 1, "FGA": -1, "FGM": 2, "FTA": -1, "FTM": 1, "REB": 1, "AST": 2, "STL": 4,
                  "BLK": 4, "TO": -2}


def _decay(half_life: float) -> float:
    return 0.5 ** (1.0 / half_life)


def to_statline(s: dict[str, float]) -> dict[str, float]:
    """Box-score names -> the app's category names."""
    return {
        "MIN": s["MIN"], "FGM": s["FGM"], "FGA": s["FGA"], "FTM": s["FTM"], "FTA": s["FTA"], "3PM": s["FG3M"],
        "3PA": s["FG3A"], "PTS": s["PTS"], "REB": s["REB"], "OREB": s["OREB"], "DREB": s["DREB"], "AST": s["AST"],
        "STL": s["STL"], "BLK": s["BLK"], "TO": s["TOV"],
    }


@dataclass
class PlayerState:
    season: int = 0
    team: str = ""
    last_day: date | None = None
    m_num: float = 0.0
    m_den: float = 0.0
    l_num: float = 0.0
    l_den: float = 0.0
    r_stat: np.ndarray = field(default_factory=lambda: np.zeros(len(RATES)))
    r_min: float = 0.0
    p_make: np.ndarray = field(default_factory=lambda: np.zeros(len(PCTS)))
    p_att: np.ndarray = field(default_factory=lambda: np.zeros(len(PCTS)))
    c_make: np.ndarray = field(default_factory=lambda: np.zeros(len(PCTS)))
    c_att: np.ndarray = field(default_factory=lambda: np.zeros(len(PCTS)))
    last_min: float = 0.0
    suspect: bool = False  # his last game looked like an injury exit


class NbaModel:
    """Feed it games in date order with update(); project() uses only what it has seen."""

    def __init__(self, positions: dict[int, str] | None = None, team_days: dict[str, list[date]] | None = None):
        self.positions = positions or {}
        self.team_days = team_days or {}  # team -> sorted game dates (the schedule is known ahead)
        self.players: dict[int, PlayerState] = {}
        self.pos_stat: dict[str, np.ndarray] = defaultdict(lambda: np.zeros(len(RATES)))
        self.pos_min: dict[str, float] = defaultdict(float)
        self.pos_make: dict[str, np.ndarray] = defaultdict(lambda: np.zeros(len(PCTS)))
        self.pos_att: dict[str, np.ndarray] = defaultdict(lambda: np.zeros(len(PCTS)))
        self._dm, self._dr, self._dp = _decay(MIN_HALF_LIFE), _decay(RATE_HALF_LIFE), _decay(PCT_HALF_LIFE)
        self._dl = _decay(MIN_LONG_HALF_LIFE)

    def group(self, pid: int) -> str:
        return self.positions.get(pid, "*")

    def _missed(self, team: str, after: date, before: date) -> int:
        days = self.team_days.get(team, [])
        return bisect_left(days, before) - bisect_left(days, after) - 1 if days else 0

    def update(self, row: GameRow) -> None:
        s = row.stats
        if s["MIN"] <= 0:
            return
        p = self.players.setdefault(row.player_id, PlayerState())
        if p.season and row.season != p.season:  # a new season: last season's evidence counts for less
            p.m_num *= CARRY_MIN
            p.m_den *= CARRY_MIN
            p.l_num *= CARRY_MIN
            p.l_den *= CARRY_MIN
            p.r_stat *= CARRY_RATE
            p.r_min *= CARRY_RATE
            p.suspect = False
        elif p.suspect and p.last_day and self._missed(p.team, p.last_day, row.day) >= 2:
            p.m_num -= p.last_min  # he left hurt: that game says nothing about his role
            p.m_den -= 1.0
            p.l_num -= p.last_min
            p.l_den -= 1.0
        usual = self.minutes(p)
        p.m_num = p.m_num * self._dm + s["MIN"]
        p.m_den = p.m_den * self._dm + 1.0
        p.l_num = p.l_num * self._dl + s["MIN"]
        p.l_den = p.l_den * self._dl + 1.0
        stats = np.array([s[k] for k in RATES])
        p.r_stat = p.r_stat * self._dr + stats
        p.r_min = p.r_min * self._dr + s["MIN"]
        makes = np.array([s[m] for m, _ in PCTS])
        atts = np.array([s[a] for _, a in PCTS])
        p.p_make = p.p_make * self._dp + makes
        p.p_att = p.p_att * self._dp + atts
        p.c_make += makes
        p.c_att += atts
        p.suspect = usual is not None and s["MIN"] < EARLY_EXIT * usual
        p.last_min, p.last_day, p.team, p.season = s["MIN"], row.day, row.team, row.season
        g = self.group(row.player_id)
        for key in (g, "*") if g != "*" else ("*",):
            self.pos_stat[key] = self.pos_stat[key] * POSITION_DECAY + stats
            self.pos_min[key] = self.pos_min[key] * POSITION_DECAY + s["MIN"]
            self.pos_make[key] = self.pos_make[key] * POSITION_DECAY + makes
            self.pos_att[key] = self.pos_att[key] * POSITION_DECAY + atts

    @staticmethod
    def minutes(p: PlayerState) -> float | None:
        """His usual minutes when he plays."""
        if p.m_den <= 1e-9:
            return None
        short = p.m_num / p.m_den
        long = p.l_num / p.l_den if p.l_den > 1e-9 else short
        return (1 - MIN_LONG_WEIGHT) * short + MIN_LONG_WEIGHT * long

    def base(self, pid: int) -> tuple[float, np.ndarray, np.ndarray] | None:
        """(usual minutes, per-minute rates in RATES order, make percentages in PCTS order)."""
        p = self.players.get(pid)
        if p is None or self.minutes(p) is None:
            return None
        g = self.group(pid) if self.pos_min.get(self.group(pid), 0) > 0 else "*"
        pos_rate = self.pos_stat[g] / max(self.pos_min[g], 1e-9)
        k = np.array([RATE_PRIOR[s] for s in RATES], dtype=float)
        rate = (p.r_stat + k * pos_rate) / (p.r_min + k)
        pos_pct = self.pos_make[g] / np.maximum(self.pos_att[g], 1e-9)
        kc = np.array([CAREER_PRIOR[m] for m, _ in PCTS], dtype=float)
        kp = np.array([RECENT_PRIOR[m] for m, _ in PCTS], dtype=float)
        career = (p.c_make + kc * pos_pct) / (p.c_att + kc)
        pct = (p.p_make + kp * career) / (p.p_att + kp)
        return self.minutes(p), rate, pct

    def project(self, pid: int, minutes: float | None = None) -> dict[str, float] | None:
        """Expected box score (app category names, plus MIN) if he plays his usual minutes, or `minutes`."""
        b = self.base(pid)
        if b is None:
            return None
        usual, rate, pct = b
        return box_score(usual if minutes is None else minutes, rate, pct)


def box_score(minutes: float, rate: np.ndarray, pct: np.ndarray) -> dict[str, float]:
    """Expected box score from minutes, per-minute rates (RATES order) and make percentages."""
    r = dict(zip(RATES, rate * minutes))
    fgm, fg3m, ftm = r["FGA"] * pct[0], r["FG3A"] * pct[1], r["FTA"] * pct[2]
    fg3m = min(fg3m, fgm)
    return {
        "MIN": minutes, "FGM": fgm, "FGA": r["FGA"], "FTM": ftm, "FTA": r["FTA"], "3PM": fg3m, "3PA": r["FG3A"],
        "PTS": 2 * fgm + fg3m + ftm, "REB": r["OREB"] + r["DREB"], "OREB": r["OREB"], "DREB": r["DREB"],
        "AST": r["AST"], "STL": r["STL"], "BLK": r["BLK"], "TO": r["TOV"],
    }


# --- The current production projection, replayed point-in-time (the baseline to beat) ---

class BlendBaseline:
    """fantasygm.data.nba.blend_projection from the same game logs: this season's per-game average
    shrunk toward last season's, blended with the last 15 games."""

    def __init__(self):
        self.sums: dict[tuple[int, int], dict[str, float]] = defaultdict(lambda: defaultdict(float))
        self.games: dict[tuple[int, int], int] = defaultdict(int)
        self.recent: dict[int, deque] = defaultdict(lambda: deque(maxlen=15))

    def update(self, row: GameRow) -> None:
        if row.stats["MIN"] <= 0:
            return
        line = to_statline(row.stats)
        key = (row.player_id, row.season)
        for k, v in line.items():
            self.sums[key][k] += v
        self.games[key] += 1
        if self.recent[row.player_id] and self.recent[row.player_id][-1][0] != row.season:
            self.recent[row.player_id].clear()  # last 15 games of this season, as nba_api reports it
        self.recent[row.player_id].append((row.season, line))

    def _avg(self, pid: int, season: int) -> tuple[dict[str, float] | None, int]:
        n = self.games.get((pid, season), 0)
        return ({k: v / n for k, v in self.sums[(pid, season)].items()} if n else None), n

    def season_average(self, pid: int, season: int) -> dict[str, float] | None:
        cur, _ = self._avg(pid, season)
        return cur or self._avg(pid, season - 1)[0]

    def project(self, pid: int, season: int) -> dict[str, float] | None:
        from fantasygm.data.nba import blend_projection

        cur, n = self._avg(pid, season)
        prior, _ = self._avg(pid, season - 1)
        recent = [line for s, line in self.recent.get(pid, ()) if s == season]
        rec = {k: sum(r[k] for r in recent) / len(recent) for k in recent[0]} if recent else None
        return blend_projection(cur, n, prior, rec, len(recent))


# --- Backtest ---

NINE_CAT = ("FG%", "FT%", "3PM", "PTS", "REB", "AST", "STL", "BLK", "TO")
LEAGUE_FG, LEAGUE_FT = 0.47, 0.78  # FG% and FT% are scored by impact: makes above league-average shooting


def category_values(line: dict[str, float]) -> dict[str, float]:
    out = {c: line[c] for c in ("3PM", "PTS", "REB", "AST", "STL", "BLK", "TO", "MIN")}
    out["FG%"] = line["FGM"] - LEAGUE_FG * line["FGA"]
    out["FT%"] = line["FTM"] - LEAGUE_FT * line["FTA"]
    out["FPTS"] = sum(DEFAULT_POINTS[k] * line[k] for k in DEFAULT_POINTS)
    return out


@dataclass
class NbaBacktest:
    n_games: int
    n_weeks: int
    game_mae: dict[str, dict[str, float]]  # method -> category -> MAE per game
    week_mae: dict[str, dict[str, float]]  # method -> category -> MAE of weekly totals
    game_sd: dict[str, float]  # spread of the actual per-game values (to weight categories)
    week_sd: dict[str, float]
    bias: dict[str, dict[str, float]]  # method -> category -> mean (projection - actual) per game
    game_rmse: dict[str, dict[str, float]] = field(default_factory=dict)
    week_rmse: dict[str, dict[str, float]] = field(default_factory=dict)

    def score(self, method: str, weekly: bool = False, rmse: bool = False) -> float:
        """Nine-category error: each category's MAE (or RMSE) over its spread, averaged."""
        if rmse:
            err, sd = (self.week_rmse, self.week_sd) if weekly else (self.game_rmse, self.game_sd)
        else:
            err, sd = (self.week_mae, self.week_sd) if weekly else (self.game_mae, self.game_sd)
        return sum(err[method][c] / sd[c] for c in NINE_CAT) / len(NINE_CAT)

    def summary(self) -> str:
        methods = list(self.game_mae)
        cols = [*NINE_CAT, "FPTS", "MIN"]
        out = []
        for label, mae, n, weekly in (("per game", self.game_mae, self.n_games, False),
                                      ("per week", self.week_mae, self.n_weeks, True)):
            out.append(f"{label} ({n} player-{'games' if not weekly else 'weeks'}), mean abs error:")
            out.append("  " + f"{'':<14}" + "".join(f"{c:>7}" for c in cols) + f"{'9-cat':>8}")
            for m in methods:
                out.append("  " + f"{m:<14}" + "".join(f"{mae[m][c]:7.2f}" for c in cols)
                           + f"{self.score(m, weekly):8.3f}")
            base = "blend" if "blend" in methods else methods[-1]
            rm = self.week_rmse if weekly else self.game_rmse
            out.append(f"  model vs {base}: 9-cat MAE {(1 - self.score('model', weekly) / self.score(base, weekly)) * 100:+.1f}%, "
                       f"9-cat RMSE {(1 - self.score('model', weekly, True) / self.score(base, weekly, True)) * 100:+.1f}%, "
                       f"points-league MAE {(1 - mae['model']['FPTS'] / mae[base]['FPTS']) * 100:+.1f}%, "
                       f"RMSE {(1 - rm['model']['FPTS'] / rm[base]['FPTS']) * 100:+.1f}% (positive = model better)")
        out.append("bias per game (projection - actual): " + ", ".join(
            f"{c} {self.bias['model'][c]:+.2f}" for c in ("PTS", "REB", "AST", "3PM", "MIN")))
        return "\n".join(out)


def backtest(rows: Iterable[GameRow], test_seasons: Iterable[int], positions: dict[int, str] | None = None,
             first_day: tuple[int, int] = (11, 1)) -> NbaBacktest:
    """Replay every game in order; project each test-season game (from `first_day`, month and day,
    of the season's first calendar year) with only earlier games, for the model and two baselines:
    the current blend and the season average. Projections are for games he played (minutes known
    to be > 0); weekly totals multiply the projection from his first game of the week by his games."""
    rows = list(rows)
    tests = set(test_seasons)
    team_days: dict[str, set[date]] = defaultdict(set)
    for r in rows:
        team_days[r.team].add(r.day)
    model = NbaModel(positions, {t: sorted(d) for t, d in team_days.items()})
    blend = BlendBaseline()
    methods = ("model", "blend", "season avg")
    errors: dict[str, dict[str, list[float]]] = {m: defaultdict(list) for m in methods}
    bias: dict[str, dict[str, float]] = {m: defaultdict(float) for m in methods}
    actual_vals: dict[str, list[float]] = defaultdict(list)
    weeks: dict[tuple[int, tuple[int, int]], dict] = {}

    i = 0
    while i < len(rows):
        day = rows[i].day
        j = i
        while j < len(rows) and rows[j].day == day:
            j += 1
        todays = rows[i:j]
        for r in todays:
            if r.season not in tests or r.stats["MIN"] <= 0 or day < date(r.season, *first_day):
                continue
            projs = {"model": model.project(r.player_id), "blend": blend.project(r.player_id, r.season),
                     "season avg": blend.season_average(r.player_id, r.season)}
            if any(v is None for v in projs.values()):
                continue
            actual = to_statline(r.stats)
            act = category_values(actual)
            for c, v in act.items():
                actual_vals[c].append(v)
            for m, proj in projs.items():
                pv = category_values(proj)
                for c, v in act.items():
                    errors[m][c].append(abs(pv[c] - v))
                    bias[m][c] += pv[c] - v
            wk = (r.player_id, day.isocalendar()[:2])
            w = weeks.setdefault(wk, {"proj": projs, "actual": defaultdict(float), "games": 0})
            for k, v in actual.items():
                w["actual"][k] += v
            w["games"] += 1
        for r in todays:
            model.update(r)
            blend.update(r)
        i = j

    n = len(actual_vals["PTS"])
    week_err: dict[str, dict[str, list[float]]] = {m: defaultdict(list) for m in methods}
    week_actual: dict[str, list[float]] = defaultdict(list)
    for w in weeks.values():
        act = category_values(w["actual"])
        for c, v in act.items():
            week_actual[c].append(v)
        for m in methods:
            pv = category_values({k: v * w["games"] for k, v in w["proj"][m].items()})
            for c, v in act.items():
                week_err[m][c].append(abs(pv[c] - v))

    def sd(xs: list[float]) -> float:
        mu = sum(xs) / len(xs)
        return math.sqrt(sum((x - mu) ** 2 for x in xs) / len(xs)) or 1.0

    return NbaBacktest(
        n_games=n, n_weeks=len(weeks),
        game_mae={m: {c: sum(v) / len(v) for c, v in e.items()} for m, e in errors.items()},
        week_mae={m: {c: sum(v) / len(v) for c, v in e.items()} for m, e in week_err.items()},
        game_rmse={m: {c: math.sqrt(sum(x * x for x in v) / len(v)) for c, v in e.items()} for m, e in errors.items()},
        week_rmse={m: {c: math.sqrt(sum(x * x for x in v) / len(v)) for c, v in e.items()} for m, e in week_err.items()},
        game_sd={c: sd(v) for c, v in actual_vals.items()},
        week_sd={c: sd(v) for c, v in week_actual.items()},
        bias={m: {c: v / n for c, v in b.items()} for m, b in bias.items()},
    )
