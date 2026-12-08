"""Does following the streaming advice win more? A backtest on past weeks (M7).

Each week of a test season, ten fantasy teams are drafted from players by what was known at the
week's start, and the next best players are the free agents. Every team then faces its opponent
four ways: with no moves, with the planner's best single move, with its whole plan (up to three
moves), and with a rule of thumb. Each version is scored by what its players actually did that
week, with the same lineup rules, against an opponent who stands pat. The planner's own
prediction of each move's gain is compared with what the move actually gained.

- **Basketball:** each player's projection is frozen at the week's start (his line before his
  team's first game that week), and the free agents are the next 50 by season value. The pickup
  plays from the day the plan says; the dropped player plays until then. Lineups are ten UTIL
  spots a day, filled by season value, so a pickup only counts on days there's room; a starter who
  sits that day scores zero. Rule of thumb: add the free agent with the most games this week (ties
  by value) for your least valuable player, on Monday.
- **Football:** projections are the realistic NFL backtest's (made before kickoff from that week's
  injury report). Rosters hold 16 (2 QB, 5 RB, 5 WR, 2 TE, K, DST), drafted by season-to-date
  average projection, so byes and injuries leave holes to stream into. The lineup is the best by
  projection; a starter who sits scores zero. Rule of thumb: the swap that most raises the
  projected lineup's points. Only this week is planned (no lookahead), since later weeks'
  projections were made with later information.
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Iterable

import numpy as np

from fantasygm.data.static import StaticFootballProjections
from fantasygm.engine.streaming import STREAM_SPOTS, _with_move, stream_plan
from fantasygm.models import (
    League, LeagueRules, Matchup, Platform, Player, ScoringSettings, ScoringType, Sport, Team,
)
from fantasygm.sports.basketball import NINE_CAT, BasketballModule
from fantasygm.sports.football import FootballModule
from fantasygm.sports.nbasim import play_chances
from fantasygm.sports.scoring import category_value

N_TEAMS = 10
NBA_ROSTER = 13
NBA_FREE_AGENTS = 50
NBA_SLOTS = {"UTIL": 10, "BN": 3}
NFL_ROSTER = {"QB": 2, "RB": 5, "WR": 5, "TE": 2, "K": 1, "DST": 1}
NFL_FREE_AGENTS = {"QB": 6, "RB": 12, "WR": 12, "TE": 6, "K": 8, "DST": 8}
NFL_SLOTS = {"QB": 1, "RB": 2, "WR": 2, "TE": 1, "FLEX": 1, "K": 1, "DST": 1, "BN": 7}
METHODS = ("best move", "whole plan", "rule of thumb")


@dataclass
class Outcome:
    """One team-week: its result with each method, and the planner's predicted gains."""

    base: float  # categories won (basketball) or 1/0.5/0 for the week (football)
    base_win: float
    after: dict[str, float] = field(default_factory=dict)
    after_win: dict[str, float] = field(default_factory=dict)
    predicted: dict[str, float] = field(default_factory=dict)
    moves: dict[str, int] = field(default_factory=dict)
    points: float = 0.0  # football: points the lineup actually scored
    after_points: dict[str, float] = field(default_factory=dict)


@dataclass
class StreamBacktest:
    sport: str
    outcomes: list[Outcome]

    def summary(self) -> str:
        n = len(self.outcomes)
        cats = self.sport == "basketball"
        unit = "categories won" if cats else "chance to win"
        lines = [f"{n} team-weeks. Gain over standing pat, scored by what actually happened "
                 f"(± one standard error):",
                 f"  {'':<16}{'moved':>7}{'actual gain':>22}{'predicted':>11}{'week won':>16}"]
        for m in METHODS:
            moved = [o for o in self.outcomes if o.moves.get(m)]
            gains = np.array([o.after[m] - o.base for o in self.outcomes])
            wins = np.array([o.after_win[m] - o.base_win for o in self.outcomes])
            se = gains.std(ddof=1) / math.sqrt(n) if n > 1 else 0.0
            pred = [o.predicted[m] for o in self.outcomes if m in o.predicted]
            scale = 1 if cats else 100
            gain = f"{gains.mean() * scale:+.3f} ± {se * scale:.3f}" if cats else f"{gains.mean() * 100:+.1f} ± {se * 100:.1f} pts"
            p = (f"{np.mean(pred) * scale:+.3f}" if cats else f"{np.mean(pred) * 100:+.1f} pts") if pred else "—"
            lines.append(f"  {m:<16}{len(moved) / n:7.0%}{gain:>22}{p:>11}{wins.mean() * 100:+13.1f} pts")
        lines.append(f"  (actual gain in {unit}; 'week won' is the change in how often the team won the "
                     "matchup)")
        if not cats:
            parts = []
            for m in METHODS:
                g = np.array([o.after_points[m] - o.points for o in self.outcomes])
                parts.append(f"{m} {g.mean():+.2f} ± {g.std(ddof=1) / math.sqrt(n):.2f}")
            lines.append("  points actually gained per week: " + "; ".join(parts))
        others = [m for m in METHODS if m != "whole plan"]
        for m in others[1:]:
            d = np.array([o.after["whole plan"] - o.after[m] for o in self.outcomes])
            s = 1 if cats else 100
            lines.append(f"  whole plan vs {m}, same team-weeks: {d.mean() * s:+.3f} ± "
                         f"{d.std(ddof=1) / math.sqrt(n) * s:.3f}{'' if cats else ' pts'}")
        # Calibration of the predicted gain of the best move, by predicted size.
        rows = [(o.predicted["best move"], o.after["best move"] - o.base) for o in self.outcomes
                if o.moves.get("best move")]
        if rows:
            p, a = np.array(rows).T
            edges = np.quantile(p, [0, 1 / 3, 2 / 3, 1])
            parts = []
            for lo, hi in zip(edges[:-1], edges[1:]):
                mk = (p >= lo) & (p <= hi)
                if mk.sum():
                    s = 1 if cats else 100
                    parts.append(f"predicted {p[mk].mean() * s:+.2f} -> actual {a[mk].mean() * s:+.2f} (n={mk.sum()})")
            lines.append("  best move, by predicted gain: " + "; ".join(parts))
        return "\n".join(lines)


def _apply(team: Team, moves) -> Team:
    for o in moves:
        team = _with_move(team, o.add, o.drop, o.start)
    return team


# --- Basketball ---

@dataclass
class NbaWeek:
    line: dict[str, float]  # per-game projection frozen at the week's start
    games: list[tuple[date, dict[str, float], bool]]  # (day, actual box score, back-to-back)


def nba_weeks(games, ctx, season: int, pool_minutes: float = 15.0) -> dict[tuple, dict[int, NbaWeek]]:
    """ISO week -> player -> his week: projection as of the week's start and every game his team
    played (zeros for games he missed). Players count if they played their team's last two games
    before the week, at least `pool_minutes` each."""
    from fantasygm.data.nbacalib import ZERO, actual_line
    from fantasygm.data.nbacontext import project_game

    by_team = defaultdict(list)
    for tg in sorted(games, key=lambda g: g.day):
        if tg.season == season:
            by_team[tg.team].append(tg)
    out: dict[tuple, dict[int, NbaWeek]] = defaultdict(dict)
    for tgs in by_team.values():
        last: dict[int, dict] = {}
        recent: list[dict[int, float]] = []
        weeks = defaultdict(list)
        for tg in tgs:
            weeks[tg.day.isocalendar()[:2]].append(tg)
        for wk, wgames in sorted(weeks.items()):
            if wgames[0].day >= date(season, 11, 1) and len(recent) >= 2:
                healthy = {pid for pid, m in recent[-1].items()
                           if m >= pool_minutes and recent[-2].get(pid, 0.0) >= pool_minutes} & set(last)
                frozen = {pid: dict(last[pid]) for pid in healthy}
                for pid in healthy:
                    played = []
                    for tg in wgames:
                        p = next((x for x in tg.players if x.pid == pid), None)
                        played.append((tg.day, actual_line(p.raw) if p is not None and p.raw else dict(ZERO), tg.b2b))
                    out[wk][pid] = NbaWeek(frozen[pid], played)
            for tg in wgames:
                for p, line in zip(tg.players, project_game(tg, ctx)):
                    last[p.pid] = line
                recent.append({p.pid: (p.raw or {}).get("MIN", 0.0) for p in tg.players})
    return out


class NbaWeekProjections:
    """One week's projections, in the shape BasketballModule reads."""

    def __init__(self, week: dict[int, NbaWeek]):
        self.week = {f"nba:{pid}": w for pid, w in week.items()}

    def per_game(self, player: Player):
        w = self.week.get(player.id)
        return w.line if w else None

    def games_in_week(self, player: Player, week: int) -> int:
        w = self.week.get(player.id)
        return len(w.games) if w else 0

    def game_days(self, player: Player, week: int) -> set[date]:
        w = self.week.get(player.id)
        return {d for d, _, _ in w.games} if w else set()

    def game_line(self, player: Player, day: date):
        w = self.week.get(player.id)
        if not w:
            return None
        k = next((i for i, (d, _, _) in enumerate(w.games, 1) if d == day), None)
        if k is None:
            return None
        return {**w.line, **play_chances(k, w.games[k - 1][2])}


def _nba_league(week: dict[int, NbaWeek], monday: date, rng: np.random.Generator,
                category_type: ScoringType) -> tuple[League, BasketballModule]:
    proj = NbaWeekProjections(week)
    players = [Player(pid, pid, Sport.BASKETBALL, ("PG",), pid) for pid in proj.week]
    scoring = ScoringSettings(category_type, categories=NINE_CAT, lineup_slots=dict(NBA_SLOTS))
    league = League("bt-nba", "Backtest", Platform.FAKE, Sport.BASKETBALL, 0, [], scoring, [], {}, 1, 1, 2,
                    week_dates={1: (monday, monday + timedelta(days=6))}, free_agents=players)
    sport = BasketballModule(proj)
    ranked = sorted(players, key=lambda p: sport.player_value(p, league), reverse=True)
    drafted = ranked[:N_TEAMS * NBA_ROSTER]
    order = rng.permutation(len(drafted))
    league.teams = [Team(f"t{i}", f"Team {i}", [drafted[j] for j in order[i::N_TEAMS]]) for i in range(N_TEAMS)]
    league.free_agents = ranked[N_TEAMS * NBA_ROSTER:N_TEAMS * NBA_ROSTER + NBA_FREE_AGENTS]
    league.schedule = [Matchup(1, f"t{i}", f"t{i + 1}") for i in range(0, N_TEAMS, 2)]
    return league, sport


def _nba_actual(sport: BasketballModule, league: League, team: Team, week: dict[int, NbaWeek]) -> dict[str, float]:
    tot: dict[str, float] = defaultdict(float)
    for pid, (_, days) in sport.counted_games(team, 1, league).items():
        w = week[int(pid.split(":")[1])]
        for d, actual, _ in w.games:
            if d in (days or []):
                for k, v in actual.items():
                    tot[k] += v
    return tot


def _nba_score(a: dict, b: dict) -> tuple[float, float]:
    won = lost = 0.0
    for cat in NINE_CAT:
        d = float(category_value({k: np.float64(v) for k, v in a.items()}, cat)
                  - category_value({k: np.float64(v) for k, v in b.items()}, cat))
        d = d if cat.higher_is_better else -d
        won += 1.0 if d > 0 else 0.5 if d == 0 else 0.0
        lost += 1.0 if d < 0 else 0.5 if d == 0 else 0.0
    return won, 1.0 if won > lost else 0.5 if won == lost else 0.0


def backtest_nba(weeks: dict[tuple, dict[int, NbaWeek]], n_sims: int = 1000, seed: int = 0,
                 category_type: ScoringType = ScoringType.H2H_CATEGORIES, progress=None) -> StreamBacktest:
    rng = np.random.default_rng(seed)
    outcomes = []
    items = [(wk, w) for wk, w in sorted(weeks.items()) if len(w) >= N_TEAMS * NBA_ROSTER + NBA_FREE_AGENTS]
    for i, ((year, iso), week) in enumerate(items):
        monday = date.fromisocalendar(year, iso, 1)
        league, sport = _nba_league(week, monday, rng, category_type)
        for team in league.teams:
            opp = league.team(league.opponent(team.id, 1))
            theirs = _nba_actual(sport, league, opp, week)
            base, base_win = _nba_score(_nba_actual(sport, league, team, week), theirs)
            o = Outcome(base, base_win)
            plan = stream_plan(league, sport, team.id, n_sims=n_sims, seed=seed, today=monday)
            first = plan.plan[:1]
            versions = {"best move": first, "whole plan": plan.plan,
                        "rule of thumb": _nba_rule_of_thumb(league, sport, team)}
            for m, moves in versions.items():
                after = _apply(team, moves)
                o.after[m], o.after_win[m] = _nba_score(_nba_actual(sport, league, after, week), theirs)
                o.moves[m] = len(moves)
                if m != "rule of thumb":
                    o.predicted[m] = sum(x.expected_wins_change for x in moves)
            outcomes.append(o)
        if progress:
            progress(i + 1, len(items))
    return StreamBacktest("basketball", outcomes)


def _nba_rule_of_thumb(league: League, sport: BasketballModule, team: Team) -> list:
    from fantasygm.engine.streaming import StreamOption
    add = max(league.free_agents, key=lambda p: (len(sport.projections.game_days(p, 1)), sport.player_value(p, league)))
    drop = min(team.roster, key=lambda p: sport.player_value(p, league))
    return [StreamOption(add, drop, None, 0.0, 0.0, [])]


# --- Football ---

class _SeasonValue(FootballModule):
    """Football module whose player values are season-to-date averages (what drafts and streaming
    spots go by), not this week's projection."""

    def __init__(self, projections, values: dict[str, float]):
        super().__init__(projections)
        self.values = values

    def player_value(self, player: Player, league: League) -> float:
        return self.values.get(player.id, 0.0)


def _nfl_weeks(records: Iterable[tuple], opponents: dict, seasons: Iterable[int], first_week: int,
               leagues_per_week: int, rng: np.random.Generator):
    """Each test week's synthetic league(s): (league, sport, that week's records by player)."""
    by_week: dict[tuple, dict[str, tuple]] = defaultdict(dict)
    for r in records:
        by_week[(r[0], r[1])][r[3]] = r
    items = [k for k in sorted(by_week) if k[0] in set(seasons) and first_week <= k[1] <= 17]
    items = [k for k in items for _ in range(leagues_per_week)]
    for season, week in items:
        history: dict[str, list[float]] = defaultdict(list)
        info: dict[str, tuple] = {}
        for w in range(1, week):
            for pid, r in by_week.get((season, w), {}).items():
                history[pid].append(r[6])
                info[pid] = r
        now = by_week[(season, week)]
        values = {pid: float(np.mean(v)) for pid, v in history.items() if len(v) >= 2}
        players = {}
        for pid in values:
            r = now.get(pid) or info[pid]
            players[pid] = Player(pid, pid, Sport.FOOTBALL, (r[4],), r[2])
        weekly = {pid: {"FPTS": now[pid][6]} for pid in players if pid in now}
        opp = {(t, week): o for (s, w, t), o in opponents.items() if s == season and w == week}
        sport = _SeasonValue(StaticFootballProjections(weekly, opponents=opp), values)
        rosters: list[list[Player]] = [[] for _ in range(N_TEAMS)]
        free_agents = []
        for pos, count in NFL_ROSTER.items():
            ranked = sorted((p for p in players.values() if p.positions[0] == pos), key=lambda p: -values[p.id])
            take = ranked[:count * N_TEAMS]
            for j, k in enumerate(rng.permutation(len(take))):
                rosters[j % N_TEAMS].append(take[k])
            free_agents += ranked[count * N_TEAMS:count * N_TEAMS + NFL_FREE_AGENTS[pos]]
        teams = [Team(f"t{j}", f"Team {j}", r) for j, r in enumerate(rosters)]
        league = League("bt-nfl", "Backtest", Platform.FAKE, Sport.FOOTBALL, season, teams,
                        ScoringSettings(ScoringType.H2H_POINTS, lineup_slots=dict(NFL_SLOTS)),
                        [Matchup(week, f"t{j}", f"t{j + 1}") for j in range(0, N_TEAMS, 2)], {}, week, week, 2,
                        free_agents=free_agents)
        yield league, sport, now, len(items)


def backtest_nfl(records: Iterable[tuple], opponents: dict, seasons: Iterable[int], n_sims: int = 1000,
                 seed: int = 0, first_week: int = 4, progress=None, leagues_per_week: int = 1) -> StreamBacktest:
    """`records`: the realistic NFL backtest's (season, week, team, player id, position, actual,
    projected). `opponents`: (season, week, team) -> opponent. Each week drafts
    `leagues_per_week` leagues (football weeks are few, and single results are noisy)."""
    rng = np.random.default_rng(seed)
    outcomes = []
    for i, (league, sport, now, total) in enumerate(
            _nfl_weeks(records, opponents, seasons, first_week, leagues_per_week, rng)):
        week = league.current_week

        def actual(team: Team) -> float:
            return sum(now[p.id][5] for p, _ in sport.week_lineup(team, week, league))

        for team in league.teams:
            theirs = actual(league.team(league.opponent(team.id, week)))
            mine = actual(team)
            o = Outcome(_result(mine, theirs), _result(mine, theirs), points=mine)
            plan = stream_plan(league, sport, team.id, n_sims=n_sims, seed=seed, objective="win")  # graded on this week
            versions = {"best move": plan.plan[:1], "whole plan": plan.plan,
                        "rule of thumb": _nfl_rule_of_thumb(league, sport, team, week)}
            for m, moves in versions.items():
                after = _apply(team, moves)
                o.after_points[m] = actual(after)
                o.after[m] = o.after_win[m] = _result(o.after_points[m], theirs)
                o.moves[m] = len(moves)
                if m != "rule of thumb":
                    o.predicted[m] = sum(x.win_change for x in moves)
            outcomes.append(o)
        if progress:
            progress(i + 1, total)
    return StreamBacktest("football", outcomes)


# --- Start/sit ---

@dataclass
class LineupBacktest:
    """Per team-week: (result with the usual lineup, with the start/sit lineup, predicted change,
    whether they differ, actual points or categories with each)."""

    sport: str
    rows: list[tuple[float, float, float, bool, float, float]]

    def summary(self) -> str:
        r = np.array(self.rows, dtype=float)
        n = len(r)
        usual, best, pred, changed, v_usual, v_best = r.T
        changed = changed.astype(bool)
        cats = self.sport == "basketball"
        unit = "categories" if cats else "chance to win"
        d = best - usual
        se = d.std(ddof=1) / math.sqrt(n) if n > 1 else 0.0
        s = 1 if cats else 100
        out = [f"{n} team-weeks; the start/sit lineup differs from the usual one in {changed.mean():.0%} of them.",
               f"  {unit} gained over the usual lineup, by what actually happened: "
               f"{d.mean() * s:+.3f} ± {se * s:.3f} (predicted {pred.mean() * s:+.3f})"]
        if changed.any():
            dc = d[changed]
            sec = dc.std(ddof=1) / math.sqrt(len(dc)) if len(dc) > 1 else 0.0
            out.append(f"  when it differs ({changed.sum()}): {dc.mean() * s:+.3f} ± {sec * s:.3f} "
                       f"(predicted {pred[changed].mean() * s:+.3f})")
        if not cats:
            pv = v_best - v_usual
            out.append(f"  points: {pv.mean():+.2f} a week overall, {pv[changed].mean() if changed.any() else 0:+.2f} "
                       f"when it differs (it gives up projected points for a better chance to win)")
        return "\n".join(out)


def backtest_nfl_lineups(records: Iterable[tuple], opponents: dict, seasons: Iterable[int], n_sims: int = 10000,
                         seed: int = 0, first_week: int = 4, leagues_per_week: int = 1, progress=None) -> LineupBacktest:
    """The start/sit lineup against the best lineup by projected points, on the same synthetic
    football weeks as the streaming backtest (the opponent starts its best lineup by projection)."""
    from fantasygm.engine.startsit import start_sit
    rng = np.random.default_rng(seed)
    rows = []
    for i, (league, sport, now, total) in enumerate(
            _nfl_weeks(records, opponents, seasons, first_week, leagues_per_week, rng)):
        week = league.current_week
        for team in league.teams:
            opp = league.team(league.opponent(team.id, week))
            theirs = sum(now[p.id][5] for p, _ in sport.week_lineup(opp, week, league))
            usual = sum(now[p.id][5] for p, _ in sport.week_lineup(team, week, league))
            ss = start_sit(league, sport, team.id, n_sims=n_sims, seed=seed)
            best = sum(now[s.player.id][5] for s in ss.lineup)
            rows.append((_result(usual, theirs), _result(best, theirs), ss.best - ss.by_points,
                         bool(ss.changes), usual, best))
        if progress:
            progress(i + 1, total)
    return LineupBacktest("football", rows)


def backtest_nba_lineups(weeks: dict[tuple, dict[int, NbaWeek]], n_sims: int = 2000, seed: int = 0,
                         progress=None) -> LineupBacktest:
    """Each day's start/sit choice against the usual daily fill by season value, on the same
    synthetic basketball weeks as the streaming backtest."""
    from fantasygm.engine.startsit import start_sit
    rng = np.random.default_rng(seed)
    rows = []
    items = [(wk, w) for wk, w in sorted(weeks.items()) if len(w) >= N_TEAMS * NBA_ROSTER + NBA_FREE_AGENTS]
    for i, ((year, iso), week) in enumerate(items):
        monday = date.fromisocalendar(year, iso, 1)
        league, sport = _nba_league(week, monday, rng, ScoringType.H2H_CATEGORIES)
        for team in league.teams:
            theirs = _nba_actual(sport, league, league.team(league.opponent(team.id, 1)), week)
            usual, _ = _nba_score(_nba_actual(sport, league, team, week), theirs)
            ss = start_sit(league, sport, team.id, n_sims=n_sims, seed=seed, today=monday)
            tot: dict[str, float] = defaultdict(float)
            for d, starters, _ in ss.days:
                for s in starters:
                    w = week[int(s.player.id.split(":")[1])]
                    for day, line, _ in w.games:
                        if day == d:
                            for k, v in line.items():
                                tot[k] += v
            best, _ = _nba_score(tot, theirs)
            rows.append((usual, best, ss.best - ss.by_points, bool(ss.changes), usual, best))
        if progress:
            progress(i + 1, len(items))
    return LineupBacktest("basketball", rows)


def _result(a: float, b: float) -> float:
    return 1.0 if a > b else 0.5 if a == b else 0.0


def _nfl_rule_of_thumb(league: League, sport: FootballModule, team: Team, week: int) -> list:
    """The single swap (free agent for one of the team's least valuable players) that most raises
    the projected lineup's points this week."""
    from fantasygm.engine.streaming import StreamOption, replaceable_players
    base = sum(p for _, p in sport.week_lineup(team, week, league))
    best, gain = None, 0.0
    for drop in replaceable_players(league, sport, team)[:max(STREAM_SPOTS, 4)]:
        for add in league.free_agents:
            after = _with_move(team, add, drop, None)
            g = sum(p for _, p in sport.week_lineup(after, week, league)) - base
            if g > gain + 1e-9:
                best, gain = (add, drop), g
    return [StreamOption(best[0], best[1], None, 0.0, 0.0, [])] if best else []
