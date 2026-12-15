"""Basketball, built around 9-category head-to-head leagues."""

from __future__ import annotations

from datetime import date, timedelta
from typing import Iterable, Protocol

import numpy as np

from fantasygm.models import (
    Category,
    League,
    Player,
    ScoringSettings,
    ScoringType,
    Sport,
    StatLine,
    Team,
)
from fantasygm.randomness import RandomSource
from fantasygm.sports.base import Moments, SportModule, win_probability
from fantasygm.sports.lineup import fill_lineup
from fantasygm.sports.nbasim import game_moments, joint_moments, play_chances, sample_week, typical_week
from fantasygm.sports.scoring import WeekResult, category_value, score_categories, score_points

NINE_CAT: tuple[Category, ...] = (
    Category("FG%", makes="FGM", attempts="FGA"),
    Category("FT%", makes="FTM", attempts="FTA"),
    Category("3PM"),
    Category("PTS"),
    Category("REB"),
    Category("AST"),
    Category("STL"),
    Category("BLK"),
    Category("TO", higher_is_better=False),
)

# Other categories leagues use, by our stat name. A/TO is a ratio of two counts; 3P% a shooting
# percentage like FG% and FT%.
EXTRA_CATEGORIES: dict[str, Category] = {c.stat: c for c in (
    Category("FGM"), Category("FGA"), Category("FTM"),
    Category("FTA"), Category("3PA"), Category("3P%", makes="3PM", attempts="3PA"),
    Category("OREB"), Category("DREB"), Category("DD"), Category("TD"),
    Category("A/TO", makes="AST", attempts="TO"), Category("MIN"),
)}
SHOOTING = {("FGM", "FGA"), ("FTM", "FTA"), ("3PM", "3PA")}  # makes are a share of attempts
# Stats a points league can score (see nbasim.sample_week).
POINT_STATS = ("FGM", "FGA", "FTM", "FTA", "3PM", "3PA", "PTS", "REB", "OREB", "DREB", "AST", "STL", "BLK", "TO",
               "DD", "TD", "MIN")

NO_PROJECTION_VALUE = -99.0


class BasketballProjections(Protocol):
    def per_game(self, player: Player) -> StatLine | None:
        """Projected per-game averages: FGM, FGA, FTM, FTA, 3PM, PTS, REB, AST, STL, BLK, TO."""

    def games_in_week(self, player: Player, week: int) -> int:
        """Games the player's NBA team plays in this fantasy week."""

    # Optional: `game_days(player, week) -> set[date] | None`. When present
    # and the league has lineup slots, daily lineup limits are simulated.
    # Optional: `per_game_week(player, week) -> StatLine | None`: his average game that week,
    # given who's out (teammates' injuries change it week to week).
    # Optional: `game_line(player, day) -> StatLine | None`: his projected box score for one game
    # (with MIN, which the simulation draws first). Used for each day his game counts.


class BasketballModule(SportModule):
    sport = Sport.BASKETBALL

    def __init__(self, projections: BasketballProjections):
        self.projections = projections
        self._values: dict[str, float] = {}
        self._typical_games: dict[str, float] = {}
        self._games_counted_cache: dict[tuple, dict[str, int]] = {}
        # Screening a trade changes two or three players, so most days' lineups come out the same:
        # who starts, by who plays that day; and each player's game days, by week.
        self._day_lineups: dict[tuple, tuple[str, ...]] = {}
        self._days_cache: dict[tuple, set[date] | None] = {}
        # The first sample of each team-week (seed, team, week, n): its totals and whose games counted.
        # A later sample of the same team-week (after a trade or pickup) starts from it and redraws
        # only the players whose counted games changed: each player's draws depend only on his own
        # random stream and games, so the rest are the same numbers.
        self._team_weeks: dict[tuple, tuple[dict, dict, dict[str, np.ndarray]]] = {}
        # The simulation lets a player miss games when the projections give each game's chances
        # of playing (game_line); the typical week does the same, with a game a few ahead's.
        self._chances = play_chances(4, False) if hasattr(projections, "game_line") else None

    @staticmethod
    def categories(league: League) -> tuple[Category, ...]:
        return league.scoring.categories or NINE_CAT

    @staticmethod
    def points(league: League) -> dict[str, float] | None:
        """Stat -> fantasy points, in a points league."""
        return league.scoring.points if league.scoring.scoring_type is ScoringType.H2H_POINTS else None

    def points_per_game(self, player: Player, league: League) -> float:
        per_game = self.projections.per_game(player)
        return game_moments(per_game, 1.0, ["FPTS"], self.points(league))["FPTS"][0] if per_game else 0.0

    # --- Player value ---

    def player_value(self, player: Player, league: League) -> float:
        """Sum of per-game category z-scores, relative to every rostered player and free agent
        (in a points league, projected fantasy points per game)."""
        if self.points(league) is not None:
            if player.id not in self._values:
                self._values[player.id] = (self.points_per_game(player, league)
                                           if self.projections.per_game(player) else NO_PROJECTION_VALUE)
            return self._values[player.id]
        if player.id not in self._values:
            pool = league.all_players
            if player not in pool:
                pool = [*pool, player]
            zscores = category_zscores(pool, self.projections, self.categories(league))
            self._values.update({pid: sum(z.values()) for pid, z in zscores.items()})
            for p in pool:
                self._values.setdefault(p.id, NO_PROJECTION_VALUE)
        return self._values[player.id]

    # --- Simulation ---

    def _days(self, player: Player, week: int, league: League, part: str) -> set[date] | None:
        """The player's game days this week: all of them, or in the week in progress only
        those still to come ("remaining") or already played ("played")."""
        game_days = getattr(self.projections, "game_days", None)
        days = game_days(player, week) if game_days else None
        if days is None or part == "all":
            return days
        progress = league.progress_for(week)
        if progress is None or progress.as_of is None:  # the week hasn't started
            return days if part == "remaining" else set()
        if part == "remaining":
            return {d for d in days if d >= progress.as_of}
        return {d for d in days if d < progress.as_of}

    def _remaining_share(self, week: int, league: League) -> float:
        """Share of the week still to play, for projections without per-day schedules."""
        progress = league.progress_for(week)
        span = league.week_dates.get(week)
        if progress is None or progress.as_of is None or not span:
            return 1.0
        total = (span[1] - span[0]).days + 1
        left = (span[1] - max(progress.as_of, span[0])).days + 1
        return min(max(left / total, 0.0), 1.0)

    def games_counted(self, team: Team, week: int, league: League, part: str = "remaining") -> dict[str, int]:
        """How many of each player's games count this week (by default, the ones still to play).

        With per-day schedules and lineup slots, each day starts the most
        valuable players with a game that day (respecting positions), so bench
        players only add games on days a starter is idle. Without them, every
        game by every healthy player counts.
        """
        return {pid: n for pid, (n, _) in self.counted_games(team, week, league, part).items()}

    def counted_games(self, team: Team, week: int, league: League, part: str = "remaining"
                      ) -> dict[str, tuple[int, list[date] | None]]:
        """Player id -> (games that count, their days if the schedule is known)."""
        healthy = [p for p in team.roster if p.available(week) and self.projections.per_game(p)]
        slots = league.scoring.lineup_slots
        if not slots or getattr(self.projections, "game_days", None) is None:
            share = self._remaining_share(week, league)
            share = share if part == "remaining" else 1 - share if part == "played" else 1.0
            return {p.id: (round(self.projections.games_in_week(p, week) * share
                                 * self._window_share(team, p.id, week, league)), None) for p in healthy}

        progress = league.progress_for(week)
        windows = tuple(sorted((pid, w) for pid, w in team.windows.items()))
        key = (week, part, progress.as_of if progress else None, tuple(sorted(p.id for p in healthy)), windows)
        if key not in self._games_counted_cache:
            as_of = progress.as_of if progress else None
            days = {p.id: in_window(self._game_days_cached(p, week, league, part, as_of) or set(),
                                    team.windows.get(p.id))
                    for p in healthy}
            counted: dict[str, list[date]] = {pid: [] for pid in days}
            for day in sorted(set().union(*days.values())):
                for pid in self._day_lineup([p for p in healthy if day in days[p.id]], slots, league):
                    counted[pid].append(day)
            self._games_counted_cache[key] = {pid: (len(d), d) for pid, d in counted.items()}
        return self._games_counted_cache[key]

    def _game_days_cached(self, player: Player, week: int, league: League, part: str, as_of) -> set[date] | None:
        key = (player.id, week, part, as_of)
        if key not in self._days_cache:
            self._days_cache[key] = self._days(player, week, league, part)
        return self._days_cache[key]

    def _day_lineup(self, playing: list[Player], slots: dict[str, int], league: League) -> tuple[str, ...]:
        """Ids of the players who start on a day these ones play (the most valuable who fit)."""
        playing = sorted(playing, key=lambda p: p.id)  # the same players, the same lineup
        key = (tuple(slots.items()), tuple(p.id for p in playing))
        if key not in self._day_lineups:
            if len(self._day_lineups) > 200_000:
                self._day_lineups.clear()
            picked = fill_lineup([(p, self.player_value(p, league)) for p in playing], slots)
            self._day_lineups[key] = tuple(p.id for p, _ in picked)
        return self._day_lineups[key]

    def _window_share(self, team: Team, pid: str, week: int, league: League) -> float:
        """Without per-day schedules: the share of the week's days inside the player's window."""
        window, span = team.windows.get(pid), league.week_dates.get(week)
        if window is None or not span:
            return 1.0
        days = [span[0] + timedelta(days=i) for i in range((span[1] - span[0]).days + 1)]
        return len(in_window(set(days), window)) / len(days)

    def game_days_left(self, player: Player, league: League) -> list[date] | None:
        """His remaining game days this week, if the schedule is known."""
        days = self._days(player, league.current_week, league, "remaining")
        return None if days is None else sorted(days)

    def games_left(self, player: Player, league: League) -> int | None:
        week = league.current_week
        days = self._days(player, week, league, "remaining")
        if days is not None:
            return len(days)
        return round(self.projections.games_in_week(player, week) * self._remaining_share(week, league))

    def week_so_far(self, team: Team, league: League) -> StatLine | None:
        """Totals so far this week. If the platform gave only a percentage for a ratio
        category, attempts are estimated from the games the roster has played, so
        the percentage carries the right weight against the rest of the week."""
        so_far = super().week_so_far(team, league)
        if so_far is None or self.points(league) is not None:
            return so_far
        for cat in self.categories(league):
            if cat.is_ratio and cat.attempts not in so_far:
                pct = so_far.get(cat.stat)
                attempts = 0.0
                if pct is not None:
                    by_id = {p.id: p for p in team.roster}
                    for pid, games in self.games_counted(team, league.current_week, league, "played").items():
                        attempts += (self.projections.per_game(by_id[pid]) or {}).get(cat.attempts, 0.0) * games
                so_far[cat.attempts] = attempts
                so_far[cat.makes] = (pct or 0.0) * attempts
        return so_far

    def matchup_stats(self, league: League):
        if self.points(league) is not None:
            return super().matchup_stats(league)
        return [(c.stat, lambda s, c=c: category_value(s, c), c.higher_is_better) for c in self.categories(league)]

    def game_lines(self, player: Player, week: int, games: int, days: list[date] | None) -> list[StatLine]:
        """His projected box score for each game that counts: per day when the provider has them,
        else his average game this week (or season) repeated."""
        this_week = getattr(self.projections, "per_game_week", None)
        avg = (this_week(player, week) if this_week else None) or self.projections.per_game(player)
        if not avg or games <= 0:
            return []
        by_day = getattr(self.projections, "game_line", None)
        if days is None or by_day is None:
            return [avg] * games
        return [by_day(player, d) or avg for d in days]

    def sample_team_week(
        self, team: Team, week: int, league: League, rand: RandomSource, n: int
    ) -> dict[str, np.ndarray]:
        """Each counted game drawn box score by box score (see `nbasim`): minutes first, then
        counting stats at the projected per-minute rates, then makes from attempts."""
        points = league.scoring.points if league.scoring.scoring_type is ScoringType.H2H_POINTS else None
        needed = ["FPTS"] if points is not None else _needed_stats(self.categories(league))
        totals = {stat: np.zeros(n) for stat in needed}
        if league.progress_for(week):
            for stat, value in (self.week_so_far(team, league) or {}).items():
                if stat in totals:
                    totals[stat] += value

        by_id = {p.id: p for p in team.roster}
        counted = self.counted_games(team, week, league)

        def add(player: Player, games: int, days: list[date] | None, sign: float) -> None:
            lines = self.game_lines(player, week, games, days)
            if lines:
                draws = sample_week(rand.for_player(player.id, week), lines, n, points)
                for stat in totals:
                    totals[stat] += sign * draws.get(stat, 0.0)

        key = (rand.seed, team.id, week, n, tuple(needed), points is None)
        ref = self._team_weeks.get(key)
        if ref is None:
            played = {stat: np.zeros(n) for stat in needed}
            totals, so_far = played, totals
            for pid, (games, days) in counted.items():
                add(by_id[pid], games, days, 1.0)
            if len(self._team_weeks) < 5000:
                self._team_weeks[key] = (dict(counted), by_id, {stat: v.copy() for stat, v in played.items()})
            totals = {stat: so_far[stat] + played[stat] for stat in needed}
            return totals

        ref_counted, ref_players, ref_totals = ref
        so_far = totals
        totals = {stat: v.copy() for stat, v in ref_totals.items()}
        for pid in ref_counted.keys() | counted.keys():
            before, now = ref_counted.get(pid), counted.get(pid)
            if before == now:
                continue  # the same games: the same draws
            if before is not None:
                add(ref_players[pid], *before, -1.0)
            if now is not None:
                add(by_id[pid], *now, 1.0)
        return {stat: so_far[stat] + totals[stat] for stat in needed}

    def score_matchup(self, a, b, scoring: ScoringSettings) -> WeekResult:
        if scoring.scoring_type is ScoringType.H2H_POINTS:
            return score_points(a, b)
        return score_categories(a, b, scoring.categories or NINE_CAT, scoring.scoring_type)

    # --- Analytic approximations ---

    def _remaining_weeks(self, league: League) -> range:
        return range(league.current_week, league.regular_season_weeks + 1)

    def typical_games(self, player: Player, league: League) -> float:
        """Average games per remaining regular-season week, counting weeks the player is out as zero."""
        if player.id not in self._typical_games:
            weeks = self._remaining_weeks(league) or range(league.current_week, league.current_week + 1)
            total = sum(self.projections.games_in_week(player, w) for w in weeks if player.available(w))
            self._typical_games[player.id] = total / len(weeks)
        return self._typical_games[player.id]

    def lineup_games(self, team: Team, league: League) -> dict[str, float]:
        """Each player's games that count in a typical week left: the simulation's own count
        (daily lineups by position, bench players only on days a starter sits), averaged over
        the regular-season weeks left (the playoff weeks once those are all that's left)."""
        future = [w for w in range(league.current_week + 1, league.regular_season_weeks + 1)]
        future = future or [w for w in league.playoff_weeks() if w > league.current_week]
        weeks, part = (future, "remaining") if future else ([league.current_week], "all")
        if len(self._games_counted_cache) > 50_000:  # screening makes many rosters; keep memory bounded
            self._games_counted_cache.clear()
        total: dict[str, float] = {}
        for w in weeks:
            for pid, (n, _) in self.counted_games(team, w, league, part).items():
                total[pid] = total.get(pid, 0.0) + n
        return {pid: n / len(weeks) for pid, n in total.items()}

    def week_moments(self, team: Team, league: League) -> Moments:
        """Team totals in a typical remaining week, counting games the way the simulation does:
        only games that make the daily lineup, each with the chance he misses it. (The simulation
        doesn't move a bench player up when a starter misses a game, so neither does this.)
        """
        points = self.points(league)
        stats = ["FPTS"] if points is not None else _needed_stats(self.categories(league))
        mean = dict.fromkeys(stats, 0.0)
        var = dict.fromkeys(stats, 0.0)
        counted = self.lineup_games(team, league)
        for player in team.roster:
            per_game = self.projections.per_game(player)
            games = counted.get(player.id, 0.0)
            if not per_game or games <= 0:
                continue
            for stat, (m, v) in typical_week(per_game, games, stats, points, self._chances).items():
                mean[stat] += m
                var[stat] += v
        return {stat: (mean[stat], var[stat]) for stat in mean}

    def category_win_probs(self, a: Moments, b: Moments, cats: Iterable[Category]) -> list[float]:
        probs = []
        for cat in cats:
            if cat.is_ratio:
                pa, va = _pct_moments(a, cat)
                pb, vb = _pct_moments(b, cat)
                p = win_probability(pa - pb, va + vb)
            else:
                p = win_probability(a[cat.stat][0] - b[cat.stat][0], a[cat.stat][1] + b[cat.stat][1])
            probs.append(p if cat.higher_is_better else 1.0 - p)
        return probs

    def expected_wins(self, a: Moments, b: Moments, scoring: ScoringSettings) -> float:
        if scoring.scoring_type is ScoringType.H2H_POINTS:
            return win_probability(a["FPTS"][0] - b["FPTS"][0], a["FPTS"][1] + b["FPTS"][1])
        cats = scoring.categories or NINE_CAT
        probs = self.category_win_probs(a, b, cats)
        if scoring.scoring_type is ScoringType.H2H_MOST_CATEGORIES:
            mu, var = sum(probs), sum(p * (1 - p) for p in probs)
            return win_probability(mu - len(probs) / 2, var)
        return sum(probs)

    def category_rates(self, team: Team, league: League, opponents: League | None = None) -> dict[str, float]:
        """How often the team wins each category in a typical week, averaged over every other team."""
        ref = opponents or league
        cats = self.categories(league)
        mine = self.week_moments(team, league)
        per_opp = [
            self.category_win_probs(mine, self.week_moments(t, ref), cats) for t in ref.teams if t.id != team.id
        ]
        return {cat.stat: sum(col) / len(per_opp) for cat, col in zip(cats, zip(*per_opp))}

    def explain(self, team_id: str, before: League, after: League) -> list[str]:
        if self.points(before) is not None:
            wb = self.week_moments(before.team(team_id), before)["FPTS"][0]
            wa = self.week_moments(after.team(team_id), after)["FPTS"][0]
            return [f"Projected points per week (whole roster, before daily lineup limits): {wb:.0f} -> {wa:.0f}"]
        rb = self.category_rates(before.team(team_id), before)
        ra = self.category_rates(after.team(team_id), after, opponents=before)
        lines = [f"Expected categories won per week: {sum(rb.values()):.1f} -> {sum(ra.values()):.1f}"]
        for stat in sorted(rb, key=lambda s: abs(ra[s] - rb[s]), reverse=True)[:5]:
            if abs(ra[stat] - rb[stat]) >= 0.03:
                lines.append(f"{stat}: wins it in {rb[stat]:.0%} -> {ra[stat]:.0%} of matchups")
        return lines

    # --- Display ---

    def display_stats(self, player: Player, league: League) -> dict[str, float]:
        per_game = self.projections.per_game(player)
        if not per_game:
            return {}
        out: dict[str, float] = {}
        if self.points(league) is not None:
            return {"FPTS/G": self.points_per_game(player, league), "G/wk": self.typical_games(player, league)}
        for cat in self.categories(league):
            if cat.is_ratio:
                attempts = per_game.get(cat.attempts, 0.0)
                out[cat.stat] = per_game.get(cat.makes, 0.0) / attempts if attempts else 0.0
            else:
                out[cat.stat] = _stat(per_game, cat.stat)
        out["G/wk"] = self.typical_games(player, league)
        return out

    def profile(self, team: Team, league: League, opponents: League | None = None) -> dict:
        if self.points(league) is not None:
            rows = sorted(((p, self.points_per_game(p, league) * self.typical_games(p, league)) for p in team.roster
                           if self.projections.per_game(p)), key=lambda x: -x[1])
            return {
                "kind": "lineup",
                "points": self.week_moments(team, league)["FPTS"][0],
                "lineup": [{"id": p.id, "name": p.name, "positions": list(p.positions), "points": pts}
                           for p, pts in rows],
            }
        rates = self.category_rates(team, league, opponents)
        return {
            "kind": "categories",
            "expected_wins": sum(rates.values()),
            "categories": [{"stat": stat, "win_rate": rate} for stat, rate in rates.items()],
        }


def in_window(days: set[date], window: tuple[date | None, date | None] | None) -> set[date]:
    """The days inside a (first, last) window; either end may be open."""
    if window is None:
        return days
    first, last = window
    return {d for d in days if (first is None or d >= first) and (last is None or d <= last)}


def _pct_moments(m: Moments, cat: Category) -> tuple[float, float]:
    """A ratio category's value and variance: binomial shooting luck for percentages; for a
    ratio of two counts (A/TO), both counts' spread (delta method)."""
    makes, attempts = m[cat.makes][0], m[cat.attempts][0]
    if attempts <= 0:
        return 0.0, 0.0
    p = makes / attempts
    if (cat.makes, cat.attempts) in SHOOTING:
        return p, p * (1 - p) / attempts
    return p, (m[cat.makes][1] + p ** 2 * m[cat.attempts][1]) / attempts ** 2


def _stat(per_game: StatLine, stat: str) -> float:
    """A projected per-game stat; double- and triple-double chances by simulating the game."""
    if stat in per_game:
        return per_game[stat]
    if stat in ("DD", "TD"):
        return joint_moments(per_game, None)[stat][0]
    if stat == "REB":
        return per_game.get("OREB", 0.0) + per_game.get("DREB", 0.0)
    return 0.0


def _needed_stats(cats: Iterable[Category]) -> list[str]:
    stats: list[str] = []
    for cat in cats:
        stats += [cat.makes, cat.attempts] if cat.is_ratio else [cat.stat]
    return stats


def category_zscores(
    players: Iterable[Player],
    projections: BasketballProjections,
    categories: Iterable[Category] = NINE_CAT,
) -> dict[str, dict[str, float]]:
    """Per-game z-score of each player in each category, relative to `players`.

    Percentage categories are volume-weighted: a player's impact is
    makes - attempts * pool_pct, i.e. how many extra makes he contributes
    compared with an average shooter taking the same shots. A 90% FT shooter
    on 1 attempt barely moves a team's FT%; one on 8 attempts moves it a lot.

    Use a pool of roughly the players worth rostering, not every player in the NBA.
    """
    rows = {p.id: proj for p in players if (proj := projections.per_game(p))}
    if len(rows) < 2:
        raise ValueError("need at least two players with projections")
    out: dict[str, dict[str, float]] = {pid: {} for pid in rows}

    for cat in categories:
        if cat.is_ratio:
            makes = np.array([_stat(r, cat.makes) for r in rows.values()])
            attempts = np.array([_stat(r, cat.attempts) for r in rows.values()])
            pool_pct = makes.sum() / attempts.sum() if attempts.sum() else 0.0
            raw = makes - attempts * pool_pct
        else:
            raw = np.array([_stat(r, cat.stat) for r in rows.values()])
        std = raw.std()
        z = (raw - raw.mean()) / std if std > 0 else np.zeros_like(raw)
        if not cat.higher_is_better:
            z = -z
        for pid, value in zip(rows, z):
            out[pid][cat.stat] = float(value)
    return out
