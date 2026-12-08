"""Basketball, built around 9-category head-to-head leagues."""

from __future__ import annotations

import math
from datetime import date
from typing import Iterable, Protocol

import numpy as np

from tradesim.models import (
    Category,
    League,
    Player,
    ScoringSettings,
    ScoringType,
    Sport,
    StatLine,
    Team,
)
from tradesim.randomness import RandomSource
from tradesim.sports.base import Moments, SportModule, win_probability
from tradesim.sports.lineup import fill_lineup
from tradesim.sports.scoring import WeekResult, category_value, score_categories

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

# Game-to-game spread of each stat, as a fraction of the player's average.
# Rough guesses. TODO: fit these from real game logs.
DEFAULT_CV: dict[str, float] = {
    "FGA": 0.30, "FTA": 0.60, "3PM": 0.65, "PTS": 0.35, "REB": 0.40,
    "AST": 0.45, "STL": 0.80, "BLK": 0.90, "TO": 0.60,
}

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


class BasketballModule(SportModule):
    sport = Sport.BASKETBALL

    def __init__(self, projections: BasketballProjections, cv: dict[str, float] | None = None):
        self.projections = projections
        self.cv = {**DEFAULT_CV, **(cv or {})}
        self._values: dict[str, float] = {}
        self._typical_games: dict[str, float] = {}
        self._games_counted_cache: dict[tuple, dict[str, int]] = {}

    @staticmethod
    def categories(league: League) -> tuple[Category, ...]:
        return league.scoring.categories or NINE_CAT

    # --- Player value ---

    def player_value(self, player: Player, league: League) -> float:
        """Sum of per-game category z-scores, relative to every rostered player and free agent."""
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
        healthy = [p for p in team.roster if p.available(week) and self.projections.per_game(p)]
        slots = league.scoring.lineup_slots
        if not slots or getattr(self.projections, "game_days", None) is None:
            share = self._remaining_share(week, league)
            share = share if part == "remaining" else 1 - share if part == "played" else 1.0
            return {p.id: round(self.projections.games_in_week(p, week) * share) for p in healthy}

        progress = league.progress_for(week)
        key = (week, part, progress.as_of if progress else None, tuple(sorted(p.id for p in healthy)))
        if key not in self._games_counted_cache:
            days = {p.id: self._days(p, week, league, part) or set() for p in healthy}
            counts = dict.fromkeys(days, 0)
            for day in sorted(set().union(*days.values())):
                playing = [(p, self.player_value(p, league)) for p in healthy if day in days[p.id]]
                for p, _ in fill_lineup(playing, slots):
                    counts[p.id] += 1
            self._games_counted_cache[key] = counts
        return self._games_counted_cache[key]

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
        if so_far is None:
            return None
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
        return [(c.stat, lambda s, c=c: category_value(s, c), c.higher_is_better) for c in self.categories(league)]

    def sample_team_week(
        self, team: Team, week: int, league: League, rand: RandomSource, n: int
    ) -> dict[str, np.ndarray]:
        if league.scoring.scoring_type is ScoringType.H2H_POINTS:
            raise NotImplementedError("basketball points leagues are not supported yet")
        cats = self.categories(league)
        totals = {stat: np.zeros(n) for stat in _needed_stats(cats)}
        if league.progress_for(week):
            for stat, value in (self.week_so_far(team, league) or {}).items():
                if stat in totals:
                    totals[stat] += value

        by_id = {p.id: p for p in team.roster}
        this_week = getattr(self.projections, "per_game_week", None)
        for pid, games in self.games_counted(team, week, league).items():
            per_game = (this_week(by_id[pid], week) if this_week else None) or self.projections.per_game(by_id[pid])
            if games <= 0 or not per_game:
                continue
            rng = rand.for_player(pid, week)
            for cat in cats:  # fixed order, so draws are reproducible
                if cat.is_ratio:
                    attempts = self._counting(rng, per_game, cat.attempts, games, n)
                    avg_att = per_game.get(cat.attempts, 0.0)
                    pct = min(max(per_game.get(cat.makes, 0.0) / avg_att, 0.0), 1.0) if avg_att else 0.0
                    totals[cat.makes] += rng.binomial(attempts.astype(np.int64), pct)
                    totals[cat.attempts] += attempts
                else:
                    totals[cat.stat] += self._counting(rng, per_game, cat.stat, games, n)
        return totals

    def _counting(self, rng: np.random.Generator, per_game: StatLine, stat: str, games: int, n: int) -> np.ndarray:
        mean = per_game.get(stat, 0.0)
        sd = mean * self.cv.get(stat, 0.5) * math.sqrt(games)
        return np.rint(np.clip(rng.normal(mean * games, sd, n), 0.0, None))

    def score_matchup(self, a, b, scoring: ScoringSettings) -> WeekResult:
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

    def week_moments(self, team: Team, league: League) -> Moments:
        """Team totals in a typical remaining week.

        Ignores daily lineup limits (the full simulation handles them), so it
        slightly overrates deep benches. Good enough for screening trades.
        """
        cats = self.categories(league)
        mean = dict.fromkeys(_needed_stats(cats), 0.0)
        var = dict.fromkeys(mean, 0.0)
        for player in team.roster:
            per_game = self.projections.per_game(player)
            games = self.typical_games(player, league)
            if not per_game or games <= 0:
                continue
            for stat in mean:
                avg = per_game.get(stat, 0.0)
                mean[stat] += avg * games
                var[stat] += (avg * self.cv.get(stat, 0.5)) ** 2 * games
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
        for cat in self.categories(league):
            if cat.is_ratio:
                attempts = per_game.get(cat.attempts, 0.0)
                out[cat.stat] = per_game.get(cat.makes, 0.0) / attempts if attempts else 0.0
            else:
                out[cat.stat] = per_game.get(cat.stat, 0.0)
        out["G/wk"] = self.typical_games(player, league)
        return out

    def profile(self, team: Team, league: League, opponents: League | None = None) -> dict:
        rates = self.category_rates(team, league, opponents)
        return {
            "kind": "categories",
            "expected_wins": sum(rates.values()),
            "categories": [{"stat": stat, "win_rate": rate} for stat, rate in rates.items()],
        }


def _pct_moments(m: Moments, cat: Category) -> tuple[float, float]:
    """Percentage and its variance (binomial shooting luck) from weekly makes and attempts."""
    makes, attempts = m[cat.makes][0], m[cat.attempts][0]
    if attempts <= 0:
        return 0.0, 0.0
    p = makes / attempts
    return p, p * (1 - p) / attempts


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
            makes = np.array([r.get(cat.makes, 0.0) for r in rows.values()])
            attempts = np.array([r.get(cat.attempts, 0.0) for r in rows.values()])
            pool_pct = makes.sum() / attempts.sum() if attempts.sum() else 0.0
            raw = makes - attempts * pool_pct
        else:
            raw = np.array([r.get(cat.stat, 0.0) for r in rows.values()])
        std = raw.std()
        z = (raw - raw.mean()) / std if std > 0 else np.zeros_like(raw)
        if not cat.higher_is_better:
            z = -z
        for pid, value in zip(rows, z):
            out[pid][cat.stat] = float(value)
    return out
