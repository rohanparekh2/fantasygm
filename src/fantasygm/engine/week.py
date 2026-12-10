"""This week's matchup: odds in every category, which categories are in play, and punts.

Everything here simulates only the current week, counting what's already been
scored (League.progress). Like the season simulator, each player's luck comes
from RandomSource, so comparing rosters (with and without a pickup) isolates
the pickup's effect.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from fantasygm.models import League, Player, ScoringType, Team
from fantasygm.randomness import RandomSource
from fantasygm.sports.base import SportModule

NO_VALUE = -50.0  # player_value below this means no projection


@dataclass(frozen=True)
class StatOdds:
    stat: str
    higher_is_better: bool
    win: float  # chance of winning this line
    tie: float
    mine_now: float | None  # scored so far this week
    theirs_now: float | None
    mine_proj: float  # projected final total
    theirs_proj: float
    # Leverage: the change in the chance to win the matchup from a small push in this line alone
    # (a quarter of the spread of the week's difference, about one good game). None in points leagues.
    leverage: float | None = None
    punted: bool = False  # the team gives up on it all season (rarely wins it against anyone)


@dataclass(frozen=True)
class MatchupOutlook:
    week: int
    team_id: str
    opponent_id: str
    kind: str  # "regular", "playoff" or "consolation"
    n_sims: int
    in_progress: bool
    win: float  # chance of winning the matchup (more categories, or more points)
    tie: float
    expected_wins: float  # categories won on average (0-1 in points leagues)
    stats: list[StatOdds]
    punts: list[str] = field(default_factory=list)


def no_matchup_reason(league: League, team_id: str) -> str:
    """Why a team has no matchup this week."""
    week = league.current_week
    if week <= league.regular_season_weeks:
        return "No matchup scheduled this week."
    seed = league.playoff_seeds.get(team_id)
    if team_id in league.eliminated or (league.playoff_seeds and (seed is None or seed > league.playoff_teams)):
        return "Your season is over: you're out of the playoffs."
    if seed is not None:
        return "You have a bye this round."
    return "The platform hasn't set this week's playoff matchups yet."


def week_started(league: League, week: int) -> bool:
    """Whether anything in the week has been played yet (so there are real stats to show)."""
    p = league.progress_for(week)
    if p is None:
        return False
    if p.as_of is not None:
        span = league.week_dates.get(week)
        return span is None or p.as_of > span[0]
    return bool(p.finished)


def _sample(sport: SportModule, team: Team, league: League, seed: int, n: int) -> dict[str, np.ndarray]:
    return sport.sample_team_week(team, league.current_week, league, RandomSource(seed), n)


def _line_wins(sport: SportModule, league: League, mine, theirs) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    out = {}
    for stat, value, higher in sport.matchup_stats(league):
        diff = value(mine) - value(theirs)
        if not higher:
            diff = -diff
        out[stat] = (diff > 0, diff == 0)
    return out


def matchup_outlook(
    league: League, sport: SportModule, team_id: str, n_sims: int = 4000, seed: int = 0
) -> MatchupOutlook | None:
    """Odds for the team's matchup this week (regular season or playoffs), or None if it has none."""
    week = league.current_week
    m = league.matchup_for(team_id, week)
    if m is None:
        return None
    opponent_id = m.team_b if m.team_a == team_id else m.team_a
    me, them = league.team(team_id), league.team(opponent_id)
    mine, theirs = _sample(sport, me, league, seed, n_sims), _sample(sport, them, league, seed, n_sims)
    result = sport.score_matchup(mine, theirs, league.scoring)
    lines = _line_wins(sport, league, mine, theirs)
    points_league = league.scoring.scoring_type is ScoringType.H2H_POINTS
    leverage = {} if points_league else category_leverage(sport, league, mine, theirs)
    punted = set() if points_league else set(punts(sport, me, league))

    started = week_started(league, week)
    so_far_me = sport.week_so_far(me, league) if started else None
    so_far_them = sport.week_so_far(them, league) if started else None
    stats = []
    for stat, value, higher in sport.matchup_stats(league):
        won, tied = lines[stat]

        def now(so_far):
            if so_far is None:
                return None
            try:
                return float(value({k: np.float64(v) for k, v in so_far.items()}))
            except KeyError:
                return None

        stats.append(StatOdds(
            stat, higher, float(won.mean()), float(tied.mean()), now(so_far_me), now(so_far_them),
            float(np.mean(value(mine))), float(np.mean(value(theirs))),
            leverage.get(stat), stat in punted,
        ))

    return MatchupOutlook(
        week=week, team_id=team_id, opponent_id=opponent_id, kind=m.kind, n_sims=n_sims,
        in_progress=started,
        win=float((result.wins > result.losses).mean()), tie=float((result.wins == result.losses).mean()),
        expected_wins=float(np.mean(result.wins)), stats=stats, punts=sorted(punted),
    )


@dataclass(frozen=True)
class WeekOdds:
    team_id: str
    opponent_id: str
    win: float  # chance of winning this week's matchup
    tie: float


def week_odds(league: League, sport: SportModule, n_sims: int = 4000, seed: int = 0) -> dict[str, WeekOdds]:
    """Every team's chance to win its matchup this week; teams without one (a bye) are left out.

    Same draws as matchup_outlook, so a team's number here matches its matchup page.
    """
    week = league.current_week
    out: dict[str, WeekOdds] = {}
    for m in league.schedule:
        if m.week != week or m.team_a in out:
            continue
        a = _sample(sport, league.team(m.team_a), league, seed, n_sims)
        b = _sample(sport, league.team(m.team_b), league, seed, n_sims)
        r = sport.score_matchup(a, b, league.scoring)
        tie = float(np.mean(r.wins == r.losses))
        out[m.team_a] = WeekOdds(m.team_a, m.team_b, float(np.mean(r.wins > r.losses)), tie)
        out[m.team_b] = WeekOdds(m.team_b, m.team_a, float(np.mean(r.wins < r.losses)), tie)
    return out


PUNT_RATE = 0.2  # a category the team wins less often than this, against the league, is punted
NUDGE = 0.25  # leverage push, in standard deviations of the week's difference


def category_leverage(sport: SportModule, league: League, mine, theirs) -> dict[str, float]:
    """Per category: the change in the chance to win the matchup (more categories than the
    opponent) from pushing that one category by NUDGE standard deviations. Near a coin flip,
    with the matchup close, it's large; a category that's locked or lost has none. Where every
    category counts in the standings on its own, it's the change in the chance to win that one."""
    each_counts = league.scoring.scoring_type is ScoringType.H2H_CATEGORIES
    diffs = {}
    for stat, value, higher in sport.matchup_stats(league):
        d = np.asarray(value(mine) - value(theirs), dtype=float)
        diffs[stat] = d if higher else -d

    def win(ds) -> float:
        if each_counts:
            return float(sum(np.mean(d > 0) for d in ds.values()))
        wins = sum((d > 0).astype(int) for d in ds.values())
        losses = sum((d < 0).astype(int) for d in ds.values())
        return float(np.mean(wins > losses))

    base = win(diffs)
    out = {}
    for stat, d in diffs.items():
        sd = float(np.std(d))
        out[stat] = win({**diffs, stat: d + NUDGE * sd}) - base if sd > 0 else 0.0
    return out


def punts(sport: SportModule, team: Team, league: League) -> list[str]:
    """Categories the team is built to lose: it wins them against fewer than PUNT_RATE of the
    league's teams in a typical week (a whole-season view, not this week's opponent)."""
    rates = getattr(sport, "category_rates", None)
    if rates is None:
        return []
    return [stat for stat, r in rates(team, league).items() if r < PUNT_RATE]


# Positions that fill only their own lineup slot: a second one sits on the bench all season.
LIKE_FOR_LIKE = ("K", "DST")


def can_drop(team: Team, add: Player, drop: Player, plays: Callable[[Player], bool]) -> bool:
    """Whether dropping `drop` to pick up `add` is a move a manager would make.

    - A player in an IR/IL slot doesn't hold a roster spot, so dropping him makes no room.
    - Kickers and defenses are swapped for each other: picking one up means dropping the one you
      have, unless yours misses a week that counts (`plays` is False: a bye or an injury), when
      carrying two for a while makes sense.
    """
    if drop.injured_slot:
        return False
    single = set(add.positions) & set(LIKE_FOR_LIKE)
    if not single or set(drop.positions) & single:
        return True
    return not any(set(p.positions) & single and plays(p) for p in team.roster if p.id != drop.id)


def drop_candidates(league: League, sport: SportModule, team: Team, k: int = 3) -> list[Player]:
    """Who to drop for a pickup: anyone out for the week first, then the least valuable. Never a
    player in an IR/IL slot (see can_drop)."""
    week = league.current_week
    roster = [p for p in team.roster if not p.injured_slot]
    out = [p for p in roster if not p.available(week)]
    rest = sorted((p for p in roster if p.available(week)), key=lambda p: sport.player_value(p, league))
    return (out + rest)[:k]
