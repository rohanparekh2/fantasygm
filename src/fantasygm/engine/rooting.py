"""Who to root for: what each of this week's games is worth to a team.

Each game is simulated twice with the rest of the season, once with each side winning: in every
simulation the other side won, the result is flipped and the margin kept. Everything else draws the
same random numbers, so the difference in the team's odds is the game's alone, with little noise.
The team's own game is included: it's what a win this week is worth.
"""

from __future__ import annotations

from dataclasses import dataclass

from fantasygm.engine.simulator import SampleCache, simulate_season
from fantasygm.models import League
from fantasygm.sports.base import SportModule

MIN_EFFECT = 0.001  # games moving the team's odds less than this (0.1 pts) don't matter to it


@dataclass(frozen=True)
class GameStakes:
    week: int
    team_a: str
    team_b: str
    root_for: str | None  # the side whose win helps; None when neither matters
    title_change: float  # the team's title odds with root_for winning, minus with the other side winning
    playoff_change: float
    mine: bool  # the team's own game


def who_to_root_for(league: League, sport: SportModule, team_id: str, n_sims: int = 2000, seed: int = 0,
                    cache: SampleCache | None = None) -> list[GameStakes]:
    """This week's regular-season games, the team's own first, then the rest by what they're worth to it."""
    week = league.current_week
    if cache is None:
        cache = SampleCache()
        simulate_season(league, sport, n_sims, seed, cache)
        cache.freeze()
    games = [m for m in league.remaining_matchups() if m.week == week]

    def odds(winner: str, m) -> tuple[float, float]:
        o = simulate_season(league, sport, n_sims, seed, cache,
                            winners={(week, frozenset((m.team_a, m.team_b))): winner}).teams[team_id]
        return o.title_odds, o.playoff_odds

    out = []
    for m in games:
        (ta, pa), (tb, pb) = odds(m.team_a, m), odds(m.team_b, m)
        title, playoff = ta - tb, pa - pb
        mine = team_id in (m.team_a, m.team_b)
        if mine:  # root for yourself, whatever the numbers say
            sign = 1 if m.team_a == team_id else -1
            root = team_id
        elif max(abs(title), abs(playoff)) < MIN_EFFECT:
            sign, root = 1, None
        else:
            helps_a = title > 0 if abs(title) >= MIN_EFFECT else playoff > 0
            sign, root = (1, m.team_a) if helps_a else (-1, m.team_b)
        out.append(GameStakes(week, m.team_a, m.team_b, root, sign * title, sign * playoff, mine))
    out.sort(key=lambda g: (not g.mine, g.root_for is None, -abs(g.title_change), -abs(g.playoff_change)))
    return out
