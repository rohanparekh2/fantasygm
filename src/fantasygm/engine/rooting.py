"""Who to root for: what each of this week's games is worth to a team.

Each game is simulated twice with the rest of the season, once with each side winning: in every
simulation the other side won, the result is flipped and the margin kept. Everything else draws the
same random numbers, so the difference in the team's odds is the game's alone, with little noise.
The team's own game is included: it's what a win this week is worth.

Flipping a game can still reshuffle the playoff bracket, and with it who wins the title in some
simulations, so a game worth nothing can come out a few tenths of a point either way. Each change is
compared with its own noise (the spread of the simulation-by-simulation differences): one that isn't
clearly larger is reported as no change.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from fantasygm.engine.simulator import SampleCache, simulate_season
from fantasygm.models import League
from fantasygm.sports.base import SportModule

MIN_EFFECT = 0.001  # games moving the team's odds less than this (0.1 pts) don't matter to it
NOISE_Z = 2.0  # a change counts once it's this many standard errors from zero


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
    """This week's games (regular season or winners bracket), the team's own first, then the rest by what
    they're worth to it."""
    week = league.current_week
    if cache is None:
        cache = SampleCache()
        simulate_season(league, sport, n_sims, seed, cache)
        cache.freeze()
    # This week's games that count: regular-season ones, or the winners bracket's in the playoffs
    # (who advances decides who a team still alive plays next, or whether it's out).
    games = [m for m in league.schedule if m.week == week and (
        (m.kind == "regular" and week <= league.regular_season_weeks)
        or (m.kind == "playoff" and m.team_a not in league.eliminated and m.team_b not in league.eliminated))]

    def by_sim(winner: str, m) -> dict[str, np.ndarray]:
        return simulate_season(league, sport, n_sims, seed, cache, keep=team_id,
                               winners={(week, frozenset((m.team_a, m.team_b))): winner}).by_sim

    out = []
    for m in games:
        a, b = by_sim(m.team_a, m), by_sim(m.team_b, m)
        title, playoff = _change(a["title"], b["title"]), _change(a["playoffs"], b["playoffs"])
        mine = team_id in (m.team_a, m.team_b)
        if mine:  # root for yourself, whatever the numbers say
            sign = 1 if m.team_a == team_id else -1
            root = team_id
        elif max(abs(title), abs(playoff)) < MIN_EFFECT:
            sign, root = 1, None
        else:
            helps_a = title > 0 if abs(title) >= MIN_EFFECT else playoff > 0
            sign, root = (1, m.team_a) if helps_a else (-1, m.team_b)
        out.append(GameStakes(week, m.team_a, m.team_b, root, sign * title + 0.0, sign * playoff + 0.0, mine))
    out.sort(key=lambda g: (not g.mine, g.root_for is None, -abs(g.title_change), -abs(g.playoff_change)))
    return out


def _change(if_a: np.ndarray, if_b: np.ndarray) -> float:
    """How much more often something happens with A winning than with B (same simulations), or 0 when
    that's within the noise."""
    d = if_a.astype(float) - if_b.astype(float)
    mean = float(d.mean())
    noise = float(d.std(ddof=1) / np.sqrt(len(d))) if len(d) > 1 else 0.0
    return mean if abs(mean) > NOISE_Z * noise else 0.0
