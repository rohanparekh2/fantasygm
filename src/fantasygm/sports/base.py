"""The interface each sport implements. The engine only talks to this."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from typing import Callable, Mapping

import numpy as np

from fantasygm.models import League, Player, ScoringSettings, Sport, StatLine, Team
from fantasygm.randomness import RandomSource
from fantasygm.sports.scoring import WeekResult

# Stat name -> (mean, variance) of a team's total in a typical remaining week.
Moments = dict[str, tuple[float, float]]

# A matchup line shown to the user: (label, value from weekly totals, higher is better).
StatLineSpec = tuple[str, Callable[[Mapping[str, np.ndarray]], np.ndarray], bool]


def normal_cdf(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def win_probability(mean_diff: float, variance: float) -> float:
    if variance <= 0:
        return 1.0 if mean_diff > 0 else 0.0 if mean_diff < 0 else 0.5
    return normal_cdf(mean_diff / math.sqrt(variance))


class SportModule(ABC):
    sport: Sport

    # --- Simulation (exact, slow) ---

    @abstractmethod
    def sample_team_week(
        self, team: Team, week: int, league: League, rand: RandomSource, n: int
    ) -> dict[str, np.ndarray]:
        """Draw `n` random versions of the stat totals `team` produces in `week`.

        Returns stat name -> array of shape (n,). Draw each player's randomness
        from `rand.for_player(player.id, week)` so trade comparisons stay fair.
        """

    @abstractmethod
    def score_matchup(
        self, a: dict[str, np.ndarray], b: dict[str, np.ndarray], scoring: ScoringSettings
    ) -> WeekResult:
        """Team a's result against team b, given both teams' weekly totals."""

    def matchup_stats(self, league: League) -> list[StatLineSpec]:
        """The lines a weekly matchup is decided on: categories, or total points."""
        return [("Points", lambda s: s["FPTS"], True)]

    def week_so_far(self, team: Team, league: League) -> StatLine | None:
        """What the team has already scored in the week in progress, if one is."""
        progress = league.progress
        if progress is None:
            return None
        return dict(progress.team_stats.get(team.id, {}))

    def games_left(self, player: Player, league: League) -> int | None:
        """Games the player has left in the current week, where that's meaningful."""
        return None

    # --- Analytic approximations (fast), for screening trades and explaining them ---

    @abstractmethod
    def player_value(self, player: Player, league: League) -> float:
        """One number for ranking players: daily lineups, drops and pickups, trade screening."""

    @abstractmethod
    def week_moments(self, team: Team, league: League) -> Moments:
        """Mean and variance of the team's stat totals in a typical remaining week."""

    @abstractmethod
    def expected_wins(self, a: Moments, b: Moments, scoring: ScoringSettings) -> float:
        """Team a's expected matchup wins against team b in one week (normal approximation)."""

    def explain(self, team_id: str, before: League, after: League) -> list[str]:
        """Plain-language lines describing how a trade changes one team."""
        return []

    # --- Display ---

    def display_stats(self, player: Player, league: League) -> dict[str, float]:
        """A player's projection as label -> number, for showing in a roster."""
        return {}

    def profile(self, team: Team, league: League, opponents: League | None = None) -> dict:
        """A JSON-ready summary of a team's weekly strength (category win rates, lineup, ...).

        `opponents` is the league to measure against, if not `league` itself:
        pass the pre-trade league when profiling a team after a trade, so before
        and after are measured against the same opponents.
        """
        return {}

    def strength(self, team: Team, league: League, opponents: dict[str, Moments] | None = None) -> float:
        """Expected weekly wins against the average other team in the league."""
        mine = self.week_moments(team, league)
        if opponents is None:
            opponents = {t.id: self.week_moments(t, league) for t in league.teams}
        others = [m for tid, m in opponents.items() if tid != team.id]
        return sum(self.expected_wins(mine, o, league.scoring) for o in others) / max(len(others), 1)
