"""Football, head-to-head points leagues."""

from __future__ import annotations

from typing import Protocol

import numpy as np

from tradesim.models import League, Player, ScoringSettings, Sport, StatLine, Team
from tradesim.randomness import RandomSource
from tradesim.sports import nflsim
from tradesim.sports.base import Moments, SportModule, win_probability
from tradesim.sports.lineup import fill_lineup, remaining_slots
from tradesim.sports.scoring import WeekResult, score_points



class FootballProjections(Protocol):
    def week(self, player: Player, week: int) -> StatLine | None:
        """Projected stats for one week, or None on a bye.

        May contain "FPTS" (fantasy points already in the league's scoring,
        as ESPN and Yahoo provide) or raw stats to score with the league settings.
        """

    # Optional: `opponent(pro_team, week) -> str | None`, the team it plays (in the same naming),
    # so the simulation can link the two sides of a game.


def fantasy_points(stats: StatLine, scoring: ScoringSettings) -> float:
    if "FPTS" in stats:
        return stats["FPTS"]
    return sum(scoring.points.get(stat, 0.0) * value for stat, value in stats.items())


def optimal_lineup(candidates: list[tuple[Player, float]], slots: dict[str, int]) -> list[tuple[Player, float]]:
    """Best starting lineup by projected points."""
    return fill_lineup(candidates, slots)


class FootballModule(SportModule):
    sport = Sport.FOOTBALL

    def __init__(self, projections: FootballProjections):
        self.projections = projections
        self._typical: dict[str, float] = {}

    @staticmethod
    def _pos(player: Player) -> str:
        return player.positions[0] if player.positions else ""

    def spread(self, player: Player, mean: float) -> float:
        """Standard deviation of his week's points around the projection (see nflsim)."""
        return nflsim.spread(self._pos(player), mean)

    def _game(self, player: Player, week: int | None) -> tuple[str, str | None, str | None]:
        """(position, NFL team, opponent that week) for linking teammates' and opponents' draws."""
        opponent = getattr(self.projections, "opponent", None)
        opp = opponent(player.pro_team, week) if opponent and player.pro_team and week is not None else None
        return self._pos(player), player.pro_team, opp

    def _week_points(self, player: Player, week: int, league: League) -> float | None:
        if not player.available(week):
            return None
        stats = self.projections.week(player, week)
        return None if stats is None else fantasy_points(stats, league.scoring)

    # --- Simulation ---

    def sample_team_week(
        self, team: Team, week: int, league: League, rand: RandomSource, n: int
    ) -> dict[str, np.ndarray]:
        progress = league.progress_for(week)
        finished = progress.finished if progress else set()
        slots = league.scoring.lineup_slots
        total = np.zeros(n)
        if progress:
            # Points already scored stand; the rest of the lineup is whoever hasn't played yet.
            total += (progress.team_stats.get(team.id) or {}).get("FPTS", 0.0)
            slots = remaining_slots(slots, progress.slots_used.get(team.id))
        candidates = [
            (p, pts) for p in team.roster
            if p.id not in finished and (pts := self._week_points(p, week, league)) is not None
        ]
        lineup = optimal_lineup(candidates, slots)
        # Shared shocks (a team's passing game, a game's scoring) come from streams named for the
        # NFL team or game, so every fantasy team sees the same NFL week.
        draws = nflsim.latents(n, {p.id: self._game(p, week) for p, _ in lineup},
                               lambda name: rand.for_player(name, week))
        for player, mean in lineup:
            total += nflsim.points(self._pos(player), mean, draws[player.id])
        return {"FPTS": total}

    def score_matchup(self, a, b, scoring: ScoringSettings) -> WeekResult:
        return score_points(a, b)

    # --- Analytic approximations ---

    def typical_points(self, player: Player, league: League) -> float:
        """Projected points in an average remaining regular-season week (byes and injuries count as zero)."""
        if player.id not in self._typical:
            weeks = range(league.current_week, league.regular_season_weeks + 1) or range(
                league.current_week, league.current_week + 1
            )
            pts = [self._week_points(player, w, league) or 0.0 for w in weeks]
            self._typical[player.id] = sum(pts) / len(pts)
        return self._typical[player.id]

    def player_value(self, player: Player, league: League) -> float:
        return self.typical_points(player, league)

    def typical_lineup(self, team: Team, league: League) -> list[tuple[Player, float]]:
        candidates = [(p, self.typical_points(p, league)) for p in team.roster]
        return optimal_lineup(candidates, league.scoring.lineup_slots)

    def week_moments(self, team: Team, league: League) -> Moments:
        lineup = self.typical_lineup(team, league)
        mean = sum(pts for _, pts in lineup)
        sds = [self.spread(p, pts) for p, pts in lineup]
        loads = [nflsim.loadings(*self._game(p, None)) for p, _ in lineup]  # teammates only: opponents vary
        var = sum(sds[i] * sds[j] * (1.0 if i == j else nflsim.correlation(loads[i], loads[j]))
                  for i in range(len(lineup)) for j in range(len(lineup)))
        return {"FPTS": (mean, var)}

    def expected_wins(self, a: Moments, b: Moments, scoring: ScoringSettings) -> float:
        return win_probability(a["FPTS"][0] - b["FPTS"][0], a["FPTS"][1] + b["FPTS"][1])

    def explain(self, team_id: str, before: League, after: League) -> list[str]:
        lb = self.typical_lineup(before.team(team_id), before)
        la = self.typical_lineup(after.team(team_id), after)
        pts_b, pts_a = sum(p for _, p in lb), sum(p for _, p in la)
        lines = [f"Projected starting lineup: {pts_b:.1f} -> {pts_a:.1f} points per week"]
        ids_b, ids_a = {p.id for p, _ in lb}, {p.id for p, _ in la}
        for p, pts in la:
            if p.id not in ids_b:
                lines.append(f"Starts: {p.name} ({'/'.join(p.positions)}, {pts:.1f}/wk)")
        for p, pts in lb:
            if p.id not in ids_a:
                lines.append(f"No longer starting: {p.name} ({'/'.join(p.positions)}, {pts:.1f}/wk)")
        return lines

    # --- Display ---

    def display_stats(self, player: Player, league: League) -> dict[str, float]:
        return {"Pts/wk": self.typical_points(player, league)}

    def profile(self, team: Team, league: League, opponents: League | None = None) -> dict:
        lineup = self.typical_lineup(team, league)
        return {
            "kind": "lineup",
            "points": sum(pts for _, pts in lineup),
            "lineup": [
                {"id": p.id, "name": p.name, "positions": list(p.positions), "points": pts} for p, pts in lineup
            ],
        }
