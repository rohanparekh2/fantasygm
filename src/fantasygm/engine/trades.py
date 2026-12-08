"""Applying and evaluating trades."""

from __future__ import annotations

from dataclasses import dataclass, field, replace

from fantasygm.engine.simulator import SampleCache, SeasonOutlook, TeamOutlook, simulate_season
from fantasygm.models import League, Player, Trade
from fantasygm.sports.base import SportModule


@dataclass(frozen=True)
class RosterAdjustment:
    """Moves a team must make after an uneven trade to keep its roster size."""

    team_id: str
    added: tuple[Player, ...] = ()  # free agents picked up
    dropped: tuple[Player, ...] = ()


def execute_trade(
    league: League, trade: Trade, sport: SportModule | None = None
) -> tuple[League, list[RosterAdjustment]]:
    """Return a copy of `league` with the trade applied, and any roster adjustments.

    With `sport` given, uneven trades are balanced: a team left over its
    original roster size drops its least valuable players, and a team left
    short picks up the best available free agents. The original league is untouched.
    """
    teams = {t.id: replace(t, roster=list(t.roster)) for t in league.teams}
    for move in trade.moves:
        if move.from_team not in teams or move.to_team not in teams:
            raise ValueError(f"unknown team in {move}")
        src, dst = teams[move.from_team], teams[move.to_team]
        player = next((p for p in src.roster if p.id == move.player_id), None)
        if player is None:
            raise ValueError(f"player {move.player_id!r} is not on team {move.from_team!r}")
        src.roster.remove(player)
        dst.roster.append(player)

    # Pick-ups come from the free agents available before the trade: players dropped
    # to make room go to waivers, so the other side can't claim them right away.
    available = list(league.free_agents)
    released: list[Player] = []
    adjustments: list[RosterAdjustment] = []
    if sport is not None:
        original_size = {t.id: len(t.roster) for t in league.teams}
        for tid in trade.team_ids:
            team = teams[tid]
            excess = len(team.roster) - original_size[tid]
            if excess > 0:
                dropped = sorted(team.roster, key=lambda p: sport.player_value(p, league))[:excess]
                for p in dropped:
                    team.roster.remove(p)
                released.extend(dropped)
                adjustments.append(RosterAdjustment(tid, dropped=tuple(dropped)))
            elif excess < 0:
                added = sorted(available, key=lambda p: sport.player_value(p, league), reverse=True)[:-excess]
                for p in added:
                    available.remove(p)
                team.roster.extend(added)
                adjustments.append(RosterAdjustment(tid, added=tuple(added)))
    free_agents = available + released

    new_league = replace(league, teams=[teams[t.id] for t in league.teams], free_agents=free_agents)
    return new_league, adjustments


def apply_trade(league: League, trade: Trade, sport: SportModule | None = None) -> League:
    return execute_trade(league, trade, sport)[0]


@dataclass(frozen=True)
class TradeImpact:
    team_id: str
    before: TeamOutlook
    after: TeamOutlook
    adjustment: RosterAdjustment | None = None
    explanation: tuple[str, ...] = field(default=())

    @property
    def title_odds_change(self) -> float:
        return self.after.title_odds - self.before.title_odds

    @property
    def playoff_odds_change(self) -> float:
        return self.after.playoff_odds - self.before.playoff_odds

    @property
    def expected_wins_change(self) -> float:
        return self.after.expected_wins - self.before.expected_wins


def evaluate_trade(
    league: League,
    sport: SportModule,
    trade: Trade,
    n_sims: int = 2000,
    seed: int = 0,
    baseline: SeasonOutlook | None = None,
    cache: SampleCache | None = None,
) -> dict[str, TradeImpact]:
    """Simulate the season with and without the trade, using the same random draws.

    To evaluate many trades, run the baseline once with a SampleCache, freeze
    the cache, and pass both here.
    """
    if baseline is None:
        baseline = simulate_season(league, sport, n_sims, seed, cache)
    elif (baseline.n_sims, baseline.seed) != (n_sims, seed):
        raise ValueError("baseline must use the same n_sims and seed as the trade simulation")
    after_league, adjustments = execute_trade(league, trade, sport)
    after = simulate_season(after_league, sport, n_sims, seed, cache)
    adj = {a.team_id: a for a in adjustments}
    return {
        tid: TradeImpact(
            tid,
            baseline.teams[tid],
            after.teams[tid],
            adjustment=adj.get(tid),
            explanation=tuple(sport.explain(tid, league, after_league)),
        )
        for tid in trade.team_ids
    }
