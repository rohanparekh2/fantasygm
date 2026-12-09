"""Free-agent moves (add one player, drop another), judged like trades: by the season's odds."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Callable

from fantasygm.engine.simulator import SampleCache, SeasonOutlook, simulate_season
from fantasygm.engine.streaming import week_win_change
from fantasygm.engine.trades import TradeImpact
from fantasygm.engine.week import LIKE_FOR_LIKE, NO_VALUE, can_drop, drop_candidates
from fantasygm.models import League, Player
from fantasygm.sports.base import SportModule

PLAYOFF_WEIGHT = 0.25  # same ranking as trade suggestions


def execute_add_drop(league: League, team_id: str, add_id: str, drop_id: str | None) -> League:
    """A copy of `league` where the team picks up `add_id` and releases `drop_id`."""
    add = next((p for p in league.free_agents if p.id == add_id), None)
    if add is None:
        raise ValueError(f"{add_id!r} is not a free agent")
    team = league.team(team_id)
    roster = list(team.roster)
    released: list[Player] = []
    if drop_id is not None:
        drop = next((p for p in roster if p.id == drop_id), None)
        if drop is None:
            raise ValueError(f"{drop_id!r} is not on {team.name}")
        if drop.injured_slot:
            raise ValueError(f"{drop.name} is in an injured-reserve slot: dropping him frees that slot, not a "
                             "roster spot, so it can't make room for a pickup. Pick someone on your active roster.")
        roster.remove(drop)
        released.append(drop)
    roster.append(add)
    teams = [replace(t, roster=roster) if t.id == team_id else t for t in league.teams]
    free_agents = [p for p in league.free_agents if p.id != add_id] + released
    return replace(league, teams=teams, free_agents=free_agents)


def evaluate_add_drop(
    league: League,
    sport: SportModule,
    team_id: str,
    add_id: str,
    drop_id: str | None,
    n_sims: int = 2000,
    seed: int = 0,
    baseline: SeasonOutlook | None = None,
    cache: SampleCache | None = None,
) -> TradeImpact:
    if baseline is None:
        baseline = simulate_season(league, sport, n_sims, seed, cache)
    after_league = execute_add_drop(league, team_id, add_id, drop_id)
    after = simulate_season(after_league, sport, n_sims, seed, cache)
    return TradeImpact(
        team_id, baseline.teams[team_id], after.teams[team_id],
        explanation=tuple(sport.explain(team_id, league, after_league)),
    )


@dataclass(frozen=True)
class PickupSuggestion:
    add: Player
    drop: Player
    impact: TradeImpact
    week_change: float | None = None  # change in the chance to win this week's matchup

    @property
    def score(self) -> float:
        return self.impact.title_odds_change + PLAYOFF_WEIGHT * self.impact.playoff_odds_change

    @property
    def rank(self) -> tuple[float, float]:
        """Order for showing pickups: title odds gained, then the score to break ties."""
        return (self.impact.title_odds_change, self.score)


def find_pickups(
    league: League,
    sport: SportModule,
    team_id: str,
    *,
    n_sims: int = 2000,
    seed: int = 0,
    drops: int = 4,
    shortlist: int = 15,
    top_k: int = 8,
    baseline: SeasonOutlook | None = None,
    cache: SampleCache | None = None,
    progress: Callable[[int, int], None] | None = None,
) -> list[PickupSuggestion]:
    """The free-agent pickups that most raise the team's title and playoff odds.

    Screens every (free agent, droppable player) pair with the fast strength
    estimate, then simulates the best `shortlist` in full.
    """
    team = league.team(team_id)
    moments = {t.id: sport.week_moments(t, league) for t in league.teams}
    base = sport.strength(team, league, moments)

    week = league.current_week
    candidates = drop_candidates(league, sport, team, drops)
    screened = []
    for add in league.free_agents:
        if sport.player_value(add, league) < NO_VALUE:
            continue
        # A kicker or defense pickup replaces the one you have, even if he isn't among the least valuable.
        same = [p for p in team.roster if set(p.positions) & set(add.positions) & set(LIKE_FOR_LIKE)]
        for drop in dict.fromkeys([*candidates, *same]):
            if not can_drop(team, add, drop, lambda p: p.available(week)):
                continue
            after = execute_add_drop(league, team_id, add.id, drop.id)
            mine = sport.week_moments(after.team(team_id), after)
            gain = sport.strength(after.team(team_id), after, {**moments, team_id: mine}) - base
            if gain > 0:
                screened.append((gain, add, drop))
    screened.sort(key=lambda x: x[0], reverse=True)

    # At most two drop options per free agent, so the shortlist covers more players.
    chosen, per_add = [], {}
    for gain, add, drop in screened:
        if per_add.get(add.id, 0) < 2:
            chosen.append((add, drop))
            per_add[add.id] = per_add.get(add.id, 0) + 1
        if len(chosen) >= shortlist:
            break

    if baseline is None or cache is None:
        cache = SampleCache()
        baseline = simulate_season(league, sport, n_sims, seed, cache)
        cache.freeze()

    out = []
    for i, (add, drop) in enumerate(chosen):
        if progress:
            progress(i + 1, len(chosen))
        impact = evaluate_add_drop(league, sport, team_id, add.id, drop.id, n_sims, seed, baseline, cache)
        s = PickupSuggestion(add, drop, impact)
        if s.score > 0:
            out.append(s)

    best: dict[str, PickupSuggestion] = {}
    for s in out:  # best drop for each pickup
        if s.add.id not in best or s.rank > best[s.add.id].rank:
            best[s.add.id] = s
    top = sorted(best.values(), key=lambda s: s.rank, reverse=True)[:top_k]
    return with_week_change(league, sport, team_id, top, seed)


def with_week_change(league: League, sport: SportModule, team_id: str, pickups: list[PickupSuggestion],
                     seed: int = 0) -> list[PickupSuggestion]:
    """The pickups, each with its change in the chance to win this week's matchup."""
    return [replace(s, week_change=week_win_change(league, sport, team_id, s.add, s.drop, seed=seed))
            for s in pickups]
