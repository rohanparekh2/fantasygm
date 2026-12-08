"""Searching the league for trades that help you and that the other side would accept.

Three stages, from cheap to expensive:
  1. Enumerate 1-for-1 up to N-for-N deals with every other team, skipping
     ones the other manager would see as lopsided against them by player value.
  2. Screen the rest with a fast analytic estimate of each team's weekly
     strength (expected wins against the average opponent). Keep deals that
     raise my strength without lowering the partner's.
  3. Simulate the shortlist in full and keep trades where the partner's
     simulated outlook doesn't get worse. Rank by my change in title odds
     (plus a smaller weight on playoff odds).
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Callable

from fantasygm.engine.simulator import SampleCache, SeasonOutlook, simulate_season
from fantasygm.engine.trades import TradeImpact, evaluate_trade, execute_trade
from fantasygm.models import League, Player, Trade
from fantasygm.sports.base import SportModule

PLAYOFF_WEIGHT = 0.25


@dataclass(frozen=True)
class Candidate:
    trade: Trade
    my_strength_change: float
    partner_strength_change: float


@dataclass(frozen=True)
class TradeSuggestion:
    trade: Trade
    impacts: dict[str, TradeImpact]
    my_team_id: str

    @property
    def mine(self) -> TradeImpact:
        return self.impacts[self.my_team_id]

    @property
    def score(self) -> float:
        """Title odds gained, plus a quarter-weight on playoff odds, which matter more for long shots."""
        return self.mine.title_odds_change + PLAYOFF_WEIGHT * self.mine.playoff_odds_change

    @property
    def partner(self) -> TradeImpact:
        return next(i for tid, i in self.impacts.items() if tid != self.my_team_id)


def _value_spread(players: list[Player], sport: SportModule, league: League) -> float:
    values = sorted(sport.player_value(p, league) for p in players)
    return values[-1] - values[0] if len(values) > 1 else 1.0


def screen_trades(
    league: League,
    sport: SportModule,
    my_team_id: str,
    *,
    max_players_per_side: int = 2,
    partner_ids: list[str] | None = None,
    partner_targets: int = 8,
    value_tolerance: float = 0.15,
) -> list[Candidate]:
    """Stages 1 and 2: every plausible deal, scored with the fast strength estimate.

    `partner_targets` limits what I ask for to each partner's most valuable
    players. `value_tolerance` (as a fraction of the league's spread in player
    value) is how much perceived value a partner will give up.
    """
    me = league.team(my_team_id)
    partners = [t for t in league.teams if t.id != my_team_id and (partner_ids is None or t.id in partner_ids)]
    value = {p.id: sport.player_value(p, league) for p in league.all_players}
    tolerance = value_tolerance * _value_spread(league.all_players, sport, league)

    moments = {t.id: sport.week_moments(t, league) for t in league.teams}
    base_strength = {t.id: sport.strength(t, league, moments) for t in league.teams}

    gives = [c for k in range(1, max_players_per_side + 1) for c in combinations(me.roster, k)]
    candidates: list[Candidate] = []
    for partner in partners:
        targets = sorted(partner.roster, key=lambda p: value[p.id], reverse=True)[:partner_targets]
        gets = [c for k in range(1, max_players_per_side + 1) for c in combinations(targets, k)]
        for give in gives:
            give_value = sum(value[p.id] for p in give)
            for get in gets:
                # The partner judges by player value: skip deals clearly lopsided against them.
                if give_value - sum(value[p.id] for p in get) < -tolerance:
                    continue
                trade = Trade.two_team(me.id, [p.id for p in give], partner.id, [p.id for p in get])
                after, _ = execute_trade(league, trade, sport)
                after_moments = dict(moments)
                for tid in (me.id, partner.id):
                    after_moments[tid] = sport.week_moments(after.team(tid), after)
                mine = sport.strength(after.team(me.id), after, after_moments) - base_strength[me.id]
                theirs = sport.strength(after.team(partner.id), after, after_moments) - base_strength[partner.id]
                if mine > 0 and theirs >= 0:
                    candidates.append(Candidate(trade, mine, theirs))

    candidates.sort(key=lambda c: c.my_strength_change, reverse=True)
    return candidates


def find_trades(
    league: League,
    sport: SportModule,
    my_team_id: str,
    *,
    max_players_per_side: int = 2,
    partner_ids: list[str] | None = None,
    shortlist: int = 30,
    top_k: int = 10,
    min_partner_title_change: float = 0.0,
    n_sims: int = 1000,
    seed: int = 0,
    progress: Callable[[int, int], None] | None = None,
    baseline: SeasonOutlook | None = None,
    cache: SampleCache | None = None,
) -> list[TradeSuggestion]:
    """Find trades that raise my title odds while leaving the partner no worse off.

    The partner must not lose expected wins (what a manager sees when judging
    a trade) or title odds beyond `min_partner_title_change`. `progress(i, n)`
    is called as each shortlisted trade is simulated. Pass a `baseline` run
    with its frozen `cache` (same n_sims and seed) to skip simulating it again.
    """
    candidates = screen_trades(
        league, sport, my_team_id, max_players_per_side=max_players_per_side, partner_ids=partner_ids
    )
    # Keep the shortlist varied: at most a few deals per partner.
    per_partner: dict[str, int] = {}
    chosen: list[Candidate] = []
    for c in candidates:
        partner = next(t for t in c.trade.team_ids if t != my_team_id)
        if per_partner.get(partner, 0) < max(3, shortlist // 4):
            chosen.append(c)
            per_partner[partner] = per_partner.get(partner, 0) + 1
        if len(chosen) >= shortlist:
            break

    if baseline is None or cache is None:
        cache = SampleCache()
        baseline = simulate_season(league, sport, n_sims, seed, cache)
        cache.freeze()

    suggestions = []
    for i, c in enumerate(chosen):
        if progress:
            progress(i + 1, len(chosen))
        impacts = evaluate_trade(league, sport, c.trade, n_sims, seed, baseline=baseline, cache=cache)
        s = TradeSuggestion(c.trade, impacts, my_team_id)
        if (
            s.score > 0
            and s.partner.expected_wins_change >= 0
            and s.partner.title_odds_change >= min_partner_title_change
        ):
            suggestions.append(s)

    suggestions.sort(key=lambda s: (s.score, -len(s.trade.moves)), reverse=True)
    return _drop_padded(suggestions)[:top_k]


def _drop_padded(suggestions: list[TradeSuggestion], tolerance: float = 0.005) -> list[TradeSuggestion]:
    """Drop trades that are a simpler suggestion plus extra players that add nothing for me."""
    def moves(s: TradeSuggestion) -> set:
        return set(s.trade.moves)

    return [
        s for s in suggestions
        if not any(
            moves(o) < moves(s) and o.score >= s.score - tolerance
            for o in suggestions
        )
    ]
