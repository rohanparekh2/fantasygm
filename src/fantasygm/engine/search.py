"""Searching the league for trades that help you and that the other side would accept.

Three stages, from cheap to expensive:
  1. Enumerate 1-for-1 up to N-for-N deals with every other team, skipping
     ones the other manager would see as lopsided against them by player value.
  2. Screen the rest with a fast analytic estimate of each team's weekly
     strength (expected wins against the average opponent). Keep deals that
     raise my strength without lowering the partner's.
  3. Simulate the shortlist in full and keep trades where the partner's
     expected wins don't drop (and, with protect_partner_title, nor their title
     odds). Rank by my change in title odds. A deal qualifies on title odds plus a
     smaller weight on playoff odds, so one that only helps my playoff odds still shows.

Title odds are zero-sum among contenders, so late in a season nearly every deal
that helps me costs a contending partner some. Managers judge trades by projected
points, not title odds, so by default such deals are kept and their cost shown.
"""

from __future__ import annotations

import time
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass, replace
from itertools import combinations
from typing import Callable

from fantasygm.engine.simulator import SampleCache, SeasonOutlook, simulate_season
from fantasygm.engine.streaming import trade_week_change
from fantasygm.engine.trades import TradeImpact, evaluate_trade, execute_trade
from fantasygm.models import League, Player, Trade
from fantasygm.sports.base import SportModule

PLAYOFF_WEIGHT = 0.25
# Smallest score worth suggesting. A trade simulated 2,000 times with the same draws as the baseline
# still moves title odds by a few tenths of a point on noise alone (a handful of seasons flipping).
MIN_SCORE = 0.005
# Shortlisted deals that ask for the same players: the screen can't tell the throw-ins apart, so
# simulating more than a couple of them spends the shortlist on near-copies.
PER_TARGET = 2
# How long screening holds the league's lock before pausing so a waiting request can take it.
YIELD_EVERY = 0.02


@dataclass(frozen=True)
class Candidate:
    trade: Trade
    my_strength_change: float
    partner_strength_change: float
    give_value: float = 0.0  # what I send, by player value


@dataclass(frozen=True)
class TradeSuggestion:
    trade: Trade
    impacts: dict[str, TradeImpact]
    my_team_id: str
    week_change: float | None = None  # change in my chance to win this week's matchup

    @property
    def mine(self) -> TradeImpact:
        return self.impacts[self.my_team_id]

    @property
    def score(self) -> float:
        """Title odds gained, plus a quarter-weight on playoff odds, which matter more for long shots."""
        return self.mine.title_odds_change + PLAYOFF_WEIGHT * self.mine.playoff_odds_change

    @property
    def rank(self) -> tuple[float, float]:
        """Order for showing trades: title odds gained, then the score to break ties."""
        return (self.mine.title_odds_change, self.score)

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
    lock: AbstractContextManager = nullcontext(),
) -> list[Candidate]:
    """Stages 1 and 2: every plausible deal, scored with the fast strength estimate.

    `partner_targets` limits what I ask for to each partner's most valuable
    players. `value_tolerance` (as a fraction of the league's spread in player
    value) is how much perceived value a partner will give up. `lock` is held a piece at a time (the
    setup, then each package of mine against one partner) and let go in between, so a request waiting
    on the league (a chat question, a page) doesn't sit behind the whole screen.
    """
    with lock:
        me = league.team(my_team_id)
        partners = [t for t in league.teams if t.id != my_team_id and (partner_ids is None or t.id in partner_ids)]
        value = {p.id: sport.player_value(p, league) for p in league.all_players}
        tolerance = value_tolerance * _value_spread(league.all_players, sport, league)
        moments = {t.id: sport.week_moments(t, league) for t in league.teams}
        base_strength = {t.id: sport.strength(t, league, moments) for t in league.teams}

    gives = [c for k in range(1, max_players_per_side + 1) for c in combinations(me.roster, k)]
    candidates: list[Candidate] = []
    yielded = time.monotonic()
    for partner in partners:
        targets = sorted(partner.roster, key=lambda p: value[p.id], reverse=True)[:partner_targets]
        gets = [c for k in range(1, max_players_per_side + 1) for c in combinations(targets, k)]
        for give in gives:
            give_value = sum(value[p.id] for p in give)
            if time.monotonic() - yielded > YIELD_EVERY:  # let a request waiting on the lock take it
                time.sleep(0.001)
                yielded = time.monotonic()
            with lock:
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
                        candidates.append(Candidate(trade, mine, theirs, give_value))

    # Best for me first; on a tie (throw-ins that don't start), the one that sends the least away.
    candidates.sort(key=lambda c: (-c.my_strength_change, c.give_value))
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
    protect_partner_title: bool = False,
    min_score: float = MIN_SCORE,
    n_sims: int = 1000,
    seed: int = 0,
    progress: Callable[[int, int], None] | None = None,
    baseline: SeasonOutlook | None = None,
    cache: SampleCache | None = None,
    lock: AbstractContextManager = nullcontext(),
    screened: list[Candidate] | None = None,
    known: dict | None = None,
) -> list[TradeSuggestion]:
    """Find trades that raise my title odds and that the partner would likely accept.

    The partner must not lose projected lineup strength (in the screen) or
    expected wins (simulated): what a manager sees when judging a trade. With
    `protect_partner_title`, they must not lose title odds either. `progress(i, n)`
    is called as each shortlisted trade is simulated. Pass a `baseline` run
    with its frozen `cache` (same n_sims and seed) to skip simulating it again. `lock` is held
    while screening and while simulating each trade, and let go in between, so other work on the
    same league can run during a long search.

    `screened` is screen_trades' result for this team and max_players_per_side, when already known (it
    is filtered to partner_ids here). `known` keeps each simulated trade's impacts, by (trade, n_sims,
    seed), for later searches with the same baseline: pass the same dict only with the same league.
    """
    if screened is None:
        screened = screen_trades(
            league, sport, my_team_id, max_players_per_side=max_players_per_side, partner_ids=partner_ids, lock=lock
        )
    candidates = [c for c in screened if partner_ids is None or any(t in partner_ids for t in c.trade.team_ids)]
    # Keep the shortlist varied: at most a few deals per partner, and per set of players I'd get.
    per_partner: dict[str, int] = {}
    per_target: dict[frozenset[str], int] = {}
    chosen: list[Candidate] = []
    for c in candidates:
        partner = next(t for t in c.trade.team_ids if t != my_team_id)
        target = frozenset(m.player_id for m in c.trade.moves if m.to_team == my_team_id)
        if per_partner.get(partner, 0) < max(3, shortlist // 4) and per_target.get(target, 0) < PER_TARGET:
            chosen.append(c)
            per_partner[partner] = per_partner.get(partner, 0) + 1
            per_target[target] = per_target.get(target, 0) + 1
        if len(chosen) >= shortlist:
            break

    if baseline is None or cache is None:
        with lock:
            cache = SampleCache()
            baseline = simulate_season(league, sport, n_sims, seed, cache)
            cache.freeze()

    suggestions = []
    for i, c in enumerate(chosen):
        if progress:
            progress(i + 1, len(chosen))
        key = (c.trade, n_sims, seed)
        impacts = known.get(key) if known is not None else None
        if impacts is None:
            time.sleep(0.002)  # let a request waiting on the lock take it
            with lock:
                # Checked again: a search running alongside (the page's and the chat's) may have just done it.
                impacts = known.get(key) if known is not None else None
                if impacts is None:
                    impacts = evaluate_trade(league, sport, c.trade, n_sims, seed, baseline=baseline, cache=cache)
                    if known is not None:
                        if len(known) > 5000:
                            known.clear()
                        known[key] = impacts
        s = TradeSuggestion(c.trade, impacts, my_team_id)
        if (
            s.score >= min_score
            and s.partner.expected_wins_change >= 0
            and (not protect_partner_title or s.partner.title_odds_change >= 0)
        ):
            suggestions.append(s)

    players = {p.id: p for p in league.all_players}

    def sent_value(s: TradeSuggestion) -> float:
        return sum(sport.player_value(players[m.player_id], league) for m in s.trade.moves if m.from_team == my_team_id)

    # Most title odds first; on a tie, the score, then fewer players, then the deal that sends less away.
    suggestions.sort(key=lambda s: (-s.rank[0], -s.rank[1], len(s.trade.moves), sent_value(s)))
    top = _one_per_target(_drop_padded(suggestions), my_team_id)[:top_k]
    with lock:
        return with_week_change(league, sport, top, seed)


def with_week_change(league: League, sport: SportModule, suggestions: list[TradeSuggestion],
                     seed: int = 0) -> list[TradeSuggestion]:
    """The trades, each with its change in my chance to win this week's matchup."""
    return [replace(s, week_change=trade_week_change(league, execute_trade(league, s.trade, sport)[0], sport,
                                                     s.my_team_id, seed=seed))
            for s in suggestions]


def _one_per_target(suggestions: list[TradeSuggestion], my_team_id: str) -> list[TradeSuggestion]:
    """Keep the best deal for each set of players I'd get: the others differ only in a throw-in."""
    seen: set[frozenset[str]] = set()
    out = []
    for s in suggestions:
        target = frozenset(m.player_id for m in s.trade.moves if m.to_team == my_team_id)
        if target not in seen:
            seen.add(target)
            out.append(s)
    return out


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
