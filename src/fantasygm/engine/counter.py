"""Counteroffers: small changes to a trade that get the other team to yes.

A deal the other team would likely turn down (it costs them projected wins) is changed by one or two
players: add one of mine, take one of mine out, ask for one more or one fewer of theirs, or swap one
player for another on either side. Every version that keeps at least one of the players I asked for
is screened with the fast strength estimate; the most promising are simulated in full, and those the
other team comes out about even on (in projected wins) and that still raise my title odds are kept,
most title odds first.
"""

from __future__ import annotations

from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass
from typing import Callable

from fantasygm.engine.search import TradeSuggestion
from fantasygm.engine.simulator import SampleCache, SeasonOutlook
from fantasygm.engine.trades import evaluate_trade, execute_trade
from fantasygm.models import League, Player, Sport, Trade
from fantasygm.sports.base import SportModule

# A change in projected wins a manager reads as "about even" (as the trade verdict in the app does).
EVEN_WINS = {Sport.BASKETBALL: 0.5, Sport.FOOTBALL: 0.15}

STEPS = 2  # players changed, at most
MAX_SIDE = 3  # players on a side, at most
SIMULATE = 10  # versions simulated in full
TOP = 3


@dataclass(frozen=True)
class Counteroffer:
    suggestion: TradeSuggestion
    give_added: tuple[Player, ...]  # mine, now in the deal
    give_removed: tuple[Player, ...]  # mine, now kept
    get_added: tuple[Player, ...]  # theirs, now asked for
    get_removed: tuple[Player, ...]  # theirs, no longer asked for


def _neighbors(give: frozenset[str], get: frozenset[str], mine: list[str], theirs: list[str]):
    """Deals one player away from (give, get): one added to or taken off either side."""
    for p in mine:
        side = give - {p} if p in give else give | {p}
        if len(side) <= MAX_SIDE:
            yield side, get
    for p in theirs:
        side = get - {p} if p in get else get | {p}
        if len(side) <= MAX_SIDE:
            yield give, side


def counteroffers(
    league: League, sport: SportModule, my_team_id: str, partner_id: str, give: list[str], get: list[str], *,
    n_sims: int = 2000, seed: int = 0, baseline: SeasonOutlook | None = None, cache: SampleCache | None = None,
    progress: Callable[[int, int], None] | None = None, lock: AbstractContextManager = nullcontext(),
    even: float = 0.0,
) -> list[Counteroffer]:
    """Up to three changed versions of the deal that the partner would likely accept and that help me.

    The partner is taken to accept a deal that costs them no more than `even` projected wins.

    Pass a `baseline` run with its frozen `cache` (same n_sims and seed) to skip simulating it again.
    `lock` is held while screening and while simulating each version.
    """
    give0, get0 = frozenset(give), frozenset(get)
    with lock:
        me, partner = league.team(my_team_id), league.team(partner_id)
        by_id = {p.id: p for p in league.all_players}
        mine = [p.id for p in me.roster]
        theirs = [p.id for p in partner.roster]

        # Every deal within STEPS players of the original that still gets me one of the players I asked for.
        seen = {(give0, get0)}
        frontier = [(give0, get0)]
        for _ in range(STEPS):
            frontier = list(dict.fromkeys(n for g, t in frontier for n in _neighbors(g, t, mine, theirs) if n not in seen))
            seen.update(frontier)
        deals = [(g, t) for g, t in seen if (g, t) != (give0, get0) and g and (not get0 or t & get0)]

        moments = {t.id: sport.week_moments(t, league) for t in league.teams}
        base = {tid: sport.strength(league.team(tid), league, moments) for tid in (my_team_id, partner_id)}
        screened = []
        for g, t in deals:
            trade = Trade.two_team(my_team_id, sorted(g), partner_id, sorted(t))
            try:
                after, _ = execute_trade(league, trade, sport)
            except ValueError:  # an illegal roster
                continue
            after_moments = {**moments, **{tid: sport.week_moments(after.team(tid), after)
                                           for tid in (my_team_id, partner_id)}}
            gain = sport.strength(after.team(my_team_id), after, after_moments) - base[my_team_id]
            loss = sport.strength(after.team(partner_id), after, after_moments) - base[partner_id]
            if gain > 0:
                size = len(g ^ give0) + len(t ^ get0)
                screened.append((loss >= 0, -size, gain if loss >= 0 else loss, trade, g, t))
        # Versions that look fine for both sides first: the smallest change, then the most help to me.
        # Then the ones that come closest for them, since the simulation has the final say.
        screened.sort(key=lambda x: x[:3], reverse=True)

    shortlist = screened[:SIMULATE]
    out = []
    for i, (*_, trade, g, t) in enumerate(shortlist):
        if progress:
            progress(i + 1, len(shortlist))
        with lock:
            impacts = evaluate_trade(league, sport, trade, n_sims, seed, baseline=baseline, cache=cache)
        s = TradeSuggestion(trade, impacts, my_team_id)
        if s.partner.expected_wins_change >= -even and s.mine.title_odds_change > 0:
            def players(ids: frozenset[str]) -> tuple[Player, ...]:
                return tuple(by_id[x] for x in sorted(ids))
            out.append(Counteroffer(s, players(g - give0), players(give0 - g), players(t - get0), players(get0 - t)))
    out.sort(key=lambda c: c.suggestion.rank, reverse=True)
    return out[:TOP]
