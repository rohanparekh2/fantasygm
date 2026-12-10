"""Waiver bids (FAAB): what a pickup is worth in budget dollars.

A budget is only worth the pickups it buys before the season ends. Spread evenly, it would buy about
one good pickup a week; a pickup's fair bid is its share of all that: its gain in title odds against
the gains of a typical good pickup (the middle of this week's best) for every week left, playoffs
included. There's no point bidding more than $1 over what the richest rival has left.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from statistics import median

from fantasygm.models import League

TYPICAL_OF = 5  # a typical good pickup: the middle of this many of the week's best


@dataclass(frozen=True)
class FaabBid:
    amount: int  # whole dollars
    fair: float  # before the rival cap
    left: float  # my budget left
    max_rival: float | None  # the most any other team has left
    weeks_left: int
    capped: bool  # the bid is the rival cap, not the fair value


def waiver_weeks_left(league: League) -> int:
    """Weeks a pickup can still help: this one through the last playoff week."""
    last = league.regular_season_weeks + len(league.playoff_weeks())
    return max(last - league.current_week + 1, 1)


def faab_bids(league: League, team_id: str, gains: list[float]) -> list[FaabBid | None]:
    """A bid for each pickup, from its gain in title odds; None in a league without a budget."""
    rules = league.rules
    if rules.faab_budget is None or team_id not in rules.faab_left:
        return [None] * len(gains)
    left = max(rules.faab_left[team_id], 0.0)
    best = sorted((g for g in gains if g > 0), reverse=True)[:TYPICAL_OF]
    typical = median(best) if best else 0.0
    weeks = waiver_weeks_left(league)
    rivals = [v for t, v in rules.faab_left.items() if t != team_id]
    max_rival = max(rivals) if rivals else None
    out = []
    for gain in gains:
        if gain <= 0 or left <= 0:
            fair = 0.0
        elif weeks <= 1 or typical <= 0:
            fair = left  # the last week: the budget buys nothing after it
        else:
            fair = left * gain / (gain + typical * (weeks - 1))
        amount = min(fair, left)
        capped = max_rival is not None and amount > max_rival + 1
        if capped:
            amount = max_rival + 1
        out.append(FaabBid(int(math.floor(amount + 1e-9)), fair, left, max_rival, weeks, capped))
    return out
