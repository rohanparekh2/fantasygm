"""Filling lineup slots with the best available players. Shared by all sports."""

from __future__ import annotations

from typing import Sequence

from tradesim.models import Player

# Multi-position slots and the positions each accepts. A slot not listed here
# accepts only the position with the same name.
SLOT_ELIGIBILITY: dict[str, frozenset[str]] = {
    # football
    "FLEX": frozenset({"RB", "WR", "TE"}),
    "SUPERFLEX": frozenset({"QB", "RB", "WR", "TE"}),
    "RB/WR": frozenset({"RB", "WR"}),
    "WR/TE": frozenset({"WR", "TE"}),
    # basketball
    "G": frozenset({"PG", "SG"}),
    "F": frozenset({"SF", "PF"}),
    "SG/SF": frozenset({"SG", "SF"}),
    "PF/C": frozenset({"PF", "C"}),
    "G/F": frozenset({"PG", "SG", "SF", "PF"}),
    "F/C": frozenset({"SF", "PF", "C"}),
    "UTIL": frozenset({"PG", "SG", "SF", "PF", "C"}),
}

NON_STARTING = frozenset({"BN", "IR", "IL"})


def starting_slots(slots: dict[str, int]) -> int:
    return sum(n for s, n in slots.items() if s not in NON_STARTING)


def fill_lineup(candidates: Sequence[tuple[Player, float]], slots: dict[str, int]) -> list[tuple[Player, float]]:
    """Choose starters from (player, value) pairs, highest value first.

    Fills single-position slots first, then multi-position slots from most to
    least restrictive. That greedy order is optimal for the usual roster
    setups, where each flexible slot accepts a superset of the positions
    before it.
    """
    pool = sorted(candidates, key=lambda c: c[1], reverse=True)
    order = [s for s in slots if s not in NON_STARTING]
    order.sort(key=lambda s: len(SLOT_ELIGIBILITY.get(s, (s,))))

    used: set[str] = set()
    lineup: list[tuple[Player, float]] = []
    for slot in order:
        eligible = SLOT_ELIGIBILITY.get(slot, frozenset({slot}))
        for _ in range(slots[slot]):
            pick = next(
                (c for c in pool if c[0].id not in used and eligible.intersection(c[0].positions)),
                None,
            )
            if pick is None:
                break
            used.add(pick[0].id)
            lineup.append(pick)
    return lineup
