"""Filling lineup slots with the best available players. Shared by all sports."""

from __future__ import annotations

from typing import Sequence

from fantasygm.models import Player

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

NON_STARTING = frozenset({"BN", "IR", "IL", "TAXI"})


def starting_slots(slots: dict[str, int]) -> int:
    return sum(n for s, n in slots.items() if s not in NON_STARTING)


def assign_lineup(
    candidates: Sequence[tuple[Player, float]], slots: dict[str, int]
) -> list[tuple[str, Player, float]]:
    """Choose starters from (player, value) pairs: (slot, player, value) for each.

    Players are taken in order of value, each kept if everyone chosen can still be placed (found
    by augmenting paths, which may shuffle earlier players between slots). Sets of players who can
    start together form a transversal matroid, so this greedy pick is the most valuable lineup
    possible. A slot-by-slot fill can't promise that: it can strand a player when an earlier pick
    took the one slot he fits.
    """
    pool = sorted(candidates, key=lambda c: c[1], reverse=True)
    open_slots = [s for s, n in slots.items() if s not in NON_STARTING for _ in range(n)]
    players: list[Player] = []
    values: list[float] = []
    holder: dict[int, int] = {}
    for player, value in pool:
        if len(players) == len(open_slots):
            break
        players.append(player)
        if _place(len(players) - 1, players, open_slots, holder, set()):
            values.append(value)
        else:
            players.pop()
    return [(open_slots[j], players[i], values[i]) for j, i in sorted(holder.items())]


_ELIGIBLE: dict[tuple[str, tuple[str, ...]], bool] = {}  # (slot, positions) -> fits; a few dozen kinds


def _eligible(p: Player, slot: str) -> bool:
    key = (slot, p.positions)
    try:
        return _ELIGIBLE[key]
    except KeyError:
        fits = _ELIGIBLE[key] = not SLOT_ELIGIBILITY.get(slot, frozenset({slot})).isdisjoint(p.positions)
        return fits
    except TypeError:  # positions given as a list
        return not SLOT_ELIGIBILITY.get(slot, frozenset({slot})).isdisjoint(p.positions)


def _place(i: int, players: Sequence[Player], open_slots: list[str], holder: dict[int, int], seen: set[int]) -> bool:
    """Find player i a slot, moving placed players along an augmenting path if needed."""
    for j, slot in enumerate(open_slots):
        if j in seen or not _eligible(players[i], slot):
            continue
        seen.add(j)
        if j not in holder or _place(holder[j], players, open_slots, holder, seen):
            holder[j] = i
            return True
    return False


def fill_lineup(candidates: Sequence[tuple[Player, float]], slots: dict[str, int]) -> list[tuple[Player, float]]:
    """The starters `assign_lineup` picks, as (player, value) pairs."""
    return [(p, v) for _, p, v in assign_lineup(candidates, slots)]


def remaining_slots(slots: dict[str, int], used: dict[str, int] | None) -> dict[str, int]:
    """Lineup slots still open after `used` ones are filled."""
    if not used:
        return slots
    return {s: max(n - used.get(s, 0), 0) for s, n in slots.items()}


def assign_exact(players: Sequence[Player], slots: dict[str, int]) -> list[tuple[str, Player]] | None:
    """Put every one of `players` in a starting slot, or None if they can't all start together."""
    open_slots = [s for s, n in slots.items() if s not in NON_STARTING for _ in range(n)]
    if len(players) > len(open_slots):
        return None
    holder: dict[int, int] = {}
    for i in range(len(players)):
        if not _place(i, players, open_slots, holder, set()):
            return None
    return [(open_slots[j], players[i]) for j, i in sorted(holder.items())]
