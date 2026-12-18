"""Who each side of this week's matchup plays: the lineups the week's simulation assumes.

Football: the best lineup by this week's projections in the slots still open, slot by slot, so
the projections add up to the projected score. Slots already filled by a starter whose game is
over show as played, with his points, in the slot the platform says he filled. Platforms that
don't say (an older cache) name him only when that's certain: when every player whose game is
over must have started (as many of them as filled slots, and they fit those slots).
Basketball: every player with the games he has left that count, the simulation's own count
(daily lineups by position, bench players only on days a starter sits).
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

from fantasygm.models import League, Player, Sport
from fantasygm.sports.base import SportModule
from fantasygm.sports.lineup import NON_STARTING, assign_exact, assign_lineup, remaining_slots


@dataclass(frozen=True)
class Spot:
    slot: str | None  # the lineup slot (football starters); None on the bench
    player: Player | None  # None: a slot already played, or one nobody can fill
    projection: float | None = None  # football: projected points this week
    games: int | None = None  # basketball: games left this week that count
    points: float | None = None  # football: what he scored, once his game is over (when the platform says)
    # "start", "bench", "played" (his game is over), "bye", "out", or "empty" (a slot nobody can fill)
    state: str = "start"


@dataclass(frozen=True)
class Side:
    team_id: str
    so_far: float | None  # football: points already scored this week (None before kickoff)
    projected: float | None  # football: so far plus the starters still to play
    starters: list[Spot] = field(default_factory=list)
    bench: list[Spot] = field(default_factory=list)


def week_side(league: League, sport: SportModule, team_id: str) -> Side:
    if league.sport is Sport.FOOTBALL:
        return _football(league, sport, team_id)
    return _basketball(league, sport, team_id)


def _football(league: League, sport: SportModule, team_id: str) -> Side:
    from fantasygm.engine.week import week_started

    week = league.current_week
    team = league.team(team_id)
    progress = league.progress_for(week)
    finished = progress.finished if progress else set()
    used = (progress.slots_used.get(team_id) if progress else None) or {}
    slots = league.scoring.lineup_slots
    started = progress is not None and week_started(league, week)
    so_far = (progress.team_stats.get(team_id) or {}).get("FPTS", 0.0) if started else None

    points = {p.id: pts for p in team.roster
              if p.id not in finished and (pts := sport.week_points(p, week, league)) is not None}
    picked = assign_lineup([(p, points[p.id]) for p in team.roster if p.id in points], remaining_slots(slots, used))
    by_slot: dict[str, list[tuple[Player, float]]] = defaultdict(list)
    for slot, p, pts in picked:
        by_slot[slot].append((p, pts))

    # Leagues cached before these were kept have neither: then fall back to what's certain.
    scored: dict[str, float] = getattr(progress, "player_points", None) or {}
    started: dict[str, str] = getattr(progress, "started", None) or {}
    done = [p for p in team.roster if p.id in finished]
    known: dict[str, list[Player]] = defaultdict(list)  # slot -> the finished starters in it
    if any(p.id in started for p in done):
        for p in done:
            if p.id in started:
                known[started[p.id]].append(p)
    elif done and len(done) == sum(used.values()):
        for slot, p in assign_exact(done, used) or []:
            known[slot].append(p)

    starters = []
    for slot, n in slots.items():
        if slot in NON_STARTING:
            continue
        mine = sorted(by_slot[slot], key=lambda x: -x[1])
        played = min(used.get(slot, 0), n - len(mine))
        names = (known[slot] + [None] * played)[:played]
        starters += [Spot(slot, p, state="played", points=scored.get(p.id) if p else None) for p in names]
        starters += [Spot(slot, p, pts) for p, pts in mine]
        starters += [Spot(slot, None, state="empty")] * (n - played - len(mine))

    starting = {p.id for _, p, _ in picked} | {x.player.id for x in starters if x.player}

    def bench_spot(p: Player) -> Spot:
        if p.id in points:
            return Spot(None, p, points[p.id], state="bench")
        if p.id in finished:
            return Spot(None, p, state="played", points=scored.get(p.id))
        return Spot(None, p, state="out" if not p.available(week) or p.injured_slot else "bye")

    order = {"bench": 0, "played": 1, "bye": 2, "out": 3}
    bench = sorted((bench_spot(p) for p in team.roster if p.id not in starting),
                   key=lambda s: (order[s.state], -(s.projection or 0)))
    projected = (so_far or 0.0) + sum(pts for _, _, pts in picked)
    return Side(team_id, so_far, projected, starters, bench)


def _basketball(league: League, sport: SportModule, team_id: str) -> Side:
    week = league.current_week
    team = league.team(team_id)
    counted = sport.games_counted(team, week, league)  # type: ignore[attr-defined]
    spots = []
    for p in team.roster:
        games = counted.get(p.id)
        state = "out" if not p.available(week) or p.injured_slot else "start" if games else "bench"
        spots.append(Spot(None, p, games=games or 0, state=state))
    spots.sort(key=lambda s: (s.state == "out", -(s.games or 0), s.player.name if s.player else ""))
    return Side(team_id, None, None, [], spots)
