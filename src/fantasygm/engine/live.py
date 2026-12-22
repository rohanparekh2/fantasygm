"""Game day: the live chance to win this week's football matchup, as the games are played.

The week's simulation (engine.week) needs whole games, so it counts only players whose games are
over and assumes each side starts its best lineup. On game day what matters is the lineup each
manager actually set, and the points already scored in games still being played. Here:

- Each starter's week is what he has scored so far plus the part of his projection still to come:
  all of it before kickoff, the share of the game left while it's on (from the NFL scoreboard,
  data.nflgames), nothing once it's over. His simulated rest of the game is his whole-game draw
  scaled by that share, so teammates and opponents still move together (sports.nflsim).
- Both sides are simulated in the same NFL weeks with the same seed every time, so the chance to
  win moves between two looks only because something happened on the field.
- **Swing:** for each starter with a game left, the chance to win when the rest of his game goes
  well (his top half of draws) against when it doesn't.
- **Fixes:** changes to my lineup that are still possible (neither player's game has kicked off)
  and raise the chance to win: a starter ruled out or on a bye, an empty slot, or a better bench
  player. The search is start/sit's (engine.startsit), over the slots still open.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field, replace
from datetime import datetime

import numpy as np

from fantasygm.data.nfl import nflverse_team
from fantasygm.data.nflavail import platform_status
from fantasygm.data.nflgames import NflGame
from fantasygm.engine.startsit import _pair, _search
from fantasygm.models import League, LiveWeek, Player
from fantasygm.randomness import RandomSource
from fantasygm.sports.football import FootballModule, fantasy_points
from fantasygm.sports.lineup import NON_STARTING, assign_exact, assign_lineup, remaining_slots

LIVE_SIMS = 10000
FIX_MIN = 0.005  # a fix must raise the chance to win this much, unless it replaces a player who can't score
SWING_MIN = 0.02  # players whose good and bad games differ less than this don't decide anything
SWING_SHOWN = 6
GUESS_LEFT = 0.5  # with no scoreboard: a player with points whose game isn't over is about half done


@dataclass(frozen=True)
class LiveSpot:
    player: Player
    slot: str  # as set: a starting slot, "BN" or "IR"
    state: str  # "pre" (to play), "in" (playing now), "post" (done), "bye" (no game), "out" (ruled out)
    points: float  # scored so far this week
    projection: float  # still to come, on average
    kickoff: datetime | None = None
    game: str | None = None  # "KC 17-10 DEN · Q3 4:12"
    status: str | None = None  # injury status
    good: float | None = None  # my chance to win if the rest of his game goes well (top half of his draws)
    bad: float | None = None  # and if it doesn't

    @property
    def locked(self) -> bool:
        """His game has kicked off: he can't be moved in or out of the lineup."""
        return self.state in ("in", "post")


@dataclass
class LiveSide:
    team_id: str
    points: float  # starters' points so far
    projected: float  # expected final score
    low: float  # 10th and 90th percentiles of the final score
    high: float
    starters: list[LiveSpot] = field(default_factory=list)
    bench: list[LiveSpot] = field(default_factory=list)
    playing: int = 0  # starters in games now
    to_play: int = 0  # starters whose games haven't started


@dataclass(frozen=True)
class LiveFix:
    start: Player
    sit: Player | None  # None: the slot is empty
    slot: str
    win_change: float
    reason: str
    deadline: datetime | None  # the earlier kickoff of the two: after it the change can't be made


@dataclass
class LiveMatchup:
    week: int
    team_id: str
    opponent_id: str | None  # None: no game this week (a bye)
    kind: str | None  # "regular", "playoff" or "consolation"
    status: str  # "pre" (nothing has kicked off), "live" (some played, some to go) or "final"
    on_now: bool  # one of the starters is playing right now
    win: float | None
    tie: float | None
    mine: LiveSide
    theirs: LiveSide | None
    fixes: list[LiveFix] = field(default_factory=list)
    swing: list[tuple[str, LiveSpot]] = field(default_factory=list)  # (team id, player), the biggest first
    next_kickoff: datetime | None = None
    lineups_as_set: bool = True  # False: the platform didn't say, so each side's best lineup is assumed
    n_sims: int = LIVE_SIMS


def _lineup(league: League, sport: FootballModule, team_id: str, live: LiveWeek | None) -> tuple[dict[str, str], bool]:
    """Player id -> slot for the team: as set on the platform, or its best lineup by projection."""
    team = league.team(team_id)
    if live is not None and team_id in live.lineups:
        as_set = live.lineups[team_id]
        return {p.id: as_set.get(p.id, "IR" if p.injured_slot else "BN") for p in team.roster}, True
    # Starters whose games are over stay where the platform says they played; the best of the rest fill
    # the slots still open.
    week = league.current_week
    progress = league.progress_for(week)
    done = progress.finished if progress else set()
    out = {p.id: ("IR" if p.injured_slot else "BN") for p in team.roster}
    if progress is not None:
        out.update({pid: slot for pid, slot in progress.started.items() if pid in out})
    open_slots = remaining_slots(league.scoring.lineup_slots, progress.slots_used.get(team_id) if progress else None)
    picked = assign_lineup([(p, pts) for p in team.roster if p.id not in done
                            and (pts := sport.week_points(p, week, league)) is not None], open_slots)
    out.update({p.id: slot for slot, p, _ in picked})
    return out, False


def _spot(p: Player, slot: str, league: League, sport: FootballModule, games: dict[str, NflGame],
          live: LiveWeek | None) -> tuple[LiveSpot, float]:
    """The player's spot now, and the share of his whole-game projection still to come."""
    week = league.current_week
    progress = league.progress_for(week)
    points = (live.points.get(p.id) if live else None)
    if points is None and progress is not None:
        points = progress.player_points.get(p.id)
    points = float(points or 0.0)
    status = (live.status.get(p.id) if live else None) or p.injury_status
    stats = sport.projections.week(p, week) if p.available(week) else None
    base = fantasy_points(stats, league.scoring) if stats is not None else None

    g = games.get(nflverse_team(p.pro_team)) if p.pro_team else None
    if g is not None:
        state, left, kickoff, line = g.state, g.left, g.kickoff, g.line
    elif games:  # the scoreboard has the week, and his team isn't playing
        state, left, kickoff, line = "bye", 0.0, None, None
    elif progress is not None and p.id in progress.finished:
        state, left, kickoff, line = "post", 0.0, None, None
    elif points:
        state, left, kickoff, line = "in", GUESS_LEFT, None, None
    else:
        state, left, kickoff, line = ("pre", 1.0, None, None) if base is not None else ("bye", 0.0, None, None)

    ruled_out = platform_status(status) == "Out" or not p.available(week) or (base is not None and base <= 0)
    if state in ("pre", "in") and (base is None or ruled_out):
        left = 0.0
        if state == "pre":
            state = "out" if ruled_out else "bye"
    share = left if base else 0.0
    return LiveSpot(p, slot, state, points, (base or 0.0) * share, kickoff, line, status), share


def _side_spots(league, sport, team_id, games, live) -> tuple[list[LiveSpot], list[LiveSpot], dict[str, float], bool]:
    lineup, as_set = _lineup(league, sport, team_id, live)
    order = {s: i for i, s in enumerate(league.scoring.lineup_slots)}
    starters, bench, shares = [], [], {}
    for p in league.team(team_id).roster:
        spot, share = _spot(p, lineup.get(p.id, "BN"), league, sport, games, live)
        shares[p.id] = share
        (bench if spot.slot in NON_STARTING else starters).append(spot)
    starters.sort(key=lambda s: order.get(s.slot, 99))
    rank = {"in": 0, "pre": 1, "post": 2, "out": 3, "bye": 4}
    bench.sort(key=lambda s: (s.slot == "IR", rank.get(s.state, 5), -(s.points + s.projection)))
    return starters, bench, shares, as_set


def live_matchup(league: League, sport: FootballModule, team_id: str, games: dict[str, NflGame],
                 live: LiveWeek | None, n_sims: int = LIVE_SIMS, seed: int | None = None) -> LiveMatchup:
    week = league.current_week
    seed = week if seed is None else seed
    m = league.matchup_for(team_id, week)
    opp_id = None if m is None else (m.team_b if m.team_a == team_id else m.team_a)

    my_starters, my_bench, my_shares, as_set = _side_spots(league, sport, team_id, games, live)
    if opp_id is not None:
        their_starters, their_bench, their_shares, their_set = _side_spots(league, sport, opp_id, games, live)
        as_set = as_set and their_set
    else:
        their_starters, their_bench, their_shares = [], [], {}

    # Everyone who might still score for either side: the starters, and my bench for fixes.
    shares = {**my_shares, **their_shares}
    pool = [s.player for s in my_starters + my_bench + their_starters if shares.get(s.player.id, 0.0) > 0]
    draws = sport.player_draws(pool, week, league, RandomSource(seed), n_sims)
    rest = {pid: d * shares[pid] for pid, d in draws.items() if shares.get(pid, 0.0) > 0}
    zero = np.zeros(n_sims)

    def total(spots: list[LiveSpot]) -> np.ndarray:
        return sum((s.points + rest.get(s.player.id, zero) for s in spots), zero.copy())

    mine_total = total(my_starters)
    theirs_total = total(their_starters) if opp_id is not None else None

    def chance(mine: np.ndarray) -> float:
        return float(np.mean(mine > theirs_total) + 0.5 * np.mean(mine == theirs_total))

    win = tie = None
    swing: list[tuple[str, LiveSpot]] = []
    if theirs_total is not None:
        win = chance(mine_total)
        tie = float(np.mean(mine_total == theirs_total))
        won = (mine_total > theirs_total) + 0.5 * (mine_total == theirs_total)

        def judged(tid: str, spots: list[LiveSpot]) -> list[LiveSpot]:
            out = []
            for s in spots:
                d = rest.get(s.player.id)
                if d is None or np.ptp(d) == 0:
                    out.append(s)
                    continue
                order = np.argsort(d, kind="stable")
                top = np.zeros(n_sims, dtype=bool)
                top[order[n_sims // 2:]] = True
                s = replace(s, good=float(won[top].mean()), bad=float(won[~top].mean()))
                out.append(s)
                if abs(s.good - s.bad) >= SWING_MIN:
                    swing.append((tid, s))
            return out

        my_starters = judged(team_id, my_starters)
        their_starters = judged(opp_id, their_starters)
        swing.sort(key=lambda x: -abs(x[1].good - x[1].bad))
        swing = swing[:SWING_SHOWN]

    def side(tid, starters, bench, t) -> LiveSide:
        return LiveSide(tid, round(sum(s.points for s in starters), 2), float(np.mean(t)),
                        float(np.percentile(t, 10)), float(np.percentile(t, 90)), starters, bench,
                        sum(s.state == "in" for s in starters), sum(s.state == "pre" for s in starters))

    mine = side(team_id, my_starters, my_bench, mine_total)
    theirs = side(opp_id, their_starters, their_bench, theirs_total) if opp_id is not None else None
    everyone = my_starters + their_starters
    on_now = any(s.state == "in" for s in everyone)
    to_go = any(s.state in ("pre", "in") for s in everyone)
    started = any(s.state in ("in", "post") for s in everyone)
    status = "final" if started and not to_go else "live" if started else "pre"
    kicks = [s.kickoff for s in everyone if s.state == "pre" and s.kickoff is not None]

    fixes = []
    if theirs_total is not None and status != "final":
        fixes = _fixes(league, my_starters, my_bench, rest, theirs_total, n_sims)
    return LiveMatchup(week, team_id, opp_id, m.kind if m else None, status, on_now, win, tie, mine, theirs,
                       fixes, swing, min(kicks) if kicks else None, as_set, n_sims)


def _fixes(league: League, starters: list[LiveSpot], bench: list[LiveSpot], rest: dict[str, np.ndarray],
           theirs: np.ndarray, n: int) -> list[LiveFix]:
    """Lineup changes still possible that raise my chance to win."""
    slots = {s: k for s, k in league.scoring.lineup_slots.items() if s not in NON_STARTING}
    locked = [s for s in starters if s.locked]
    open_slots = remaining_slots(slots, Counter(s.slot for s in locked))
    spots = {s.player.id: s for s in starters + bench if not s.locked and s.slot != "IR" and not s.player.injured_slot}
    by_id = {pid: s.player for pid, s in spots.items()}
    current = frozenset(s.player.id for s in starters if s.player.id in spots)
    candidates = sorted(pid for pid, s in spots.items() if s.projection > 0 or pid in current)
    base = sum((s.points + rest.get(s.player.id, 0.0) for s in locked), np.zeros(n))

    def score(ids) -> float:
        mine = base + sum((rest.get(pid, 0.0) for pid in ids), np.zeros(n))
        return float(np.mean(mine > theirs) + 0.5 * np.mean(mine == theirs))

    def feasible(ids) -> bool:
        return assign_exact([by_id[pid] for pid in ids], open_slots) is not None

    start = current if feasible(current) else frozenset()
    # Fill empty slots first: the search swaps one player for another, it never adds one.
    size = sum(open_slots.values())
    while len(start) < size:
        adds = [(score(start | {pid}), pid) for pid in candidates
                if pid not in start and spots[pid].projection > 0 and feasible(start | {pid})]
        if not adds:
            break
        start = start | {max(adds)[1]}
    best = _search(start, candidates, score, feasible)
    if best == current:
        return []

    now = score(current)
    placed = {p.id: slot for slot, p in (assign_exact([by_id[x] for x in best], open_slots) or [])}
    ins, outs = best - current, current - best
    pairs = _pair(ins, outs, by_id, open_slots)
    paired = {a for a, _ in pairs}
    pairs += [(a, None) for a in sorted(ins - paired)]
    out = []
    for a, b in pairs:
        trial = (current - {b}) | {a} if b else current | {a}
        change = score(trial) - now if feasible(trial) else score(best) - now
        sa, sb = spots[a], spots.get(b) if b else None
        dead = sb is None or sb.projection <= 0
        if change < FIX_MIN and not dead:
            continue
        if sb is None:
            reason = f"Your {placed.get(a, 'lineup')} spot is empty."
        elif sb.state == "out":
            label = platform_status(sb.status)
            reason = f"{sb.player.name} is ruled out." if label in (None, "Out") else f"{sb.player.name} is {label.lower()}."
        elif sb.state == "bye":
            reason = f"{sb.player.name} has no game this week."
        else:
            reason = f"{sa.player.name} projects {sa.projection:.1f}, {sb.player.name} {sb.projection:.1f}."
        kicks = [k for k in (sa.kickoff, sb.kickoff if sb else None) if k is not None]
        out.append(LiveFix(sa.player, sb.player if sb else None, sb.slot if sb else placed.get(a, ""),
                           change, reason, min(kicks) if kicks else None))
    out.sort(key=lambda f: -f.win_change)
    return out
