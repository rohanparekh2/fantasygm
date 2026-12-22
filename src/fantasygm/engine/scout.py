"""Scouting this week's opponent: where the game will be decided, and the pickups to keep from them.

- **The game.** The matchup's odds (engine.week.matchup_outlook): projected points on each side in a
  points league, and the categories near a coin flip in a category league, those with the most
  leverage first.
- **Their team.** The opponent's best lineup (engine.startsit, as they'd set it), their best players,
  who on their team is hurt, and any starting spot they can't fill this week (football).
- **Pickups to block.** The free agents who'd help the opponent most this week, from their side of
  the pickup planner (engine.streaming, by the chance to win this week). Each is then simulated three
  ways on the same random draws: the week as it stands, the opponent adding him (with the drop the
  planner picks for them), and me adding him first (with the drop that costs me least). The gap
  between the last two is what grabbing him is worth to me: what it keeps from them plus what he
  does for me. In a league where every category counts, it's measured in categories won; otherwise
  in the chance to win. My drop is chosen as the pickup planner would (basketball): this week's change
  plus what the swap does to the team's typical week, times the weeks left, so a player who's out this
  week but back after it isn't dropped for free.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from datetime import date

import numpy as np

from fantasygm.engine.startsit import SlotPick, start_sit
from fantasygm.engine.streaming import _first_day, _team_weeks, _with_move, replaceable_players, stream_plan
from fantasygm.engine.week import StatOdds, can_drop, matchup_outlook
from fantasygm.models import League, Player, ScoringType, Team
from fantasygm.randomness import RandomSource
from fantasygm.sports.base import SportModule
from fantasygm.sports.basketball import BasketballModule
from fantasygm.sports.lineup import NON_STARTING, remaining_slots

THREATS = 3  # free agents checked as blocks
MIN_GAIN = {"win": 0.01, "categories": 0.05}  # an opponent's gain worth checking, and a block worth making
SWING = (0.3, 0.7)  # a category's win chance in this range is in play
STARS = 3
HEALTHY = ("", "ACTIVE", "HEALTHY", "NORMAL", "NA", "PROBABLE", "P")


@dataclass(frozen=True)
class Block:
    player: Player  # the free agent
    their_drop: Player
    my_drop: Player | None  # None: I can't make the move (no pickups left, or no one to drop)
    now: float  # my chance to win (or categories expected), as things stand
    if_they_add: float
    if_i_add: float | None
    # Every drop I could make for him, best first: (player, my number this week after the move, what
    # the swap does to the weeks after this one, in the same units).
    my_options: tuple[tuple[Player, float, float], ...] = ()

    @property
    def worth(self) -> float:
        """What adding him first is worth to me, over the opponent adding him."""
        return (self.if_i_add if self.if_i_add is not None else self.now) - self.if_they_add


@dataclass
class Scout:
    week: int
    team_id: str
    opponent_id: str
    kind: str  # "regular", "playoff" or "consolation"
    unit: str  # "win" or "categories": what the block numbers measure
    win: float
    expected: float  # categories won on average (category leagues)
    points: tuple[float, float] | None  # projected points, mine and theirs (points leagues)
    swing: list[StatOdds] = field(default_factory=list)
    stars: list[tuple[Player, float]] = field(default_factory=list)  # their best: (player, projection or value)
    hurt: list[Player] = field(default_factory=list)  # hurt or out this week: the ones who matter
    holes: list[str] = field(default_factory=list)  # starting slots they can't fill (football)
    adds_left: int | None = None  # the opponent's pickups left this week; None: no limit
    my_adds_left: int | None = None
    blocks: list[Block] = field(default_factory=list)  # most worth first


def _hurt(p: Player, week: int) -> bool:
    return not p.available(week) or (p.injury_status or "").strip().upper() not in HEALTHY


def _measure(league: League, sport: SportModule, me: Team, them: Team, n_sims: int, seed: int) -> tuple[float, float]:
    """(chance `me` beats `them` this week, categories `me` wins on average), on fixed random draws."""
    week = league.current_week
    mine = sport.sample_team_week(me, week, league, RandomSource(seed), n_sims)
    theirs = sport.sample_team_week(them, week, league, RandomSource(seed), n_sims)
    r = sport.score_matchup(mine, theirs, league.scoring)
    return float(np.mean(r.wins > r.losses)), float(np.mean(r.wins))


def _later(league: League, sport: SportModule, me: Team):
    """(add, drop) -> what the swap does to the weeks after this one (basketball, as the pickup planner
    counts it); 0 in football, whose drops are bench players already."""
    if not isinstance(sport, BasketballModule):
        return lambda add, drop: 0.0
    ahead = max(0, len(_team_weeks(league, me.id)) - 1)
    if not ahead:
        return lambda add, drop: 0.0
    moments = {t.id: sport.week_moments(t, league) for t in league.teams}
    base = sport.strength(me, league, moments)
    return lambda add, drop: (sport.strength(_with_move(me, add, drop, None), league, moments) - base) * ahead


def scout(league: League, sport: SportModule, team_id: str, *, n_sims: int = 4000, plan_sims: int = 2000,
          seed: int = 0, today: date | None = None) -> Scout | None:
    """The scouting report on this week's opponent, or None with no game this week. The odds use
    `n_sims` draws (matchup_outlook's, so its numbers match the matchup's); the opponent's pickup search
    and their lineup use `plan_sims`."""
    week = league.current_week
    m = matchup_outlook(league, sport, team_id, n_sims=n_sims, seed=seed)
    if m is None:
        return None
    today = today or date.today()
    me, them = league.team(team_id), league.team(m.opponent_id)
    categories = league.scoring.scoring_type is ScoringType.H2H_CATEGORIES
    points_league = league.scoring.scoring_type is ScoringType.H2H_POINTS
    unit = "categories" if categories else "win"
    rules = league.rules
    out = Scout(week, team_id, them.id, m.kind, unit, m.win, m.expected_wins,
                (m.stats[0].mine_proj, m.stats[0].theirs_proj) if points_league and m.stats else None,
                adds_left=rules.adds_left(them.id), my_adds_left=rules.adds_left(team_id))
    if not points_league:
        live = [s for s in m.stats if SWING[0] <= s.win <= SWING[1]]
        out.swing = sorted(live, key=lambda s: -(s.leverage or 0))

    # Their team: best players, who's hurt, holes in the lineup.
    value = {p.id: sport.player_value(p, league) for p in them.roster}
    ranked = sorted((p for p in them.roster if not p.injured_slot), key=lambda p: -value[p.id])
    if isinstance(sport, BasketballModule):
        out.stars = [(p, value[p.id]) for p in ranked[:STARS]]
        matters = ranked[:sum(n for s, n in league.scoring.lineup_slots.items() if s not in NON_STARTING)]
    else:
        ss = start_sit(league, sport, them.id, n_sims=plan_sims, seed=seed)
        picks: list[SlotPick] = sorted((x for x in ss.lineup if x.slot not in ("K", "DST")), key=lambda x: -x.projection)
        out.stars = [(x.player, x.projection) for x in picks[:STARS]]
        progress = league.progress_for(week)
        open_slots = remaining_slots(league.scoring.lineup_slots,
                                     progress.slots_used.get(them.id) if progress else None)
        need = Counter({s: n for s, n in open_slots.items() if s not in NON_STARTING and n > 0})
        need.subtract(Counter(x.slot for x in ss.lineup))
        out.holes = sorted(s for s, n in need.items() for _ in range(max(n, 0)))
        starters = {x.player.id for x in ss.lineup}
        # Who matters: their starters, and anyone good enough to start who's hurt.
        matters = [p for p in ranked if p.id in starters] + ranked[:len(starters) + 2]
    seen: set[str] = set()
    for p in matters:
        if p.id in seen:
            continue
        seen.add(p.id)
        if _hurt(p, week):
            out.hurt.append(p)

    # Pickups to block.
    if out.adds_left == 0:
        return out
    theirs = stream_plan(league, sport, them.id, n_sims=plan_sims, seed=seed, top_k=20, today=today, objective="win")
    gain = (lambda o: o.expected_wins_change) if categories else (lambda o: o.win_change)
    threats = sorted((o for o in theirs.options if gain(o) >= MIN_GAIN[unit]), key=lambda o: -gain(o))[:THREATS]
    if not threats:
        return out
    pick = 1 if categories else 0
    now = _measure(league, sport, me, them, n_sims, seed)[pick]
    basketball = isinstance(sport, BasketballModule) and week in league.week_dates
    start = _first_day(league, week, today) if basketball else None
    drops = [] if out.my_adds_left == 0 else replaceable_players(league, sport, me, today=today)
    later = _later(league, sport, me)
    for o in threats:
        if_they = _measure(league, sport, me, _with_move(them, o.add, o.drop, start), n_sims, seed)[pick]
        options = sorted(((d, _measure(league, sport, _with_move(me, o.add, d, start), them, n_sims, seed)[pick],
                           later(o.add, d))
                          for d in drops if can_drop(me, o.add, d, lambda p: p.available(week))),
                         key=lambda x: -(x[1] + x[2]))
        best = options[0] if options else None
        out.blocks.append(Block(o.add, o.drop, best[0] if best else None, now, if_they,
                                best[1] if best else None, tuple(options)))
    out.blocks.sort(key=lambda b: -b.worth)
    return out
