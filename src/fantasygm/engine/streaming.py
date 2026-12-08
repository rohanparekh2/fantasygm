"""Streaming: which free agent to pick up, for whom, when, within the league's pickup limits.

The plan in docs/model-plan.md, section 5 (M7):

- **Who can go.** Only players in streaming spots are offered as drops: the team's STREAM_SPOTS
  least valuable players (season-long), anyone that at least REPLACEABLE_RANK free agents (at one
  of his positions, in football) are worth as much as, and recent pickups. Core players stay put
  however good this week's stream looks; "Season impact" checks a move's cost to the season.
- **Basketball.** Each free agent with games left is tried in each replaceable player's spot, in
  simulation against this week's opponent, from the first day he can play. The best pairs are then
  tried starting on each of the pickup's later game days, with the dropped player playing until
  then, so the advice says when to make the move. With a weekly pickup limit, the plan picks moves
  one at a time (each on the roster the earlier ones leave) until the pickups run out or nothing
  helps.
- **Football.** Each free agent is tried over the next LOOKAHEAD weeks the team plays (byes and
  matchups come from each week's projections), as the change in the chance to win each week. In
  the playoffs a later week counts only as much as the chance of still being alive then. This
  week's change comes from the simulation, which counts points already scored.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from datetime import date, timedelta

import numpy as np

from fantasygm.models import League, Player, ScoringType, Team
from fantasygm.randomness import RandomSource
from fantasygm.sports.base import SportModule, win_probability
from fantasygm.sports.basketball import BasketballModule
from fantasygm.sports.football import FootballModule

NO_VALUE = -50.0  # player_value below this means no projection
REPLACEABLE_RANK = 3  # free agents as valuable, season-long, as a player that make him replaceable
STREAM_SPOTS = 2  # the least valuable players on a roster are always in play
RECENT_ADD_DAYS = 14  # a pickup this recent is in a streaming spot
SCREEN = 12  # basketball: (pickup, drop) pairs whose timing is tried
MAX_PLAN = 3  # moves planned at once
LOOKAHEAD = 3  # football weeks
MIN_CHANGE = 0.03  # category win-chance moves worth listing
# A move goes into the plan only if it's worth this much: categories expected (category-by-category
# leagues), else chance to win.
MIN_GAIN = {"categories": 0.05, "win": 0.01}
DAY_NAMES = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")


@dataclass(frozen=True)
class StreamOption:
    add: Player
    drop: Player
    games_left: int | None  # basketball: the pickup's games that count this week
    win_change: float  # chance to win this week's matchup
    expected_wins_change: float  # categories won this week (category-by-category leagues)
    stat_changes: list[tuple[str, float, float]]  # (stat, win chance before, after) for lines that move
    start: date | None = None  # basketball: the pickup's first day in the lineup
    move_on: date | None = None  # the day to make the move
    drop_games: int = 0  # the dropped player's games that still count before the move
    weeks: tuple[tuple[int, float], ...] = ()  # football: (week, change in the chance to win it)
    total: float = 0.0  # what the options are ranked by
    reasons: tuple[str, ...] = ()  # the suggestion in words

    @property
    def score(self) -> float:
        return self.total


@dataclass(frozen=True)
class StreamPlan:
    options: list[StreamOption]  # the best single moves (best drop and timing for each pickup)
    plan: list[StreamOption]  # the moves to make, in order, within the pickups left
    adds_left: int | None  # None: no limit
    rules: str  # the pickup rules, in words
    note: str | None = None  # why there's nothing to suggest, if so
    replaceable: list[Player] = field(default_factory=list)  # who was considered droppable


# --- Who can be dropped ---

def replaceable_players(league: League, sport: SportModule, team: Team, rank: int = REPLACEABLE_RANK,
                        today: date | None = None) -> list[Player]:
    """Players in streaming spots: the STREAM_SPOTS least valuable, those worth no more to the rest
    of the season than the rank-th best free agent who could take their place (same position in
    football), and recent pickups. Least valuable first."""
    football = isinstance(sport, FootballModule)
    fa_values: dict[str, list[float]] = {}
    for p in league.free_agents:
        v = sport.player_value(p, league)
        if v <= NO_VALUE:
            continue
        for key in (p.positions if football else ("",)):
            fa_values.setdefault(key, []).append(v)
    bar = {k: sorted(v, reverse=True)[rank - 1] for k, v in fa_values.items() if len(v) >= rank}
    today = today or date.today()
    recent = {pid for pid, day in league.rules.recent_adds.get(team.id, [])
              if (today - day).days <= RECENT_ADD_DAYS}
    ranked = sorted(team.roster, key=lambda p: sport.player_value(p, league))
    bottom = {p.id for p in ranked[:STREAM_SPOTS]}
    out = []
    for p in ranked:
        v = sport.player_value(p, league)
        keys = p.positions if football else ("",)
        if p.id in bottom or p.id in recent or any(k in bar and v <= bar[k] for k in keys):
            out.append(p)
    return out


def _with_move(team: Team, add: Player, drop: Player, start: date | None) -> Team:
    """The team after the move. With a start day, the dropped player stays until the day before."""
    if start is None:
        roster = [p for p in team.roster if p.id != drop.id] + [add]
        windows = {k: v for k, v in team.windows.items() if k != drop.id}
        return replace(team, roster=roster, windows=windows)
    first, _ = team.windows.get(drop.id, (None, None))
    windows = {**team.windows, drop.id: (first, start - timedelta(days=1)), add.id: (start, None)}
    return replace(team, roster=[*team.roster, add], windows=windows)


def _day(d: date) -> str:
    return DAY_NAMES[d.weekday()]


def _lines(changes: list[tuple[str, float, float]]) -> str:
    helps = [f"{s} {b:.0%}→{a:.0%}" for s, b, a in changes if a > b]
    costs = [f"{s} {b:.0%}→{a:.0%}" for s, b, a in changes if a < b]
    parts = []
    if helps:
        parts.append("helps " + ", ".join(helps))
    if costs:
        parts.append("costs " + ", ".join(costs))
    return "; ".join(parts)


def scoring_words(league: League) -> str:
    st = league.scoring.scoring_type
    if st is ScoringType.H2H_POINTS:
        return "head-to-head points"
    cats = ", ".join(c.stat for c in league.scoring.categories)
    kind = "each category counts" if st is ScoringType.H2H_CATEGORIES else "most categories wins the week"
    return f"{len(league.scoring.categories)}-category head-to-head ({kind}: {cats})"


# --- Entry point ---

def stream_plan(league: League, sport: SportModule, team_id: str, *, n_sims: int = 2000, seed: int = 0,
                top_k: int = 8, today: date | None = None) -> StreamPlan:
    """Pickups for this week (and, in football, the next few), with when to make them."""
    rules = league.rules
    left = rules.adds_left(team_id)
    words = rules.describe(team_id)
    week = league.current_week
    if league.opponent(team_id, week) is None and isinstance(sport, BasketballModule):
        from fantasygm.engine.week import no_matchup_reason
        return StreamPlan([], [], left, words, no_matchup_reason(league, team_id))
    if left == 0:
        return StreamPlan([], [], left, words, "You've used all your pickups for this week.")
    me = league.team(team_id)
    today = today or date.today()
    drops = replaceable_players(league, sport, me, today=today)
    if not drops:
        return StreamPlan([], [], left, words, "Your roster has no streaming spots.")
    if isinstance(sport, FootballModule) and not _team_weeks(league, team_id):
        from fantasygm.engine.week import no_matchup_reason
        return StreamPlan([], [], left, words, no_matchup_reason(league, team_id))
    if isinstance(sport, FootballModule):
        options = _football_options(league, sport, me, drops, n_sims, seed)
    else:
        options = _basketball_options(league, sport, me, drops, n_sims, seed, today)
    best = _best_per_add(options)[:top_k]
    plan = _plan(league, sport, me, best, left, n_sims, seed, today)
    note = None if best else "No free agent would improve your chances."
    return StreamPlan(best, plan, left, words, note, drops)


def _best_per_add(options: list[StreamOption]) -> list[StreamOption]:
    best: dict[str, StreamOption] = {}
    for o in options:
        if o.total > 0 and (o.add.id not in best or o.total > best[o.add.id].total):
            best[o.add.id] = o
    return sorted(best.values(), key=lambda o: o.total, reverse=True)


def _plan(league: League, sport: SportModule, me: Team, first: list[StreamOption], left: int | None,
          n_sims: int, seed: int, today: date) -> list[StreamOption]:
    """Moves to make within the pickups left: the best, then the best on the roster it leaves."""
    limit = MAX_PLAN if left is None else min(left, MAX_PLAN)
    plan: list[StreamOption] = []
    team, options = me, first
    bar = MIN_GAIN["categories" if league.scoring.scoring_type is ScoringType.H2H_CATEGORIES else "win"]
    while options and len(plan) < limit and options[0].total >= bar:
        move = options[0]
        plan.append(move)
        if len(plan) == limit:
            break
        team = _with_move(team, move.add, move.drop, move.start)
        used = {o.add.id for o in plan} | {o.drop.id for o in plan}
        rest = replace(league, teams=[team if t.id == me.id else t for t in league.teams],
                       free_agents=[p for p in league.free_agents if p.id not in used])
        drops = [p for p in replaceable_players(rest, sport, team, today=today) if p.id not in used]
        if not drops:
            break
        if isinstance(sport, FootballModule):
            found = _football_options(rest, sport, team, drops, n_sims, seed)
        else:
            found = _basketball_options(rest, sport, team, drops, n_sims, seed, today)
        options = _best_per_add(found)
    return sorted(plan, key=lambda o: o.move_on or date.min)


# --- Basketball ---

def _basketball_options(league: League, sport: BasketballModule, me: Team, drops: list[Player], n_sims: int,
                        seed: int, today: date) -> list[StreamOption]:
    week = league.current_week
    opponent = league.team(league.opponent(me.id, week))
    theirs = sport.sample_team_week(opponent, week, league, RandomSource(seed), n_sims)
    lines = sport.matchup_stats(league)
    category_league = league.scoring.scoring_type is ScoringType.H2H_CATEGORIES
    points = league.scoring.scoring_type is ScoringType.H2H_POINTS

    def evaluate(team: Team):
        mine = sport.sample_team_week(team, week, league, RandomSource(seed), n_sims)
        r = sport.score_matchup(mine, theirs, league.scoring)
        by_line = {}
        for stat, value, higher in lines:
            diff = value(mine) - value(theirs)
            by_line[stat] = float(np.mean((diff if higher else -diff) > 0))
        return float(np.mean(r.wins > r.losses)), float(np.mean(r.wins)), by_line

    base_win, base_exp, base_lines = evaluate(me)
    span = league.week_dates.get(week)
    progress = league.progress_for(week)
    now = progress.as_of if progress and progress.as_of else (span[0] if span and span[0] > today else today)
    earliest = max(now, today + timedelta(days=league.rules.add_delay_days))

    def option(add: Player, drop: Player, start: date | None) -> StreamOption:
        team = _with_move(me, add, drop, start)
        win, exp, by_line = evaluate(team)
        counted = sport.counted_games(team, week, league)
        changes = sorted(((s, base_lines[s], by_line[s]) for s in by_line
                          if abs(by_line[s] - base_lines[s]) >= MIN_CHANGE and not points),
                         key=lambda c: abs(c[2] - c[1]), reverse=True)
        games = counted.get(add.id, (0, None))[0]
        kept = counted.get(drop.id, (0, None))[0] if start is not None else 0
        exp_change = (exp - base_exp) if category_league else 0.0
        o = StreamOption(add, drop, games, win - base_win, exp_change, changes, start,
                         None if start is None else start - timedelta(days=league.rules.add_delay_days), kept,
                         total=exp_change if category_league else win - base_win)
        return replace(o, reasons=tuple(_basketball_reasons(o, counted.get(add.id, (0, None))[1], league)))

    pairs = []
    for add in league.free_agents:
        if not add.available(week) or sport.player_value(add, league) < NO_VALUE:
            continue
        days = sport.game_days_left(add, league)
        if days is not None:
            days = [d for d in days if d >= earliest]
            if not days:
                continue
        elif not sport.games_left(add, league):
            continue
        for drop in drops:
            pairs.append((add, drop, days))

    # First pass: every pair from the first day the pickup can play.
    first = [(option(add, drop, days[0] if days else None), days) for add, drop, days in pairs]
    first.sort(key=lambda x: x[0].total, reverse=True)
    out = [o for o, _ in first]
    # Then the best pairs (two drops at most per pickup) from each of his later game days.
    per_add: dict[str, int] = {}
    tried = 0
    for o, days in first:
        if tried >= SCREEN or o.total <= 0:
            break
        if per_add.get(o.add.id, 0) >= 2:
            continue
        per_add[o.add.id] = per_add.get(o.add.id, 0) + 1
        tried += 1
        for d in (days or [])[1:]:
            out.append(option(o.add, o.drop, d))
    return out


def _games(n: int | None) -> str:
    return f"{n} game{'' if n == 1 else 's'} that count{'s' if n == 1 else ''}"


def _basketball_reasons(o: StreamOption, days: list[date] | None, league: League) -> list[str]:
    out = []
    when = ", ".join(_day(d) for d in days) if days else None
    games = _games(o.games_left)
    move = f"add {o.add.name}, drop {o.drop.name}"
    if o.start is not None and o.drop_games:
        out.append(f"{_day(o.move_on)}, after {o.drop.name}'s last game that counts ({_games(o.drop_games)} "
                   f"before then): {move}. {o.add.name} plays {when} ({games}).")
    elif o.start is not None:
        out.append(f"{_day(o.move_on)}: {move}. {o.add.name} plays {when} ({games}); "
                   f"{o.drop.name} has no games left that count.")
    else:
        out.append(f"Now: {move}. {o.add.name} has {games} left this week.")
    effect = (f"{o.expected_wins_change:+.2f} categories expected this week"
              if league.scoring.scoring_type is ScoringType.H2H_CATEGORIES
              else f"{o.win_change * 100:+.0f} pts chance to win this week")
    detail = _lines(o.stat_changes)
    out.append(effect + (f"; {detail}" if detail else "") + ".")
    out.append(f"Assumes {scoring_words(league)}. {o.drop.name} is in a streaming spot; "
               "check Season impact before dropping anyone you'd miss later.")
    return out


# --- Football ---

def _team_weeks(league: League, team_id: str) -> list[int]:
    """The weeks ahead the team still plays, current week first."""
    week = league.current_week
    if week <= league.regular_season_weeks:
        return list(range(week, league.regular_season_weeks + 1))
    if team_id in league.eliminated:
        return []
    weeks = [w for w in league.playoff_weeks() if w >= week]
    return weeks or ([week] if league.opponent(team_id, week) else [])


def _field(league: League, team_id: str, week: int) -> list[Team]:
    """The team's opponent that week, or the teams it could face (playoffs not yet set)."""
    opp = league.opponent(team_id, week)
    if opp is not None:
        return [league.team(opp)]
    alive = [t for t in league.teams if t.id != team_id and t.id not in league.eliminated
             and (not league.playoff_seeds or t.id in league.playoff_seeds)]
    return alive or [t for t in league.teams if t.id != team_id]


def _football_options(league: League, sport: FootballModule, me: Team, drops: list[Player], n_sims: int,
                      seed: int) -> list[StreamOption]:
    weeks = _team_weeks(league, me.id)[:LOOKAHEAD]
    if not weeks:
        return []
    playoffs = weeks[0] > league.regular_season_weeks
    fields = {w: [sport.moments_for_week(t, w, league) for t in _field(league, me.id, w)] for w in weeks}

    def chances(team: Team) -> list[float]:
        out = []
        for w in weeks:
            m, v = sport.moments_for_week(team, w, league)
            out.append(float(np.mean([win_probability(m - om, v + ov) for om, ov in fields[w]])))
        return out

    base = chances(me)
    # The current week by simulation (it counts points already scored and games already over).
    week = weeks[0]
    opp_id = league.opponent(me.id, week)
    theirs = (sport.sample_team_week(league.team(opp_id), week, league, RandomSource(seed), n_sims)["FPTS"]
              if opp_id else None)

    def simulated(team: Team) -> float:
        mine = sport.sample_team_week(team, week, league, RandomSource(seed), n_sims)["FPTS"]
        return float(np.mean(mine > theirs) + 0.5 * np.mean(mine == theirs))

    base_now = simulated(me) if theirs is not None else base[0]
    alive = [1.0]  # chance of still playing each week (playoffs)
    for i in range(1, len(weeks)):
        alive.append(alive[-1] * ((base_now if i == 1 else base[i - 1]) if playoffs else 1.0))

    out = []
    for add in league.free_agents:
        if sport.player_value(add, league) <= NO_VALUE:
            continue
        for drop in drops:
            if not set(add.positions) & set(drop.positions) and not _fits(league, sport, me, add, drop, weeks):
                continue
            team = _with_move(me, add, drop, None)
            after = chances(team)
            changes = [a - b for a, b in zip(after, base)]
            if max(changes) <= 0.0:
                continue
            out.append((add, drop, team, changes))
    # Simulate this week for the most promising.
    out.sort(key=lambda x: sum(c * a for c, a in zip(x[3], alive)), reverse=True)
    options = []
    for i, (add, drop, team, changes) in enumerate(out):
        if i < SCREEN and theirs is not None:
            changes = [simulated(team) - base_now, *changes[1:]]
        total = sum(c * a for c, a in zip(changes, alive))
        o = StreamOption(add, drop, None, changes[0], 0.0, [], weeks=tuple(zip(weeks, changes)), total=total)
        options.append(replace(o, reasons=tuple(_football_reasons(o, league, sport, me, team, weeks, playoffs))))
    return options


def _fits(league: League, sport: FootballModule, me: Team, add: Player, drop: Player, weeks: list[int]) -> bool:
    """Whether a pickup at another position would start for the team in any of the weeks."""
    team = _with_move(me, add, drop, None)
    return any(add.id in {p.id for p, _ in sport.week_lineup(team, w, league)} for w in weeks)


def _football_reasons(o: StreamOption, league: League, sport: FootballModule, me: Team, after: Team,
                      weeks: list[int], playoffs: bool) -> list[str]:
    span = f"week {weeks[0]}" if len(weeks) == 1 else f"weeks {weeks[0]}–{weeks[-1]}"
    out = [f"Now: add {o.add.name}, drop {o.drop.name}. {o.total * 100:+.0f} pts chance to win over {span}"
           f"{' (later weeks discounted)' if playoffs and len(weeks) > 1 else ''}."]
    for w, change in o.weeks:
        if abs(change) < 0.005:
            continue
        before = {p.id: (p, pts) for p, pts in sport.week_lineup(me, w, league)}
        now = {p.id: (p, pts) for p, pts in sport.week_lineup(after, w, league)}
        starts = now.get(o.add.id)
        what = ""
        if starts:
            pos = "/".join(o.add.positions)
            replaced = [b for pid, b in before.items() if pid not in now]
            if replaced:
                p, pts = replaced[0]
                what = f": starts at {pos} ({starts[1]:.1f} pts) over {p.name} ({pts:.1f})"
            else:
                what = f": fills an empty {pos} spot ({starts[1]:.1f} pts; a bye or injury)"
        out.append(f"Week {w}{' (playoffs)' if w > league.regular_season_weeks else ''}: "
                   f"{change * 100:+.0f} pts chance to win{what}.")
    if playoffs and len(o.weeks) > 1:
        out.append("Later playoff weeks count as much as the chance you're still alive then.")
    drop_pts = sport.player_value(o.drop, league)
    out.append(f"Assumes {scoring_words(league)}. {o.drop.name} ({drop_pts:.1f} pts a week ahead) is in a "
               "streaming spot.")
    return out
