"""Streaming: which free agent to pick up, for whom, when, within the league's pickup limits.

The plan in docs/model-plan.md, section 5 (M7):

- **Who can go.** Only players in streaming spots are offered as drops: the team's STREAM_SPOTS
  least valuable players (season-long), anyone that at least REPLACEABLE_RANK free agents (at one
  of his positions, in football) are worth as much as, and recent pickups. Core players stay put
  however good this week's stream looks; "Season impact" checks a move's cost to the season.
  Players in IR/IL slots are never drops (they hold no roster spot), and kickers and defenses are
  swapped like for like (engine.week.can_drop). When two drops do equally well (within TIE), the
  less valuable player goes: a bench player who doesn't score this week still has a season.
- **Basketball.** Each free agent with games left is tried in each replaceable player's spot, in
  simulation against this week's opponent, from the first day he can play. The best pairs are then
  tried starting on each of the pickup's later game days, with the dropped player playing until
  then, so the advice says when to make the move. A move counts this week's gain plus what the swap
  is worth in the weeks after (the change in the team's typical-week strength, times the weeks it may
  still play), so a stream that wins this week by dropping someone the team needs later isn't offered.
  With a weekly pickup limit, the plan picks moves one at a time (each on the roster the earlier ones
  leave) until the pickups run out or nothing helps.
- **Football.** Each free agent is tried over the next LOOKAHEAD weeks the team plays (byes and
  matchups come from each week's projections), as the change in the chance to win each week. The
  lookahead runs on from the regular season into the playoffs; in an unset playoff week the
  opponent is drawn from who the team would likely face there. Each week counts by what winning it
  is worth to the team's title odds: the rest of the season and the bracket are simulated with that
  week won and with it lost (same random draws), and the difference is the week's stake. So a week
  that decides nothing (a bye already clinched) counts for nothing, a playoff week counts by the
  chance of getting there and going on to win, and the ranking is in title odds. A team that can't
  win the title anymore falls back to the chance to win each week. This week's change comes from
  the simulation, which counts points already scored.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from datetime import date, timedelta

import numpy as np

from fantasygm.engine.week import LIKE_FOR_LIKE, can_drop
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
NOW_MATTERS = 0.01  # a change in this week's chance to win worth leading a football headline with
LOOKAHEAD = 3  # football weeks
MIN_CHANGE = 0.03  # category win-chance moves worth listing
TIE = 0.005  # drops whose moves score within this of the best count as equal; the least valuable goes
# A move goes into the plan only if it's worth this much: categories expected (category-by-category
# leagues), else chance to win.
MIN_GAIN = {"categories": 0.05, "win": 0.01}
MIN_STAKE = 0.001  # title odds at stake over the weeks ahead below which pickups go by the chance to win
DAY_NAMES = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")


@dataclass(frozen=True)
class PlayerWeek:
    """One player's week, for the pickup's schedule."""

    opponent: str | None  # NFL opponent; None on a bye
    points: float | None  # projected points; None if he doesn't play
    usual: float | None  # his projection for a typical week, to grade the matchup against
    starts: bool  # in the team's best lineup that week (the add after the move, the drop before it)


@dataclass(frozen=True)
class ScheduleWeek:
    """A week ahead, for the pickup's schedule: both players' matchups and what the move does."""

    week: int
    counts: bool  # False: the team doesn't play it (a bye, or out of the playoffs by then)
    worth: float  # what winning it is worth: title odds, or the chance the team plays it
    win_change: float | None  # the move's change in the chance to win it
    add: PlayerWeek
    drop: PlayerWeek


@dataclass(frozen=True)
class StreamDay:
    """A day of the week, for a basketball pickup's strip. Each player's day is one of: "counts" (a game
    in the lineup), "bench" (a game, but no lineup spot), "off" (no game), "away" (a game, but he isn't
    on the team that day: before the pickup, or after the drop) or "past" (the day is over)."""

    day: date
    add: str
    drop: str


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
    later: float = 0.0  # basketball: the swap's worth in the weeks after this one (part of total)
    reasons: tuple[str, ...] = ()  # the suggestion in words
    headline: str = ""  # the main reason, in one line
    schedule: tuple[ScheduleWeek, ...] = ()  # football: the weeks ahead, week by week
    days: tuple[StreamDay, ...] = ()  # basketball: the week day by day, when the schedule is known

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
    # What `total` measures: "title" odds (football), "win" (chance to win the weeks), or "categories".
    objective: str = "win"
    stakes: dict[int, float] = field(default_factory=dict)  # football: week -> what winning it is worth


@dataclass(frozen=True)
class Stakes:
    """What each football week ahead is worth, and who the team would face in unset playoff weeks."""

    objective: str  # "title" (weights are title odds) or "win" (weights are the chance of playing)
    weight: dict[int, float]  # week -> what a win rather than a loss is worth; only weeks the team may play
    meetings: dict[int, dict[str, float]]  # unset playoff weeks: opponent id -> chance of meeting them
    skipped: list[int]  # lookahead weeks the team won't play: a bye, or out of the playoffs by then
    fallback: bool = False  # title odds were asked for, but too little of them is at stake

    @property
    def scale(self) -> float:
        """A typical week's weight, to put chance-to-win thresholds into this objective's units."""
        return float(np.mean(list(self.weight.values()))) if self.weight else 1.0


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
    ranked = [p for p in ranked if not p.injured_slot]  # an IR/IL player's drop makes no room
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


def _first_day(league: League, week: int, today: date) -> date:
    """The first day a move made now counts: after the games already played and the platform's add delay."""
    span = league.week_dates.get(week)
    progress = league.progress_for(week)
    now = progress.as_of if progress and progress.as_of else (span[0] if span and span[0] > today else today)
    return max(now, today + timedelta(days=league.rules.add_delay_days))


def week_win_change(league: League, sport: SportModule, team_id: str, add: Player, drop: Player | None, *,
                    n_sims: int = 1000, seed: int = 0, today: date | None = None) -> float | None:
    """A season-long move's change in the chance to win this week's matchup; None with no matchup this week.

    Both sides use the same random draws, so the change is the move's. In basketball the move counts from
    the first day it can; in football it counts for the whole week.
    """
    week = league.current_week
    opp_id = league.opponent(team_id, week)
    if opp_id is None:
        return None
    me = league.team(team_id)
    if drop is None:
        after = replace(me, roster=[*me.roster, add])
    else:
        start = (_first_day(league, week, today or date.today())
                 if isinstance(sport, BasketballModule) and week in league.week_dates else None)
        after = _with_move(me, add, drop, start)
    them = league.team(opp_id)
    return _week_win(league, sport, after, them, n_sims, seed) - _week_win(league, sport, me, them, n_sims, seed)


def trade_week_change(before: League, after: League, sport: SportModule, team_id: str, *,
                      n_sims: int = 1000, seed: int = 0) -> float | None:
    """A trade's change in the team's chance to win this week's matchup; None with no matchup this week.

    `after` is the league with the trade made. If the partner is this week's opponent, their side changes too.
    """
    opp_id = before.opponent(team_id, before.current_week)
    if opp_id is None:
        return None
    return (_week_win(after, sport, after.team(team_id), after.team(opp_id), n_sims, seed)
            - _week_win(before, sport, before.team(team_id), before.team(opp_id), n_sims, seed))


def _week_win(league: League, sport: SportModule, team: Team, opponent: Team, n_sims: int, seed: int) -> float:
    """The chance `team` beats `opponent` this week, on the same random draws every time."""
    week = league.current_week
    mine = sport.sample_team_week(team, week, league, RandomSource(seed), n_sims)
    theirs = sport.sample_team_week(opponent, week, league, RandomSource(seed), n_sims)
    r = sport.score_matchup(mine, theirs, league.scoring)
    return float(np.mean(r.wins > r.losses))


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
                top_k: int = 8, today: date | None = None, objective: str = "title") -> StreamPlan:
    """Pickups for this week (and, in football, the next few), with when to make them.

    `objective` (football): "title" ranks moves by title odds, each week weighted by what winning it is
    worth; "win" by the chance to win the weeks ahead (each counted by the chance of playing it)."""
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
    stakes = None
    if isinstance(sport, FootballModule):
        stakes = week_stakes(league, sport, team_id, n_sims, seed, objective)
        options = _football_options(league, sport, me, drops, n_sims, seed, stakes)
        kind = stakes.objective
    else:
        options = _basketball_options(league, sport, me, drops, n_sims, seed, today)
        kind = "categories" if league.scoring.scoring_type is ScoringType.H2H_CATEGORIES else "win"
    scale = stakes.scale if stakes is not None and kind == "title" else 1.0
    best = _best_per_add(options, lambda p: sport.player_value(p, league), TIE * scale)[:top_k]
    plan = _plan(league, sport, me, best, left, n_sims, seed, today, stakes)
    note = None if best else "No free agent would improve your chances."
    return StreamPlan(best, plan, left, words, note, drops, kind, dict(stakes.weight) if stakes else {})


def _best_per_add(options: list[StreamOption], value, tie: float = TIE) -> list[StreamOption]:
    """The best drop (and timing) for each pickup. Drops within `tie` of the best count as equal, and
    of those the least valuable season-long goes: dropping a bench RB or your only kicker for a
    stream helps this week the same, but only one of them costs you later."""
    by_add: dict[str, list[StreamOption]] = {}
    for o in options:
        if o.total > 0:
            by_add.setdefault(o.add.id, []).append(o)
    best = []
    for group in by_add.values():
        top = max(o.total for o in group)
        best.append(min((o for o in group if o.total >= top - tie), key=lambda o: (value(o.drop), -o.total)))
    return sorted(best, key=lambda o: o.total, reverse=True)


def _plan(league: League, sport: SportModule, me: Team, first: list[StreamOption], left: int | None,
          n_sims: int, seed: int, today: date, stakes: Stakes | None) -> list[StreamOption]:
    """Moves to make within the pickups left: the best, then the best on the roster it leaves."""
    limit = MAX_PLAN if left is None else min(left, MAX_PLAN)
    plan: list[StreamOption] = []
    team, options = me, first
    bar = MIN_GAIN["categories" if league.scoring.scoring_type is ScoringType.H2H_CATEGORIES else "win"]
    scale = stakes.scale if stakes is not None and stakes.objective == "title" else 1.0
    bar *= scale  # in title odds: as much as 1 pt chance to win in a typical week ahead
    per_day = league.rules.adds_per_day

    def fits(o: StreamOption) -> bool:
        """Room for it on its day, under a daily pickup limit."""
        if per_day is None:
            return True
        day = o.move_on or today
        used = sum(1 for p in plan if (p.move_on or today) == day)
        return used + (league.rules.adds_today(me.id, today) if day == today else 0) < per_day

    while len(plan) < limit:
        move = next((o for o in options if fits(o)), None)
        if move is None or move.total < bar:
            break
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
            found = _football_options(rest, sport, team, drops, n_sims, seed, stakes)
        else:
            found = _basketball_options(rest, sport, team, drops, n_sims, seed, today)
        options = _best_per_add(found, lambda p: sport.player_value(p, rest), TIE * scale)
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
    # The weeks after this one: the swap's change in typical-week strength (expected categories in a
    # category league, else chance to win), times the weeks the team may still play.
    ahead = max(0, len(_team_weeks(league, me.id)) - 1)
    moments = {t.id: sport.week_moments(t, league) for t in league.teams}
    base_strength = sport.strength(me, league, moments)
    later_cache: dict[tuple[str, str], float] = {}

    def later(add: Player, drop: Player) -> float:
        key = (add.id, drop.id)
        if key not in later_cache:
            later_cache[key] = (sport.strength(_with_move(me, add, drop, None), league, moments)
                                - base_strength) * ahead if ahead else 0.0
        return later_cache[key]

    span = league.week_dates.get(week)
    progress = league.progress_for(week)
    now = progress.as_of if progress and progress.as_of else (span[0] if span and span[0] > today else today)
    earliest = _first_day(league, week, today)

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
        after = later(add, drop)
        o = StreamOption(add, drop, games, win - base_win, exp_change, changes, start,
                         None if start is None else start - timedelta(days=league.rules.add_delay_days), kept,
                         total=(exp_change if category_league else win - base_win) + after, later=after)
        return replace(o, reasons=tuple(_basketball_reasons(o, counted.get(add.id, (0, None))[1], league)),
                       headline=_basketball_headline(o, league),
                       days=_day_strip(o, counted, sport, league, span, now))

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


def _day_strip(o: StreamOption, counted: dict[str, tuple[int, list[date] | None]], sport: BasketballModule,
               league: League, span: tuple[date, date] | None, now: date) -> tuple[StreamDay, ...]:
    """The week day by day for both players, after the move (see StreamDay)."""
    add_games, drop_games = sport.game_days_left(o.add, league), sport.game_days_left(o.drop, league)
    if span is None or o.start is None or add_games is None or drop_games is None:
        return ()
    add_counts = set(counted.get(o.add.id, (0, None))[1] or ())
    drop_counts = set(counted.get(o.drop.id, (0, None))[1] or ())

    def state(day: date, games: list[date], counts: set[date], on_team: bool) -> str:
        if day < now:
            return "past"
        if day not in games:
            return "off"
        if not on_team:
            return "away"
        return "counts" if day in counts else "bench"

    days = [span[0] + timedelta(days=i) for i in range((span[1] - span[0]).days + 1)]
    return tuple(
        StreamDay(d, state(d, add_games, add_counts, d >= o.start), state(d, drop_games, drop_counts, d < o.start))
        for d in days
    )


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
                   f"{o.drop.name} has no games before then.")
    else:
        out.append(f"Now: {move}. {o.add.name} has {games} left this week.")
    effect = (f"{o.expected_wins_change:+.2f} categories expected this week"
              if league.scoring.scoring_type is ScoringType.H2H_CATEGORIES
              else f"{o.win_change * 100:+.0f} pts chance to win this week")
    detail = _lines(o.stat_changes)
    out.append(effect + (f"; {detail}" if detail else "") + ".")
    if abs(o.later) >= 0.01:
        out.append((f"{o.later:+.2f} categories expected over the weeks after this one"
                    if league.scoring.scoring_type is ScoringType.H2H_CATEGORIES
                    else f"{o.later * 100:+.0f} pts chance to win, added up over the weeks after this one")
                   + f", with {o.add.name} in {o.drop.name}'s place.")
    out.append(f"Assumes {scoring_words(league)}. {o.drop.name} is in a streaming spot; "
               "check Season impact before dropping anyone you'd miss later.")
    return out


def _basketball_headline(o: StreamOption, league: League) -> str:
    """The one or two categories the pickup moves most; the full list is in the reasons."""
    helps = sorted((c for c in o.stat_changes if c[2] > c[1]), key=lambda c: c[2] - c[1], reverse=True)
    if helps:
        top = " and ".join(f"{s} {b:.0%}→{a:.0%}" for s, b, a in helps[:2])
        return f"Mostly helps {top}."
    if league.scoring.scoring_type is ScoringType.H2H_CATEGORIES:
        return f"{o.expected_wins_change:+.2f} categories expected this week."
    return f"{o.win_change * 100:+.0f} pts chance to win this week."


# --- Football ---

def _team_weeks(league: League, team_id: str) -> list[int]:
    """The weeks ahead the team may still play, current week first: the rest of the regular season,
    then the playoff weeks (whether it plays them is left to week_stakes)."""
    week = league.current_week
    if team_id in league.eliminated:
        return []
    playoff = [w for w in league.playoff_weeks() if w >= week]
    if week <= league.regular_season_weeks:
        return list(range(week, league.regular_season_weeks + 1)) + playoff
    return playoff or ([week] if league.opponent(team_id, week) else [])


def week_stakes(league: League, sport: SportModule, team_id: str, n_sims: int, seed: int,
                objective: str = "title") -> Stakes:
    """What each of the next LOOKAHEAD weeks is worth to the team (see the module docstring)."""
    from fantasygm.engine.simulator import SampleCache, simulate_season

    weeks = _team_weeks(league, team_id)[:LOOKAHEAD]
    cache = SampleCache()  # the forced runs reuse the baseline's team-weeks
    tracked = simulate_season(league, sport, n_sims, seed, cache, track=team_id)
    meetings = {w: tracked.meetings.get(w, {}) for w in weeks
                if w > league.regular_season_weeks and league.opponent(team_id, w) is None}
    playing = {w: sum(meetings[w].values()) if w in meetings else 1.0 for w in weeks}
    played = [w for w in weeks if playing[w] > 0.001]
    skipped = [w for w in weeks if w not in played]
    fallback = False
    if objective == "title" and league.scoring.scoring_type is ScoringType.H2H_POINTS:
        weight = {}
        for w in played:
            won, lost = (simulate_season(league, sport, n_sims, seed, cache, track=team_id, force=(w, result))
                         .teams[team_id].title_odds for result in (True, False))
            weight[w] = max(won - lost, 0.0)
        if sum(weight.values()) >= MIN_STAKE:
            return Stakes("title", weight, meetings, skipped)
        fallback = True
    return Stakes("win", {w: playing[w] for w in played}, meetings, skipped, fallback)


def _opponents(league: League, team_id: str, week: int,
               meetings: dict[int, dict[str, float]]) -> tuple[float, list[tuple[Team, float]]]:
    """The chance the team plays that week, and who it plays then, as (team, share) pairs."""
    if week in meetings:
        chance = sum(meetings[week].values())
        return chance, [(league.team(t), c / chance) for t, c in meetings[week].items()] if chance else []
    field_ = _field(league, team_id, week)
    return 1.0, [(t, 1 / len(field_)) for t in field_]


def _field(league: League, team_id: str, week: int) -> list[Team]:
    """The team's opponent that week, or the teams it could face (playoffs not yet set)."""
    opp = league.opponent(team_id, week)
    if opp is not None:
        return [league.team(opp)]
    alive = [t for t in league.teams if t.id != team_id and t.id not in league.eliminated
             and (not league.playoff_seeds or t.id in league.playoff_seeds)]
    return alive or [t for t in league.teams if t.id != team_id]


def _football_options(league: League, sport: FootballModule, me: Team, drops: list[Player], n_sims: int,
                      seed: int, stakes: Stakes | None = None) -> list[StreamOption]:
    if stakes is None:
        stakes = week_stakes(league, sport, me.id, n_sims, seed)
    weeks, weight = list(stakes.weight), stakes.weight
    if not weeks:
        return []
    fields = {w: [(sport.moments_for_week(t, w, league), share)
                  for t, share in _opponents(league, me.id, w, stakes.meetings)[1]] for w in weeks}

    def chances(team: Team) -> list[float]:
        out = []
        for w in weeks:
            m, v = sport.moments_for_week(team, w, league)
            out.append(float(sum(share * win_probability(m - om, v + ov) for (om, ov), share in fields[w])))
        return out

    base = chances(me)
    # The current week by simulation (it counts points already scored and games already over).
    week = weeks[0]
    opp_id = league.opponent(me.id, week) if week == league.current_week else None
    theirs = (sport.sample_team_week(league.team(opp_id), week, league, RandomSource(seed), n_sims)["FPTS"]
              if opp_id else None)

    def simulated(team: Team) -> float:
        mine = sport.sample_team_week(team, week, league, RandomSource(seed), n_sims)["FPTS"]
        return float(np.mean(mine > theirs) + 0.5 * np.mean(mine == theirs))

    base_now = simulated(me) if theirs is not None else base[0]
    alive = [weight[w] for w in weeks]

    def plays_every_week(p: Player) -> bool:  # no bye or injury in the weeks that count
        return all(sport.week_points(p, w, league) is not None for w in weeks)

    out = []
    for add in league.free_agents:
        if sport.player_value(add, league) <= NO_VALUE:
            continue
        # A kicker or defense pickup can replace the one you have, streaming spot or not.
        same = [p for p in me.roster if set(p.positions) & set(add.positions) & set(LIKE_FOR_LIKE)]
        for drop in dict.fromkeys([*drops, *same]):
            if not can_drop(me, add, drop, plays_every_week):
                continue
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
        options.append(replace(o, reasons=tuple(_football_reasons(o, league, sport, me, team, stakes)),
                               headline=_football_headline(o, league, sport, me, team, stakes),
                               schedule=_schedule(o, league, sport, me, team, stakes)))
    return options


def _schedule(o: StreamOption, league: League, sport: FootballModule, me: Team, after: Team,
              stakes: Stakes) -> tuple[ScheduleWeek, ...]:
    """The lookahead weeks, including ones the team doesn't play, with each player's matchup."""
    change = dict(o.weeks)

    def player_week(p: Player, team: Team, week: int) -> PlayerWeek:
        usual = (sport.projections.weekly_stats.get(p.id) or {}).get("FPTS")
        return PlayerWeek(
            opponent=sport.projections.opponent(p.pro_team, week),
            points=sport.week_points(p, week, league),
            usual=float(usual) if usual else None,
            starts=p.id in {x.id for x, _ in sport.week_lineup(team, week, league)},
        )

    return tuple(
        ScheduleWeek(w, w in stakes.weight, stakes.weight.get(w, 0.0), change.get(w),
                     player_week(o.add, after, w), player_week(o.drop, me, w))
        for w in sorted({*stakes.weight, *stakes.skipped})
    )


def _fits(league: League, sport: FootballModule, me: Team, add: Player, drop: Player, weeks: list[int]) -> bool:
    """Whether a pickup at another position would start for the team in any of the weeks."""
    team = _with_move(me, add, drop, None)
    return any(add.id in {p.id for p, _ in sport.week_lineup(team, w, league)} for w in weeks)


def _pts(x: float) -> str:
    """A probability change in percentage points, with a second decimal when it's small."""
    return f"{x * 100:+.2f}" if abs(x) < 0.001 else f"{x * 100:+.1f}"


def _lineup_effect(o: StreamOption, week: int, league: League, sport: FootballModule, me: Team, after: Team) -> str:
    """What the pickup does to that week's lineup, in words ("" if he doesn't start)."""
    before = {p.id: (p, pts) for p, pts in sport.week_lineup(me, week, league)}
    now = {p.id: (p, pts) for p, pts in sport.week_lineup(after, week, league)}
    starts = now.get(o.add.id)
    if not starts:
        return ""
    pos = "/".join(o.add.positions)
    replaced = [b for pid, b in before.items() if pid not in now]
    if replaced:
        p, pts = replaced[0]
        return f"starts at {pos} ({starts[1]:.1f} pts) over {p.name} ({pts:.1f})"
    return f"fills an empty {pos} spot ({starts[1]:.1f} pts; a bye or injury)"


def _football_headline(o: StreamOption, league: League, sport: FootballModule, me: Team, after: Team,
                       stakes: Stakes) -> str:
    """The week where the move counts most, and what it does there. If that's a later week but the move
    helps this week too, this week comes first, so it doesn't read as a move that can wait."""
    w, change = max(o.weeks, key=lambda x: x[1] * stakes.weight[x[0]])
    label = f"Week {w}{' (playoffs)' if w > league.regular_season_weeks else ''}"
    cur = league.current_week
    now = next((c for wk, c in o.weeks if wk == cur), 0.0)
    if w != cur and now >= NOW_MATTERS:
        what = _lineup_effect(o, cur, league, sport, me, after)
        lead = f"This week and {label[0].lower() + label[1:]}"
        return (f"{lead}: {what}; {now * 100:+.0f} pts chance to win this week." if what
                else f"{lead}: {now * 100:+.0f} pts chance to win this week.")
    what = _lineup_effect(o, w, league, sport, me, after)
    return f"{label}: {what}." if what else f"{label}: {change * 100:+.0f} pts chance to win."


def _football_reasons(o: StreamOption, league: League, sport: FootballModule, me: Team, after: Team,
                      stakes: Stakes) -> list[str]:
    weeks = [w for w, _ in o.weeks]
    title = stakes.objective == "title"
    span = f"week {weeks[0]}" if len(weeks) == 1 else f"weeks {weeks[0]}–{weeks[-1]}"
    if title:
        out = [f"Now: add {o.add.name}, drop {o.drop.name}. {_pts(o.total)} pts title odds over {span}."]
    else:
        discounted = any(stakes.weight[w] < 0.999 for w in weeks)
        out = [f"Now: add {o.add.name}, drop {o.drop.name}. {o.total * 100:+.0f} pts chance to win over {span}"
               f"{' (playoff weeks weighted by your chance of playing)' if discounted else ''}."]
    for w, change in o.weeks:
        if abs(change) < 0.005:
            continue
        what = _lineup_effect(o, w, league, sport, me, after)
        what = f": {what}" if what else ""
        playoff = w > league.regular_season_weeks
        if title:
            when = " (playoffs)" if playoff else ""
            worth = f" A win that week is worth {stakes.weight[w] * 100:.1f} pts of title odds."
        else:
            share = stakes.weight[w]
            when = (" (playoffs)" if share >= 0.999 else f" (playoffs, {share:.0%} you play)") if playoff else ""
            worth = ""
        out.append(f"Week {w}{when}: {change * 100:+.0f} pts chance to win{what}.{worth}")
    for w in stakes.skipped:
        later = any(x > w for x in stakes.weight)  # playing after it: a bye; otherwise out of the playoffs by then
        out.append(f"Week {w} doesn't count: " + ("you have a first-round bye." if later else "you'd be out of the playoffs by then."))
    if title:
        out.append("Each week counts by what winning it is worth to your title odds: the rest of the season and "
                   "the playoffs are simulated with that week won and with it lost.")
    elif stakes.fallback:
        out.append("Your title odds are too low to move, so pickups are ranked by your chance to win each week.")
    elif any(stakes.weight[w] < 0.999 for w in weeks):
        out.append("A playoff week counts as much as your chance of playing in it, against the teams you'd "
                   "likely face, from a simulation of the rest of the season and the bracket.")
    drop_pts = sport.player_value(o.drop, league)
    why = ("is replaced like for like" if set(o.add.positions) & set(o.drop.positions) & set(LIKE_FOR_LIKE)
           else "is in a streaming spot")
    out.append(f"Assumes {scoring_words(league)}. {o.drop.name} ({drop_pts:.1f} pts a week ahead) {why}.")
    return out
