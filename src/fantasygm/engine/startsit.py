"""Start/sit: the lineup that gives the best chance to win this week's matchup.

The usual advice starts the highest projections. That's right on average, but a matchup is won by
beating one opponent, so the spread of each player's week and how players move together matter too.
An underdog gains from a boom-or-bust player, and a favorite from a steady one. A receiver tied to
the opponent's QB hedges against him, and one tied to your own QB doubles down.

Every candidate's week is simulated once, with the opponent's lineup in the same simulated NFL week
(common random numbers). Then the search starts from the best lineup by projected points and swaps
one starter for one bench player at a time, keeping the swap that raises the chance to win most,
until none does. Lineups are checked by exact slot matching (FLEX, SUPERFLEX, G, F, UTIL, ...).

- **Football:** one lineup for the week. Players whose games are over are locked in (their points
  and slots count already); free agents and players on byes or ruled out can't start.
- **Basketball:** a lineup for each remaining day. Each player's remaining games are simulated
  together (a missed game makes the next one likelier to be missed too), and each day's starters
  are chosen to win the most categories (or the matchup, in points and most-categories leagues),
  not by season value alone.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date

import numpy as np

from fantasygm.engine.streaming import DAY_NAMES
from fantasygm.models import League, Player, ScoringType, Team
from fantasygm.randomness import RandomSource
from fantasygm.sports.base import SportModule
from fantasygm.sports.basketball import BasketballModule
from fantasygm.sports.football import FootballModule, optimal_lineup
from fantasygm.sports.lineup import assign_exact, remaining_slots, starting_slots
from fantasygm.sports.nbasim import sample_week

MIN_GAIN = 0.002  # a swap must raise the objective this much (well above simulation noise with CRN)
MAX_ROUNDS = 12
CLOSE_CALL = 0.03  # alternatives within this much of the best show as close calls


@dataclass(frozen=True)
class Swap:
    start: Player
    sit: Player
    change: float  # in the objective (chance to win, or categories expected), starting `start` over `sit`
    points_change: float  # projected points (football) or season value (basketball) given up or gained
    day: date | None = None
    reason: str = ""
    win_change: float | None = None  # in the chance to win the matchup (shown as a chip, not in the reason)


@dataclass(frozen=True)
class SlotPick:
    slot: str
    player: Player
    projection: float  # points this week (football) or season value (basketball)
    status: str | None = None


@dataclass
class StartSit:
    week: int
    opponent_id: str | None
    objective: str  # "chance to win" or "categories expected"
    best: float  # the objective with the recommended lineup
    by_points: float  # with the usual lineup (highest projections / season value)
    lineup: list[SlotPick] = field(default_factory=list)  # football: the recommended starters
    bench: list[SlotPick] = field(default_factory=list)
    days: list[tuple[date, list[SlotPick], list[SlotPick]]] = field(default_factory=list)  # basketball
    changes: list[Swap] = field(default_factory=list)  # where it differs from the usual lineup
    close_calls: list[Swap] = field(default_factory=list)
    locked: list[Player] = field(default_factory=list)  # games over: already counted
    note: str | None = None
    win_change: float | None = None  # the recommended lineup's chance to win, over the usual one's


def start_sit(league: League, sport: SportModule, team_id: str, n_sims: int = 10000, seed: int = 0,
              today: date | None = None, week: int | None = None) -> StartSit:
    """The best lineup for `week` (default: the current week). Football can look ahead to a later
    week; basketball's daily lineups cover only the current week."""
    week = league.current_week if week is None else week
    if isinstance(sport, FootballModule):
        return _football(league, sport, team_id, n_sims, seed, week)
    if isinstance(sport, BasketballModule):
        if week != league.current_week:
            return StartSit(week, league.opponent(team_id, week), "", 0.0, 0.0,
                            note="Daily start/sit covers only the current week; ask again once it starts.")
        return _basketball(league, sport, team_id, min(n_sims, 4000), seed, today)
    raise NotImplementedError(type(sport).__name__)


def _chance(mine: np.ndarray, theirs: np.ndarray) -> float:
    return float(np.mean(mine > theirs) + 0.5 * np.mean(mine == theirs))


def _search(start: frozenset, candidates: list, score, feasible) -> frozenset:
    """Best-improvement local search over starter sets: swap one starter for one candidate."""
    current, value = start, score(start)
    for _ in range(MAX_ROUNDS):
        best, best_value = None, value + MIN_GAIN
        for out in current:
            for into in candidates:
                if into in current:
                    continue
                trial = (current - {out}) | {into}
                if not feasible(trial):
                    continue
                v = score(trial)
                if v > best_value:
                    best, best_value = trial, v
        if best is None:
            break
        current, value = best, best_value
    return current


# --- Football ---

def _football(league: League, sport: FootballModule, team_id: str, n: int, seed: int, week: int) -> StartSit:
    ahead = week > league.current_week  # a later week: nothing played yet, and the matchup may not be set
    team = league.team(team_id)
    progress = league.progress_for(week)
    finished = progress.finished if progress else set()
    slots = league.scoring.lineup_slots
    so_far = 0.0
    if progress:
        so_far = (progress.team_stats.get(team_id) or {}).get("FPTS", 0.0)
        slots = remaining_slots(slots, progress.slots_used.get(team_id))
    locked = [p for p in team.roster if p.id in finished]
    proj = {p.id: pts for p in team.roster if p.id not in finished
            and (pts := sport.week_points(p, week, league)) is not None}
    by_id = {p.id: p for p in team.roster}
    candidates = [by_id[pid] for pid in proj]
    opp_id = league.opponent(team_id, week)
    usual = frozenset(p.id for p, _ in optimal_lineup([(p, proj[p.id]) for p in candidates], slots))
    if not candidates:
        return StartSit(week, opp_id, "chance to win", 0.0, 0.0, locked=locked,
                        note="Nobody left to start: every game is over or nobody has one.")

    if opp_id is None and not ahead and week > league.regular_season_weeks and league.playoff_seeds:
        from fantasygm.engine.week import no_matchup_reason
        reason = no_matchup_reason(league, team_id)
        if not reason.startswith("The platform"):  # a bye, or out: this week's lineup counts for nothing
            return StartSit(week, None, "chance to win", 0.0, 0.0, locked=locked,
                            note=f"{reason} Your lineup doesn't count this week.")

    rand = RandomSource(seed)
    draws = sport.player_draws(candidates, week, league, rand, n)
    if opp_id is not None:
        theirs = sport.sample_team_week(league.team(opp_id), week, league, RandomSource(seed), n)["FPTS"]
        note = None
    else:  # no opponent set (a bye, or the bracket isn't out): the league's typical playoff team
        others = [t for t in league.teams if t.id != team_id and t.id not in league.eliminated]
        theirs = np.mean([sport.sample_team_week(t, week, league, RandomSource(seed), n)["FPTS"] for t in others],
                         axis=0)
        note = ("Next round's opponent isn't set yet: lineups are judged against an average playoff team."
                if ahead and week > league.regular_season_weeks
                else "No opponent set this week: lineups are judged against an average team.")

    def total(ids) -> np.ndarray:
        return so_far + sum((draws[pid] for pid in ids), np.zeros(n))

    def score(ids) -> float:
        return _chance(total(ids), theirs)

    def feasible(ids) -> bool:
        return assign_exact([by_id[pid] for pid in ids], slots) is not None

    best = _search(usual, list(proj), score, feasible)
    best_value, usual_value = score(best), score(usual)
    picks = assign_exact([by_id[pid] for pid in best], slots) or []
    order = {s: i for i, s in enumerate(slots)}
    lineup = sorted((SlotPick(s, p, proj[p.id], p.injury_status) for s, p in picks), key=lambda x: order.get(x.slot, 99))
    bench = sorted((SlotPick("BN", by_id[pid], proj[pid], by_id[pid].injury_status) for pid in proj if pid not in best),
                   key=lambda x: -x.projection)
    win_now = best_value
    mine_best = total(best)

    def explain(a: str, b: str, change: float) -> str:
        pa, pb = proj[a], proj[b]
        da, db = draws[a], draws[b]
        rest = mine_best - (da if a in best else 0.0) - (db if b in best else 0.0)  # the rest of the lineup
        sa, sb = float(np.std(da)), float(np.std(db))
        bits = [f"{by_id[a].name} projects {pa:.1f} (± {sa:.1f}), {by_id[b].name} {pb:.1f} (± {sb:.1f})"]
        if change <= 0:  # a close call, not a recommendation: just the numbers
            return bits[0] + "."
        if pa < pb:
            if win_now < 0.5 and sa > sb:
                bits.append("you're the underdog, so his bigger range is worth more than the points")
            elif win_now >= 0.5 and sa < sb:
                bits.append("you're the favorite, so his steadier week is worth more than the points")
        ca, cb = np.corrcoef(da, theirs)[0, 1], np.corrcoef(db, theirs)[0, 1]
        if ca - cb < -0.1:
            bits.append(f"his week moves against your opponent's lineup (correlation {ca:+.2f} vs {cb:+.2f})")
        ra, rb = np.corrcoef(da, rest)[0, 1], np.corrcoef(db, rest)[0, 1]
        if abs(ra - rb) > 0.1:
            bits.append(f"he moves {'with' if ra > rb else 'less with'} the rest of your lineup "
                        f"(correlation {ra:+.2f} vs {rb:+.2f})")
        return "; ".join(bits) + "."

    changes = []
    for a, b in _pair(best - usual, usual - best, by_id, slots):
        trial = (usual - {b}) | {a}
        change = score(trial) - usual_value if feasible(trial) else best_value - usual_value
        changes.append(Swap(by_id[a], by_id[b], change, proj[a] - proj[b], reason=explain(a, b, change),
                            win_change=change))

    close = []
    for s in best:
        alts = [(score((best - {s}) | {b}), b) for b in proj if b not in best and feasible((best - {s}) | {b})]
        if alts:
            v, b = max(alts)
            if best_value - v <= CLOSE_CALL:
                close.append(Swap(by_id[b], by_id[s], v - best_value, proj[b] - proj[s],
                                  reason=explain(b, s, v - best_value), win_change=v - best_value))
    close.sort(key=lambda x: -x.change)
    return StartSit(week, opp_id, "chance to win", best_value, usual_value, lineup, bench, [], changes, close,
                    locked, note, win_change=best_value - usual_value)


def _pair(ins: frozenset, outs: frozenset, by_id: dict, slots: dict) -> list[tuple[str, str]]:
    """Match players coming in with players going out, same position first."""
    ins, outs = list(ins), list(outs)
    pairs = []
    for a in sorted(ins):
        same = [b for b in outs if set(by_id[a].positions) & set(by_id[b].positions)]
        b = (same or outs or [None])[0]
        if b is None:
            break
        outs.remove(b)
        pairs.append((a, b))
    return pairs


# --- Basketball ---

def _basketball(league: League, sport: BasketballModule, team_id: str, n: int, seed: int,
                today: date | None) -> StartSit:
    week = league.current_week
    team = league.team(team_id)
    opp_id = league.opponent(team_id, week)
    if opp_id is None:
        from fantasygm.engine.week import no_matchup_reason
        return StartSit(week, None, "", 0.0, 0.0, note=no_matchup_reason(league, team_id))
    slots = league.scoring.lineup_slots
    if not slots or getattr(sport.projections, "game_days", None) is None:
        return StartSit(week, opp_id, "", 0.0, 0.0,
                        note="Daily start/sit needs the NBA schedule and the league's lineup slots.")
    points = league.scoring.points if league.scoring.scoring_type is ScoringType.H2H_POINTS else None
    each_counts = league.scoring.scoring_type is ScoringType.H2H_CATEGORIES
    objective = "categories expected" if each_counts else "chance to win"
    lines = sport.matchup_stats(league)

    # Every healthy player's remaining games, simulated together per player.
    healthy = [p for p in team.roster if p.available(week) and sport.projections.per_game(p)]
    rand = RandomSource(seed)
    games: dict[tuple[str, date], dict[str, np.ndarray]] = {}
    days_of: dict[str, list[date]] = {}
    for p in healthy:
        days = sorted(sport._days(p, week, league, "remaining") or ())
        if today is not None:
            days = [d for d in days if d >= today]
        days = sorted(set(days) & _window(team, p.id, days))
        if not days:
            continue
        per_game: list = []
        sample_week(rand.for_player(p.id, week), sport.game_lines(p, week, len(days), days), n, points,
                    per_game=per_game)
        for d, line in zip(days, per_game):
            games[(p.id, d)] = line
        days_of[p.id] = days
    if not games:
        return StartSit(week, opp_id, objective, 0.0, 0.0, note="Nobody on your roster has a game left this week.")
    so_far = sport.week_so_far(team, league) if league.progress_for(week) else None
    theirs = sport.sample_team_week(league.team(opp_id), week, league, RandomSource(seed), n)
    stats = ["FPTS"] if points is not None else sorted({k for g in games.values() for k in g})
    base = {k: np.full(n, float((so_far or {}).get(k, 0.0))) for k in stats}

    def objective_of(totals) -> float:
        if points is not None:
            return _chance(totals["FPTS"], theirs["FPTS"])
        won, lost = np.zeros(n), np.zeros(n)
        for _, value, higher in lines:
            d = value(totals) - value(theirs)
            d = d if higher else -d
            won += d > 0
            lost += d < 0
        return float(np.mean(won)) if each_counts else float(np.mean(won > lost) + 0.5 * np.mean(won == lost))

    def win_of(totals) -> float:
        """The chance to win the matchup (the objective itself, except where each category counts)."""
        if not each_counts:
            return objective_of(totals)
        won, lost = np.zeros(n), np.zeros(n)
        for _, value, higher in lines:
            d = value(totals) - value(theirs)
            d = d if higher else -d
            won += d > 0
            lost += d < 0
        return float(np.mean(won > lost) + 0.5 * np.mean(won == lost))

    by_id = {p.id: p for p in healthy}
    all_days = sorted({d for _, d in games})
    value = {p.id: sport.player_value(p, league) for p in healthy}
    usual: dict[date, frozenset] = {}
    for d in all_days:
        playing = [(by_id[pid], value[pid]) for pid in days_of if d in days_of[pid]]
        usual[d] = frozenset(p.id for p, _ in _fill(playing, slots))

    def totals_for(choice: dict[date, frozenset]):
        out = {k: v.copy() for k, v in base.items()}
        for d, ids in choice.items():
            for pid in ids:
                for k in stats:
                    out[k] += games[(pid, d)].get(k, 0.0)
        return out

    def score(choice) -> float:
        return objective_of(totals_for(choice))

    # Each crowded day in turn, the others held at the current choice; repeat until settled.
    choice = dict(usual)
    for _ in range(MAX_ROUNDS):
        changed = False
        for d in all_days:
            playing = [pid for pid in days_of if d in days_of[pid]]
            if len(playing) <= starting_slots(slots) and assign_exact([by_id[x] for x in playing], slots):
                continue  # everyone playing can start

            def day_score(ids, d=d):
                return score({**choice, d: ids})

            def feasible(ids):
                return assign_exact([by_id[pid] for pid in ids], slots) is not None

            new = _search(choice[d], playing, day_score, feasible)
            if new != choice[d]:
                choice[d], changed = new, True
        if not changed:
            break

    best_value, usual_value = score(choice), score(usual)
    usual_win = win_of(totals_for(usual))
    best_win = win_of(totals_for(choice))
    days_out, changes, close = [], [], []
    for d in all_days:
        playing = [pid for pid in days_of if d in days_of[pid]]
        picks = assign_exact([by_id[pid] for pid in choice[d]], slots) or []
        starters = [SlotPick(s, p, value[p.id], p.injury_status) for s, p in picks]
        sitting = [SlotPick("BN", by_id[pid], value[pid], by_id[pid].injury_status)
                   for pid in playing if pid not in choice[d]]
        days_out.append((d, starters, sitting))
        for a, b in _pair(choice[d] - usual[d], usual[d] - choice[d], by_id, slots):
            trial = {**usual, d: (usual[d] - {b}) | {a}}
            trial_totals = totals_for(trial)
            change = objective_of(trial_totals) - usual_value
            changes.append(Swap(by_id[a], by_id[b], change, value[a] - value[b], d,
                                _bball_reason(by_id[a], by_id[b], d, change, objective, totals_for(choice),
                                              totals_for({**choice, d: (choice[d] - {a}) | {b}}), lines, theirs),
                                win_change=win_of(trial_totals) - usual_win))
        for s in choice[d]:
            alts = []
            for b in playing:
                if b in choice[d]:
                    continue
                ids = (choice[d] - {s}) | {b}
                if assign_exact([by_id[x] for x in ids], slots) is not None:
                    alts.append((score({**choice, d: ids}), b, ids))
            if alts:
                v, b, ids = max(alts, key=lambda x: (x[0], x[1]))
                if best_value - v <= CLOSE_CALL / 2:
                    close.append(Swap(by_id[b], by_id[s], v - best_value, value[b] - value[s], d,
                                      win_change=win_of(totals_for({**choice, d: ids})) - best_win))
    close.sort(key=lambda x: -x.change)
    return StartSit(week, opp_id, objective, best_value, usual_value, days=days_out, changes=changes,
                    close_calls=close[:8], win_change=best_win - usual_win)


def _window(team: Team, pid: str, days: list[date]) -> set[date]:
    first, last = team.windows.get(pid, (None, None))
    return {d for d in days if (first is None or d >= first) and (last is None or d <= last)}


def _fill(playing, slots):
    from fantasygm.sports.lineup import fill_lineup
    return fill_lineup(playing, slots)


def _bball_reason(a: Player, b: Player, d: date, change: float, objective: str, with_a, with_b, lines,
                  theirs) -> str:
    moved = []
    for stat, value, higher in lines:
        da, db = value(with_a) - value(theirs), value(with_b) - value(theirs)
        if not higher:
            da, db = -da, -db
        pa, pb = float(np.mean(da > 0)), float(np.mean(db > 0))
        if abs(pa - pb) >= 0.02:
            moved.append((stat, pb, pa))
    moved.sort(key=lambda m: -abs(m[2] - m[1]))
    helps = ", ".join(f"{s} {b:.0%}→{a:.0%}" for s, b, a in moved if a > b)
    costs = ", ".join(f"{s} {b:.0%}→{a:.0%}" for s, b, a in moved if a < b)
    # The chance to win shows as a chip beside the reason; categories expected stays in it.
    amount = f" ({change:+.2f} categories)" if objective == "categories expected" else ""
    parts = [f"{DAY_NAMES[d.weekday()]}: start {a.name} over {b.name}{amount}"]
    if helps:
        parts.append("helps " + helps)
    if costs:
        parts.append("costs " + costs)
    return "; ".join(parts) + "."
