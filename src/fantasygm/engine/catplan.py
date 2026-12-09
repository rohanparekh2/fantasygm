"""The rest-of-season category plan, for category leagues.

Which categories decide your season? Each one is pushed a little (half a standard deviation of a
typical week's difference between you and another team) in your simulated weeks: how many more
categories (or matchups) does that win in your regular-season matchups left, and how much does it
raise your chance to beat each team you could meet in the playoffs? Those are turned into title
odds: regular-season wins by a simulation of the season with your team pushed in every category,
playoff wins by your chance of going on to win the title from each round. Close categories against
the teams you'd likely meet are worth the most; ones you win or lose regardless are worth little,
so they are what to trade from. (Re-simulating the season for each category gives the same answer
with far more noise: a push changes too few simulated seasons.)

Those worths price every player for your team: his weekly production in each category times what
that category is worth, with his games in the playoff weeks counting toward the playoff part,
measured against the best free agent. (On 300 random pickups and trades in the demo league, the
difference in fit predicted the simulated change in odds with r = 0.9 and a slope near 1.) A
player who fits you better than his overall value suggests is a target; one of yours who fits you
worse is worth more to someone else.

Moves: fit picks the players to try (free agents and targets who fit, your players who fit worst
for their value), and the general screen behind pickups and the trade finder (the change in weekly
strength) picks which of those moves to simulate in full. On random moves that screen ranks
simulated value better than fit does (rank correlation 0.95 against 0.86).
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Callable

import numpy as np

from fantasygm.engine.moves import PLAYOFF_WEIGHT, PickupSuggestion, evaluate_add_drop, with_week_change
from fantasygm.engine.search import TradeSuggestion
from fantasygm.engine.search import with_week_change as trades_with_week_change
from fantasygm.engine.simulator import SampleCache, SeasonOutlook, simulate_season
from fantasygm.engine.trades import evaluate_trade, execute_trade
from fantasygm.engine.week import NO_VALUE
from fantasygm.models import League, Player, ScoringType, Team, Trade
from fantasygm.randomness import RandomSource
from fantasygm.sports.base import SportModule

NUDGE = 0.5  # a push, in standard deviations of a typical week's difference in the category
ROLE_COUNT = 3  # at most this many categories to push, and this many to give up
ROLE_GAP = 0.08  # ...and only those worth this much more (or less) than the average category
SAFE_RATE = 0.6  # a low-worth category won at least this often (against likely playoff opponents) is safe
LOST_RATE = 0.4  # one won less often than this is a punt
VALUE_TOLERANCE = 0.15  # how much player value a partner gives up, as a share of the league's spread


@dataclass(frozen=True)
class CategoryNeed:
    stat: str
    nudge: float  # one push: this much more a week (a share, for percentages); less, for turnovers
    win_rate: float  # in a typical week, against the rest of the league
    playoff_win_rate: float | None  # against the teams you'd likely meet in the playoffs
    regular_wins: float  # a push: more categories won (matchups, in most-categories leagues) this season
    playoff_win_change: float  # a push: change in the chance to beat a likely playoff opponent
    playoff_odds_change: float  # a push, every week left
    title_odds_change: float  # a push, every week left
    title_from_playoffs: float  # the part of title_odds_change from the playoff weeks
    role: str  # "push"; "hold"; worth little: "spare" (won anyway), "punt" (lost anyway) or "low"

    @property
    def worth(self) -> float:
        """Title odds plus a quarter of playoff odds, the same ranking as pickups and trades."""
        return self.title_odds_change + PLAYOFF_WEIGHT * self.playoff_odds_change


@dataclass(frozen=True)
class PlayoffOpponent:
    team_id: str
    meet: float  # chance you play them in the playoffs
    win: float  # your chance to beat them in a playoff week
    categories: dict[str, float]  # your chance to win each category against them


@dataclass(frozen=True)
class Fit:
    player: Player
    team_id: str | None  # None for a free agent
    fit: float  # worth to your team over the best free agent: title odds (+ a quarter of playoff odds) on a
    # straight line, so right for ordinary swaps and too high for stars; for comparing players
    expected: float  # the worth his overall value alone would suggest
    helps: tuple[str, ...]  # the categories most of his worth to you comes from

    @property
    def surplus(self) -> float:
        return self.fit - self.expected


@dataclass(frozen=True)
class CategoryPlan:
    team_id: str
    playoff_odds: float
    title_odds: float
    needs: list[CategoryNeed]
    opponents: list[PlayoffOpponent]
    keep: list[Fit]  # your players, best fit first
    sell: list[Fit]  # yours that fit you worse than their value
    targets: list[Fit]  # other teams' players that fit you better than their value
    pickups: list[PickupSuggestion]
    trades: list[TradeSuggestion]
    note: str | None = None


class _Pushed(SampleCache):
    """A frozen cache whose draws for one team, in some weeks, are better in one category."""

    def __init__(self, base: SampleCache, team_id: str, weeks: set[int], cat, amount: float):
        super().__init__()
        self.frozen = True
        self.base, self.team_id, self.weeks, self.cat, self.amount = base, team_id, weeks, cat, amount

    def sample(self, sport, team, week, league, rand, n):
        stats = self.base.sample(sport, team, week, league, rand, n)
        if team.id != self.team_id or week not in self.weeks:
            return stats
        out = dict(stats)
        sign = 1.0 if self.cat.higher_is_better else -1.0
        if self.cat.is_ratio:  # more makes on the same attempts
            out[self.cat.makes] = stats[self.cat.makes] + sign * self.amount * stats[self.cat.attempts]
        else:
            out[self.cat.stat] = stats[self.cat.stat] + sign * self.amount
        return out


def category_plan(
    league: League,
    sport: SportModule,
    team_id: str,
    *,
    n_sims: int = 2000,
    seed: int = 0,
    baseline: SeasonOutlook | None = None,
    cache: SampleCache | None = None,
    verify: int = 8,
    progress: Callable[[int, int], None] | None = None,
) -> CategoryPlan:
    """The categories that decide the team's season, who it would meet in the playoffs, and the
    players and moves that fit. `verify` is how many pickups and how many trades are simulated."""
    if league.scoring.scoring_type is ScoringType.H2H_POINTS or not hasattr(sport, "category_rates"):
        raise NotImplementedError("The category plan is for category leagues.")
    if baseline is None or cache is None:
        cache = SampleCache()
        baseline = simulate_season(league, sport, n_sims, seed, cache)
        cache.freeze()
    n_sims, seed = baseline.n_sims, baseline.seed
    tracked = simulate_season(league, sport, n_sims, seed, cache, track=team_id)
    me = league.team(team_id)
    mine = tracked.teams[team_id]
    cats = list(sport.categories(league))

    regular = {w for w in range(league.current_week + 1, league.regular_season_weeks + 1)}
    playoff = {w for w in league.playoff_weeks() if w > league.current_week}
    reg_weeks, po_weeks = _matchup_diffs(league, sport, me, cache, seed, n_sims, regular, tracked)
    opponents = _playoff_opponents(po_weeks)
    note = _note(mine, regular, playoff)

    rates = sport.category_rates(me, league)
    po_rates = _weighted_rates(opponents, cats)
    spread = _spread(reg_weeks, po_weeks) or _week_spread(sport, league, me, cats)
    pushes = {c.stat: NUDGE * spread[c.stat] for c in cats}
    reg_wins = _regular_gains(league, reg_weeks, pushes)
    po_gain, po_title = _playoff_gains(po_weeks, pushes, tracked, mine)
    per_win = _per_win(league, sport, team_id, cats, pushes, cache, n_sims, seed, mine, regular, reg_wins)

    needs = []
    per_unit: dict[str, tuple[float, float]] = {}  # stat -> (regular-season, playoff) worth per unit
    for cat in cats:
        amount = pushes[cat.stat]
        reg_title, reg_playoff = per_win[0] * reg_wins[cat.stat], per_win[1] * reg_wins[cat.stat]
        title = reg_title + po_title[cat.stat]
        if amount > 0 and not note:
            per_unit[cat.stat] = ((reg_title + PLAYOFF_WEIGHT * reg_playoff) / amount, po_title[cat.stat] / amount)
        else:
            per_unit[cat.stat] = (0.0, 0.0)
        needs.append(CategoryNeed(
            cat.stat, amount, rates[cat.stat], po_rates.get(cat.stat),
            regular_wins=reg_wins[cat.stat], playoff_win_change=po_gain[cat.stat],
            playoff_odds_change=reg_playoff, title_odds_change=title, title_from_playoffs=po_title[cat.stat],
            role="hold",
        ))
    needs = _roles(needs)

    fits = _fits(league, sport, me, cats, per_unit, playoff)
    keep = sorted((f for f in fits if f.team_id == team_id), key=lambda f: f.fit, reverse=True)
    sell = sorted((f for f in keep if f.surplus < 0 and f.expected > 0), key=lambda f: f.surplus)[:4]
    targets = sorted(
        (f for f in fits if f.team_id not in (None, team_id) and f.fit > 0 and f.surplus > 0),
        key=lambda f: f.surplus, reverse=True,
    )[:8]

    pickups: list[PickupSuggestion] = []
    trades: list[TradeSuggestion] = []
    if verify and not note:
        by_id = {f.player.id: f for f in fits}
        pickup_pairs = _pickup_pairs(league, sport, me, keep, by_id, verify)
        trade_cands = _trade_candidates(league, sport, me, keep, fits, by_id, verify)
        total, done = len(pickup_pairs) + len(trade_cands), 0
        for add, drop in pickup_pairs:
            done += 1
            if progress:
                progress(done, total)
            impact = evaluate_add_drop(league, sport, team_id, add.id, drop.id, n_sims, seed, baseline, cache)
            s = PickupSuggestion(add, drop, impact)
            if s.score > 0 and all(o.add.id != add.id or o.rank < s.rank for o in pickups):
                pickups = [o for o in pickups if o.add.id != add.id] + [s]
        for trade in trade_cands:
            done += 1
            if progress:
                progress(done, total)
            impacts = evaluate_trade(league, sport, trade, n_sims, seed, baseline=baseline, cache=cache)
            s = TradeSuggestion(trade, impacts, team_id)
            if s.score > 0 and s.partner.expected_wins_change >= 0:
                trades.append(s)
        pickups.sort(key=lambda s: s.rank, reverse=True)
        pickups = with_week_change(league, sport, team_id, pickups[:4], seed)
        trades = trades_with_week_change(league, sport, trades[:4], seed)
        trades.sort(key=lambda s: s.score, reverse=True)

    return CategoryPlan(
        team_id, mine.playoff_odds, mine.title_odds, needs, opponents,
        keep=keep, sell=sell, targets=targets, pickups=pickups[:4], trades=trades[:4], note=note,
    )


def _note(mine, regular: set[int], playoff: set[int]) -> str | None:
    if not regular and not playoff:
        return "The season is over."
    if mine.title_odds == 0 and mine.playoff_odds == 0:
        return "No simulated season ends with this team in the playoffs, so no category changes its odds."
    return None


def _diffs(sport: SportModule, league: League, a, b) -> dict[str, np.ndarray]:
    out = {}
    for stat, value, higher in sport.matchup_stats(league):
        d = np.asarray(value(a) - value(b), dtype=float)
        out[stat] = d if higher else -d
    return out


def _matchup_diffs(league, sport, me: Team, cache, seed, n, regular: set[int], tracked: SeasonOutlook):
    """The team's simulated weeks: each regular-season matchup left, as category differences, and
    each possible playoff matchup as (week, opponent, chance of meeting, differences, chance to win)."""
    rand = RandomSource(seed)
    reg = []
    for m in league.remaining_matchups():
        if m.week in regular and me.id in (m.team_a, m.team_b):
            opp = league.team(m.team_b if m.team_a == me.id else m.team_a)
            reg.append(_diffs(sport, league, cache.sample(sport, me, m.week, league, rand, n),
                              cache.sample(sport, opp, m.week, league, rand, n)))
    po = []
    for week, chances in sorted(tracked.meetings.items()):
        mine = cache.sample(sport, me, week, league, rand, n)
        for opp_id, chance in chances.items():
            theirs = cache.sample(sport, league.team(opp_id), week, league, rand, n)
            r = sport.score_matchup(mine, theirs, league.scoring)
            win = float(np.mean((r.wins > r.losses) + 0.5 * (r.wins == r.losses)))
            po.append((week, opp_id, chance, _diffs(sport, league, mine, theirs), win))
    return reg, po


def _spread(reg, po) -> dict[str, float] | None:
    """A typical week's standard deviation in each category's difference, from the simulated weeks
    themselves (the analytic moments understate some categories far more than others)."""
    if reg:
        return {s: float(np.mean([np.std(d[s]) for d in reg])) for s in reg[0]}
    total = sum(c for _, _, c, _, _ in po)
    if total > 0:
        return {s: float(sum(c * np.std(d[s]) for _, _, c, d, _ in po) / total) for s in po[0][3]}
    return None


def _playoff_opponents(po) -> list[PlayoffOpponent]:
    """Who the team would meet in the playoffs, and how each playoff week against them goes."""
    meet: dict[str, float] = {}
    wins: dict[str, float] = {}
    by_cat: dict[str, dict[str, float]] = {}
    for _, opp_id, chance, d, win in po:
        meet[opp_id] = meet.get(opp_id, 0.0) + chance
        wins[opp_id] = wins.get(opp_id, 0.0) + chance * win
        row = by_cat.setdefault(opp_id, {})
        for stat, diff in d.items():
            row[stat] = row.get(stat, 0.0) + chance * float(np.mean((diff > 0) + 0.5 * (diff == 0)))
    out = [
        PlayoffOpponent(tid, m, wins[tid] / m, {s: v / m for s, v in by_cat[tid].items()})
        for tid, m in meet.items()
    ]
    return sorted(out, key=lambda o: o.meet, reverse=True)


def _wins(diffs: dict[str, np.ndarray], each_counts: bool) -> float:
    """Expected categories won, or the chance to win the matchup on categories."""
    won = {s: (d > 0) + 0.5 * (d == 0) for s, d in diffs.items()}
    if each_counts:
        return float(sum(np.mean(w) for w in won.values()))
    margin = sum(2 * w - 1 for w in won.values())
    return float(np.mean((margin > 0) + 0.5 * (margin == 0)))


def _pushed_gains(diffs: dict[str, np.ndarray], pushes: dict[str, float], each_counts: bool) -> dict[str, float]:
    base = _wins(diffs, each_counts)
    out = {}
    for stat, d in diffs.items():
        out[stat] = _wins({**diffs, stat: d + pushes[stat]}, each_counts) - base if pushes[stat] > 0 else 0.0
    return out


def _regular_gains(league, reg, pushes) -> dict[str, float]:
    """Categories (or, in most-categories leagues, matchups) a push wins over the regular season left."""
    each = league.scoring.scoring_type is ScoringType.H2H_CATEGORIES
    out = dict.fromkeys(pushes, 0.0)
    for d in reg:
        for stat, g in _pushed_gains(d, pushes, each).items():
            out[stat] += g
    return out


def _playoff_gains(po, pushes, tracked: SeasonOutlook, mine_outlook):
    """A push's change in the chance to beat a likely playoff opponent (averaged over who you'd
    meet), and in title odds: each round's change times the chance of winning the title from there."""
    weeks = sorted(tracked.meetings)
    playing = {w: sum(tracked.meetings[w].values()) for w in weeks}
    total = sum(playing.values())
    gain = dict.fromkeys(pushes, 0.0)
    title = dict.fromkeys(pushes, 0.0)
    for week, _, chance, d, _ in po:
        # The chance of the title once this round is won: 1 in the final, else title odds over
        # the chance of playing the next round.
        i = weeks.index(week)
        after = 1.0 if i == len(weeks) - 1 else mine_outlook.title_odds / max(playing[weeks[i + 1]], 1e-9)
        for stat, g in _pushed_gains(d, pushes, False).items():
            gain[stat] += chance * g / total
            title[stat] += chance * g * min(after, 1.0)
    return gain, title


def _per_win(league, sport, team_id, cats, pushes, cache, n, seed, mine, weeks: set[int], reg_wins):
    """Title and playoff odds per regular-season win (category or matchup): from one season simulated
    with the team pushed in every category in the weeks left, which wins it reg_wins' sum more."""
    gained = sum(reg_wins.values())
    if not weeks or gained <= 0:
        return 0.0, 0.0
    c = cache
    for cat in cats:
        if pushes[cat.stat] > 0:
            c = _Pushed(c, team_id, weeks, cat, pushes[cat.stat])
    after = simulate_season(league, sport, n, seed, c).teams[team_id]
    wins = after.expected_wins - mine.expected_wins
    if wins <= 0:
        return 0.0, 0.0
    return (after.title_odds - mine.title_odds) / wins, (after.playoff_odds - mine.playoff_odds) / wins


def _weighted_rates(opponents: list[PlayoffOpponent], cats) -> dict[str, float]:
    total = sum(o.meet for o in opponents)
    if total <= 0:
        return {}
    return {c.stat: sum(o.meet * o.categories.get(c.stat, 0.5) for o in opponents) / total for c in cats}


def _week_spread(sport, league: League, me: Team, cats) -> dict[str, float]:
    """The standard deviation of a typical week's difference between the team and an average other
    team, from the analytic moments: for when there are no simulated weeks left to measure."""
    from fantasygm.sports.basketball import _pct_moments

    mine = sport.week_moments(me, league)
    others = [sport.week_moments(t, league) for t in league.teams if t.id != me.id]
    out = {}
    for cat in cats:
        if cat.is_ratio:
            var = _pct_moments(mine, cat)[1] + np.mean([_pct_moments(o, cat)[1] for o in others])
        else:
            var = mine[cat.stat][1] + np.mean([o[cat.stat][1] for o in others])
        out[cat.stat] = float(np.sqrt(var))
    return out


def _roles(needs: list[CategoryNeed]) -> list[CategoryNeed]:
    """Push the few categories worth clearly more than the average one. The few worth clearly less
    are the ones to give up: safe if you win them anyway, a punt if you lose them anyway."""
    ranked = sorted(needs, key=lambda n: n.worth, reverse=True)
    mean = sum(n.worth for n in needs) / max(len(needs), 1)
    out = []
    for i, n in enumerate(ranked):
        rate = n.playoff_win_rate if n.playoff_win_rate is not None else n.win_rate
        role = "hold"
        if mean > 0 and i < ROLE_COUNT and n.worth >= (1 + ROLE_GAP) * mean:
            role = "push"
        elif mean > 0 and i >= len(ranked) - ROLE_COUNT and n.worth <= (1 - ROLE_GAP) * mean:
            role = "spare" if rate >= SAFE_RATE else "punt" if rate < LOST_RATE else "low"
        out.append(CategoryNeed(**{**n.__dict__, "role": role}))
    return out


def _fits(league: League, sport, me: Team, cats, per_unit, playoff: set[int]) -> list[Fit]:
    """Every player's worth to the team, by category, and what his overall value would suggest."""
    from fantasygm.sports.basketball import _stat

    proj = sport.projections
    moments = sport.week_moments(me, league)
    owner = {p.id: t.id for t in league.teams for p in t.roster}
    players = [p for t in league.teams for p in t.roster] + list(league.free_agents)
    weeks = sorted(playoff)

    rows = []
    for p in players:
        per_game = proj.per_game(p)
        if not per_game or sport.player_value(p, league) < NO_VALUE:
            continue
        reg_games = sport.typical_games(p, league)
        po_games = (sum(proj.games_in_week(p, w) for w in weeks if p.available(w)) / len(weeks)) if weeks else 0.0
        parts = {}
        for cat in cats:
            if cat.is_ratio:
                makes, attempts = moments[cat.makes][0], moments[cat.attempts][0]
                if attempts <= 0:
                    continue
                per = (_stat(per_game, cat.makes) - _stat(per_game, cat.attempts) * makes / attempts) / attempts
            else:
                per = _stat(per_game, cat.stat)
            per = per if cat.higher_is_better else -per
            reg, po = per_unit[cat.stat]
            parts[cat.stat] = per * (reg * reg_games + po * po_games)
        fit = sum(parts.values())
        helps = tuple(s for s, v in sorted(parts.items(), key=lambda x: -x[1])[:2] if v > 0)
        rows.append((p, owner.get(p.id), fit, sport.player_value(p, league), helps))

    rostered = [(v, f) for p, tid, f, v, _ in rows if tid is not None]
    if len(rostered) >= 2:
        slope, intercept = np.polyfit([v for v, _ in rostered], [f for _, f in rostered], 1)
    else:
        slope, intercept = 0.0, 0.0
    # Only differences mean anything (a straight line through what a whole player produces), so
    # measure from the best free agent: a player's fit is what replacing him with that one would cost.
    best_free = max((f for _, tid, f, _, _ in rows if tid is None), default=0.0)
    return [Fit(p, tid, float(f - best_free), float(intercept + slope * v - best_free), helps)
            for p, tid, f, v, helps in rows]


def _ranked(scored: list[tuple[float, str, object]], per_key: int, k: int) -> list:
    """The k best by screen score, at most per_key for each key (a pickup, a partner)."""
    out, seen = [], {}
    for _, key, item in sorted(scored, key=lambda x: x[0], reverse=True):
        if seen.get(key, 0) < per_key:
            out.append(item)
            seen[key] = seen.get(key, 0) + 1
        if len(out) >= k:
            break
    return out


def _pickup_pairs(league, sport, me: Team, keep: list[Fit], by_id, k: int) -> list[tuple[Player, Player]]:
    """Free agents who fit (and the best by overall value), each with the drops that fit the team
    least or are out: ranked by the general screen (the change in weekly strength), which ranks
    moves better than fit's straight line."""
    from fantasygm.engine.moves import execute_add_drop
    from fantasygm.engine.week import drop_candidates

    free = [by_id[p.id] for p in league.free_agents if p.id in by_id]
    adds = {f.player.id: f.player for f in sorted(free, key=lambda f: f.fit, reverse=True)[:12]}
    for p in sorted((f.player for f in free), key=lambda p: sport.player_value(p, league), reverse=True)[:6]:
        adds.setdefault(p.id, p)
    drops = {f.player.id: f.player for f in sorted((f for f in keep if not f.player.injured_slot), key=lambda f: f.fit)[:3]}
    for p in drop_candidates(league, sport, me, 3):
        drops.setdefault(p.id, p)

    moments = {t.id: sport.week_moments(t, league) for t in league.teams}
    base = sport.strength(me, league, moments)
    scored = []
    for add in adds.values():
        for drop in drops.values():
            after = execute_add_drop(league, me.id, add.id, drop.id)
            mine = sport.week_moments(after.team(me.id), after)
            gain = sport.strength(after.team(me.id), after, {**moments, me.id: mine}) - base
            if gain > 0:
                scored.append((gain, add.id, (add, drop)))
    return _ranked(scored, 2, k)


def _trade_candidates(league, sport, me: Team, keep: list[Fit], fits: list[Fit], by_id, k: int) -> list[Trade]:
    """One-for-one and two-for-one deals toward players who fit: giving the players who fit the
    team least for their value, getting those who fit it most. Kept where the partner gives up no
    player value beyond the usual tolerance and gets no weaker, and ranked by the general screen
    (the change in the team's weekly strength)."""
    from fantasygm.engine.search import _value_spread

    value = {p.id: sport.player_value(p, league) for p in league.all_players}
    tolerance = VALUE_TOLERANCE * _value_spread(league.all_players, sport, league)
    moments = {t.id: sport.week_moments(t, league) for t in league.teams}
    strength = {t.id: sport.strength(t, league, moments) for t in league.teams}

    chips = [f.player for f in sorted(keep, key=lambda f: f.surplus)[:5] if f.expected > 0]
    gives = [(p,) for p in chips] + list(combinations(chips, 2))
    scored = []
    for partner in league.teams:
        if partner.id == me.id:
            continue
        wanted = sorted((f for f in fits if f.team_id == partner.id and f.fit > 0), key=lambda f: f.surplus,
                        reverse=True)[:4]
        for get in wanted:
            for give in gives:
                if sum(value[p.id] for p in give) - value[get.player.id] < -tolerance:
                    continue
                trade = Trade.two_team(me.id, [p.id for p in give], partner.id, [get.player.id])
                after, _ = execute_trade(league, trade, sport)
                after_moments = {**moments, partner.id: sport.week_moments(after.team(partner.id), after),
                                 me.id: sport.week_moments(after.team(me.id), after)}
                gain = sport.strength(after.team(me.id), after, after_moments) - strength[me.id]
                if gain <= 0 or sport.strength(after.team(partner.id), after, after_moments) < strength[partner.id]:
                    continue
                scored.append((gain, partner.id, trade))
    return _ranked(scored, 2, k)
