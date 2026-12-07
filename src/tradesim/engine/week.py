"""This week's matchup: odds in every category, and free agents who'd swing it.

Everything here simulates only the current week, counting what's already been
scored (League.progress). Like the season simulator, each player's luck comes
from RandomSource, so comparing rosters (with and without a pickup) isolates
the pickup's effect.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from tradesim.models import League, Player, ScoringType, Team
from tradesim.randomness import RandomSource
from tradesim.sports.base import SportModule

NO_VALUE = -50.0  # player_value below this means no projection


@dataclass(frozen=True)
class StatOdds:
    stat: str
    higher_is_better: bool
    win: float  # chance of winning this line
    tie: float
    mine_now: float | None  # scored so far this week
    theirs_now: float | None
    mine_proj: float  # projected final total
    theirs_proj: float


@dataclass(frozen=True)
class MatchupOutlook:
    week: int
    team_id: str
    opponent_id: str
    kind: str  # "regular", "playoff" or "consolation"
    n_sims: int
    in_progress: bool
    win: float  # chance of winning the matchup (more categories, or more points)
    tie: float
    expected_wins: float  # categories won on average (0-1 in points leagues)
    stats: list[StatOdds]


@dataclass(frozen=True)
class StreamOption:
    add: Player
    drop: Player
    games_left: int | None
    win_change: float
    expected_wins_change: float
    stat_changes: list[tuple[str, float, float]]  # (stat, win chance before, after) for lines that move

    @property
    def score(self) -> float:
        return self.expected_wins_change if self.expected_wins_change else self.win_change


def no_matchup_reason(league: League, team_id: str) -> str:
    """Why a team has no matchup this week."""
    week = league.current_week
    if week <= league.regular_season_weeks:
        return "No matchup scheduled this week."
    seed = league.playoff_seeds.get(team_id)
    if team_id in league.eliminated or (league.playoff_seeds and (seed is None or seed > league.playoff_teams)):
        return "Your season is over: you're out of the playoffs."
    if seed is not None:
        return "You have a bye this round."
    return "The platform hasn't set this week's playoff matchups yet."


def week_started(league: League, week: int) -> bool:
    """Whether anything in the week has been played yet (so there are real stats to show)."""
    p = league.progress_for(week)
    if p is None:
        return False
    if p.as_of is not None:
        span = league.week_dates.get(week)
        return span is None or p.as_of > span[0]
    return bool(p.finished)


def _sample(sport: SportModule, team: Team, league: League, seed: int, n: int) -> dict[str, np.ndarray]:
    return sport.sample_team_week(team, league.current_week, league, RandomSource(seed), n)


def _line_wins(sport: SportModule, league: League, mine, theirs) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    out = {}
    for stat, value, higher in sport.matchup_stats(league):
        diff = value(mine) - value(theirs)
        if not higher:
            diff = -diff
        out[stat] = (diff > 0, diff == 0)
    return out


def matchup_outlook(
    league: League, sport: SportModule, team_id: str, n_sims: int = 4000, seed: int = 0
) -> MatchupOutlook | None:
    """Odds for the team's matchup this week (regular season or playoffs), or None if it has none."""
    week = league.current_week
    m = league.matchup_for(team_id, week)
    if m is None:
        return None
    opponent_id = m.team_b if m.team_a == team_id else m.team_a
    me, them = league.team(team_id), league.team(opponent_id)
    mine, theirs = _sample(sport, me, league, seed, n_sims), _sample(sport, them, league, seed, n_sims)
    result = sport.score_matchup(mine, theirs, league.scoring)
    lines = _line_wins(sport, league, mine, theirs)

    started = week_started(league, week)
    so_far_me = sport.week_so_far(me, league) if started else None
    so_far_them = sport.week_so_far(them, league) if started else None
    stats = []
    for stat, value, higher in sport.matchup_stats(league):
        won, tied = lines[stat]

        def now(so_far):
            if so_far is None:
                return None
            try:
                return float(value({k: np.float64(v) for k, v in so_far.items()}))
            except KeyError:
                return None

        stats.append(StatOdds(
            stat, higher, float(won.mean()), float(tied.mean()), now(so_far_me), now(so_far_them),
            float(np.mean(value(mine))), float(np.mean(value(theirs))),
        ))

    return MatchupOutlook(
        week=week, team_id=team_id, opponent_id=opponent_id, kind=m.kind, n_sims=n_sims,
        in_progress=started,
        win=float((result.wins > result.losses).mean()), tie=float((result.wins == result.losses).mean()),
        expected_wins=float(np.mean(result.wins)), stats=stats,
    )


def drop_candidates(league: League, sport: SportModule, team: Team, k: int = 3) -> list[Player]:
    """Who to drop for a pickup: anyone out for the week first, then the least valuable."""
    week = league.current_week
    out = [p for p in team.roster if not p.available(week)]
    rest = sorted((p for p in team.roster if p.available(week)), key=lambda p: sport.player_value(p, league))
    return (out + rest)[:k]


def stream_options(
    league: League,
    sport: SportModule,
    team_id: str,
    *,
    n_sims: int = 2000,
    seed: int = 0,
    drops: int = 3,
    top_k: int = 8,
    min_change: float = 0.03,
) -> list[StreamOption]:
    """Free-agent pickups that most improve this week's matchup."""
    week = league.current_week
    opponent_id = league.opponent(team_id, week)
    if opponent_id is None:
        return []
    me = league.team(team_id)
    theirs = _sample(sport, league.team(opponent_id), league, seed, n_sims)

    def evaluate(team: Team):
        mine = _sample(sport, team, league, seed, n_sims)
        r = sport.score_matchup(mine, theirs, league.scoring)
        lines = {s: float(w.mean()) for s, (w, _) in _line_wins(sport, league, mine, theirs).items()}
        return float((r.wins > r.losses).mean()), float(np.mean(r.wins)), lines

    base_win, base_exp, base_lines = evaluate(me)
    category_league = league.scoring.scoring_type is ScoringType.H2H_CATEGORIES
    options = []
    for add in league.free_agents:
        if not add.available(week) or sport.player_value(add, league) < NO_VALUE:
            continue
        games = sport.games_left(add, league)
        if games == 0:
            continue
        for drop in drop_candidates(league, sport, me, drops):
            team = replace(me, roster=[p for p in me.roster if p.id != drop.id] + [add])
            win, exp, lines = evaluate(team)
            changes = [(s, base_lines[s], lines[s]) for s in lines if abs(lines[s] - base_lines[s]) >= min_change]
            changes.sort(key=lambda c: abs(c[2] - c[1]), reverse=True)
            options.append(StreamOption(
                add, drop, games, win - base_win, (exp - base_exp) if category_league else 0.0, changes,
            ))

    # Best drop for each pickup, then the best pickups.
    best: dict[str, StreamOption] = {}
    for o in options:
        if o.add.id not in best or o.score > best[o.add.id].score:
            best[o.add.id] = o
    ranked = sorted((o for o in best.values() if o.score > 0), key=lambda o: o.score, reverse=True)
    return ranked[:top_k]
