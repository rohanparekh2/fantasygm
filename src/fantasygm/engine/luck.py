"""Luck: each team's record against the record its weekly scores deserved, and a weekly recap.

Every played week, each team's final line is compared with every other team's (all-play), scored the
way the league scores a matchup. A team's deserved result that week is its average against the whole
league; its luck is what it actually got from its scheduled opponent, minus that. Summed over the
season, luck is in the record's own units: matchups, or categories where each category counts.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from fantasygm.models import League, ScoringType, StatLine
from fantasygm.sports.base import SportModule


@dataclass(frozen=True)
class TeamLuck:
    team_id: str
    weeks: int  # played weeks with a result for this team
    wins: float  # actual, from the scheduled matchups (categories where each counts)
    losses: float
    ties: float
    all_play_wins: float  # against every other team, every week
    all_play_losses: float
    all_play_ties: float
    deserved_wins: float  # the all-play win rate, over the games actually played
    luck: float  # wins - deserved_wins
    points: float | None = None  # points scored, in a points league


@dataclass(frozen=True)
class LineResult:
    stat: str
    mine: float
    theirs: float
    result: str  # "win", "loss" or "tie"


@dataclass(frozen=True)
class WeekRecap:
    week: int
    team_id: str
    opponent_id: str
    result: str  # "win", "loss" or "tie"
    score: float  # points, or categories won
    opponent_score: float
    lines: list[LineResult]  # each category (or points)
    beat: int  # teams this week's line would have beaten
    lost_to: int
    teams: int  # other teams that played
    rank: int  # by teams beaten, 1 = best week in the league
    luck: float  # result minus the all-play rate, this week
    top_team: str  # the week's best line, by teams beaten
    luckiest: str | None  # the biggest result over its all-play rate, if anyone was lucky
    unluckiest: str | None


@dataclass(frozen=True)
class LuckReport:
    teams: dict[str, TeamLuck]
    recap: WeekRecap | None  # the last played week, for the team asked about
    weeks: list[int] = field(default_factory=list)


def _arrays(line: StatLine, league: League) -> dict[str, np.ndarray]:
    """A week's line as one-sample arrays. A percentage with no makes and attempts stands in for both."""
    out = {k: np.array([float(v)]) for k, v in line.items()}
    for c in league.scoring.categories:
        if c.is_ratio and (c.makes not in out or c.attempts not in out) and c.stat in out:
            out[c.makes], out[c.attempts] = out[c.stat], np.array([1.0])
    return out


def _result(sport: SportModule, league: League, a, b) -> tuple[float, float, float]:
    r = sport.score_matchup(a, b, league.scoring)
    return float(r.wins[0]), float(r.losses[0]), float(r.ties[0])


def _outcome(w: float, l: float) -> str:
    return "win" if w > l else "loss" if l > w else "tie"


def luck_report(league: League, sport: SportModule, team_id: str | None = None) -> LuckReport:
    points = league.scoring.scoring_type is ScoringType.H2H_POINTS
    each_counts = league.scoring.scoring_type is ScoringType.H2H_CATEGORIES
    totals = {t.id: dict(weeks=0, w=0.0, l=0.0, t=0.0, aw=0.0, al=0.0, at=0.0, deserved=0.0, pts=0.0)
              for t in league.teams}
    weekly: dict[int, dict[str, dict]] = {}
    for week in sorted(league.results):
        lines = league.results[week]
        try:
            arrays = {tid: _arrays(line, league) for tid, line in lines.items() if tid in totals}
            games = [m for m in league.schedule if m.week == week and m.kind == "regular"
                     and m.team_a in arrays and m.team_b in arrays]
            if not games or len(arrays) < 2:
                continue
            per_team = {}
            for tid, mine in arrays.items():
                w = l = t = 0.0
                for other, theirs in arrays.items():
                    if other != tid:
                        rw, rl, rt = _result(sport, league, mine, theirs)
                        w, l, t = w + rw, l + rl, t + rt
                per_team[tid] = dict(aw=w, al=l, at=t, n=len(arrays) - 1)
            for m in games:
                rw, rl, rt = _result(sport, league, arrays[m.team_a], arrays[m.team_b])
                for tid, (w, l, t) in ((m.team_a, (rw, rl, rt)), (m.team_b, (rl, rw, rt))):
                    p = per_team[tid]
                    # The all-play average in the same units as one game (a matchup, or its categories).
                    deserved = p["aw"] / p["n"]
                    p.update(w=w, l=l, t=t, deserved=deserved, opp=m.team_b if tid == m.team_a else m.team_a)
                    s = totals[tid]
                    s["weeks"] += 1
                    for k in ("w", "l", "t"):
                        s[k] += p[k]
                    for k in ("aw", "al", "at"):
                        s[k] += p[k]
                    s["deserved"] += deserved
                    if points:
                        s["pts"] += float(lines[tid].get("FPTS", 0.0))
            weekly[week] = {tid: p for tid, p in per_team.items() if "w" in p}
        except KeyError:  # a week missing a stat the league scores: leave it out
            continue

    teams = {
        tid: TeamLuck(tid, s["weeks"], s["w"], s["l"], s["t"], s["aw"], s["al"], s["at"], s["deserved"],
                      s["w"] - s["deserved"], s["pts"] if points else None)
        for tid, s in totals.items()
    }
    recap = _recap(league, sport, team_id, weekly, each_counts) if team_id and weekly else None
    return LuckReport(teams, recap, sorted(weekly))


def _recap(league: League, sport: SportModule, team_id: str, weekly: dict, each_counts: bool) -> WeekRecap | None:
    week = max(w for w in weekly if team_id in weekly[w]) if any(team_id in weekly[w] for w in weekly) else None
    if week is None:
        return None
    week_teams = weekly[week]
    me, opp = week_teams[team_id], week_teams[team_id]["opp"]
    mine_line, their_line = league.results[week][team_id], league.results[week][opp]
    a, b = _arrays(mine_line, league), _arrays(their_line, league)
    lines = []
    for stat, value, higher in sport.matchup_stats(league):
        x, y = float(value(a)[0]), float(value(b)[0])
        diff = (x - y) if higher else (y - x)
        lines.append(LineResult(stat, x, y, "win" if diff > 0 else "loss" if diff < 0 else "tie"))
    if league.scoring.scoring_type is ScoringType.H2H_POINTS:
        score, opp_score = lines[0].mine, lines[0].theirs
    else:
        score = float(sum(line.result == "win" for line in lines))
        opp_score = float(sum(line.result == "loss" for line in lines))
    ranked = sorted(week_teams, key=lambda t: -week_teams[t]["aw"])
    luck = {t: p["w"] - p["deserved"] for t, p in week_teams.items()}
    lucky = max(luck, key=luck.get)
    unlucky = min(luck, key=luck.get)
    return WeekRecap(
        week=week, team_id=team_id, opponent_id=opp, result=_outcome(me["w"], me["l"]),
        score=score, opponent_score=opp_score, lines=lines,
        beat=int(round(me["aw"])) if not each_counts else sum(
            1 for o in league.results[week] if o != team_id and o in week_teams
            and _outcome(*_result(sport, league, a, _arrays(league.results[week][o], league))[:2]) == "win"),
        lost_to=int(round(me["al"])) if not each_counts else sum(
            1 for o in league.results[week] if o != team_id and o in week_teams
            and _outcome(*_result(sport, league, a, _arrays(league.results[week][o], league))[:2]) == "loss"),
        teams=me["n"], rank=ranked.index(team_id) + 1, luck=luck[team_id], top_team=ranked[0],
        luckiest=lucky if luck[lucky] > 0.05 else None, unluckiest=unlucky if luck[unlucky] < -0.05 else None,
    )
