"""Synthetic leagues for tests and demos, so the engine can run without any platform credentials."""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np

from fantasygm.data.static import StaticBasketballProjections, StaticFootballProjections
from fantasygm.models import (
    League,
    Matchup,
    Platform,
    Player,
    ScoringSettings,
    ScoringType,
    Sport,
    Team,
)
from fantasygm.sports.basketball import NINE_CAT


def round_robin(team_ids: list[str], weeks: int) -> list[Matchup]:
    """Circle-method schedule: everyone plays everyone, repeating as needed."""
    ids: list[str | None] = list(team_ids)
    if len(ids) % 2:
        ids.append(None)
    n = len(ids)
    rotating = ids[1:]
    schedule = []
    for week in range(1, weeks + 1):
        order = [ids[0], *rotating]
        for i in range(n // 2):
            a, b = order[i], order[n - 1 - i]
            if a is not None and b is not None:
                schedule.append(Matchup(week, a, b))
        rotating = rotating[-1:] + rotating[:-1]
    return schedule


def fake_basketball_league(
    n_teams: int = 10, roster_size: int = 13, seed: int = 0
) -> tuple[League, StaticBasketballProjections]:
    rng = np.random.default_rng(seed)
    pro_teams = [f"NBA{i:02d}" for i in range(30)]
    position_sets = [("PG",), ("PG", "SG"), ("SG", "SF"), ("SF", "PF"), ("PF", "C"), ("C",)]
    regular_weeks, playoff_teams = 18, 6

    per_game, teams = {}, []
    for t in range(n_teams):
        roster = []
        for j in range(roster_size):
            pid = f"nba:fake{t:02d}{j:02d}"
            pts = rng.uniform(8, 30)
            fga = pts * rng.uniform(0.70, 0.85)
            fta = pts * rng.uniform(0.15, 0.35)
            per_game[pid] = {
                "PTS": pts,
                "FGA": fga, "FGM": fga * rng.uniform(0.42, 0.60),
                "FTA": fta, "FTM": fta * rng.uniform(0.60, 0.92),
                "3PM": rng.uniform(0.2, 3.8), "REB": rng.uniform(2, 12), "AST": rng.uniform(1, 9),
                "STL": rng.uniform(0.4, 1.9), "BLK": rng.uniform(0.1, 2.3), "TO": rng.uniform(0.7, 3.6),
            }
            roster.append(Player(
                id=pid, name=f"Hooper {t}-{j}", sport=Sport.BASKETBALL,
                positions=position_sets[int(rng.integers(len(position_sets)))],
                pro_team=pro_teams[int(rng.integers(len(pro_teams)))],
            ))
        teams.append(Team(id=f"t{t}", name=f"Team {t}", roster=roster))

    # Each NBA team plays 2-4 games a week on random days.
    total_weeks = regular_weeks + (playoff_teams - 1).bit_length()
    start = date(2026, 10, 26)
    week_dates = {w: (start + timedelta(weeks=w - 1), start + timedelta(weeks=w - 1, days=6))
                  for w in range(1, total_weeks + 1)}
    days = {
        (pt, w): {week_dates[w][0] + timedelta(days=int(d))
                  for d in rng.choice(7, size=int(rng.integers(2, 5)), replace=False)}
        for pt in pro_teams for w in week_dates
    }

    league = League(
        id="fake-nba", name="Fake 9-cat League", platform=Platform.FAKE, sport=Sport.BASKETBALL,
        season=2027, teams=teams,
        scoring=ScoringSettings(
            ScoringType.H2H_CATEGORIES, categories=NINE_CAT,
            lineup_slots={"PG": 1, "SG": 1, "G": 1, "SF": 1, "PF": 1, "F": 1, "C": 2, "UTIL": 2, "BN": 3},
        ),
        schedule=round_robin([t.id for t in teams], regular_weeks),
        records={}, current_week=1, regular_season_weeks=regular_weeks, playoff_teams=playoff_teams,
        week_dates=week_dates, my_team_id="t0",
    )
    return league, StaticBasketballProjections(per_game, days=days)


FOOTBALL_ROSTER = {"QB": 2, "RB": 5, "WR": 5, "TE": 2, "K": 1, "DST": 1}
FOOTBALL_POINTS_RANGE = {"QB": (12, 24), "RB": (4, 18), "WR": (4, 17), "TE": (3, 13), "K": (6, 10), "DST": (4, 10)}


def fake_football_league(n_teams: int = 10, seed: int = 0) -> tuple[League, StaticFootballProjections]:
    rng = np.random.default_rng(seed)
    pro_teams = [f"NFL{i:02d}" for i in range(32)]
    regular_weeks, playoff_teams = 14, 6

    weekly, teams = {}, []
    for t in range(n_teams):
        roster = []
        for pos, count in FOOTBALL_ROSTER.items():
            for j in range(count):
                pid = f"nfl:fake{t:02d}{pos}{j}"
                weekly[pid] = {"FPTS": rng.uniform(*FOOTBALL_POINTS_RANGE[pos])}
                roster.append(Player(
                    id=pid, name=f"{pos} {t}-{j}", sport=Sport.FOOTBALL, positions=(pos,),
                    pro_team=pro_teams[int(rng.integers(len(pro_teams)))],
                ))
        teams.append(Team(id=f"t{t}", name=f"Team {t}", roster=roster))

    byes = {pt: {int(rng.integers(5, 15))} for pt in pro_teams}
    league = League(
        id="fake-nfl", name="Fake Football League", platform=Platform.FAKE, sport=Sport.FOOTBALL,
        season=2027, teams=teams,
        scoring=ScoringSettings(
            ScoringType.H2H_POINTS,
            lineup_slots={"QB": 1, "RB": 2, "WR": 2, "TE": 1, "FLEX": 1, "K": 1, "DST": 1, "BN": 6},
        ),
        schedule=round_robin([t.id for t in teams], regular_weeks),
        records={}, current_week=1, regular_season_weeks=regular_weeks, playoff_teams=playoff_teams,
        my_team_id="t0",
    )
    return league, StaticFootballProjections(weekly, byes)
