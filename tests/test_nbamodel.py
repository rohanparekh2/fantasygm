"""The NBA minutes x rates model and its point-in-time backtest, on hand-made game logs."""

from datetime import date, timedelta

import pytest

from fantasygm.data.nbalogs import GameRow
from fantasygm.data.nbamodel import NbaModel, backtest

START = date(2025, 11, 1)


def game(pid, day, mins, team="AAA", season=2025, fga=None, fgm=None, fta=4, ftm=3, fg3a=4, fg3m=1.5, reb=6, ast=4):
    fga = mins * 0.5 if fga is None else fga
    fgm = fga * 0.5 if fgm is None else fgm
    s = {"MIN": mins, "FGM": fgm, "FGA": fga, "FG3M": fg3m, "FG3A": fg3a, "FTM": ftm, "FTA": fta, "OREB": 1,
         "DREB": reb - 1, "REB": reb, "AST": ast, "STL": 1, "BLK": 0.5, "TOV": 2, "PF": 2,
         "PTS": 2 * fgm + fg3m + ftm}
    return GameRow(season, f"{day}-{pid}", day, pid, f"P{pid}", team, "BBB", True, s)


def days(n, start=START):
    return [start + timedelta(days=2 * i) for i in range(n)]


def feed(model, rows):
    for r in sorted(rows, key=lambda r: r.day):
        model.update(r)


def test_minutes_follow_a_role_change():
    m = NbaModel()
    d = days(13)
    feed(m, [game(1, x, 24) for x in d[:10]] + [game(1, x, 34) for x in d[10:]])
    mins = m.project(1)["MIN"]
    assert 28 < mins < 34  # mostly the new role, a little of the old


def test_an_injury_exit_doesnt_cut_his_minutes():
    team_days = days(20)
    m, n = NbaModel(team_days={"AAA": team_days}), NbaModel(team_days={"AAA": team_days})
    before = [game(1, x, 32) for x in team_days[:8]]
    # Hurt eight minutes into game 9, then misses three games: the short game is an injury exit.
    feed(m, before + [game(1, team_days[8], 8), game(1, team_days[12], 32)])
    # The same short game without the missed games after it is a real (blowout, foul trouble) data point.
    feed(n, before + [game(1, team_days[8], 8), game(1, team_days[9], 32)])
    assert m.project(1)["MIN"] == pytest.approx(32, abs=0.5)
    assert n.project(1)["MIN"] < m.project(1)["MIN"] - 1


def test_shooting_is_attempts_times_a_shrunk_percentage():
    m = NbaModel()
    # A career 70% FT shooter makes 10 of 10 in one game: his FT% barely moves.
    feed(m, [game(2, x, 30, fta=10, ftm=7) for x in days(40)] + [game(2, START + timedelta(days=90), 30, fta=10, ftm=10)])
    p = m.project(2)
    assert p["FTM"] / p["FTA"] == pytest.approx(0.7, abs=0.02)
    assert p["PTS"] == pytest.approx(2 * p["FGM"] + p["3PM"] + p["FTM"])
    assert p["3PM"] <= p["FGM"]


def test_backtest_compares_with_the_blend():
    rows = []
    for season, start in ((2024, date(2024, 10, 25)), (2025, date(2025, 10, 25))):
        for i, d in enumerate(days(40, start)):
            for pid, mins in ((1, 30), (2, 20 if i < 20 else 30)):  # player 2's role grows mid-season
                rows.append(game(pid, d, mins, season=season))
    r = backtest(rows, [2025])
    assert r.n_games > 0 and set(r.game_mae) == {"model", "blend", "season avg"}
    assert r.game_mae["model"]["MIN"] < r.game_mae["blend"]["MIN"]  # the role change is caught faster
    assert "per week" in r.summary()
