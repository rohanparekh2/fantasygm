"""Game context for NBA projections: teammates out, usage, conservation of minutes."""

from datetime import date, timedelta

import numpy as np
import pytest

from fantasygm.data.nbacontext import (
    MAX_MINUTES, TEAM_MINUTES, Context, PlayerCtx, Replay, TeamGame, project_game, project_minutes,
)
from fantasygm.data.nbalogs import GameRow
from fantasygm.data.nbamodel import RATES

N = len(RATES)


def player(pid, u, group="G", fga_per_min=0.4, prob=1.0, pres=1.0):
    rate = np.full(N, 0.1)
    rate[RATES.index("FGA")] = fga_per_min
    return PlayerCtx(pid, group, u, rate, np.array([0.47, 0.36, 0.78]), pres, 0, prob=prob)


def team_game(players, vac=None, typical=None):
    return TeamGame(2026, date(2026, 12, 8), "g", "AAA", "BBB", True, players, vac or {}, np.full(N, 0.1),
                    np.ones(N), 1.0, 0.0, None, None, False, typical)


def test_team_minutes_are_conserved():
    ctx = Context(use={"conserve"})
    players = [player(i, u) for i, u in enumerate([36, 34, 32, 30, 28, 24, 20, 15, 10])]  # 229 minutes
    mins = project_minutes(team_game(players), ctx)
    assert sum(mins) == pytest.approx(TEAM_MINUTES, abs=0.5)
    assert max(mins) <= MAX_MINUTES
    assert mins[7] - 15 > mins[0] - 36  # bench players have more room to grow than a 36-minute starter


def test_expected_minutes_count_fringe_players_by_their_chance_to_play():
    ctx = Context(use={"conserve"})
    regulars = [player(i, u) for i, u in enumerate([36, 34, 32, 30, 28, 26, 24, 20])]  # 230
    fringe = [player(10 + i, 12, prob=0.3) for i in range(3)]  # 3 x 12 x 0.3 = 10.8 expected
    mins = project_minutes(team_game(regulars + fringe), ctx)
    assert sum(q.prob * m for q, m in zip(regulars + fringe, mins)) == pytest.approx(TEAM_MINUTES, abs=0.5)
    assert mins[0] >= 35.5  # the regulars aren't squeezed by fringe players who usually don't play


def test_freed_minutes_go_to_the_lineup():
    ctx = Context(use={"minutes"}, minutes={b: np.array([0.0, 0.15, 0.08, 0.0]) for b in range(5)})
    lineup = [player(1, 30, "G"), player(2, 30, "C")]
    none_out = project_minutes(team_game(lineup), ctx)
    guard_out = project_minutes(team_game(lineup, {"G": 32.0}), ctx)
    assert guard_out[0] - none_out[0] == pytest.approx(0.15 * 32)  # same position absorbs more
    assert guard_out[1] - none_out[1] == pytest.approx(0.08 * 32)


def test_the_lineup_absorbs_a_missing_scorers_shots():
    ctx = Context(use={"usage"})
    ctx.absorb[RATES.index("FGA")] = 1.0
    lineup = [player(i, 30, fga_per_min=0.3) for i in range(8)]
    typical = np.full(N, 0.1)
    typical[RATES.index("FGA")] = 0.36  # the team usually shoots more: its star is out
    with_star_out = project_game(team_game(lineup, typical=typical), ctx)
    as_usual = project_game(team_game(lineup, typical=lineup[0].rate), ctx)  # the usual lineup: no gap
    assert with_star_out[0]["FGA"] == pytest.approx(as_usual[0]["FGA"] * 1.2)


def game(pid, day, mins, team="AAA", opp="BBB", home=True):
    s = {"MIN": mins, "FGM": 5, "FGA": 10, "FG3M": 1, "FG3A": 3, "FTM": 2, "FTA": 3, "OREB": 1, "DREB": 4,
         "REB": 5, "AST": 3, "STL": 1, "BLK": 0.5, "TOV": 2, "PF": 2, "PTS": 13}
    return GameRow(2026, str(day), day, pid, f"P{pid}", team, opp, home, s)


def test_minutes_freed_by_an_absence_fade_as_teammates_adjust():
    start = date(2026, 11, 1)
    days = [start + timedelta(days=2 * i) for i in range(16)]
    rows = []
    for i, d in enumerate(days):
        for pid in range(1, 9):
            if pid == 1 and i >= 10:  # the star (pid 1) is hurt after ten games
                continue
            rows.append(game(pid, d, 36 if pid == 1 else 25))
        rows += [game(100 + k, d, 30, team="BBB", opp="AAA", home=False) for k in range(8)]
    replay = Replay(rows)
    games: dict = {}
    for r in rows:
        games.setdefault(r.game_id, []).append(r)
    vac_by_game = []
    for i, gid in enumerate(sorted(games)):
        if i >= 10:
            tg = replay.context("AAA", "BBB", True, days[i], 2026, gid, list(range(2, 9)))
            vac_by_game.append(sum(tg.vac.values()))
        replay.update(games[gid])
    assert vac_by_game[0] > 20  # the first game without him frees most of his 36 minutes
    # Six games later the fast half of teammates' minutes averages has adjusted; the slow half (20
    # games) only partly, matching how their usual minutes are averaged.
    assert vac_by_game[-1] < vac_by_game[0] / 2


def test_substitutions_say_who_replaces_whom():
    replay = Replay([])
    # Team 1: player 1 checks out at 7:00 of the first quarter and player 9 checks in; everyone
    # leaving at the end of a quarter is ignored (no one replaces them at that moment).
    stints = [[1, 1, 0.0, 7.0], [1, 9, 7.0, 12.0], [1, 2, 0.0, 12.0], [1, 3, 12.0, 20.0], [1, 4, 20.0, 24.0],
              [1, 5, 0.0, 20.0]]  # players 3 and 5 out at 20:00, player 4 in: half a replacement each
    replay._learn_substitutions(stints)
    assert dict(replay.subs[1]) == {9: 1.0}
    assert dict(replay.subs[5]) == {4: 0.5} and dict(replay.subs[3]) == {4: 0.5}
    assert 2 not in replay.subs  # left at the end of the quarter
