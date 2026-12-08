"""The NFL model's M6 pieces on a tiny synthetic league: wind, kickers, injured units, forecasts."""

from datetime import date

import pytest

from fantasygm.data import nfl, nflmodel
from fantasygm.data.nfl import EXPECTED_COLUMNS, PLAYER_COLUMNS, TEAM_COLUMNS
from fantasygm.data.nflmodel import NflModel, game_wind, project_week

SEASON = 2025
WEEKS = range(1, 7)


def _player(pid, pos, team, opp, week, **stats):
    row = dict.fromkeys(PLAYER_COLUMNS, 0.0) | dict.fromkeys(EXPECTED_COLUMNS, None)
    row.update(player_id=pid, player_display_name=pid, position=pos, team=team, opponent_team=opp,
               season=SEASON, week=week, season_type="REG", **stats)
    return row


def _league():
    players, teams, games, snaps = [], [], [], []
    for w in WEEKS:
        home, away = ("KC", "BUF") if w % 2 else ("BUF", "KC")
        games.append({"season": SEASON, "game_type": "REG", "week": w, "gameday": f"2025-10-{w:02d}",
                      "home_team": home, "away_team": away, "home_score": 24, "away_score": 21,
                      "spread_line": 3.0, "total_line": 45.0, "home_qb_id": f"{home}_qb",
                      "away_qb_id": f"{away}_qb", "roof": "outdoors", "wind": 5.0, "gametime": "13:00"})
        for team, opp in (("KC", "BUF"), ("BUF", "KC")):
            players += [
                _player(f"{team}_qb", "QB", team, opp, w, attempts=34, completions=22, passing_yards=250,
                        passing_tds=2, carries=3, rushing_yards=12),
                _player(f"{team}_rb", "RB", team, opp, w, carries=16, rushing_yards=70, rushing_tds=1,
                        targets=4, receptions=3, receiving_yards=20),
                _player(f"{team}_wr", "WR", team, opp, w, targets=9, receptions=6, receiving_yards=80,
                        receiving_tds=1),
                _player(f"{team}_te", "TE", team, opp, w, targets=5, receptions=4, receiving_yards=40),
                _player(f"{team}_k", "K", team, opp, w, fg_made_30_39=1, fg_made_40_49=1, fg_missed=0,
                        pat_made=3),
            ]
            teams.append(dict.fromkeys(TEAM_COLUMNS, 0.0) | {"team": team, "season": SEASON, "week": w,
                                                              "season_type": "REG", "def_sacks": 2})
            for pos, share in (("QB", 1.0), ("RB", 0.7), ("WR", 0.9), ("TE", 0.8)):
                snaps.append({"season": SEASON, "week": w, "player_id": f"{team}_{pos.lower()}", "team": team,
                              "position": pos, "offense_pct": share, "defense_pct": 0.0, "played": True})
            for i in range(5):
                snaps.append({"season": SEASON, "week": w, "player_id": f"{team}_ol{i}", "team": team,
                              "position": "T" if i < 2 else "G", "offense_pct": 1.0, "defense_pct": 0.0,
                              "played": True})
            for i in range(11):
                snaps.append({"season": SEASON, "week": w, "player_id": f"{team}_d{i}", "team": team,
                              "position": "LB", "offense_pct": 0.0, "defense_pct": 1.0, "played": True})
    return players, teams, games, snaps


@pytest.fixture(scope="module")
def model():
    players, teams, games, snaps = _league()
    return NflModel(players, teams, games, {"rec": 0.5}, snaps)


def _week7(**over):
    g = {"season": SEASON, "game_type": "REG", "week": 7, "gameday": "2025-10-19", "home_team": "KC",
         "away_team": "BUF", "spread_line": 3.0, "total_line": 45.0, "roof": "outdoors", "wind": None,
         "gametime": "13:00"}
    return g | over


def test_game_wind():
    assert game_wind(_week7(roof="dome", wind=25)) == 0.0
    assert game_wind(_week7(roof="closed")) == 0.0
    assert game_wind(_week7()) is None
    assert game_wind(_week7(wind=18)) == 18.0


def test_wind_cuts_passing_rushing_and_kicking(model):
    state = model.as_of(SEASON, 7)
    calm = project_week(state, [_week7(wind=5)])
    windy = project_week(state, [_week7(wind=30)])
    for pid in ("KC_qb", "KC_wr", "KC_rb", "KC_k"):
        assert windy[pid] < calm[pid], pid
    assert calm["KC_qb"] == pytest.approx(project_week(state, [_week7(wind=None)])["KC_qb"])  # below WIND_START
    # The default slopes when not refit; the kick slope is the steepest.
    assert model.weather == nflmodel.WIND_SLOPES
    assert windy["KC_k"] / calm["KC_k"] < windy["KC_qb"] / calm["KC_qb"]


def test_kicker_split_counts_attempts(model):
    fg_pts, fga, xp_pts, xpa = next(v for v in model.kicker_split.values())
    assert fga == 2 and xpa == 3
    assert fg_pts > 0 and xp_pts == pytest.approx(3 * model.scoring.get("xpm", 1.0))
    state = model.as_of(SEASON, 7)
    assert project_week(state, [_week7()])["KC_k"] > 0


def test_unit_missing_counts_snap_shares(model):
    state = model.as_of(SEASON, 7)
    assert state.unit_missing("KC", {}) == {"def": 0.0, "ol": 0.0}
    miss = state.unit_missing("KC", {"KC_ol0": (0.0, 1.0), "KC_d3": (0.5, 1.0), "BUF_ol1": (0.0, 1.0)})
    assert miss["ol"] == pytest.approx(1 / 5)  # one of five linemen out
    assert miss["def"] == pytest.approx(0.5 / 11)


def test_missing_linemen_cut_yardage_when_switched_on(model, monkeypatch):
    out = {"KC_ol0": (0.0, 1.0), "KC_ol1": (0.0, 1.0)}
    before = project_week(model.as_of(SEASON, 7), [_week7()], chances=out)  # off by default
    monkeypatch.setattr(nflmodel, "OL_INJURY", 1.0)
    healthy = project_week(model.as_of(SEASON, 7), [_week7()], chances={"KC_ol0": (1.0, 1.0)})
    hurt = project_week(model.as_of(SEASON, 7), [_week7()], chances=out)
    assert before["KC_rb"] == pytest.approx(healthy["KC_rb"])
    assert hurt["KC_rb"] < healthy["KC_rb"] and hurt["KC_qb"] < healthy["KC_qb"]
    assert hurt["BUF_rb"] == pytest.approx(healthy["BUF_rb"])


def test_forecast_wind_fills_outdoor_games_and_caches(tmp_path, monkeypatch):
    calls = []

    class Reply:
        def json(self):
            return {"hourly": {"wind_speed_10m": [float(h) for h in range(24)]}}

    def fake_get(url, timeout, params):
        calls.append(params)
        assert set(params) >= {"latitude", "longitude"} and "team" not in str(params)
        return Reply()

    monkeypatch.setattr("requests.get", fake_get)
    today = date(2025, 10, 15)
    games = [_week7(gametime="16:25"), _week7(home_team="DET", roof="dome"), _week7(gameday="2025-11-30")]
    assert nfl.forecast_wind(games, today, tmp_path) == 1
    assert games[0]["wind"] == pytest.approx((16 + 17 + 18) / 3)  # the three hours from kickoff
    assert games[1]["wind"] is None and games[2]["wind"] is None  # dome; beyond the forecast
    again = [_week7(gametime="13:00")]
    assert nfl.forecast_wind(again, today, tmp_path) == 1 and len(calls) == 1  # cached
    assert again[0]["wind"] == pytest.approx(14.0)
