"""Sleeper adapter and nflverse projections, on small hand-made payloads (no network)."""

import pytest

from tradesim.adapters.sleeper import SleeperAdapter, parse_brackets, parse_slots, playoff_seeds, to_player
from tradesim.data import nfl as nfl_data
from tradesim.data.nfl import (
    PLAYER_COLUMNS, TEAM_COLUMNS, NflProjections, defense_game_points, player_game_points, points_allowed_bin,
    weighted_projection,
)
from tradesim.engine import simulate_season
from tradesim.engine.week import matchup_outlook
from tradesim.models import Player, Record, Sport
from tradesim.sports import FootballModule

SEASON = 2026


def player_row(gsis, pos, team, week, season=SEASON, **stats):
    row = dict.fromkeys(PLAYER_COLUMNS, 0)
    row.update(player_id=gsis, player_display_name=gsis, position=pos, team=team, season=season, week=week,
               season_type="REG", **stats)
    return row


def team_row(team, week, season=SEASON, **stats):
    row = dict.fromkeys(TEAM_COLUMNS, 0)
    row.update(team=team, season=season, week=week, season_type="REG", **stats)
    return row


def game(week, away, home, away_score=None, home_score=None, season=SEASON):
    return {"season": season, "game_type": "REG", "week": week, "gameday": None, "away_team": away,
            "home_team": home, "away_score": away_score, "home_score": home_score}


def test_fantasy_points_in_league_scoring():
    row = player_row("x", "WR", "KC", 1, receptions=5, receiving_yards=80, receiving_tds=1, rushing_fumbles_lost=1,
                     passing_yards=None)
    assert player_game_points(row, {"rec": 1, "rec_yd": 0.1, "rec_td": 6, "fum_lost": -2}) == pytest.approx(17)
    assert player_game_points(row, {"rec": 0.5, "rec_yd": 0.1, "rec_td": 6}) == pytest.approx(16.5)

    kicker = player_row("k", "K", "KC", 1, fg_made_40_49=1, fg_made_50_59=1, pat_made=3, fg_missed=1)
    assert player_game_points(kicker, nfl_data.DEFAULT_SCORING) == pytest.approx(4 + 5 + 3 - 1)

    d = team_row("KC", 1, def_sacks=3, def_interceptions=1, def_tds=1)
    assert points_allowed_bin(0) == "pts_allow_0" and points_allowed_bin(14) == "pts_allow_14_20"
    assert defense_game_points(d, 10, nfl_data.DEFAULT_SCORING) == pytest.approx(3 + 2 + 6 + 4)


def test_recent_games_count_more_and_last_season_is_a_prior():
    rising = [(1, 5.0), (2, 5.0), (3, 20.0), (4, 20.0)]
    falling = [(1, 20.0), (2, 20.0), (3, 5.0), (4, 5.0)]
    assert weighted_projection(rising, 5, None) > 12.5 > weighted_projection(falling, 5, None)
    # One game this season barely moves a long track record.
    assert weighted_projection([(1, 30.0)], 2, 10.0) == pytest.approx((30 + 3 * 10) / 4)
    assert weighted_projection([], 1, None) is None


def fake_nfl() -> NflProjections:
    n = NflProjections(SEASON)
    n.player_games = [
        player_row("g-qb1", "QB", "KC", w, passing_yards=300, passing_tds=2) for w in (1, 2, 3)
    ] + [
        player_row("g-qb2", "QB", "BUF", w, passing_yards=200, passing_tds=1) for w in (1, 2, 3)
    ] + [
        player_row("g-wr1", "WR", "KC", w, receptions=6, receiving_yards=90) for w in (1, 2, 3)
    ] + [
        player_row("g-wr2", "WR", "BUF", w, receptions=4, receiving_yards=50) for w in (1, 2, 3)
    ] + [
        player_row("g-wr3", "WR", "SF", w, receptions=8, receiving_yards=110, receiving_tds=1) for w in (1, 2, 3)
    ] + [player_row("g-wr2", "WR", "BUF", w, season=SEASON - 1, receptions=4, receiving_yards=50) for w in (1, 2)]
    n.team_games = [team_row(t, w, def_sacks=2) for t in ("KC", "BUF", "SF", "LA") for w in (1, 2, 3)]
    n.games = [game(w, a, h, 17, 20) for w in (1, 2, 3) for a, h in (("KC", "BUF"), ("SF", "LA"))]
    n.games += [game(4, "KC", "BUF", 24, 21), game(4, "SF", "LA")]  # week 4: KC-BUF final, SF-LA to come
    n.games += [game(5, "SF", "LA")]  # KC and BUF on bye in week 5
    n.ids = {"sleeper": {"101": "g-qb1", "102": "g-qb2", "201": "g-wr1", "202": "g-wr2", "203": "g-wr3"}}
    return n


def test_projections_for_platform_players():
    n = fake_nfl()
    players = [
        Player("sleeper:101", "QB One", Sport.FOOTBALL, ("QB",), "KC"),
        Player("sleeper:202", "WR Two", Sport.FOOTBALL, ("WR",), "BUF"),
        Player("sleeper:LAR", "Rams D/ST", Sport.FOOTBALL, ("DST",), "LAR"),  # Sleeper's code for nflverse's LA
        Player("sleeper:999", "Rookie", Sport.FOOTBALL, ("WR",), "SF"),
    ]
    proj = n.build(players, "sleeper", {"rec": 1.0}, current_week=4)
    assert proj.weekly_stats["sleeper:101"]["FPTS"] == pytest.approx(300 * 0.04 + 2 * 4)
    assert proj.weekly_stats["sleeper:202"]["FPTS"] == pytest.approx(4 + 5)
    assert proj.weekly_stats["sleeper:LAR"]["FPTS"] > 0
    assert "sleeper:999" not in proj.weekly_stats
    assert 5 in proj.byes["KC"] and 5 not in proj.byes["LAR"]
    assert n.current_week() == 4 and n.finished_teams(4) == {"KC", "BUF"}


# --- A 4-team Sleeper league in week 4, the first playoff week (2 teams make it) ---

LEAGUE = {
    "name": "Test League", "season": str(SEASON), "sport": "nfl", "status": "in_season",
    "settings": {"playoff_week_start": 4, "playoff_teams": 2, "last_scored_leg": 3},
    "scoring_settings": {"pass_yd": 0.04, "pass_td": 4, "rec": 1.0, "rec_yd": 0.1, "rec_td": 6},
    "roster_positions": ["QB", "WR", "REC_FLEX", "BN"],
}
USERS = [{"user_id": f"u{i}", "display_name": f"user{i}", "metadata": {"team_name": f"Team {i}"}} for i in (1, 2, 3, 4)]
ROSTERS = [
    {"roster_id": 1, "owner_id": "u1", "players": ["101", "201"], "reserve": [],
     "settings": {"wins": 3, "losses": 0, "fpts": 300}},
    {"roster_id": 2, "owner_id": "u2", "players": ["102", "202"], "reserve": ["202"],
     "settings": {"wins": 2, "losses": 1, "fpts": 250}},
    {"roster_id": 3, "owner_id": "u3", "players": [], "settings": {"wins": 1, "losses": 2, "fpts": 200}},
    {"roster_id": 4, "owner_id": "u4", "players": [], "settings": {"wins": 0, "losses": 3, "fpts": 150}},
]
PLAYERS = {
    "101": {"full_name": "QB One", "position": "QB", "fantasy_positions": ["QB"], "team": "KC", "active": True},
    "102": {"full_name": "QB Two", "position": "QB", "fantasy_positions": ["QB"], "team": "BUF", "active": True},
    "201": {"full_name": "WR One", "position": "WR", "fantasy_positions": ["WR"], "team": "KC", "active": True},
    "202": {"full_name": "WR Two", "position": "WR", "fantasy_positions": ["WR"], "team": "BUF", "active": True,
            "injury_status": "IR"},
    "203": {"full_name": "WR Three", "position": "WR", "fantasy_positions": ["WR"], "team": "SF", "active": True},
    "301": {"full_name": "Retired Guy", "position": "WR", "fantasy_positions": ["WR"], "team": None, "active": False},
    "LAR": {"first_name": "Los Angeles", "last_name": "Rams", "position": "DEF", "fantasy_positions": ["DEF"],
            "team": "LAR", "active": True},
}


def week_entries(week):
    if week == 4:  # the final; KC-BUF is over
        return [
            {"roster_id": 1, "matchup_id": 1, "starters": ["101", "201", "0"], "players": ["101", "201"],
             "players_points": {"101": 22.5, "201": 15.0}},
            {"roster_id": 2, "matchup_id": 1, "starters": ["102", "0", "0"], "players": ["102", "202"],
             "players_points": {"102": 18.0}},
            {"roster_id": 3, "matchup_id": 2, "starters": [], "players": [], "players_points": {}},
            {"roster_id": 4, "matchup_id": 2, "starters": [], "players": [], "players_points": {}},
        ]
    pairs = {1: ((1, 2), (3, 4)), 2: ((1, 3), (2, 4)), 3: ((1, 4), (2, 3))}[week]
    return [{"roster_id": r, "matchup_id": i} for i, pair in enumerate(pairs, 1) for r in pair]


ROUTES = {
    "league/L1": LEAGUE,
    "state/nfl": {"week": 4, "season": str(SEASON), "season_type": "regular"},
    "league/L1/rosters": ROSTERS,
    "league/L1/users": USERS,
    "league/L1/winners_bracket": [{"r": 1, "m": 1, "t1": 1, "t2": 2, "w": None, "l": None, "p": 1}],
    "league/L1/losers_bracket": [{"r": 1, "m": 1, "t1": 3, "t2": 4, "w": None, "l": None, "p": 1}],
    "user/user2": {"user_id": "u2"},
}


@pytest.fixture
def sleeper_league(monkeypatch, tmp_path):
    def get(self, path):
        if path.startswith("league/L1/matchups/"):
            return week_entries(int(path.rsplit("/", 1)[1]))
        return ROUTES[path]

    monkeypatch.setattr(SleeperAdapter, "get", get)
    monkeypatch.setattr(SleeperAdapter, "all_players", lambda self: PLAYERS)
    monkeypatch.setattr(NflProjections, "load", lambda self: fake_nfl())
    adapter = SleeperAdapter("user2", cache_dir=tmp_path)
    league = adapter.load_league("L1", Sport.FOOTBALL)
    return league, FootballModule(adapter.football_projections(league))


def test_sleeper_league_loads(sleeper_league):
    league, sport = sleeper_league
    assert [t.name for t in league.teams] == ["Team 1", "Team 2", "Team 3", "Team 4"]
    assert league.my_team_id == "2"
    assert league.scoring.lineup_slots == {"QB": 1, "WR": 1, "WR/TE": 1, "BN": 1}
    assert league.current_week == 4 and league.regular_season_weeks == 3 and league.playoff_teams == 2
    assert league.records["1"] == Record(3, 0, 0)

    regular = [m for m in league.schedule if m.kind == "regular"]
    assert len(regular) == 6 and {m.week for m in regular} == {1, 2, 3}
    final = league.matchup_for("1", 4)
    assert final.kind == "playoff" and {final.team_a, final.team_b} == {"1", "2"}
    assert league.matchup_for("3", 4).kind == "consolation"
    assert league.playoff_seeds == {"1": 1, "2": 2}

    wr2 = next(p for p in league.team("2").roster if p.id == "sleeper:202")
    assert not wr2.available(4)  # on IR
    assert [p.id for p in league.free_agents] == ["sleeper:203", "sleeper:LAR"]  # no projection-less or retired

    p = league.progress
    assert p.week == 4 and p.team_stats["1"]["FPTS"] == pytest.approx(37.5)
    assert {"sleeper:101", "sleeper:201", "sleeper:102", "sleeper:202"} <= p.finished
    assert p.slots_used["1"] == {"QB": 1, "WR": 1}


def test_sleeper_playoff_week_simulates(sleeper_league):
    league, sport = sleeper_league
    outlook = simulate_season(league, sport, 500, 0)
    assert outlook.teams["1"].title_odds + outlook.teams["2"].title_odds == pytest.approx(1)
    assert outlook.teams["3"].title_odds == 0
    week = matchup_outlook(league, sport, "2", n_sims=500)
    assert week.kind == "playoff" and week.opponent_id == "1"
    assert week.stats[0].mine_now == pytest.approx(18.0) and week.stats[0].theirs_now == pytest.approx(37.5)


def test_sleeper_parsers():
    assert parse_slots(["QB", "SUPER_FLEX", "WRRB_FLEX", "DEF", "DL", "BN", "IR"]) == {
        "QB": 1, "SUPERFLEX": 1, "RB/WR": 1, "DST": 1, "BN": 1, "IR": 1,
    }
    winners = [
        {"r": 1, "m": 1, "t1": 3, "t2": 6, "w": 3, "l": 6},
        {"r": 1, "m": 2, "t1": 4, "t2": 5, "w": 5, "l": 4},
        {"r": 2, "m": 3, "t1": 1, "t2": 5, "t2_from": {"w": 2}, "w": None, "l": None},
        {"r": 2, "m": 4, "t1": 2, "t2": 3, "t2_from": {"w": 1}, "w": None, "l": None},
        {"r": 3, "m": 5, "t1": None, "t2": None, "p": 1},
        {"r": 3, "m": 6, "t1": None, "t2": None, "p": 3},
    ]
    matchups, eliminated = parse_brackets(winners, [], playoff_start=15)
    assert eliminated == {"6", "4"}
    assert {(m.week, m.team_a, m.team_b, m.kind) for m in matchups} == {
        (15, "3", "6", "playoff"), (15, "4", "5", "playoff"), (16, "1", "5", "playoff"), (16, "2", "3", "playoff"),
    }
    records = {str(i): Record(10 - i, i, 0) for i in range(1, 7)}
    assert playoff_seeds(winners, records, {}) == {str(i): i for i in range(1, 7)}

    dst = to_player("SF", {"first_name": "San Francisco", "last_name": "49ers", "position": "DEF",
                           "fantasy_positions": ["DEF"], "team": "SF"}, 10)
    assert dst.positions == ("DST",) and dst.name == "San Francisco 49ers D/ST"
    assert to_player("1", {"full_name": "A", "position": "RB", "injury_status": "Sus"}, 10).out_until_week == 11
