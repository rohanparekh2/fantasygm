"""Platform parsing, tested against payloads shaped like the real APIs' responses."""

from datetime import date
from types import SimpleNamespace

import pytest

from fantasygm.adapters.base import out_until_week
from fantasygm.adapters.espn import ESPNAdapter, parse_schedule, scoring_type
from fantasygm.adapters.yahoo import parse_game_weeks, parse_matchups, parse_players, parse_roster_slots, to_player
from fantasygm.data.nba import NbaProjections, blend_projection, nba_tricode, season_string
from fantasygm.loader import current_season
from fantasygm.models import Player, ScoringType, Sport

YAHOO_SCOREBOARD = {"fantasy_content": {"league": [
    {"league_key": "466.l.1"},
    {"scoreboard": {"0": {"matchups": {
        "0": {"matchup": {
            "week": "9", "week_start": "2026-12-14", "week_end": "2026-12-20", "status": "preevent",
            "0": {"teams": {
                "0": {"team": [[{"team_key": "466.l.1.t.1"}, {"team_id": "1"}, {"name": "A"}], {"team_points": {}}]},
                "1": {"team": [[{"team_key": "466.l.1.t.4"}, {"team_id": "4"}, {"name": "B"}], {"team_points": {}}]},
                "count": 2,
            }},
        }},
        "count": 1,
    }}, "week": "9"}},
]}}

YAHOO_SETTINGS = {"fantasy_content": {"league": [{}, {"settings": [{"roster_positions": [
    {"roster_position": {"position": "PG", "count": 1}},
    {"roster_position": {"position": "Util", "count": 3}},
    {"roster_position": {"position": "IL", "count": 2}},
    {"roster_position": {"position": "IL+", "count": 1}},
]}]}]}}

YAHOO_PLAYERS = {"fantasy_content": {"league": [{}, {"players": {
    "0": {"player": [[
        {"player_key": "466.p.6014"}, {"player_id": "6014"}, {"name": {"full": "Nikola Jokic"}},
        [], {"editorial_team_abbr": "Den"}, {"eligible_positions": [{"position": "C"}, {"position": "Util"}]},
    ]]},
    "count": 1,
}}]}}


def test_yahoo_parsers():
    assert parse_matchups(YAHOO_SCOREBOARD) == [(9, ["466.l.1.t.1", "466.l.1.t.4"], "2026-12-14", "2026-12-20")]
    assert parse_roster_slots(YAHOO_SETTINGS, Sport.BASKETBALL) == {"PG": 1, "UTIL": 3, "IL": 3}
    [entry] = parse_players(YAHOO_PLAYERS)
    p = to_player(entry, Sport.BASKETBALL, current_week=9)
    assert (p.id, p.name, p.positions, p.pro_team) == ("yahoo:6014", "Nikola Jokic", ("C",), "Den")
    weeks = {"fantasy_content": {"game": [{}, {"game_weeks": {"0": {"game_week": {
        "week": "20", "display_name": "20", "start": "2027-03-08", "end": "2027-03-14"}}}}]}}
    assert parse_game_weeks(weeks) == {20: (date(2027, 3, 8), date(2027, 3, 14))}


def test_injured_players_miss_weeks():
    assert out_until_week(None, "BN", 9) is None
    assert out_until_week("GTD", None, 9) is None
    assert out_until_week("O", None, 9) == 10
    assert out_until_week("INJ", "IL", 9) == 11
    assert out_until_week("INJURY_RESERVE", None, 9) == 13
    p = Player("x", "X", Sport.FOOTBALL, ("RB",), out_until_week=11)
    assert not p.available(10) and p.available(11)


def test_espn_parsers():
    assert scoring_type("H2H_MOST_CATEGORIES") is ScoringType.H2H_MOST_CATEGORIES
    assert scoring_type("H2H_CATEGORY") is ScoringType.H2H_CATEGORIES
    assert scoring_type("H2H_POINTS") is ScoringType.H2H_POINTS
    raw = [
        {"matchupPeriodId": 1, "home": {"teamId": 1}, "away": {"teamId": 2}},
        {"matchupPeriodId": 2, "home": {"teamId": 3}},  # bye
        {"matchupPeriodId": 15, "home": {"teamId": 1}, "away": {"teamId": 3}},  # playoffs
    ]
    assert [(m.week, m.team_a, m.team_b) for m in parse_schedule(raw, regular_weeks=14)] == [(1, "1", "2")]


def test_espn_football_projections_blend_and_find_byes():
    player = SimpleNamespace(
        playerId=42, proTeam="KC", avg_points=20.0, projected_avg_points=16.0,
        stats={14: {"projected_points": 25.0}}, schedule={str(w): {} for w in range(1, 19) if w != 10},
    )
    proj = ESPNAdapter._football_projections([player], current_week=14, final_week=18)
    p = Player("espn:42", "P", Sport.FOOTBALL, ("QB",), "KC")
    assert proj.week(p, 15) == {"FPTS": 18.0}
    assert proj.week(p, 14) == {"FPTS": 25.0}
    assert proj.week(p, 10) is None


def test_nba_projection_blending():
    cur, prior, recent = {"PTS": 30.0}, {"PTS": 20.0}, {"PTS": 40.0}
    assert blend_projection(cur, 10, prior, None, 0)["PTS"] == 25.0  # 10 games vs 10-game prior
    assert blend_projection(cur, 10, prior, recent, 10)["PTS"] == 0.7 * 25 + 0.3 * 40
    assert blend_projection(cur, 10, prior, recent, 3)["PTS"] == 25.0  # too few recent games
    assert blend_projection(None, 0, prior, None, 0) == prior
    assert blend_projection(None, 0, None, None, 0) is None
    assert season_string(2026) == "2026-27" and nba_tricode("GS") == "GSW" and nba_tricode("Den") == "DEN"


def test_nba_player_matching():
    proj = NbaProjections(2026, {1: (date(2026, 12, 7), date(2026, 12, 13))})
    proj.names = {1: "Nikola Jokić", 2: "Jalen Williams", 3: "Jaylin Williams", 4: "Jaren Jackson Jr."}
    proj.team_of = {1: "DEN", 2: "OKC", 3: "OKC", 4: "MEM"}
    proj.team_dates["DEN"] = [date(2026, 12, 8), date(2026, 12, 10), date(2026, 12, 20)]

    def bb(pid, name, team):
        return Player(pid, name, Sport.BASKETBALL, ("C",), team)

    players = [bb("a", "Nikola Jokic", "Den"), bb("b", "Jalen Williams", "OKC"),
               bb("c", "Jaren Jackson", "MEM"), bb("d", "Nobody Atall", "GS")]
    assert [p.id for p in proj.attach(players)] == ["d"]
    assert proj.player_map == {"a": 1, "b": 2, "c": 4}
    assert proj.games_in_week(players[0], 1) == 2


def test_current_season():
    assert current_season(Sport.BASKETBALL, date(2026, 12, 7)) == 2026
    assert current_season(Sport.BASKETBALL, date(2027, 3, 1)) == 2026
    assert current_season(Sport.FOOTBALL, date(2027, 1, 10)) == 2026


def test_yahoo_week_stats():
    from fantasygm.adapters.yahoo import parse_stat_names, parse_week_stats

    settings = {"fantasy_content": {"league": [{}, {"settings": [{"stat_categories": {"stats": [
        {"stat": {"stat_id": 9004003, "display_name": "FGM/A", "is_only_display_stat": "1"}},
        {"stat": {"stat_id": 5, "display_name": "FG%"}},
        {"stat": {"stat_id": 12, "display_name": "PTS"}},
        {"stat": {"stat_id": 17, "display_name": "ST"}},
    ]}}]}]}}
    board = {"fantasy_content": {"league": [{}, {"scoreboard": {"0": {"matchups": {"0": {"matchup": {
        "week": "9", "0": {"teams": {
            "0": {"team": [[{"team_key": "466.l.1.t.1"}], {"team_stats": {"coverage_type": "week", "stats": [
                {"stat": {"stat_id": "9004003", "value": "120/250"}},
                {"stat": {"stat_id": "5", "value": ".480"}},
                {"stat": {"stat_id": "12", "value": "310"}},
                {"stat": {"stat_id": "17", "value": "-"}},
            ]}}]},
            "count": 1,
        }}}}, "count": 1}}}}]}}
    stats = parse_week_stats(board, parse_stat_names(settings))
    assert stats == {"466.l.1.t.1": {"FGM": 120.0, "FGA": 250.0, "FG%": 0.48, "PTS": 310.0}}


def test_espn_football_progress():
    from fantasygm.adapters.espn import football_progress

    def bp(pid, slot, pts, played):
        return SimpleNamespace(playerId=pid, slot_position=slot, points=pts, game_played=played)

    box = SimpleNamespace(
        home_team=SimpleNamespace(team_id=1),
        home_lineup=[bp(1, "QB", 22.5, 100), bp(2, "RB/WR/TE", 9.0, 100), bp(3, "WR", 0.0, 0), bp(4, "BE", 30.0, 100)],
        away_team=0, away_lineup=[],
    )
    progress = football_progress([box], week=10)
    assert progress.team_stats == {"1": {"FPTS": 31.5}}
    assert progress.slots_used == {"1": {"QB": 1, "FLEX": 1}}
    assert progress.finished == {"espn:1", "espn:2", "espn:4"}
    assert progress.player_points == {"espn:1": 22.5, "espn:2": 9.0, "espn:4": 30.0}  # the bench's too
    assert progress.started == {"espn:1": "QB", "espn:2": "FLEX"}


def test_espn_playoff_schedule():
    from fantasygm.adapters.espn import parse_eliminated

    raw = [
        {"matchupPeriodId": 14, "home": {"teamId": 1}, "away": {"teamId": 2}},
        {"matchupPeriodId": 15, "playoffTierType": "WINNERS_BRACKET", "home": {"teamId": 1}},  # bye
        {"matchupPeriodId": 15, "playoffTierType": "WINNERS_BRACKET", "home": {"teamId": 3}, "away": {"teamId": 6}, "winner": "HOME"},
        {"matchupPeriodId": 15, "playoffTierType": "LOSERS_CONSOLATION_LADDER", "home": {"teamId": 7}, "away": {"teamId": 8}, "winner": "AWAY"},
        {"matchupPeriodId": 16, "playoffTierType": "WINNERS_BRACKET", "home": {"teamId": 1}, "away": {"teamId": 3}, "winner": "UNDECIDED"},
    ]
    assert [(m.week, m.team_a, m.team_b, m.kind) for m in parse_schedule(raw, regular_weeks=14)] == [
        (14, "1", "2", "regular"), (15, "3", "6", "playoff"), (15, "7", "8", "consolation"), (16, "1", "3", "playoff"),
    ]
    assert parse_eliminated(raw, regular_weeks=14) == {"6"}


def test_espn_scoring_maps_to_model_keys():
    from fantasygm.adapters.espn import espn_football_scoring

    fmt = [{"id": 3, "points": 0.04}, {"id": 4, "points": 4}, {"id": 53, "points": 1}, {"id": 42, "points": 0.1},
           {"id": 80, "points": 3}, {"id": 92, "points": 1}, {"id": 121, "points": 0}, {"id": 999, "points": 7},
           {"id": 48, "points": 1}]
    sc = espn_football_scoring(fmt)
    assert sc["pass_yd"] == 0.04 and sc["pass_td"] == 4 and sc["rec"] == 1
    assert sc["rec_yd"] == pytest.approx(0.1 + 0.1)  # per yard plus "1 point every 10 yards"
    assert sc["fgm_0_19"] == sc["fgm_30_39"] == 3 and sc["pts_allow_14_17"] == 1
    assert sc["rush_td"] == 0.0  # not scored in this league, so no default


def test_model_and_espn_projections_blend():
    from fantasygm.adapters.espn import blend_projections
    from fantasygm.data.static import StaticFootballProjections

    espn = StaticFootballProjections({"a": {"FPTS": 10.0}, "b": {"FPTS": 8.0}}, {"KC": {10}}, {("a", 5): {"FPTS": 12.0}})
    model = StaticFootballProjections({"a": {"FPTS": 14.0}, "c": {"FPTS": 5.0}}, {}, {("a", 5): {"FPTS": 16.0},
                                                                                      ("a", 6): {"FPTS": 6.0}})
    out = blend_projections(espn, model, 0.5)
    assert out.weekly_stats == {"a": {"FPTS": 12.0}, "b": {"FPTS": 8.0}, "c": {"FPTS": 5.0}}
    assert out.overrides[("a", 5)] == {"FPTS": 14.0}  # both weekly numbers
    assert out.overrides[("a", 6)] == {"FPTS": 8.0}  # model's week 6 with ESPN's average
    assert out.byes == {"KC": {10}}


def test_espn_scoring_notes():
    from fantasygm.adapters.espn import espn_scoring_notes

    fmt = [{"id": 53, "points": 1.0}, {"id": 42, "points": 0.1}, {"id": 56, "points": 3.0},  # 100-yard games
           {"id": 64, "points": -1.0}, {"id": 89, "points": 5.0}, {"id": 37, "points": 0.0}]
    notes = espn_scoring_notes(fmt, ["QB", "RB"])
    assert any("sacks taken" in n for n in notes)
    assert any("receiving100" in n.replace(" ", "") for n in notes)
    assert not any("rushing100" in n.replace(" ", "") for n in notes)  # scored 0
    assert espn_scoring_notes([{"id": 53, "points": 0.5}, {"id": 43, "points": 6}]) == []


def test_yahoo_nba_points_and_directions():
    from fantasygm.adapters.yahoo import parse_nba_points, parse_sort_orders, parse_week_points

    raw = {"settings": [{
        "stat_categories": {"stats": [
            {"stat": {"stat_id": 12, "display_name": "PTS", "sort_order": "1"}},
            {"stat": {"stat_id": 10, "display_name": "3PTM", "sort_order": "1"}},
            {"stat": {"stat_id": 19, "display_name": "TO", "sort_order": "0"}},
            {"stat": {"stat_id": 21, "display_name": "PF", "sort_order": "0"}},
        ]},
        "stat_modifiers": {"stats": [
            {"stat": {"stat_id": 12, "value": "1"}}, {"stat": {"stat_id": 10, "value": "0.5"}},
            {"stat": {"stat_id": 19, "value": "-1"}}, {"stat": {"stat_id": 21, "value": "-0.5"}},
        ]},
    }]}
    points, unmapped = parse_nba_points(raw)
    assert points == {"PTS": 1.0, "3PM": 0.5, "TO": -1.0} and unmapped == ["PF"]
    assert parse_sort_orders(raw) == {"PTS": True, "3PTM": True, "TO": False, "PF": False}
    board = {"teams": [{"team": [[{"team_key": "nba.l.1.t.1"}], {"team_points": {"total": "512.5"}}]}]}
    assert parse_week_points(board) == {"nba.l.1.t.1": {"FPTS": 512.5}}


def test_espn_nba_points_expand_misses():
    from fantasygm.adapters.espn import nba_points

    names = {"13": "FGM", "23": "FGMI", "11": "TO", "9": "PF", "37": "DD"}
    items = [{"statId": 13, "points": 2}, {"statId": 23, "points": -1}, {"statId": 11, "points": -2},
             {"statId": 9, "points": -1}, {"statId": 37, "points": 3}]
    points, unmapped = nba_points(items, names)
    assert points == {"FGM": 3.0, "FGA": -1.0, "TO": -2.0, "DD": 3.0} and unmapped == ["PF"]


def test_trade_deadlines():
    from datetime import datetime, timezone

    from fantasygm.adapters.espn import parse_rules as espn_rules
    from fantasygm.adapters.yahoo import _trade_deadline

    rules = espn_rules({"settings": {"tradeSettings": {"deadlineDate": 1796230800000}}}, 14)
    assert rules.trade_deadline == datetime(2026, 12, 2, 17, tzinfo=timezone.utc)
    assert rules.trades_closed(14, now=datetime(2026, 12, 8, tzinfo=timezone.utc))
    assert not rules.trades_closed(14, now=datetime(2026, 12, 1, tzinfo=timezone.utc))
    assert espn_rules({"settings": {"tradeSettings": {"deadlineDate": 0}}}, 14).trade_deadline is None
    assert espn_rules({}, 14).trade_deadline is None

    # Yahoo's date is the last day trades are allowed.
    assert _trade_deadline("2027-03-05") == datetime(2027, 3, 5, 23, 59, 59, tzinfo=timezone.utc)
    assert _trade_deadline(None) is None and _trade_deadline("") is None


def test_espn_playoff_games_without_a_tier_are_told_apart_by_seeds():
    # ESPN sometimes leaves playoffTierType out; the seeds say which games are the winners bracket.
    raw = [
        {"matchupPeriodId": 15, "home": {"teamId": 1}},  # a bye
        {"matchupPeriodId": 15, "home": {"teamId": 2}, "away": {"teamId": 3}, "winner": "HOME"},
        {"matchupPeriodId": 15, "home": {"teamId": 7}, "away": {"teamId": 8}},
        {"matchupPeriodId": 16, "home": {"teamId": 1}, "away": {"teamId": 2}},
        {"matchupPeriodId": 16, "home": {"teamId": 3}, "away": {"teamId": 4}},  # 3 is out by now
    ]
    seeds = {"1", "2", "3", "4"}
    got = [(m.week, m.team_a, m.team_b, m.kind) for m in parse_schedule(raw, regular_weeks=14, seeds=seeds)]
    assert got == [(15, "2", "3", "playoff"), (15, "7", "8", "consolation"),
                   (16, "1", "2", "playoff"), (16, "3", "4", "consolation")]
    from fantasygm.adapters.espn import parse_eliminated
    assert parse_eliminated(raw, regular_weeks=14, seeds=seeds) == {"3"}


def test_espn_yards_allowed_tiers_are_scored():
    from fantasygm.adapters.espn import espn_football_scoring, espn_scoring_notes

    fmt = [{"id": 128, "points": 5}, {"id": 133, "points": -3}, {"id": 136, "points": -7}]
    sc = espn_football_scoring(fmt)
    assert sc["yds_allow_0_99"] == 5 and sc["yds_allow_400_449"] == -3 and sc["yds_allow_550p"] == -7
    assert espn_scoring_notes(fmt) == []


def test_espn_scoring_is_only_the_leagues():
    from fantasygm.adapters.espn import espn_football_scoring, espn_scoring_notes

    # Interception, fumble and blocked-kick return TDs at 6 each: a defensive TD is worth 6, not 18.
    fmt = [{"id": 103, "points": 6}, {"id": 104, "points": 6}, {"id": 93, "points": 6},
           {"id": 101, "points": 6}, {"id": 102, "points": 6}, {"id": 106, "points": 1},
           {"id": 77, "points": 4}, {"id": 198, "points": 5}, {"id": 201, "points": 6}, {"id": 85, "points": -1}]
    sc = espn_football_scoring(fmt)
    assert sc["def_td"] == pytest.approx(6) and sc["def_st_td"] == pytest.approx(6)
    assert sc["ff"] == 1 and sc["fgm_50_59"] == 5 and sc["fgm_60p"] == 6 and sc["fgmiss"] == -1
    # Rules the league doesn't have are worth nothing, not the standard values.
    assert sc["xpmiss"] == 0 and sc["fgm_50p"] == 0 and sc["sack"] == 0 and sc["rec"] == 0
    assert all(v == 0 for k, v in sc.items() if k.startswith("pts_allow_"))  # no tiers: not scored
    tiers = espn_football_scoring([{"id": 89, "points": 5}, {"id": 125, "points": -5}])
    assert sorted(k for k in tiers if k.startswith("pts_allow_")) == ["pts_allow_0", "pts_allow_46p"]  # no mix
    assert espn_scoring_notes(fmt) == []
    # Only interception-return TDs scored: other defensive TDs count for nothing.
    assert espn_football_scoring([{"id": 103, "points": 6}])["def_td"] == pytest.approx(6 * 0.55)
    # A league scoring every defensive TD (id 94) gets those points on top.
    assert espn_football_scoring([{"id": 94, "points": 6}])["def_td"] == 6


def test_availability_learns_the_next_games_too():
    from fantasygm.data.nflavail import fit_availability

    snaps, injuries = [], {}
    for i in range(60):
        pid = f"p{i}"
        for w in range(1, 8):
            missed = i < 40 and w in (4, 5)  # 40 of the 60 listed Out in week 4 also miss week 5
            if w == 6 and i % 10 == 0:
                missed = True
            snaps.append({"season": 2024, "week": w, "player_id": pid, "team": "KC", "offense_pct": 0.0 if missed else 0.8,
                          "played": not missed})
        injuries[(2024, 4, pid)] = {"status": "Out", "practice": "DNP", "team": "KC", "position": "WR"}
        injuries[(2024, 6, pid)] = {"status": "", "practice": "Full", "team": "KC", "position": "WR"}  # all play week 7
    am = fit_availability(injuries, snaps, [2024])
    out_next, out_later = am.chance_ahead("Out", "DNP", "WR", 1)[0], am.chance_ahead("Out", "DNP", "WR", 2)[0]
    assert out_next < 0.6 < out_later  # most are back two games later
    assert am.chance("Out", "DNP", "WR") == (0.0, 0.0)  # this week, Out is out
    assert am.chance_ahead("", "Full", "WR", 1)[0] == pytest.approx(1.0)  # healthy: nothing extra


def test_yahoo_login_reads_the_code_from_the_pasted_address(monkeypatch):
    import pytest

    from fantasygm.adapters.yahoo import DEFAULT_REDIRECT, YahooAdapter, login_code

    assert login_code("https://localhost:8000/yahoo?code=abc123&state=x") == "abc123"
    assert login_code("  localhost:8000/yahoo?code=abc123 ") == "abc123"
    assert login_code("code=abc123") == "abc123"
    assert login_code(" abc123 ") == "abc123"
    for bad in ("", "https://localhost:8000/yahoo?error=access_denied&code="):
        with pytest.raises(ValueError):
            login_code(bad)

    monkeypatch.delenv("YAHOO_REDIRECT_URI", raising=False)
    y = YahooAdapter("key", "secret", interactive=False)
    assert y.redirect_uri == DEFAULT_REDIRECT and "oob" not in y.authorize_url()
    assert "redirect_uri=https%3A%2F%2Flocalhost%3A8000%2Fyahoo" in y.authorize_url()
    monkeypatch.setenv("YAHOO_REDIRECT_URI", "https://example.test/cb")
    assert YahooAdapter("key", "secret").redirect_uri == "https://example.test/cb"


def test_yahoo_app_without_fantasy_permission_explains_and_forgets_the_login(monkeypatch):
    import pytest

    from fantasygm.adapters.yahoo import YahooAdapter
    from fantasygm.config import ConfigError

    class Tokens:
        tokens = {"refresh_token": "r", "consumer_key": "key"}

        def load(self):
            return self.tokens

        def clear(self):
            self.tokens = None

    store = Tokens()
    y = YahooAdapter("key", "secret", interactive=False, token_store=store)
    assert y.is_authorized()

    def refused(*_):
        raise RuntimeError(b'{"error": {"description": "This application is not authorized to perform this action."}}')

    monkeypatch.setattr(y, "_load_league", refused)
    with pytest.raises(ConfigError, match="approves each app"):
        y.load_league("25220", Sport.BASKETBALL)
    assert store.tokens is None and not y.is_authorized()  # the next try asks for a fresh login

    def other(*_):
        raise RuntimeError("something else")

    store.tokens = {"refresh_token": "r", "consumer_key": "key"}
    monkeypatch.setattr(y, "_load_league", other)
    with pytest.raises(RuntimeError):
        y.load_league("25220", Sport.BASKETBALL)
    assert y.is_authorized()  # other errors keep the login


def test_espn_basketball_weeks_are_calendar_weeks_from_opening_day():
    from datetime import date

    from fantasygm.adapters.espn import espn_week_dates

    periods = {"1": [1], "2": [2], "10": [10], "19": [19, 20], "21": [23, 24]}
    weeks = espn_week_dates(date(2026, 10, 20), periods, final=date(2027, 4, 11))  # opening night: a Tuesday
    assert weeks[1] == (date(2026, 10, 20), date(2026, 10, 25))  # to the first Sunday
    assert weeks[2] == (date(2026, 10, 26), date(2026, 11, 1))
    assert weeks[10] == (date(2026, 12, 21), date(2026, 12, 27))
    assert weeks[19] == (date(2027, 2, 22), date(2027, 3, 7))  # a two-week playoff round
    assert weeks[21] == (date(2027, 3, 22), date(2027, 4, 4))
    assert espn_week_dates(date(2026, 10, 20), {"24": [24]}, final=date(2027, 4, 1))[24][1] == date(2027, 4, 1)
