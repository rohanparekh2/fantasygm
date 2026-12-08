from datetime import date, timedelta

import pytest

from fantasygm.data.static import StaticBasketballProjections
from fantasygm.engine import execute_trade, find_trades, screen_trades
from fantasygm.engine.search import _drop_padded
from fantasygm.fake import fake_basketball_league, fake_football_league
from fantasygm.models import Player, Sport, Team, Trade
from fantasygm.sports import BasketballModule, FootballModule


@pytest.fixture(scope="module")
def nba():
    league, proj = fake_basketball_league(seed=7)
    return league, BasketballModule(proj)


def test_uneven_trade_picks_up_and_drops(nba):
    league, sport = nba
    league.free_agents = [Player("fa1", "Free Agent", Sport.BASKETBALL, ("PG",), "NBA00")]
    sport.projections.per_game_stats["fa1"] = dict(sport.projections.per_game_stats[league.teams[0].roster[0].id])
    try:
        a, b = league.teams[0], league.teams[1]
        trade = Trade.two_team(a.id, [a.roster[0].id, a.roster[1].id], b.id, [b.roster[0].id])
        after, adjustments = execute_trade(league, trade, sport)
        assert len(after.team(a.id).roster) == len(a.roster)
        assert len(after.team(b.id).roster) == len(b.roster)
        adj = {x.team_id: x for x in adjustments}
        assert [p.id for p in adj[a.id].added] == ["fa1"]
        assert len(adj[b.id].dropped) == 1
        dropped = adj[b.id].dropped[0]
        assert sport.player_value(dropped, league) == min(
            sport.player_value(p, league) for p in [*b.roster, a.roster[0], a.roster[1]] if p.id != b.roster[0].id
        )
        assert dropped in after.free_agents and "fa1" not in [p.id for p in after.free_agents]
    finally:
        league.free_agents = []


def test_daily_lineup_limits_cap_games():
    day = date(2026, 12, 7)
    players = [Player(f"p{i}", f"P{i}", Sport.BASKETBALL, ("C",), "X") for i in range(3)]
    stats = {p.id: {"PTS": 10.0 + i} for i, p in enumerate(players)}
    proj = StaticBasketballProjections(stats, days={("X", 1): {day, day + timedelta(days=1)}})
    league, _ = fake_basketball_league(n_teams=2)
    league.teams[0].roster = players
    league.scoring.lineup_slots = {"C": 2, "BN": 1}
    counts = BasketballModule(proj).games_counted(league.teams[0], 1, league)
    assert sum(counts.values()) == 4  # 2 slots x 2 days, though 3 players play both days
    assert counts["p0"] == 0  # the least valuable sits


@pytest.mark.parametrize("fixture", ["nba", "nfl"])
def test_suggestions_help_me_without_hurting_partner(fixture):
    if fixture == "nba":
        league, proj = fake_basketball_league(seed=7)
        sport = BasketballModule(proj)
    else:
        league, proj = fake_football_league(seed=7)
        sport = FootballModule(proj)
    suggestions = find_trades(league, sport, "t0", n_sims=300, shortlist=12, top_k=5)
    assert suggestions
    for s in suggestions:
        assert s.score > 0
        assert s.partner.expected_wins_change >= 0
        assert s.mine.explanation


def test_screen_skips_trades_lopsided_against_partner(nba):
    league, sport = nba
    me = league.team("t0")
    worst = min(me.roster, key=lambda p: sport.player_value(p, league))
    best_elsewhere = max(
        (p for t in league.teams if t.id != "t0" for p in t.roster), key=lambda p: sport.player_value(p, league)
    )
    for c in screen_trades(league, sport, "t0", max_players_per_side=1):
        ids = {m.player_id for m in c.trade.moves}
        assert ids != {worst.id, best_elsewhere.id}


def test_padded_trades_are_dropped():
    class Fake:
        def __init__(self, moves, score):
            self.trade, self.score = Trade(tuple(moves)), score

    from fantasygm.models import Move
    a, b, c = Move("a", "t0", "t1"), Move("b", "t1", "t0"), Move("c", "t0", "t1")
    simple, padded, better = Fake([a, b], 0.05), Fake([a, b, c], 0.052), Fake([b, c], 0.03)
    assert _drop_padded([padded, simple, better]) == [simple, better]


def test_dropped_players_are_not_picked_up_by_the_other_side():
    league, proj = fake_football_league(seed=3)
    sport = FootballModule(proj)
    a, b = league.teams[0], league.teams[1]
    trade = Trade.two_team(a.id, [a.roster[0].id], b.id, [b.roster[0].id, b.roster[1].id])
    after, adjustments = execute_trade(league, trade, sport)  # no free agents in this league
    adj = {x.team_id: x for x in adjustments}
    assert len(adj[a.id].dropped) == 1 and adj[b.id].added == ()
    assert len(after.team(b.id).roster) == len(b.roster) - 1  # plays short rather than claim a fresh drop
    assert adj[a.id].dropped[0] in after.free_agents
