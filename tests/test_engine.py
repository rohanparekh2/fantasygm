import pytest

from fantasygm.engine import apply_trade, evaluate_trade, simulate_season
from fantasygm.engine.simulator import bracket_order
from fantasygm.fake import fake_basketball_league, fake_football_league
from fantasygm.models import Trade
from fantasygm.sports import BasketballModule, FootballModule, category_zscores

N = 300


@pytest.fixture(scope="module")
def nba():
    league, proj = fake_basketball_league(seed=3)
    return league, BasketballModule(proj), proj


@pytest.fixture(scope="module")
def nfl():
    league, proj = fake_football_league(seed=3)
    return league, FootballModule(proj)


def test_bracket_order():
    assert bracket_order(8) == [1, 8, 4, 5, 2, 7, 3, 6]


@pytest.mark.parametrize("fixture", ["nba", "nfl"])
def test_odds_add_up(fixture, request):
    league, sport = request.getfixturevalue(fixture)[:2]
    out = simulate_season(league, sport, n_sims=N, seed=0)
    assert sum(t.playoff_odds for t in out.teams.values()) == pytest.approx(league.playoff_teams)
    assert sum(t.title_odds for t in out.teams.values()) == pytest.approx(1.0)


def test_simulation_is_deterministic(nba):
    league, sport, _ = nba
    assert simulate_season(league, sport, N, seed=5) == simulate_season(league, sport, N, seed=5)


def test_apply_trade_moves_players_without_touching_original(nba):
    league, _, _ = nba
    a, b = league.teams[0], league.teams[1]
    pa, pb = a.roster[0].id, b.roster[0].id
    traded = apply_trade(league, Trade.two_team(a.id, [pa], b.id, [pb]))
    assert pb in [p.id for p in traded.team(a.id).roster]
    assert pa in [p.id for p in traded.team(b.id).roster]
    assert pa in [p.id for p in league.team(a.id).roster]
    with pytest.raises(ValueError):
        apply_trade(league, Trade.two_team(a.id, [pb], b.id, []))


def test_trade_does_not_change_uninvolved_players_luck(nba):
    """With common random numbers, an empty trade changes nothing at all."""
    league, sport, _ = nba
    a, b = league.teams[0].id, league.teams[1].id
    impacts = evaluate_trade(league, sport, Trade.two_team(a, [], b, []), n_sims=N, seed=2)
    assert all(i.title_odds_change == 0 and i.expected_wins_change == 0 for i in impacts.values())


def test_lopsided_trade_helps_the_receiving_team(nba):
    league, sport, proj = nba
    z = category_zscores([p for t in league.teams for p in t.roster], proj)
    value = lambda p: sum(z[p.id].values())
    a, b = league.teams[0], league.teams[1]
    trade = Trade.two_team(
        a.id, [min(a.roster, key=value).id], b.id, [max(b.roster, key=value).id]
    )
    impacts = evaluate_trade(league, sport, trade, n_sims=N, seed=2)
    assert impacts[a.id].expected_wins_change > 0
    assert impacts[b.id].expected_wins_change < 0


def test_playoffs_in_progress_use_real_seeds_and_results():
    from fantasygm.engine.week import matchup_outlook, no_matchup_reason
    from fantasygm.fake import fake_football_league
    from fantasygm.models import Matchup, Record
    from fantasygm.sports import FootballModule

    league, proj = fake_football_league(seed=4)
    sport = FootballModule(proj)
    reg = league.regular_season_weeks
    league.current_week = reg + 2  # semifinals of a 6-team bracket
    league.records = {t.id: Record(5, 9) for t in league.teams}
    league.playoff_seeds = {f"t{i}": i + 1 for i in range(6)}
    league.eliminated = {"t4", "t5"}  # seeds 5 and 6 lost in round 1
    league.schedule += [Matchup(reg + 2, "t0", "t3", "playoff"), Matchup(reg + 2, "t1", "t2", "playoff"),
                        Matchup(reg + 2, "t4", "t5", "consolation")]

    out = simulate_season(league, sport, n_sims=500)
    for i in range(10):
        o = out.teams[f"t{i}"]
        assert o.playoff_odds == (1.0 if i < 6 else 0.0)
        if i >= 4:
            assert o.title_odds == 0.0  # eliminated or never in the bracket
    assert sum(out.teams[f"t{i}"].title_odds for i in range(4)) == pytest.approx(1.0)

    m = matchup_outlook(league, sport, "t0", n_sims=200)
    assert (m.kind, m.opponent_id) == ("playoff", "t3")
    assert matchup_outlook(league, sport, "t4", n_sims=200).kind == "consolation"
    assert matchup_outlook(league, sport, "t7", n_sims=200) is None
    assert "over" in no_matchup_reason(league, "t7")
