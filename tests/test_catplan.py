"""The rest-of-season category plan."""

import pytest

from fantasygm.engine import category_plan, simulate_season
from fantasygm.engine.catplan import _Pushed
from fantasygm.engine.simulator import SampleCache
from fantasygm.fake import fake_basketball_league, fake_football_league
from fantasygm.models import ScoringType
from fantasygm.sports import BasketballModule, FootballModule


@pytest.fixture(scope="module")
def setup():
    league, proj = fake_basketball_league(seed=3)
    league.current_week = 10
    sport = BasketballModule(proj)
    # Free agents: the weakest players of the last two teams, which refill from each other.
    weakest = sorted(league.teams[9].roster, key=lambda p: sport.player_value(p, league))[:6]
    league.free_agents = weakest
    league.teams[9].roster = [p for p in league.teams[9].roster if p not in weakest] + league.teams[8].roster[:6]
    league.teams[8].roster = league.teams[8].roster[6:]
    cache = SampleCache()
    base = simulate_season(league, sport, 1000, 0, cache)
    cache.freeze()
    return league, sport, base, cache


def test_tracking_playoff_opponents(setup):
    league, sport, base, cache = setup
    tracked = simulate_season(league, sport, 1000, 0, cache, track="t0")
    assert tracked.teams == base.teams  # tracking changes nothing else
    weeks = league.playoff_weeks()
    assert set(tracked.meetings) <= set(weeks)
    for week, chances in tracked.meetings.items():
        assert "t0" not in chances and sum(chances.values()) <= base.teams["t0"].playoff_odds + 1e-9
    final = sum(tracked.meetings[weeks[-1]].values())
    assert base.teams["t0"].title_odds <= final + 1e-9  # the champion played the final


def test_plan_prices_categories_and_players(setup):
    league, sport, base, cache = setup
    plan = category_plan(league, sport, "t0", baseline=base, cache=cache, verify=4)
    assert [n.stat for n in plan.needs] and {n.stat for n in plan.needs} == {c.stat for c in sport.categories(league)}
    assert all(n.nudge > 0 and n.regular_wins >= 0 and n.title_odds_change >= 0 for n in plan.needs)
    assert sum(n.role == "push" for n in plan.needs) <= 3
    assert {f.player.id for f in plan.keep} == {p.id for p in league.team("t0").roster}
    assert all(f.team_id not in (None, "t0") and f.surplus > 0 for f in plan.targets)
    assert all(f.surplus < 0 for f in plan.sell)
    assert abs(sum(o.meet for o in plan.opponents) - sum(
        sum(c.values()) for c in simulate_season(league, sport, 1000, 0, cache, track="t0").meetings.values())) < 1e-9
    for s in plan.pickups:
        assert s.score > 0 and s.add in league.free_agents
    for t in plan.trades:
        assert t.score > 0 and t.partner.expected_wins_change >= 0


def test_weekly_estimate_matches_a_full_resimulation(setup):
    """Each category's title worth, against simulating the season with the team pushed in that
    category alone: the low-noise weekly method should land near the brute-force answer."""
    league, sport, base, cache = setup
    plan = category_plan(league, sport, "t0", baseline=base, cache=cache, verify=0)
    weeks = set(range(league.current_week + 1, league.regular_season_weeks + 1)) | {
        w for w in league.playoff_weeks() if w > league.current_week}
    cats = {c.stat: c for c in sport.categories(league)}
    brute = [simulate_season(league, sport, 1000, 0, _Pushed(cache, "t0", weeks, cats[n.stat], n.nudge))
             .teams["t0"].title_odds - base.teams["t0"].title_odds for n in plan.needs]
    estimate = [n.title_odds_change for n in plan.needs]
    assert 0.6 < sum(estimate) / sum(brute) < 1.6


def test_fit_is_measured_from_the_best_free_agent(setup):
    league, sport, base, cache = setup
    plan = category_plan(league, sport, "t0", baseline=base, cache=cache, verify=0)
    # Players on the roster are compared with the best free agent: the best one is worth more than him.
    assert max(f.fit for f in plan.keep) > 0


def test_points_leagues_have_no_category_plan():
    league, proj = fake_football_league(seed=1)
    with pytest.raises(NotImplementedError):
        category_plan(league, FootballModule(proj), "t0", n_sims=200)
    bb, bproj = fake_basketball_league(seed=1)
    bb.scoring = type(bb.scoring)(ScoringType.H2H_POINTS, lineup_slots=bb.scoring.lineup_slots,
                                  points={"PTS": 1.0})
    with pytest.raises(NotImplementedError):
        category_plan(bb, BasketballModule(bproj), "t0", n_sims=200)


def test_pickups_rank_by_title_odds_alone():
    from types import SimpleNamespace

    from fantasygm.engine import PickupSuggestion

    def pickup(title, playoff):
        return PickupSuggestion(None, None, SimpleNamespace(title_odds_change=title, playoff_odds_change=playoff))

    big_playoffs, big_title = pickup(0.011, 0.054), pickup(0.018, 0.003)
    assert big_playoffs.score > big_title.score  # the playoff gain would put it first by score
    assert sorted([big_playoffs, big_title], key=lambda s: s.rank, reverse=True) == [big_title, big_playoffs]
