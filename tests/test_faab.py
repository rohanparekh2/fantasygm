"""Waiver bids: a pickup's share of what the rest of the budget buys."""

from fantasygm.adapters.sleeper import parse_faab
from fantasygm.engine.faab import faab_bids, waiver_weeks_left
from fantasygm.fake import fake_football_league


def _league(left: dict[str, float], week: int = 10):
    league, _ = fake_football_league(n_teams=4, seed=1)
    league.current_week = week
    league.rules.faab_budget = 100.0
    league.rules.faab_left = left
    return league


def test_no_budget_no_bids():
    league, _ = fake_football_league(seed=1)
    assert faab_bids(league, "t0", [0.01, 0.02]) == [None, None]


def test_bigger_gains_get_bigger_bids_and_never_more_than_you_have():
    league = _league({"t0": 80.0, "t1": 90.0, "t2": 90.0, "t3": 90.0})
    bids = faab_bids(league, "t0", [0.03, 0.01, 0.005, 0.0])
    amounts = [b.amount for b in bids]
    assert amounts == sorted(amounts, reverse=True) and amounts[-1] == 0
    assert all(b.amount <= 80 for b in bids)
    weeks = waiver_weeks_left(league)
    # The fair bid is the pickup's share of a budget spread over the weeks left.
    g, typical = 0.03, 0.01
    assert abs(bids[0].fair - 80 * g / (g + typical * (weeks - 1))) < 1e-9


def test_no_need_to_outbid_what_rivals_have():
    league = _league({"t0": 100.0, "t1": 5.0, "t2": 3.0, "t3": 0.0})
    bid = faab_bids(league, "t0", [0.05, 0.01])[0]
    assert bid.capped and bid.amount == 6 and bid.max_rival == 5.0


def test_last_week_spend_it_all():
    league = _league({"t0": 40.0, "t1": 90.0, "t2": 90.0, "t3": 90.0})
    league.current_week = league.regular_season_weeks + len(league.playoff_weeks())
    assert waiver_weeks_left(league) == 1
    assert faab_bids(league, "t0", [0.01])[0].amount == 40


def test_sleeper_faab():
    rosters = [{"roster_id": 1, "settings": {"waiver_budget_used": 30}}, {"roster_id": 2, "settings": {}}]
    assert parse_faab({"waiver_type": 2, "waiver_budget": 100}, rosters) == (100.0, {"1": 70.0, "2": 100.0})
    assert parse_faab({"waiver_type": 0, "waiver_budget": 100}, rosters) == (None, {})
