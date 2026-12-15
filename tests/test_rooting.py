"""Who to root for: this week's games, each simulated with either side winning."""

from fantasygm.engine import who_to_root_for
from fantasygm.engine.simulator import SampleCache, simulate_season
from fantasygm.fake import fake_basketball_league, fake_football_league
from fantasygm.sports import BasketballModule, FootballModule


def _late(league):
    league.current_week = league.regular_season_weeks - 1  # games left, and they matter
    return league


def test_forcing_a_winner_flips_only_that_game():
    league, proj = fake_football_league(seed=5)
    sport = FootballModule(proj)
    _late(league)
    m = next(m for m in league.remaining_matchups() if m.week == league.current_week)
    key = (m.week, frozenset((m.team_a, m.team_b)))
    cache = SampleCache()
    a = simulate_season(league, sport, 1000, 0, cache, winners={key: m.team_a}).teams
    b = simulate_season(league, sport, 1000, 0, cache, winners={key: m.team_b}).teams
    # A points game is one win: forcing it moves exactly one win between the two teams, nothing else.
    assert abs((a[m.team_a].expected_wins - b[m.team_a].expected_wins) - 1) < 0.01
    others = [t.id for t in league.teams if t.id not in (m.team_a, m.team_b)]
    assert all(a[t].expected_wins == b[t].expected_wins for t in others)


def test_category_games_flip_the_tallies():
    league, proj = fake_basketball_league(seed=5)
    sport = BasketballModule(proj)
    _late(league)
    m = next(m for m in league.remaining_matchups() if m.week == league.current_week)
    key = (m.week, frozenset((m.team_a, m.team_b)))
    a = simulate_season(league, sport, 500, 0, winners={key: m.team_a}).teams
    b = simulate_season(league, sport, 500, 0, winners={key: m.team_b}).teams
    total = lambda o: o[m.team_a].expected_wins + o[m.team_b].expected_wins
    assert abs(total(a) - total(b)) < 1e-9  # the same categories, just swapped where the result flips
    assert a[m.team_a].expected_wins > b[m.team_a].expected_wins


def test_root_for_lists_my_game_first_and_a_win_never_hurts():
    league, proj = fake_football_league(seed=5)
    sport = FootballModule(proj)
    _late(league)
    games = who_to_root_for(league, sport, "t0", n_sims=1000)
    assert games[0].mine and games[0].root_for == "t0" and games[0].playoff_change >= 0
    assert len(games) == len(league.teams) // 2
    for g in games[1:]:
        assert not g.mine and g.root_for in (g.team_a, g.team_b, None)
        assert g.root_for is None or g.title_change > 0 or (g.title_change == 0 and g.playoff_change > 0) \
            or abs(g.title_change) < 0.001


def test_no_games_left_in_the_playoffs():
    league, proj = fake_football_league(seed=5)
    league.current_week = league.regular_season_weeks + 1
    assert who_to_root_for(league, FootballModule(proj), "t0", n_sims=200) == []


def test_a_change_within_the_noise_counts_as_none():
    import numpy as np
    from fantasygm.engine.rooting import _change

    rng = np.random.default_rng(0)
    # The same seasons either way, except a few flipped both ways: no real difference.
    a = rng.random(2000) < 0.07
    b = a.copy()
    flip = rng.choice(2000, 40, replace=False)
    b[flip[:20]] = ~b[flip[:20]]
    a[flip[20:]] = ~a[flip[20:]]
    assert _change(a, b) == 0.0
    # A real difference: one side wins the title in many more seasons.
    b = a.copy()
    b[np.flatnonzero(a)[:60]] = False
    assert _change(a, b) > 0.02


def test_simulation_can_return_one_teams_seasons():
    league, proj = fake_football_league(seed=1)
    sport = FootballModule(proj)
    out = simulate_season(league, sport, 300, 0, keep="t0")
    assert out.by_sim["title"].shape == (300,)
    assert out.by_sim["title"].mean() == out.teams["t0"].title_odds
    assert out.by_sim["playoffs"].mean() == out.teams["t0"].playoff_odds
