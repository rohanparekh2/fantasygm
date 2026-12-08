from dataclasses import replace
from datetime import date, timedelta

import numpy as np
import pytest

from fantasygm.fake import fake_basketball_league
from fantasygm.models import ScoringType
from fantasygm.randomness import RandomSource
from fantasygm.sports import BasketballModule
from fantasygm.sports.basketball import EXTRA_CATEGORIES, NINE_CAT, category_zscores
from fantasygm.sports.nbasim import (
    game_moments, play_chances, play_marginals, sample_week, typical_week, week_moments,
)

STAR = {"MIN": 34.0, "FGM": 8.5, "FGA": 18.0, "3PM": 2.5, "3PA": 7.0, "FTM": 5.0, "FTA": 6.0, "PTS": 24.5,
        "REB": 7.0, "OREB": 1.5, "DREB": 5.5, "AST": 6.5, "STL": 1.2, "BLK": 0.6, "TO": 3.0}
STATS = ["FGM", "FGA", "FTM", "FTA", "3PM", "PTS", "REB", "AST", "STL", "BLK", "TO", "MIN"]


def test_simulation_matches_its_moments():
    games = [{**STAR, **play_chances(k, k == 3)} for k in range(1, 5)]
    sims = sample_week(np.random.default_rng(0), games, 100_000)
    for stat, (mean, var) in week_moments(games, STATS).items():
        assert sims[stat].mean() == pytest.approx(mean, rel=0.02)
        assert sims[stat].std() == pytest.approx(var ** 0.5, rel=0.03)


def test_points_follow_made_shots_and_projected_points():
    sims = sample_week(np.random.default_rng(0), [STAR], 50_000)
    assert sims["PTS"].mean() == pytest.approx(STAR["PTS"], rel=0.02)
    off = {**STAR, "PTS": 30.0}  # a platform projection that disagrees with its own makes
    assert sample_week(np.random.default_rng(0), [off], 50_000)["PTS"].mean() == pytest.approx(30.0, rel=0.02)
    only_pts = {"MIN": 30.0, "PTS": 20.0}
    assert sample_week(np.random.default_rng(0), [only_pts], 50_000)["PTS"].mean() == pytest.approx(20.0, rel=0.02)


def test_absences_cluster():
    games = [{**STAR, **play_chances(k, False)} for k in range(1, 4)]
    m, cov = play_marginals(games)
    assert m[0] == pytest.approx(play_chances(1, False)["P_PLAY"])
    assert m[0] > m[1] > m[2]
    assert cov[0, 1] > 0  # missing one game makes missing the next likelier
    sims = sample_week(np.random.default_rng(0), games, 100_000)
    miss_all = (1 - m[0]) * (1 - games[1]["P_RETURN"]) * (1 - games[2]["P_RETURN"])
    assert (sims["MIN"] == 0).mean() == pytest.approx(miss_all, abs=0.003)
    played_all = sample_week(np.random.default_rng(0), [STAR] * 3, 100_000)
    assert sims["PTS"].mean() < played_all["PTS"].mean()
    assert sims["PTS"].std() > played_all["PTS"].std()


def test_typical_week_counts_missed_games_like_the_simulation():
    chances = play_chances(4, False)
    sims = sample_week(np.random.default_rng(0), [{**STAR, **chances}] * 4, 100_000)
    for stat, (mean, var) in typical_week(STAR, 4, [s for s in STATS if s != "MIN"], chances=chances).items():
        assert sims[stat].mean() == pytest.approx(mean, rel=0.02)
        assert sims[stat].std() == pytest.approx(var ** 0.5, rel=0.03)
    # Without chances it's the old every-game week; fractional weeks sit between whole ones.
    assert typical_week(STAR, 3.5, ["PTS"])["PTS"] == pytest.approx(game_moments(STAR, 3.5, ["PTS"])["PTS"], rel=0.01)
    three, four = (typical_week(STAR, k, ["PTS"], chances=chances)["PTS"] for k in (3, 4))
    half = typical_week(STAR, 3.5, ["PTS"], chances=chances)["PTS"]
    assert three[0] < half[0] < four[0] and three[1] < half[1] < four[1]
    # Missing games spreads points far more than steals: whole games' worth at a time.
    with_misses = typical_week(STAR, 4, ["PTS", "STL"], chances=chances)
    every_game = typical_week(STAR, 4, ["PTS", "STL"])
    assert with_misses["PTS"][1] / every_game["PTS"][1] > 1.3 > with_misses["STL"][1] / every_game["STL"][1]


def test_joint_stats_and_fractional_weeks():
    m = game_moments(STAR, 3.5, ["PTS", "DD", "FPTS"], {"PTS": 1, "REB": 1.2, "DD": 5})
    assert m["PTS"][0] == pytest.approx(STAR["PTS"] * 3.5, rel=0.01)
    assert 0 < m["DD"][0] < 3.5
    assert m["FPTS"][0] == pytest.approx((STAR["PTS"] + 1.2 * STAR["REB"]) * 3.5 + 5 * m["DD"][0], rel=0.03)


@pytest.fixture
def points_league():
    league, proj = fake_basketball_league(n_teams=4, seed=3)
    pts = {"PTS": 1.0, "REB": 1.2, "AST": 1.5, "STL": 3.0, "BLK": 3.0, "TO": -1.0, "DD": 2.0}
    league.scoring = replace(league.scoring, scoring_type=ScoringType.H2H_POINTS, categories=(), points=pts)
    return league, BasketballModule(proj)


def test_points_league_simulates_and_scores(points_league):
    league, sport = points_league
    a, b = league.teams[0], league.teams[1]
    sa = sport.sample_team_week(a, league.current_week, league, RandomSource(0), 500)
    sb = sport.sample_team_week(b, league.current_week, league, RandomSource(1), 500)
    assert set(sa) == {"FPTS"} and sa["FPTS"].mean() > 0
    result = sport.score_matchup(sa, sb, league.scoring)
    assert 0 <= result.wins.mean() <= 1
    ma, mb = sport.week_moments(a, league), sport.week_moments(b, league)
    assert 0 < sport.expected_wins(ma, mb, league.scoring) < 1
    best = max(a.roster, key=lambda p: sport.player_value(p, league))
    assert sport.display_stats(best, league)["FPTS/G"] == pytest.approx(sport.player_value(best, league))
    assert sport.profile(a, league)["kind"] == "lineup"


def test_extra_categories_simulate():
    league, proj = fake_basketball_league(n_teams=4, seed=3)
    cats = (*NINE_CAT[:2], EXTRA_CATEGORIES["3P%"], EXTRA_CATEGORIES["A/TO"], EXTRA_CATEGORIES["DD"],
            EXTRA_CATEGORIES["OREB"])
    league.scoring = replace(league.scoring, categories=cats)
    sport = BasketballModule(proj)
    team = league.teams[0]
    sims = sport.sample_team_week(team, league.current_week, league, RandomSource(0), 200)
    assert {"3PM", "3PA", "AST", "TO", "DD"} <= set(sims)
    probs = sport.category_win_probs(sport.week_moments(team, league), sport.week_moments(league.teams[1], league), cats)
    assert all(0 <= p <= 1 for p in probs)
    z = category_zscores(league.all_players, proj, cats)
    assert all("DD" in row for row in z.values())


def test_listed_out_days_drop_from_the_schedule():
    from fantasygm.data.nba import NbaProjections
    from fantasygm.models import Player, Sport

    today = date(2026, 12, 7)
    proj = NbaProjections(2026, {10: (today, today + timedelta(days=6))})
    proj.today = today
    proj.team_dates["BOS"] = [today + timedelta(days=d) for d in (0, 1, 3, 5)]
    proj.team_of[1] = "BOS"
    proj.player_map["p"] = 1
    player = Player("p", "P", Sport.BASKETBALL, ("PG",), "BOS")
    assert len(proj.game_days(player, 10)) == 4
    proj.out_until[1] = today + timedelta(days=2)
    assert proj.game_days(player, 10) == {today + timedelta(days=3), today + timedelta(days=5)}
    proj.game_lines[1][today + timedelta(days=1)] = dict(STAR)
    line = proj.game_line(player, today + timedelta(days=1))
    assert line["P_PLAY"] == play_chances(2, True)["P_PLAY"]  # second game ahead, a back-to-back


def test_typical_week_matches_the_simulation_team_by_team():
    """The screens' typical week counts what the simulation counts: games that make the daily
    lineup. A team stacked at one position starts fewer of its games."""
    league, proj = fake_basketball_league(seed=4)
    sport = BasketballModule(proj)
    weeks = range(league.current_week + 1, league.regular_season_weeks + 1)
    stacked = league.teams[1]
    centers = [p for t in league.teams for p in t.roster if p.positions == ("C",)]
    stacked.roster = stacked.roster[:7] + centers[:6]  # six centers for two C spots (and UTIL)
    for team in (league.teams[0], stacked):
        analytic = sport.week_moments(team, league)
        sims = [sport.sample_team_week(team, w, league, RandomSource(0), 2000) for w in weeks]
        for stat in ("PTS", "REB", "STL"):
            simulated = np.mean([s[stat].mean() for s in sims])
            assert analytic[stat][0] == pytest.approx(simulated, rel=0.02)
    every_game = sum(sport.typical_games(p, league) for p in stacked.roster)
    assert sum(sport.lineup_games(stacked, league).values()) < every_game
