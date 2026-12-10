"""Luck: records against what each week's scores deserved against the whole league."""

from fantasygm.adapters.espn import parse_results as espn_results
from fantasygm.adapters.sleeper import parse_results as sleeper_results
from fantasygm.engine.luck import luck_report
from fantasygm.fake import fake_basketball_league, fake_football_league
from fantasygm.models import Matchup, ScoringType
from fantasygm.sports import BasketballModule, FootballModule


def _four_team_league():
    league, proj = fake_football_league(n_teams=4, seed=1)
    league.current_week = 3
    league.schedule = [Matchup(1, "t0", "t1"), Matchup(1, "t2", "t3"), Matchup(2, "t0", "t2"), Matchup(2, "t1", "t3")]
    # Week 1: t0 has the league's second-best score but faces the best; t3 wins with the worst.
    # Week 2: t0 has the best score and wins.
    league.results = {
        1: {"t0": {"FPTS": 120.0}, "t1": {"FPTS": 130.0}, "t2": {"FPTS": 80.0}, "t3": {"FPTS": 90.0}},
        2: {"t0": {"FPTS": 140.0}, "t1": {"FPTS": 100.0}, "t2": {"FPTS": 110.0}, "t3": {"FPTS": 95.0}},
    }
    return league, FootballModule(proj)


def test_all_play_and_luck_in_a_points_league():
    league, sport = _four_team_league()
    rep = luck_report(league, sport, "t0")
    t0, t3 = rep.teams["t0"], rep.teams["t3"]
    assert (t0.wins, t0.losses) == (1, 1)
    assert (t0.all_play_wins, t0.all_play_losses) == (5, 1)  # beat 2 of 3, then 3 of 3
    assert abs(t0.deserved_wins - (2 / 3 + 1)) < 1e-9
    assert t0.luck < 0 and t3.luck > 0  # t3 won week 1 with a better-than-worst score only
    assert abs(sum(t.luck for t in rep.teams.values())) < 1e-9  # luck is zero-sum
    assert t0.points == 260.0
    r = rep.recap
    assert r.week == 2 and r.result == "win" and r.opponent_id == "t2"
    assert (r.beat, r.lost_to, r.teams, r.rank) == (3, 0, 3, 1) and r.top_team == "t0"


def test_category_leagues_use_category_tallies():
    league, proj = fake_basketball_league(n_teams=2, seed=1)
    league.current_week = 2
    league.schedule = [Matchup(1, "t0", "t1")]
    cats = [c.stat for c in league.scoring.categories]
    # Percentages without makes and attempts still compare (they stand in for both).
    a = {c: 10.0 for c in cats} | {"FG%": 0.50, "FT%": 0.80}
    b = {c: 5.0 for c in cats} | {"FG%": 0.45, "FT%": 0.85}
    league.results = {1: {"t0": a, "t1": b}}
    rep = luck_report(league, BasketballModule(proj), "t0")
    assert rep.weeks == [1] and rep.recap.lines
    if league.scoring.scoring_type is ScoringType.H2H_CATEGORIES:
        assert rep.teams["t0"].wins == rep.recap.score  # categories won
    assert rep.recap.result == "win" and rep.teams["t0"].luck == 0  # two teams: all-play is the matchup


def test_no_results_no_luck():
    league, proj = fake_football_league(seed=1)
    rep = luck_report(league, FootballModule(proj), "t0")
    assert rep.weeks == [] and rep.recap is None


def test_platform_results():
    schedule = [
        {"matchupPeriodId": 1, "home": {"teamId": 1, "totalPoints": 101.5}, "away": {"teamId": 2, "totalPoints": 99.0}},
        {"matchupPeriodId": 2, "home": {"teamId": 1, "totalPoints": 0}, "away": {"teamId": 2, "totalPoints": 0}},
    ]
    assert espn_results(schedule, regular_weeks=14, current_week=2) == {1: {"1": {"FPTS": 101.5}, "2": {"FPTS": 99.0}}}
    cat = [{"matchupPeriodId": 1, "home": {"teamId": 1, "cumulativeScore": {"scoreByStat": {"0": {"score": 500.0}}}},
            "away": {"teamId": 2, "cumulativeScore": {"scoreByStat": {"0": {"score": 450.0}}}}}]
    assert espn_results(cat, 20, 2, {"0": "PTS"}) == {1: {"1": {"PTS": 500.0}, "2": {"PTS": 450.0}}}
    by_week = {1: [{"roster_id": 1, "points": 88.2}, {"roster_id": 2, "points": 120.0}], 2: [{"roster_id": 1}]}
    assert sleeper_results(by_week, current_week=2, regular_weeks=14) == {1: {"1": {"FPTS": 88.2}, "2": {"FPTS": 120.0}}}


def test_demo_luck_matches_its_standings():
    from fantasygm.demo import demo_football

    league, sport = demo_football()
    rep = luck_report(league, sport, "t0")
    assert rep.weeks == list(range(1, league.current_week))
    for tid, rec in league.records.items():
        assert (rep.teams[tid].wins, rep.teams[tid].losses) == (rec.wins, rec.losses)
