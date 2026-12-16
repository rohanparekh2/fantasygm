"""Start/sit: lineups that maximize the chance to win."""

from fantasygm.data.static import StaticFootballProjections
from fantasygm.engine import start_sit
from fantasygm.fake import fake_basketball_league, fake_football_league
from fantasygm.models import WeekProgress
from fantasygm.sports import BasketballModule, FootballModule
from fantasygm.sports.lineup import assign_exact


def test_football_lineup_is_legal_and_never_worse_than_the_usual_one():
    league, proj = fake_football_league(seed=5)
    sport = FootballModule(proj)
    for team in league.teams[:4]:
        s = start_sit(league, sport, team.id, n_sims=4000)
        assert s.best >= s.by_points - 1e-9
        assert assign_exact([x.player for x in s.lineup], league.scoring.lineup_slots) is not None
        assert len(s.lineup) == 9 and all(x.projection > 0 for x in s.lineup)
        for c in s.changes:
            assert c.reason and c.start.id in {x.player.id for x in s.lineup}


def test_football_games_already_over_stay_put():
    league, proj = fake_football_league(seed=5)
    sport = FootballModule(proj)
    me = league.team("t0")
    qb = next(p for p in me.roster if p.positions == ("QB",))
    league.progress = WeekProgress(week=1, finished={qb.id}, team_stats={"t0": {"FPTS": 22.0}},
                                   slots_used={"t0": {"QB": 1}})
    s = start_sit(league, sport, "t0", n_sims=2000)
    assert qb in s.locked and all(x.slot != "QB" for x in s.lineup)
    assert all(x.player.positions != ("QB",) or x.slot == "SUPERFLEX" for x in s.lineup)


def test_football_without_an_opponent_uses_an_average_team():
    league, proj = fake_football_league(seed=5)
    league.current_week = 15  # past the schedule: no opponent set
    s = start_sit(league, FootballModule(StaticFootballProjections(proj.weekly_stats)), "t0", n_sims=1000)
    assert s.lineup and "average team" in (s.note or "")


def test_basketball_sits_players_only_on_crowded_days():
    league, proj = fake_basketball_league(seed=6)
    sport = BasketballModule(proj)
    s = start_sit(league, sport, "t0", n_sims=1000)
    assert s.days and s.best >= s.by_points - 1e-9
    slots = league.scoring.lineup_slots
    for d, starters, sitting in s.days:
        assert assign_exact([x.player for x in starters], slots) is not None
        if sitting:  # someone sits only if everyone playing couldn't start
            assert assign_exact([x.player for x in starters + sitting], slots) is None


def test_lineup_changes_carry_the_chance_to_win_this_week():
    league, proj = fake_football_league(seed=5)
    sport = FootballModule(proj)
    s = start_sit(league, sport, "t0", n_sims=4000)
    assert abs(s.win_change - (s.best - s.by_points)) < 1e-9  # the objective is the chance to win
    for c in s.changes + s.close_calls:
        assert c.win_change == c.change and "Chance to win" not in c.reason  # it shows as a chip instead

    league, proj = fake_basketball_league(seed=6)
    s = start_sit(league, BasketballModule(proj), "t0", n_sims=1000)
    assert s.win_change is not None and -1 <= s.win_change <= 1
    for c in s.changes:
        assert c.win_change is not None and "chance to win" not in c.reason
        assert ("categories" in c.reason) == (s.objective == "categories expected")


def test_week_odds_match_the_matchup_page():
    from fantasygm.engine import matchup_outlook
    from fantasygm.engine.week import week_odds

    league, proj = fake_football_league(seed=5)
    sport = FootballModule(proj)
    odds = week_odds(league, sport, n_sims=1000)
    assert set(odds) == {t.id for t in league.teams}  # everyone plays in week 1
    a = odds["t0"]
    b = odds[a.opponent_id]
    assert b.opponent_id == "t0" and abs(a.win + b.win + a.tie - 1) < 1e-9
    assert abs(a.win - matchup_outlook(league, sport, "t0", n_sims=1000).win) < 1e-9


def test_a_playoff_bye_says_the_lineup_does_not_count():
    from fantasygm.models import Matchup

    league, proj = fake_football_league(seed=5)
    league.current_week = league.regular_season_weeks + 1
    league.playoff_seeds = {f"t{i}": i + 1 for i in range(6)}
    league.schedule = [m for m in league.schedule if m.week <= league.regular_season_weeks] + [
        Matchup(15, "t2", "t5", "playoff"), Matchup(15, "t3", "t4", "playoff")]
    r = start_sit(league, FootballModule(proj), "t0")
    assert "bye" in r.note and "doesn't count" in r.note
    assert "bye" not in (start_sit(league, FootballModule(proj), "t2").note or "")
