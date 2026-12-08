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
