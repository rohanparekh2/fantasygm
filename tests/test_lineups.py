"""This week's lineups, side by side: what the matchup view shows."""

from fantasygm.engine.lineups import week_side
from fantasygm.fake import fake_basketball_league, fake_football_league
from fantasygm.models import WeekProgress
from fantasygm.sports import BasketballModule, FootballModule
from fantasygm.sports.lineup import NON_STARTING


def test_football_lineup_fills_every_slot_and_adds_up():
    league, proj = fake_football_league(seed=5)
    sport = FootballModule(proj)
    side = week_side(league, sport, "t0")
    slots = [s for s, n in league.scoring.lineup_slots.items() if s not in NON_STARTING for _ in range(n)]
    assert [x.slot for x in side.starters] == slots  # in the league's slot order, so two sides line up
    assert side.so_far is None  # before kickoff
    assert abs(side.projected - sum(x.projection for x in side.starters if x.projection)) < 1e-9
    roster = {p.id for p in league.team("t0").roster}
    shown = [x.player.id for x in side.starters + side.bench if x.player]
    assert sorted(shown) == sorted(roster)  # everyone once: the whole team, even on a bye
    assert all(x.slot is None for x in side.bench)


def test_finished_starters_are_named_only_when_certain():
    league, proj = fake_football_league(seed=5)
    sport = FootballModule(proj)
    roster = league.team("t0").roster
    qb = next(p for p in roster if p.positions == ("QB",))
    league.progress = WeekProgress(week=league.current_week, finished={qb.id}, team_stats={"t0": {"FPTS": 22.0}},
                                   slots_used={"t0": {"QB": 1}})
    side = week_side(league, sport, "t0")
    assert side.so_far == 22.0 and side.projected > 22.0
    first = side.starters[0]
    assert first.slot == "QB" and first.state == "played" and first.player == qb  # he must have been the QB

    # Two finished players for one filled slot: either could have started, so neither is named.
    rb = next(p for p in roster if "RB" in p.positions)
    league.progress.finished = {qb.id, rb.id}
    side = week_side(league, sport, "t0")
    assert side.starters[0].state == "played" and side.starters[0].player is None
    assert {x.player.id for x in side.bench if x.state == "played"} == {qb.id, rb.id}


def test_basketball_counts_games_left():
    league, proj = fake_basketball_league(seed=3)
    side = week_side(league, BasketballModule(proj), "t0")
    assert not side.starters and len(side.bench) == len(league.team("t0").roster)
    assert all(x.games is not None and x.games >= 0 for x in side.bench)
    assert side.bench == sorted(side.bench, key=lambda x: (x.state == "out", -(x.games or 0), x.player.name))


def test_finished_starters_show_their_points_in_the_slot_they_filled():
    league, proj = fake_football_league(seed=5)
    sport = FootballModule(proj)
    roster = league.team("t0").roster
    rbs = [p for p in roster if "RB" in p.positions][:2]
    bench_rb = [p for p in roster if "RB" in p.positions][2]
    flex = next(s for s in league.scoring.lineup_slots if "FLEX" in s)
    league.progress = WeekProgress(
        week=league.current_week, finished={rbs[0].id, rbs[1].id, bench_rb.id},
        team_stats={"t0": {"FPTS": 30.0}}, slots_used={"t0": {"RB": 1, flex: 1}},
        player_points={rbs[0].id: 12.0, rbs[1].id: 18.0, bench_rb.id: 25.0},
        started={rbs[0].id: "RB", rbs[1].id: flex})
    side = week_side(league, sport, "t0")
    played = {x.player.id: (x.slot, x.points) for x in side.starters if x.state == "played"}
    assert played == {rbs[0].id: ("RB", 12.0), rbs[1].id: (flex, 18.0)}  # three finished, but two started
    benched = next(x for x in side.bench if x.player == bench_rb)
    assert benched.state == "played" and benched.points == 25.0
