"""M7: pickup rules, streaming spots, timing, football lookahead and category leverage."""

from dataclasses import replace
from datetime import date, timedelta
from types import SimpleNamespace

import numpy as np
import pytest

from fantasygm.adapters.espn import parse_rules as espn_rules
from fantasygm.adapters.sleeper import parse_transactions
from fantasygm.adapters.yahoo import parse_rules as yahoo_rules
from fantasygm.engine import replaceable_players, stream_plan
from fantasygm.engine import streaming
from fantasygm.engine.streaming import trade_week_change, week_win_change
from fantasygm.engine.week import category_leverage
from fantasygm.fake import fake_basketball_league, fake_football_league
from fantasygm.models import LeagueRules, Player, ScoringType, Sport, WeekProgress
from fantasygm.sports import BasketballModule, FootballModule


def test_pickup_limits():
    rules = LeagueRules(adds_per_week=4, adds_this_week={"a": 3}, adds_per_season=30, adds_this_season={"b": 30})
    assert rules.adds_left("a") == 1 and rules.adds_left("b") == 0 and rules.adds_left("c") == 4
    assert LeagueRules().adds_left("a") is None
    assert "3 of 4 pickups used this week" in rules.describe("a")


# --- Basketball ---

MON = date(2026, 10, 26)  # the fake league's first week


def _bball(slots=None):
    league, proj = fake_basketball_league(seed=3)
    league.scoring.lineup_slots = slots or {"UTIL": 13}  # everyone's games count unless noted
    sport = BasketballModule(proj)
    me = league.team("t0")
    drop = min(me.roster, key=lambda p: sport.player_value(p, league))
    proj.days[("EARLY", 1)] = {MON, MON + timedelta(days=1)}  # Mon, Tue
    proj.days[("SPREAD", 1)] = {MON, MON + timedelta(days=3), MON + timedelta(days=5)}  # Mon, Thu, Sat
    drop.pro_team = "EARLY"
    fa = Player("nba:fa", "Stream Guy", Sport.BASKETBALL, ("SF",), "SPREAD")
    proj.per_game_stats[fa.id] = {k: v * 1.15 for k, v in proj.per_game_stats[drop.id].items()}
    league.free_agents = [fa]
    return league, sport, drop, fa


def test_partial_week_windows_count_only_their_days():
    league, sport, drop, fa = _bball()
    me = league.team("t0")
    from fantasygm.engine.streaming import _with_move
    later = _with_move(me, fa, drop, MON + timedelta(days=3))
    counted = sport.counted_games(later, 1, league)
    assert counted[drop.id][0] == 2 and counted[fa.id][0] == 2  # Mon+Tue, then Thu+Sat
    now = _with_move(me, fa, drop, None)
    counted = sport.counted_games(now, 1, league)
    assert drop.id not in counted and counted[fa.id][0] == 3


def test_stream_timing_keeps_the_dropped_players_games():
    league, sport, drop, fa = _bball()
    plan = stream_plan(league, sport, "t0", n_sims=3000, today=MON)
    assert drop in plan.replaceable
    best = plan.options[0]
    assert best.add == fa and best.drop == drop
    # Waiting until Thursday keeps his Monday and Tuesday games and still gets two of the pickup's.
    assert best.start == MON + timedelta(days=3) and best.drop_games == 2 and best.games_left == 2
    assert best.reasons[0].startswith("Thu") and "drop Hooper" in best.reasons[0] and best.expected_wins_change > 0
    assert plan.plan == [best]


def test_basketball_pickups_come_with_a_day_by_day_strip():
    league, sport, drop, fa = _bball()
    best = stream_plan(league, sport, "t0", n_sims=1000, today=MON).options[0]
    days = {d.day: d for d in best.days}
    assert len(days) == 7 and min(days) == MON
    # Each player's games that count match the move's numbers, and fall on his side of the move.
    assert sum(d.drop == "counts" for d in best.days) == best.drop_games
    assert sum(d.add == "counts" for d in best.days) == best.games_left
    assert all(d.day < best.start for d in best.days if d.drop == "counts")
    assert all(d.day >= best.start for d in best.days if d.add == "counts")
    # Games on the wrong side of the move aren't his team's.
    for d in best.days:
        if d.day < best.start:
            assert d.add in ("off", "away")
        else:
            assert d.drop in ("off", "away")


def test_pickups_play_from_the_next_day_when_the_league_says_so():
    league, sport, drop, fa = _bball()
    league.rules = LeagueRules(add_delay_days=1)
    plan = stream_plan(league, sport, "t0", n_sims=1000, today=MON + timedelta(days=2))  # Wednesday
    assert all(o.start >= MON + timedelta(days=3) for o in plan.options)
    assert plan.options[0].move_on == plan.options[0].start - timedelta(days=1)


def test_no_pickups_left_means_no_suggestions():
    league, sport, _, _ = _bball()
    league.rules = LeagueRules(adds_per_week=3, adds_this_week={"t0": 3})
    plan = stream_plan(league, sport, "t0", today=MON)
    assert not plan.options and "used all your pickups" in plan.note


def test_core_players_are_not_streaming_spots():
    league, sport, _, _ = _bball()
    me = league.team("t0")
    spots = replaceable_players(league, sport, me)
    best = max(me.roster, key=lambda p: sport.player_value(p, league))
    assert best not in spots and 2 <= len(spots) < len(me.roster)
    league.rules = LeagueRules(recent_adds={"t0": [(best.id, MON)]})  # picked up last week: a streamer
    assert best in replaceable_players(league, sport, me, today=MON + timedelta(days=5))


# --- Football ---

def _football(week=10):
    league, proj = fake_football_league(seed=4)
    league.current_week = week
    sport = FootballModule(proj)
    me = league.team("t0")
    k = next(p for p in me.roster if p.positions == ("K",))
    k.pro_team = "BYE11"
    proj.byes["BYE11"] = {11}
    fa_k = Player("nfl:fa_k", "Free Kicker", Sport.FOOTBALL, ("K",), "NFL05")
    proj.weekly_stats[fa_k.id] = {"FPTS": proj.weekly_stats[k.id]["FPTS"] * 0.95}
    proj.byes.pop("NFL05", None)
    league.free_agents = [fa_k]
    return league, sport, k, fa_k


def test_football_lookahead_covers_a_bye():
    league, sport, k, fa_k = _football()
    plan = stream_plan(league, sport, "t0", n_sims=1000)
    o = next(o for o in plan.options if o.add == fa_k)
    weeks = dict(o.weeks)
    assert list(weeks) == [10, 11, 12] and weeks[11] > 0.02 and abs(weeks[10]) < 0.02
    assert any("Week 11" in r and "empty K" in r for r in o.reasons)


def test_football_pickups_come_with_a_week_by_week_schedule():
    league, sport, k, fa_k = _football()
    o = next(o for o in stream_plan(league, sport, "t0", n_sims=1000).options if o.add == fa_k)
    by_week = {s.week: s for s in o.schedule}
    assert list(by_week) == [10, 11, 12] and all(s.counts for s in o.schedule)
    bye = by_week[11]  # your kicker's bye: the pickup fills the empty K spot
    assert bye.add.starts and bye.add.points and bye.win_change == dict(o.weeks)[11]
    assert sport.week_points(k, 11, league) is None
    for s in o.schedule:
        for p, pw in ((o.add, s.add), (o.drop, s.drop)):
            assert pw.points == sport.week_points(p, s.week, league)
            assert pw.usual == pytest.approx(sport.projections.weekly_stats[p.id]["FPTS"])
            assert pw.opponent == sport.projections.opponent(p.pro_team, s.week)


def test_football_games_already_over_dont_count():
    league, sport, k, fa_k = _football()
    teammate = next(p for p in league.team("t1").roster if p.positions == ("QB",))
    teammate.pro_team = fa_k.pro_team
    league.progress = WeekProgress(week=10, finished={teammate.id})
    assert sport.week_points(fa_k, 10, league) is None
    assert sport.week_points(fa_k, 11, league) is not None


def test_playoff_weeks_count_by_the_chance_of_playing_them():
    league, sport, k, fa_k = _football(week=15)  # first playoff round (14 regular weeks)
    league.playoff_seeds = {t.id: i + 1 for i, t in enumerate(league.teams[:6])}  # t0: 1 seed, a bye
    sport.projections.weekly_stats[fa_k.id]["FPTS"] *= 1.6  # a clearly better kicker
    plan = stream_plan(league, sport, "t0", n_sims=1000, objective="win")
    o = next(o for o in plan.options if o.add == fa_k)
    # The bye week doesn't count; the semifinal is certain; the final only if he wins the semifinal.
    assert [w for w, _ in o.weeks] == [16, 17]
    assert o.total < sum(c for _, c in o.weeks)
    assert any("Week 15 doesn't count" in r for r in o.reasons)
    assert any("Week 17 (playoffs," in r and "you play" in r for r in o.reasons)


def test_last_regular_week_looks_ahead_into_the_playoffs():
    from fantasygm.engine.streaming import week_stakes

    league, sport, k, fa_k = _football(week=14)  # the last regular-season week
    sport.projections.weekly_stats[fa_k.id]["FPTS"] *= 1.6
    meetings = week_stakes(league, sport, "t0", 500, 0).meetings
    assert sorted(meetings) == [15, 16]  # three weeks: 14 and the first two playoff weeks
    playing = {w: sum(m.values()) for w, m in meetings.items()}
    assert 0 <= playing[16] <= 1 and all(0 <= c <= 1 for c in playing.values())
    o = next(o for o in stream_plan(league, sport, "t0", n_sims=500).options if o.add == fa_k)
    assert o.weeks[0][0] == 14 and all(w in (14, 15, 16) for w, _ in o.weeks)


def test_a_team_out_of_the_playoffs_only_counts_the_regular_season():
    from fantasygm.engine.streaming import week_stakes

    league, sport, k, fa_k = _football(week=14)
    # t0 has lost every game and everyone else has won them: no way into a 6-team playoff.
    from fantasygm.models import Record

    for t in league.teams:
        league.records[t.id] = Record(0.0, 13.0) if t.id == "t0" else Record(13.0, 0.0)
    stakes = week_stakes(league, sport, "t0", 500, 0)
    assert all(sum(m.values()) == 0 for m in stakes.meetings.values())
    # No title to play for: pickups go by the chance to win this week instead.
    assert stakes.objective == "win" and stakes.fallback
    sport.projections.weekly_stats[fa_k.id]["FPTS"] *= 1.6
    plan = stream_plan(league, sport, "t0", n_sims=500)
    o = next(o for o in plan.options if o.add == fa_k)
    assert plan.objective == "win" and [w for w, _ in o.weeks] == [14]
    assert any("title odds are too low" in r for r in o.reasons)


def test_weeks_count_by_what_winning_them_is_worth_to_the_title():
    from fantasygm.engine.streaming import week_stakes
    from fantasygm.models import Record

    league, sport, k, fa_k = _football(week=14)
    # t0 has clinched the 1 seed (and its bye) whatever happens in week 14.
    for i, t in enumerate(league.teams):
        league.records[t.id] = Record(13.0, 0.0) if t.id == "t0" else Record(6.0 + i % 3, 7.0 - i % 3)
    stakes = week_stakes(league, sport, "t0", 1000, 0)
    assert stakes.objective == "title"
    assert stakes.weight[14] == pytest.approx(0.0, abs=1e-9)  # decides nothing
    assert stakes.skipped == [15] and stakes.weight[16] > 0.2  # the bye, then a semifinal
    sport.projections.weekly_stats[fa_k.id]["FPTS"] *= 1.6
    plan = stream_plan(league, sport, "t0", n_sims=1000)
    o = next(o for o in plan.options if o.add == fa_k)
    assert plan.objective == "title" and plan.stakes == stakes.weight
    # The total is each week's change in the chance to win times what that week is worth.
    assert o.total == pytest.approx(sum(c * stakes.weight[w] for w, c in o.weeks))
    assert any("A win that week is worth" in r for r in o.reasons)


def test_forcing_a_week_moves_title_odds_the_right_way():
    from fantasygm.engine.simulator import SampleCache, simulate_season

    league, sport, k, fa_k = _football(week=12)
    cache = SampleCache()
    odds = {w: [simulate_season(league, sport, 1000, 0, cache, track="t0", force=(w, won)).teams["t0"].title_odds
                for won in (True, False)] for w in (12, 15)}
    assert odds[12][0] > odds[12][1] and odds[15][0] > odds[15][1] == 0.0  # a playoff loss ends it
    with pytest.raises(ValueError):
        simulate_season(league, sport, 100, 0, force=(12, True))  # needs a tracked team


def test_leverage_is_highest_for_the_deciding_category():
    rng = np.random.default_rng(0)
    sport = SimpleNamespace(matchup_stats=lambda league: [(k, lambda s, k=k: s[k], True) for k in "ABC"])
    league = SimpleNamespace(scoring=SimpleNamespace(scoring_type=ScoringType.H2H_MOST_CATEGORIES))
    n = 20_000
    mine = {"A": rng.normal(0, 1, n), "B": rng.normal(10, 1, n), "C": rng.normal(-10, 1, n)}
    theirs = {k: np.zeros(n) for k in "ABC"}
    lev = category_leverage(sport, league, mine, theirs)
    assert lev["A"] > 0.05 and abs(lev["B"]) < 0.01 and abs(lev["C"]) < 0.01


# --- Adapters ---

def test_yahoo_rules():
    settings = {"max_weekly_adds": "4", "max_adds": "", "weekly_deadline": ""}
    teams = {"k.t.1": {"roster_adds": {"coverage_type": "week", "coverage_value": "8", "value": "3"},
                       "number_of_moves": "21"}}
    raw = {"fantasy_content": {"league": [{}, {"transactions": {"0": {"transaction": [
        {"transaction_key": "x", "type": "add/drop", "status": "successful", "timestamp": "1765000000"},
        {"players": {"0": {"player": [[{"player_key": "466.p.6014"}, {"player_id": "6014"}],
                                       {"transaction_data": [{"type": "add", "destination_team_key": "k.t.1"}]}]},
                     "1": {"player": [[{"player_id": "7000"}],
                                       {"transaction_data": {"type": "drop", "source_team_key": "k.t.1"}}]}}},
    ]}}}]}}
    rules = yahoo_rules(settings, teams, 8, Sport.BASKETBALL, raw)
    assert rules.adds_per_week == 4 and rules.adds_per_season is None and rules.add_delay_days == 1
    assert rules.adds_this_week == {"k.t.1": 3} and rules.adds_this_season == {"k.t.1": 21}
    assert [pid for pid, _ in rules.recent_adds["k.t.1"]] == ["yahoo:6014"]
    assert yahoo_rules({"weekly_deadline": "intraday"}, {}, 8, Sport.BASKETBALL).add_delay_days == 0


def test_espn_rules():
    raw = {"settings": {"acquisitionSettings": {"matchupAcquisitionLimit": 7, "acquisitionLimit": -1}},
           "teams": [{"id": 3, "transactionCounter": {"acquisitions": 12, "matchupAcquisitionTotals": {"14": 2}}}]}
    act = SimpleNamespace(date=1765000000000, actions=[(SimpleNamespace(team_id=3), "FA ADDED",
                                                        SimpleNamespace(playerId=99))])
    rules = espn_rules(raw, 14, [act])
    assert rules.adds_per_week == 7 and rules.adds_per_season is None and rules.add_delay_days == 0
    assert rules.adds_left("3") == 5 and rules.recent_adds["3"][0][0] == "espn:99"
    # espn-api 1.0 actions carry a fourth item (FAAB bid in football, position in basketball).
    act4 = SimpleNamespace(date=1765000000000, actions=[(SimpleNamespace(team_id=3), "WAIVER ADDED",
                                                         SimpleNamespace(playerId=7), 12)])
    assert [pid for pid, _ in espn_rules(raw, 14, [act4]).recent_adds["3"]] == ["espn:7"]


def test_sleeper_transactions():
    rules = parse_transactions([
        {"type": "free_agent", "status": "complete", "status_updated": 1765000000000, "adds": {"4046": 2}},
        {"type": "waiver", "status": "failed", "adds": {"1": 2}},
        {"type": "trade", "status": "complete", "adds": {"2": 3}},
    ])
    assert [pid for pid, _ in rules.recent_adds["2"]] == ["sleeper:4046"] and "3" not in rules.recent_adds


@pytest.mark.parametrize("delay", [0, 1])
def test_describe_mentions_next_day_rule(delay):
    assert ("next day" in LeagueRules(add_delay_days=delay).describe("x")) == bool(delay)


# --- The streaming backtest ---

def _nfl_records(noise: float):
    from fantasygm.data.streamcalib import NFL_FREE_AGENTS, NFL_ROSTER
    rng = np.random.default_rng(1)
    teams = [f"T{i:02d}" for i in range(32)]
    records, opponents = [], {}
    players = []
    for pos, count in NFL_ROSTER.items():
        for j in range((count * 10 + NFL_FREE_AGENTS[pos]) + 4):
            players.append((f"{pos}{j}", pos, teams[j % 32] if pos != "DST" else teams[j % 32],
                            rng.uniform(3, 20), int(rng.integers(5, 12))))
    for week in range(1, 9):
        for a, b in zip(teams[::2], teams[1::2]):
            opponents[(2030, week, a)], opponents[(2030, week, b)] = b, a
        for pid, pos, team, mean, bye in players:
            if week == bye:
                continue
            proj = mean * rng.uniform(0.8, 1.2)
            records.append((2030, week, team, pid, pos, max(proj + noise * rng.normal(0, 5), 0.0), proj))
    return records, opponents


def test_streaming_backtest_football_runs_and_helps_when_projections_are_right():
    from fantasygm.data.streamcalib import backtest_nfl
    records, opponents = _nfl_records(noise=0.0)
    r = backtest_nfl(records, opponents, [2030], n_sims=300, first_week=4)
    assert len(r.outcomes) == 5 * 10
    gains = [o.after["whole plan"] - o.base for o in r.outcomes]
    assert min(gains) >= 0.0 and any(o.moves["best move"] for o in r.outcomes)  # perfect projections can't hurt
    assert "rule of thumb" in r.summary()


def test_nba_week_projections_give_play_chances_by_game():
    from fantasygm.data.streamcalib import NbaWeek, NbaWeekProjections
    mon = date(2030, 1, 7)
    w = NbaWeek({"PTS": 20.0, "MIN": 30.0}, [(mon, {}, False), (mon + timedelta(days=1), {}, True)])
    proj = NbaWeekProjections({7: w})
    p = Player("nba:7", "x", Sport.BASKETBALL, ("PG",))
    assert proj.games_in_week(p, 1) == 2 and proj.game_days(p, 1) == {mon, mon + timedelta(days=1)}
    first, second = proj.game_line(p, mon), proj.game_line(p, mon + timedelta(days=1))
    assert first["PTS"] == 20.0 and first["P_PLAY"] > second["P_PLAY"]  # later and on a back-to-back
    assert proj.game_line(p, mon + timedelta(days=3)) is None


def test_players_in_ir_slots_are_never_dropped():
    from fantasygm.engine import execute_add_drop
    from fantasygm.engine.week import drop_candidates

    league, sport, k, fa_k = _football()
    me = league.team("t0")
    hurt = min(me.roster, key=lambda p: sport.player_value(p, league))  # otherwise the first drop
    hurt.injured_slot, hurt.out_until_week = True, 18
    assert hurt not in replaceable_players(league, sport, me)
    assert hurt not in drop_candidates(league, sport, me, 4)
    assert all(o.drop != hurt for o in stream_plan(league, sport, "t0", n_sims=500).options)
    with pytest.raises(ValueError, match="injured-reserve"):
        execute_add_drop(league, "t0", fa_k.id, hurt.id)


def test_kicker_pickup_replaces_your_kicker():
    league, sport, k, fa_k = _football(week=12)  # his bye (week 11) is behind him
    sport.projections.weekly_stats[fa_k.id]["FPTS"] *= 1.6
    o = next(o for o in stream_plan(league, sport, "t0", n_sims=500).options if o.add == fa_k)
    assert o.drop == k


def test_can_drop_swaps_kickers_and_defenses_like_for_like():
    from fantasygm.engine.week import can_drop
    from fantasygm.models import Team

    dst = Player("d1", "Bills D/ST", Sport.FOOTBALL, ("DST",))
    rb = Player("r1", "Bench RB", Sport.FOOTBALL, ("RB",))
    fa = Player("d2", "Browns D/ST", Sport.FOOTBALL, ("DST",))
    team = Team("t", "T", [dst, rb])
    assert can_drop(team, fa, dst, lambda p: True)
    assert not can_drop(team, fa, rb, lambda p: True)  # you'd carry two defenses
    assert can_drop(team, fa, rb, lambda p: p is not dst)  # yours has a bye: cover it
    assert can_drop(team, Player("w", "WR", Sport.FOOTBALL, ("WR",)), rb, lambda p: True)


def test_equal_drops_keep_the_more_valuable_player():
    from fantasygm.engine.streaming import StreamOption, _best_per_add

    add = Player("a", "Stream", Sport.FOOTBALL, ("DST",))
    bench_rb = Player("rb", "Bench RB", Sport.FOOTBALL, ("RB",))
    old_dst = Player("d", "Old D", Sport.FOOTBALL, ("DST",))
    value = {"rb": 9.3, "d": 6.2}
    opt = lambda drop, total: StreamOption(add, drop, None, total, 0.0, [], total=total)
    # Same gain this week (within TIE): the less valuable player goes.
    assert _best_per_add([opt(bench_rb, 0.0135), opt(old_dst, 0.0120)], lambda p: value[p.id])[0].drop == old_dst
    # A clearly better move still wins.
    assert _best_per_add([opt(bench_rb, 0.05), opt(old_dst, 0.01)], lambda p: value[p.id])[0].drop == bench_rb


def test_week_win_change_is_the_moves_alone():
    league, proj = fake_football_league(seed=4)
    sport = FootballModule(proj)
    me = league.teams[0]
    bench = min(me.roster, key=lambda p: sport.player_value(p, league))
    best = max(league.teams[1].roster, key=lambda p: sport.player_value(p, league))  # any player will do
    # The same draws on both sides: swapping a player for himself changes nothing.
    assert week_win_change(league, sport, me.id, bench, bench, n_sims=400) == 0.0
    assert -1 <= week_win_change(league, sport, me.id, best, bench, n_sims=400) <= 1
    # No matchup this week, no number.
    past = replace(league, current_week=max(m.week for m in league.schedule) + 1)
    assert week_win_change(past, sport, me.id, best, bench, n_sims=400) is None


def test_trade_week_change():
    league, proj = fake_football_league(seed=4)
    sport = FootballModule(proj)
    me = league.teams[0]
    assert trade_week_change(league, league, sport, me.id, n_sims=400) == 0.0  # no trade, no change
    # A trade with this week's opponent changes their side too: losing their best player helps me.
    opp = league.team(league.opponent(me.id, league.current_week))
    star = max(opp.roster, key=lambda p: sport.week_points(p, league.current_week, league) or 0)
    weaker = replace(opp, roster=[p for p in opp.roster if p.id != star.id])
    after = replace(league, teams=[weaker if t.id == opp.id else t for t in league.teams])
    assert trade_week_change(league, after, sport, me.id, n_sims=400) > 0
    past = replace(league, current_week=max(m.week for m in league.schedule) + 1)
    assert trade_week_change(past, past, sport, me.id) is None


def test_basketball_streams_count_the_weeks_after_this_one():
    # A free agent who plays every day this week but is worse per game than the player he'd replace:
    # more games now, a weaker roster for every week after. (The fake league, not the NBA demo: CI
    # can't reach NBA.com, and the demo's real players change from day to day.)
    league, sport, drop, _ = _bball()
    proj = sport.projections
    busy = Player("nba:busy", "Busy Bench", Sport.BASKETBALL, ("SF",), "BUSY")
    proj.days[("BUSY", 1)] = {MON + timedelta(days=i) for i in range(7)}
    for w in range(2, league.regular_season_weeks + 1):  # after this week, both play a normal schedule
        proj.days[("BUSY", w)] = proj.days[("EARLY", w)] = proj.days[("NBA00", w)]
    proj.per_game_stats[busy.id] = {k: v * 0.7 for k, v in proj.per_game_stats[drop.id].items()}
    league.free_agents = [busy]
    me = league.team("t0")
    options = streaming._basketball_options(league, sport, me, replaceable_players(league, sport, me), 500, 0, MON)
    swap = next(o for o in options if o.add == busy and o.drop == drop)
    assert swap.expected_wins_change > 0 > swap.later  # helps this week, costs the weeks after
    for o in options:
        assert o.total == pytest.approx(o.expected_wins_change + o.later)
    # A stream that helps this week but costs more later isn't offered.
    plan = stream_plan(league, sport, "t0", n_sims=500, today=MON)
    assert all(o.total > 0 for o in plan.options)
    assert not any(o.add == busy and o.drop == drop for o in plan.options)


def test_espn_daily_pickup_limit():
    from datetime import date

    raw = {"settings": {"acquisitionSettings": {"matchupAcquisitionLimit": 1, "matchupLimitPerScoringPeriod": True,
                                                "acquisitionLimit": -1}},
           "teams": [{"id": 2, "transactionCounter": {"matchupAcquisitionTotals": {"10": 3}, "acquisitions": 12}}]}
    rules = espn_rules(raw, 10, week_end=date(2026, 12, 27))
    assert rules.adds_per_day == 1 and rules.adds_per_week is None and rules.adds_per_season is None
    assert rules.adds_left("2", today=date(2026, 12, 21)) == 7  # Monday: one a day through Sunday
    rules.recent_adds["2"] = [("espn:1", date(2026, 12, 25))]
    assert rules.adds_left("2", today=date(2026, 12, 25)) == 2  # today's is used; Saturday and Sunday left
    assert rules.adds_left("2", today=date(2026, 12, 27)) == 1
    assert "1 pickup a day" in rules.describe("2")
    weekly = espn_rules({"settings": {"acquisitionSettings": {"matchupAcquisitionLimit": 2}}}, 10)
    assert weekly.adds_per_week == 2 and weekly.adds_per_day is None


def test_a_football_pickup_that_helps_this_week_says_so_first(monkeypatch):
    from types import SimpleNamespace

    from fantasygm.engine import streaming

    monkeypatch.setattr(streaming, "_lineup_effect", lambda o, w, *a: f"fills an empty K spot (week {w})")
    league = SimpleNamespace(current_week=16, regular_season_weeks=14)
    stakes = SimpleNamespace(weight={16: 0.138, 17: 0.286})  # the final is worth more than the semifinal
    both = SimpleNamespace(weeks=((16, 0.0955), (17, 0.0733)))
    assert streaming._football_headline(both, league, None, None, None, stakes) == (
        "This week and week 17 (playoffs): fills an empty K spot (week 16); +10 pts chance to win this week.")
    later = SimpleNamespace(weeks=((16, 0.002), (17, 0.0733)))  # barely helps now: the later week leads
    assert streaming._football_headline(later, league, None, None, None, stakes) == (
        "Week 17 (playoffs): fills an empty K spot (week 17).")
