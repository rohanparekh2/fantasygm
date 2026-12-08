"""M7: pickup rules, streaming spots, timing, football lookahead and category leverage."""

from datetime import date, timedelta
from types import SimpleNamespace

import numpy as np
import pytest

from fantasygm.adapters.espn import parse_rules as espn_rules
from fantasygm.adapters.sleeper import parse_transactions
from fantasygm.adapters.yahoo import parse_rules as yahoo_rules
from fantasygm.engine import replaceable_players, stream_plan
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


def test_football_games_already_over_dont_count():
    league, sport, k, fa_k = _football()
    teammate = next(p for p in league.team("t1").roster if p.positions == ("QB",))
    teammate.pro_team = fa_k.pro_team
    league.progress = WeekProgress(week=10, finished={teammate.id})
    assert sport.week_points(fa_k, 10, league) is None
    assert sport.week_points(fa_k, 11, league) is not None


def test_playoff_weeks_count_by_the_chance_of_still_playing():
    league, sport, k, fa_k = _football(week=15)  # first playoff round (14 regular weeks)
    league.playoff_seeds = {t.id: i + 1 for i, t in enumerate(league.teams[:6])}
    sport.projections.weekly_stats[fa_k.id]["FPTS"] *= 1.6  # a clearly better kicker
    plan = stream_plan(league, sport, "t0", n_sims=1000)
    o = next(o for o in plan.options if o.add == fa_k)
    weeks = [w for w, _ in o.weeks]
    assert weeks == [w for w in league.playoff_weeks() if w >= 15]
    # Each later week's gain is discounted by the chance of getting there.
    assert o.total < sum(c for _, c in o.weeks)
    assert any("still alive" in r for r in o.reasons)


# --- Leverage ---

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
