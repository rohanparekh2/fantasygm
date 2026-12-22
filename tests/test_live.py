"""Game day: the NFL scoreboard, live scores from the platforms, and the live chance to win."""

from datetime import datetime, timedelta, timezone

import pytest

from fantasygm.adapters.espn import espn_live_week
from fantasygm.adapters.sleeper import sleeper_live_week
from fantasygm.data.nflgames import NflGame, game_window, parse_scoreboard, share_left
from fantasygm.demo import demo_football, demo_live
from fantasygm.engine.live import live_matchup
from fantasygm.models import LiveWeek

NOW = datetime(2026, 12, 27, 20, 0, tzinfo=timezone.utc)


def event(home, away, state, period=0, clock=0.0, name="", scores=(None, None), date="2026-12-27T18:00Z"):
    return {"date": date, "competitions": [{
        "status": {"period": period, "clock": clock, "type": {"state": state, "name": name, "shortDetail": "detail"}},
        "competitors": [{"homeAway": "home", "team": {"abbreviation": home}, "score": scores[0]},
                        {"homeAway": "away", "team": {"abbreviation": away}, "score": scores[1]}]}]}


def test_share_of_the_game_left():
    assert share_left("pre", 0, 0) == 1 and share_left("post", 4, 0) == 0
    assert share_left("in", 1, 900) == 1
    assert share_left("in", 3, 450) == pytest.approx(0.375)
    assert share_left("in", 2, 0, "STATUS_HALFTIME") == 0.5
    assert 0 < share_left("in", 5, 300) < 0.05  # overtime


def test_scoreboard_keys_both_teams_by_nflverse_code():
    games = parse_scoreboard({"events": [
        event("KC", "WSH", "in", 3, 450, scores=("17", "10")),
        event("LAR", "SF", "post", 5, 0, scores=("27", "24")),
        event("BUF", "MIA", "pre", date="2026-12-27T21:25Z"),
    ]})
    kc, was = games["KC"], games["WAS"]
    assert kc.opponent == "WAS" and was.opponent == "KC" and kc.home and not was.home
    assert kc.left == pytest.approx(0.375) and (kc.score, was.score) == (17, 10)
    assert games["LA"].state == "post" and games["LA"].detail == "Final/OT"
    assert games["BUF"].score is None and games["BUF"].line == "BUF vs MIA"
    assert game_window(games, NOW)
    assert not game_window({k: v for k, v in games.items() if v.state != "in"}, NOW, before=60)


def test_espn_live_week_reads_lineups_points_and_status():
    entry = lambda pid, slot, pts, status=None: {"playerId": pid, "lineupSlotId": slot, "playerPoolEntry": {
        "appliedStatTotal": 99.0, "player": {"injuryStatus": status, "stats": [
            {"scoringPeriodId": 16, "statSourceId": 0, "appliedTotal": pts},
            {"scoringPeriodId": 16, "statSourceId": 1, "appliedTotal": 12.0}]}}}
    data = {"schedule": [
        {"home": {"teamId": 3, "rosterForCurrentScoringPeriod": {"entries": [
            entry(1, 0, 18.5), entry(2, 23, 4.0), entry(3, 20, 0.0, "OUT")]}},
         "away": {"teamId": 5, "rosterForCurrentScoringPeriod": {"entries": [entry(4, 16, 7.0)]}}},
        {"home": {"teamId": 1, "totalPoints": 100}},  # an earlier week: no roster
    ]}
    live = espn_live_week(data, 16)
    assert live.lineups == {"3": {"espn:1": "QB", "espn:2": "FLEX", "espn:3": "BN"}, "5": {"espn:4": "DST"}}
    assert live.points["espn:1"] == 18.5 and live.status == {"espn:3": "OUT"}


def test_sleeper_live_week():
    entries = [{"roster_id": 2, "starters": ["11", "0", "13"], "players": ["11", "13", "14", "15"], "reserve": ["15"],
                "players_points": {"11": 20.5, "14": 3.0}}]
    live = sleeper_live_week(entries, ["QB", "RB", "FLEX", "BN", "BN"], 16)
    assert live.lineups["2"] == {"sleeper:11": "QB", "sleeper:13": "FLEX", "sleeper:14": "BN", "sleeper:15": "IR"}
    assert live.points == {"sleeper:11": 20.5, "sleeper:14": 3.0}


@pytest.fixture(scope="module")
def demo():
    league, sport = demo_football()
    live, games = demo_live(league, sport, NOW)
    return league, sport, live, games


def test_live_matchup_counts_points_so_far_and_whats_left(demo):
    league, sport, live, games = demo
    m = live_matchup(league, sport, "t0", games, live, n_sims=2000)
    assert m.status == "live" and m.on_now and 0 < m.win < 1 and m.lineups_as_set
    assert m.mine.points == pytest.approx(sum(s.points for s in m.mine.starters), abs=0.01)
    for s in m.mine.starters + m.theirs.starters:
        if s.state in ("post", "bye", "out"):
            assert s.projection == 0
        if s.state == "in":
            full = sport.week_points(s.player, league.current_week, league)
            g = games[s.player.pro_team if s.player.pro_team != "LAR" else "LA"]
            assert s.projection == pytest.approx(full * g.left)
    assert m.mine.low <= m.mine.projected <= m.mine.high
    for _, s in m.swing:  # the rest of his game matters, one way or the other
        assert s.state in ("pre", "in") and abs(s.good - s.bad) >= 0.02


def test_same_numbers_on_every_look(demo):
    league, sport, live, games = demo
    a = live_matchup(league, sport, "t0", games, live, n_sims=2000)
    b = live_matchup(league, sport, "t0", games, live, n_sims=2000)
    assert a.win == b.win


def test_a_starter_ruled_out_before_kickoff_gets_a_fix(demo):
    league, sport, live, games = demo
    found = [(t.id, m) for t in league.teams if (m := live_matchup(league, sport, t.id, games, live, n_sims=2000)).fixes]
    assert found
    team, m = found[0]
    f = m.fixes[0]
    assert f.win_change > 0 and f.deadline is not None
    sit = next(s for s in m.mine.starters if f.sit and s.player.id == f.sit.id)
    start = next(s for s in m.mine.bench if s.player.id == f.start.id)
    assert not sit.locked and not start.locked  # neither game has kicked off
    assert "ruled out" in f.reason and sit.state == "out"


def test_a_finished_week_is_decided(demo):
    league, sport, live, games = demo
    over = {t: NflGame(g.team, g.opponent, g.home, g.kickoff, "post", 0.0, "Final", 1, 0) for t, g in games.items()}
    m = live_matchup(league, sport, "t0", over, live, n_sims=500)
    assert m.status == "final" and not m.fixes and not m.swing
    assert m.win == (1.0 if m.mine.points > m.theirs.points else 0.0 if m.mine.points < m.theirs.points else 0.5)


def test_locked_players_are_never_moved(demo):
    league, sport, live, games = demo
    for t in league.teams:
        m = live_matchup(league, sport, t.id, games, live, n_sims=1000)
        spots = {s.player.id: s for s in m.mine.starters + m.mine.bench}
        for f in m.fixes:
            assert not spots[f.start.id].locked and (f.sit is None or not spots[f.sit.id].locked)


def test_without_platform_lineups_the_best_lineup_is_assumed(demo):
    league, sport, _, games = demo
    m = live_matchup(league, sport, "t0", games, LiveWeek(league.current_week), n_sims=500)
    assert not m.lineups_as_set
    assert len(m.mine.starters) <= sum(n for s, n in league.scoring.lineup_slots.items() if s not in ("BN", "IR"))
    slots = {s.player.id: s.slot for s in m.mine.starters}
    mine = {p.id for p in league.team("t0").roster}
    assert all(slots.get(pid) == slot for pid, slot in league.progress.started.items() if pid in mine)


def test_a_bye_has_no_chance_to_win(demo):
    league, sport, live, games = demo
    week = league.current_week
    saved = league.schedule
    league.schedule = [x for x in saved if not (x.week == week and "t0" in (x.team_a, x.team_b))]
    try:
        m = live_matchup(league, sport, "t0", games, live, n_sims=500)
    finally:
        league.schedule = saved
    assert m.win is None and m.theirs is None and not m.fixes and m.mine.starters


# --- In the web app ---

import secrets
from dataclasses import replace

from fastapi.testclient import TestClient

from fantasygm.config import Settings
from fantasygm.demo import demo_basketball
from fantasygm.models import Platform, Sport
from fantasygm.web.accounts import Accounts
from fantasygm.web.app import create_app
from fantasygm.web.live import LiveDesk
from fantasygm.web.store import LoadedLeague, Source, Store
from fantasygm.web.vault import Vault


def test_the_live_page_on_the_demos():
    sources = [
        Source("demo-basketball", "Demo 9-cat", Sport.BASKETBALL, Platform.FAKE, True,
               lambda refresh: demo_basketball(real_players=False)),
        Source("demo-football", "Demo football", Sport.FOOTBALL, Platform.FAKE, True, lambda refresh: demo_football()),
    ]
    client = TestClient(create_app(Store(sources, Settings(None, None, None, None))))
    d = client.get("/api/leagues/demo-football/live?team=t0").json()
    assert d["supported"] and d["status"] == "live" and 0 <= d["win"] <= 1 and d["refresh_seconds"] == 60
    assert d["mine"]["name"] and d["theirs"]["name"] == d["opponent_name"]
    assert len(d["line"]) > 2 and d["line"][-1]["win"] == d["win"]  # the replayed afternoon ends at now
    assert d["slots"][:2] == ["QB", "RB"] and len(d["slots"]) == len(d["mine"]["starters"]) + 1  # an empty K
    for team in ("t2", "t4"):  # with a starter ruled out too
        x = client.get(f"/api/leagues/demo-football/live?team={team}").json()
        assert x["line"][-1]["win"] == x["win"]
    assert all(s["good"] is not None for s in d["swing"])
    assert client.get("/api/leagues/demo-basketball/live?team=t0").json() == {
        "supported": False, "reason": "Game day is for football leagues for now."}
    assert client.get("/api/leagues/demo-football/live?team=t99").status_code == 404


class FixedBoard:
    def __init__(self, games):
        self._games = games

    def games(self, season, week):
        return self._games


def owned(demo, fetch):
    league, sport, _, _ = demo
    accounts = Accounts(Vault(secrets.token_bytes(32)), ":memory:")
    user = accounts.create_user("me@example.com", "correct horse")
    source = Source("fb", "Football", Sport.FOOTBALL, Platform.ESPN, False, None, owner=user.id, live=fetch)
    store = Store([], Settings(None, None, None, None), accounts=accounts)
    ll = LoadedLeague(source, replace(league, platform=Platform.ESPN), sport)
    store.leagues[(user.id, "fb")] = ll
    return store, ll, user


def test_live_scores_are_cached_and_the_line_grows_only_on_changes(demo):
    league, sport, live, games = demo
    calls = []

    def fetch(season, week):
        calls.append(week)
        return replace(live, fetched_at=0)

    store, ll, user = owned(demo, fetch)
    desk = LiveDesk(store, FixedBoard(games), team_for=lambda _: "t0")
    desk.state(ll, "t0")
    desk.state(ll, "t0")
    assert len(calls) == 1  # read once, then kept for a minute
    line = store.accounts.live_points(user.id, "fb", "t0", league.current_week)
    assert len(line) == 1  # nothing changed between the two looks

    fresh = replace(live, points={**live.points}, fetched_at=10**10)
    some = next(s for s in desk.matchup(ll, "t0")[0].mine.starters if s.state == "in")
    fresh.points[some.player.id] += 6
    desk._live[(user.id, "fb", league.current_week)] = fresh
    out = desk.state(ll, "t0")
    assert len(out["line"]) == 2 and out["line"][-1]["mine"] == pytest.approx(out["mine"]["points"])


def test_a_failed_fetch_keeps_the_last_copy_and_says_so(demo):
    league, sport, live, games = demo
    answers = [replace(live, fetched_at=1.0)]

    def fetch(season, week):
        if answers:
            return answers.pop()
        raise RuntimeError("ESPN is down")

    store, ll, _ = owned(demo, fetch)
    desk = LiveDesk(store, FixedBoard(games))
    assert desk.state(ll, "t0")["error"] is None
    again = desk.state(ll, "t0")
    assert "ESPN is down" in again["error"] and again["mine"]["points"] > 0


def test_alerts_for_fixes_and_the_final_score(demo):
    league, sport, live, games = demo
    store, ll, user = owned(demo, lambda season, week: live)
    team = next(t.id for t in league.teams if live_matchup(league, sport, t.id, games, live, n_sims=1000).fixes)
    soon = {k: replace(g, kickoff=datetime.now(timezone.utc) + timedelta(hours=1)) if g.state == "pre" else g
            for k, g in games.items()}
    desk = LiveDesk(store, FixedBoard(soon), team_for=lambda _: team)
    m, _, _ = desk.matchup(ll, team)
    alerts = desk.alerts_for(ll, m)
    assert alerts and alerts[0]["kind"] == "lineup" and alerts[0]["level"] == "act" and alerts[0]["tab"] == "live"
    assert "Make the change on ESPN" in alerts[0]["text"] and "is ruled out." in alerts[0]["text"]

    over = {k: replace(g, state="post", left=0.0) for k, g in games.items()}
    m = live_matchup(league, sport, team, over, live, n_sims=500)
    final = desk.alerts_for(ll, m)
    assert [a["kind"] for a in final] == ["final"] and final[0]["title"].startswith("Final: you ")
