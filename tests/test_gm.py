"""Your GM: the weekly game plan, alerts, and where they're kept (demo leagues, so no network)."""

import copy
import secrets
import time
from dataclasses import replace

import pytest
from fastapi.testclient import TestClient

from fantasygm.config import Settings
from fantasygm.demo import demo_football
from fantasygm.engine import start_sit
from fantasygm.models import Platform, Sport
from fantasygm.web import gm
from fantasygm.web.accounts import Accounts
from fantasygm.web.app import create_app
from fantasygm.web.connections import Connection
from fantasygm.web.store import LoadedLeague, Source, Store, player_updates
from fantasygm.web.vault import Vault

NO_CREDENTIALS = Settings(None, None, None, None)


@pytest.fixture(scope="module")
def football():
    return demo_football()


def loaded(league, sport, owner=1) -> LoadedLeague:
    return LoadedLeague(Source("fb", "Football", Sport.FOOTBALL, Platform.FAKE, owner is None, None, owner=owner),
                        league, sport)


def test_the_plan_has_the_matchup_the_moves_and_a_note_from_the_numbers(football):
    league, sport = football
    asked = []

    def writer(system, prompt):
        asked.append(prompt)
        return "Make the trade first.", "groq"

    plan = gm.make_plan(loaded(league, sport), "t0", writer)
    assert plan["week"] == league.current_week and plan["team_id"] == "t0"
    assert plan["matchup"]["opponent_id"] and 0 < plan["matchup"]["win"] < 1
    kinds = [s["kind"] for s in plan["steps"]]
    assert {"pickup", "trade"} <= set(kinds)
    pickup = next(s for s in plan["steps"] if s["kind"] == "pickup")
    assert pickup["bid"] is not None and f"bid ${pickup['bid']}" in pickup["detail"]  # a budget league
    trade = next(s for s in plan["steps"] if s["kind"] == "trade")
    assert trade["partner"] and trade["give"] and trade["get"] and trade["unit"] == "title"
    # The bigger of the pickup and the trade (both in title odds) comes first.
    moves = [s for s in plan["steps"] if s["kind"] in ("pickup", "trade")]
    assert moves[0]["value"] >= moves[1]["value"]
    assert plan["take"] == "Make the trade first." and plan["written_by"] == "groq"
    # The writer gets the plan's facts, numbers already worded.
    assert '"chance_to_win"' in asked[0] and trade["title"] in asked[0]


def test_without_the_ai_the_note_comes_from_a_template(football):
    league, sport = football

    def broken(system, prompt):
        raise RuntimeError("The free tier is used up.")

    plan = gm.make_plan(loaded(league, sport), "t0", broken)
    assert plan["written_by"] is None
    assert plan["take"].startswith("You're") and "The move that matters most" in plan["take"]


def test_template_wording():
    long_shot = {"matchup": {"win": 0.003, "opponent": "Pick and Pop"}, "bye": None, "steps": []}
    assert gm.template_take(long_shot) == ("You're a long shot against Pick and Pop this week (under 1% to win). "
                                           "Your team is set: no lineup change, pickup or trade helps right now.")
    bye = {"matchup": None, "bye": "You have a bye this week (a top seed).",
           "steps": [{"kind": "pickup", "title": "Add A, drop B", "value": 0.02, "unit": "title"}]}
    assert gm.template_take(bye) == ("You have a bye this week (a top seed). The move that matters most: "
                                     "add A, drop B (+2.0 points of title odds).")


def _ruled_out(league, team_id, player_id):
    new = copy.deepcopy(league)
    t = new.team(team_id)
    t.roster = [replace(p, injury_status="OUT", out_until_week=league.current_week + 1) if p.id == player_id else p
                for p in t.roster]
    return new


def test_an_alert_says_what_a_starter_being_ruled_out_means(football):
    league, sport = football
    best = start_sit(league, sport, "t0")
    starter = best.lineup[0].player
    new = _ruled_out(league, "t0", starter.id)
    updates = player_updates(league, new)
    alerts = gm.make_alerts(loaded(league, sport), loaded(new, sport), "t0", updates)
    assert len(alerts) == 1
    a = alerts[0]
    assert a["level"] == "act" and a["title"] == f"{starter.name}: Healthy → Out"
    assert a["text"].startswith("Start ") or "pick someone up" in a["text"]
    assert a["dedupe"] == f"{league.current_week}:{starter.id}:status:Out"
    assert a["win"] is not None


def test_news_on_a_bench_player_changes_nothing(football):
    league, sport = football
    best = start_sit(league, sport, "t0")
    bench = best.bench[0].player
    new = _ruled_out(league, "t0", bench.id)
    alerts = gm.make_alerts(loaded(league, sport), loaded(new, sport), "t0", player_updates(league, new))
    assert [a["level"] for a in alerts] == ["info"] and "nothing changes" in alerts[0]["text"]
    # Another team's news isn't this team's alert.
    assert gm.make_alerts(loaded(league, sport), loaded(new, sport), "t1", player_updates(league, new)) == []


def test_notes_are_kept_per_league_and_team():
    accounts = Accounts(Vault(secrets.token_bytes(32)), ":memory:")
    me = accounts.create_user("me@example.com", "correct horse")
    other = accounts.create_user("you@example.com", "correct horse")
    accounts.save_league(me.id, Connection(Platform.SLEEPER, Sport.FOOTBALL, "123", "My league"))
    key = accounts.leagues(me.id)[0].key

    assert accounts.add_note(me.id, key, "t0", "alert", 15, "15:p1:status:Out", {"title": "A"})
    assert not accounts.add_note(me.id, key, "t0", "alert", 15, "15:p1:status:Out", {"title": "again"})  # sent once
    accounts.add_note(me.id, key, "t0", "plan", 15, "week 15", {"take": "first"})
    accounts.add_note(me.id, key, "t0", "plan", 15, "week 15", {"take": "made again"}, replace=True)
    plans = accounts.notes(me.id, key, "t0", "plan")
    assert [p["take"] for p in plans] == ["made again"] and plans[0]["week"] == 15
    alerts = accounts.notes(me.id, key, "t0", "alert")
    assert [(a["title"], a["seen"]) for a in alerts] == [("A", False)]
    assert accounts.notes(other.id, key, "t0", "alert") == [] and accounts.notes(me.id, key, "t1", "alert") == []

    accounts.mark_seen(me.id, key, "t0", "alert")
    assert accounts.notes(me.id, key, "t0", "alert")[0]["seen"]
    for i in range(70):
        accounts.add_note(me.id, key, "t0", "alert", 15, f"n{i}", {"title": str(i)})
    assert len(accounts.notes(me.id, key, "t0", "alert", limit=500)) == 60
    accounts.remove_league(me.id, key)
    assert accounts.notes(me.id, key, "t0", "plan") == []


def test_a_reload_tells_the_gm_what_changed(football):
    league, sport = football
    versions = iter([league, _ruled_out(league, "t0", league.team("t0").roster[0].id)])
    source = Source("fb", "Football", Sport.FOOTBALL, Platform.FAKE, False, lambda refresh: (next(versions), sport),
                    owner=1)
    store = Store([source], NO_CREDENTIALS)
    seen = []
    store.on_reload = lambda src, old, new, updates: seen.append((src.key, [u.after for u in updates]))
    store.get("fb", user_id=1)
    assert seen == []  # the first load has nothing to compare with
    store.get("fb", refresh=True, user_id=1)
    assert seen == [("fb", ["Out"])]


def wait_for_plan(c, team="t0"):
    for _ in range(600):
        r = c.get(f"/api/leagues/demo-football/gm?team={team}").json()
        if not r["making"] and (r["plan"] or r["failed"]):
            return r
        assert r["making"]["stage"]  # the plan (the last one, while it's made again) shows meanwhile
        time.sleep(0.1)
    raise AssertionError("no plan")


def test_the_page_gets_this_weeks_plan_and_can_ask_for_it_again(monkeypatch):
    monkeypatch.setenv("FANTASYGM_PLANS_PER_DAY", "1")
    sources = [Source("demo-football", "Demo football", Sport.FOOTBALL, Platform.FAKE, True, lambda refresh: demo_football())]
    c = TestClient(create_app(Store(sources, NO_CREDENTIALS)))
    first = wait_for_plan(c)
    assert first["plan"]["team_id"] == "t0" and first["plan"]["written_by"] is None  # tests use the template
    assert first["alerts"] == [] and first["history"] == [] and first["plans_left"] is None
    again = wait_for_plan(c)
    assert again["plan"]["made_at"] == first["plan"]["made_at"]  # made once a week, not on every visit

    signed_out = c.post("/api/leagues/demo-football/gm/plan", json={"me": "t0"})
    assert signed_out.status_code == 401 and signed_out.json()["account"]
    c.post("/api/account/signup", json={"email": "me@example.com", "password": "correct horse"})
    assert c.get("/api/leagues/demo-football/gm?team=t0").json()["plans_left"] == 1
    remade = c.post("/api/leagues/demo-football/gm/plan", json={"me": "t0"}).json()
    assert remade["making"] and remade["plans_left"] == 0
    assert wait_for_plan(c)["plan"]["made_at"] > first["plan"]["made_at"]
    over = c.post("/api/leagues/demo-football/gm/plan", json={"me": "t0"})
    assert over.status_code == 429 and "1 time today" in over.json()["detail"]
    assert c.post("/api/leagues/demo-football/gm/seen", json={"me": "t0"}).json() == {"ok": True}
    assert c.get("/api/leagues/demo-football/gm?team=nope").status_code == 404


# --- Scouting the opponent ---

def test_scouting_reports_the_opponent_and_the_pickups_to_keep_from_them(football):
    from fantasygm.engine import matchup_outlook
    from fantasygm.engine.scout import scout

    league, sport = football
    sc = scout(league, sport, "t0")
    m = matchup_outlook(league, sport, "t0")
    assert sc.opponent_id == m.opponent_id and sc.win == m.win  # same draws as the matchup's odds
    assert sc.unit == "win" and sc.points is not None and len(sc.stars) == 3
    assert all(b.if_they_add < b.now for b in sc.blocks)  # each would help them
    assert [b.worth for b in sc.blocks] == sorted((b.worth for b in sc.blocks), reverse=True)
    for b in sc.blocks:
        assert b.my_options and b.my_drop == b.my_options[0][0] and b.if_i_add == b.my_options[0][1]

    # Their best player ruled out: he's on the hurt list, and the game gets easier.
    star = sc.stars[0][0]
    worse = scout(_ruled_out(league, sc.opponent_id, star.id), sport, "t0")
    assert star.id in {p.id for p in worse.hurt} and worse.win > sc.win
    assert scout(league, sport, "t0", n_sims=500).opponent_id == sc.opponent_id


def test_the_plan_carries_the_scouting_and_a_block_that_fits_beside_the_pickup(football):
    league, sport = football
    asked = []
    plan = gm.make_plan(loaded(league, sport), "t0", lambda system, prompt: (asked.append(prompt), ("Note.", "groq"))[1])
    sc = plan["scout"]
    assert sc["opponent_id"] == plan["matchup"]["opponent_id"] and sc["win"] == plan["matchup"]["win"]
    assert '"scouting"' in asked[0] and sc["opponent"] in asked[0]
    block = next((s for s in plan["steps"] if s["kind"] == "block"), None)
    if block is not None:
        pickup = next(s for s in plan["steps"] if s["kind"] == "pickup")
        assert block["players"][1]["id"] != pickup["players"][1]["id"]  # not the pickup's drop
        assert plan["steps"].index(block) == plan["steps"].index(pickup) + 1
        assert block["title"].startswith(f"Grab {block['players'][0]['name']} before {sc['opponent']}")


def _scout_with(league, blocks, unit="win"):
    from fantasygm.engine.scout import Scout

    return Scout(league.current_week, "t0", "t9", "regular", unit, 0.6, 0.6, (90.0, 88.0), blocks=blocks)


def test_a_block_takes_another_drop_than_the_pickup_or_none_that_costs_me(football):
    from fantasygm.engine.scout import Block

    league, _ = football
    fa = league.free_agents[0]
    mine = league.team("t0").roster
    a, b, c = mine[-1], mine[-2], mine[-3]
    pickup = {"players": [{"id": "x", "name": "Pickup Guy"}, {"id": a.id, "name": a.name}], "detail": "Do it."}

    # The best drop is the pickup's: the next best is used instead.
    blk = Block(fa, c, a, 0.6, 0.55, 0.61, ((a, 0.61, 0.0), (b, 0.60, 0.0)))
    s = gm._block_step(_scout_with(league, [blk]), league, pickup)
    assert s["kind"] == "block" and s["players"][1]["id"] == b.id and not s["instead"]
    assert "60% to 55%" in s["detail"] and f"drop {b.name}" in s["detail"]
    # Nor a drop a later pickup on the list uses.
    listed = {**pickup, "plan_drops": [a.id, b.id]}
    assert gm._block_step(_scout_with(league, [blk]), league, listed)["instead"]
    # A drop the lineup starts is kept, too.
    assert gm._block_step(_scout_with(league, [blk]), league, pickup, {b.id}) ["instead"]
    # Only the pickup's drop works: offered in place of the pickup.
    only = Block(fa, c, a, 0.6, 0.55, 0.61, ((a, 0.61, 0.0), (b, 0.40, 0.0)))
    s = gm._block_step(_scout_with(league, [only]), league, pickup)
    assert s["instead"] and s["title"].startswith(f"Or add {fa.name} instead of Pickup Guy")
    # Free this week, but the drop costs me after it (he's back next week): no block.
    later = Block(fa, c, b, 0.6, 0.55, 0.65, ((b, 0.65, -0.3),))
    assert gm._block_step(_scout_with(league, [later]), league, None) is None
    # Grabbing him would cost me more than it keeps from them: no block.
    costly = Block(fa, c, b, 0.6, 0.59, 0.50, ((b, 0.50, 0.0),))
    assert gm._block_step(_scout_with(league, [costly]), league, None) is None
    # He's already the pickup: the pickup says so.
    same = {"players": [{"id": fa.id, "name": fa.name}, {"id": a.id, "name": a.name}], "detail": "Do it."}
    assert gm._block_step(_scout_with(league, [blk]), league, same) is None
    assert "keeps him from" in same["detail"]


def test_alerts_say_what_the_opponents_moves_mean(football):
    from fantasygm.engine.scout import scout

    league, sport = football
    sc = scout(league, sport, "t0")
    opp = sc.opponent_id
    # They pick up the free agent who'd help them most.
    if sc.blocks:
        b = sc.blocks[0]
        new = copy.deepcopy(league)
        t = new.team(opp)
        t.roster = [p for p in t.roster if p.id != b.their_drop.id] + [b.player]
        new.free_agents = [p for p in new.free_agents if p.id != b.player.id] + [b.their_drop]
        alerts = gm.make_rival_alerts(loaded(league, sport), loaded(new, sport), "t0", player_updates(league, new))
        assert len(alerts) == 1 and alerts[0]["title"].startswith(f"{league.team(opp).name} added {b.player.name}")
        assert "Your chance to win:" in alerts[0]["text"] and alerts[0]["kind"] == "rival"
    # Their best player is ruled out: good news, said as such.
    star = sc.stars[0][0]
    new = _ruled_out(league, opp, star.id)
    alerts = gm.make_rival_alerts(loaded(league, sport), loaded(new, sport), "t0", player_updates(league, new))
    assert len(alerts) == 1 and alerts[0]["title"] == f"{league.team(opp).name}'s {star.name}: Healthy → Out"
    assert alerts[0]["level"] == "info" and alerts[0]["dedupe"].endswith(f":rival:{star.id}:Out")
    # Not my opponent: no alert.
    other = next(t.id for t in league.teams if t.id not in ("t0", opp))
    star2 = max(league.team(other).roster, key=lambda p: sport.player_value(p, league))
    new = _ruled_out(league, other, star2.id)
    assert gm.make_rival_alerts(loaded(league, sport), loaded(new, sport), "t0", player_updates(league, new)) == []


def test_the_note_is_told_who_is_projected_ahead():
    assert gm._ahead(110.4, 109.9) == "you 110.4, them 109.9: you're projected 0.5 ahead"
    assert gm._ahead(100.0, 110.25).endswith("they're projected 10.2 ahead")
    assert gm._ahead(90.0, 90.01).endswith("dead even")
