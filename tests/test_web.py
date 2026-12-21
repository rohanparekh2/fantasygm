"""The web API, end to end on the demo leagues (synthetic players, so no network)."""

import time
from dataclasses import replace

import pytest
from fastapi.testclient import TestClient

from fantasygm.config import Settings
from fantasygm.demo import demo_basketball, demo_football
from fantasygm.models import Platform, Sport
from fantasygm.web.app import create_app
from fantasygm.web.store import Source, Store

NO_CREDENTIALS = Settings(None, None, None, None)


@pytest.fixture(scope="module")
def client():
    sources = [
        Source("demo-basketball", "Demo 9-cat", Sport.BASKETBALL, Platform.FAKE, True,
               lambda refresh: demo_basketball(real_players=False)),
        Source("demo-football", "Demo football", Sport.FOOTBALL, Platform.FAKE, True,
               lambda refresh: demo_football()),
    ]
    return TestClient(create_app(Store(sources, NO_CREDENTIALS)))


def test_league_outlook_and_team(client):
    assert [s["key"] for s in client.get("/api/sources").json()] == ["demo-basketball", "demo-football"]
    league = client.get("/api/leagues/demo-basketball").json()
    assert league["sport"] == "basketball" and len(league["teams"]) == 10 and league["my_team_id"] == "t0"
    assert league["categories"][0] == "FG%"

    out = client.get("/api/leagues/demo-basketball/outlook?sims=300").json()
    assert sum(t["title_odds"] for t in out["teams"]) == pytest.approx(1.0, abs=1e-3)

    team = client.get("/api/leagues/demo-basketball/teams/t0").json()
    values = [p["value"] for p in team["players"]]
    assert values == sorted(values, reverse=True)
    assert set(team["players"][0]["stats"]) >= {"PTS", "FG%", "G/wk"}
    assert team["profile"]["kind"] == "categories" and len(team["profile"]["categories"]) == 9

    # Signed out, a league that isn't a demo may be someone's own: the page asks them to sign in.
    nope = client.get("/api/leagues/nope")
    assert nope.status_code == 401 and nope.json()["account"] is True
    assert client.get("/api/leagues/demo-basketball/teams/t99").status_code == 404


def test_evaluate_trade(client):
    a = client.get("/api/leagues/demo-football/teams/t0").json()["players"]
    b = client.get("/api/leagues/demo-football/teams/t1").json()["players"]
    body = {"me": "t0", "partner": "t1", "give": [a[0]["id"]], "get": [b[0]["id"], b[1]["id"]], "sims": 300}
    res = client.post("/api/leagues/demo-football/evaluate", json=body).json()
    assert [p["id"] for p in res["give"]] == [a[0]["id"]]
    assert res["mine"]["profile_before"]["kind"] == "lineup"
    assert len(res["mine"]["dropped"]) == 1 and len(res["theirs"]["added"]) == 1  # 2-for-1 is balanced

    card = client.get(f"/api/cards/{res['card_id']}.svg")
    assert card.status_code == 200 and card.headers["content-type"].startswith("image/svg+xml")
    assert card.text.startswith("<svg") and res["partner_name"] in card.text
    assert client.get("/api/cards/nope.svg").status_code == 404

    bad = dict(body, get=[a[1]["id"]])  # a player who isn't on the partner's roster
    assert client.post("/api/leagues/demo-football/evaluate", json=bad).status_code == 400
    assert client.post("/api/leagues/demo-football/evaluate", json=dict(body, give=[], get=[])).status_code == 400


def test_search_job(client):
    job = client.post("/api/leagues/demo-football/search", json={"me": "t0", "sims": 300, "top": 3}).json()
    for _ in range(300):
        status = client.get(f"/api/jobs/{job['job_id']}").json()
        if status["status"] != "running":
            break
        time.sleep(0.1)
    assert status["status"] == "done", status["error"]
    suggestions = status["result"]["suggestions"]
    assert suggestions and all(s["score"] > 0 for s in suggestions)
    assert all(s["week_change"] is None or -1 <= s["week_change"] <= 1 for s in suggestions)
    assert all(s["theirs"]["expected_wins_change"] >= 0 for s in suggestions)


def test_a_league_screens_trades_once():
    from fantasygm.fake import fake_football_league
    from fantasygm.sports import FootballModule
    from fantasygm.web.store import LoadedLeague

    league, proj = fake_football_league(seed=7)
    ll = LoadedLeague(source=None, league=league, sport=FootballModule(proj))
    alone = ll.screen("t0", 1, "t1")  # no whole-league screen yet: just this partner
    assert alone and all("t1" in c.trade.team_ids for c in alone)
    full = ll.screen("t0", 1)
    assert ll.screen("t0", 1) is full and ll.screen("t0", 1, "t2") is full  # the search filters it


def test_search_can_protect_partner_title_odds(client):
    body = {"me": "t0", "sims": 300, "top": 5, "protect_partner_title": True}
    job = client.post("/api/leagues/demo-football/search", json=body).json()
    for _ in range(300):
        status = client.get(f"/api/jobs/{job['job_id']}").json()
        if status["status"] != "running":
            break
        time.sleep(0.1)
    assert status["status"] == "done", status["error"]
    assert all(s["theirs"]["title_odds_change"] >= 0 for s in status["result"]["suggestions"])


def test_yahoo_login_without_credentials():
    c = TestClient(create_app(Store([], NO_CREDENTIALS)))
    assert c.get("/api/auth/yahoo").status_code == 401  # a Yahoo login belongs to an account
    c.post("/api/account/signup", json={"email": "me@example.com", "password": "correct horse"})
    assert c.get("/api/auth/yahoo").json() == {"configured": False, "authorized": False, "url": None}
    assert c.post("/api/auth/yahoo", json={"code": "abc"}).status_code == 400


def wait(client, job_id):
    for _ in range(600):
        status = client.get(f"/api/jobs/{job_id}").json()
        if status["status"] != "running":
            return status
        time.sleep(0.1)
    raise AssertionError("job didn't finish")


def test_category_plan_job(client):
    job = client.post("/api/leagues/demo-basketball/category-plan", json={"me": "t0", "sims": 300}).json()
    status = wait(client, job["job_id"])
    assert status["status"] == "done", status["error"]
    plan = status["result"]
    assert len(plan["needs"]) == 9 and plan["keep"] and plan["opponents"]
    assert all(t["mine"]["title_odds_change"] + 0.25 * t["mine"]["playoff_odds_change"] > 0 for t in plan["trades"])
    assert client.post("/api/leagues/demo-football/category-plan", json={"me": "t0"}).status_code == 400


def test_this_week(client):
    league = client.get("/api/leagues/demo-football").json()
    assert league["progress"]["week"] == league["current_week"]
    m = client.get("/api/leagues/demo-football/matchup?team=t0").json()["matchup"]
    assert m["opponent_id"] != "t0" and 0 <= m["win"] <= 1
    assert m["stats"][0]["stat"] == "Points" and m["stats"][0]["mine_now"] is not None
    sides = client.get("/api/leagues/demo-football/matchup?team=t0").json()["sides"]
    assert [s["team_id"] for s in sides] == ["t0", m["opponent_id"]]
    assert len(sides[0]["starters"]) == len(sides[1]["starters"]) and sides[0]["so_far"] is not None

    b = client.get("/api/leagues/demo-basketball/matchup?team=t0").json()["matchup"]
    assert [s["stat"] for s in b["stats"]][:2] == ["FG%", "FT%"] and b["in_progress"]
    assert all(0 <= s["mine_now"] <= 1 for s in b["stats"][:2])  # percentages so far are real percentages

    streams = client.get("/api/leagues/demo-football/streams?team=t0").json()
    assert streams["options"] and all(s["score"] > 0 and s["reasons"] for s in streams["options"])
    assert streams["plan"] and streams["rules"]
    ss = client.get("/api/leagues/demo-football/startsit?team=t0").json()
    assert ss["objective"] == "chance to win" and (ss["lineup"] or ss["locked"])
    bs = client.get("/api/leagues/demo-basketball/startsit?team=t0").json()
    assert bs["days"] and bs["best"] >= bs["by_points"] - 1e-9
    b = client.get("/api/leagues/demo-basketball/streams?team=t0").json()
    assert b["note"] or b["options"]
    assert all(s["games_left"] > 0 and s["move_on"] for s in b["options"])


def test_add_drop_and_pickups(client):
    fas = client.get("/api/leagues/demo-football/free-agents").json()
    mine = client.get("/api/leagues/demo-football/teams/t0").json()["players"]
    res = client.post("/api/leagues/demo-football/add-drop",
                      json={"me": "t0", "add": fas[0]["id"], "drop": mine[-1]["id"], "sims": 300}).json()
    assert res["add"]["id"] == fas[0]["id"] and res["impact"]["profile_after"]["kind"] == "lineup"
    assert -1 <= res["week_change"] <= 1  # the move's effect on this week's matchup
    bad = {"me": "t0", "add": mine[0]["id"], "drop": mine[-1]["id"]}  # not a free agent
    assert client.post("/api/leagues/demo-football/add-drop", json=bad).status_code == 400

    job = client.post("/api/leagues/demo-football/pickups", json={"me": "t0", "sims": 300}).json()
    status = wait(client, job["job_id"])
    assert status["status"] == "done", status["error"]
    assert all(s["score"] > 0 for s in status["result"]["suggestions"])
    assert all("week_change" in s for s in status["result"]["suggestions"])


def test_week_not_started_shows_no_live_stats():
    from datetime import timedelta

    from fantasygm.engine import matchup_outlook

    league, sport = demo_basketball(real_players=False)
    league.progress.as_of = league.week_dates[league.current_week][0]  # first day: nothing played
    m = matchup_outlook(league, sport, "t0", n_sims=200)
    assert not m.in_progress and all(s.mine_now is None for s in m.stats)
    league.progress.as_of += timedelta(days=2)
    assert matchup_outlook(league, sport, "t0", n_sims=200).in_progress


def test_reloads_report_injury_news():
    """A reload that changes a player's status shows up in the league summary as an update."""
    loads = {"n": 0}

    def build(refresh):
        league, sport = demo_football()
        if loads["n"]:
            star = league.teams[0].roster[0]
            league.teams[0].roster[0] = replace(star, injury_status="OUT", out_until_week=league.current_week + 1)
        loads["n"] += 1
        return league, sport

    source = Source("real-football", "My football league", Sport.FOOTBALL, Platform.ESPN, False, build)
    c = TestClient(create_app(Store([source], NO_CREDENTIALS)))
    first = c.get("/api/leagues/real-football").json()
    assert first["updates"] == [] and first["loaded_at"]
    second = c.get("/api/leagues/real-football?refresh=true").json()
    [u] = second["updates"]
    assert (u["before"], u["after"], u["kind"]) == ("Healthy", "Out", "status")
    assert u["team_id"] == first["teams"][0]["id"] and second["loaded_at"] != first["loaded_at"]
    # Updates accumulate across reloads.
    assert c.get("/api/leagues/real-football?refresh=true").json()["updates"] == second["updates"]


def test_week_odds_for_the_standings(client):
    res = client.get("/api/leagues/demo-football/week-odds").json()
    by_id = {t["team_id"]: t for t in res["teams"]}
    assert by_id and all(0 <= t["win"] <= 1 and t["opponent_name"] for t in res["teams"])
    t0 = by_id["t0"]
    assert by_id[t0["opponent_id"]]["opponent_id"] == "t0"


def test_root_for(client):
    res = client.get("/api/leagues/demo-football/root-for?team=t0&sims=300").json()
    assert res["games"] and res["games"][0]["mine"] and res["games"][0]["root_for"] == "t0"
    assert all(g["a"]["name"] and g["b"]["name"] for g in res["games"])


def test_counteroffers(client):
    body = {"me": "t0", "partner": "t1", "give": ["nfl:fake00RB3"], "get": ["nfl:fake01RB0"], "sims": 300}
    status = wait(client, client.post("/api/leagues/demo-football/counteroffers", json=body).json()["job_id"])
    assert status["status"] == "done", status["error"]
    found = status["result"]["counteroffers"]
    assert found
    for c in found:
        assert c["result"]["card_id"] and c["result"]["theirs"]["expected_wins_change"] >= -0.15
        assert any(p["id"] == "nfl:fake01RB0" for p in c["result"]["get"])
        assert c["give_added"] or c["give_removed"] or c["get_added"] or c["get_removed"]
    bad = {**body, "partner": "t0"}
    assert client.post("/api/leagues/demo-football/counteroffers", json=bad).status_code == 400


def test_player_detail(client):
    team = client.get("/api/leagues/demo-football/teams/t1").json()
    best = team["players"][0]
    res = client.get(f"/api/leagues/demo-football/players/{best['id']}").json()
    assert res["player"]["name"] == best["name"] and res["team_id"] == "t1"
    assert 1 <= res["position_rank"] <= res["position_count"]
    assert client.get("/api/leagues/demo-football/players/nope").status_code == 404


def test_assistant_status_and_demo_odds_history(client):
    status = client.get("/api/assistant").json()
    assert set(status) == {"configured", "provider", "fallback", "setup", "free_left", "per_day", "left_today"}
    assert status["left_today"] is None  # signed out
    out = client.get("/api/leagues/demo-football/outlook?sims=300").json()
    assert out["history"] == []  # demo leagues don't change, so they keep no history


def test_offline_setting_keeps_the_basketball_demo_off_nba_com(monkeypatch):
    import fantasygm.demo as demo

    def no_network(*a, **k):
        raise AssertionError("the demo tried NBA.com")

    monkeypatch.setattr(demo, "_real_nba_league", no_network)
    league, _ = demo_basketball()  # real players asked for, but FANTASYGM_OFFLINE (conftest) wins
    assert len(league.teams) == 10


def test_each_account_gets_a_few_questions_a_day(monkeypatch):
    from fantasygm.web.assistant import Assistant, AssistantError

    monkeypatch.setenv("FANTASYGM_CHAT_PER_DAY", "2")
    answers = iter([{"conversation_id": "c", "text": "Start him.", "cards": []}, AssistantError("Groq is down."),
                    {"conversation_id": "c", "text": "Sit him.", "cards": []}])

    def fake_ask(self, *a, **k):
        a = next(answers)
        if isinstance(a, Exception):
            raise a
        return a

    monkeypatch.setattr(Assistant, "ask", fake_ask)
    sources = [Source("demo-football", "Demo football", Sport.FOOTBALL, Platform.FAKE, True, lambda refresh: demo_football())]
    c = TestClient(create_app(Store(sources, NO_CREDENTIALS)))
    question = {"me": "t0", "question": "Who do I start?"}
    no_account = c.post("/api/leagues/demo-football/ask", json=question)
    assert no_account.status_code == 401 and no_account.json()["account"]  # the chat needs an account

    c.post("/api/account/signup", json={"email": "me@example.com", "password": "correct horse"})
    assert c.get("/api/assistant").json()["left_today"] == 2
    first = wait(c, c.post("/api/leagues/demo-football/ask", json=question).json()["job_id"])
    assert first["result"]["text"] == "Start him." and first["result"]["left_today"] == 1
    failed = wait(c, c.post("/api/leagues/demo-football/ask", json=question).json()["job_id"])
    assert failed["result"]["error"] and failed["result"]["left_today"] == 1  # not answered: not counted
    assert wait(c, c.post("/api/leagues/demo-football/ask", json=question).json()["job_id"])["result"]["left_today"] == 0
    over = c.post("/api/leagues/demo-football/ask", json=question)
    assert over.status_code == 429 and "2 questions" in over.json()["detail"]

    c.post("/api/account/logout")  # another account has its own
    c.post("/api/account/signup", json={"email": "you@example.com", "password": "correct horse"})
    assert c.get("/api/assistant").json()["left_today"] == 2
