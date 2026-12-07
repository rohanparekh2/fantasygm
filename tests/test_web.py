"""The web API, end to end on the demo leagues (synthetic players, so no network)."""

import time

import pytest
from fastapi.testclient import TestClient

from tradesim.config import Settings
from tradesim.demo import demo_basketball, demo_football
from tradesim.models import Platform, Sport
from tradesim.web.app import create_app
from tradesim.web.store import Source, Store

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

    assert client.get("/api/leagues/nope").status_code == 404
    assert client.get("/api/leagues/demo-basketball/teams/t99").status_code == 404


def test_evaluate_trade(client):
    a = client.get("/api/leagues/demo-football/teams/t0").json()["players"]
    b = client.get("/api/leagues/demo-football/teams/t1").json()["players"]
    body = {"me": "t0", "partner": "t1", "give": [a[0]["id"]], "get": [b[0]["id"], b[1]["id"]], "sims": 300}
    res = client.post("/api/leagues/demo-football/evaluate", json=body).json()
    assert [p["id"] for p in res["give"]] == [a[0]["id"]]
    assert res["mine"]["profile_before"]["kind"] == "lineup"
    assert len(res["mine"]["dropped"]) == 1 and len(res["theirs"]["added"]) == 1  # 2-for-1 is balanced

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
    assert all(s["theirs"]["expected_wins_change"] >= 0 for s in suggestions)


def test_yahoo_login_without_credentials(client):
    assert client.get("/api/auth/yahoo").json() == {"configured": False, "authorized": False, "url": None}
    assert client.post("/api/auth/yahoo", json={"code": "abc"}).status_code == 400
