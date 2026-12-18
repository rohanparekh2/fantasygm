"""Leagues connected from the web app: checking what was typed, saving, and the API."""

import os
from unittest import mock

import pytest
from fastapi.testclient import TestClient

from fantasygm.config import Settings
from fantasygm.models import Platform, Sport
from fantasygm.web import connections
from fantasygm.web.app import create_app
from fantasygm.web.connections import Connection, validate
from fantasygm.web.store import Store

NO_CREDENTIALS = Settings(None, None, None, None)


def test_validate_cleans_ids_and_cookies():
    c = validate(Connection(Platform.ESPN, Sport.FOOTBALL,
                            " https://fantasy.espn.com/football/league?leagueId=12345678&seasonId=2026 ",
                            espn_s2=" abc ", swid="ABCD-1234"))
    assert c.league_id == "12345678" and c.espn_s2 == "abc" and c.swid == "{ABCD-1234}"
    assert validate(Connection(Platform.SLEEPER, Sport.FOOTBALL, "https://sleeper.com/leagues/1180/matchup")).league_id == "1180"
    with pytest.raises(ValueError, match="both"):
        validate(Connection(Platform.ESPN, Sport.FOOTBALL, "1", espn_s2="abc"))
    with pytest.raises(ValueError, match="aren't supported"):
        validate(Connection(Platform.SLEEPER, Sport.BASKETBALL, "1"))
    with pytest.raises(ValueError, match="League id"):
        validate(Connection(Platform.ESPN, Sport.FOOTBALL, "not a league!"))


def test_connection_settings_use_the_leagues_own_credentials():
    base = Settings(None, None, "env-s2", "{env}", sleeper_username="envuser")
    espn = Connection(Platform.ESPN, Sport.FOOTBALL, "1", espn_s2="mine", swid="{me}")
    assert (espn.settings(base).espn_s2, espn.settings(base).espn_swid) == ("mine", "{me}")
    public = Connection(Platform.ESPN, Sport.FOOTBALL, "1")
    assert public.settings(base).espn_s2 == "env-s2"
    assert Connection(Platform.SLEEPER, Sport.FOOTBALL, "1", sleeper_username="me").settings(base).sleeper_username == "me"


def test_saved_privately_and_reloaded(tmp_path):
    path = tmp_path / ".fantasygm" / "connections.json"
    c = Connection(Platform.ESPN, Sport.BASKETBALL, "42", "My hoops", "s2", "{x}")
    connections.save([c], path)
    assert os.stat(path).st_mode & 0o777 == 0o600
    assert connections.load(path) == [c]


@pytest.fixture
def client():
    store = Store([], NO_CREDENTIALS)
    api = TestClient(create_app(store))
    assert api.post("/api/account/signup", json={"email": "me@example.com", "password": "correct horse"}).status_code == 200
    return api, store


def test_connect_and_remove_through_the_api(client):
    api, store = client
    opts = api.get("/api/connect/options").json()
    assert {p["platform"]: p["ready"] for p in opts["platforms"]} == {"sleeper": True, "espn": True, "yahoo": False}

    r = api.post("/api/sources", json={"platform": "sleeper", "sport": "football", "league_id": "1180",
                                       "label": "Dynasty", "sleeper_username": "me"})
    assert r.status_code == 200 and r.json()["key"] == "sleeper-football-1180"
    sources = api.get("/api/sources").json()
    assert sources == [{"key": "sleeper-football-1180", "label": "Dynasty", "sport": "football",
                        "platform": "sleeper", "demo": False, "loaded": False, "removable": True}]
    [saved] = store.accounts.leagues(1)
    assert saved.sleeper_username == "me"
    # A new process (same database) picks it up again.
    again = Store([], NO_CREDENTIALS, accounts=store.accounts)
    assert [s.key for s in again.visible(1)] == ["sleeper-football-1180"]

    assert api.post("/api/sources", json={"platform": "yahoo", "sport": "football", "league_id": "9"}).status_code == 400
    assert api.post("/api/sources", json={"platform": "espn", "sport": "football", "league_id": "9",
                                          "espn_s2": "x"}).status_code == 400

    assert api.delete("/api/sources/sleeper-football-1180").json() == {"ok": True}
    assert api.get("/api/sources").json() == [] and store.accounts.leagues(1) == []
    assert api.delete("/api/sources/nope").status_code == 404


def test_connecting_needs_an_account():
    api = TestClient(create_app(Store([], NO_CREDENTIALS)))
    r = api.post("/api/sources", json={"platform": "sleeper", "sport": "football", "league_id": "1180"})
    assert r.status_code == 401 and r.json()["account"] is True
    assert api.get("/api/sleeper/leagues?username=me").status_code == 401


def test_sleeper_league_lookup(client):
    api, _ = client
    responses = {
        "https://api.sleeper.app/v1/user/rohan": {"user_id": "77"},
        "https://api.sleeper.app/v1/user/77/leagues/nfl/": [{"league_id": "1180", "name": "Dynasty", "total_rosters": 12}],
        "https://api.sleeper.app/v1/user/nobody": None,
    }

    def fake_get(url, **_):
        key = next(k for k in responses if url.startswith(k))
        return mock.Mock(json=lambda: responses[key], raise_for_status=lambda: None)

    with mock.patch("requests.get", fake_get):
        assert api.get("/api/sleeper/leagues?username=rohan").json() == [{"id": "1180", "name": "Dynasty", "teams": 12}]
        assert api.get("/api/sleeper/leagues?username=nobody").status_code == 404


class _Cookie:
    def __init__(self, name, value):
        self.name, self.value = name, value


class _FakeBrowsers:
    """Stands in for browser_cookie3: Chrome's Keychain is locked, Safari has no ESPN login,
    Firefox has one (its SWID without braces)."""

    def chrome(self, cookie_file=None, domain_name=""):
        raise RuntimeError("Unable to get key for cookie decryption: Chrome Safe Storage")

    def safari(self, cookie_file=None, domain_name=""):
        return [_Cookie("other", "x")]

    def firefox(self, cookie_file=None, domain_name=""):
        assert domain_name == "espn.com"
        return [_Cookie("espn_s2", "AEabc"), _Cookie("SWID", "1234-ABCD")]

    def edge(self, cookie_file=None, domain_name=""):
        raise FileNotFoundError("not installed")


def test_espn_browser_cookies_takes_first_logged_in_browser(tmp_path):
    got = connections.espn_browser_cookies(_FakeBrowsers(), home=tmp_path)
    assert got == {"browser": "Firefox", "espn_s2": "AEabc", "swid": "{1234-ABCD}"}


def test_espn_browser_cookies_says_what_it_tried(tmp_path):
    browsers = _FakeBrowsers()
    browsers.firefox = lambda cookie_file=None, domain_name="": []
    with pytest.raises(ValueError) as e:
        connections.espn_browser_cookies(browsers, home=tmp_path)
    msg = str(e.value)
    assert "Checked Safari, Firefox" in msg and "Keychain" in msg and "Edge" not in msg


def test_espn_browser_cookies_searches_every_chrome_profile(tmp_path):
    for profile in ("Default", "Profile 2"):
        (tmp_path / "Library/Application Support/Google/Chrome" / profile).mkdir(parents=True)
        (tmp_path / "Library/Application Support/Google/Chrome" / profile / "Cookies").touch()
    browsers, seen = _FakeBrowsers(), []

    def chrome(cookie_file=None, domain_name=""):
        seen.append(cookie_file)
        return [_Cookie("espn_s2", "s2"), _Cookie("SWID", "{9}")] if "Profile 2" in cookie_file else []
    browsers.chrome = chrome
    got = connections.espn_browser_cookies(browsers, home=tmp_path)
    assert got["browser"] == "Chrome" and got["swid"] == "{9}" and len(seen) == 2


def test_browser_cookie_import_only_from_localhost():
    app = create_app(Store([], NO_CREDENTIALS))
    fake = {"browser": "Chrome", "espn_s2": "s2", "swid": "{1}"}

    def signed_in(base_url):
        c = TestClient(app, base_url=base_url)
        c.post("/api/account/login", json={"email": "me@example.com", "password": "correct horse"})
        return c

    TestClient(app).post("/api/account/signup", json={"email": "me@example.com", "password": "correct horse"})
    with mock.patch.object(connections, "espn_browser_cookies", return_value=fake):
        assert TestClient(app, base_url="http://127.0.0.1:8000").post("/api/espn/browser-cookies").status_code == 401
        assert signed_in("http://127.0.0.1:8000").post("/api/espn/browser-cookies").json() == fake
        assert signed_in("http://localhost:8000").post("/api/espn/browser-cookies").status_code == 200
        assert signed_in("http://evil.example:8000").post("/api/espn/browser-cookies").status_code == 403
        assert signed_in("http://127.0.0.1:8000").get("/api/espn/browser-cookies").status_code in (404, 405)
