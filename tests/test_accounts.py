"""Accounts and sealed league logins: who can see what, and what's kept on disk."""

import os
import secrets
import stat
import time
from unittest import mock

import pytest
from fastapi.testclient import TestClient

from fantasygm.config import Settings
from fantasygm.demo import demo_football
from fantasygm.models import Platform, Sport
from fantasygm.web import connections, vault
from fantasygm.web.accounts import Accounts, check_password, hash_password
from fantasygm.web.app import SESSION_COOKIE, create_app
from fantasygm.web.connections import Connection
from fantasygm.web.store import Source, Store
from fantasygm.web.vault import Vault, VaultError

NO_CREDENTIALS = Settings(None, None, None, None)
PASSWORD = "correct horse"
ESPN = {"platform": "espn", "sport": "football", "league_id": "123", "label": "Work league",
        "espn_s2": "AEsecretcookie", "swid": "{SWID-1}"}


def demo_source():
    return Source("demo-football", "Demo football", Sport.FOOTBALL, Platform.FAKE, True, lambda refresh: demo_football())


def accounts_at(tmp_path):
    return Accounts(Vault(secrets.token_bytes(32)), tmp_path / "fantasygm.db")


def signup(client, email="me@example.com", password=PASSWORD):
    r = client.post("/api/account/signup", json={"email": email, "password": password})
    assert r.status_code == 200, r.text
    return r


# --- The vault ---

def test_sealed_secrets_open_only_with_their_key_and_label():
    v = Vault(secrets.token_bytes(32))
    sealed = v.seal(b"espn cookie", "user:1|league:espn-football-1")
    assert b"espn cookie" not in sealed
    assert v.open(sealed, "user:1|league:espn-football-1") == b"espn cookie"
    with pytest.raises(VaultError):  # moved to another account's row
        v.open(sealed, "user:2|league:espn-football-1")
    with pytest.raises(VaultError):  # another key
        Vault(secrets.token_bytes(32)).open(sealed, "user:1|league:espn-football-1")
    with pytest.raises(VaultError):  # changed
        v.open(sealed[:-1] + bytes([sealed[-1] ^ 1]), "user:1|league:espn-football-1")


def test_key_from_the_environment_or_a_private_file(tmp_path, monkeypatch):
    monkeypatch.delenv("FANTASYGM_SECRET_KEY", raising=False)
    path = tmp_path / ".fantasygm" / "secret.key"
    key = vault.load_key(path)
    assert len(key) == 32 and stat.S_IMODE(os.stat(path).st_mode) == 0o600
    assert vault.load_key(path) == key  # the same key next time
    text = vault.new_key()
    monkeypatch.setenv("FANTASYGM_SECRET_KEY", text)
    assert vault.load_key(path) != key
    monkeypatch.setenv("FANTASYGM_SECRET_KEY", "too short")
    with pytest.raises(VaultError):
        vault.load_key(path)


# --- What's on disk ---

def test_passwords_are_hashed():
    stored = hash_password(PASSWORD)
    assert PASSWORD not in stored and stored.startswith("scrypt$")
    assert check_password(PASSWORD, stored) and not check_password("wrong horse", stored)
    assert hash_password(PASSWORD) != stored  # salted


def test_database_holds_no_password_cookie_or_session_in_the_clear(tmp_path):
    accounts = accounts_at(tmp_path)
    api = TestClient(create_app(Store([], NO_CREDENTIALS, accounts=accounts)))
    signup(api)
    assert api.post("/api/sources", json=ESPN).status_code == 200
    session = api.cookies.get(SESSION_COOKIE)
    raw = (tmp_path / "fantasygm.db").read_bytes()
    for plain in (PASSWORD, ESPN["espn_s2"], ESPN["swid"], session):
        assert plain.encode() not in raw
    assert stat.S_IMODE(os.stat(tmp_path / "fantasygm.db").st_mode) == 0o600
    # ... and they read back for the account that saved them.
    [c] = accounts.leagues(1)
    assert (c.espn_s2, c.swid) == (ESPN["espn_s2"], ESPN["swid"])


# --- Signing in ---

def test_sign_up_in_and_out():
    api = TestClient(create_app(Store([demo_source()], NO_CREDENTIALS)))
    assert api.get("/api/account").json() == {"user": None, "signups": True}
    r = signup(api, email=" Me@Example.com ")
    assert r.json()["user"] == {"email": "me@example.com"}
    cookie = r.headers["set-cookie"].lower()
    assert "httponly" in cookie and "samesite=lax" in cookie
    assert api.get("/api/account").json()["user"] == {"email": "me@example.com"}
    assert api.post("/api/account/signup", json={"email": "me@example.com", "password": PASSWORD}).status_code == 400

    api.post("/api/account/logout")
    assert api.get("/api/account").json()["user"] is None
    assert api.post("/api/account/login", json={"email": "me@example.com", "password": "wrong horse"}).status_code == 400
    assert api.post("/api/account/login", json={"email": "ME@example.com", "password": PASSWORD}).status_code == 200
    assert api.get("/api/account").json()["user"] == {"email": "me@example.com"}


def test_weak_input_is_refused():
    api = TestClient(create_app(Store([], NO_CREDENTIALS)))
    assert api.post("/api/account/signup", json={"email": "not an email", "password": PASSWORD}).status_code == 400
    assert api.post("/api/account/signup", json={"email": "me@example.com", "password": "short"}).status_code == 400


def test_too_many_wrong_passwords_wait():
    api = TestClient(create_app(Store([], NO_CREDENTIALS)))
    signup(api)
    api.post("/api/account/logout")
    for _ in range(10):
        assert api.post("/api/account/login", json={"email": "me@example.com", "password": "wrong horse"}).status_code == 400
    assert api.post("/api/account/login", json={"email": "me@example.com", "password": PASSWORD}).status_code == 429


def test_closed_signups_allow_only_the_first_account(monkeypatch):
    monkeypatch.setenv("FANTASYGM_SIGNUPS", "closed")
    api = TestClient(create_app(Store([], NO_CREDENTIALS)))
    signup(api)
    other = TestClient(api.app)
    assert other.get("/api/account").json()["signups"] is False
    assert other.post("/api/account/signup", json={"email": "you@example.com", "password": PASSWORD}).status_code == 403


def test_changes_from_other_sites_are_refused():
    api = TestClient(create_app(Store([], NO_CREDENTIALS)))
    body = {"email": "me@example.com", "password": PASSWORD}
    assert api.post("/api/account/signup", json=body, headers={"Origin": "https://evil.example"}).status_code == 403
    assert api.post("/api/account/signup", json=body, headers={"Origin": "null"}).status_code == 403
    assert api.post("/api/account/signup", json=body, headers={"Origin": "http://testserver"}).status_code == 200


def test_password_change_and_account_deletion_ask_for_the_password():
    store = Store([], NO_CREDENTIALS)
    api = TestClient(create_app(store))
    signup(api)
    api.post("/api/sources", json=ESPN)
    elsewhere = TestClient(api.app)
    elsewhere.post("/api/account/login", json={"email": "me@example.com", "password": PASSWORD})

    assert api.post("/api/account/password", json={"password": "wrong horse", "new_password": "new password!"}).status_code == 400
    assert api.post("/api/account/password", json={"password": PASSWORD, "new_password": "new password!"}).status_code == 200
    assert elsewhere.get("/api/account").json()["user"] is None  # other sessions end
    assert api.get("/api/account").json()["user"] is not None

    assert api.post("/api/account/delete", json={"password": PASSWORD}).status_code == 400
    assert api.post("/api/account/delete", json={"password": "new password!"}).status_code == 200
    assert api.get("/api/account").json()["user"] is None
    assert store.accounts.count() == 0 and store.accounts.leagues(1) == []


# --- Who sees what ---

def test_a_league_belongs_to_the_account_that_saved_it():
    app = create_app(Store([demo_source()], NO_CREDENTIALS))
    me, you, nobody = TestClient(app), TestClient(app), TestClient(app)
    signup(me)
    signup(you, email="you@example.com")
    assert me.post("/api/sources", json=ESPN).status_code == 200

    assert [s["key"] for s in me.get("/api/sources").json()] == ["espn-football-123", "demo-football"]
    assert [s["key"] for s in you.get("/api/sources").json()] == ["demo-football"]
    assert [s["key"] for s in nobody.get("/api/sources").json()] == ["demo-football"]

    assert you.get("/api/leagues/espn-football-123").status_code == 404
    assert you.get("/api/leagues/espn-football-123/outlook").status_code == 404
    assert you.post("/api/leagues/espn-football-123/search", json={"me": "1"}).status_code == 404
    assert you.delete("/api/sources/espn-football-123").status_code == 404
    assert nobody.get("/api/leagues/espn-football-123").status_code == 401
    assert nobody.get("/api/leagues/demo-football").status_code == 200  # demos are everyone's


def test_jobs_answer_only_whoever_started_them():
    app = create_app(Store([demo_source()], NO_CREDENTIALS))
    me, you = TestClient(app), TestClient(app)
    signup(me)
    signup(you, email="you@example.com")
    job = me.post("/api/leagues/demo-football/pickups", json={"me": "t0", "sims": 100}).json()["job_id"]
    assert you.get(f"/api/jobs/{job}").status_code == 404
    for _ in range(300):
        status = me.get(f"/api/jobs/{job}")
        assert status.status_code == 200
        if status.json()["status"] != "running":
            break
        time.sleep(0.1)


def test_a_saved_league_never_borrows_the_servers_own_logins():
    """A league saved without cookies reads as a public league, not with the .env cookies, and is
    cached on disk apart from other accounts' copies."""
    settings = Settings(None, None, "install-s2", "{install}", sleeper_username="install")
    store = Store([], settings)
    api = TestClient(create_app(store))
    signup(api)
    api.post("/api/sources", json={"platform": "espn", "sport": "football", "league_id": "123"})
    seen = {}

    def fake_load(sport, platform, league_id=None, refresh=False, settings=None, **_):
        seen.update(s2=settings.espn_s2, swid=settings.espn_swid, tag=settings.cache_tag)
        return demo_football()

    with mock.patch("fantasygm.loader.load", fake_load):
        assert api.get("/api/leagues/espn-football-123").status_code == 200
    assert seen == {"s2": None, "swid": None, "tag": "u1"}


def test_league_cache_is_kept_per_account(tmp_path, monkeypatch):
    from fantasygm import loader

    monkeypatch.setattr(loader, "CACHE_DIR", tmp_path)
    adapter = mock.Mock()
    adapter.load_league.return_value, _ = demo_football()
    adapter.football_projections.return_value = None
    with mock.patch.object(loader, "make_adapter", return_value=adapter):
        loader.load(Sport.FOOTBALL, Platform.ESPN, "123", 2026, settings=Settings(None, None, None, None, cache_tag="u7"))
    assert [p.name for p in tmp_path.iterdir()] == ["u7-espn-football-123-2026.pkl"]


# --- Moving in the plain-text file from before accounts ---

def test_first_account_takes_the_old_plain_text_leagues(tmp_path):
    legacy = tmp_path / "connections.json"
    connections.save([Connection(Platform.ESPN, Sport.FOOTBALL, "591", "Degenerates", "s2", "{x}")], legacy)
    store = Store([], NO_CREDENTIALS, accounts=accounts_at(tmp_path), legacy_path=legacy)
    first = TestClient(create_app(store))
    assert signup(first).json()["moved"] == 1
    assert not legacy.exists()
    assert [s["label"] for s in first.get("/api/sources").json()] == ["Degenerates"]
    assert store.accounts.leagues(1)[0].espn_s2 == "s2"

    second = TestClient(first.app)
    assert signup(second, email="you@example.com").json()["moved"] == 0
    assert second.get("/api/sources").json() == []


# --- Yahoo's login, per account ---

def test_yahoo_tokens_live_sealed_in_the_account_and_refresh_there():
    from fantasygm.adapters.yahoo import TokenSession, YahooAdapter

    accounts = Accounts(Vault(secrets.token_bytes(32)), ":memory:")
    user = accounts.create_user("me@example.com", PASSWORD)
    store = accounts.yahoo_tokens(user.id)
    y = YahooAdapter("key", "secret", interactive=False, token_store=store)
    assert not y.is_authorized()

    issued = iter([
        {"access_token": "a1", "refresh_token": "r1", "token_type": "bearer", "expires_in": 3600, "token_time": time.time()},
        {"access_token": "a2", "refresh_token": "r1", "token_type": "bearer", "expires_in": 3600, "token_time": time.time()},
    ])
    with mock.patch.object(YahooAdapter, "_token_request", lambda self, data: next(issued)):
        y.complete_login("code")
        assert y.is_authorized() and store.load()["access_token"] == "a1"
        assert accounts.yahoo_tokens(user.id + 1).load() is None  # nobody else's
        session = y._session()
        assert isinstance(session, TokenSession) and session.session.headers["Authorization"] == "Bearer a1"
        session.refresh_access_token()
    assert store.load()["access_token"] == "a2" and session.session.headers["Authorization"] == "Bearer a2"
