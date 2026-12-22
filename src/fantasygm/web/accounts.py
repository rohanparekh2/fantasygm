"""Accounts: who's signed in, and the leagues and logins each person saved.

One SQLite file (.fantasygm/fantasygm.db by default). Passwords are kept only as scrypt hashes.
Sessions are random tokens in an HttpOnly cookie; the database keeps their SHA-256, so a copy of
the database can't be used to sign in. League logins (ESPN cookies, a Sleeper username, Yahoo's
tokens) are sealed with web.vault: the database alone doesn't reveal them.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import logging
import os
import re
import secrets
import sqlite3
import threading
import time
from dataclasses import dataclass
from pathlib import Path

from fantasygm.models import Platform, Sport
from fantasygm.web.connections import Connection
from fantasygm.web.vault import Vault, VaultError

log = logging.getLogger(__name__)

DB_PATH = Path(".fantasygm/fantasygm.db")
SESSION_DAYS = 30
MIN_PASSWORD, MAX_PASSWORD = 8, 200
EMAIL = re.compile(r"[^@\s]+@[^@\s]+\.[^@\s]+")
# scrypt's cost: about 50 ms and 32 MB a hash. Each hash records its own, so this can go up later.
SCRYPT_N, SCRYPT_R, SCRYPT_P = 2 ** 15, 8, 1

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    email TEXT NOT NULL UNIQUE,
    password TEXT NOT NULL,
    created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS sessions (
    token_hash TEXT PRIMARY KEY,
    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    created_at REAL NOT NULL,
    expires_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS leagues (
    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    key TEXT NOT NULL,
    platform TEXT NOT NULL,
    sport TEXT NOT NULL,
    league_id TEXT NOT NULL,
    label TEXT NOT NULL,
    secret BLOB,
    added_at REAL NOT NULL,
    PRIMARY KEY (user_id, key)
);
CREATE TABLE IF NOT EXISTS secrets (
    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    name TEXT NOT NULL,
    secret BLOB NOT NULL,
    PRIMARY KEY (user_id, name)
);
CREATE TABLE IF NOT EXISTS usage (
    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    kind TEXT NOT NULL,
    day TEXT NOT NULL,
    n INTEGER NOT NULL,
    PRIMARY KEY (user_id, kind, day)
);
CREATE TABLE IF NOT EXISTS gm_notes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    league_key TEXT NOT NULL,
    team_id TEXT NOT NULL,
    kind TEXT NOT NULL,
    week INTEGER NOT NULL,
    dedupe TEXT NOT NULL,
    at REAL NOT NULL,
    body TEXT NOT NULL,
    seen INTEGER NOT NULL DEFAULT 0,
    UNIQUE (user_id, league_key, team_id, kind, dedupe)
);
CREATE TABLE IF NOT EXISTS live_points (
    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    league_key TEXT NOT NULL,
    team_id TEXT NOT NULL,
    week INTEGER NOT NULL,
    at REAL NOT NULL,
    win REAL NOT NULL,
    mine REAL NOT NULL,
    theirs REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS live_points_week ON live_points (user_id, league_key, team_id, week);
"""
LIVE_POINTS_KEPT = 1500  # game-day chances to win kept per week (one a minute covers a whole NFL week)

USAGE_DAYS = 7  # days of usage counts kept
NOTES_KEPT = 60  # of each kind of GM note (weekly plans, alerts), per league and team


class AccountError(ValueError):
    """Something the person typed or did that can't go through; the message says what."""


@dataclass(frozen=True)
class User:
    id: int
    email: str


# --- Passwords ---

def hash_password(password: str, n: int = SCRYPT_N) -> str:
    salt = secrets.token_bytes(16)
    digest = hashlib.scrypt(password.encode(), salt=salt, n=n, r=SCRYPT_R, p=SCRYPT_P, maxmem=128 * 1024 * 1024)
    b64 = lambda b: base64.b64encode(b).decode()  # noqa: E731
    return f"scrypt${n}${SCRYPT_R}${SCRYPT_P}${b64(salt)}${b64(digest)}"


def check_password(password: str, stored: str) -> bool:
    try:
        kind, n, r, p, salt, digest = stored.split("$")
        if kind != "scrypt":
            return False
        got = hashlib.scrypt(password.encode(), salt=base64.b64decode(salt), n=int(n), r=int(r), p=int(p),
                             maxmem=128 * 1024 * 1024)
    except (ValueError, TypeError):
        return False
    return hmac.compare_digest(got, base64.b64decode(digest))


# Checked against when an email has no account, so a wrong email takes as long as a wrong password.
_DUMMY_HASH = hash_password(secrets.token_urlsafe(16), n=SCRYPT_N)


def _token_hash(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def clean_email(email: str) -> str:
    email = (email or "").strip().lower()
    if len(email) > 254 or not EMAIL.fullmatch(email):
        raise AccountError("Enter an email address, like you@example.com.")
    return email


def check_new_password(password: str) -> None:
    if len(password or "") < MIN_PASSWORD:
        raise AccountError(f"Use a password of at least {MIN_PASSWORD} characters.")
    if len(password) > MAX_PASSWORD:
        raise AccountError(f"Use a password of at most {MAX_PASSWORD} characters.")


class Throttle:
    """Too many failed sign-ins for one email, or from one address, wait a while."""

    def __init__(self, limit: int = 10, window: float = 15 * 60):
        self.limit, self.window = limit, window
        self._fails: dict[str, list[float]] = {}
        self._lock = threading.Lock()

    def blocked(self, *keys: str) -> bool:
        now = time.time()
        with self._lock:
            for k in keys:
                recent = [t for t in self._fails.get(k, []) if now - t < self.window]
                self._fails[k] = recent
                if len(recent) >= self.limit:
                    return True
        return False

    def fail(self, *keys: str) -> None:
        with self._lock:
            for k in keys:
                self._fails.setdefault(k, []).append(time.time())
            if len(self._fails) > 10_000:  # forget the oldest, so a flood can't grow this forever
                for k in list(self._fails)[:5_000]:
                    del self._fails[k]

    def clear(self, key: str) -> None:
        with self._lock:
            self._fails.pop(key, None)


class YahooTokens:
    """One account's Yahoo login, sealed in the database: what the Yahoo adapter reads and refreshes."""

    def __init__(self, accounts: "Accounts", user_id: int):
        self.accounts, self.user_id = accounts, user_id

    def load(self) -> dict | None:
        return self.accounts.get_secret(self.user_id, "yahoo")

    def save(self, tokens: dict) -> None:
        self.accounts.set_secret(self.user_id, "yahoo", tokens)

    def clear(self) -> None:
        self.accounts.delete_secret(self.user_id, "yahoo")


def _today() -> str:
    return time.strftime("%Y-%m-%d")


def daily_limit(name: str, default: int) -> int:
    """A per-account daily allowance from the environment (FANTASYGM_CHAT_PER_DAY and so on)."""
    try:
        return max(int(os.getenv(name, "").strip() or default), 0)
    except ValueError:
        return default


class Accounts:
    def __init__(self, vault: Vault, path: Path | str = DB_PATH):
        self.vault = vault
        self.path = Path(path)
        if str(path) != ":memory:":
            new_dir = not self.path.parent.exists()
            self.path.parent.mkdir(parents=True, exist_ok=True)
            if new_dir:
                os.chmod(self.path.parent, 0o700)
            if not self.path.exists():
                os.close(os.open(self.path, os.O_WRONLY | os.O_CREAT, 0o600))
        self._db = sqlite3.connect(str(path), check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        self._db.execute("PRAGMA foreign_keys = ON")
        self._db.executescript(SCHEMA)
        self._lock = threading.Lock()
        self.throttle = Throttle()

    def _q(self, sql: str, args: tuple = ()) -> list[sqlite3.Row]:
        with self._lock, self._db:
            return self._db.execute(sql, args).fetchall()

    # --- Users ---

    def count(self) -> int:
        return self._q("SELECT COUNT(*) AS n FROM users")[0]["n"]

    def create_user(self, email: str, password: str) -> User:
        email = clean_email(email)
        check_new_password(password)
        hashed = hash_password(password)
        try:
            with self._lock, self._db:
                cur = self._db.execute("INSERT INTO users (email, password, created_at) VALUES (?, ?, ?)",
                                       (email, hashed, time.time()))
        except sqlite3.IntegrityError:
            raise AccountError("That email already has an account: sign in instead.") from None
        return User(cur.lastrowid, email)

    def authenticate(self, email: str, password: str) -> User | None:
        try:
            email = clean_email(email)
        except AccountError:
            return None
        rows = self._q("SELECT id, email, password FROM users WHERE email = ?", (email,))
        if not rows:
            check_password(password, _DUMMY_HASH)
            return None
        row = rows[0]
        return User(row["id"], row["email"]) if check_password(password, row["password"]) else None

    def change_password(self, user_id: int, password: str) -> None:
        check_new_password(password)
        self._q("UPDATE users SET password = ? WHERE id = ?", (hash_password(password), user_id))

    def delete_user(self, user_id: int) -> None:
        """The account, its sessions, its leagues and its saved logins."""
        self._q("DELETE FROM users WHERE id = ?", (user_id,))

    # --- Sessions ---

    def start_session(self, user_id: int) -> str:
        token = secrets.token_urlsafe(32)
        now = time.time()
        self._q("INSERT INTO sessions (token_hash, user_id, created_at, expires_at) VALUES (?, ?, ?, ?)",
                (_token_hash(token), user_id, now, now + SESSION_DAYS * 86400))
        return token

    def session_user(self, token: str | None) -> User | None:
        if not token or len(token) > 200:
            return None
        rows = self._q("SELECT u.id, u.email FROM sessions s JOIN users u ON u.id = s.user_id "
                       "WHERE s.token_hash = ? AND s.expires_at > ?", (_token_hash(token), time.time()))
        return User(rows[0]["id"], rows[0]["email"]) if rows else None

    def end_session(self, token: str | None) -> None:
        if token:
            self._q("DELETE FROM sessions WHERE token_hash = ?", (_token_hash(token),))

    def end_other_sessions(self, user_id: int, keep: str | None) -> None:
        self._q("DELETE FROM sessions WHERE user_id = ? AND token_hash != ?", (user_id, _token_hash(keep or "")))

    def prune_sessions(self) -> None:
        self._q("DELETE FROM sessions WHERE expires_at <= ?", (time.time(),))

    def active_users(self) -> list[int]:
        """Accounts signed in somewhere (a session that hasn't expired): the ones whose leagues are watched."""
        return [r["user_id"] for r in self._q("SELECT DISTINCT user_id FROM sessions WHERE expires_at > ? "
                                               "ORDER BY user_id", (time.time(),))]

    # --- Leagues ---

    @staticmethod
    def _league_label(user_id: int, key: str) -> str:
        return f"user:{user_id}|league:{key}"

    def leagues(self, user_id: int) -> list[Connection]:
        out = []
        for row in self._q("SELECT * FROM leagues WHERE user_id = ? ORDER BY added_at", (user_id,)):
            creds: dict = {}
            if row["secret"] is not None:
                try:
                    creds = json.loads(self.vault.open(row["secret"], self._league_label(user_id, row["key"])))
                except VaultError as e:  # a changed key: the league stays, its login has to be entered again
                    log.warning("Can't open the saved login for %s: %s", row["key"], e)
            out.append(Connection(Platform(row["platform"]), Sport(row["sport"]), row["league_id"], row["label"],
                                  creds.get("espn_s2"), creds.get("swid"), creds.get("sleeper_username")))
        return out

    def save_league(self, user_id: int, c: Connection) -> None:
        creds = {k: v for k, v in (("espn_s2", c.espn_s2), ("swid", c.swid), ("sleeper_username", c.sleeper_username))
                 if v}
        sealed = self.vault.seal(json.dumps(creds).encode(), self._league_label(user_id, c.key)) if creds else None
        self._q("INSERT INTO leagues (user_id, key, platform, sport, league_id, label, secret, added_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?) ON CONFLICT (user_id, key) DO UPDATE SET "
                "label = excluded.label, secret = excluded.secret",
                (user_id, c.key, c.platform.value, c.sport.value, c.league_id, c.label, sealed, time.time()))

    def remove_league(self, user_id: int, key: str) -> bool:
        with self._lock, self._db:
            self._db.execute("DELETE FROM gm_notes WHERE user_id = ? AND league_key = ?", (user_id, key))
            self._db.execute("DELETE FROM live_points WHERE user_id = ? AND league_key = ?", (user_id, key))
            return self._db.execute("DELETE FROM leagues WHERE user_id = ? AND key = ?", (user_id, key)).rowcount > 0

    # --- Game day: the chance to win over the week's games (web.live) ---

    def add_live_point(self, user_id: int, league_key: str, team_id: str, week: int, at: float, win: float,
                       mine: float, theirs: float) -> None:
        with self._lock, self._db:
            self._db.execute("INSERT INTO live_points (user_id, league_key, team_id, week, at, win, mine, theirs) "
                             "VALUES (?, ?, ?, ?, ?, ?, ?, ?)", (user_id, league_key, team_id, week, at, win, mine, theirs))
            self._db.execute(
                "DELETE FROM live_points WHERE rowid IN (SELECT rowid FROM live_points WHERE user_id = ? AND "
                "league_key = ? AND team_id = ? AND week = ? ORDER BY at DESC LIMIT -1 OFFSET ?)",
                (user_id, league_key, team_id, week, LIVE_POINTS_KEPT))

    def live_points(self, user_id: int, league_key: str, team_id: str, week: int) -> list[dict]:
        """Oldest first."""
        rows = self._q("SELECT at, win, mine, theirs FROM live_points WHERE user_id = ? AND league_key = ? AND "
                       "team_id = ? AND week = ? ORDER BY at", (user_id, league_key, team_id, week))
        return [dict(r) for r in rows]

    # --- Your GM's notes: weekly plans and alerts (web.gm) ---

    def add_note(self, user_id: int, league_key: str, team_id: str, kind: str, week: int, dedupe: str,
                 body: dict, replace: bool = False) -> bool:
        """Keep a note; one with the same `dedupe` is kept as it was (an alert already sent), or replaced
        when `replace` (a plan made again). True if it was saved. Only the newest NOTES_KEPT of a kind stay."""
        verb = "INSERT OR REPLACE" if replace else "INSERT OR IGNORE"
        with self._lock, self._db:
            saved = self._db.execute(
                f"{verb} INTO gm_notes (user_id, league_key, team_id, kind, week, dedupe, at, body) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (user_id, league_key, team_id, kind, week, dedupe, time.time(), json.dumps(body))).rowcount > 0
            self._db.execute(
                "DELETE FROM gm_notes WHERE user_id = ? AND league_key = ? AND team_id = ? AND kind = ? AND id NOT IN "
                "(SELECT id FROM gm_notes WHERE user_id = ? AND league_key = ? AND team_id = ? AND kind = ? "
                "ORDER BY at DESC, id DESC LIMIT ?)",
                (user_id, league_key, team_id, kind) * 2 + (NOTES_KEPT,))
        return saved

    def notes(self, user_id: int, league_key: str, team_id: str, kind: str, limit: int = 20) -> list[dict]:
        """Newest first: each note's body, with its id, week, time and whether it was seen."""
        rows = self._q("SELECT id, week, at, body, seen FROM gm_notes WHERE user_id = ? AND league_key = ? "
                       "AND team_id = ? AND kind = ? ORDER BY at DESC, id DESC LIMIT ?",
                       (user_id, league_key, team_id, kind, limit))
        return [{**json.loads(r["body"]), "id": r["id"], "week": r["week"], "at": r["at"], "seen": bool(r["seen"])}
                for r in rows]

    def mark_seen(self, user_id: int, league_key: str, team_id: str, kind: str) -> None:
        self._q("UPDATE gm_notes SET seen = 1 WHERE user_id = ? AND league_key = ? AND team_id = ? AND kind = ?",
                (user_id, league_key, team_id, kind))

    # --- Daily allowances (chat questions, injury-news searches) ---

    def used(self, user_id: int, kind: str, day: str | None = None) -> int:
        """How many of `kind` the account has used on `day` (today by default, the server's date)."""
        rows = self._q("SELECT n FROM usage WHERE user_id = ? AND kind = ? AND day = ?",
                       (user_id, kind, day or _today()))
        return rows[0]["n"] if rows else 0

    def take(self, user_id: int, kind: str, limit: int, n: int = 1, day: str | None = None) -> bool:
        """Count `n` more of today's `kind` for the account, if that stays within `limit`. Checking and
        counting happen together, so two requests at once can't both slip under the limit."""
        day = day or _today()
        with self._lock, self._db:
            row = self._db.execute("SELECT n FROM usage WHERE user_id = ? AND kind = ? AND day = ?",
                                   (user_id, kind, day)).fetchone()
            if (row["n"] if row else 0) + n > limit:
                return False
            self._db.execute("INSERT INTO usage (user_id, kind, day, n) VALUES (?, ?, ?, ?) "
                             "ON CONFLICT (user_id, kind, day) DO UPDATE SET n = n + excluded.n",
                             (user_id, kind, day, n))
            oldest = time.strftime("%Y-%m-%d", time.localtime(time.time() - USAGE_DAYS * 86400))
            self._db.execute("DELETE FROM usage WHERE day < ?", (oldest,))
        return True

    def give_back(self, user_id: int, kind: str, n: int = 1, day: str | None = None) -> None:
        """Undo a take that didn't get used (the question failed before it was answered)."""
        self._q("UPDATE usage SET n = MAX(n - ?, 0) WHERE user_id = ? AND kind = ? AND day = ?",
                (n, user_id, kind, day or _today()))

    # --- Other saved logins (Yahoo's tokens) ---

    def get_secret(self, user_id: int, name: str) -> dict | None:
        rows = self._q("SELECT secret FROM secrets WHERE user_id = ? AND name = ?", (user_id, name))
        if not rows:
            return None
        try:
            return json.loads(self.vault.open(rows[0]["secret"], f"user:{user_id}|{name}"))
        except VaultError as e:
            log.warning("Can't open the saved %s login for an account: %s", name, e)
            return None

    def set_secret(self, user_id: int, name: str, value: dict) -> None:
        sealed = self.vault.seal(json.dumps(value).encode(), f"user:{user_id}|{name}")
        self._q("INSERT INTO secrets (user_id, name, secret) VALUES (?, ?, ?) "
                "ON CONFLICT (user_id, name) DO UPDATE SET secret = excluded.secret", (user_id, name, sealed))

    def delete_secret(self, user_id: int, name: str) -> None:
        self._q("DELETE FROM secrets WHERE user_id = ? AND name = ?", (user_id, name))

    def yahoo_tokens(self, user_id: int) -> YahooTokens:
        return YahooTokens(self, user_id)

    # --- Moving in the plain-text file from before accounts ---

    def import_legacy(self, user_id: int, path: Path) -> int:
        """Move leagues from the old plain-text connections file into this account, sealed, then
        delete the file. Returns how many leagues moved. The file stays if anything goes wrong."""
        from fantasygm.web import connections

        if not path.exists():
            return 0
        old = connections.load(path)
        for c in old:
            self.save_league(user_id, c)
        saved = {c.key: c for c in self.leagues(user_id)}
        if any(saved.get(c.key) != c for c in old):
            log.warning("Moving %s into the account didn't check out; it was left in place.", path)
            return 0
        path.unlink()
        return len(old)
