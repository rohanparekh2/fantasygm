"""In-memory state for the web app: loaded leagues, cached baseline simulations, background jobs.

Demo leagues are everyone's; a league connected in the app belongs to the account that saved it
(web.accounts), and each account gets its own loaded copy, read with its own login. Each league
has a lock: the sport modules cache values as they go, so work on one league runs one request at
a time.
"""

from __future__ import annotations

import logging
import os
import secrets
import threading
import time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from typing import Any, Callable

from fantasygm.config import Settings, load_settings
from fantasygm.engine import SampleCache, SeasonOutlook, simulate_season
from fantasygm.engine.search import Candidate, screen_trades
from fantasygm.models import League, Platform, Player, Sport
from fantasygm.sports import SportModule

Builder = Callable[[bool], tuple[League, SportModule]]  # refresh -> (league, sport)
INSTALL_OWNER = 1  # the first account made on this install

log = logging.getLogger(__name__)
MAX_UPDATES = 50
MAX_CARDS = 200


@dataclass(frozen=True)
class PlayerUpdate:
    """A change in a player's status or NFL/NBA team between two loads of a league."""

    at: float
    player_id: str
    name: str
    team_id: str | None  # fantasy team, None for a free agent
    pro_team: str | None
    before: str  # e.g. "Healthy", "Questionable", "Out", "IR"
    after: str
    kind: str = "status"  # "status" or "team" (traded, signed or released)


def status_label(p: Player) -> str:
    s = (p.injury_status or "").strip()
    if not s or s.upper() in ("ACTIVE", "NORMAL", "NA", "HEALTHY"):
        return "Healthy"
    return {"O": "Out", "OUT": "Out", "Q": "Questionable", "D": "Doubtful", "DTD": "Day-to-day",
            "GTD": "Game-time decision", "INJURY_RESERVE": "IR", "SUS": "Suspended", "SUSP": "Suspended",
            "SUSPENSION": "Suspended"}.get(s.upper(), s.title() if s.isupper() and len(s) > 3 else s)


def player_updates(old: League, new: League, at: float | None = None) -> list[PlayerUpdate]:
    """Status and team changes for players in both versions of the league (rostered or free agents)."""
    at = at or time.time()
    before = {p.id: p for p in old.all_players}
    owner = {p.id: t.id for t in new.teams for p in t.roster}
    out = []
    for p in new.all_players:
        q = before.get(p.id)
        if q is None:
            continue
        if status_label(q) != status_label(p):
            out.append(PlayerUpdate(at, p.id, p.name, owner.get(p.id), p.pro_team, status_label(q), status_label(p)))
        if (q.pro_team or "") != (p.pro_team or ""):
            out.append(PlayerUpdate(at, p.id, p.name, owner.get(p.id), p.pro_team, q.pro_team or "No team",
                                    p.pro_team or "No team", "team"))
    return out


@dataclass(frozen=True)
class Source:
    key: str
    label: str
    sport: Sport
    platform: Platform
    demo: bool
    build: Builder
    connection: Any = None  # a web.connections.Connection, for leagues connected in the app
    owner: int | None = None  # the account it belongs to; None: everyone's (the demo leagues)
    live: Callable[[int, int], Any] | None = None  # football: (season, week) -> LiveWeek, for game day


@dataclass
class LoadedLeague:
    source: Source
    league: League
    sport: SportModule
    loaded_at: float = field(default_factory=time.time)
    updates: list[PlayerUpdate] = field(default_factory=list)  # newest first, across reloads
    lock: threading.RLock = field(default_factory=threading.RLock)
    _baselines: dict[tuple[int, int], tuple[SeasonOutlook, SampleCache]] = field(default_factory=dict)
    _screens: dict[tuple, list[Candidate]] = field(default_factory=dict)
    _screening: dict[tuple, threading.Lock] = field(default_factory=dict)
    # Each simulated trade's impacts, so a search the page or the chat already ran costs nothing again.
    trade_impacts: dict = field(default_factory=dict)

    def screen(self, me: str, max_players: int, partner: str | None = None) -> list[Candidate]:
        """The trade screen for my team (find_trades' first, slowest stage), worked out once per load.
        A search with one partner uses the whole-league screen when there is one. A second search
        for a screen that's being worked out waits for it rather than starting again. Don't call it
        holding `lock`: the screen takes the lock a piece at a time."""
        full = (me, max_players, None)
        if full in self._screens:
            return self._screens[full]
        key = (me, max_players, partner)
        gate = self._screening.setdefault(key, threading.Lock())
        with gate:
            if full in self._screens:
                return self._screens[full]
            if key not in self._screens:
                if len(self._screens) >= 8:
                    self._screens.pop(next(iter(self._screens)))
                self._screens[key] = screen_trades(
                    self.league, self.sport, me, max_players_per_side=max_players,
                    partner_ids=[partner] if partner else None, lock=self.lock,
                )
            return self._screens[key]

    def baseline(self, n_sims: int, seed: int = 0) -> tuple[SeasonOutlook, SampleCache]:
        """The no-trade simulation, with its frozen sample cache so trades only resimulate two teams."""
        with self.lock:
            key = (n_sims, seed)
            if key not in self._baselines:
                if len(self._baselines) >= 2:
                    self._baselines.pop(next(iter(self._baselines)))
                cache = SampleCache()
                outlook = simulate_season(self.league, self.sport, n_sims, seed, cache)
                cache.freeze()
                self._baselines[key] = (outlook, cache)
            return self._baselines[key]


@dataclass
class Job:
    id: str
    status: str = "running"  # running | done | error
    stage: str = "starting"
    progress: int = 0
    total: int = 0
    result: Any = None
    error: str | None = None
    started_at: float = field(default_factory=time.time)
    owner: int | None = None  # the account that started it: only it can read the result


def default_sources(settings: Settings | None = None) -> list[Source]:
    from fantasygm.demo import demo_basketball, demo_football

    sources = [
        Source("demo-basketball", "Demo 9-cat league (real NBA players)", Sport.BASKETBALL, Platform.FAKE, True,
               lambda refresh: demo_basketball()),
        Source("demo-football", "Demo football league", Sport.FOOTBALL, Platform.FAKE, True,
               lambda refresh: demo_football()),
    ]
    settings = settings or load_settings()
    names = {Platform.YAHOO: "Yahoo", Platform.ESPN: "ESPN", Platform.SLEEPER: "Sleeper"}
    for platform in names:
        for sport in (Sport.BASKETBALL, Sport.FOOTBALL):
            if settings.league_id(platform, sport):
                # Leagues set in .env are the install's own: they show for its first account only.
                sources.append(Source(
                    f"{platform.value}-{sport.value}",
                    f"My {names[platform]} {sport.value} league",
                    sport, platform, False, _platform_builder(platform, sport, settings), owner=INSTALL_OWNER,
                    live=_platform_live(platform, sport, settings),
                ))
    return sources


def _platform_builder(platform: Platform, sport: Sport, settings: Settings, league_id: str | None = None) -> Builder:
    def build(refresh: bool) -> tuple[League, SportModule]:
        from fantasygm.loader import load
        return load(sport, platform, league_id=league_id, refresh=refresh, settings=settings, interactive=False,
                    refresh_stats=False)
    return build


def _platform_live(platform: Platform, sport: Sport, settings: Settings, league_id: str | None = None):
    if sport is not Sport.FOOTBALL or platform not in (Platform.ESPN, Platform.SLEEPER):
        return None

    def live(season: int, week: int):
        from fantasygm.loader import live_week
        return live_week(platform, league_id or settings.league_id(platform, sport), season, week, settings)
    return live


class Store:
    def __init__(self, sources: list[Source] | None = None, settings: Settings | None = None,
                 accounts=None, legacy_path: Path | None = None):
        """With no `sources`, the demo leagues and any in .env, accounts in .fantasygm, and the old
        plain-text connections file moved into the first account made. With `sources` (tests),
        accounts live in memory unless given."""
        from fantasygm.web import connections
        from fantasygm.web.accounts import Accounts
        from fantasygm.web.vault import Vault, load_key

        self.settings = settings or load_settings()
        self.sources = {s.key: s for s in (sources if sources is not None else default_sources(self.settings))}
        if accounts is None:
            accounts = (Accounts(Vault(load_key())) if sources is None
                        else Accounts(Vault(secrets.token_bytes(32)), ":memory:"))
        self.accounts = accounts
        self.legacy_path = legacy_path or (connections.PATH if sources is None else None)
        self._user_sources: dict[int, dict[str, Source]] = {}
        self.leagues: dict[tuple[int | None, str], LoadedLeague] = {}
        self.jobs: dict[str, Job] = {}
        self._lock = threading.Lock()
        self._load_locks: dict[tuple[int | None, str], threading.Lock] = {}
        self._executor = ThreadPoolExecutor(max_workers=2)
        # Chat questions get their own workers, so they never wait behind a long trade search.
        self._chat_executor = ThreadPoolExecutor(max_workers=2)
        self.cards: dict[str, tuple[dict, dict]] = {}  # card id -> (trade result, context), newest last
        # Told after a league reloads: (source, the copy before, the new copy, what changed). web.gm sets it.
        self.on_reload: Callable[[Source, LoadedLeague, LoadedLeague, list[PlayerUpdate]], None] | None = None

    def save_card(self, result: dict, context: dict) -> str:
        """Keep a trade result for its shareable card; returns the card's id. Only the last MAX_CARDS stay."""
        card_id = secrets.token_urlsafe(12)
        self.cards[card_id] = (result, context)
        while len(self.cards) > MAX_CARDS:
            self.cards.pop(next(iter(self.cards)))
        return card_id

    # --- Whose leagues ---

    def _connection_source(self, c, user_id: int) -> Source:
        """A league saved in an account, read with that account's login only: never the install's
        own .env cookies or Yahoo file, and cached on disk apart from other accounts' copies."""
        base = replace(self.settings, espn_s2=None, espn_swid=None, sleeper_username=None,
                       cache_tag=f"u{user_id}", yahoo_tokens=self.accounts.yahoo_tokens(user_id))
        own = c.settings(base)
        return Source(c.key, c.name(), c.sport, c.platform, False,
                      _platform_builder(c.platform, c.sport, own, c.league_id), connection=c, owner=user_id,
                      live=_platform_live(c.platform, c.sport, own, c.league_id))

    def user_sources(self, user_id: int | None) -> dict[str, Source]:
        if user_id is None:
            return {}
        with self._lock:
            if user_id not in self._user_sources:
                self._user_sources[user_id] = {
                    c.key: self._connection_source(c, user_id) for c in self.accounts.leagues(user_id)}
            return self._user_sources[user_id]

    def visible(self, user_id: int | None) -> list[Source]:
        """The leagues this account (None: someone not signed in) can open: theirs, then the demos."""
        install = [s for s in self.sources.values() if s.owner is None or s.owner == user_id]
        own = list(self.user_sources(user_id).values())
        return [s for s in install if not s.demo] + own + [s for s in install if s.demo]

    def source(self, key: str, user_id: int | None = None) -> Source:
        found = self.user_sources(user_id).get(key) or self.sources.get(key)
        if found is None or (found.owner is not None and found.owner != user_id):
            raise KeyError(key)
        return found

    def connect(self, user_id: int, c) -> Source:
        """Save a league to the account (replacing one with the same key)."""
        self.accounts.save_league(user_id, c)
        source = self._connection_source(c, user_id)
        self.user_sources(user_id)[source.key] = source
        self.leagues.pop((user_id, source.key), None)
        return source

    def disconnect(self, user_id: int, key: str) -> None:
        if not self.accounts.remove_league(user_id, key):
            raise KeyError(key)
        self.user_sources(user_id).pop(key, None)
        self.leagues.pop((user_id, key), None)

    def forget_user(self, user_id: int) -> None:
        """Drop a deleted account's leagues from memory."""
        with self._lock:
            self._user_sources.pop(user_id, None)
        for slot in [k for k in self.leagues if k[0] == user_id]:
            self.leagues.pop(slot, None)

    def move_in_legacy(self, user_id: int) -> int:
        """The first account made takes the leagues saved before accounts existed (sealed, and the
        plain-text file deleted). Returns how many moved."""
        if self.legacy_path is None or self.accounts.count() != 1:
            return 0
        moved = self.accounts.import_legacy(user_id, self.legacy_path)
        with self._lock:
            self._user_sources.pop(user_id, None)
        return moved

    def loaded(self, key: str, user_id: int | None = None) -> bool:
        return (self.source(key, user_id).owner, key) in self.leagues

    def get(self, key: str, refresh: bool = False, user_id: int | None = None) -> LoadedLeague:
        """The league as this account sees it: KeyError for one that isn't theirs (or doesn't exist)."""
        source = self.source(key, user_id)
        slot = (source.owner, key)
        with self._lock:
            gate = self._load_locks.setdefault(slot, threading.Lock())
        with gate:
            if refresh or slot not in self.leagues:
                league, sport = source.build(refresh)
                old = self.leagues.get(slot)
                fresh, updates = [], []
                if old is not None:
                    fresh = player_updates(old.league, league)
                    updates = (fresh + old.updates)[:MAX_UPDATES]
                self.leagues[slot] = LoadedLeague(source, league, sport, updates=updates)
                if old is not None and self.on_reload is not None:
                    try:
                        self.on_reload(source, old, self.leagues[slot], fresh)
                    except Exception as e:  # the league is loaded either way
                        log.warning("After reloading %s: %s", key, e)
            return self.leagues[slot]

    def start_auto_refresh(self, minutes: float) -> None:
        """Reload every open platform league every `minutes`, so injury news and live scores show up."""
        def loop() -> None:
            while True:
                time.sleep(minutes * 60)
                for (owner, key), ll in list(self.leagues.items()):
                    if ll.source.demo:
                        continue
                    try:
                        self.get(key, refresh=True, user_id=owner)
                    except Exception as e:  # keep serving the last good copy
                        log.warning("Auto-refresh of %s failed: %s", key, e)

        if minutes > 0:
            threading.Thread(target=loop, name="fantasygm-refresh", daemon=True).start()

    def check_news(self) -> int:
        """Look up injury news for the injured players on open football leagues' rosters (your own
        team's first), a few at a time, and reload a league whose players' outlook changed.
        Returns how many players were looked up."""
        from fantasygm.data import news

        if not news.enabled():
            return 0
        looked, desk = 0, news.desk()
        # Accounts take turns: the one with the fewest searches today goes first (each has a share
        # of the day's searches too, news.PER_ACCOUNT). A player looked up for one league counts for all.
        open_leagues = sorted(self.leagues.items(), key=lambda item: desk.used_by(str(item[0][0])))
        for (owner, key), ll in open_leagues:
            league = ll.league
            if ll.source.demo or league.sport is not Sport.FOOTBALL:
                continue
            teams = sorted(league.teams, key=lambda t: t.id != league.my_team_id)
            due = desk.due([p for t in teams for p in t.roster], league.current_week)[:news.BATCH * 2]
            if not due:
                continue
            looked += len(due)
            if desk.check(due, league.current_week, league.season, account=str(owner)):
                try:
                    self.get(key, refresh=True, user_id=owner)
                except Exception as e:  # keep serving the last good copy
                    log.warning("Reloading %s after injury news failed: %s", key, e)
        return looked

    def start_news_checks(self, minutes: float = 5) -> None:
        """check_news now and then: each player is looked up at most every news.FRESH_HOURS."""
        from fantasygm.data import news

        if minutes <= 0 or not news.enabled():
            return

        def loop() -> None:
            time.sleep(30)  # let the first league load
            while True:
                try:
                    self.check_news()
                except Exception as e:
                    log.warning("Injury news check failed: %s", e)
                time.sleep(minutes * 60)

        threading.Thread(target=loop, name="fantasygm-news", daemon=True).start()

    def start_job(self, work: Callable[[Job], Any], chat: bool = False, owner: int | None = None) -> Job:
        job = Job(secrets.token_urlsafe(12), owner=owner)
        self.jobs[job.id] = job
        self._prune_jobs()

        def run() -> None:
            try:
                job.result = work(job)
                job.status = "done"
            except Exception as e:  # reported to the page through the job
                job.error = f"{type(e).__name__}: {e}"
                job.status = "error"

        (self._chat_executor if chat else self._executor).submit(run)
        return job

    def _prune_jobs(self, keep_seconds: float = 3600) -> None:
        cutoff = time.time() - keep_seconds
        for jid in [j.id for j in self.jobs.values() if j.started_at < cutoff and j.status != "running"]:
            del self.jobs[jid]
