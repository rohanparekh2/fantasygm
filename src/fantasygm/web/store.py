"""In-memory state for the web app: loaded leagues, cached baseline simulations, background jobs.

One process serves one user, so this keeps everything in memory. Each league
has a lock: the sport modules cache values as they go, so work on one league
runs one request at a time.
"""

from __future__ import annotations

import logging
import os
import threading
import time
import uuid
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Callable

from fantasygm.config import Settings, load_settings
from fantasygm.engine import SampleCache, SeasonOutlook, simulate_season
from fantasygm.engine.search import Candidate, screen_trades
from fantasygm.models import League, Platform, Player, Sport
from fantasygm.sports import SportModule

Builder = Callable[[bool], tuple[League, SportModule]]  # refresh -> (league, sport)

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
                sources.append(Source(
                    f"{platform.value}-{sport.value}",
                    f"My {names[platform]} {sport.value} league",
                    sport, platform, False, _platform_builder(platform, sport, settings),
                ))
    return sources


def _platform_builder(platform: Platform, sport: Sport, settings: Settings, league_id: str | None = None) -> Builder:
    def build(refresh: bool) -> tuple[League, SportModule]:
        from fantasygm.loader import load
        return load(sport, platform, league_id=league_id, refresh=refresh, settings=settings, interactive=False,
                    refresh_stats=False)
    return build


def connection_source(c, settings: Settings) -> Source:
    """A league connected in the app, read with its own credentials."""
    return Source(c.key, c.name(), c.sport, c.platform, False,
                  _platform_builder(c.platform, c.sport, c.settings(settings), c.league_id), connection=c)


class Store:
    def __init__(self, sources: list[Source] | None = None, settings: Settings | None = None,
                 connections_path: Path | None = None):
        from fantasygm.web import connections

        self.settings = settings or load_settings()
        self.sources = {s.key: s for s in (sources if sources is not None else default_sources(self.settings))}
        # Leagues connected in the app; with explicit sources (tests), only when a path is given too.
        self.connections_path = connections_path or (connections.PATH if sources is None else None)
        if self.connections_path is not None:
            for c in connections.load(self.connections_path):
                self.sources.setdefault(c.key, connection_source(c, self.settings))
        self.leagues: dict[str, LoadedLeague] = {}
        self.jobs: dict[str, Job] = {}
        self._load_locks: dict[str, threading.Lock] = {k: threading.Lock() for k in self.sources}
        self._executor = ThreadPoolExecutor(max_workers=2)
        # Chat questions get their own workers, so they never wait behind a long trade search.
        self._chat_executor = ThreadPoolExecutor(max_workers=2)
        self.cards: dict[str, tuple[dict, dict]] = {}  # card id -> (trade result, context), newest last

    def save_card(self, result: dict, context: dict) -> str:
        """Keep a trade result for its shareable card; returns the card's id. Only the last MAX_CARDS stay."""
        card_id = uuid.uuid4().hex[:12]
        self.cards[card_id] = (result, context)
        while len(self.cards) > MAX_CARDS:
            self.cards.pop(next(iter(self.cards)))
        return card_id

    def connect(self, c) -> Source:
        """Add a league connected in the app (replacing one with the same key) and save it."""
        source = connection_source(c, self.settings)
        self.sources[source.key] = source
        self._load_locks.setdefault(source.key, threading.Lock())
        self.leagues.pop(source.key, None)
        self._save_connections()
        return source

    def disconnect(self, key: str) -> None:
        source = self.sources.get(key)
        if source is None or source.connection is None:
            raise KeyError(key)
        del self.sources[key]
        self.leagues.pop(key, None)
        self._save_connections()

    def _save_connections(self) -> None:
        from fantasygm.web import connections

        if self.connections_path is not None:
            connections.save([s.connection for s in self.sources.values() if s.connection is not None],
                             self.connections_path)

    def get(self, key: str, refresh: bool = False) -> LoadedLeague:
        source = self.sources.get(key)
        if source is None:
            raise KeyError(key)
        with self._load_locks[key]:
            if refresh or key not in self.leagues:
                league, sport = source.build(refresh)
                old = self.leagues.get(key)
                updates = []
                if old is not None:
                    updates = (player_updates(old.league, league) + old.updates)[:MAX_UPDATES]
                self.leagues[key] = LoadedLeague(source, league, sport, updates=updates)
            return self.leagues[key]

    def start_auto_refresh(self, minutes: float) -> None:
        """Reload every open platform league every `minutes`, so injury news and live scores show up."""
        def loop() -> None:
            while True:
                time.sleep(minutes * 60)
                for key in list(self.leagues):
                    if self.sources[key].demo:
                        continue
                    try:
                        self.get(key, refresh=True)
                    except Exception as e:  # keep serving the last good copy
                        log.warning("Auto-refresh of %s failed: %s", key, e)

        if minutes > 0:
            threading.Thread(target=loop, name="fantasygm-refresh", daemon=True).start()

    def start_job(self, work: Callable[[Job], Any], chat: bool = False) -> Job:
        job = Job(uuid.uuid4().hex[:12])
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
