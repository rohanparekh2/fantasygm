"""In-memory state for the web app: loaded leagues, cached baseline simulations, background jobs.

One process serves one user, so this keeps everything in memory. Each league
has a lock: the sport modules cache values as they go, so work on one league
runs one request at a time.
"""

from __future__ import annotations

import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Callable

from tradesim.config import Settings, load_settings
from tradesim.engine import SampleCache, SeasonOutlook, simulate_season
from tradesim.models import League, Platform, Sport
from tradesim.sports import SportModule

Builder = Callable[[bool], tuple[League, SportModule]]  # refresh -> (league, sport)


@dataclass(frozen=True)
class Source:
    key: str
    label: str
    sport: Sport
    platform: Platform
    demo: bool
    build: Builder


@dataclass
class LoadedLeague:
    source: Source
    league: League
    sport: SportModule
    loaded_at: float = field(default_factory=time.time)
    lock: threading.RLock = field(default_factory=threading.RLock)
    _baselines: dict[tuple[int, int], tuple[SeasonOutlook, SampleCache]] = field(default_factory=dict)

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
    from tradesim.demo import demo_basketball, demo_football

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


def _platform_builder(platform: Platform, sport: Sport, settings: Settings) -> Builder:
    def build(refresh: bool) -> tuple[League, SportModule]:
        from tradesim.loader import load
        return load(sport, platform, refresh=refresh, settings=settings, interactive=False)
    return build


class Store:
    def __init__(self, sources: list[Source] | None = None, settings: Settings | None = None):
        self.settings = settings or load_settings()
        self.sources = {s.key: s for s in (sources if sources is not None else default_sources(self.settings))}
        self.leagues: dict[str, LoadedLeague] = {}
        self.jobs: dict[str, Job] = {}
        self._load_locks: dict[str, threading.Lock] = {k: threading.Lock() for k in self.sources}
        self._executor = ThreadPoolExecutor(max_workers=2)

    def get(self, key: str, refresh: bool = False) -> LoadedLeague:
        source = self.sources.get(key)
        if source is None:
            raise KeyError(key)
        with self._load_locks[key]:
            if refresh or key not in self.leagues:
                league, sport = source.build(refresh)
                self.leagues[key] = LoadedLeague(source, league, sport)
            return self.leagues[key]

    def start_job(self, work: Callable[[Job], Any]) -> Job:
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

        self._executor.submit(run)
        return job

    def _prune_jobs(self, keep_seconds: float = 3600) -> None:
        cutoff = time.time() - keep_seconds
        for jid in [j.id for j in self.jobs.values() if j.started_at < cutoff and j.status != "running"]:
            del self.jobs[jid]
