"""Load a league from its platform and pair it with the right sport module and projections."""

from __future__ import annotations

import logging
import pickle
import time
from dataclasses import fields
from datetime import date
from pathlib import Path

from fantasygm.adapters.base import PlatformAdapter
from fantasygm.config import ConfigError, Settings, load_settings
from fantasygm.models import League, LeagueRules, LiveWeek, Platform, Sport
from fantasygm.sports import BasketballModule, FootballModule, SportModule

log = logging.getLogger(__name__)

DEFAULT_PLATFORM = {Sport.BASKETBALL: Platform.YAHOO, Sport.FOOTBALL: Platform.ESPN}
CACHE_DIR = Path(".cache/leagues")
CACHE_HOURS = 6


def current_season(sport: Sport, today: date | None = None) -> int:
    """Start year of the season in progress (or most recently finished)."""
    today = today or date.today()
    first_month = 9 if sport is Sport.BASKETBALL else 8
    return today.year if today.month >= first_month else today.year - 1


def make_adapter(platform: Platform, settings: Settings, interactive: bool = True) -> PlatformAdapter:
    if platform is Platform.YAHOO:
        from fantasygm.adapters.yahoo import YahooAdapter
        if not (settings.yahoo_consumer_key and settings.yahoo_consumer_secret):
            raise ConfigError("Set YAHOO_CONSUMER_KEY and YAHOO_CONSUMER_SECRET in .env (see .env.example).")
        return YahooAdapter(settings.yahoo_consumer_key, settings.yahoo_consumer_secret, interactive=interactive,
                            token_store=settings.yahoo_tokens)
    if platform is Platform.ESPN:
        from fantasygm.adapters.espn import ESPNAdapter
        return ESPNAdapter(settings.espn_s2, settings.espn_swid, settings.football_projections)
    if platform is Platform.SLEEPER:
        from fantasygm.adapters.sleeper import SleeperAdapter
        return SleeperAdapter(settings.sleeper_username)
    raise ConfigError(f"platform {platform.value!r} is not supported yet")


def _load_cached(path: Path, refresh: bool):
    if refresh or not path.exists() or time.time() - path.stat().st_mtime > CACHE_HOURS * 3600:
        return None
    with path.open("rb") as f:
        cached = pickle.load(f)
    # A league cached before the model gained a field (its own, or its rules') is stale: load it again.
    league = cached[0]
    if not all(hasattr(league, f.name) for f in fields(League)) or not all(
            hasattr(league.rules, f.name) for f in fields(LeagueRules)):
        return None
    return cached


def load(
    sport: Sport,
    platform: Platform | None = None,
    league_id: str | None = None,
    season: int | None = None,
    refresh: bool = False,
    settings: Settings | None = None,
    interactive: bool = True,
    refresh_stats: bool | None = None,
) -> tuple[League, SportModule]:
    """Load a league and its projections. With interactive=False, a platform
    login raises NeedsLogin instead of prompting in the terminal."""
    settings = settings or load_settings()
    platform = platform or DEFAULT_PLATFORM[sport]
    league_id = league_id or settings.league_id(platform, sport)
    if not league_id:
        raise ConfigError(
            f"No league id: set {platform.value.upper()}_"
            f"{'NBA' if sport is Sport.BASKETBALL else 'NFL'}_LEAGUE_ID in .env."
        )
    season = season or current_season(sport)

    tag = f"{settings.cache_tag}-" if settings.cache_tag else ""
    path = CACHE_DIR / f"{tag}{platform.value}-{sport.value}-{league_id}-{season}.pkl"
    cached = _load_cached(path, refresh)
    if cached is None:
        adapter = make_adapter(platform, settings, interactive)
        league = adapter.load_league(league_id, sport, season)
        football = adapter.football_projections(league) if sport is Sport.FOOTBALL else None
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as f:
            pickle.dump((league, football), f)
    else:
        league, football = cached

    if sport is Sport.FOOTBALL:
        return league, FootballModule(football)

    from fantasygm.data.nba import NbaProjections
    refresh_stats = refresh if refresh_stats is None else refresh_stats  # NBA stats are cached for a day
    projections = NbaProjections(league.season, league.week_dates, refresh=refresh_stats).load()
    unmatched = projections.attach(league.all_players)
    rostered_unmatched = [p.name for p in unmatched if p not in league.free_agents]
    if rostered_unmatched:
        log.warning("No NBA stats found for: %s", ", ".join(rostered_unmatched))
    return league, BasketballModule(projections)


def live_week(platform: Platform, league_id: str, season: int, week: int, settings: Settings | None = None) -> LiveWeek:
    """Football game day: lineups as set and points so far, straight from the platform (never cached)."""
    settings = settings or load_settings()
    return make_adapter(platform, settings, interactive=False).live_week(league_id, season, week)
