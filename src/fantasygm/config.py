"""Settings from environment variables / .env (see .env.example)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

from dotenv import load_dotenv

from fantasygm.models import Platform, Sport

class ConfigError(Exception):
    """Missing or invalid setup (credentials, league ids). The message says how to fix it."""


LEAGUE_CODES = {Sport.BASKETBALL: "NBA", Sport.FOOTBALL: "NFL"}


@dataclass(frozen=True)
class Settings:
    yahoo_consumer_key: str | None
    yahoo_consumer_secret: str | None
    espn_s2: str | None
    espn_swid: str | None
    sleeper_username: str | None = None
    football_projections: str = "blend"  # ESPN football: "blend" (model + ESPN), "model" or "espn"
    # Set for a league saved in an account: whose copy of the league this is (the on-disk cache keeps
    # each account's copy apart, so one person's private league never answers for another's) ...
    cache_tag: str = ""
    # ... and where that account's Yahoo login lives (web.accounts.YahooTokens), instead of the token file.
    yahoo_tokens: Any = None

    @staticmethod
    def league_id(platform: Platform, sport: Sport) -> str | None:
        """e.g. YAHOO_NBA_LEAGUE_ID or ESPN_NFL_LEAGUE_ID."""
        return os.getenv(f"{platform.value.upper()}_{LEAGUE_CODES[sport]}_LEAGUE_ID") or None


def load_settings() -> Settings:
    load_dotenv()
    return Settings(
        yahoo_consumer_key=os.getenv("YAHOO_CONSUMER_KEY") or None,
        yahoo_consumer_secret=os.getenv("YAHOO_CONSUMER_SECRET") or None,
        espn_s2=os.getenv("ESPN_S2") or None,
        espn_swid=os.getenv("ESPN_SWID") or None,
        sleeper_username=os.getenv("SLEEPER_USERNAME") or None,
        football_projections=(os.getenv("FOOTBALL_PROJECTIONS") or "blend").lower(),
    )
