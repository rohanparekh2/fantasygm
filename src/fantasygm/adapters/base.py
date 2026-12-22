"""The interface every fantasy platform implements, plus helpers they share."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Iterator

from fantasygm.models import League, LiveWeek, Platform, Sport
from fantasygm.sports.football import FootballProjections


class NeedsLogin(Exception):
    """The platform needs the user to authorize this app first: open `url`, then submit the code it shows."""

    def __init__(self, platform: Platform, url: str):
        super().__init__(f"{platform.value} needs you to log in: {url}")
        self.platform = platform
        self.url = url


class PlatformAdapter(ABC):
    platform: Platform

    @abstractmethod
    def load_league(self, league_id: str, sport: Sport, season: int | None = None) -> League:
        """Fetch a league and convert it to the shared model.

        Must fill in: scoring settings and lineup slots, teams and rosters
        (player ids, positions and availability; see fantasygm.models), the
        full regular-season schedule, current records, current week, playoff
        settings, and where possible week dates, free agents and my team.
        """

    def live_week(self, league_id: str, season: int, week: int) -> LiveWeek:
        """Football game day: every team's lineup as set and each player's points so far this week,
        games in progress included. One cheap request, so it can be read every minute."""
        raise NotImplementedError(f"live scores from {self.platform.value} aren't supported yet")

    def football_projections(self, league: League) -> FootballProjections:
        """Projections the platform provides for the league loaded last, if it has any."""
        raise NotImplementedError(f"{self.platform.value} does not provide football projections yet")


# Platform injury statuses, normalized to upper case, and how many weeks a
# player with that status is assumed to miss (counting the current week).
# Without return dates these are rough. TODO: use news / expected return dates.
WEEKS_OUT = {
    "O": 1, "OUT": 1, "INJ": 1, "SUSP": 1, "SUSPENSION": 1, "SUSPENDED": 1,
    "IR": 4, "INJURY_RESERVE": 4, "PUP-R": 4, "NFI-R": 4, "IR-R": 4, "PUP": 4, "NFI": 4, "SUS": 1,
}
INJURED_SLOTS = {"IL": 2, "IL+": 2, "IR": 4}


def in_injured_slot(slot: str | None) -> bool:
    """Whether a roster slot is an injury slot (IR, IL, IL+), which doesn't count toward the roster limit."""
    return (slot or "") in INJURED_SLOTS


def out_until_week(status: str | None, slot: str | None, current_week: int) -> int | None:
    """First week the player is expected to play again, or None if available now."""
    weeks = max(WEEKS_OUT.get((status or "").upper(), 0), INJURED_SLOTS.get(slot or "", 0))
    return current_week + weeks if weeks else None


def find_key(obj: Any, key: str) -> Iterator[Any]:
    """Every value stored under `key`, anywhere in nested dicts and lists, in document order."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k == key:
                yield v
            yield from find_key(v, key)
    elif isinstance(obj, list):
        for item in obj:
            yield from find_key(item, key)
