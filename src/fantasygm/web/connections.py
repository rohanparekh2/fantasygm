"""Leagues connected from the web app, saved between runs.

Each connection is a platform, sport and league id, plus whatever that platform needs to read the
league: ESPN's espn_s2 and SWID cookies for a private league, a Sleeper username to pick out your
team. Yahoo reads with the app's own login (YAHOO_CONSUMER_KEY in .env and the login page).

Saved as plain JSON in .fantasygm/connections.json (git-ignored, readable only by you). That's fine
for an app that runs on your own machine; a hosted version needs per-user accounts and encrypted
secrets instead (see README, "Connecting leagues").
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import asdict, dataclass, replace
from pathlib import Path

from fantasygm.config import Settings
from fantasygm.models import Platform, Sport

PATH = Path(".fantasygm/connections.json")
SUPPORTED = {
    Platform.SLEEPER: (Sport.FOOTBALL,),
    Platform.ESPN: (Sport.FOOTBALL, Sport.BASKETBALL),
    Platform.YAHOO: (Sport.FOOTBALL, Sport.BASKETBALL),
}
NAMES = {Platform.YAHOO: "Yahoo", Platform.ESPN: "ESPN", Platform.SLEEPER: "Sleeper"}


@dataclass(frozen=True)
class Connection:
    platform: Platform
    sport: Sport
    league_id: str
    label: str = ""
    espn_s2: str | None = None
    swid: str | None = None
    sleeper_username: str | None = None

    @property
    def key(self) -> str:
        return f"{self.platform.value}-{self.sport.value}-{self.league_id}"

    def name(self) -> str:
        return self.label or f"{NAMES[self.platform]} {self.sport.value} league {self.league_id}"

    def settings(self, base: Settings) -> Settings:
        """The app's settings with this league's own credentials."""
        if self.platform is Platform.ESPN:
            return replace(base, espn_s2=self.espn_s2 or base.espn_s2, espn_swid=self.swid or base.espn_swid)
        if self.platform is Platform.SLEEPER:
            return replace(base, sleeper_username=self.sleeper_username or base.sleeper_username)
        return base


def validate(c: Connection) -> Connection:
    """Clean up what was typed, or raise ValueError saying what's wrong."""
    if c.sport not in SUPPORTED.get(c.platform, ()):
        raise ValueError(f"{NAMES.get(c.platform, c.platform.value)} {c.sport.value} leagues aren't supported.")
    league_id = c.league_id.strip()
    found = re.search(r"leagueId=(\d+)", league_id) or re.search(r"/leagues?/(\d+)", league_id)
    if found:  # a pasted league URL
        league_id = found.group(1)
    if not re.fullmatch(r"[0-9A-Za-z.]+", league_id or ""):
        raise ValueError("League id: the number in your league's URL.")
    swid = (c.swid or "").strip() or None
    if swid and not swid.startswith("{"):
        swid = "{" + swid.strip("{}") + "}"  # ESPN's SWID cookie keeps its braces
    s2 = (c.espn_s2 or "").strip() or None
    if c.platform is Platform.ESPN and bool(s2) != bool(swid):
        raise ValueError("For a private ESPN league, give both espn_s2 and SWID (or neither, for a public one).")
    return replace(c, league_id=league_id, label=c.label.strip(), espn_s2=s2, swid=swid,
                   sleeper_username=(c.sleeper_username or "").strip() or None)


def load(path: Path = PATH) -> list[Connection]:
    if not path.exists():
        return []
    rows = json.loads(path.read_text())
    return [Connection(**{**r, "platform": Platform(r["platform"]), "sport": Sport(r["sport"])}) for r in rows]


def save(connections: list[Connection], path: Path = PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [{**asdict(c), "platform": c.platform.value, "sport": c.sport.value} for c in connections]
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(rows, indent=2))
    os.chmod(tmp, 0o600)
    tmp.replace(path)


def sleeper_leagues(username: str, season: int) -> list[dict]:
    """A Sleeper user's NFL leagues for a season: [{id, name, teams}], from Sleeper's public API."""
    import requests

    api = "https://api.sleeper.app/v1"
    headers = {"User-Agent": "fantasygm"}
    user = requests.get(f"{api}/user/{username.strip()}", headers=headers, timeout=20)
    user.raise_for_status()
    if not user.json():
        raise ValueError(f"No Sleeper user named {username!r}.")
    leagues = requests.get(f"{api}/user/{user.json()['user_id']}/leagues/nfl/{season}", headers=headers, timeout=20)
    leagues.raise_for_status()
    return [{"id": lg["league_id"], "name": lg.get("name") or lg["league_id"], "teams": lg.get("total_rosters")}
            for lg in leagues.json() or []]
