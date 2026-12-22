"""NFL games right now, from ESPN's public scoreboard: for game day, which games have kicked off,
how much of each is left, and the score.

The fantasy platforms say what each player has scored so far, but not how far along his game is;
the live win probability needs that to know how much of his projection is still to come. Teams
are keyed by nflverse code (data.nfl.nflverse_team), so any platform's abbreviations match.
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone

from fantasygm.data.nfl import nflverse_team

log = logging.getLogger(__name__)

SCOREBOARD = "https://site.api.espn.com/apis/site/v2/sports/football/nfl/scoreboard"
QUARTER = 15 * 60
GAME = 4 * QUARTER
OVERTIME_LEFT = 0.02  # an overtime period: a few plays left, at most
LIVE_SECONDS = 60  # a scoreboard with a game on is read again after this long
IDLE_SECONDS = 15 * 60  # and one with none on


@dataclass(frozen=True)
class NflGame:
    team: str  # nflverse code
    opponent: str
    home: bool
    kickoff: datetime  # UTC
    state: str  # "pre" (not started), "in" (being played) or "post" (over)
    left: float  # share of the game still to play: 1 before kickoff, 0 once it's over
    detail: str  # "Q3 4:12", "Halftime", "Final", or the kickoff time
    score: int | None = None
    opponent_score: int | None = None

    @property
    def line(self) -> str:
        """The game in a few words: "KC 17-10 DEN · Q3 4:12", or "KC vs DEN" before kickoff."""
        if self.state == "pre":
            return f"{self.team} {'vs' if self.home else '@'} {self.opponent}"
        return f"{self.team} {self.score}-{self.opponent_score} {self.opponent} · {self.detail}"


def share_left(state: str, period: int, clock: float, name: str = "") -> float:
    """How much of a game is still to play, from its quarter and clock."""
    if state == "pre":
        return 1.0
    if state == "post":
        return 0.0
    if name == "STATUS_HALFTIME":
        return 0.5
    if period > 4:
        return OVERTIME_LEFT
    period = max(period, 1)
    return max(0.0, min(1.0, ((4 - period) * QUARTER + max(clock, 0.0)) / GAME))


def parse_scoreboard(data: dict) -> dict[str, NflGame]:
    """ESPN's scoreboard JSON -> each team's game (both teams of every game)."""
    out: dict[str, NflGame] = {}
    for event in data.get("events") or []:
        try:
            comp = event["competitions"][0]
            status = comp.get("status") or event.get("status") or {}
            kind = status.get("type") or {}
            state = kind.get("state", "pre")
            sides = comp["competitors"]
            if len(sides) != 2:
                continue
            kickoff = datetime.fromisoformat(event["date"].replace("Z", "+00:00"))
            left = share_left(state, int(status.get("period") or 0), float(status.get("clock") or 0.0), kind.get("name", ""))
            detail = kind.get("shortDetail") or kind.get("detail") or ""
            if state == "post":
                detail = "Final" + ("/OT" if int(status.get("period") or 0) > 4 else "")
            teams = [(nflverse_team(c["team"]["abbreviation"]), c.get("homeAway") == "home", c.get("score")) for c in sides]
            for (team, home, score), (opp, _, opp_score) in ((teams[0], teams[1]), (teams[1], teams[0])):
                if not team or not opp:
                    continue
                out[team] = NflGame(team, opp, home, kickoff, state, left, detail,
                                    None if state == "pre" or score in (None, "") else int(score),
                                    None if state == "pre" or opp_score in (None, "") else int(opp_score))
        except (KeyError, IndexError, TypeError, ValueError) as e:
            log.debug("Skipping a scoreboard event: %s", e)
    return out


def game_window(games: dict[str, NflGame], now: datetime | None = None, before: float = 3 * 3600) -> bool:
    """Whether it's game time: a game is on, or one kicks off within `before` seconds."""
    now = now or datetime.now(timezone.utc)
    return any(g.state == "in" or (g.state == "pre" and 0 <= (g.kickoff - now).total_seconds() <= before)
               for g in games.values())


class Scoreboard:
    """The week's games, read from ESPN at most every LIVE_SECONDS while one is on (IDLE_SECONDS
    otherwise). Shared by every league: the NFL week is the same for all of them."""

    def __init__(self, http=None):
        self._http = http  # an httpx.Client; tests pass one with a mock transport
        self._cache: dict[tuple[int, int], tuple[float, dict[str, NflGame]]] = {}
        self._lock = threading.Lock()

    def games(self, season: int, week: int) -> dict[str, NflGame]:
        """Every team's game in the NFL regular-season week (football fantasy weeks are NFL weeks).
        Empty past the regular season, or when ESPN can't be reached and nothing was read before."""
        if week < 1 or week > 18:
            return {}
        key = (season, week)
        with self._lock:
            found = self._cache.get(key)
            if found is not None:
                at, games = found
                fresh = LIVE_SECONDS if any(g.state == "in" for g in games.values()) or game_window(games, before=600) \
                    else IDLE_SECONDS
                if time.time() - at < fresh:
                    return games
        try:
            games = parse_scoreboard(self._get({"week": week, "seasontype": 2, "dates": season}))
        except Exception as e:  # keep the last good copy
            log.warning("Couldn't read the NFL scoreboard: %s", e)
            return found[1] if found else {}
        with self._lock:
            self._cache[key] = (time.time(), games)
        return games

    def _get(self, params: dict) -> dict:
        import httpx

        client = self._http or httpx.Client(timeout=20, headers={"User-Agent": "fantasygm"})
        r = client.get(SCOREBOARD, params=params)
        r.raise_for_status()
        return r.json()


_board: Scoreboard | None = None


def scoreboard() -> Scoreboard:
    global _board
    if _board is None:
        _board = Scoreboard()
    return _board
