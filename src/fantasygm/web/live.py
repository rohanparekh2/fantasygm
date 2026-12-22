"""Game day in the web app: live scores read every minute while games are on, the chance to win
over the day, and alerts for lineup changes that are still possible.

Live scores come straight from the platform (Source.live: one small request) and the NFL scoreboard
(data.nflgames), apart from the league's full reload (Store.get), which stays every half hour.
Each look at a team's game adds a point to its chance-to-win line when something changed; signed-in
accounts' lines are kept in the accounts DB, so the line fills in while nobody is watching too.
"""

from __future__ import annotations

import logging
import threading
import time
from datetime import datetime, timedelta, timezone
from typing import Callable

from fantasygm.data.nfl import nflverse_team
from fantasygm.data.nflgames import NflGame, Scoreboard, game_window, scoreboard
from fantasygm.engine.live import LiveMatchup, live_matchup
from fantasygm.models import LiveWeek, Sport
from fantasygm.web import serialize
from fantasygm.web.store import LoadedLeague, Store

log = logging.getLogger(__name__)

LIVE_SECONDS = 60  # live scores are read again after this long while a game is on (or about to start)
IDLE_SECONDS = 10 * 60  # and otherwise
WATCH_MINUTES = 2  # the background look at signed-in accounts' games, during game windows
FIX_ALERT_HOURS = 3  # a lineup fix is sent as an alert once its deadline is this close
FIX_ALERT_MIN = 0.02  # and it's worth this much of the chance to win (or the player can't score)
POINT_MIN_SECONDS = 50  # at most one point on the line this often
POINT_MIN_CHANGE = 0.003  # unless the chance to win moved this much or a score changed


class LiveDesk:
    def __init__(self, store: Store, board: Scoreboard | None = None,
                 team_for: Callable[[LoadedLeague], str | None] | None = None):
        self.store = store
        self.board = board or scoreboard()
        self.team_for = team_for or (lambda ll: ll.league.my_team_id)
        self._live: dict[tuple, LiveWeek] = {}  # (owner, league key, week) -> the latest live scores
        self._errors: dict[tuple, str] = {}
        self._demo_lines: dict[tuple, list[dict]] = {}  # (league key, team, week) -> line, for the demos
        self._lock = threading.Lock()

    @staticmethod
    def supported(ll: LoadedLeague) -> bool:
        return ll.league.sport is Sport.FOOTBALL

    # Live scores

    def snapshot(self, ll: LoadedLeague) -> tuple[LiveWeek | None, dict[str, NflGame], str | None]:
        """(live scores, the week's NFL games, why live scores couldn't be read)."""
        league = ll.league
        if ll.source.demo:
            from fantasygm.demo import demo_live
            with ll.lock:
                live, games = demo_live(league, ll.sport)
            return live, games, None
        games = self.board.games(league.season, league.current_week)
        slot = (ll.source.owner, ll.source.key, league.current_week)
        with self._lock:
            live = self._live.get(slot)
        fresh = LIVE_SECONDS if game_window(games, before=15 * 60) else IDLE_SECONDS
        if ll.source.live is not None and (live is None or time.time() - live.fetched_at >= fresh):
            try:
                live = ll.source.live(league.season, league.current_week)
                live.fetched_at = live.fetched_at or time.time()
                with self._lock:
                    self._live[slot] = live
                    self._errors.pop(slot, None)
            except Exception as e:  # keep the last good copy; the page says live scores are behind
                log.warning("Live scores for %s failed: %s", ll.source.key, e)
                with self._lock:
                    self._errors[slot] = f"{type(e).__name__}: {e}"
        with self._lock:
            return live, games, self._errors.get(slot)

    def matchup(self, ll: LoadedLeague, team_id: str) -> tuple[LiveMatchup, LiveWeek | None, str | None]:
        live, games, error = self.snapshot(ll)
        with ll.lock:
            m = live_matchup(ll.league, ll.sport, team_id, games, live)
        if m.win is not None:
            self._record(ll, m)
        return m, live, error

    # The chance to win over the day

    def _record(self, ll: LoadedLeague, m: LiveMatchup) -> None:
        if ll.source.demo or ll.source.owner is None or m.status == "pre":
            return
        line = self.line(ll, m.team_id, m.week)
        mine, theirs = m.mine.points, m.theirs.points if m.theirs else 0.0
        now = time.time()
        if line:
            last = line[-1]
            same = abs(last["mine"] - mine) < 0.01 and abs(last["theirs"] - theirs) < 0.01
            if same and (abs(last["win"] - m.win) < POINT_MIN_CHANGE or now - last["at"] < POINT_MIN_SECONDS):
                return
        self.store.accounts.add_live_point(ll.source.owner, ll.source.key, m.team_id, m.week, now, m.win, mine, theirs)

    def line(self, ll: LoadedLeague, team_id: str, week: int) -> list[dict]:
        """The chance to win over the week, oldest first: {at, win, mine, theirs}."""
        if ll.source.demo:
            key = (ll.source.key, team_id, week)
            if key not in self._demo_lines:
                self._demo_lines[key] = demo_line(ll, team_id)
            return self._demo_lines[key]
        if ll.source.owner is None:
            return []
        return self.store.accounts.live_points(ll.source.owner, ll.source.key, team_id, week)

    def state(self, ll: LoadedLeague, team_id: str) -> dict:
        """Everything the game-day page shows."""
        if not self.supported(ll):
            return {"supported": False, "reason": "Game day is for football leagues for now."}
        m, live, error = self.matchup(ll, team_id)
        out = serialize.live_matchup(m, ll.sport, ll.league)
        on = m.on_now or (m.next_kickoff is not None
                          and (m.next_kickoff - datetime.now(timezone.utc)).total_seconds() < 15 * 60)
        return {"supported": True, **out, "platform": ll.league.platform.value,
                "updated_at": live.fetched_at if live else None, "error": error,
                "line": self.line(ll, team_id, m.week) if m.win is not None else [],
                "refresh_seconds": LIVE_SECONDS if on else 5 * 60}

    # Alerts, in the background

    def alerts_for(self, ll: LoadedLeague, m: LiveMatchup) -> list[dict]:
        """Lineup fixes whose deadline is close, and the final score."""
        league = ll.league
        out = []
        soon = datetime.now(timezone.utc) + timedelta(hours=FIX_ALERT_HOURS)
        for f in m.fixes:
            if f.deadline is not None and f.deadline > soon:
                continue
            dead = f.sit is None or any(s.player.id == f.sit.id and s.projection <= 0 for s in m.mine.starters)
            if f.win_change < FIX_ALERT_MIN and not dead:
                continue
            when = f" before {_clock(f.deadline)}" if f.deadline else ""
            title = f"Start {f.start.name}" + (f" over {f.sit.name}" if f.sit else f" at {f.slot}")
            out.append({
                "player": {"id": f.start.id, "name": f.start.name}, "kind": "lineup", "level": "act",
                "title": title, "tab": "live", "win": m.win, "news": None, "day": None, "before": None, "after": None,
                "text": f"{f.reason} It's worth {100 * f.win_change:+.1f} points on your chance to win. "
                        f"Make the change on {platform_name(league.platform.value)}{when}.",
                "dedupe": f"{m.week}:live-fix:{f.start.id}:{f.sit.id if f.sit else f.slot}",
            })
        if m.status == "final" and m.theirs is not None:
            a, b = m.mine.points, m.theirs.points
            name = league.team(m.theirs.team_id).name
            verb = "beat" if a > b else "lost to" if a < b else "tied"
            out.append({
                "player": None, "kind": "final", "level": "info", "tab": "live", "win": None, "news": None,
                "day": None, "before": None, "after": None,
                "title": f"Final: you {verb} {name}, {a:.1f}-{b:.1f}",
                "text": "Your game is over." if a == b else
                        ("Nice win." if a > b else "Tough one.") + " See how it swung on the Live tab.",
                "dedupe": f"{m.week}:live-final",
            })
        return out

    def watch_once(self) -> int:
        """Look at every open football league of a signed-in account during game windows: add to its
        chance-to-win line and send alerts. Returns how many games were looked at."""
        looked = 0
        for (owner, key), ll in list(self.store.leagues.items()):
            if owner is None or ll.source.demo or not self.supported(ll) or ll.source.live is None:
                continue
            games = self.board.games(ll.league.season, ll.league.current_week)
            if not game_window(games, before=FIX_ALERT_HOURS * 3600) and not _just_over(games):
                continue
            team = self.team_for(ll)
            if team is None:
                continue
            try:
                m, _, _ = self.matchup(ll, team)
                for a in self.alerts_for(ll, m):
                    self.store.accounts.add_note(owner, key, team, "alert", m.week, a.pop("dedupe"), a)
                looked += 1
            except Exception as e:
                log.warning("Game day for %s failed: %s", key, e)
        return looked

    def start_watching(self, minutes: float = WATCH_MINUTES) -> None:
        if minutes <= 0:
            return

        def loop() -> None:
            time.sleep(45)
            while True:
                try:
                    self.watch_once()
                except Exception as e:
                    log.warning("Watching game day failed: %s", e)
                time.sleep(minutes * 60)

        threading.Thread(target=loop, name="fantasygm-live", daemon=True).start()


PLATFORM_NAMES = {"espn": "ESPN", "sleeper": "Sleeper", "yahoo": "Yahoo"}


def platform_name(platform: str) -> str:
    return PLATFORM_NAMES.get(platform, "your platform")


def _just_over(games: dict[str, NflGame], hours: float = 1.0) -> bool:
    """A game ended in the last hour or so (kickoff 3-4 hours ago and it's over): time for the final score."""
    now = datetime.now(timezone.utc)
    return any(g.state == "post" and timedelta(hours=3) <= now - g.kickoff <= timedelta(hours=3 + hours)
               for g in games.values())


def _clock(d: datetime) -> str:
    local = d.astimezone()
    return local.strftime("%a %-I:%M %p")


def demo_line(ll: LoadedLeague, team_id: str, steps: int = 24) -> list[dict]:
    """The demo league's chance to win through the afternoon so far, replayed: at each moment, each
    game as far along as it was then and each player's points in proportion."""
    from dataclasses import replace

    from fantasygm.demo import demo_live

    with ll.lock:
        live, games = demo_live(ll.league, ll.sport)
        now = datetime.now(timezone.utc)
        start = min((g.kickoff for g in games.values()), default=now)
        out = []
        for i in range(steps + 1):
            t = start + (now - start) * i / steps
            then = {}
            for team, g in games.items():
                done_now = 1 - g.left
                if t < g.kickoff:
                    then[team] = replace(g, state="pre", left=1.0)
                    continue
                played = min((t - g.kickoff) / timedelta(hours=3), 1.0, done_now if g.state != "post" else 1.0)
                then[team] = replace(g, state="post" if played >= 1 else "in", left=1 - played)
            frac = {}
            for p in ll.league.all_players:
                code = nflverse_team(p.pro_team)
                g, h = games.get(code), then.get(code)
                if g is None or h is None:
                    continue
                now_done, then_done = 1 - g.left, 1 - h.left
                frac[p.id] = 0.0 if now_done <= 0 else then_done / now_done
            past = LiveWeek(live.week, live.lineups, {pid: pts * frac.get(pid, 0.0) for pid, pts in live.points.items()},
                            live.status)
            saved = ll.league.progress
            ll.league.progress = None  # the replay's games decide who's done
            try:
                m = live_matchup(ll.league, ll.sport, team_id, then, past)
            finally:
                ll.league.progress = saved
            if m.win is None:
                return []
            out.append({"at": t.timestamp(), "win": round(m.win, 4), "mine": round(m.mine.points, 2),
                        "theirs": round(m.theirs.points, 2)})
        return out
