"""Injury news from the web, for football players whose platform tag lags behind it.

A platform says "Questionable" until the team rules a player out, and says nothing about a player
who missed practice for personal reasons or is weighing retirement. This reads the news: a model
with web search (Groq's browser_search on openai/gpt-oss-20b, the same GROQ_API_KEY as the chat,
but that model's own free quota) says, for a few injured players at a time, whether each is
expected to play this week, whether his season is over, and when he's expected back, with the
articles it read.

What it says only ever makes a player *less* available than his platform says (it never clears an
injury), and only when it cites at least one article the search really returned. Results are kept
in .fantasygm/news.json, so each player is looked up at most every FRESH_HOURS, and the leagues use
them at their next load (fantasygm.web.store checks in the background and reloads when news changes).

FANTASYGM_NEWS=off turns it off.
"""

from __future__ import annotations

import json
import logging
import os
import re
import threading
import time
from dataclasses import replace
from datetime import date
from pathlib import Path
from typing import Iterable
from urllib.parse import urlparse

from fantasygm.models import Player, Sport

log = logging.getLogger(__name__)

PATH = Path(".fantasygm/news.json")
URL = "https://api.groq.com/openai/v1/chat/completions"
MODEL = os.getenv("FANTASYGM_NEWS_MODEL", "openai/gpt-oss-20b")
FRESH_HOURS = 6  # look a player up again after this long
BATCH = 2  # players per search request: two fit the free tier's 8,000 tokens a minute
DAILY_REQUESTS = 60  # of the model's 100 free requests a day
# One account's share of them (FANTASYGM_NEWS_PER_ACCOUNT): a hosted copy's leagues take turns, so
# one account with many leagues can't use up the day for everyone.
PER_ACCOUNT = 20
SEASON_OVER = 99  # out_until_week for a player whose season is over
PLAYS = ("yes", "likely", "uncertain", "unlikely", "no", "unknown")
# What "expected to play this week" becomes as a platform tag (nothing for yes / likely / unknown).
AS_TAG = {"uncertain": "QUESTIONABLE", "unlikely": "DOUBTFUL", "no": "OUT"}
SEVERITY = {None: 0, "Questionable": 1, "Doubtful": 2, "Out": 3}

PROMPT = """Today is {today}; NFL week {week} of the {season} season is next. Search recent news (the last
two weeks) for each player below, and reply with only a JSON array, one object per player, in order:
{{"name": str, "plays_this_week": "yes"|"likely"|"uncertain"|"unlikely"|"no"|"unknown",
 "season_over": bool, "back_week": int or null, "summary": str, "sources": [{{"title": str, "url": str, "date": "YYYY-MM-DD"}}]}}
- plays_this_week: his chance to play in week {week}, as reported (team statements, practice, beat reporters).
- season_over: true only if an article says his season is over (season-ending injury, IR for the rest of
  the season, retirement announced, suspended for the season). Speculation is not enough.
- back_week: the NFL week he's reported to be expected back, if an article says so; otherwise null.
- summary: one plain sentence with the key fact and its date, e.g. "Missed practice Wednesday and Thursday (Dec 17)".
- sources: the articles you used, with their real URLs. Use "unknown" with no sources if you found nothing.
Players:
{players}"""


def enabled() -> bool:
    return os.getenv("FANTASYGM_NEWS", "on").lower() not in ("off", "0", "false", "no") and bool(os.getenv("GROQ_API_KEY"))


HEALTHY = ("", "ACTIVE", "NORMAL", "NA", "HEALTHY")


def _per_account() -> int:
    try:
        return max(int(os.getenv("FANTASYGM_NEWS_PER_ACCOUNT", "").strip() or PER_ACCOUNT), 0)
    except ValueError:
        return PER_ACCOUNT


def hurt(p: Player) -> bool:
    """True when the platform lists the player with an injury (ESPN calls healthy players ACTIVE)."""
    return (p.injury_status or "").strip().upper() not in HEALTHY


def key(name: str, team: str | None) -> str:
    return f"{re.sub(r'[^a-z]', '', name.lower())}|{(team or '').upper()}"


def _tag(status: str | None) -> str | None:
    from fantasygm.data.nflavail import platform_status

    return platform_status(status)


def _domain(url: str) -> str:
    host = urlparse(url).netloc.lower()
    return host[4:] if host.startswith("www.") else host


def searched_domains(message: dict) -> set[str]:
    """The sites the search actually returned, from the tool calls' output."""
    text = " ".join(str(t.get("output") or "") for t in message.get("executed_tools") or [])
    found = {_domain(u) for u in re.findall(r"https?://[^\s\]\)】\"'<>]+", text)}
    found |= {d.lower().removeprefix("www.") for d in re.findall(r"†((?:[a-z0-9-]+\.)+[a-z]{2,})】", text, re.I)}
    return {d for d in found if d and "exa.ai" not in d}


def _dated_later(sources: list[dict], today: date) -> bool:
    """Whether any source is dated after `today`: an article that can't exist yet, so made up."""
    for src in sources:
        try:
            if date.fromisoformat(str(src.get("date") or "")[:10]) > today:
                return True
        except ValueError:
            continue
    return False


def parse(content: str, names: list[str], domains: set[str], today: date | None = None) -> dict[str, dict]:
    """The model's JSON, checked: known values only, and sources from sites the search returned. A
    player with a source dated after today gets nothing from the reply (it made that article up, so
    the rest of what it says about him can't be trusted either)."""
    today = today or date.today()
    match = re.search(r"\[.*\]", content or "", re.S)
    if not match:
        return {}
    try:
        rows = json.loads(match.group(0))
    except ValueError:
        return {}
    wanted = {re.sub(r"[^a-z]", "", n.lower()): n for n in names}
    out = {}
    for row in rows if isinstance(rows, list) else []:
        if not isinstance(row, dict):
            continue
        name = wanted.get(re.sub(r"[^a-z]", "", str(row.get("name", "")).lower()))
        if name is None:
            continue
        sources = [
            {"title": str(s.get("title") or _domain(str(s.get("url"))))[:160], "url": str(s["url"])[:400],
             "date": str(s.get("date") or "")[:10]}
            for s in row.get("sources") or [] if isinstance(s, dict) and str(s.get("url", "")).startswith("http")
            and _domain(str(s["url"])) in domains
        ][:3]
        if _dated_later(sources, today):
            log.warning("News for %s cited an article dated after today; ignoring it", name)
            out[name] = {"plays_this_week": "unknown", "season_over": False, "back_week": None, "summary": "",
                         "sources": []}
            continue
        plays = row.get("plays_this_week") if row.get("plays_this_week") in PLAYS else "unknown"
        back = row.get("back_week")
        out[name] = {
            "plays_this_week": plays if sources else "unknown",
            "season_over": bool(row.get("season_over")) and bool(sources),
            "back_week": int(back) if isinstance(back, (int, float)) and sources else None,
            "summary": str(row.get("summary") or "")[:300],
            "sources": sources,
        }
    return out


class NewsDesk:
    def __init__(self, path: Path = PATH, http=None):
        self.path = path
        self._http = http
        self._lock = threading.Lock()
        try:
            data = json.loads(path.read_text())
        except (OSError, ValueError):
            data = {}
        self.entries: dict[str, dict] = data.get("players", {})
        self.requests: dict[str, int] = data.get("requests", {})  # day -> requests made
        self.by_account: dict[str, dict[str, int]] = data.get("by_account", {})  # day -> account -> requests

    def _save(self) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps({"players": self.entries, "requests": self.requests,
                                      "by_account": self.by_account}))
            tmp.replace(self.path)
        except OSError as e:
            log.warning("Couldn't save injury news: %s", e)

    def get(self, name: str, team: str | None) -> dict | None:
        e = self.entries.get(key(name, team))
        # Saved before sources were checked for dates: one dated after the check was made up.
        if e and _dated_later(e.get("sources") or [], date.fromtimestamp(e.get("checked_at") or time.time())):
            return None
        return e

    def fresh(self, p: Player, week: int, now: float | None = None) -> bool:
        e = self.get(p.name, p.pro_team)
        return bool(e) and e.get("week") == week and (now or time.time()) - e.get("checked_at", 0) < FRESH_HOURS * 3600

    # --- Using it ---

    def adjust(self, p: Player, week: int) -> Player:
        """The player as the news has him, if it's worse than his platform's tag. A season over or a
        return week holds until checked again; "won't play" counts only for the week it was about."""
        if p.sport is not Sport.FOOTBALL:
            return p
        e = self.get(p.name, p.pro_team)
        if not e or not e.get("sources"):
            return p
        out_until = p.out_until_week
        if e.get("season_over"):
            out_until = max(out_until or 0, SEASON_OVER)
        elif (e.get("back_week") or 0) > week and e.get("week", 0) <= week:
            out_until = max(out_until or 0, e["back_week"])
        status = p.injury_status
        tag = AS_TAG.get(e.get("plays_this_week")) if e.get("week") == week else None
        if tag and SEVERITY[_tag(tag)] > SEVERITY.get(_tag(status), 0):
            status = tag
        if (out_until, status) == (p.out_until_week, p.injury_status):
            return p
        return replace(p, out_until_week=out_until, injury_status=status)

    def note(self, p: Player, week: int) -> dict | None:
        """What to show for the player: the news, if it's from this week or still holds."""
        e = self.get(p.name, p.pro_team)
        if not e or not e.get("sources"):
            return None
        if e.get("week") != week and not e.get("season_over") and not (e.get("back_week") or 0) > week:
            return None
        return {k: e.get(k) for k in ("plays_this_week", "season_over", "back_week", "summary", "sources", "checked_at", "week")}

    # --- Looking it up ---

    def due(self, players: Iterable[Player], week: int) -> list[Player]:
        """Injured football players without this week's news yet (or news older than FRESH_HOURS)."""
        out, seen = [], set()
        for p in players:
            k = key(p.name, p.pro_team)
            if (p.sport is not Sport.FOOTBALL or k in seen or not p.pro_team or "DST" in p.positions
                    or not hurt(p) or (p.out_until_week or 0) >= SEASON_OVER or self.fresh(p, week)):
                continue
            seen.add(k)
            out.append(p)
        return out

    def used_by(self, account: str, today: date | None = None) -> int:
        """Searches made for this account today."""
        return self.by_account.get((today or date.today()).isoformat(), {}).get(account, 0)

    def check(self, players: list[Player], week: int, season: int, today: date | None = None,
              account: str | None = None) -> bool:
        """Look up these players (BATCH per request, within the daily cap and the account's share of
        it). True if any outlook changed."""
        if not players or not enabled():
            return False
        day = (today or date.today()).isoformat()
        share = _per_account()
        changed = False
        for i in range(0, len(players), BATCH):
            with self._lock:
                if self.requests.get(day, 0) >= DAILY_REQUESTS:
                    log.info("Injury news: today's %d searches are used up", DAILY_REQUESTS)
                    break
                mine = self.by_account.get(day, {})
                if account is not None and mine.get(account, 0) >= share:
                    break
                self.requests = {day: self.requests.get(day, 0) + 1}
                if account is not None:
                    self.by_account = {day: {**mine, account: mine.get(account, 0) + 1}}
            batch = players[i:i + BATCH]
            try:
                found = self._search(batch, week, season, day)
            except Exception as e:  # a rate limit or an outage: try again next round
                log.warning("Injury news search failed: %s", e)
                break
            now = time.time()
            with self._lock:
                for p in batch:
                    k = key(p.name, p.pro_team)
                    new = {**found.get(p.name, {"plays_this_week": "unknown", "season_over": False, "back_week": None,
                                                "summary": "", "sources": []}),
                           "name": p.name, "team": p.pro_team, "week": week, "checked_at": now}
                    old = self.entries.get(k) or {}
                    if any(old.get(f) != new.get(f) for f in ("plays_this_week", "season_over", "back_week", "week")):
                        changed = True
                    self.entries[k] = new
                self._save()
            if i + BATCH < len(players):
                time.sleep(60)  # the free tier's tokens a minute
        return changed

    def _search(self, batch: list[Player], week: int, season: int, day: str) -> dict[str, dict]:
        import httpx

        listing = "\n".join(f"- {p.name} ({p.pro_team}, {'/'.join(p.positions)}); platform says: {p.injury_status}"
                            for p in batch)
        body = {
            "model": MODEL,
            "messages": [{"role": "user", "content": PROMPT.format(today=day, week=week, season=season, players=listing)}],
            "tools": [{"type": "browser_search"}], "tool_choice": "required", "reasoning_effort": "low",
            "max_completion_tokens": 2500,
        }
        client = self._http or httpx.Client(timeout=120)
        r = client.post(URL, json=body, headers={"Authorization": f"Bearer {os.environ['GROQ_API_KEY']}"})
        if r.status_code != 200:
            raise RuntimeError(f"Groq answered {r.status_code}")
        message = r.json()["choices"][0]["message"]
        return parse(message.get("content") or "", [p.name for p in batch], searched_domains(message))


_desk: NewsDesk | None = None


def desk() -> NewsDesk:
    """The app's news, shared by every league (news is about players, not leagues)."""
    global _desk
    if _desk is None:
        _desk = NewsDesk()
    return _desk


def adjust(p: Player, week: int) -> Player:
    """`desk().adjust`, or the player unchanged with the news check off (tests, no key)."""
    if not enabled():
        return p
    return desk().adjust(p, week)
