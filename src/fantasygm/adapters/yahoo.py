"""Yahoo Fantasy (NBA and NFL).

Setup: pip install -e '.[yahoo]', then put YAHOO_CONSUMER_KEY and
YAHOO_CONSUMER_SECRET in .env (create an app at https://developer.yahoo.com/apps/
with redirect URI https://localhost:8000/yahoo, or set YAHOO_REDIRECT_URI to the one you registered;
Yahoo no longer accepts "oob"). The first run prints a Yahoo URL (or the web app shows it): open it
and approve access. Yahoo then sends the browser to the redirect address with the code in it; nothing
needs to answer there, since the page failing to load is fine: paste that address (or just the code) back. Tokens are saved to
`token_file` (git-ignored), or, in the web app, sealed in the signed-in account (`token_store`),
and refreshed automatically after that.

`yahoo_fantasy_api` covers settings, teams, rosters and standings. Yahoo's
raw JSON is used for the schedule, week dates and free agents, which the
library doesn't expose; it nests data unpredictably, so we search it by key
(`find_key`) instead of by fixed paths.
"""

from __future__ import annotations

import json
import logging
import os
import time
from dataclasses import replace
from datetime import date, datetime, timezone
from datetime import time as day_time
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlencode

from fantasygm.adapters.base import NeedsLogin, PlatformAdapter, find_key, in_injured_slot, out_until_week
from fantasygm.config import ConfigError
from fantasygm.models import (
    Category,
    League,
    LeagueRules,
    Matchup,
    Platform,
    Player,
    Record,
    ScoringSettings,
    ScoringType,
    Sport,
    StatLine,
    Team,
    WeekProgress,
)
from fantasygm.sports.basketball import EXTRA_CATEGORIES, NINE_CAT, POINT_STATS

log = logging.getLogger(__name__)

AUTHORIZE_URL = "https://api.login.yahoo.com/oauth2/request_auth"
TOKEN_URL = "https://api.login.yahoo.com/oauth2/get_token"
# Where Yahoo sends the browser after the user approves. It must match the app registered at
# developer.yahoo.com exactly; it need not load, since the code is read from the address.
DEFAULT_REDIRECT = "https://localhost:8000/yahoo"
# What Yahoo says when the app (not the user) isn't approved for Fantasy data, or lacks the permission.
NOT_ALLOWED = "not authorized to perform this action"

GAME_CODES = {Sport.BASKETBALL: "nba", Sport.FOOTBALL: "nfl"}

SCORING_TYPES = {
    "head": ScoringType.H2H_CATEGORIES,
    "headone": ScoringType.H2H_MOST_CATEGORIES,
    "headpoint": ScoringType.H2H_POINTS,
}

# Yahoo display name -> our category
NBA_CATEGORIES: dict[str, Category] = {
    "FG%": NINE_CAT[0], "FT%": NINE_CAT[1], "3PTM": NINE_CAT[2], "PTS": NINE_CAT[3],
    "REB": NINE_CAT[4], "AST": NINE_CAT[5], "ST": NINE_CAT[6], "BLK": NINE_CAT[7], "TO": NINE_CAT[8],
    **{name: EXTRA_CATEGORIES[ours] for name, ours in (
        ("FGM", "FGM"), ("FGA", "FGA"), ("FTM", "FTM"), ("FTA", "FTA"), ("3PTA", "3PA"), ("3PT%", "3P%"),
        ("OREB", "OREB"), ("DREB", "DREB"), ("DD", "DD"), ("TD", "TD"), ("A/T", "A/TO"), ("MIN", "MIN"))},
}
# "made/attempted" display stats in a scoreboard -> the percentage category they make up
NBA_PAIRS: dict[str, Category] = {"FGM/A": NINE_CAT[0], "FTM/A": NINE_CAT[1], "3PTM/A": EXTRA_CATEGORIES["3P%"]}
# Yahoo stat name -> our stat, for points leagues
NBA_POINT_STATS: dict[str, str] = {**{k: k for k in POINT_STATS}, "3PTM": "3PM", "3PTA": "3PA", "ST": "STL"}

SLOT_NAMES = {
    Sport.BASKETBALL: {"Util": "UTIL", "IL+": "IL"},
    Sport.FOOTBALL: {"W/R/T": "FLEX", "Q/W/R/T": "SUPERFLEX", "W/R": "RB/WR", "W/T": "WR/TE", "DEF": "DST"},
}
BASE_POSITIONS = {
    Sport.BASKETBALL: {"PG", "SG", "SF", "PF", "C"},
    Sport.FOOTBALL: {"QB", "RB", "WR", "TE", "K", "DST"},
}
FREE_AGENTS = 50


# --- Parsing helpers (pure functions over Yahoo JSON) ---

def flatten(items: Any) -> dict:
    """Yahoo often encodes one object as a list of single-key dicts; merge them."""
    out: dict = {}
    if isinstance(items, list):
        for item in items:
            if isinstance(item, dict):
                out.update(item)
    return out


def parse_matchups(raw: dict) -> list[tuple[int, list[str], str | None, str | None]]:
    """(week, team keys, week start, week end) for each matchup in a scoreboard response."""
    out = []
    for m in find_key(raw, "matchup"):
        if not isinstance(m, dict) or "week" not in m:
            continue
        keys = list(dict.fromkeys(k for k in find_key(m, "team_key") if isinstance(k, str)))
        out.append((int(m["week"]), keys, m.get("week_start"), m.get("week_end")))
    return out


def parse_playoff_matchups(raw: dict) -> list[tuple[int, list[str], str, str | None]]:
    """(week, team keys, "playoff" or "consolation", winner key if decided) for each playoff matchup."""
    out = []
    for m in find_key(raw, "matchup"):
        if not isinstance(m, dict) or str(m.get("is_playoffs", "0")) != "1":
            continue
        keys = list(dict.fromkeys(k for k in find_key(m, "team_key") if isinstance(k, str)))
        kind = "consolation" if str(m.get("is_consolation", "0")) == "1" else "playoff"
        out.append((int(m["week"]), keys, kind, m.get("winner_team_key") or None))
    return out


def parse_stat_names(raw_settings: dict) -> dict[str, str]:
    """Yahoo stat id -> display name, for every stat the league shows (scored or display-only)."""
    return {
        str(st["stat_id"]): st["display_name"]
        for st in find_key(raw_settings, "stat")
        if isinstance(st, dict) and "stat_id" in st and "display_name" in st
    }


def parse_sort_orders(raw_settings: dict) -> dict[str, bool]:
    """Display name -> whether higher is better, for stats the settings give a sort order."""
    return {
        st["display_name"]: str(st["sort_order"]) != "0"
        for st in find_key(raw_settings, "stat")
        if isinstance(st, dict) and "display_name" in st and "sort_order" in st
    }


def parse_nba_points(raw_settings: dict) -> tuple[dict[str, float], list[str]]:
    """A points league's stat values (our stats) and the scored stats we can't project."""
    names = parse_stat_names(raw_settings)
    points: dict[str, float] = {}
    unmapped = []
    for mods in find_key(raw_settings, "stat_modifiers"):
        for st in find_key(mods, "stat"):
            if not isinstance(st, dict) or "stat_id" not in st or "value" not in st:
                continue
            name, value = names.get(str(st["stat_id"]), f"stat {st['stat_id']}"), float(st["value"])
            if not value:
                continue
            if name in NBA_POINT_STATS:
                points[NBA_POINT_STATS[name]] = points.get(NBA_POINT_STATS[name], 0.0) + value
            else:
                unmapped.append(name)
    return points, unmapped


def parse_week_points(raw_scoreboard: dict) -> dict[str, StatLine]:
    """Each team's fantasy points so far this week, from a scoreboard response."""
    out: dict[str, StatLine] = {}
    for team in find_key(raw_scoreboard, "team"):
        if not isinstance(team, list):
            continue
        key = next((k for k in find_key(team, "team_key") if isinstance(k, str)), None)
        total = next((tp.get("total") for tp in find_key(team, "team_points") if isinstance(tp, dict)), None)
        if key is not None and total not in (None, ""):
            out[key] = {"FPTS": float(total)}
    return out


def parse_week_stats(raw_scoreboard: dict, stat_names: dict[str, str]) -> dict[str, StatLine]:
    """Each team's totals so far this week, from a scoreboard response.

    "FGM/A" style stats ("120/250") become makes and attempts; percentages are
    kept as-is in case the league doesn't show makes and attempts.
    """
    pairs = NBA_PAIRS
    out: dict[str, StatLine] = {}
    for team in find_key(raw_scoreboard, "team"):
        if not isinstance(team, list):
            continue
        key = next((k for k in find_key(team, "team_key") if isinstance(k, str)), None)
        if key is None:
            continue
        line: StatLine = {}
        for st in find_key(team, "stat"):
            if not isinstance(st, dict) or "stat_id" not in st:
                continue
            name, value = stat_names.get(str(st["stat_id"])), str(st.get("value") or "")
            if not name or value in ("", "-"):
                continue
            try:
                if name in pairs and "/" in value:
                    made, att = value.split("/")
                    line[pairs[name].makes] = float(made)
                    line[pairs[name].attempts] = float(att)
                elif name in NBA_CATEGORIES:
                    line[NBA_CATEGORIES[name].stat] = float(value)
            except ValueError:
                continue
        out[key] = line
    return out


def parse_game_weeks(raw: dict) -> dict[int, tuple[date, date]]:
    return {
        int(w["week"]): (date.fromisoformat(w["start"]), date.fromisoformat(w["end"]))
        for w in find_key(raw, "game_week")
        if isinstance(w, dict) and {"week", "start", "end"} <= w.keys()
    }


def parse_roster_slots(raw_settings: dict, sport: Sport) -> dict[str, int]:
    slots: dict[str, int] = {}
    for rp in find_key(raw_settings, "roster_position"):
        if isinstance(rp, dict) and "position" in rp:
            name = SLOT_NAMES[sport].get(rp["position"], rp["position"])
            slots[name] = slots.get(name, 0) + int(rp.get("count", 1))
    return slots


def _limit(value: Any) -> int | None:
    """A Yahoo pickup limit: a positive number, else no limit."""
    try:
        n = int(value)
    except (TypeError, ValueError):
        return None
    return n if n > 0 else None


def _trade_deadline(day: Any) -> datetime | None:
    """Yahoo's trade_end_date is the last day trades are allowed: they lock at the end of it."""
    try:
        d = date.fromisoformat(str(day))
    except ValueError:
        return None
    return datetime.combine(d, day_time(23, 59, 59), timezone.utc)


def parse_rules(settings: dict, teams: dict[str, dict], current_week: int, sport: Sport,
                transactions: dict | None = None) -> LeagueRules:
    """Pickup limits (max_weekly_adds, max_adds), each team's pickups so far (roster_adds for the
    week, number_of_moves for the season) and recent pickups from the transactions feed.
    Basketball pickups play from the next day unless the league changes lineups "intraday"."""
    rules = LeagueRules(
        adds_per_week=_limit(settings.get("max_weekly_adds")), adds_per_season=_limit(settings.get("max_adds")),
        add_delay_days=1 if sport is Sport.BASKETBALL and settings.get("weekly_deadline") != "intraday" else 0,
        trade_deadline=_trade_deadline(settings.get("trade_end_date")),
    )
    if str(settings.get("uses_faab", "0")) == "1":
        balances = {key: float(meta["faab_balance"]) for key, meta in teams.items()
                    if meta.get("faab_balance") not in (None, "")}
        rules.faab_left = balances
        # Yahoo doesn't report the starting budget; its default is $100.
        rules.faab_budget = float(settings.get("faab_budget") or max([100.0, *balances.values()]))
    for key, meta in teams.items():
        adds = meta.get("roster_adds") or {}
        if str(adds.get("coverage_value", current_week)) == str(current_week):
            rules.adds_this_week[key] = int(adds.get("value") or 0)
        if meta.get("number_of_moves") is not None:
            rules.adds_this_season[key] = int(meta["number_of_moves"] or 0)
    for tr in find_key(transactions or {}, "transaction"):
        if not isinstance(tr, list) or not tr:
            continue
        info = flatten(tr[0]) if isinstance(tr[0], list) else tr[0]
        if info.get("status") != "successful" or not info.get("timestamp"):
            continue
        day = date.fromtimestamp(int(info["timestamp"]))
        for player in find_key(tr[1:], "player"):
            if not isinstance(player, list) or len(player) < 2:
                continue
            pinfo = flatten(player[0])
            data = player[1].get("transaction_data") if isinstance(player[1], dict) else None
            data = data[0] if isinstance(data, list) and data else data
            if pinfo.get("player_id") and isinstance(data, dict) and data.get("type") == "add":
                team = data.get("destination_team_key")
                rules.recent_adds.setdefault(team, []).append((f"yahoo:{pinfo['player_id']}", day))
    return rules


def parse_players(raw: dict) -> list[dict]:
    """Players from a players collection, as dicts shaped like yahoo_fantasy_api roster entries."""
    out = []
    for p in find_key(raw, "player"):
        if not isinstance(p, list) or not p:
            continue
        info = flatten(p[0])
        if "player_id" not in info:
            continue
        out.append({
            "player_id": int(info["player_id"]),
            "name": info.get("name", {}).get("full", ""),
            "editorial_team_abbr": info.get("editorial_team_abbr", ""),
            "eligible_positions": [e["position"] for e in info.get("eligible_positions", []) if "position" in e],
            "status": info.get("status", ""),
        })
    return out


def to_player(entry: dict, sport: Sport, current_week: int) -> Player:
    from fantasygm.data import news

    positions = [SLOT_NAMES[sport].get(p, p) for p in entry.get("eligible_positions", [])]
    return news.adjust(Player(
        id=f"yahoo:{entry['player_id']}",
        name=entry["name"],
        sport=sport,
        positions=tuple(p for p in positions if p in BASE_POSITIONS[sport]),
        pro_team=entry.get("editorial_team_abbr") or None,
        injury_status=entry.get("status") or None,
        out_until_week=out_until_week(entry.get("status"), entry.get("selected_position"), current_week),
        injured_slot=in_injured_slot(entry.get("selected_position")),
    ), current_week)


# --- Adapter ---

class TokenSession:
    """What yahoo_fantasy_api uses of yahoo_oauth's OAuth2 (session, access_token, oauth.get_session,
    refresh_access_token), for tokens kept in a token store rather than a file."""

    def __init__(self, adapter: "YahooAdapter", tokens: dict):
        self.adapter, self.tokens = adapter, tokens
        self.oauth = self
        if time.time() - float(tokens.get("token_time", 0)) > float(tokens.get("expires_in", 3600)) - 120:
            self.refresh_access_token()
        self.access_token = self.tokens["access_token"]
        self.session = self.get_session(token=self.access_token)

    @staticmethod
    def get_session(token: str):
        import requests

        session = requests.Session()
        session.headers["Authorization"] = f"Bearer {token}"
        return session

    def refresh_access_token(self) -> dict:
        fresh = self.adapter._token_request({"refresh_token": self.tokens["refresh_token"],
                                             "grant_type": "refresh_token",
                                             "redirect_uri": self.adapter.redirect_uri})
        self.tokens = {**self.tokens, **fresh}
        self.adapter.token_store.save(self.tokens)
        self.access_token = self.tokens["access_token"]
        self.session = self.get_session(token=self.access_token)
        return self.tokens


def login_code(pasted: str) -> str:
    """The code from what the user pasted: the code itself, or the address Yahoo redirected to."""
    text = pasted.strip()
    if "code=" in text:
        found = parse_qs(text.split("?", 1)[-1].split("#", 1)[0]).get("code")
        if found and found[0].strip():
            return found[0].strip()
        raise ValueError("That address has no code from Yahoo in it. Approve access on Yahoo and paste the address it opens.")
    if not text:
        raise ValueError("Paste the address Yahoo opened after you approved access (or the code in it).")
    return text


class YahooAdapter(PlatformAdapter):
    platform = Platform.YAHOO

    def __init__(
        self,
        consumer_key: str,
        consumer_secret: str,
        token_file: str = ".yahoo_oauth.json",
        interactive: bool = True,
        token_store=None,
        redirect_uri: str | None = None,
    ):
        """`token_store`: an object with load() -> dict | None and save(dict), such as an account's
        sealed Yahoo login (web.accounts.YahooTokens). Without one, tokens live in `token_file`."""
        self.consumer_key = consumer_key
        self.consumer_secret = consumer_secret
        self.token_file = Path(token_file)
        self.interactive = interactive
        self.token_store = token_store
        self.redirect_uri = redirect_uri or os.getenv("YAHOO_REDIRECT_URI") or DEFAULT_REDIRECT

    # --- Login (OAuth2: Yahoo redirects to an address with the code in it, which is pasted back) ---

    def authorize_url(self) -> str:
        query = urlencode({"client_id": self.consumer_key, "redirect_uri": self.redirect_uri,
                           "response_type": "code"})
        return f"{AUTHORIZE_URL}?{query}"

    def _tokens(self) -> dict | None:
        if self.token_store is not None:
            return self.token_store.load()
        if not self.token_file.exists():
            return None
        try:
            return json.loads(self.token_file.read_text())
        except ValueError:
            return None

    def is_authorized(self) -> bool:
        data = self._tokens()
        return bool(data and data.get("refresh_token")) and data.get("consumer_key") == self.consumer_key

    def _token_request(self, data: dict) -> dict:
        import requests

        resp = requests.post(TOKEN_URL, data=data, auth=(self.consumer_key, self.consumer_secret), timeout=30)
        if resp.status_code != 200:
            raise ValueError(f"Yahoo rejected the login ({resp.status_code}): {resp.text[:200]}")
        token = resp.json()
        return {
            "access_token": token["access_token"],
            "refresh_token": token.get("refresh_token") or data.get("refresh_token"),
            "token_type": token.get("token_type", "bearer"),
            "expires_in": token.get("expires_in", 3600),
            "token_time": time.time(),
        }

    def complete_login(self, code: str) -> None:
        """Exchange Yahoo's code for tokens, and save them. `code` is the code itself or the whole
        address Yahoo sent the browser to (the code is read from it)."""
        tokens = {"consumer_key": self.consumer_key,
                  **self._token_request({"code": login_code(code), "redirect_uri": self.redirect_uri,
                                         "grant_type": "authorization_code"})}
        if self.token_store is not None:
            self.token_store.save(tokens)
            return
        # The file is where yahoo_oauth reads it, so it carries the app's secret too (as yahoo_oauth expects).
        self.token_file.write_text(json.dumps({**tokens, "consumer_secret": self.consumer_secret}))
        self.token_file.chmod(0o600)

    def _session(self):
        if not self.is_authorized():
            if not self.interactive:
                raise NeedsLogin(self.platform, self.authorize_url())
            print("Open this URL and approve access. Your browser then goes to an address that may not load:\n"
                  f"{self.authorize_url()}")
            self.complete_login(input("Paste that address (or the code in it): "))
        if self.token_store is not None:
            return TokenSession(self, self.token_store.load())
        from yahoo_oauth import OAuth2

        sc = OAuth2(None, None, from_file=str(self.token_file))
        if not sc.token_is_valid():
            sc.refresh_access_token()
        return sc

    def forget_login(self) -> None:
        if self.token_store is not None:
            self.token_store.clear()
        else:
            self.token_file.unlink(missing_ok=True)

    def load_league(self, league_id: str, sport: Sport, season: int | None = None) -> League:
        try:
            return self._load_league(league_id, sport, season)
        except RuntimeError as e:
            if NOT_ALLOWED not in str(e):
                raise
            # Yahoo refuses the app itself: since mid-2026 an app reads Fantasy data only once Yahoo has
            # approved it (sports.yahoo.com/developer/access), and it also needs the Fantasy Sports
            # permission. Forget this login, so the next try asks for a fresh one once that's sorted.
            self.forget_login()
            raise ConfigError(
                "Yahoo signed you in but won't share league data with this app yet. Yahoo now approves each "
                "app for its Fantasy Sports API by hand: the app's owner applies at "
                "sports.yahoo.com/developer/access with the app's Client ID (and the app needs the "
                "Fantasy Sports Read permission). Once Yahoo approves it, try again and log in to Yahoo once more."
            ) from None

    def _load_league(self, league_id: str, sport: Sport, season: int | None = None) -> League:
        import yahoo_fantasy_api as yfa

        game = yfa.Game(self._session(), GAME_CODES[sport])
        key = league_id if ".l." in league_id else f"{game.game_id()}.l.{league_id}"
        lg = game.to_league(key)
        yh = lg.yhandler
        s = lg.settings()

        scoring_type = SCORING_TYPES.get(s.get("scoring_type"))
        if scoring_type is None:
            raise NotImplementedError(f"Yahoo scoring type {s.get('scoring_type')!r} is not supported")
        categories: tuple[Category, ...] = ()
        points: dict[str, float] = {}
        notes: list[str] = []
        raw_settings = yh.get_settings_raw(key)
        if sport is Sport.BASKETBALL and scoring_type is not ScoringType.H2H_POINTS:
            names = [c["display_name"] for c in lg.stat_categories()]
            unknown = [n for n in names if n not in NBA_CATEGORIES]
            if unknown:
                raise NotImplementedError(f"unsupported Yahoo categories: {unknown}")
            order = parse_sort_orders(raw_settings)
            categories = tuple(replace(NBA_CATEGORIES[n], higher_is_better=order[n]) if n in order
                               else NBA_CATEGORIES[n] for n in names)
        elif sport is Sport.BASKETBALL:
            points, unmapped = parse_nba_points(raw_settings)
            if unmapped:
                notes.append("not projected: " + ", ".join(unmapped))
        scoring = ScoringSettings(
            scoring_type, categories=categories, points=points, lineup_slots=parse_roster_slots(raw_settings, sport),
        )

        current_week = int(s["current_week"])
        start_week, end_week = int(s.get("start_week", 1)), int(s["end_week"])
        uses_playoff = str(s.get("uses_playoff", "1")) == "1"
        playoff_start = int(s.get("playoff_start_week") or end_week + 1) if uses_playoff else end_week + 1
        regular_weeks = playoff_start - 1

        week_dates: dict[int, tuple[date, date]] = {}
        try:
            week_dates.update(parse_game_weeks(yh.get(f"game/{key.split('.l.')[0]}/game_weeks")))
        except Exception:  # dates for playoff weeks are a nice-to-have
            pass
        schedule, current_scoreboard, eliminated = [], None, set()
        results: dict[int, dict[str, StatLine]] = {}
        stat_names = parse_stat_names(raw_settings)
        for week in range(start_week, max(regular_weeks, min(current_week, end_week)) + 1):
            raw_board = yh.get_scoreboard_raw(key, week=week)
            if week == current_week:
                current_scoreboard = raw_board
            if week < current_week and week <= regular_weeks:
                try:
                    results[week] = (parse_week_points(raw_board) if points
                                     else parse_week_stats(raw_board, stat_names))
                except Exception as e:  # luck is a nice-to-have
                    log.warning("Couldn't read Yahoo week %s results: %s", week, e)
            for wk, keys, start, end in parse_matchups(raw_board):
                if len(keys) == 2 and wk <= regular_weeks:
                    schedule.append(Matchup(wk, keys[0], keys[1]))
                if start and end:
                    week_dates[wk] = (date.fromisoformat(start), date.fromisoformat(end))
            if week > regular_weeks:
                for wk, keys, kind, winner in parse_playoff_matchups(raw_board):
                    if len(keys) == 2:
                        schedule.append(Matchup(wk, keys[0], keys[1], kind))
                        if kind == "playoff" and winner and wk < current_week:
                            eliminated.update(k for k in keys if k != winner)

        records, seeds = {}, {}
        for row in lg.standings():
            if current_week > regular_weeks and str(row.get("playoff_seed") or "").isdigit():
                seeds[row["team_key"]] = int(row["playoff_seed"])
            totals = row.get("outcome_totals", {})
            records[row["team_key"]] = Record(
                float(totals.get("wins", 0)), float(totals.get("losses", 0)), float(totals.get("ties", 0))
            )

        teams = []
        team_meta = lg.teams()
        for team_key, meta in team_meta.items():
            roster = [to_player(e, sport, current_week) for e in lg.to_team(team_key).roster()]
            teams.append(Team(id=team_key, name=meta.get("name", team_key), roster=roster))

        rostered = {p.id for t in teams for p in t.roster}
        free_agents = []
        for start in range(0, FREE_AGENTS, 25):
            page = yh.get(f"league/{key}/players;status=A;sort=AR;sort_type=season;start={start};count=25")
            free_agents += [
                p for e in parse_players(page)
                if (p := to_player(e, sport, current_week)).id not in rostered and p.positions
            ]

        try:
            transactions = yh.get(f"league/{key}/transactions;types=add,add/drop;count=50")
        except Exception as e:  # recent pickups only mark streaming spots
            log.warning("Couldn't read Yahoo transactions: %s", e)
            transactions = None
        rules = parse_rules(s, team_meta, current_week, sport, transactions)

        progress = None
        span = week_dates.get(current_week)
        today = date.today()
        if sport is Sport.BASKETBALL and current_scoreboard and span and span[0] <= today <= span[1]:
            try:
                stats = (parse_week_points(current_scoreboard) if points
                         else parse_week_stats(current_scoreboard, stat_names))
                progress = WeekProgress(week=current_week, team_stats=stats, as_of=today)
            except Exception as e:  # live stats are a refinement; the week can still be simulated whole
                log.warning("Couldn't read this week's Yahoo stats: %s", e)

        return League(
            id=key, name=s.get("name", key), platform=Platform.YAHOO, sport=sport,
            season=int(s.get("season", season or 0)), teams=teams, scoring=scoring, schedule=schedule,
            records=records, current_week=current_week, regular_season_weeks=regular_weeks,
            playoff_teams=int(s.get("num_playoff_teams", 1)) if uses_playoff else 1,
            week_dates=week_dates, free_agents=free_agents, my_team_id=lg.team_key(), progress=progress,
            results=results,
            playoff_seeds={k: v for k, v in seeds.items() if uses_playoff and v <= int(s.get("num_playoff_teams", 0))},
            eliminated=eliminated, scoring_notes=notes, rules=rules,
        )
