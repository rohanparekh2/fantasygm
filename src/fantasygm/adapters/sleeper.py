"""Sleeper (football) through its public read-only API: https://docs.sleeper.com.

No login needed: leagues are readable by id. Sleeper doesn't publish
projections through this API, so they're built from nflverse game stats in the
league's own scoring (fantasygm.data.nfl).

Sleeper basketball leagues are points leagues, so they aren't supported.
"""

from __future__ import annotations

import json
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime
from pathlib import Path
from typing import Any

from fantasygm.adapters.base import PlatformAdapter, in_injured_slot, out_until_week
from fantasygm.data.static import StaticFootballProjections
from fantasygm.models import (
    League, LeagueRules, Matchup, Platform, Player, Record, ScoringSettings, ScoringType, Sport, Team,
    LiveWeek,
    WeekProgress,
)

log = logging.getLogger(__name__)

API = "https://api.sleeper.app/v1"
FREE_AGENTS = 50
POSITIONS = {"QB", "RB", "WR", "TE", "K", "DEF"}
SLOT_NAMES = {
    "DEF": "DST", "SUPER_FLEX": "SUPERFLEX", "REC_FLEX": "WR/TE", "WRRB_FLEX": "RB/WR",
    "WRRB_WRT": "FLEX", "IR": "IR", "TAXI": "TAXI",
}
IDP_SLOTS = {"DL", "LB", "DB", "IDP_FLEX"}


# --- Parsing helpers (pure functions over Sleeper JSON) ---

def slot_name(position: str) -> str:
    return SLOT_NAMES.get(position, position)


def parse_slots(roster_positions: list[str]) -> dict[str, int]:
    slots: dict[str, int] = {}
    for pos in roster_positions:
        if pos in IDP_SLOTS:
            continue  # individual defensive players aren't modeled
        name = slot_name(pos)
        slots[name] = slots.get(name, 0) + 1
    return slots


def player_id(sleeper_id: str) -> str:
    return f"sleeper:{sleeper_id}"


def to_player(sleeper_id: str, info: dict | None, current_week: int, slot: str | None = None) -> Player:
    info = info or {}
    positions = [p for p in (info.get("fantasy_positions") or [info.get("position")]) if p in POSITIONS]
    name = info.get("full_name") or " ".join(filter(None, [info.get("first_name"), info.get("last_name")]))
    if info.get("position") == "DEF":
        name = f"{info.get('first_name', sleeper_id)} {info.get('last_name', '')} D/ST".replace("  ", " ")
    status = info.get("injury_status")
    from fantasygm.data import news

    return news.adjust(Player(
        id=player_id(sleeper_id), name=name or sleeper_id, sport=Sport.FOOTBALL,
        positions=tuple(sorted({"DST" if p == "DEF" else p for p in positions})),
        pro_team=info.get("team"), injury_status=status,
        out_until_week=out_until_week(status, slot, current_week), injured_slot=in_injured_slot(slot),
    ), current_week)


def pair_matchups(entries: list[dict], week: int, kind: str = "regular") -> list[Matchup]:
    """A week's /matchups entries (one per team), paired by matchup_id."""
    by_id: dict[int, list[str]] = {}
    for e in entries:
        if e.get("matchup_id") is not None:
            by_id.setdefault(e["matchup_id"], []).append(str(e["roster_id"]))
    return [Matchup(week, a, b, kind) for a, b in (ids for _, ids in sorted(by_id.items()) if len(ids) == 2)]


def parse_results(by_week: dict[int, list[dict]], current_week: int, regular_weeks: int) -> dict[int, dict[str, dict]]:
    """Each team's points in the regular-season weeks already played."""
    return {w: {str(e["roster_id"]): {"FPTS": float(e.get("points") or 0.0)} for e in entries if "roster_id" in e}
            for w, entries in by_week.items() if w < current_week and w <= regular_weeks and entries}


def round_week(round_: int, playoff_start: int, round_type: int) -> int:
    """The (first) week of a playoff round. round_type 2 means two weeks per round."""
    return playoff_start + (round_ - 1) * (2 if round_type == 2 else 1)


def parse_brackets(
    winners: list[dict], losers: list[dict], playoff_start: int, round_type: int = 0
) -> tuple[list[Matchup], set[str]]:
    """Playoff matchups whose teams are known, and teams knocked out of the title race."""
    matchups, eliminated = [], set()
    for games, bracket in ((winners, "winners"), (losers, "losers")):
        for g in games:
            # In the winners bracket, placement games other than the final (p=3, 5, ...) don't decide the title.
            title_path = bracket == "winners" and g.get("p") in (None, 1)
            t1, t2 = g.get("t1"), g.get("t2")
            if isinstance(t1, int) and isinstance(t2, int):
                week = round_week(int(g["r"]), playoff_start, round_type)
                matchups.append(Matchup(week, str(t1), str(t2), "playoff" if title_path else "consolation"))
            if title_path and g.get("l") is not None:
                eliminated.add(str(g["l"]))
    return matchups, eliminated


def playoff_seeds(winners: list[dict], records: dict[str, Record], points_for: dict[str, float]) -> dict[str, int]:
    """Seeds of the teams in the winners bracket: by record, then points scored (Sleeper's default)."""
    teams = {str(t) for g in winners for t in (g.get("t1"), g.get("t2")) if isinstance(t, int)}
    ranked = sorted(
        teams, key=lambda t: (records[t].wins + records[t].ties / 2, points_for.get(t, 0.0)), reverse=True,
    )
    return {t: i + 1 for i, t in enumerate(ranked)}


def parse_faab(settings: dict, rosters: list[dict]) -> tuple[float | None, dict[str, float]]:
    """The waiver budget (waiver_type 2 is FAAB) and what each team has left."""
    budget = settings.get("waiver_budget")
    if settings.get("waiver_type") != 2 or not isinstance(budget, (int, float)) or budget <= 0:
        return None, {}
    return float(budget), {str(r["roster_id"]): float(budget) - float((r.get("settings") or {}).get("waiver_budget_used") or 0)
                           for r in rosters if "roster_id" in r}


def parse_transactions(transactions: list[dict]) -> LeagueRules:
    """Recent pickups (free agents and waiver claims that went through). Sleeper has no weekly
    pickup limit; waivers and budgets aren't modeled."""
    rules = LeagueRules()
    for tr in transactions:
        if tr.get("status") != "complete" or tr.get("type") not in ("free_agent", "waiver"):
            continue
        day = datetime.fromtimestamp(int(tr.get("status_updated") or tr.get("created") or 0) / 1000).date()
        for pid, roster_id in (tr.get("adds") or {}).items():
            rules.recent_adds.setdefault(str(roster_id), []).append((player_id(pid), day))
    return rules


def sleeper_live_week(entries: list[dict], roster_positions: list[str], week: int) -> LiveWeek:
    """Sleeper's matchups for a week -> each team's lineup as set and every player's points so far."""
    starting = [slot_name(p) for p in roster_positions if slot_name(p) not in ("BN", "IR", "TAXI")]
    live = LiveWeek(week=week, fetched_at=time.time())
    for e in entries:
        lineup: dict[str, str] = {}
        starters = e.get("starters") or []
        for i, pid in enumerate(starters):
            if pid not in (None, "0") and i < len(starting):
                lineup[player_id(pid)] = starting[i]
        reserve = set(e.get("reserve") or [])
        for pid in e.get("players") or []:
            lineup.setdefault(player_id(pid), "IR" if pid in reserve else "BN")
        for pid, pts in (e.get("players_points") or {}).items():
            live.points[player_id(pid)] = float(pts or 0.0)
        live.lineups[str(e["roster_id"])] = lineup
    return live


def week_progress(
    entries: list[dict], roster_positions: list[str], players: dict[str, dict], finished_teams: set[str], week: int,
) -> WeekProgress:
    """Points scored by starters whose games are over, and the lineup slots they filled.

    `finished_teams` are nflverse team codes whose game this week is final.
    """
    from fantasygm.data.nfl import nflverse_team

    starting = [p for p in roster_positions if slot_name(p) not in ("BN", "IR", "TAXI")]
    progress = WeekProgress(week=week)
    for e in entries:
        tid, points, used = str(e["roster_id"]), 0.0, {}
        starters = e.get("starters") or []
        scored = e.get("players_points") or {}
        for i, pid in enumerate(starters):
            if pid in (None, "0") or i >= len(starting):
                continue
            team = nflverse_team((players.get(pid) or {}).get("team") or (pid if pid.isalpha() else None))
            if team not in finished_teams:
                continue
            progress.finished.add(player_id(pid))
            points += float(scored.get(pid) or 0.0)
            slot = slot_name(starting[i])
            used[slot] = used.get(slot, 0) + 1
            progress.started[player_id(pid)] = slot
            progress.player_points[player_id(pid)] = float(scored.get(pid) or 0.0)
        # Bench players whose games are over can't score for the team any more either.
        for pid in e.get("players") or []:
            team = nflverse_team((players.get(pid) or {}).get("team") or (pid if pid.isalpha() else None))
            if team in finished_teams:
                progress.finished.add(player_id(pid))
                progress.player_points.setdefault(player_id(pid), float(scored.get(pid) or 0.0))
        progress.team_stats[tid] = {"FPTS": points}
        progress.slots_used[tid] = used
    return progress


# --- The adapter ---

class SleeperAdapter(PlatformAdapter):
    platform = Platform.SLEEPER

    def __init__(self, username: str | None = None, cache_dir: str | Path = ".cache/sleeper"):
        self.username = username
        self.cache_dir = Path(cache_dir)
        self._football: StaticFootballProjections | None = None

    def get(self, path: str) -> Any:
        import requests

        r = requests.get(f"{API}/{path}", headers={"User-Agent": "fantasygm"}, timeout=30)
        r.raise_for_status()
        return r.json()

    def all_players(self) -> dict[str, dict]:
        """Sleeper's full NFL player list (about 5 MB), cached for a day as they ask."""
        path = self.cache_dir / f"players-nfl-{date.today().isoformat()}.json"
        if path.exists():
            return json.loads(path.read_text())
        players = self.get("players/nfl")
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(players))
        for old in self.cache_dir.glob("players-nfl-*.json"):
            if old != path:
                old.unlink()
        return players

    def load_league(self, league_id: str, sport: Sport, season: int | None = None) -> League:
        if sport is not Sport.FOOTBALL:
            raise NotImplementedError("Sleeper basketball leagues are points leagues, which aren't supported")
        from fantasygm.data.nfl import NflProjections, only_league, unmodeled_rules

        raw = self.get(f"league/{league_id}")
        if raw is None:
            raise ValueError(f"Sleeper league {league_id} not found")
        if raw.get("sport") != "nfl":
            raise NotImplementedError(f"Sleeper {raw.get('sport')} leagues aren't supported")
        settings = raw.get("settings", {})
        season = int(raw.get("season") or season)
        playoff_start = int(settings.get("playoff_week_start") or 15)
        regular_weeks = playoff_start - 1
        round_type = int(settings.get("playoff_round_type") or 0)
        if round_type:
            log.warning("Two-week playoff rounds are simulated as one week each")

        state = self.get("state/nfl")
        if str(state.get("season")) == str(season) and state.get("season_type") == "regular":
            current_week = int(state["week"])
        else:  # preseason, postseason or an old league
            current_week = int(settings.get("last_scored_leg") or 0) + 1

        rosters = self.get(f"league/{league_id}/rosters")
        users = {u["user_id"]: u for u in self.get(f"league/{league_id}/users") or []}
        with ThreadPoolExecutor(max_workers=8) as pool:
            weeks = list(range(1, regular_weeks + 1))
            by_week = dict(zip(weeks, pool.map(lambda w: self.get(f"league/{league_id}/matchups/{w}") or [], weeks)))
            winners_f = pool.submit(self.get, f"league/{league_id}/winners_bracket")
            losers_f = pool.submit(self.get, f"league/{league_id}/losers_bracket")
            current_f = (pool.submit(self.get, f"league/{league_id}/matchups/{current_week}")
                         if current_week > regular_weeks else None)
            players = self.all_players()
            winners, losers = winners_f.result() or [], losers_f.result() or []
            if current_f is not None:
                by_week[current_week] = current_f.result() or []

        me = self.get(f"user/{self.username}") if self.username else None
        my_user = (me or {}).get("user_id")

        teams, records, points_for, my_team, rostered = [], {}, {}, None, set()
        for r in rosters:
            tid = str(r["roster_id"])
            owner = users.get(r.get("owner_id")) or {}
            name = (owner.get("metadata") or {}).get("team_name") or owner.get("display_name") or f"Team {tid}"
            reserve = set(r.get("reserve") or [])
            roster = []
            for pid in r.get("players") or []:
                p = to_player(pid, players.get(pid), current_week, "IR" if pid in reserve else None)
                if p.positions:
                    roster.append(p)
                rostered.add(pid)
            teams.append(Team(id=tid, name=name, roster=roster, manager=owner.get("display_name")))
            s = r.get("settings") or {}
            records[tid] = Record(float(s.get("wins", 0)), float(s.get("losses", 0)), float(s.get("ties", 0)))
            points_for[tid] = float(s.get("fpts", 0)) + float(s.get("fpts_decimal", 0)) / 100
            if my_user and (r.get("owner_id") == my_user or my_user in (r.get("co_owners") or [])):
                my_team = tid

        schedule = [m for w in range(1, regular_weeks + 1) for m in pair_matchups(by_week.get(w, []), w)]
        playoff_matchups, eliminated = parse_brackets(winners, losers, playoff_start, round_type)
        schedule += playoff_matchups

        # Sleeper lists every rule the league scores (unscored ones at 0, or not at all): nothing else counts.
        scoring = only_league({k: float(v) for k, v in (raw.get("scoring_settings") or {}).items()})
        slots = parse_slots(raw.get("roster_positions") or [])

        # Projections for every player who could matter: rostered, plus anyone on an NFL team.
        candidates = [
            to_player(pid, info, current_week) for pid, info in players.items()
            if pid not in rostered and info.get("team") and info.get("active", True)
            and info.get("position") in POSITIONS
        ]
        candidates = [p for p in candidates if p.positions]
        nfl = NflProjections(season).load()
        everyone = [p for t in teams for p in t.roster] + candidates
        projections = nfl.build(everyone, "sleeper", scoring, current_week)
        candidates.sort(key=lambda p: projections.weekly_stats.get(p.id, {}).get("FPTS", 0.0), reverse=True)
        free_agents = [p for p in candidates[:FREE_AGENTS] if p.id in projections.weekly_stats]
        keep = {p.id for p in everyone if p not in candidates} | {p.id for p in free_agents}
        self._football = StaticFootballProjections(
            {k: v for k, v in projections.weekly_stats.items() if k in keep}, projections.byes,
            {k: v for k, v in projections.overrides.items() if k[0] in keep},
        )

        league = League(
            id=str(league_id), name=raw.get("name", "Sleeper league"), platform=Platform.SLEEPER,
            sport=Sport.FOOTBALL, season=season, teams=teams,
            scoring=ScoringSettings(ScoringType.H2H_POINTS, points=scoring, lineup_slots=slots),
            schedule=schedule, records=records, current_week=current_week,
            results=parse_results(by_week, current_week, regular_weeks),
            regular_season_weeks=regular_weeks, playoff_teams=int(settings.get("playoff_teams") or 6),
            free_agents=free_agents, my_team_id=my_team, scoring_notes=unmodeled_rules(scoring, slots),
        )
        try:
            league.rules = parse_transactions(
                [tr for w in (current_week - 1, current_week) if w >= 1
                 for tr in self.get(f"league/{league_id}/transactions/{w}") or []])
        except Exception as e:  # recent pickups only mark streaming spots
            log.warning("Couldn't read Sleeper transactions: %s", e)
        deadline = settings.get("trade_deadline")  # the last week trades are allowed; 99 means none
        if isinstance(deadline, int) and 0 < deadline < 99:
            league.rules.trade_deadline_week = deadline
        league.rules.faab_budget, league.rules.faab_left = parse_faab(settings, rosters)
        if current_week >= playoff_start and winners:
            league.playoff_seeds = playoff_seeds(winners, records, points_for)
            league.eliminated = eliminated

        try:
            entries = by_week.get(current_week) or self.get(f"league/{league_id}/matchups/{current_week}") or []
            league.progress = week_progress(
                entries, raw.get("roster_positions") or [], players, nfl.finished_teams(current_week), current_week,
            )
        except Exception as e:  # live scores are a refinement; the week can still be simulated whole
            log.warning("Couldn't read this week's Sleeper scores: %s", e)
        return league

    def live_week(self, league_id: str, season: int, week: int) -> LiveWeek:
        league = self.get(f"league/{league_id}")
        entries = self.get(f"league/{league_id}/matchups/{week}") or []
        return sleeper_live_week(entries, league.get("roster_positions") or [], week)

    def football_projections(self, league: League) -> StaticFootballProjections:
        if self._football is None:
            raise RuntimeError("load a Sleeper league first")
        return self._football
