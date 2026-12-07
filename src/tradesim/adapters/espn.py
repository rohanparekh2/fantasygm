"""ESPN Fantasy (NFL and NBA).

Setup: pip install -e '.[espn]'. Public leagues need only the league id.
Private leagues also need the espn_s2 and SWID cookies from your browser
(put them in .env as ESPN_S2 and ESPN_SWID); SWID also tells us which team is yours.

Uses `espn-api` for teams, rosters and players, plus its raw league response
for the schedule and settings it doesn't expose.

Football projections come from ESPN itself: each player's season average
blended with ESPN's projected average, in the league's own scoring, with
ESPN's projection for the current week when available.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from datetime import date, datetime
from typing import Any

from tradesim.adapters.base import PlatformAdapter, out_until_week
from tradesim.data.static import StaticFootballProjections
from tradesim.models import (
    Category,
    League,
    Matchup,
    Platform,
    Player,
    Record,
    ScoringSettings,
    ScoringType,
    Sport,
    Team,
    WeekProgress,
)
from tradesim.sports.basketball import NINE_CAT

log = logging.getLogger(__name__)

SLOT_NAMES = {
    Sport.FOOTBALL: {"RB/WR/TE": "FLEX", "OP": "SUPERFLEX", "D/ST": "DST", "BE": "BN"},
    Sport.BASKETBALL: {"UT": "UTIL", "BE": "BN", "IR": "IL"},
}
BASE_POSITIONS = {
    Sport.BASKETBALL: {"PG", "SG", "SF", "PF", "C"},
    Sport.FOOTBALL: {"QB", "RB", "WR", "TE", "K", "DST"},
}
# ESPN basketball stat name -> our category
NBA_CATEGORIES: dict[str, Category] = {c.stat: c for c in NINE_CAT}
FREE_AGENTS = 50
ACTUAL_WEIGHT = 0.5  # football: weight of season-to-date average vs. ESPN's projected average


def scoring_type(espn_type: str | None) -> ScoringType:
    t = (espn_type or "").upper()
    if "MOST" in t:
        return ScoringType.H2H_MOST_CATEGORIES
    if "CATEGOR" in t:
        return ScoringType.H2H_CATEGORIES
    if "POINTS" in t:
        return ScoringType.H2H_POINTS
    raise NotImplementedError(f"ESPN scoring type {espn_type!r} is not supported")


def football_progress(box_scores: list[Any], week: int) -> WeekProgress:
    """Points from players whose games are over, and the lineup slots they filled."""
    progress = WeekProgress(week=week)
    for box in box_scores:
        for team, lineup in ((box.home_team, box.home_lineup), (box.away_team, box.away_lineup)):
            if not team or isinstance(team, int):
                continue
            tid, points, used = str(team.team_id), 0.0, {}
            for p in lineup:
                if getattr(p, "game_played", 0) < 100:
                    continue
                progress.finished.add(f"espn:{p.playerId}")
                slot = SLOT_NAMES[Sport.FOOTBALL].get(p.slot_position, p.slot_position)
                if slot not in ("BN", "IR"):
                    points += float(p.points or 0.0)
                    used[slot] = used.get(slot, 0) + 1
            progress.team_stats[tid] = {"FPTS": points}
            progress.slots_used[tid] = used
    return progress


def basketball_progress(
    box_scores: list[Any], week: int, week_dates: dict[int, tuple[date, date]]
) -> WeekProgress | None:
    """Category totals so far this week (percentages only, for FG% and FT%), if the week has started."""
    span, today = week_dates.get(week), date.today()
    if not span or not span[0] <= today <= span[1]:
        return None
    progress = WeekProgress(week=week, as_of=today)
    for box in box_scores:
        for team, stats in ((box.home_team, getattr(box, "home_stats", {})), (box.away_team, getattr(box, "away_stats", {}))):
            if not team or isinstance(team, int):
                continue
            line = {}
            for name, entry in (stats or {}).items():
                value = entry.get("value") if isinstance(entry, dict) else entry
                if value is None:
                    continue
                key = NBA_CATEGORIES[name].stat if name in NBA_CATEGORIES else name
                line[key] = float(value)
            progress.team_stats[str(team.team_id)] = line
    return progress


def _playoff_kind(m: dict) -> str | None:
    tier = m.get("playoffTierType") or "NONE"
    if tier == "NONE":
        return None
    return "playoff" if tier == "WINNERS_BRACKET" else "consolation"


def parse_schedule(raw_schedule: list[dict], regular_weeks: int) -> list[Matchup]:
    """Regular-season matchups, plus playoff and consolation matchups once ESPN has set them."""
    out = []
    for m in raw_schedule:
        week = m.get("matchupPeriodId", 0)
        home, away = m.get("home", {}).get("teamId"), m.get("away", {}).get("teamId")
        if home is None or away is None:
            continue  # a bye
        kind = "regular" if week <= regular_weeks else _playoff_kind(m)
        if kind:
            out.append(Matchup(week, str(home), str(away), kind))
    return out


def parse_eliminated(raw_schedule: list[dict], regular_weeks: int) -> set[str]:
    """Teams that have lost a decided winners-bracket game."""
    out = set()
    for m in raw_schedule:
        if m.get("matchupPeriodId", 0) <= regular_weeks or _playoff_kind(m) != "playoff":
            continue
        home, away = m.get("home", {}).get("teamId"), m.get("away", {}).get("teamId")
        loser = {"HOME": away, "AWAY": home}.get(m.get("winner"))
        if loser is not None:
            out.add(str(loser))
    return out


def _swid_matches(owner: Any, swid: str) -> bool:
    owner_id = owner.get("id") if isinstance(owner, dict) else owner
    return str(owner_id).strip("{}").lower() == swid.strip("{}").lower()


class ESPNAdapter(PlatformAdapter):
    platform = Platform.ESPN

    def __init__(self, espn_s2: str | None = None, swid: str | None = None):
        self.espn_s2 = espn_s2
        self.swid = swid
        self._football: StaticFootballProjections | None = None

    def load_league(self, league_id: str, sport: Sport, season: int | None = None) -> League:
        if sport is Sport.FOOTBALL:
            from espn_api.football import League as EspnLeague
            from espn_api.football.constant import POSITION_MAP
            year = season  # ESPN football seasons are named by their start year
        else:
            from espn_api.basketball import League as EspnLeague
            from espn_api.basketball.constant import POSITION_MAP, STATS_MAP
            year = season + 1 if season else None  # ESPN basketball seasons are named by their end year
        if year is None:
            raise ValueError("season is required for ESPN leagues")

        lg = EspnLeague(league_id=int(league_id), year=year, espn_s2=self.espn_s2, swid=self.swid)
        raw = lg.espn_request.get_league()
        settings = raw["settings"]
        current_week = int(lg.currentMatchupPeriod)
        regular_weeks = int(lg.settings.reg_season_count)

        stype = scoring_type(settings["scoringSettings"].get("scoringType"))
        categories: tuple[Category, ...] = ()
        if sport is Sport.BASKETBALL and stype is not ScoringType.H2H_POINTS:
            names = [STATS_MAP.get(str(i["statId"]), str(i["statId"])) for i in settings["scoringSettings"]["scoringItems"]]
            unknown = [n for n in names if n not in NBA_CATEGORIES]
            if unknown:
                raise NotImplementedError(f"unsupported ESPN categories: {unknown}")
            categories = tuple(NBA_CATEGORIES[n] for n in names)
        slots: dict[str, int] = {}
        for slot_id, count in settings["rosterSettings"]["lineupSlotCounts"].items():
            label = POSITION_MAP.get(int(slot_id), str(slot_id))
            if count and label:
                name = SLOT_NAMES[sport].get(label, label)
                slots[name] = slots.get(name, 0) + int(count)

        week_dates = self._week_dates(lg) if sport is Sport.BASKETBALL else {}

        def week_of(d: date) -> int | None:
            return next((w for w, (s, e) in sorted(week_dates.items()) if d <= e), None)

        def to_player(p: Any) -> Player:
            label = SLOT_NAMES[sport]
            positions = {label.get(s, s) for s in [p.position, *getattr(p, "eligibleSlots", [])]}
            out_until = out_until_week(p.injuryStatus, label.get(p.lineupSlot, p.lineupSlot), current_week)
            ret = getattr(p, "expected_return_date", None)
            if out_until and ret and week_dates:
                out_until = week_of(ret) or out_until
            return Player(
                id=f"espn:{p.playerId}", name=p.name, sport=sport,
                positions=tuple(sorted(positions & BASE_POSITIONS[sport])),
                pro_team=p.proTeam, injury_status=p.injuryStatus, out_until_week=out_until,
            )

        teams, records, my_team = [], {}, None
        for t in lg.teams:
            tid = str(t.team_id)
            teams.append(Team(id=tid, name=t.team_name, roster=[to_player(p) for p in t.roster]))
            records[tid] = Record(float(t.wins), float(t.losses), float(t.ties))
            if self.swid and any(_swid_matches(o, self.swid) for o in getattr(t, "owners", [])):
                my_team = tid

        espn_free_agents = lg.free_agents(size=FREE_AGENTS)
        free_agents = [fa for p in espn_free_agents if (fa := to_player(p)).positions]

        league = League(
            id=str(league_id), name=lg.settings.name, platform=Platform.ESPN, sport=sport,
            season=season, teams=teams, scoring=ScoringSettings(stype, categories=categories, lineup_slots=slots),
            schedule=parse_schedule(raw.get("schedule", []), regular_weeks), records=records,
            current_week=current_week, regular_season_weeks=regular_weeks,
            playoff_teams=int(lg.settings.playoff_team_count), week_dates=week_dates,
            free_agents=free_agents, my_team_id=my_team,
        )
        if current_week > regular_weeks:
            league.playoff_seeds = {
                str(t.team_id): int(t.standing) for t in lg.teams
                if getattr(t, "standing", 0) and int(t.standing) <= league.playoff_teams
            }
            league.eliminated = parse_eliminated(raw.get("schedule", []), regular_weeks)
        if sport is Sport.FOOTBALL:
            players = [p for t in lg.teams for p in t.roster] + list(espn_free_agents)
            self._football = self._football_projections(players, current_week, int(lg.finalScoringPeriod))
        try:  # box scores exist for playoff weeks too
            league.progress = (
                football_progress(lg.box_scores(week=current_week), current_week)
                if sport is Sport.FOOTBALL
                else basketball_progress(lg.box_scores(matchup_period=current_week), current_week, week_dates)
            )
        except Exception as e:  # live stats are a refinement; the week can still be simulated whole
            log.warning("Couldn't read this week's ESPN box scores: %s", e)
        return league

    @staticmethod
    def _week_dates(lg: Any) -> dict[int, tuple[date, date]]:
        """Basketball matchup periods span many daily scoring periods; date them from the pro schedule."""
        day_of: dict[int, date] = {}
        for games in getattr(lg, "pro_schedule", {}).values():
            for period, entries in games.items():
                if entries:
                    day_of[int(period)] = datetime.fromtimestamp(entries[0]["date"] / 1000).date()
        out = {}
        for week, periods in (lg.settings.matchup_periods or {}).items():
            days = [day_of[int(p)] for p in periods if int(p) in day_of]
            if days:
                out[int(week)] = (min(days), max(days))
        return out

    @staticmethod
    def _football_projections(players: list[Any], current_week: int, final_week: int) -> StaticFootballProjections:
        weekly, overrides, game_weeks = {}, {}, defaultdict(set)
        for p in players:
            pid = f"espn:{p.playerId}"
            actual, projected = p.avg_points or 0.0, p.projected_avg_points or 0.0
            if actual and projected:
                pts = ACTUAL_WEIGHT * actual + (1 - ACTUAL_WEIGHT) * projected
            else:
                pts = actual or projected
            weekly[pid] = {"FPTS": float(pts)}
            this_week = p.stats.get(current_week, {}).get("projected_points")
            if this_week:
                overrides[(pid, current_week)] = {"FPTS": float(this_week)}
            for period in p.schedule:
                game_weeks[p.proTeam].add(int(period))
        byes = {team: set(range(1, final_week + 1)) - weeks for team, weeks in game_weeks.items() if weeks}
        return StaticFootballProjections(weekly, byes, overrides)

    def football_projections(self, league: League) -> StaticFootballProjections:
        if self._football is None:
            raise RuntimeError("load an ESPN football league first")
        return self._football
