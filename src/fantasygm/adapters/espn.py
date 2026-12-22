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
import time
from collections import Counter, defaultdict
from dataclasses import replace
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from fantasygm.adapters.base import PlatformAdapter, in_injured_slot, out_until_week
from fantasygm.data.static import StaticFootballProjections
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
    Team,
    LiveWeek,
    WeekProgress,
)
from fantasygm.sports.basketball import EXTRA_CATEGORIES, NINE_CAT, POINT_STATS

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
NBA_CATEGORIES: dict[str, Category] = {
    **{c.stat: c for c in NINE_CAT},
    **{name: EXTRA_CATEGORIES[ours] for name, ours in (
        ("FGM", "FGM"), ("FGA", "FGA"), ("FTM", "FTM"), ("FTA", "FTA"), ("3PA", "3PA"), ("3PT%", "3P%"),
        ("OREB", "OREB"), ("DREB", "DREB"), ("DD", "DD"), ("TD", "TD"), ("A/TO", "A/TO"), ("MIN", "MIN"))},
}
# ESPN basketball stat name -> [(our stat, multiplier)] for points leagues; missed shots are
# attempts minus makes.
NBA_POINT_STATS: dict[str, list[tuple[str, float]]] = {
    **{k: [(k, 1.0)] for k in POINT_STATS},
    "FGMI": [("FGA", 1.0), ("FGM", -1.0)], "FTMI": [("FTA", 1.0), ("FTM", -1.0)],
    "3PMI": [("3PA", 1.0), ("3PM", -1.0)],
}


def nba_points(items: list[dict], names: dict[str, str]) -> tuple[dict[str, float], list[str]]:
    """A points league's stat values (our stats) and the scored stats we can't project."""
    points: dict[str, float] = {}
    unmapped = []
    for item in items:
        name, value = names.get(str(item.get("statId")), str(item.get("statId"))), item.get("points")
        if not value:
            continue
        if name not in NBA_POINT_STATS:
            unmapped.append(name)
            continue
        for stat, mult in NBA_POINT_STATS[name]:
            points[stat] = points.get(stat, 0.0) + mult * float(value)
    return points, unmapped
FREE_AGENTS = 50
ACTUAL_WEIGHT = 0.5  # football: weight of season-to-date average vs. ESPN's projected average
MODEL_WEIGHT = 0.5  # football, "blend": weight of our nflverse model vs. ESPN's projection
PROJECTION_LOG_DIR = Path(".cache/projlog")  # ours vs ESPN's, per league (fantasygm compare-projections)

# ESPN football scoring stat id -> [(our scoring key, multiplier)]. "Every N yards" rules become
# per-yard points; field goals under 40 yards cover three of our distance keys.
ESPN_FOOTBALL_SCORING: dict[int, list[tuple[str, float]]] = {
    0: [("pass_att", 1)], 1: [("pass_cmp", 1)], 2: [("pass_inc", 1)], 3: [("pass_yd", 1)],
    4: [("pass_td", 1)], 5: [("pass_yd", 1 / 5)], 6: [("pass_yd", 1 / 10)], 7: [("pass_yd", 1 / 20)],
    8: [("pass_yd", 1 / 25)], 9: [("pass_yd", 1 / 50)], 10: [("pass_yd", 1 / 100)], 19: [("pass_2pt", 1)],
    20: [("pass_int", 1)], 23: [("rush_att", 1)], 24: [("rush_yd", 1)], 25: [("rush_td", 1)],
    26: [("rush_2pt", 1)], 27: [("rush_yd", 1 / 5)], 28: [("rush_yd", 1 / 10)], 29: [("rush_yd", 1 / 20)],
    30: [("rush_yd", 1 / 25)], 31: [("rush_yd", 1 / 50)], 32: [("rush_yd", 1 / 100)],
    41: [("rec", 1)], 42: [("rec_yd", 1)], 43: [("rec_td", 1)], 44: [("rec_2pt", 1)],
    47: [("rec_yd", 1 / 5)], 48: [("rec_yd", 1 / 10)], 49: [("rec_yd", 1 / 20)], 50: [("rec_yd", 1 / 25)],
    51: [("rec_yd", 1 / 50)], 52: [("rec_yd", 1 / 100)], 53: [("rec", 1)], 58: [("rec_tgt", 1)],
    72: [("fum_lost", 1)], 73: [("pass_int", 1), ("fum_lost", 1)], 64: [("pass_sack", 1)],
    74: [("fgm_50p", 1)], 77: [("fgm_40_49", 1)], 80: [("fgm_0_19", 1), ("fgm_20_29", 1), ("fgm_30_39", 1)],
    83: [("fgm_0_19", 1), ("fgm_20_29", 1), ("fgm_30_39", 1), ("fgm_40_49", 1), ("fgm_50p", 1)],
    85: [("fgmiss", 1)], 86: [("xpm", 1)], 88: [("xpmiss", 1)], 198: [("fgm_50_59", 1)], 201: [("fgm_60p", 1)],
    89: [("pts_allow_0", 1)], 90: [("pts_allow_1_6", 1)], 91: [("pts_allow_7_13", 1)], 92: [("pts_allow_14_17", 1)],
    121: [("pts_allow_18_21", 1)], 122: [("pts_allow_22_27", 1)], 123: [("pts_allow_28_34", 1)],
    124: [("pts_allow_35_45", 1)], 125: [("pts_allow_46p", 1)],
    127: [("yds_allow", 1)], 128: [("yds_allow_0_99", 1)], 129: [("yds_allow_100_199", 1)],
    130: [("yds_allow_200_299", 1)], 131: [("yds_allow_300_349", 1)], 132: [("yds_allow_350_399", 1)],
    133: [("yds_allow_400_449", 1)], 134: [("yds_allow_450_499", 1)], 135: [("yds_allow_500_549", 1)],
    136: [("yds_allow_550p", 1)],
    94: [("def_td", 1)], 95: [("int", 1)], 96: [("fum_rec", 1)], 97: [("blk_kick", 1)],
    98: [("safe", 1)], 99: [("sack", 1)], 106: [("ff", 1)],
}


# ESPN rules for kinds of one event our stats only count in total: a defensive touchdown is an
# interception return, a fumble return or a blocked kick, never two of them. Each kind's points count by
# how often it happens (NFL shares), so a league scoring all three at 6 scores a defensive TD 6, not 18.
ESPN_KINDS: dict[str, dict[int, float]] = {
    "def_td": {103: 0.55, 104: 0.35, 93: 0.10},  # interception, fumble, blocked-kick return TDs
    "def_st_td": {101: 0.4, 102: 0.6},  # kickoff and punt return TDs, by a team's defense/special teams
    "fgmiss": {82: 0.3, 79: 0.35, 76: 0.35},  # misses under 40, 40-49, 50+ (on top of any-miss, id 85)
}
ESPN_SCORED_IDS = set(ESPN_FOOTBALL_SCORING) | {i for kinds in ESPN_KINDS.values() for i in kinds}


def espn_football_scoring(scoring_format: list[dict]) -> dict[str, float]:
    """The league's scoring in fantasygm.data.nfl's keys, and only the league's: a rule it doesn't have is
    worth 0, never a standard value (ESPN lists every rule a league scores). Unmodeled rules are left out."""
    from fantasygm.data.nfl import only_league

    out: dict[str, float] = {}
    points = {int(item.get("id", -1)): float(item.get("points") or 0.0) for item in scoring_format}
    for sid, pts in points.items():
        for key, mult in ESPN_FOOTBALL_SCORING.get(sid, []):
            out[key] = out.get(key, 0.0) + pts * mult
    for key, kinds in ESPN_KINDS.items():
        if any(points.get(i) for i in kinds):
            out[key] = out.get(key, 0.0) + sum(share * points.get(i, 0.0) for i, share in kinds.items())
    return only_league(out)


def espn_scoring_notes(scoring_format: list[dict], slots: Any = ()) -> list[str]:
    """Rules in an ESPN league's scoring that the projections leave out, in plain words."""
    import re

    from fantasygm.data.nfl import unmodeled_rules
    try:
        from espn_api.football.constant import PLAYER_STATS_MAP
    except ImportError:
        PLAYER_STATS_MAP = {}
    unmapped = []
    for item in scoring_format:
        sid = int(item.get("id", -1))
        if item.get("points") and sid not in ESPN_SCORED_IDS:
            name = str(PLAYER_STATS_MAP.get(sid, f"stat {sid}"))
            name = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", name).lower()
            unmapped.append(re.sub(r"(?<=[a-z])(?=\d)", " ", name))  # "defensive400 to449" -> "defensive 400 to 449"
    # One note per rule, so the page can count them.
    return unmodeled_rules(espn_football_scoring(scoring_format), slots) + [f"Points for {u}" for u in unmapped]


def blend_projections(
    espn: StaticFootballProjections, model: StaticFootballProjections, weight: float = MODEL_WEIGHT
) -> StaticFootballProjections:
    """weight x model + (1 - weight) x ESPN, wherever both have a number; otherwise whichever does."""
    def mix(a: dict | None, b: dict | None) -> dict | None:
        if a and b:
            return {"FPTS": round(weight * b["FPTS"] + (1 - weight) * a["FPTS"], 2)}
        return b or a

    weekly = {pid: mix(espn.weekly_stats.get(pid), model.weekly_stats.get(pid))
              for pid in set(espn.weekly_stats) | set(model.weekly_stats)}
    overrides = {}
    for pid, week in set(espn.overrides) | set(model.overrides):
        a = espn.overrides.get((pid, week)) or espn.weekly_stats.get(pid)
        b = model.overrides.get((pid, week))
        if b is None and (pid, week) not in espn.overrides:
            continue
        overrides[(pid, week)] = mix(a, b)
    return StaticFootballProjections(weekly, espn.byes or model.byes, overrides, espn.opponents or model.opponents)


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
                pid = f"espn:{p.playerId}"
                progress.finished.add(pid)
                progress.player_points[pid] = float(p.points or 0.0)
                slot = SLOT_NAMES[Sport.FOOTBALL].get(p.slot_position, p.slot_position)
                if slot not in ("BN", "IR"):
                    points += float(p.points or 0.0)
                    used[slot] = used.get(slot, 0) + 1
                    progress.started[pid] = slot
            progress.team_stats[tid] = {"FPTS": points}
            progress.slots_used[tid] = used
    return progress


def espn_live_week(data: dict, week: int) -> LiveWeek:
    """ESPN's matchup scores (views mMatchupScore and mScoreboard for one scoring period) -> each team's
    lineup as set and every player's points so far, games still being played included."""
    from espn_api.football.constant import POSITION_MAP

    live = LiveWeek(week=week, fetched_at=time.time())
    for m in data.get("schedule") or []:
        for side in ("home", "away"):
            t = m.get(side)
            roster = (t or {}).get("rosterForCurrentScoringPeriod")
            if not roster:
                continue
            lineup: dict[str, str] = {}
            for e in roster.get("entries") or []:
                pid = f"espn:{e['playerId']}"
                label = POSITION_MAP.get(e.get("lineupSlotId"), str(e.get("lineupSlotId")))
                lineup[pid] = SLOT_NAMES[Sport.FOOTBALL].get(label, label)
                entry = e.get("playerPoolEntry") or {}
                player = entry.get("player") or {}
                week_stats = [x for x in player.get("stats") or []
                              if x.get("scoringPeriodId") == week and x.get("statSourceId") == 0]
                pts = week_stats[0].get("appliedTotal") if week_stats else entry.get("appliedStatTotal")
                live.points[pid] = float(pts or 0.0)
                status = player.get("injuryStatus")
                if isinstance(status, str) and status:
                    live.status[pid] = status
            live.lineups[str(t["teamId"])] = lineup
    return live


def basketball_progress(
    box_scores: list[Any], week: int, week_dates: dict[int, tuple[date, date]], points: bool = False
) -> WeekProgress | None:
    """Category totals so far this week (percentages only, for FG% and FT%), or fantasy points in
    a points league, if the week has started."""
    span, today = week_dates.get(week), date.today()
    if not span or not span[0] <= today <= span[1]:
        return None
    progress = WeekProgress(week=week, as_of=today)
    for box in box_scores:
        for team, stats in ((box.home_team, getattr(box, "home_stats", {})), (box.away_team, getattr(box, "away_stats", {}))):
            if not team or isinstance(team, int):
                continue
            if points:
                score = box.home_score if team is box.home_team else box.away_score
                progress.team_stats[str(team.team_id)] = {"FPTS": float(score or 0.0)}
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


def _kinds(raw_schedule: list[dict], regular_weeks: int, seeds: set[str] | None) -> list[str | None]:
    """Each game's kind ("regular", "playoff", "consolation", or None to leave out). ESPN marks the bracket
    with playoffTierType, but some responses leave it out: then, given the playoff teams (`seeds`), a game
    between two that are still alive is in the winners bracket and any other is consolation. Losers are
    taken out week by week, so a third-place game between two knocked-out teams isn't a playoff game."""
    kinds: list[str | None] = []
    alive = set(seeds or ())
    for week in sorted({m.get("matchupPeriodId", 0) for m in raw_schedule}):
        out_now = set()
        for i, m in enumerate(raw_schedule):
            if m.get("matchupPeriodId", 0) != week:
                continue
            home, away = m.get("home", {}).get("teamId"), m.get("away", {}).get("teamId")
            if week <= regular_weeks:
                kind = "regular"
            elif m.get("playoffTierType") is not None or not seeds:
                kind = _playoff_kind(m)
            elif home is not None and away is not None:
                kind = "playoff" if {str(home), str(away)} <= alive else "consolation"
            else:
                kind = None
            kinds.append((i, kind))
            loser = {"HOME": away, "AWAY": home}.get(m.get("winner"))
            if kind == "playoff" and loser is not None:
                out_now.add(str(loser))
        alive -= out_now
    order = dict(kinds)
    return [order.get(i) for i in range(len(raw_schedule))]


def parse_schedule(raw_schedule: list[dict], regular_weeks: int, seeds: set[str] | None = None) -> list[Matchup]:
    """Regular-season matchups, plus playoff and consolation matchups once ESPN has set them."""
    out = []
    for m, kind in zip(raw_schedule, _kinds(raw_schedule, regular_weeks, seeds)):
        week = m.get("matchupPeriodId", 0)
        home, away = m.get("home", {}).get("teamId"), m.get("away", {}).get("teamId")
        if home is None or away is None:
            continue  # a bye
        if kind:
            out.append(Matchup(week, str(home), str(away), kind))
    return out


def parse_results(raw_schedule: list[dict], regular_weeks: int, current_week: int,
                  stat_names: dict[str, str] | None = None) -> dict[int, dict[str, dict[str, float]]]:
    """Each team's final line in the regular-season weeks already played: points (FPTS), or, with
    `stat_names` (ESPN stat id -> name) in a category league, the category totals."""
    out: dict[int, dict[str, dict[str, float]]] = {}
    for m in raw_schedule:
        week = m.get("matchupPeriodId", 0)
        if not week or week >= current_week or week > regular_weeks:
            continue
        for side in ("home", "away"):
            team = m.get(side) or {}
            if team.get("teamId") is None:
                continue
            if stat_names is None:
                if team.get("totalPoints") is not None:
                    out.setdefault(week, {})[str(team["teamId"])] = {"FPTS": float(team["totalPoints"])}
                continue
            line = {}
            for sid, entry in ((team.get("cumulativeScore") or {}).get("scoreByStat") or {}).items():
                name = stat_names.get(str(sid))
                value = entry.get("score") if isinstance(entry, dict) else None
                if name in NBA_CATEGORIES and value is not None:
                    line[NBA_CATEGORIES[name].stat] = float(value)
            if line:
                out.setdefault(week, {})[str(team["teamId"])] = line
    return out


def parse_eliminated(raw_schedule: list[dict], regular_weeks: int, seeds: set[str] | None = None) -> set[str]:
    """Teams that have lost a decided winners-bracket game."""
    out = set()
    for m, kind in zip(raw_schedule, _kinds(raw_schedule, regular_weeks, seeds)):
        if m.get("matchupPeriodId", 0) <= regular_weeks or kind != "playoff":
            continue
        home, away = m.get("home", {}).get("teamId"), m.get("away", {}).get("teamId")
        loser = {"HOME": away, "AWAY": home}.get(m.get("winner"))
        if loser is not None:
            out.add(str(loser))
    return out


def parse_rules(raw: dict, current_week: int, activity: list[Any] = (), week_end: date | None = None) -> LeagueRules:
    """Pickup limits from acquisitionSettings (-1 or missing: none), each team's pickups from its
    transactionCounter, and recent pickups from the league's activity feed. ESPN pickups can play
    the same day. A matchup limit "per scoring period" (basketball) is a limit a day."""
    acq = (raw.get("settings") or {}).get("acquisitionSettings") or {}

    def limit(key: str) -> int | None:
        v = acq.get(key)
        return int(v) if isinstance(v, (int, float)) and v > 0 else None

    per_matchup = limit("matchupAcquisitionLimit")
    daily = bool(acq.get("matchupLimitPerScoringPeriod")) and per_matchup is not None
    rules = LeagueRules(adds_per_week=None if daily else per_matchup, adds_per_season=limit("acquisitionLimit"),
                        adds_per_day=per_matchup if daily else None, week_end=week_end if daily else None)
    deadline = ((raw.get("settings") or {}).get("tradeSettings") or {}).get("deadlineDate")
    if isinstance(deadline, (int, float)) and deadline > 0:
        rules.trade_deadline = datetime.fromtimestamp(deadline / 1000, timezone.utc)
    budget = acq.get("acquisitionBudget")
    if acq.get("isUsingAcquisitionBudget") and isinstance(budget, (int, float)) and budget > 0:
        rules.faab_budget = float(budget)
    for team in raw.get("teams") or []:
        tid, counter = str(team.get("id")), team.get("transactionCounter") or {}
        rules.adds_this_week[tid] = int((counter.get("matchupAcquisitionTotals") or {}).get(str(current_week), 0))
        rules.adds_this_season[tid] = int(counter.get("acquisitions") or 0)
        if rules.faab_budget is not None:
            rules.faab_left[tid] = rules.faab_budget - float(counter.get("acquisitionBudgetSpent") or 0)
    for act in activity:
        when = getattr(act, "date", None)
        if not when:
            continue
        day = datetime.fromtimestamp(int(when) / 1000).date()
        # espn-api 1.0 appends a fourth item (bid amount or position): use only the first three.
        for team, action, player, *_ in getattr(act, "actions", ()):
            if "ADDED" in str(action) and team is not None and player is not None:
                pid = getattr(player, "playerId", None)
                if pid is not None:
                    rules.recent_adds.setdefault(str(team.team_id), []).append((f"espn:{pid}", day))
    return rules


def _swid_matches(owner: Any, swid: str) -> bool:
    owner_id = owner.get("id") if isinstance(owner, dict) else owner
    return str(owner_id).strip("{}").lower() == swid.strip("{}").lower()


def log_projections(
    path: Path, players: list[Any], week: int, espn: StaticFootballProjections, model: StaticFootballProjections,
) -> None:
    """Write down ESPN's and our projections for `week` before kickoff, and final scores for
    earlier weeks, so `fantasygm compare-projections` can score both (fantasygm.data.projlog)."""
    from fantasygm.data.projlog import Projection, ProjectionLog

    try:
        plog = ProjectionLog(path)
        rows, actuals = [], {}
        for p in players:
            pid = f"espn:{p.playerId}"
            game = p.schedule.get(week) or p.schedule.get(str(week)) or {}
            ours = model.overrides.get((pid, week), {}).get("FPTS")
            theirs = espn.overrides.get((pid, week), {}).get("FPTS")
            rows.append(Projection(pid, p.name, p.position, game.get("date"), theirs, ours))
            for w, s in p.stats.items():
                if isinstance(w, int) and 0 < w < week and s.get("points") is not None:
                    actuals[(pid, w)] = s["points"]
        plog.record(week, rows)
        plog.record_actuals(actuals)
    except Exception as e:  # bookkeeping; never worth failing a league load over
        log.warning("Couldn't log projections: %s", e)


ESPN_TZ = ZoneInfo("America/New_York")  # NBA game times, read as the date they're played on


def espn_week_dates(opening: date, matchup_periods: dict, final: date | None = None) -> dict[int, tuple[date, date]]:
    """Matchup week -> (first day, last day). `matchup_periods` is ESPN's {"1": [1], ..., "19": [19, 20]}:
    each matchup's calendar weeks. Week 1 runs from opening day to the Sunday after it; week k from
    the Monday k-1 weeks after that week's start, through Sunday."""
    first_sunday = opening + timedelta(days=(6 - opening.weekday()) % 7)

    def span(week: int) -> tuple[date, date]:
        if week <= 1:
            return opening, first_sunday
        monday = first_sunday + timedelta(days=1 + 7 * (week - 2))
        return monday, monday + timedelta(days=6)

    out = {}
    for matchup, weeks in matchup_periods.items():
        weeks = [int(w) for w in weeks] or [int(matchup)]
        first, last = span(min(weeks))[0], span(max(weeks))[1]
        if final is not None:
            last = min(last, final)
        out[int(matchup)] = (first, last)
    return out


class ESPNAdapter(PlatformAdapter):
    platform = Platform.ESPN

    def __init__(self, espn_s2: str | None = None, swid: str | None = None, football_projections: str = "blend"):
        self.espn_s2 = espn_s2
        self.swid = swid
        self.projection_source = football_projections  # "blend", "model" or "espn"
        self._football: StaticFootballProjections | None = None
        self._model: StaticFootballProjections | None = None  # our model alone, before blending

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
        points: dict[str, float] = {}
        notes: list[str] = []
        items = settings["scoringSettings"]["scoringItems"]
        if sport is Sport.BASKETBALL and stype is not ScoringType.H2H_POINTS:
            names = [STATS_MAP.get(str(i["statId"]), str(i["statId"])) for i in items]
            unknown = [n for n in names if n not in NBA_CATEGORIES]
            if unknown:
                raise NotImplementedError(f"unsupported ESPN categories: {unknown}")
            categories = tuple(
                replace(NBA_CATEGORIES[n], higher_is_better=not i["isReverseItem"]) if "isReverseItem" in i
                else NBA_CATEGORIES[n] for n, i in zip(names, items))
        elif sport is Sport.BASKETBALL:
            points, unmapped = nba_points(items, STATS_MAP)
            if unmapped:
                notes.append("not projected: " + ", ".join(unmapped))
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
            slot = label.get(p.lineupSlot, p.lineupSlot)
            # ESPN gives defenses an empty list instead of a status.
            status = p.injuryStatus if isinstance(p.injuryStatus, str) and p.injuryStatus else None
            out_until = out_until_week(status, slot, current_week)
            ret = getattr(p, "expected_return_date", None)
            if out_until and ret and week_dates:
                out_until = week_of(ret) or out_until
            from fantasygm.data import news

            return news.adjust(Player(
                id=f"espn:{p.playerId}", name=p.name, sport=sport,
                positions=tuple(sorted(positions & BASE_POSITIONS[sport])),
                pro_team=p.proTeam, injury_status=status, out_until_week=out_until,
                injured_slot=in_injured_slot(slot),
            ), current_week)

        teams, records, my_team = [], {}, None
        for t in lg.teams:
            tid = str(t.team_id)
            teams.append(Team(id=tid, name=(t.team_name or "").strip() or f"Team {tid}", roster=[to_player(p) for p in t.roster]))
            records[tid] = Record(float(t.wins), float(t.losses), float(t.ties))
            if self.swid and any(_swid_matches(o, self.swid) for o in getattr(t, "owners", [])):
                my_team = tid

        espn_free_agents = lg.free_agents(size=FREE_AGENTS)
        free_agents = [fa for p in espn_free_agents if (fa := to_player(p)).positions]

        stat_names = None
        if sport is Sport.BASKETBALL and stype is not ScoringType.H2H_POINTS:
            from espn_api.basketball.constant import STATS_MAP
            stat_names = {str(k): v for k, v in STATS_MAP.items()}
        league = League(
            id=str(league_id), name=(lg.settings.name or "").strip(), platform=Platform.ESPN, sport=sport,
            season=season, teams=teams,
            scoring=ScoringSettings(stype, categories=categories, points=points, lineup_slots=slots),
            schedule=parse_schedule(raw.get("schedule", []), regular_weeks), records=records,
            current_week=current_week, regular_season_weeks=regular_weeks,
            playoff_teams=int(lg.settings.playoff_team_count), week_dates=week_dates,
            free_agents=free_agents, my_team_id=my_team, scoring_notes=notes,
            results=parse_results(raw.get("schedule", []), regular_weeks, current_week, stat_names),
        )
        try:
            activity = lg.recent_activity(size=50, msg_type="FA") if hasattr(lg, "recent_activity") else []
        except Exception as e:  # recent pickups only mark streaming spots
            log.warning("Couldn't read ESPN recent activity: %s", e)
            activity = []
        league.rules = parse_rules(raw, current_week, activity, (week_dates.get(current_week) or (None, None))[1])
        if current_week > regular_weeks:
            league.playoff_seeds = {
                str(t.team_id): int(t.standing) for t in lg.teams
                if getattr(t, "standing", 0) and int(t.standing) <= league.playoff_teams
            }
            seeded = set(league.playoff_seeds)
            league.schedule = parse_schedule(raw.get("schedule", []), regular_weeks, seeded)
            league.eliminated = parse_eliminated(raw.get("schedule", []), regular_weeks, seeded)
        if sport is Sport.FOOTBALL:
            try:
                league.scoring_notes = espn_scoring_notes(lg.settings.scoring_format, slots)
            except Exception as e:  # informational only
                log.warning("Couldn't read the league's scoring rules: %s", e)
            players = [p for t in lg.teams for p in t.roster] + list(espn_free_agents)
            self._football = self._football_projections(players, current_week, int(lg.finalScoringPeriod))
            # ESPN's own number doesn't know a player is ruled out (by the news): don't let it count.
            from fantasygm.data.nflavail import platform_status
            for pl in [*league.all_players]:
                if platform_status(pl.injury_status) == "Out" and pl.available(current_week):
                    self._football.overrides[(pl.id, current_week)] = {"FPTS": 0.0}
            if self.projection_source != "espn":
                espn_only = self._football
                self._football = self._with_model(self._football, league, lg)
                if self._model is not None:
                    log_projections(PROJECTION_LOG_DIR / f"espn-{league_id}-{league.season}.jsonl",
                                    players, current_week, espn_only, self._model)
        try:  # box scores exist for playoff weeks too
            league.progress = (
                football_progress(lg.box_scores(week=current_week), current_week)
                if sport is Sport.FOOTBALL
                else basketball_progress(lg.box_scores(matchup_period=current_week), current_week, week_dates,
                                         points=bool(points))
            )
        except Exception as e:  # live stats are a refinement; the week can still be simulated whole
            log.warning("Couldn't read this week's ESPN box scores: %s", e)
        return league

    def live_week(self, league_id: str, season: int, week: int) -> LiveWeek:
        from espn_api.requests.espn_requests import EspnFantasyRequests

        cookies = {"espn_s2": self.espn_s2, "SWID": self.swid} if self.espn_s2 and self.swid else None
        req = EspnFantasyRequests(sport="nfl", year=season, league_id=int(league_id), cookies=cookies)
        data = req.league_get(params={"view": ["mMatchupScore", "mScoreboard"], "scoringPeriodId": week})
        return espn_live_week(data, week)

    @staticmethod
    def _week_dates(lg: Any) -> dict[int, tuple[date, date]]:
        """Basketball matchup weeks, dated. ESPN's daily scoring period N is opening day plus N-1 days
        (opening day is read off the pro schedule). The league's matchup periods are lists of calendar
        weeks, Monday to Sunday, the first running from opening day to that Sunday; a playoff round
        can take two. See espn_week_dates."""
        offsets: Counter[date] = Counter()
        for games in getattr(lg, "pro_schedule", {}).values():
            for period, entries in games.items():
                for e in entries[:1]:
                    day = datetime.fromtimestamp(e["date"] / 1000, ESPN_TZ).date()
                    offsets[day - timedelta(days=int(period) - 1)] += 1
        if not offsets:
            return {}
        opening = offsets.most_common(1)[0][0]
        final = opening + timedelta(days=int(getattr(lg, "finalScoringPeriod", 0) or 0) - 1)
        return espn_week_dates(opening, lg.settings.matchup_periods or {}, final if final > opening else None)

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

    def _with_model(self, espn: StaticFootballProjections, league: League, lg: Any) -> StaticFootballProjections:
        """Add projections from the nflverse model (fantasygm.data.nfl), in this league's scoring."""
        try:
            from fantasygm.data.nfl import NflProjections
            nfl = NflProjections(league.season).load()
            scoring = espn_football_scoring(lg.settings.scoring_format)
            model = nfl.build(league.all_players, "espn", scoring, league.current_week)
        except Exception as e:  # the model is an extra; ESPN's own projections still work
            log.warning("Couldn't build nflverse projections, using ESPN's: %s", e)
            self._model = None
            return espn
        self._model = model
        if self.projection_source == "model":
            return StaticFootballProjections(
                {**espn.weekly_stats, **model.weekly_stats}, espn.byes or model.byes, model.overrides,
                model.opponents,
            )
        return blend_projections(espn, model)

    def football_projections(self, league: League) -> StaticFootballProjections:
        if self._football is None:
            raise RuntimeError("load an ESPN football league first")
        return self._football
