"""Demo leagues: realistic mid-season leagues anyone can explore without logging in.

Basketball drafts real NBA players (with real projections and the real NBA
schedule) into ten fictional teams. Football uses synthetic players. In both,
the weeks before this one are played out once to produce standings.
"""

from __future__ import annotations

import logging
import os
from datetime import date, datetime, timedelta, timezone

import numpy as np

from fantasygm.fake import FOOTBALL_POINTS_RANGE, fake_basketball_league, fake_football_league, round_robin
from fantasygm.models import (
    League, Platform, Player, Record, ScoringSettings, ScoringType, Sport, Team, WeekProgress,
)
from fantasygm.randomness import RandomSource
from fantasygm.sports import NINE_CAT, BasketballModule, FootballModule, SportModule, category_zscores
from fantasygm.sports.lineup import assign_lineup

log = logging.getLogger(__name__)

TEAM_NAMES = [
    "Glass Cleaners", "Pick and Pop", "Corner Threes", "Full Court Press", "Bench Mob",
    "Fast Breakers", "Post Up Kings", "Triple Threats", "Lob City Limited", "The Process",
]
FOOTBALL_TEAM_NAMES = [
    "Air Raid", "Ground and Pound", "Red Zone Regulars", "Hail Marys", "Blitz Brigade",
    "Two-Minute Drill", "Play Action", "Fourth and Long", "Sunday Scaries", "Waiver Wire Heroes",
]
FIRST_NAMES = [
    "Marcus", "Jalen", "Tyler", "DeShawn", "Caleb", "Andre", "Jordan", "Isaiah", "Malik", "Trevor",
    "Brandon", "Elijah", "Cameron", "Darius", "Xavier", "Logan", "Noah", "Jaylen", "Devin", "Austin",
    "Terrell", "Corey", "Mason", "Quentin", "Derrick", "Hunter", "Owen", "Reggie", "Tristan", "Zion",
]
LAST_NAMES = [
    "Hill", "Carter", "Brooks", "Reed", "Coleman", "Hayes", "Bryant", "Ward", "Foster", "Jenkins",
    "Price", "Sanders", "Hughes", "Bennett", "Wallace", "Porter", "Graham", "Mitchell", "Barnes", "Fisher",
    "Holland", "Sutton", "Whitaker", "Dawson", "Marsh", "Lowry", "Pruitt", "Kessler", "Odom", "Vance",
]
NFL_TEAMS = [
    "ARI", "ATL", "BAL", "BUF", "CAR", "CHI", "CIN", "CLE", "DAL", "DEN", "DET", "GB", "HOU", "IND", "JAX", "KC",
    "LAC", "LAR", "LV", "MIA", "MIN", "NE", "NO", "NYG", "NYJ", "PHI", "PIT", "SEA", "SF", "TB", "TEN", "WAS",
]
LINEUP = {"PG": 1, "SG": 1, "G": 1, "SF": 1, "PF": 1, "F": 1, "C": 2, "UTIL": 2, "BN": 3}


def play_weeks(league: League, sport: SportModule, seed: int = 0) -> dict[str, Record]:
    """Play every week before the current one once, and return the resulting standings. Each team's
    line from those weeks is kept as the league's results, for luck."""
    rand = RandomSource(seed + 10_000)
    records = {t.id: Record() for t in league.teams}
    for m in league.schedule:
        if m.week >= league.current_week:
            continue
        a = sport.sample_team_week(league.team(m.team_a), m.week, league, rand, 1)
        b = sport.sample_team_week(league.team(m.team_b), m.week, league, rand, 1)
        r = sport.score_matchup(a, b, league.scoring)
        if m.kind == "regular":
            week = league.results.setdefault(m.week, {})
            week[m.team_a] = {k: float(v[0]) for k, v in a.items()}
            week[m.team_b] = {k: float(v[0]) for k, v in b.items()}
        for tid, w, l in ((m.team_a, r.wins, r.losses), (m.team_b, r.losses, r.wins)):
            records[tid].wins += float(w[0])
            records[tid].losses += float(l[0])
            records[tid].ties += float(r.ties[0])
    return records


def give_budgets(league: League, seed: int = 0, budget: float = 100.0) -> None:
    """A $100 waiver budget, with each team having spent some of it by now."""
    rng = np.random.default_rng(seed + 20_000)
    played = (league.current_week - 1) / max(league.regular_season_weeks, 1)
    league.rules.faab_budget = budget
    league.rules.faab_left = {t.id: float(round(budget - rng.uniform(0.2, 1.0) * played * budget))
                              for t in league.teams}


def start_week(league: League, sport: SportModule, as_of: date | None, seed: int = 0) -> None:
    """Basketball: mark days before `as_of` as played, with one random draw of what each team scored."""
    week = league.current_week
    league.progress = WeekProgress(week=week, as_of=as_of)
    rng = np.random.default_rng(seed + 20_000)
    for team in league.teams:
        by_id = {p.id: p for p in team.roster}
        totals: dict[str, float] = {}
        for pid, games in sport.games_counted(team, week, league, "played").items():
            per_game = sport.projections.per_game(by_id[pid])
            if games <= 0 or not per_game:
                continue
            drawn = {}
            for stat in ("FGA", "FTA", "3PM", "PTS", "REB", "AST", "STL", "BLK", "TO"):
                mean = per_game.get(stat, 0.0) * games
                drawn[stat] = max(round(rng.normal(mean, 0.4 * mean)), 0)
            for makes, attempts in (("FGM", "FGA"), ("FTM", "FTA")):
                pct = per_game[makes] / per_game[attempts] if per_game.get(attempts) else 0.0
                drawn[makes] = int(rng.binomial(drawn[attempts], min(max(pct, 0.0), 1.0)))
            for stat, value in drawn.items():
                totals[stat] = totals.get(stat, 0.0) + float(value)
        league.progress.team_stats[team.id] = totals


def _invent_names(rng: np.random.Generator, n: int) -> list[str]:
    pairs = [(f, l) for f in FIRST_NAMES for l in LAST_NAMES]
    picks = rng.choice(len(pairs), size=n, replace=False)
    return [f"{pairs[i][0]} {pairs[i][1]}" for i in picks]


def _week_containing(week_dates: dict[int, tuple[date, date]], day: date, last: int) -> int:
    for w, (start, end) in week_dates.items():
        if start <= day <= end:
            return min(max(w, 2), last)
    return 2 if day < week_dates[1][0] else last


# --- Basketball ---

def demo_basketball(seed: int = 0, today: date | None = None, real_players: bool = True) -> tuple[League, SportModule]:
    """A 10-team 9-cat league in progress. Real NBA players when NBA.com is reachable, else synthetic.
    FANTASYGM_OFFLINE=1 skips NBA.com (the tests set it: an unreachable NBA.com costs a minute's timeout)."""
    if real_players and os.getenv("FANTASYGM_OFFLINE", "").lower() not in ("1", "true", "yes"):
        try:
            return _real_nba_league(seed, today or date.today())
        except Exception as e:  # network down, NBA.com changed: the demo should still work
            log.warning("Couldn't load NBA data for the demo (%s); using synthetic players.", e)
    return _synthetic_basketball(seed)


def _real_nba_league(seed: int, today: date) -> tuple[League, SportModule]:
    from fantasygm.data.nba import NbaProjections
    from fantasygm.loader import current_season

    rng = np.random.default_rng(seed)
    proj = NbaProjections(current_season(Sport.BASKETBALL, today), {}).load()
    opening = min(d for days in proj.team_dates.values() for d in days)
    start = opening - timedelta(days=opening.weekday())  # fantasy weeks run Monday to Sunday
    regular_weeks, playoff_teams = 19, 6
    proj.week_dates = {
        w: (start + timedelta(weeks=w - 1), start + timedelta(weeks=w - 1, days=6))
        for w in range(1, regular_weeks + 4)
    }

    positions = proj.load_positions()
    pool = [
        Player(f"nba:{i}", proj.names[i], Sport.BASKETBALL, positions[i], proj.team_of[i])
        for i in proj.projections if i in positions and isinstance(proj.team_of.get(i), str)
    ]
    proj.player_map.update({p.id: int(p.id.split(":")[1]) for p in pool})
    z = category_zscores(pool, proj)
    available = sorted(pool, key=lambda p: sum(z[p.id].values()), reverse=True)[:200]

    # Snake draft where each manager takes one of the best three left, so teams differ in build.
    teams = [Team(f"t{i}", name) for i, name in enumerate(TEAM_NAMES)]
    for rnd in range(13):
        for team in teams if rnd % 2 == 0 else teams[::-1]:
            pick = available.pop(int(rng.choice(3, p=[0.6, 0.25, 0.15])))
            team.roster.append(pick)

    league = League(
        id="demo-nba", name="Demo 9-Cat League", platform=Platform.FAKE, sport=Sport.BASKETBALL,
        season=proj.season, teams=teams,
        scoring=ScoringSettings(ScoringType.H2H_CATEGORIES, categories=NINE_CAT, lineup_slots=dict(LINEUP)),
        schedule=round_robin([t.id for t in teams], regular_weeks), records={},
        current_week=_week_containing(proj.week_dates, today, regular_weeks),
        regular_season_weeks=regular_weeks, playoff_teams=playoff_teams,
        week_dates=proj.week_dates, free_agents=available[:40], my_team_id="t0",
    )
    sport = BasketballModule(proj)
    league.records = play_weeks(league, sport, seed)
    give_budgets(league, seed)
    start_week(league, sport, today, seed)
    return league, sport


def _synthetic_basketball(seed: int) -> tuple[League, SportModule]:
    rng = np.random.default_rng(seed)
    league, proj = fake_basketball_league(seed=seed)
    for p, name in zip(league.all_players, _invent_names(rng, len(league.all_players))):
        p.name = name
    for t, name in zip(league.teams, TEAM_NAMES):
        t.name = name
    league.name, league.id, league.current_week = "Demo 9-Cat League", "demo-nba", 9
    sport = BasketballModule(proj)
    league.records = play_weeks(league, sport, seed)
    give_budgets(league, seed)
    start_week(league, sport, league.week_dates[9][0] + timedelta(days=3), seed)  # Thursday
    return league, sport


# --- Football ---

def demo_football(seed: int = 0) -> tuple[League, SportModule]:
    """A 10-team points league in week 10 of 14, with synthetic players."""
    rng = np.random.default_rng(seed)
    league, proj = fake_football_league(seed=seed)
    codes = dict(zip(sorted(proj.byes), NFL_TEAMS))
    proj.byes = {codes[k]: v for k, v in proj.byes.items()}
    for p, name in zip(league.all_players, _invent_names(rng, len(league.all_players))):
        p.name = name if "DST" not in p.positions else f"{codes[p.pro_team]} D/ST"
        p.pro_team = codes[p.pro_team]
    for t, name in zip(league.teams, FOOTBALL_TEAM_NAMES):
        t.name = name
    league.name, league.id, league.current_week = "Demo Football League", "demo-nfl", 10

    # A thin waiver wire: a few replacement-level players per position.
    fa_names = iter(_invent_names(np.random.default_rng(seed + 1), 40))
    for pos, (lo, hi) in FOOTBALL_POINTS_RANGE.items():
        for j in range(4 if pos in ("RB", "WR") else 2):
            pid = f"nfl:fa{pos}{j}"
            team = NFL_TEAMS[int(rng.integers(len(NFL_TEAMS)))]
            proj.weekly_stats[pid] = {"FPTS": float(rng.uniform(lo, lo + (hi - lo) * 0.35))}
            name = f"{team} D/ST" if pos == "DST" else next(fa_names)
            league.free_agents.append(Player(pid, name, Sport.FOOTBALL, (pos,), team))
    sport = FootballModule(proj)
    league.records = play_weeks(league, sport, seed)
    give_budgets(league, seed)
    _sunday_afternoon(league, sport, seed)
    return league, sport


def _sunday_afternoon(league: League, sport: FootballModule, seed: int) -> None:
    """Football: the early games are over. Their players' points are in; everyone else is still to play."""
    rng = np.random.default_rng(seed + 30_000)
    week = league.current_week
    done_teams = set(rng.choice(NFL_TEAMS, size=18, replace=False))
    progress = WeekProgress(week=week)
    progress.finished = {p.id for p in league.all_players if p.pro_team in done_teams}
    for team in league.teams:
        candidates = [(p, pts) for p in team.roster if (pts := sport._week_points(p, week, league)) is not None]
        scored, used = 0.0, {}
        for slot, p, mean in assign_lineup(candidates, league.scoring.lineup_slots):
            if p.id in progress.finished:
                pts = round(max(float(rng.normal(mean, sport.spread(p, mean))), 0.0), 2)
                scored += pts
                used[slot] = used.get(slot, 0) + 1
                progress.started[p.id], progress.player_points[p.id] = slot, pts
        progress.team_stats[team.id] = {"FPTS": round(scored, 2)}
        progress.slots_used[team.id] = used
    league.progress = progress


def demo_live(league: League, sport: FootballModule, now: datetime | None = None):
    """The demo football league on a Sunday afternoon, for game day: the games _sunday_afternoon
    finished are over, a few are being played and the rest kick off later. Returns (LiveWeek, games)."""
    from fantasygm.data.nfl import nflverse_team
    from fantasygm.data.nflgames import NflGame
    from fantasygm.models import LiveWeek
    from fantasygm.sports.lineup import remaining_slots

    now = now or datetime.now(timezone.utc)
    week = league.current_week
    progress = league.progress
    rng = np.random.default_rng(week)
    done = sorted({p.pro_team for p in league.all_players if p.id in progress.finished and p.pro_team})
    rest = [t for t in NFL_TEAMS if t not in done]
    rng.shuffle(rest)
    games: dict[str, NflGame] = {}

    def game(a: str, b: str, state: str, left: float, kickoff: datetime, detail: str) -> None:
        sa, sb = (None, None) if state == "pre" else (int(rng.integers(3, 35)), int(rng.integers(3, 35)))
        a, b = nflverse_team(a), nflverse_team(b)
        games[a] = NflGame(a, b, True, kickoff, state, left, detail, sa, sb)
        games[b] = NflGame(b, a, False, kickoff, state, left, detail, sb, sa)

    if len(done) % 2:  # pair the odd team out with a team nobody in the league plays for
        used = {p.pro_team for p in league.all_players}
        spare = next((t for t in rest if t not in used), None)
        if spare is not None:
            rest.remove(spare)
            done.append(spare)
    for a, b in zip(done[::2], done[1::2]):
        game(a, b, "post", 0.0, now - timedelta(hours=5), "Final")
    lefts = (0.6, 0.35, 0.1)
    for i, (a, b) in enumerate(zip(rest[::2], rest[1::2])):
        if i < len(lefts):
            left = lefts[i]
            quarter = min(4, int((1 - left) * 4) + 1)
            clock = int(left * 3600 - (4 - quarter) * 900)  # seconds left in the quarter
            game(a, b, "in", left, now - timedelta(hours=3 * (1 - left)), f"Q{quarter} {clock // 60}:{clock % 60:02d}")
        else:
            hours = (1.5, 1.5, 4.5, 8.0)[(i - len(lefts)) % 4]
            game(a, b, "pre", 1.0, now + timedelta(hours=hours), "Later today")

    live = LiveWeek(week=week, fetched_at=now.timestamp())
    for team in league.teams:
        lineup = {p.id: ("IR" if p.injured_slot else "BN") for p in team.roster}
        lineup.update({pid: slot for pid, slot in progress.started.items() if pid in lineup})
        open_slots = remaining_slots(league.scoring.lineup_slots, progress.slots_used.get(team.id))
        todo = [(p, pts) for p in team.roster if p.id not in progress.finished
                and (pts := sport.week_points(p, week, league)) is not None]
        lineup.update({p.id: slot for slot, p, _ in assign_lineup(todo, open_slots)})
        live.lineups[team.id] = lineup
        for p in team.roster:
            g = games.get(nflverse_team(p.pro_team))
            if p.id in progress.player_points:
                live.points[p.id] = progress.player_points[p.id]
            elif g is not None and g.state != "pre":
                mean = sport.week_points(p, week, league) or 0.0
                live.points[p.id] = round(max(0.0, mean * (1 - g.left) * float(rng.uniform(0.2, 1.8))), 1)
    # News just in: every other team has a starter ruled out before his game, one with a backup on the
    # bench whose game hasn't started either, so game day has a lineup fix to show.
    def later(p: Player) -> bool:
        g = games.get(nflverse_team(p.pro_team))
        return g is not None and g.state == "pre"

    for i, team in enumerate(league.teams):
        if i % 2:
            continue
        lineup = live.lineups[team.id]
        bench = [p for p in team.roster if lineup.get(p.id) == "BN" and later(p)]
        hurt = [p for p in team.roster if lineup.get(p.id) not in ("BN", "IR") and later(p)
                and any(set(b.positions) & set(p.positions) for b in bench)]
        if hurt:
            live.status[hurt[0].id] = "OUT"
    return live, games
