"""NBA projections and schedule from nba_api, cached daily under .cache/nba/.

Projections come from the minutes x per-minute-rates model (fantasygm.data.nbamodel), fed with
every game of the last few seasons. If the game logs can't be loaded, the older blend is used:
this season's per-game stats shrunk toward last season, blended with the last 15 games.
The rest of the app only sees the BasketballProjections interface.
"""

from __future__ import annotations

import difflib
import logging
import time
from collections import defaultdict
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Callable, Iterable

import pandas as pd

from fantasygm.ids.crosswalk import normalize_name
from fantasygm.models import Player, StatLine
from fantasygm.sports.nbasim import play_chances

log = logging.getLogger(__name__)

STAT_COLUMNS = {
    "FGM": "FGM", "FGA": "FGA", "FTM": "FTM", "FTA": "FTA", "FG3M": "3PM",
    "PTS": "PTS", "REB": "REB", "AST": "AST", "STL": "STL", "BLK": "BLK", "TOV": "TO",
}

# Platform team abbreviations that differ from NBA.com tricodes.
TEAM_ALIASES = {
    "GS": "GSW", "NY": "NYK", "SA": "SAS", "NO": "NOP", "PHO": "PHX", "UTAH": "UTA",
    "WSH": "WAS", "BRK": "BKN", "CHO": "CHA", "NOR": "NOP",
}

# NBA.com listed positions -> fantasy positions.
POSITIONS = {
    "G": ("PG", "SG"), "F": ("SF", "PF"), "C": ("C",),
    "G-F": ("SG", "SF"), "F-G": ("SG", "SF"), "F-C": ("PF", "C"), "C-F": ("PF", "C"),
}

PRIOR_GAMES = 10  # weight of last season, in games, when shrinking this season's stats
RECENT_WEIGHT = 0.3  # weight of the last-15-games sample
MIN_RECENT_GAMES = 5
REQUEST_PAUSE = 0.6  # seconds between nba_api requests
MODEL_SEASONS = 4  # seasons of game logs: the latest two fit the game-context effects
DEEP_BENCH_MINUTES, DEEP_BENCH_PRESENCE = 12.0, 0.5  # below both: not expected to play (coach's decision)
CONTEXT_VERSION = 7  # bump when the fitted context changes shape, so a cached fit isn't reused
REGULAR_MINUTES = 20.0  # healthy players this big a part of the rotation play (nearly) every game
ROTATION_PRESENCE = 0.4  # out of the rotation lately and not on the injury list: not expected to play


def season_string(start_year: int) -> str:
    return f"{start_year}-{(start_year + 1) % 100:02d}"


def nba_tricode(abbr: str | None) -> str | None:
    if not abbr:
        return None
    up = abbr.upper()
    return TEAM_ALIASES.get(up, up)


def blend_projection(
    current: StatLine | None,
    current_gp: float,
    prior: StatLine | None,
    recent: StatLine | None,
    recent_gp: float,
) -> StatLine | None:
    """Combine this season, last season and recent games into one per-game projection."""
    if current and prior:
        w = current_gp / (current_gp + PRIOR_GAMES)
        base = {k: w * current.get(k, 0.0) + (1 - w) * prior.get(k, 0.0) for k in current}
    else:
        base = current or prior
    if base is None:
        return None
    if recent and recent_gp >= MIN_RECENT_GAMES:
        base = {k: (1 - RECENT_WEIGHT) * v + RECENT_WEIGHT * recent.get(k, v) for k, v in base.items()}
    return base


def _rows(df: pd.DataFrame) -> dict[int, tuple[str, str, float, StatLine]]:
    """nba id -> (name, team, games played, per-game stats)."""
    out = {}
    for r in df.to_dict("records"):
        stats = {ours: float(r[col]) for col, ours in STAT_COLUMNS.items()}
        out[int(r["PLAYER_ID"])] = (r["PLAYER_NAME"], r["TEAM_ABBREVIATION"], float(r["GP"]), stats)
    return out


class NbaProjections:
    """BasketballProjections backed by nba_api. Call load(), then attach() the league's players."""

    def __init__(
        self,
        season_start_year: int,
        week_dates: dict[int, tuple[date, date]],
        cache_dir: str | Path = ".cache/nba",
        refresh: bool = False,
    ):
        self.season = season_start_year
        self.week_dates = week_dates
        self.cache_dir = Path(cache_dir)
        self.refresh = refresh
        self.projections: dict[int, StatLine] = {}
        self.team_of: dict[int, str] = {}
        self.names: dict[int, str] = {}
        self.team_dates: dict[str, list[date]] = defaultdict(list)
        self.games: list[tuple[date, str, str]] = []  # (day, home, away), the whole season
        self.game_lines: dict[int, dict[date, StatLine]] = defaultdict(dict)  # nba id -> day -> projection
        self.injuries: list[dict] = []  # ESPN's NBA injury list, when it loaded
        self.out_until: dict[int, date] = {}  # nba id -> first day he's expected back
        self.today = date.today()
        self.player_map: dict[str, int] = {}  # our player id -> nba id
        self.source = "model"  # or "blend" when the game logs couldn't be loaded

    # --- Loading ---

    def _cached(self, name: str, fetch: Callable[[], pd.DataFrame]) -> pd.DataFrame:
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        path = self.cache_dir / f"{name}-{date.today().isoformat()}.csv"
        if path.exists() and not self.refresh:
            return pd.read_csv(path)
        df = fetch()
        df.to_csv(path, index=False)
        time.sleep(REQUEST_PAUSE)
        return df

    def load(self) -> "NbaProjections":
        from nba_api.stats.endpoints import leaguedashplayerstats, scheduleleaguev2

        cur, prev = season_string(self.season), season_string(self.season - 1)
        schedule = self._cached(
            f"schedule-{cur}",
            lambda: scheduleleaguev2.ScheduleLeagueV2(season=cur, timeout=60).get_data_frames()[0][
                ["gameDateEst", "weekNumber", "homeTeam_teamTricode", "awayTeam_teamTricode"]
            ],
        )
        regular = schedule[schedule["weekNumber"] > 0]  # week 0 is preseason
        for r in regular.to_dict("records"):
            day = datetime.fromisoformat(str(r["gameDateEst"])[:10]).date()
            home, away = r["homeTeam_teamTricode"], r["awayTeam_teamTricode"]
            for team in (home, away):
                if isinstance(team, str) and team:
                    self.team_dates[team].append(day)
            if isinstance(home, str) and isinstance(away, str) and home and away:
                self.games.append((day, home, away))

        try:
            self._load_model()
            return self
        except Exception as e:  # the model needs the game logs; the blend needs only season stats
            log.warning("Couldn't build the NBA model from game logs, using season averages: %s", e)
            self.source = "blend"

        def stats(season: str, **kw) -> Callable[[], pd.DataFrame]:
            return lambda: leaguedashplayerstats.LeagueDashPlayerStats(
                season=season, per_mode_detailed="PerGame", timeout=60, **kw
            ).get_data_frames()[0]

        current = _rows(self._cached(f"stats-{cur}", stats(cur)))
        recent = _rows(self._cached(f"stats-{cur}-last15", stats(cur, last_n_games=15)))
        prior = _rows(self._cached(f"stats-{prev}", stats(prev)))

        for nba_id in set(current) | set(prior):
            cur_row, prior_row, recent_row = current.get(nba_id), prior.get(nba_id), recent.get(nba_id)
            proj = blend_projection(
                cur_row[3] if cur_row else None, cur_row[2] if cur_row else 0.0,
                prior_row[3] if prior_row else None,
                recent_row[3] if recent_row else None, recent_row[2] if recent_row else 0.0,
            )
            if proj is None:
                continue
            row = cur_row or prior_row
            self.projections[nba_id] = proj
            self.names[nba_id] = row[0]
            self.team_of[nba_id] = row[1]
        return self

    def _load_model(self) -> None:
        """Replay the last few seasons' games through the model (fantasygm.data.nbamodel), fit the
        game-context effects (fantasygm.data.nbacontext) on the two before this one, then project
        every remaining game with who's out on both teams, the opponent and the line."""
        import pickle

        from fantasygm.data.nbacontext import Replay, fit_context
        from fantasygm.data.nbaextra import load_odds, load_rotations, update_current
        from fantasygm.data.nbalogs import load_game_logs, load_positions

        seasons = list(range(self.season - MODEL_SEASONS + 1, self.season + 1))
        rows = load_game_logs(seasons, current=self.season, cache_dir=self.cache_dir, refresh=self.refresh)
        if not rows:
            raise ValueError("no game logs")
        positions = load_positions(seasons, cache_dir=self.cache_dir)
        try:  # this season's lines and rotations so far, once a day
            update_current(self.season, {r.game_id: r.season for r in rows}, self.cache_dir)
        except Exception as e:
            log.warning("Couldn't update this season's NBA lines and rotations: %s", e)
        odds = load_odds(seasons, self.cache_dir)
        rotations = load_rotations(seasons, self.cache_dir)
        fit_seasons = [self.season - 2, self.season - 1]
        ctx_path = self.cache_dir / f"context-v{CONTEXT_VERSION}-{self.season}-{date.today().isoformat()}.pkl"
        ctx = None
        if ctx_path.exists() and not self.refresh:
            with ctx_path.open("rb") as f:
                ctx = pickle.load(f)
        replay = Replay(rows, positions, odds, self.team_dates, rotations)
        records = replay.run(fit_seasons if ctx is None else [])
        if ctx is None:
            ctx = fit_context(records)
            with ctx_path.open("wb") as f:
                pickle.dump(ctx, f)
        model = replay.model
        for r in rows:
            self.names[r.player_id] = r.name
            self.team_of[r.player_id] = r.team
        for nba_id in model.players:
            proj = model.project(nba_id)
            if proj is not None:
                self.projections[nba_id] = proj
        self.model, self.replay, self.context = model, replay, ctx
        try:
            self._project_games(odds)
        except Exception as e:  # game-by-game context is a refinement over the usual projection
            log.warning("Couldn't project NBA games in context: %s", e)

    def _project_games(self, odds: dict) -> None:
        """Projections for every remaining game, given who's out (ESPN's injury list) on both teams."""
        from fantasygm.data.nbacontext import project_game
        from fantasygm.data.nbaextra import fetch_injuries, upcoming_odds

        today = self.today
        try:
            self.injuries = fetch_injuries(today)
        except Exception as e:
            log.warning("Couldn't load ESPN's NBA injury list: %s", e)
        by_name: dict[str, list[int]] = defaultdict(list)
        for nba_id, name in self.names.items():
            by_name[normalize_name(name)].append(nba_id)
        out_until = self.out_until
        listed: set[int] = set()  # on the injury list: a low recent presence means he's been hurt
        for inj in self.injuries:
            ids = by_name.get(normalize_name(inj["name"]), [])
            ids = [i for i in ids if self.team_of.get(i) == inj["team"]] or ids[:1]
            listed.update(ids)
            if inj["status"] in ("Out", "Suspension"):
                for i in ids:
                    out_until[i] = inj["back"]
        try:
            odds = {**odds, **upcoming_odds(today + timedelta(days=d) for d in range(3))}
        except Exception as e:
            log.warning("Couldn't load upcoming NBA lines: %s", e)
        replay, model = self.replay, self.model
        replay.odds = odds
        rosters = {t: replay.roster(t) for t in self.team_dates}
        def lineup(team: str, day: date) -> tuple[list[int], list[int], dict[int, float]]:
            """(who may play, who's out, each one's chance to play) for a team on a day."""
            roster = rosters.get(team, [])
            out = [pid for pid in roster if out_until.get(pid, today) > day]
            actives, probs = [], {}
            for pid in roster:
                if pid in out:
                    continue
                usual = model.minutes(model.players[pid]) or 0.0
                pres = replay.presence(team, pid)
                # Missing lately without an injury (G League, out of the rotation, away from the
                # team): his teammates' minutes already reflect it, and he isn't expected back.
                # Neither out nor in: nothing to redistribute.
                if pres < ROTATION_PRESENCE and pid not in listed:
                    continue
                if usual < DEEP_BENCH_MINUTES and pres < DEEP_BENCH_PRESENCE:
                    continue
                actives.append(pid)
                # Regulars and players back from the injury list play; fringe players about
                # as often as they have lately.
                probs[pid] = 1.0 if usual >= REGULAR_MINUTES or pid in listed else min(max(pres, 0.3), 1.0)
            return actives, out, probs

        for day, home, away in sorted(self.games):
            if day < today:
                continue
            sides = {t: lineup(t, day) for t in (home, away)}
            for team, opp in ((home, away), (away, home)):
                actives, out, probs = sides[team]
                tg = replay.context(team, opp, team == home, day, self.season, "", actives, out, probs,
                                    opp_actives=sides[opp][0], opp_probs=sides[opp][2])
                for p, line in zip(tg.players, project_game(tg, self.context)):
                    self.game_lines[p.pid][day] = dict(line)  # MIN kept: the simulation draws minutes first
        for nba_id, lines in self.game_lines.items():  # rest-of-season value: the average remaining game
            if lines:
                self.projections[nba_id] = {k: sum(l[k] for l in lines.values()) / len(lines) for k in next(iter(lines.values()))}

    def load_positions(self) -> dict[int, tuple[str, ...]]:
        """NBA id -> fantasy positions, from NBA.com's player index (used to build demo leagues)."""
        from nba_api.stats.endpoints import playerindex

        cur = season_string(self.season)
        df = self._cached(
            f"players-{cur}",
            lambda: playerindex.PlayerIndex(season=cur, league_id="00", timeout=60).get_data_frames()[0][
                ["PERSON_ID", "POSITION"]
            ],
        )
        return {
            int(r["PERSON_ID"]): POSITIONS[r["POSITION"]]
            for r in df.to_dict("records") if r["POSITION"] in POSITIONS
        }

    # --- Matching league players to NBA.com players ---

    def attach(self, players: Iterable[Player]) -> list[Player]:
        """Link platform players to NBA.com ids by name (team breaks ties). Returns the unmatched."""
        by_name: dict[str, list[int]] = defaultdict(list)
        for nba_id, name in self.names.items():
            by_name[normalize_name(name)].append(nba_id)

        unmatched = []
        for p in players:
            if p.id in self.player_map:
                continue
            key = normalize_name(p.name)
            hits = by_name.get(key) or [
                i for k in difflib.get_close_matches(key, list(by_name), n=1, cutoff=0.88) for i in by_name[k]
            ]
            if len(hits) > 1:
                team = nba_tricode(p.pro_team)
                hits = [i for i in hits if self.team_of.get(i) == team] or hits[:1]
            if hits:
                self.player_map[p.id] = hits[0]
            else:
                unmatched.append(p)
        return unmatched

    # --- BasketballProjections interface ---

    def per_game(self, player: Player) -> StatLine | None:
        nba_id = self.player_map.get(player.id)
        return self.projections.get(nba_id) if nba_id is not None else None

    def game_days(self, player: Player, week: int) -> set[date] | None:
        nba_id = self.player_map.get(player.id)
        team = self.team_of.get(nba_id) if nba_id is not None else nba_tricode(player.pro_team)
        span = self.week_dates.get(week)
        if not team or not span:
            return set()
        back = self.out_until.get(nba_id, self.today) if nba_id is not None else self.today
        # Days he's listed out don't count (so lineup filling starts someone else).
        return {d for d in self.team_dates.get(team, ()) if span[0] <= d <= span[1] and not (self.today <= d < back)}

    def per_game_week(self, player: Player, week: int) -> StatLine | None:
        """His average projected game this week, given who's out each game (None: use per_game)."""
        nba_id = self.player_map.get(player.id)
        span = self.week_dates.get(week)
        if nba_id is None or not span:
            return None
        lines = [line for d, line in self.game_lines.get(nba_id, {}).items() if span[0] <= d <= span[1]]
        if not lines:
            return None
        return {k: sum(l[k] for l in lines) / len(lines) for k in lines[0]}

    def game_line(self, player: Player, day: date) -> StatLine | None:
        """His projected box score for one game, given who's out that day, with his chances of
        playing it (see `nbasim.play_chances`). None: use his average."""
        nba_id = self.player_map.get(player.id)
        line = self.game_lines.get(nba_id, {}).get(day) if nba_id is not None else None
        if line is None:
            return None
        team_days = set(self.team_dates.get(self.team_of.get(nba_id, ""), ()))
        if day < self.today or day not in team_days:
            return dict(line)
        ahead = sum(1 for d in team_days if self.today <= d <= day)
        return {**line, **play_chances(ahead, day - timedelta(days=1) in team_days)}

    def games_in_week(self, player: Player, week: int) -> int:
        return len(self.game_days(player, week) or ())
