"""Platform- and sport-agnostic data model.

Every platform adapter (Yahoo, ESPN, ...) converts its data into these types.
Nothing outside `fantasygm.adapters` should know which platform a league came from.

Canonical conventions adapters must normalize to:
  - Football positions / lineup slots: QB, RB, WR, TE, K, DST, FLEX, SUPERFLEX, BN, IR
  - Basketball positions / lineup slots: PG, SG, SF, PF, C, G, F, UTIL, BN, IL
  - Player ids: "<platform>:<platform player id>", e.g. "yahoo:6014" or "espn:3112335"
  - Availability: set Player.out_until_week for injured / suspended players
  - Stat keys: see the sport modules (e.g. basketball.NINE_CAT)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from enum import Enum

StatLine = dict[str, float]


class Sport(str, Enum):
    BASKETBALL = "basketball"
    FOOTBALL = "football"


class Platform(str, Enum):
    YAHOO = "yahoo"
    ESPN = "espn"
    SLEEPER = "sleeper"
    FAKE = "fake"


class ScoringType(str, Enum):
    H2H_CATEGORIES = "h2h_categories"  # every category is its own W/L/T (e.g. a 6-3-0 week)
    H2H_MOST_CATEGORIES = "h2h_most_categories"  # one W/L/T per week: whoever wins more categories
    H2H_POINTS = "h2h_points"


@dataclass(frozen=True)
class Category:
    """A scoring category. Ratio categories (FG%, FT%) are computed from makes/attempts."""

    stat: str
    higher_is_better: bool = True
    makes: str | None = None
    attempts: str | None = None

    @property
    def is_ratio(self) -> bool:
        return self.makes is not None and self.attempts is not None


@dataclass(eq=False)
class Player:
    id: str  # canonical id (see fantasygm.ids)
    name: str
    sport: Sport
    positions: tuple[str, ...]  # eligible fantasy positions
    pro_team: str | None = None
    injury_status: str | None = None  # informational, as the platform reports it
    out_until_week: int | None = None  # produces nothing in weeks before this one
    # In an IR/IL slot on its fantasy team. Dropping him frees that slot, not a roster spot, so he
    # can't be the drop that makes room for a pickup.
    injured_slot: bool = False

    def available(self, week: int) -> bool:
        return self.out_until_week is None or week >= self.out_until_week

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Player) and other.id == self.id

    def __hash__(self) -> int:
        return hash(self.id)


@dataclass
class Team:
    id: str
    name: str
    roster: list[Player] = field(default_factory=list)
    manager: str | None = None
    # Players on the roster for only part of the week being simulated (a planned pickup or
    # drop): player id -> (first day, last day), either end open. Basketball counts only those days.
    windows: dict[str, tuple[date | None, date | None]] = field(default_factory=dict)


@dataclass
class Record:
    wins: float = 0.0
    losses: float = 0.0
    ties: float = 0.0


@dataclass(frozen=True)
class Matchup:
    week: int
    team_a: str
    team_b: str
    kind: str = "regular"  # "regular", "playoff" (winners bracket) or "consolation"


@dataclass
class ScoringSettings:
    scoring_type: ScoringType
    categories: tuple[Category, ...] = ()  # category leagues
    points: dict[str, float] = field(default_factory=dict)  # points leagues: stat -> points per unit
    lineup_slots: dict[str, int] = field(default_factory=dict)  # e.g. {"QB": 1, "FLEX": 1, "BN": 6}


@dataclass
class LeagueRules:
    """Roster-move rules, as the platform reports them. None means no limit (or unknown)."""

    adds_per_week: int | None = None  # pickups per matchup week
    # Pickups per day (ESPN's matchup limit "per scoring period"), and the current week's last day,
    # so the days left can be counted.
    adds_per_day: int | None = None
    week_end: date | None = None
    adds_per_season: int | None = None
    adds_this_week: dict[str, int] = field(default_factory=dict)  # team id -> pickups made this week
    adds_this_season: dict[str, int] = field(default_factory=dict)
    # Days from a pickup until the player can be in the lineup: 0 if he can play today (ESPN; Yahoo
    # "today" leagues), 1 if from tomorrow (Yahoo's default for daily leagues).
    add_delay_days: int = 0
    recent_adds: dict[str, list[tuple[str, date]]] = field(default_factory=dict)  # team -> (player id, day)
    # When trades lock: a moment (ESPN, Yahoo), or the last week trades are allowed (Sleeper).
    trade_deadline: datetime | None = None
    trade_deadline_week: int | None = None
    # Waiver budget (FAAB): the season's budget, or None if the league doesn't use one, and what each
    # team has left.
    faab_budget: float | None = None
    faab_left: dict[str, float] = field(default_factory=dict)

    def trades_closed(self, current_week: int, now: datetime | None = None) -> bool:
        if self.trade_deadline is not None and (now or datetime.now(timezone.utc)) >= self.trade_deadline:
            return True
        return self.trade_deadline_week is not None and current_week > self.trade_deadline_week

    def adds_today(self, team_id: str, today: date | None = None) -> int:
        """Pickups the team made today, from the league's recent activity."""
        today = today or date.today()
        return sum(1 for _, d in self.recent_adds.get(team_id, []) if d == today)

    def adds_left(self, team_id: str, today: date | None = None) -> int | None:
        """Pickups the team can still make this week (None: unlimited). With a daily limit: the
        limit for each day left in the week, less today's pickups."""
        left = []
        if self.adds_per_week is not None:
            left.append(self.adds_per_week - self.adds_this_week.get(team_id, 0))
        if self.adds_per_day is not None:
            today = today or date.today()
            days = max((self.week_end - today).days + 1, 1) if self.week_end else 1
            left.append(self.adds_per_day * days - self.adds_today(team_id, today))
        if self.adds_per_season is not None:
            left.append(self.adds_per_season - self.adds_this_season.get(team_id, 0))
        return max(min(left), 0) if left else None

    def describe(self, team_id: str) -> str:
        parts = []
        if self.adds_per_week is not None:
            parts.append(f"{self.adds_this_week.get(team_id, 0)} of {self.adds_per_week} pickups used this week")
        if self.adds_per_day is not None:
            n = self.adds_per_day
            parts.append(f"{n} pickup{'' if n == 1 else 's'} a day ({self.adds_today(team_id)} used today)")
        if self.adds_per_season is not None:
            parts.append(f"{self.adds_this_season.get(team_id, 0)} of {self.adds_per_season} this season")
        if not parts:
            parts.append("no pickup limit")
        if self.add_delay_days:
            parts.append("pickups play from the next day")
        return "; ".join(parts)


@dataclass
class WeekProgress:
    """What has already happened in the week being played, so only the rest is simulated.

    `team_stats` holds each team's totals so far (counting stats; for ratio
    categories the makes and attempts, or just the percentage if that's all the
    platform reports). Basketball simulates only games on or after `as_of`.
    Football simulates only players not in `finished` (whose games are over),
    in the lineup slots not already used by finished starters (`slots_used`).
    """

    week: int
    team_stats: dict[str, StatLine] = field(default_factory=dict)
    as_of: date | None = None
    finished: set[str] = field(default_factory=set)
    slots_used: dict[str, dict[str, int]] = field(default_factory=dict)
    finished_teams: set[str] = field(default_factory=set)  # football: pro teams whose game is over
    # Football: what each finished player scored (bench players too), and the slot each finished
    # starter filled, when the platform reports them.
    player_points: dict[str, float] = field(default_factory=dict)
    started: dict[str, str] = field(default_factory=dict)


@dataclass
class LiveWeek:
    """A football week as the platform shows it right now, for game day: each fantasy team's lineup
    as the manager set it, and every player's points so far, games still being played included
    (WeekProgress counts only finished games, because the season simulation needs whole games)."""

    week: int
    lineups: dict[str, dict[str, str]] = field(default_factory=dict)  # team id -> player id -> slot (BN, IR too)
    points: dict[str, float] = field(default_factory=dict)  # player id -> points so far this week
    status: dict[str, str] = field(default_factory=dict)  # player id -> injury status now, where newer than the league's
    fetched_at: float = 0.0


@dataclass
class League:
    id: str
    name: str
    platform: Platform
    sport: Sport
    season: int
    teams: list[Team]
    scoring: ScoringSettings
    schedule: list[Matchup]  # full regular season, played weeks included
    records: dict[str, Record]  # current standings by team id
    current_week: int  # first week whose result is not yet final
    regular_season_weeks: int
    playoff_teams: int
    week_dates: dict[int, tuple[date, date]] = field(default_factory=dict)  # week -> (first day, last day)
    free_agents: list[Player] = field(default_factory=list)  # best available, for roster balancing
    my_team_id: str | None = None  # the logged-in user's team, if the platform says
    progress: WeekProgress | None = None  # the week in progress, if it has started
    # Once the regular season is over: each playoff team's seed, and teams knocked out so far.
    playoff_seeds: dict[str, int] = field(default_factory=dict)
    eliminated: set[str] = field(default_factory=set)
    # Scoring rules the league uses that the projections leave out, in plain words.
    scoring_notes: list[str] = field(default_factory=list)
    rules: LeagueRules = field(default_factory=LeagueRules)
    # Final lines of the regular-season weeks already played: week -> team id -> totals (FPTS in a
    # points league, category totals otherwise). For luck: what each team's weeks deserved.
    results: dict[int, dict[str, StatLine]] = field(default_factory=dict)

    def progress_for(self, week: int) -> WeekProgress | None:
        return self.progress if self.progress is not None and self.progress.week == week else None

    def matchup_for(self, team_id: str, week: int) -> Matchup | None:
        """The team's matchup in `week`, including playoff and consolation games the platform has set."""
        for m in self.schedule:
            if m.week == week and team_id in (m.team_a, m.team_b):
                return m
        return None

    def opponent(self, team_id: str, week: int) -> str | None:
        m = self.matchup_for(team_id, week)
        if m is None:
            return None
        return m.team_b if m.team_a == team_id else m.team_a

    def playoff_round(self, week: int) -> int | None:
        """1 for the first playoff week, and so on; None in the regular season."""
        return week - self.regular_season_weeks if week > self.regular_season_weeks else None

    @property
    def all_players(self) -> list[Player]:
        return [p for t in self.teams for p in t.roster] + list(self.free_agents)

    def team(self, team_id: str) -> Team:
        for t in self.teams:
            if t.id == team_id:
                return t
        raise KeyError(f"no team with id {team_id!r}")

    def remaining_matchups(self) -> list[Matchup]:
        return [
            m for m in self.schedule
            if m.kind == "regular" and self.current_week <= m.week <= self.regular_season_weeks
        ]

    def playoff_weeks(self) -> list[int]:
        """One week per playoff round. TODO: support multi-week rounds."""
        rounds = (self.playoff_teams - 1).bit_length()
        start = self.regular_season_weeks + 1
        return list(range(start, start + rounds))


@dataclass(frozen=True)
class Move:
    player_id: str
    from_team: str
    to_team: str


@dataclass(frozen=True)
class Trade:
    """Any trade, including ones with three or more teams, as a list of player moves."""

    moves: tuple[Move, ...]

    @classmethod
    def two_team(cls, team_a: str, a_sends: list[str], team_b: str, b_sends: list[str]) -> Trade:
        return cls(
            tuple(Move(p, team_a, team_b) for p in a_sends)
            + tuple(Move(p, team_b, team_a) for p in b_sends)
        )

    @property
    def team_ids(self) -> list[str]:
        seen: dict[str, None] = {}
        for m in self.moves:
            seen.setdefault(m.from_team)
            seen.setdefault(m.to_team)
        return list(seen)
