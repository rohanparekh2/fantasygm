"""Platform- and sport-agnostic data model.

Every platform adapter (Yahoo, ESPN, ...) converts its data into these types.
Nothing outside `tradesim.adapters` should know which platform a league came from.

Canonical conventions adapters must normalize to:
  - Football positions / lineup slots: QB, RB, WR, TE, K, DST, FLEX, SUPERFLEX, BN, IR
  - Basketball positions / lineup slots: PG, SG, SF, PF, C, G, F, UTIL, BN, IL
  - Player ids: "<platform>:<platform player id>", e.g. "yahoo:6014" or "espn:3112335"
  - Availability: set Player.out_until_week for injured / suspended players
  - Stat keys: see the sport modules (e.g. basketball.NINE_CAT)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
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
    id: str  # canonical id (see tradesim.ids)
    name: str
    sport: Sport
    positions: tuple[str, ...]  # eligible fantasy positions
    pro_team: str | None = None
    injury_status: str | None = None  # informational, as the platform reports it
    out_until_week: int | None = None  # produces nothing in weeks before this one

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


@dataclass
class ScoringSettings:
    scoring_type: ScoringType
    categories: tuple[Category, ...] = ()  # category leagues
    points: dict[str, float] = field(default_factory=dict)  # points leagues: stat -> points per unit
    lineup_slots: dict[str, int] = field(default_factory=dict)  # e.g. {"QB": 1, "FLEX": 1, "BN": 6}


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
            if self.current_week <= m.week <= self.regular_season_weeks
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
