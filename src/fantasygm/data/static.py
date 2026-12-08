"""In-memory projection sources, for tests, demos, and platform-provided projections."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date

from fantasygm.models import Player, StatLine


@dataclass
class StaticBasketballProjections:
    per_game_stats: dict[str, StatLine]  # player id -> per-game averages
    games: dict[tuple[str, int], int] = field(default_factory=dict)  # (pro team, week) -> games
    default_games: int = 3
    days: dict[tuple[str, int], set[date]] | None = None  # (pro team, week) -> game dates

    def per_game(self, player: Player) -> StatLine | None:
        return self.per_game_stats.get(player.id)

    def games_in_week(self, player: Player, week: int) -> int:
        if self.days is not None:
            return len(self.days.get((player.pro_team, week), ()))
        return self.games.get((player.pro_team, week), self.default_games)

    def game_days(self, player: Player, week: int) -> set[date] | None:
        if self.days is None:
            return None
        return self.days.get((player.pro_team, week), set())


@dataclass
class StaticFootballProjections:
    weekly_stats: dict[str, StatLine]  # player id -> typical week's projection
    byes: dict[str, set[int]] = field(default_factory=dict)  # pro team -> weeks without a game
    overrides: dict[tuple[str, int], StatLine] = field(default_factory=dict)  # (player id, week) -> projection
    opponents: dict[tuple[str, int], str] = field(default_factory=dict)  # (pro team, week) -> opponent

    def week(self, player: Player, week: int) -> StatLine | None:
        if week in self.byes.get(player.pro_team, ()):
            return None
        return self.overrides.get((player.id, week)) or self.weekly_stats.get(player.id)

    def opponent(self, pro_team: str | None, week: int) -> str | None:
        return self.opponents.get((pro_team, week)) if pro_team else None
