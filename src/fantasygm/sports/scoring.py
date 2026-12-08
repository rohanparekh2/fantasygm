"""Turning two teams' weekly stat totals into a result. Shared by all sports.

All functions work elementwise on numpy arrays (one entry per simulation) and
also on plain scalars.
"""

from __future__ import annotations

from typing import Iterable, Mapping, NamedTuple

import numpy as np

from fantasygm.models import Category, ScoringType


class WeekResult(NamedTuple):
    """One team's record for a week, from that team's point of view."""

    wins: np.ndarray
    losses: np.ndarray
    ties: np.ndarray

    def flipped(self) -> "WeekResult":
        return WeekResult(self.losses, self.wins, self.ties)


def category_value(stats: Mapping[str, np.ndarray], cat: Category) -> np.ndarray:
    if cat.is_ratio:
        makes = np.asarray(stats[cat.makes], dtype=float)
        attempts = np.asarray(stats[cat.attempts], dtype=float)
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(attempts > 0, makes / attempts, 0.0)
    return np.asarray(stats[cat.stat], dtype=float)


def _single_result(margin: np.ndarray) -> WeekResult:
    return WeekResult((margin > 0) * 1.0, (margin < 0) * 1.0, (margin == 0) * 1.0)


def score_categories(
    a: Mapping[str, np.ndarray],
    b: Mapping[str, np.ndarray],
    categories: Iterable[Category],
    scoring_type: ScoringType,
) -> WeekResult:
    wins = losses = ties = 0.0
    for cat in categories:
        diff = category_value(a, cat) - category_value(b, cat)
        if not cat.higher_is_better:
            diff = -diff
        wins = wins + (diff > 0)
        losses = losses + (diff < 0)
        ties = ties + (diff == 0)

    if scoring_type is ScoringType.H2H_CATEGORIES:
        return WeekResult(wins, losses, ties)
    if scoring_type is ScoringType.H2H_MOST_CATEGORIES:
        return _single_result(wins - losses)
    raise ValueError(f"not a category scoring type: {scoring_type}")


def score_points(a: Mapping[str, np.ndarray], b: Mapping[str, np.ndarray], key: str = "FPTS") -> WeekResult:
    return _single_result(np.asarray(a[key], dtype=float) - np.asarray(b[key], dtype=float))
