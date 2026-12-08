import numpy as np

from fantasygm.ids.crosswalk import normalize_name
from fantasygm.models import ScoringType
from fantasygm.sports.basketball import NINE_CAT
from fantasygm.sports.scoring import score_categories, score_points


def week(**stats):
    base = dict(FGM=40, FGA=90, FTM=20, FTA=25, PTS=120, REB=50, AST=30, STL=8, BLK=5, TO=15)
    base["3PM"] = 12
    base.update(stats)
    return base


def test_identical_weeks_tie_every_category():
    r = score_categories(week(), week(), NINE_CAT, ScoringType.H2H_CATEGORIES)
    assert (r.wins, r.losses, r.ties) == (0, 0, 9)


def test_fewer_turnovers_wins_and_percentages_use_makes_over_attempts():
    a = week(TO=10, FGM=45)  # better TO and FG%
    b = week(FTM=24)  # better FT%
    r = score_categories(a, b, NINE_CAT, ScoringType.H2H_CATEGORIES)
    assert (r.wins, r.losses, r.ties) == (2, 1, 6)

    one = score_categories(a, b, NINE_CAT, ScoringType.H2H_MOST_CATEGORIES)
    assert (one.wins, one.losses, one.ties) == (1, 0, 0)


def test_scoring_is_vectorized_over_simulations():
    r = score_points({"FPTS": np.array([100, 90, 80])}, {"FPTS": np.array([90, 90, 90])})
    assert r.wins.tolist() == [1, 0, 0]
    assert r.ties.tolist() == [0, 1, 0]
    assert r.losses.tolist() == [0, 0, 1]


def test_normalize_name():
    assert normalize_name("Nikola Jokić") == "nikola jokic"
    assert normalize_name("Jaren Jackson Jr.") == "jaren jackson"
    assert normalize_name("Shai Gilgeous-Alexander") == "shai gilgeous alexander"
