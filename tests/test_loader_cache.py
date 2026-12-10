"""The league cache: a league pickled before the model gained a field is loaded again."""

import pickle

from fantasygm import loader
from fantasygm.fake import fake_football_league


def test_cache_from_an_older_model_is_stale(tmp_path):
    league, proj = fake_football_league(seed=1)
    path = tmp_path / "league.pkl"
    with path.open("wb") as f:
        pickle.dump((league, proj), f)
    assert loader._load_cached(path, refresh=False) is not None
    del league.__dict__["results"]  # as if pickled before `results` existed
    with path.open("wb") as f:
        pickle.dump((league, proj), f)
    assert loader._load_cached(path, refresh=False) is None


def test_cache_from_older_rules_is_stale(tmp_path):
    league, proj = fake_football_league(seed=1)
    del league.rules.__dict__["faab_left"]  # as if pickled before waiver budgets
    path = tmp_path / "league.pkl"
    with path.open("wb") as f:
        pickle.dump((league, proj), f)
    assert loader._load_cached(path, refresh=False) is None
