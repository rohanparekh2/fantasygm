import numpy as np
import pytest

from fantasygm.data.static import StaticFootballProjections
from fantasygm.fake import fake_football_league
from fantasygm.models import Player, Sport, Team
from fantasygm.randomness import RandomSource
from fantasygm.sports import FootballModule, nflsim


def test_draws_keep_the_projection_and_are_skewed():
    rng = np.random.default_rng(0)
    pts = nflsim.points("RB", 12.0, rng.standard_normal(200_000))
    assert pts.mean() == pytest.approx(12.0, abs=0.1)
    assert pts.std() == pytest.approx(nflsim.spread("RB", 12.0), rel=0.03)
    assert np.median(pts) < pts.mean()  # a long upside tail (touchdowns)
    assert nflsim.spread("QB", 18.0) > 0.35 * 18.0  # wider than the old guess


def test_teammates_and_opponents_are_linked():
    info = {"qb": ("QB", "KC", "BUF"), "wr": ("WR", "KC", "BUF"), "wr2": ("WR", "KC", "BUF"),
            "dst": ("DST", "BUF", "KC"), "rb": ("RB", "KC", "BUF")}
    lat = nflsim.latents(100_000, info, lambda name: np.random.default_rng(abs(hash(name)) % 2**32))
    c = lambda a, b: np.corrcoef(lat[a], lat[b])[0, 1]
    assert c("qb", "wr") == pytest.approx(nflsim.RECEIVER_LOAD, abs=0.02)
    assert c("wr", "wr2") < 0.15
    assert c("dst", "qb") == pytest.approx(-nflsim.DEFENSE_LOAD, abs=0.02)
    assert abs(c("rb", "qb")) < 0.02
    assert nflsim.correlation(nflsim.loadings("QB", "KC", None), nflsim.loadings("WR", "KC", None)) == \
        pytest.approx(nflsim.RECEIVER_LOAD)


def _team(tid, players):
    return Team(tid, tid, [Player(pid, pid, Sport.FOOTBALL, (pos,), nfl) for pid, pos, nfl in players])


def test_fantasy_teams_share_the_nfl_week():
    league, _ = fake_football_league(seed=1)
    league.scoring.lineup_slots = {"QB": 1, "WR": 1}
    a = _team("a", [("qb_kc", "QB", "KC"), ("wr_x", "WR", "NYJ")])
    b = _team("b", [("qb_buf", "QB", "BUF"), ("wr_kc", "WR", "KC")])
    stack = _team("c", [("qb_kc", "QB", "KC"), ("wr_kc", "WR", "KC")])
    pts = {p: {"FPTS": 15.0} for p in ("qb_kc", "wr_x", "qb_buf", "wr_kc")}
    proj = StaticFootballProjections(pts, opponents={("KC", 1): "BUF", ("BUF", 1): "KC"})
    sport = FootballModule(proj)
    rand = RandomSource(3)
    sa = sport.sample_team_week(a, 1, league, rand, 20_000)["FPTS"]
    sb = sport.sample_team_week(b, 1, league, rand, 20_000)["FPTS"]
    sc = sport.sample_team_week(stack, 1, league, rand, 20_000)["FPTS"]
    assert np.corrcoef(sa, sb)[0, 1] > 0.1  # KC's passing game helps both, BUF-KC shootout too
    assert sc.std() > sa.std()  # a QB with his own receiver swings more
    var_stack = sport.week_moments(stack, league)["FPTS"][1]
    var_split = sport.week_moments(a, league)["FPTS"][1]
    assert var_stack > var_split
