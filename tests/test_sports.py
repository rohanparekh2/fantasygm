import pytest

from fantasygm.fake import fake_basketball_league, fake_football_league
from fantasygm.data.static import StaticBasketballProjections
from fantasygm.models import Player, Sport
from fantasygm.sports.basketball import NINE_CAT, category_zscores
from fantasygm.sports.football import optimal_lineup


def nba_player(pid):
    return Player(pid, pid, Sport.BASKETBALL, ("PG",))


def test_ft_pct_zscore_is_volume_weighted():
    base = {"FGM": 5, "FGA": 10, "3PM": 1, "PTS": 15, "REB": 5, "AST": 5, "STL": 1, "BLK": 1, "TO": 2}
    proj = StaticBasketballProjections({
        "low_volume": {**base, "FTM": 0.95, "FTA": 1.0},  # 95% on 1 attempt
        "high_volume": {**base, "FTM": 7.2, "FTA": 8.0},  # 90% on 8 attempts
        "bad": {**base, "FTM": 3.0, "FTA": 6.0},  # 50%
    })
    z = category_zscores([nba_player(p) for p in proj.per_game_stats], proj, NINE_CAT)
    assert z["high_volume"]["FT%"] > z["low_volume"]["FT%"] > z["bad"]["FT%"]


def test_turnovers_are_negative_value():
    base = {"FGM": 5, "FGA": 10, "FTM": 2, "FTA": 3, "3PM": 1, "PTS": 15, "REB": 5, "AST": 5, "STL": 1, "BLK": 1}
    proj = StaticBasketballProjections({"careful": {**base, "TO": 1}, "sloppy": {**base, "TO": 4}})
    z = category_zscores([nba_player(p) for p in proj.per_game_stats], proj, NINE_CAT)
    assert z["careful"]["TO"] > 0 > z["sloppy"]["TO"]


def test_optimal_lineup_fills_flex_with_best_leftover():
    def p(pid, pos):
        return Player(pid, pid, Sport.FOOTBALL, (pos,))
    cands = [(p("rb1", "RB"), 20), (p("rb2", "RB"), 15), (p("rb3", "RB"), 12),
             (p("wr1", "WR"), 18), (p("wr2", "WR"), 9), (p("qb1", "QB"), 25), (p("qb2", "QB"), 22)]
    lineup = optimal_lineup(cands, {"QB": 1, "RB": 1, "WR": 1, "FLEX": 1, "BN": 5})
    assert sorted(pl.id for pl, _ in lineup) == ["qb1", "rb1", "rb2", "wr1"]


def test_week_in_progress_counts_what_is_already_scored():
    from datetime import timedelta

    from fantasygm.models import WeekProgress
    from fantasygm.randomness import RandomSource
    from fantasygm.sports import BasketballModule

    league, proj = fake_basketball_league(seed=2)
    sport = BasketballModule(proj)
    team, week = league.teams[0], league.current_week
    full = sport.games_counted(team, week, league)
    start = league.week_dates[week][0]

    # Nothing played yet: the whole week is still to come.
    league.progress = WeekProgress(week=week, as_of=start, team_stats={team.id: {}})
    assert sport.games_counted(team, week, league) == full

    # After the week: nothing left to simulate, so every draw equals what was scored.
    league.progress = WeekProgress(week=week, as_of=start + timedelta(days=7),
                                   team_stats={team.id: {"PTS": 400.0, "FG%": 0.5}})
    assert sum(sport.games_counted(team, week, league).values()) == 0
    pts = sport.sample_team_week(team, week, league, RandomSource(0), 50)["PTS"]
    assert (pts == 400.0).all()
    so_far = sport.week_so_far(team, league)  # attempts estimated from games played
    assert so_far["FGA"] > 0 and so_far["FGM"] == pytest.approx(0.5 * so_far["FGA"])


def test_football_week_in_progress_uses_only_open_slots():
    from fantasygm.models import WeekProgress
    from fantasygm.randomness import RandomSource
    from fantasygm.sports import FootballModule

    league, proj = fake_football_league(seed=2)
    sport = FootballModule(proj)
    team, week = league.teams[0], league.current_week
    qbs = [p for p in team.roster if "QB" in p.positions]
    league.progress = WeekProgress(
        week=week, team_stats={team.id: {"FPTS": 30.0}},
        finished={p.id for p in qbs}, slots_used={team.id: {"QB": 1}},
    )
    lineup_slots = {k: v for k, v in league.scoring.lineup_slots.items() if k != "BN"}
    pts = sport.sample_team_week(team, week, league, RandomSource(0), 4000)["FPTS"]
    assert pts.mean() > 30.0  # the QB's 30 points, plus the rest of the lineup still to play
    league.progress.slots_used[team.id] = dict(lineup_slots)  # every slot already played
    assert (sport.sample_team_week(team, week, league, RandomSource(0), 10)["FPTS"] == 30.0).all()


def test_lineup_never_strands_a_player_who_fits():
    from fantasygm.sports.lineup import assign_exact, fill_lineup
    slots = {"PG": 1, "SG": 1, "G": 1, "SF": 1, "PF": 1, "F": 1, "C": 2, "UTIL": 2, "BN": 3}
    pos = [("C",), ("PG", "SG"), ("SF", "PF"), ("PG", "SG"), ("SF", "PF"), ("PG", "SG"), ("SG", "SF"),
           ("PG", "SG"), ("PG", "SG")]
    players = [Player(f"p{i}", f"p{i}", Sport.BASKETBALL, ps) for i, ps in enumerate(pos)]
    # Values that made the old slot-by-slot fill put the SG/SF wing at SG and leave F empty.
    values = [9, 8, 7, 3, 6, 4, 5, 2, 1]
    lineup = fill_lineup(list(zip(players, values)), slots)
    assert len(lineup) == 9  # all nine fit (the wing at F), so all nine start
    assert assign_exact(players, slots) is not None
    assert assign_exact(players + [Player("x", "x", Sport.BASKETBALL, ("C",)), Player("y", "y", Sport.BASKETBALL, ("C",))],
                        slots) is None  # three centers can't all start with nine others
