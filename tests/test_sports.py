from tradesim.data.static import StaticBasketballProjections
from tradesim.models import Player, Sport
from tradesim.sports.basketball import NINE_CAT, category_zscores
from tradesim.sports.football import optimal_lineup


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
