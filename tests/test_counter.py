from fantasygm.demo import demo_football
from fantasygm.engine import counteroffers, evaluate_trade
from fantasygm.models import Trade

GIVE, GET = ["nfl:fake00RB3"], ["nfl:fake01RB0"]  # a deal t1 would turn down


def test_the_original_deal_costs_them():
    league, sport = demo_football()
    impacts = evaluate_trade(league, sport, Trade.two_team("t0", GIVE, "t1", GET), 300, 0)
    assert impacts["t1"].expected_wins_change < -0.1


def test_counteroffers_get_them_to_even_and_still_help_me():
    league, sport = demo_football()
    steps = []
    found = counteroffers(league, sport, "t0", "t1", GIVE, GET, n_sims=300, even=0.15,
                          progress=lambda i, n: steps.append((i, n)))
    assert found and len(found) <= 3 and steps and steps[-1][0] == steps[-1][1]
    for c in found:
        s = c.suggestion
        assert s.partner.expected_wins_change >= -0.15 and s.mine.title_odds_change > 0
        give = {m.player_id for m in s.trade.moves if m.from_team == "t0"}
        get = {m.player_id for m in s.trade.moves if m.from_team == "t1"}
        assert get & set(GET)  # still gets me the player I asked for
        assert give == (set(GIVE) | {p.id for p in c.give_added}) - {p.id for p in c.give_removed}
        assert get == (set(GET) | {p.id for p in c.get_added}) - {p.id for p in c.get_removed}
        assert 1 <= len(c.give_added) + len(c.give_removed) + len(c.get_added) + len(c.get_removed) <= 2
    assert [c.suggestion.rank for c in found] == sorted((c.suggestion.rank for c in found), reverse=True)


def test_a_strict_partner_needs_a_bigger_change():
    league, sport = demo_football()
    for c in counteroffers(league, sport, "t0", "t1", GIVE, GET, n_sims=300):
        assert c.suggestion.partner.expected_wins_change >= 0
