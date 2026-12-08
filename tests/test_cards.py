"""Shareable trade cards."""

import xml.etree.ElementTree as ET

from fantasygm.web.cards import GOOD, BAD, headline, trade_card_svg

NS = "{http://www.w3.org/2000/svg}"


def side(name, before, after, playoff=(0.5, 0.6), profile_before=None, profile_after=None):
    return {
        "team_name": name,
        "before": {"title_odds": before, "playoff_odds": playoff[0]},
        "after": {"title_odds": after, "playoff_odds": playoff[1]},
        "title_odds_change": after - before, "playoff_odds_change": playoff[1] - playoff[0],
        "profile_before": profile_before or {}, "profile_after": profile_after or {},
    }


def player(name, pos="PG", team="DEN", injury=None):
    return {"name": name, "positions": [pos], "pro_team": team, "injury_status": injury}


def result(mine, theirs, give=None, get=None):
    return {"mine": mine, "theirs": theirs, "partner_name": theirs["team_name"],
            "give": give if give is not None else [player("Give One")], "get": get if get is not None else [player("Get One")]}


def texts(svg: str) -> list[str]:
    root = ET.fromstring(svg)
    return ["".join(t.itertext()) for t in root.iter(f"{NS}text")]


def test_headline_names_the_winner():
    flat = (0.5, 0.5)
    assert headline(result(side("Me", 0.1, 0.15), side("You", 0.1, 0.12))) == ("Win-win", GOOD)
    assert headline(result(side("Me", 0.1, 0.15, flat), side("You", 0.1, 0.08, flat))) == ("Me wins this trade", GOOD)
    assert headline(result(side("Me", 0.1, 0.08, flat), side("You", 0.1, 0.13, flat))) == ("You wins this trade", BAD)
    assert headline(result(side("Me", 0.1, 0.101, flat), side("You", 0.1, 0.099, flat)))[0] == "A wash"
    assert headline(result(side("Me", 0.1, 0.05, flat), side("You", 0.1, 0.05, flat)))[0] == "Both teams get worse"


def test_card_is_valid_svg_with_the_trade_and_odds():
    cats_before = {"kind": "categories", "categories": [{"stat": "REB", "win_rate": 0.45}, {"stat": "AST", "win_rate": 0.7}]}
    cats_after = {"kind": "categories", "categories": [{"stat": "REB", "win_rate": 0.62}, {"stat": "AST", "win_rate": 0.69}]}
    r = result(side("Tom & Jerry's <Team>", 0.124, 0.191, profile_before=cats_before, profile_after=cats_after),
               side("Partner", 0.08, 0.071, playoff=(0.5, 0.5)),
               give=[player(f"Player {i}") for i in range(5)], get=[player("Star", "C", "MIA", "DTD")])
    svg = trade_card_svg(r, {"league_name": "My League", "week": 12, "n_sims": 2000})
    root = ET.fromstring(svg)  # well-formed, with names escaped
    assert root.get("width") == "1200" and root.get("height") == "630"
    lines = texts(svg)
    assert "Tom & Jerry's <Team> wins this trade" in lines
    assert "My League · Week 12" in lines and "2,000 simulated seasons" in lines
    assert "Star" in lines and "C · MIA · DTD" in lines
    assert "+2 more" in lines and "Player 3" not in lines  # three per side, then a count
    assert {"12.4%", "19.1%", "8.0%", "7.1%"} <= set(lines)
    assert any("REB 45→62%" in s for s in lines) and not any("AST" in s for s in lines)  # only real swings
    title = root.find(f"{NS}title").text
    assert "title odds 12.4% to 19.1%" in title


def test_long_names_are_shortened():
    r = result(side("A" * 80, 0.1, 0.2), side("B", 0.1, 0.05), get=[player("Z" * 60)])
    lines = texts(trade_card_svg(r, {}))
    assert not any("A" * 80 in s or "Z" * 60 in s for s in lines)
    assert any(s.startswith("AAAA") and s.endswith("…") for s in lines)


def test_football_footer_shows_points():
    r = result(side("Me", 0.1, 0.2, profile_before={"kind": "lineup", "points": 105.2},
                    profile_after={"kind": "lineup", "points": 101.0}), side("You", 0.1, 0.1))
    assert any("projected points a week 105.2 → 101.0" in s for s in texts(trade_card_svg(r, {})))
