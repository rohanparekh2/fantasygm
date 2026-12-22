"""Injury news from the web: reading the search's answer, and what it may change."""

import json
from datetime import date
from unittest import mock

import pytest

from fantasygm.data import news
from fantasygm.data.news import NewsDesk, parse, searched_domains
from fantasygm.models import Player, Sport

WEEK = 15
IRVING = Player("espn:1", "Bucky Irving", Sport.FOOTBALL, ("RB",), "TB", injury_status="QUESTIONABLE")
TOOLS = {"executed_tools": [{"type": "browser_search", "output": (
    "L5: \\* 【0†Buccaneers' Bucky Irving: Another DNP on Thursday - CBS Sports†www.cbssports.com】\n"
    "L9: \\* 【2†Palmer: Bucs expect to 'play without Bucky Irving'†www.nbcsports.com】\n"
    "L2: https://exa.ai/search?q=Bucky+Irving")}]}


def answer(rows):
    return {"choices": [{"message": {"role": "assistant", "content": "Here you go:\n" + json.dumps(rows), **TOOLS}}]}


def row(name="Bucky Irving", plays="unlikely", season_over=False, back=None, url="https://www.cbssports.com/a"):
    return {"name": name, "plays_this_week": plays, "season_over": season_over, "back_week": back,
            "summary": "Missed practice Wednesday and Thursday (Dec 17).",
            "sources": [{"title": "Another DNP", "url": url, "date": "2026-12-17"}]}


@pytest.fixture(autouse=True)
def on(monkeypatch):
    monkeypatch.setenv("FANTASYGM_NEWS", "on")
    monkeypatch.setenv("GROQ_API_KEY", "test-key")


def desk_with(tmp_path, **fields):
    d = NewsDesk(tmp_path / "news.json")
    d.entries[news.key("Bucky Irving", "TB")] = {
        "plays_this_week": "unknown", "season_over": False, "back_week": None, "summary": "x",
        "sources": [{"title": "t", "url": "https://www.cbssports.com/a", "date": "2026-12-17"}],
        "week": WEEK, "checked_at": 0, **fields}
    return d


# --- Reading the answer ---

def test_only_sources_the_search_returned_count():
    assert searched_domains(TOOLS) == {"cbssports.com", "nbcsports.com"}
    got = parse(json.dumps([row()]), ["Bucky Irving"], searched_domains(TOOLS))
    assert got["Bucky Irving"]["plays_this_week"] == "unlikely" and len(got["Bucky Irving"]["sources"]) == 1
    # A link to a site the search never returned (made up, or from memory) doesn't count, and
    # without a real source the verdict is "unknown".
    made_up = parse(json.dumps([row(url="https://madeup.example/a", season_over=True, back=17)]),
                    ["Bucky Irving"], searched_domains(TOOLS))["Bucky Irving"]
    assert made_up == {**made_up, "plays_this_week": "unknown", "season_over": False, "back_week": None, "sources": []}


def test_unreadable_or_unasked_answers_are_ignored():
    assert parse("no json here", ["Bucky Irving"], {"cbssports.com"}) == {}
    assert parse(json.dumps([row(name="Someone Else")]), ["Bucky Irving"], {"cbssports.com"}) == {}
    odd = parse(json.dumps([row(plays="definitely")]), ["Bucky Irving"], {"cbssports.com"})
    assert odd["Bucky Irving"]["plays_this_week"] == "unknown"


# --- What it changes ---

def test_news_only_ever_makes_a_player_less_available(tmp_path):
    assert desk_with(tmp_path, plays_this_week="unlikely").adjust(IRVING, WEEK).injury_status == "DOUBTFUL"
    assert desk_with(tmp_path, plays_this_week="no").adjust(IRVING, WEEK).injury_status == "OUT"
    # "Likely to play" never clears a tag, and "uncertain" never lightens a worse one.
    assert desk_with(tmp_path, plays_this_week="likely").adjust(IRVING, WEEK) == IRVING
    doubtful = Player("espn:1", "Bucky Irving", Sport.FOOTBALL, ("RB",), "TB", injury_status="DOUBTFUL")
    assert desk_with(tmp_path, plays_this_week="uncertain").adjust(doubtful, WEEK).injury_status == "DOUBTFUL"
    # Last week's "won't play" says nothing about this week.
    assert desk_with(tmp_path, plays_this_week="no", week=WEEK - 1).adjust(IRVING, WEEK) == IRVING


def test_season_over_and_return_weeks_hold(tmp_path):
    over = desk_with(tmp_path, season_over=True, week=WEEK - 1).adjust(IRVING, WEEK)
    assert over.out_until_week == news.SEASON_OVER and not over.available(17)
    back = desk_with(tmp_path, back_week=17).adjust(IRVING, WEEK)
    assert back.out_until_week == 17 and not back.available(16) and back.available(17)
    # A platform return week later than the news's stands.
    later = Player("espn:1", "Bucky Irving", Sport.FOOTBALL, ("RB",), "TB", injury_status="OUT", out_until_week=18)
    assert desk_with(tmp_path, back_week=17).adjust(later, WEEK).out_until_week == 18


def test_news_without_sources_or_turned_off_changes_nothing(tmp_path, monkeypatch):
    assert desk_with(tmp_path, plays_this_week="no", sources=[]).adjust(IRVING, WEEK) == IRVING
    monkeypatch.setenv("FANTASYGM_NEWS", "off")
    with mock.patch.object(news, "_desk", desk_with(tmp_path, plays_this_week="no")):
        assert news.adjust(IRVING, WEEK) == IRVING


# --- Looking it up ---

def test_check_searches_in_pairs_and_remembers(tmp_path):
    players = [IRVING, Player("espn:2", "Jahmyr Gibbs", Sport.FOOTBALL, ("RB",), "DET", injury_status="QUESTIONABLE"),
               Player("espn:3", "Healthy Guy", Sport.FOOTBALL, ("WR",), "KC"),
               Player("espn:4", "Mike Evans", Sport.FOOTBALL, ("WR",), "TB", injury_status="OUT")]
    sent = []

    def post(url, json=None, headers=None):
        sent.append(json)
        names = [line.split(" (")[0][2:] for line in json["messages"][0]["content"].splitlines() if line.startswith("- ")
                 and " (" in line]
        rows = [row(name=n, plays="no" if n == "Bucky Irving" else "likely") for n in names]
        return mock.Mock(status_code=200, json=lambda: answer(rows))

    d = NewsDesk(tmp_path / "news.json", http=mock.Mock(post=post))
    due = d.due(players, WEEK)
    assert [p.name for p in due] == ["Bucky Irving", "Jahmyr Gibbs", "Mike Evans"]  # injured only
    with mock.patch.object(news.time, "sleep") as slept:
        assert d.check(due, WEEK, 2026, today=date(2026, 12, 17)) is True
    assert len(sent) == 2 and slept.call_count == 1  # two per request, a minute apart
    assert sent[0]["tools"] == [{"type": "browser_search"}] and sent[0]["model"] == news.MODEL
    assert d.adjust(IRVING, WEEK).injury_status == "OUT"
    assert d.due(players, WEEK) == []  # fresh now
    again = NewsDesk(tmp_path / "news.json")  # kept on disk
    assert again.get("Bucky Irving", "TB")["plays_this_week"] == "no"
    with mock.patch.object(news.time, "sleep"):  # the same answers again: nothing changed
        assert d.check(due, WEEK, 2026, today=date(2026, 12, 17)) is False


def test_daily_cap_and_failures_stop_the_round(tmp_path):
    d = NewsDesk(tmp_path / "news.json", http=mock.Mock(post=lambda *a, **k: mock.Mock(status_code=429)))
    assert d.check([IRVING], WEEK, 2026, today=date(2026, 12, 17)) is False
    assert d.get("Bucky Irving", "TB") is None  # a failed search saves nothing
    d.requests = {"2026-12-17": news.DAILY_REQUESTS}
    d._http = mock.Mock()
    assert d.check([IRVING], WEEK, 2026, today=date(2026, 12, 17)) is False
    d._http.post.assert_not_called()


def test_only_injured_players_are_looked_up(tmp_path):
    healthy = [Player(f"espn:{i}", f"P{i}", Sport.FOOTBALL, ("WR",), "KC", injury_status=s)
               for i, s in enumerate(["ACTIVE", "NORMAL", None, "", "Healthy"])]
    dst = Player("espn:-1", "Bucs D/ST", Sport.FOOTBALL, ("DST",), "TB", injury_status="QUESTIONABLE")
    gone = Player("espn:9", "Gone", Sport.FOOTBALL, ("RB",), "NYJ", injury_status="OUT", out_until_week=99)
    assert NewsDesk(tmp_path / "n.json").due([*healthy, dst, gone, IRVING, IRVING], WEEK) == [IRVING]


def test_accounts_take_turns_with_the_days_searches(tmp_path, monkeypatch):
    monkeypatch.setattr(news, "_per_account", lambda: 2)
    monkeypatch.setattr(news.time, "sleep", lambda s: None)
    d = NewsDesk(tmp_path / "n.json", http=mock.Mock(post=mock.Mock(return_value=mock.Mock(
        status_code=200, json=lambda: answer([row()]), raise_for_status=lambda: None))))
    players = [Player(f"espn:{i}", f"P{i}", Sport.FOOTBALL, ("RB",), "TB", injury_status="QUESTIONABLE") for i in range(8)]
    day = date(2026, 12, 18)
    d.check(players, WEEK, 2026, today=day, account="1")
    assert d.used_by("1", day) == 2 and d.requests[day.isoformat()] == 2  # stopped at its share
    d.check(players[4:], WEEK, 2026, today=day, account="2")
    assert d.used_by("2", day) == 2 and d.requests[day.isoformat()] == 4
    assert d.used_by("1", date(2026, 12, 19)) == 0  # a new day, a new share
    assert NewsDesk(tmp_path / "n.json").used_by("1", day) == 2  # kept across restarts


def test_an_article_dated_after_today_is_made_up_and_changes_nothing(tmp_path):
    later = row()
    later["sources"][0]["date"] = "2026-12-24"
    got = parse(json.dumps([later]), ["Bucky Irving"], searched_domains(TOOLS), today=date(2026, 12, 22))
    assert got["Bucky Irving"] == {"plays_this_week": "unknown", "season_over": False, "back_week": None,
                                   "summary": "", "sources": []}
    assert parse(json.dumps([later]), ["Bucky Irving"], searched_domains(TOOLS),
                 today=date(2026, 12, 24))["Bucky Irving"]["plays_this_week"] == "unlikely"
    # One saved before the check: ignored when read back.
    import time as clock
    saved = desk_with(tmp_path, plays_this_week="unlikely", checked_at=clock.time(),
                      sources=[{"title": "t", "url": "https://www.cbssports.com/a", "date": "2999-01-01"}])
    assert saved.adjust(IRVING, WEEK) == IRVING and saved.note(IRVING, WEEK) is None
