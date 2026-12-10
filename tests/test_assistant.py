"""The chat's tools on the demo league, and its question loop with a scripted stand-in for the API."""

import json
from types import SimpleNamespace

import pytest

from fantasygm.demo import demo_football
from fantasygm.web import assistant as A
from fantasygm.web.store import Job, LoadedLeague


@pytest.fixture(scope="module")
def ll():
    league, sport = demo_football()
    return LoadedLeague(source=None, league=league, sport=sport)


def ctx(ll):
    return A.Context(ll, "t0", lambda _ll, result, _n: {**result, "card_id": "c1"}, cards=[])


def test_overview_roster_and_lookup(ll):
    c = ctx(ll)
    over = A.league_overview(c)
    assert len(over["teams"]) == 10 and sum(t["mine"] for t in over["teams"]) == 1
    assert sum(t["title_odds_pct"] for t in over["teams"]) == pytest.approx(100, abs=0.5)
    roster = A.team_roster(c, "t1")
    assert roster["players"] and "stats" in roster["players"][0]
    name = roster["players"][0]["name"]
    found = A.find_player(c, name.split()[-1].lower())
    assert any(p["name"] == name and p["owner"] == roster["team"] for p in found["players"])
    with pytest.raises(ValueError):
        A.team_roster(c, "nope")


def test_trade_tools_add_cards(ll):
    c = ctx(ll)
    out = A.evaluate_trade_tool(c, "t4", ["nfl:fake00RB3"], ["nfl:fake04RB0"])
    assert out["partner"] and "say no" in out["their_reaction"]
    assert c.cards[0]["kind"] == "trade" and c.cards[0]["result"]["card_id"] == "c1"
    counters = A.counteroffers_tool(c, "t4", ["nfl:fake00RB3"], ["nfl:fake04RB0"])
    assert counters["counteroffers"] and len(c.cards) == 1 + len(counters["counteroffers"])
    assert all(x["changes"] for x in counters["counteroffers"])


def test_week_pickup_rooting_and_luck(ll):
    c = ctx(ll)
    week = A.this_week(c)
    assert week["matchup"]["opponent"] and 0 <= week["matchup"]["win_pct"] <= 100
    fa = ll.league.free_agents[0]
    pick = A.evaluate_pickup(c, fa.id, "")
    assert pick["add"] == fa.name and c.cards[-1]["kind"] == "pickup"
    games = A.who_to_root_for_tool(c)["games"]
    assert games and games[0]["my_game"]
    assert A.luck(c)["teams"]


def test_tool_errors_go_back_to_the_model(ll):
    call = SimpleNamespace(id="u1", name="team_roster", input={"team_id": "nope"})
    res = A._run_tool(ctx(ll), call)
    assert res["is_error"] and res["tool_use_id"] == "u1"


class FakeClient:
    """Answers with a scripted list of responses and records each request."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.requests = []
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self.create))

    def create(self, **kw):
        self.requests.append({**kw, "messages": list(kw["messages"])})
        return self.responses.pop(0)


def block(**kw):
    return SimpleNamespace(**kw)


def test_ask_runs_tools_then_answers_and_keeps_the_conversation(ll):
    client = FakeClient([
        SimpleNamespace(stop_reason="tool_use", content=[
            block(type="text", text="Let me check."),
            block(type="tool_use", id="u1", name="evaluate_trade",
                  input={"partner_id": "t4", "give": ["nfl:fake00RB3"], "get": ["nfl:fake04RB0"]}),
        ]),
        SimpleNamespace(stop_reason="end_turn", content=[block(type="text", text="They'd say no.")]),
        SimpleNamespace(stop_reason="end_turn", content=[block(type="text", text="Second answer.")]),
    ])
    a = A.Assistant(lambda _ll, result, _n: result)
    a._client = client
    job = Job("j1")
    out = a.ask(ll, "demo-football", "t0", "Would t4 take this?", None, job)
    assert out["text"] == "They'd say no." and out["cards"][0]["kind"] == "trade"
    # The tool result went back with the call's id, and the context names my team.
    results = client.requests[1]["messages"][-1]["content"]
    assert results[0]["tool_use_id"] == "u1" and "is_error" not in results[0]
    assert json.loads(results[0]["content"])["mine"]["title_odds_change_pts"] is not None
    assert "team id t0" in client.requests[0]["system"][1]["text"]
    assert client.requests[0]["model"] == A.MODEL and all(t["strict"] for t in client.requests[0]["tools"])

    # The next question continues the same conversation, whole.
    again = a.ask(ll, "demo-football", "t0", "And now?", out["conversation_id"], Job("j2"))
    assert again["conversation_id"] == out["conversation_id"] and again["text"] == "Second answer."
    assert len(client.requests[2]["messages"]) == 5  # question, call, results, answer, new question


def test_a_refusal_reads_as_a_polite_no(ll):
    a = A.Assistant(lambda _ll, result, _n: result)
    a._client = FakeClient([SimpleNamespace(stop_reason="refusal", content=[])])
    out = a.ask(ll, "demo-football", "t0", "something else", None, Job("j3"))
    assert "can't help" in out["text"]
