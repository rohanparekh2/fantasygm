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


@pytest.fixture(autouse=True)
def no_real_claude(monkeypatch, tmp_path):
    """Claude credentials on this machine would turn on the Groq fallback: tests set up their own."""
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)
    monkeypatch.delenv("FANTASYGM_AI_FALLBACK", raising=False)
    monkeypatch.setenv("ANTHROPIC_CONFIG_DIR", str(tmp_path / "no-anthropic"))
    monkeypatch.setattr(A, "GROQ_USAGE", tmp_path / "groq_usage.json")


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


def test_ask_runs_tools_then_answers_and_keeps_the_conversation(ll, monkeypatch):
    monkeypatch.setenv("FANTASYGM_AI", "claude")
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


def test_a_refusal_reads_as_a_polite_no(ll, monkeypatch):
    monkeypatch.setenv("FANTASYGM_AI", "claude")
    a = A.Assistant(lambda _ll, result, _n: result)
    a._client = FakeClient([SimpleNamespace(stop_reason="refusal", content=[])])
    out = a.ask(ll, "demo-football", "t0", "something else", None, Job("j3"))
    assert "can't help" in out["text"]


# --- Groq (the default provider), through a mock transport. ---

def groq_assistant(handler):
    import httpx

    a = A.Assistant(lambda _ll, result, _n: result)
    a._http = httpx.Client(transport=httpx.MockTransport(handler))
    return a


def tool_call(id, name, args):
    return {"choices": [{"message": {"role": "assistant", "content": None, "tool_calls": [
        {"id": id, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]}}]}


def answer(text):
    return {"choices": [{"message": {"role": "assistant", "content": text}}]}


def test_provider_defaults_to_groq_unless_only_claude_is_set_up(monkeypatch, tmp_path):
    monkeypatch.delenv("FANTASYGM_AI", raising=False)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)
    monkeypatch.setenv("ANTHROPIC_CONFIG_DIR", str(tmp_path / "none"))
    assert A.provider() == "groq" and not A.configured() and "GROQ_API_KEY" in A.status()["setup"]
    monkeypatch.setenv("ANTHROPIC_API_KEY", "x")
    assert A.provider() == "claude"
    monkeypatch.setenv("GROQ_API_KEY", "g")
    assert A.provider() == "groq" and A.configured()
    monkeypatch.setenv("FANTASYGM_AI", "claude")
    assert A.provider() == "claude"


def test_groq_runs_tools_then_answers(ll, monkeypatch):
    monkeypatch.setenv("FANTASYGM_AI", "groq")
    monkeypatch.setenv("GROQ_API_KEY", "g")
    monkeypatch.delenv("GROQ_MODEL", raising=False)
    import httpx

    requests = []
    script = [
        tool_call("c1", "evaluate_trade", {"partner_id": "t4", "give": ["nfl:fake00RB3"], "get": ["nfl:fake04RB0"]}),
        answer("Second answer."),
        answer("Third answer."),
    ]

    def handler(request):
        requests.append(json.loads(request.content))
        assert request.headers["authorization"] == "Bearer g"
        return httpx.Response(200, json=script.pop(0))

    a = groq_assistant(handler)
    out = a.ask(ll, "demo-football", "t0", "Would t4 take this?", None, Job("g1"))
    # A trade result says it all: the reply is written from it, with no second request.
    assert len(requests) == 1 and out["text"].startswith("You give") and "title odds" in out["text"]
    assert out["cards"][0]["kind"] == "trade"
    first = requests[0]
    assert first["model"] == A.GROQ_MODELS[0] and first["tools"][0]["type"] == "function"
    assert "team id t0" in first["messages"][0]["content"]

    # The next question gets the last turn whole, tool calls included.
    again = a.ask(ll, "demo-football", "t0", "And now?", out["conversation_id"], Job("g2"))
    assert again["text"] == "Second answer."
    sent = requests[1]["messages"]
    assert [m["role"] for m in sent] == ["system", "user", "assistant", "tool", "assistant", "user"]
    assert sent[3]["tool_call_id"] == "c1" and json.loads(sent[3]["content"])["mine"]["title_odds_change_pts"] is not None
    # A turn further back goes back as plain question and answer, without its tool calls.
    a.ask(ll, "demo-football", "t0", "And then?", out["conversation_id"], Job("g3"))
    assert [m["role"] for m in requests[2]["messages"]] == ["system", "user", "assistant", "user", "assistant", "user"]


def test_tools_that_need_reading_still_go_back_to_the_model(ll, monkeypatch):
    monkeypatch.setenv("FANTASYGM_AI", "groq")
    monkeypatch.setenv("GROQ_API_KEY", "g")
    monkeypatch.delenv("GROQ_MODEL", raising=False)
    import httpx

    script = [tool_call("c1", "team_roster", {"team_id": "t1"}), answer("They're deep at WR.")]
    out = groq_assistant(lambda request: httpx.Response(200, json=script.pop(0))).ask(
        ll, "demo-football", "t0", "What does t1 have?", None, Job("w1"))
    assert out["text"] == "They're deep at WR." and not script


def test_written_answers_read_as_replies(ll):
    c = ctx(ll)
    for name, args in (("this_week", {}), ("luck", {}), ("who_to_root_for", {}), ("find_pickups", {"position": ""}),
                       ("find_trades", {"partner_id": "", "max_players": 1, "involving": ""})):
        out, failed = A._call_tool(c, name, args)
        text = A._written_answer(name, json.loads(out))
        assert not failed and text and "{" not in text and "_pts" not in text, (name, text)
    assert A._written_answer("team_roster", {}) is None


def test_groq_moves_to_the_next_model_when_one_is_out_of_free_requests(ll, monkeypatch):
    monkeypatch.setenv("FANTASYGM_AI", "groq")
    monkeypatch.setenv("GROQ_API_KEY", "g")
    monkeypatch.delenv("GROQ_MODEL", raising=False)
    import httpx

    models = []

    def handler(request):
        model = json.loads(request.content)["model"]
        models.append(model)
        if model == A.GROQ_MODELS[0]:
            return httpx.Response(429, headers={"retry-after": "3600"}, json={"error": {"code": "rate_limit_exceeded"}})
        return httpx.Response(200, json=answer("From the backup model."))

    a = groq_assistant(handler)
    out = a.ask(ll, "demo-football", "t0", "Hi", None, Job("g3"))
    assert out["text"] == "From the backup model." and models == list(A.GROQ_MODELS[:2])
    # The busy model sits out until it resets: the next question goes straight to the backup.
    models.clear()
    a.ask(ll, "demo-football", "t0", "Hi again", None, Job("g3b"))
    assert models == [A.GROQ_MODELS[1]]


def test_groq_rests_a_model_before_it_runs_out(ll, monkeypatch):
    monkeypatch.setenv("FANTASYGM_AI", "groq")
    monkeypatch.setenv("GROQ_API_KEY", "g")
    monkeypatch.delenv("GROQ_MODEL", raising=False)
    import httpx

    models = []

    def handler(request):
        models.append(json.loads(request.content)["model"])
        return httpx.Response(200, json=answer("<think>hmm</think>Fine."),
                              headers={"x-ratelimit-remaining-tokens": "900", "x-ratelimit-reset-tokens": "20s"})

    a = groq_assistant(handler)
    assert a.ask(ll, "demo-football", "t0", "Hi", None, Job("r1"))["text"] == "Fine."  # thinking stripped
    a.ask(ll, "demo-football", "t0", "Hi", None, Job("r2"))
    assert models == list(A.GROQ_MODELS[:2])  # the first had too little left for another request


def test_claude_answers_when_every_groq_model_is_out(ll, monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "g")
    monkeypatch.delenv("FANTASYGM_AI", raising=False)
    monkeypatch.delenv("GROQ_MODEL", raising=False)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "x")
    import httpx

    groq_up = [True]

    def handler(request):
        if groq_up[0]:
            return httpx.Response(200, json=answer("From Groq."))
        return httpx.Response(429, headers={"retry-after": "30"}, json={"error": {"code": "rate_limit_exceeded"}})

    a = groq_assistant(handler)
    a._client = FakeClient([
        SimpleNamespace(stop_reason="tool_use", content=[
            block(type="tool_use", id="u1", name="evaluate_trade",
                  input={"partner_id": "t4", "give": ["nfl:fake00RB3"], "get": ["nfl:fake04RB0"]}),
        ]),
        SimpleNamespace(stop_reason="end_turn", content=[block(type="text", text="From Claude.")]),
    ])
    assert A.status()["fallback"]
    first = a.ask(ll, "demo-football", "t0", "Hi", None, Job("f1"))
    assert first["provider"] == "groq"

    groq_up[0] = False
    monkeypatch.setattr(A.time, "sleep", lambda s: pytest.fail("waited for Groq with Claude available"))
    out = a.ask(ll, "demo-football", "t0", "Would t4 take this?", first["conversation_id"], Job("f2"))
    assert out["text"] == "From Claude." and out["provider"] == "claude"
    assert out["cards"][0]["kind"] == "trade" and out["conversation_id"] == first["conversation_id"]
    # Claude got the earlier turn as plain text, then this question.
    sent = a._client.requests[0]["messages"]
    assert [(m["role"], m["content"]) for m in sent] == [
        ("user", "Hi"), ("assistant", "From Groq."), ("user", "Would t4 take this?")]
    # The Groq conversation keeps Claude's answer, so Groq can pick up from there once it's back.
    convo = a.conversations[first["conversation_id"]]
    assert convo.messages[-2:] == [{"role": "user", "content": "Would t4 take this?"},
                                   {"role": "assistant", "content": "From Claude."}]


def test_groq_fallback_can_be_turned_off(ll, monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "g")
    monkeypatch.delenv("FANTASYGM_AI", raising=False)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "x")
    monkeypatch.setenv("FANTASYGM_AI_FALLBACK", "off")
    import httpx

    assert not A.status()["fallback"]
    a = groq_assistant(lambda request: httpx.Response(429, headers={"retry-after": "3600"}))
    with pytest.raises(A.AssistantError, match="used up"):
        a.ask(ll, "demo-football", "t0", "Hi", None, Job("f3"))


def test_free_questions_left_count_down_and_refill(ll, monkeypatch, tmp_path):
    monkeypatch.setenv("FANTASYGM_AI", "groq")
    monkeypatch.setenv("GROQ_API_KEY", "g")
    monkeypatch.delenv("GROQ_MODEL", raising=False)
    import httpx

    left = [90]

    def handler(request):
        left[0] -= 1
        return httpx.Response(200, json=answer("Hi."), headers={
            "x-ratelimit-remaining-requests": str(left[0]), "x-ratelimit-limit-requests": "100"})

    a = groq_assistant(handler)
    assert a.free_left() is None  # Groq hasn't said yet
    now = [1_000_000.0]
    monkeypatch.setattr(A.time, "time", lambda: now[0])
    out = a.ask(ll, "demo-football", "t0", "Hi", None, Job("u1"))
    # The first model reported 89; the two not asked yet count as just as far along.
    assert out["free_left"] == 3 * 89
    now[0] += A.DAY / 100 * 5  # five requests' worth of the day later
    assert a.free_left() == 3 * 94
    # Kept across a restart.
    assert groq_assistant(handler).free_left() == 3 * 94
    monkeypatch.setenv("FANTASYGM_AI", "claude")
    assert a.free_left() is None


def test_groq_errors_read_as_messages(ll, monkeypatch):
    monkeypatch.setenv("FANTASYGM_AI", "groq")
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    import httpx

    a = groq_assistant(lambda request: httpx.Response(429, headers={"retry-after": "3600"}))
    with pytest.raises(A.AssistantError, match="free key"):
        a.ask(ll, "demo-football", "t0", "Hi", None, Job("g4"))
    monkeypatch.setenv("GROQ_API_KEY", "g")
    with pytest.raises(A.AssistantError, match="used up"):
        a.ask(ll, "demo-football", "t0", "Hi", None, Job("g5"))
    a = groq_assistant(lambda request: httpx.Response(401, json={"error": {"code": "invalid_api_key"}}))
    with pytest.raises(A.AssistantError, match="isn't valid"):
        a.ask(ll, "demo-football", "t0", "Hi", None, Job("g6"))


def name(ll, pid):
    return next(p.name for p in ll.league.all_players if p.id == pid)


def test_trades_take_names_and_put_each_player_on_the_right_side(ll):
    c = ctx(ll)
    # Both on the wrong side, by name, with no partner: still my RB3 for t4's RB0.
    out = A.evaluate_trade_tool(c, "", [name(ll, "nfl:fake04RB0")], [name(ll, "nfl:fake00RB3")])
    r = c.cards[0]["result"]
    assert r["partner"] == "t4" and [p["id"] for p in r["give"]] == ["nfl:fake00RB3"]
    assert [p["id"] for p in r["get"]] == ["nfl:fake04RB0"] and out["summary"].startswith("You give")
    # The same deal again, by id and team name, adds no second card.
    A.evaluate_trade_tool(c, ll.league.team("t4").name, ["nfl:fake00RB3"], ["nfl:fake04RB0"])
    assert len(c.cards) == 1


def test_trade_errors_say_what_to_do(ll):
    _, failed = A._call_tool(ctx(ll), "evaluate_trade", {"partner_id": "", "give": [], "get": ["nfl:fake04RB0", "nfl:fake01RB0"]})
    assert failed
    out, failed = A._call_tool(ctx(ll), "evaluate_trade", {"partner_id": "", "give": [], "get": [ll.league.free_agents[0].name]})
    assert failed and "evaluate_pickup" in out
    out, failed = A._call_tool(ctx(ll), "evaluate_trade", {"partner_id": "", "give": ["Nobody Atall"], "get": []})
    assert failed and "find_player" in out


def test_counteroffers_show_the_original_trade_too(ll):
    c = ctx(ll)
    out = A.counteroffers_tool(c, "t4", ["nfl:fake00RB3"], ["nfl:fake04RB0"])
    assert out["original"].startswith("The offer as asked: You give") and c.cards and c.cards[0]["kind"] == "trade"
    assert len(c.cards) == 1 + len(out["counteroffers"])


def test_a_trade_question_without_a_card_gets_one_reminder(ll, monkeypatch):
    monkeypatch.setenv("FANTASYGM_AI", "groq")
    monkeypatch.setenv("GROQ_API_KEY", "g")
    monkeypatch.delenv("GROQ_MODEL", raising=False)
    import httpx

    requests = []
    script = [
        tool_call("c1", "league_overview", {}),
        answer("Sounds good to me."),  # no card: reminded
        tool_call("c2", "evaluate_trade", {"partner_id": "", "give": ["nfl:fake00RB3"], "get": ["nfl:fake04RB0"]}),
        answer("The deadline is next week."),  # not about a trade card: no reminder needed after one
    ]

    def handler(request):
        requests.append(json.loads(request.content))
        return httpx.Response(200, json=script.pop(0))

    a = groq_assistant(handler)
    out = a.ask(ll, "demo-football", "t0", "Is my RB3 for their RB0 a good trade?", None, Job("n1"))
    assert out["text"].startswith("You give") and [c["kind"] for c in out["cards"]] == ["trade"]
    assert requests[2]["messages"][-1]["content"] in A.NUDGES and "trade card" in requests[2]["messages"][-1]["content"]
    assert all("key" not in c for c in out["cards"])
    # A question with no trade words is never reminded.
    a.ask(ll, "demo-football", "t0", "How many teams make the playoffs?", out["conversation_id"], Job("n2"))
    assert not script
    # The reminder is not taken for a question when building history.
    roles = [m["role"] for m in requests[-1]["messages"]]
    assert roles[0] == "system" and roles[-1] == "user" and requests[-1]["messages"][-1]["content"] == "How many teams make the playoffs?"


def test_tool_summaries_say_what_the_numbers_mean(ll):
    c = ctx(ll)
    assert "deserved" in A.TOOL_FUNCS["luck"](c)["summary"]
    assert all(g["summary"] for g in A.TOOL_FUNCS["who_to_root_for"](c)["games"])
    out = A.evaluate_trade_tool(c, "t4", ["nfl:fake00RB3"], ["nfl:fake04RB0"])
    assert out["summary"].startswith("You give") and "title odds go from" in out["summary"]


def test_find_pickups_always_shows_cards_without_duplicates(ll):
    c = ctx(ll)
    out = A.find_pickups(c, "")
    assert out["pickups"] and len(c.cards) == len(out["pickups"]) <= A.PICKUP_CARDS
    assert all(card["kind"] == "pickup" for card in c.cards)
    first = out["pickups"][0]
    add = next(p for p in ll.league.all_players if p.name == first["add"])
    drop = next(p for p in ll.league.all_players if p.name == first["drop"])
    A.evaluate_pickup(c, add.id, drop.id)  # the same pickup again adds no second card
    assert len(c.cards) == len(out["pickups"])
    k = A.find_pickups(ctx(ll), "K")
    adds = [x["add"] for x in k["pickups"]]
    assert len(set(adds)) == len(adds)
    assert all("K" in next(p for p in ll.league.all_players if p.name == a).positions for a in adds)


def test_position_names_match_across_platforms():
    p = SimpleNamespace(positions=("DST",))
    assert all(A._position_matches(p, x) for x in ("D/ST", "DST", "def", "Defense", ""))
    assert not A._position_matches(p, "K")


def test_an_empty_trade_search_still_simulates_the_closest_offer(ll, monkeypatch):
    monkeypatch.setattr(A, "find_trades", lambda *a, **k: [])
    target = ll.league.team("t4").roster[0]
    c = ctx(ll)
    out = A.find_trades_tool(c, "", 2, target.name)
    assert out["closest_offer"].startswith("The offer as asked: You give") and target.name in out["closest_offer"]
    assert c.cards and c.cards[0]["result"]["get"][0]["id"] == target.id
    c = ctx(ll)
    assert A.find_trades_tool(c, "t4", 1, "")["closest_offer"] and c.cards
    assert "closest_offer" not in A.find_trades_tool(ctx(ll), "", 2, "")  # nothing to build an offer from


def test_this_week_shows_a_lineup_card_once(ll):
    c = ctx(ll)
    out = A.this_week(c)
    assert out["summary"].startswith("Against") and [k["kind"] for k in c.cards] == ["lineup"]
    assert c.cards[0]["result"]["opponent_name"] and 0 <= c.cards[0]["win"] <= 1
    A.this_week(c)
    assert len(c.cards) == 1


def test_a_lineup_question_without_a_card_gets_one_reminder(ll, monkeypatch):
    monkeypatch.setenv("FANTASYGM_AI", "groq")
    monkeypatch.setenv("GROQ_API_KEY", "g")
    monkeypatch.delenv("GROQ_MODEL", raising=False)
    import httpx

    requests = []
    script = [
        tool_call("c1", "league_overview", {}),
        answer("Start your best players."),  # no card: reminded
        tool_call("c2", "this_week", {}),
    ]

    def handler(request):
        requests.append(json.loads(request.content))
        return httpx.Response(200, json=script.pop(0))

    out = groq_assistant(handler).ask(ll, "demo-football", "t0", "Who should I start this week?", None, Job("l1"))
    assert [c["kind"] for c in out["cards"]] == ["lineup"] and not script
    assert "lineup card" in requests[2]["messages"][-1]["content"]


def _bye_round(ll):
    """A copy of the demo league in the first playoff round, with t0 (the top seed) on a bye."""
    import copy

    from fantasygm.models import Matchup

    league = copy.deepcopy(ll.league)
    league.current_week = league.regular_season_weeks + 1
    league.progress = None
    league.playoff_seeds = {f"t{i}": i + 1 for i in range(6)}
    w = league.current_week
    league.schedule = [m for m in league.schedule if m.week < w] + [
        Matchup(w, "t2", "t5", "playoff"), Matchup(w, "t3", "t4", "playoff")]
    return LoadedLeague(source=None, league=league, sport=ll.sport)


def test_a_start_sit_question_on_a_playoff_bye_answers_for_next_round(ll):
    bye = _bye_round(ll)
    rb = [p for p in bye.league.team("t0").roster if "RB" in p.positions][:2]
    for week in ("this", "next"):
        c = A.Context(bye, "t0", lambda _ll, result, _n: {**result, "card_id": "c1"}, cards=[],
                      question=f"Should I start {rb[0].name} or {rb[1].name} next round?")
        out = A.this_week(c, week)
        assert out["week"] == bye.league.current_week + 1
        assert "next round" in out["summary"] and "average playoff team" in out["summary"]
        assert rb[0].name in out["summary"] and rb[1].name in out["summary"]
        assert [k["kind"] for k in c.cards] == ["lineup"]
        assert c.cards[0]["result"]["week"] == bye.league.current_week + 1
    # Asked about this week, a bye still says so, then gives next round's lineup.
    c = A.Context(bye, "t0", lambda _ll, result, _n: {**result, "card_id": "c1"}, cards=[], question="Who do I start?")
    out = A.this_week(c)
    assert out["summary"].startswith("You have a bye this round") and "For next round" in out["summary"]


def test_next_week_in_the_regular_season(ll):
    c = A.Context(ll, "t0", lambda _ll, result, _n: {**result, "card_id": "c1"}, cards=[],
                  question="Who should I start next week?")
    out = A.this_week(c, "this")  # the question says next week, even if the model didn't
    w = ll.league.current_week + 1
    assert out["week"] == w and out["summary"].startswith(f"For week {w}") and out["lineup"]
    assert A._written_answer("this_week", out) == out["summary"]
