"""Ask your GM: a chat that answers questions about the league by running the app's own simulations.

Claude gets the engine as tools (trade evaluation, counteroffers, the trade search, lineup and pickup
advice, who to root for, luck) and answers from what they return. Each conversation is kept here,
whole, so the model's thinking blocks go back to it unchanged on the next turn. Results the page can
show (trades, pickups) come back as cards next to the answer.

Needs the `anthropic` package and credentials: ANTHROPIC_API_KEY in .env, or an `ant auth login`
profile.
"""

from __future__ import annotations

import json
import os
import threading
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from fantasygm.engine import (
    counteroffers, evaluate_add_drop, evaluate_trade, execute_add_drop, execute_trade, find_trades,
    matchup_outlook, start_sit, stream_plan, who_to_root_for,
)
from fantasygm.engine.counter import EVEN_WINS
from fantasygm.engine.luck import luck_report
from fantasygm.engine.streaming import trade_week_change, week_win_change
from fantasygm.engine.week import no_matchup_reason
from fantasygm.models import Trade
from fantasygm.web import serialize
from fantasygm.web.store import Job, LoadedLeague

MODEL = "claude-opus-5-5"
MAX_TURNS = 12  # model calls per question, at most
MAX_CONVERSATIONS = 50
SIMS = 2000

SYSTEM = """You are the GM assistant inside fantasygm, an app that simulates a fantasy league's \
season thousands of times to judge moves by what they do to a team's title odds.

You advise one team (named in the context below) in one league. Answer the manager's questions \
about trades, pickups, lineups and the standings by calling the tools, which run the app's own \
simulations on the live league. Every number you give must come from a tool result in this \
conversation: never estimate odds, projections or player values yourself.

How to work:
- Look players up with find_player to get their ids before evaluating anything with them.
- To judge a trade, call evaluate_trade. If the other team loses projected wins on it, they'd \
likely say no: offer to look for a counteroffer, or call counteroffers if the manager asked what \
would work.
- find_trades searches the whole league and takes a while; use it when the manager wants ideas, \
not to check a specific deal.
- Title odds changes are in percentage points ("+1.9 points", from 8.6% to 10.5%).

How to answer:
- Lead with the answer, then the one or two numbers behind it. Two to five sentences in most \
cases; a short list only when comparing options.
- Plain language a fantasy manager uses. No markdown headings or tables.
- The app shows a card for each trade or pickup you evaluate, with full numbers and buttons, so \
don't repeat every figure.
- The app can't make moves on the fantasy platform; the manager does that themselves.
- If a question has nothing to do with this league or fantasy sports, say briefly that you're \
here for their league."""

# Each tool: a JSON schema the model sees, and what the page says while it runs.
TOOLS: list[dict] = [
    {
        "name": "league_overview",
        "description": "Every team's record, projected wins, playoff odds and title odds, plus the week, "
                       "the league's format and whether trades are still open. Call this first for "
                       "questions about the standings or anyone's chances.",
        "input_schema": {"type": "object", "properties": {}, "required": [], "additionalProperties": False},
    },
    {
        "name": "team_roster",
        "description": "A team's players, best first: id, positions, pro team, injury status, the app's "
                       "player value and projected stats.",
        "input_schema": {
            "type": "object",
            "properties": {"team_id": {"type": "string", "description": "Team id from league_overview."}},
            "required": ["team_id"], "additionalProperties": False,
        },
    },
    {
        "name": "find_player",
        "description": "Look players up by name (part of a name works) across every roster and the free "
                       "agents. Returns ids, who has them, and their value.",
        "input_schema": {
            "type": "object",
            "properties": {"name": {"type": "string"}},
            "required": ["name"], "additionalProperties": False,
        },
    },
    {
        "name": "evaluate_trade",
        "description": "Simulate the season with and without a trade between my team and one other team. "
                       "Returns the change in title odds, playoff odds and projected wins for both teams, "
                       "the change in my chance to win this week, and why. Uneven trades are balanced "
                       "automatically (drops and free-agent pickups).",
        "input_schema": {
            "type": "object",
            "properties": {
                "partner_id": {"type": "string", "description": "The other team's id."},
                "give": {"type": "array", "items": {"type": "string"}, "description": "Ids of my players to send."},
                "get": {"type": "array", "items": {"type": "string"}, "description": "Ids of their players to get."},
            },
            "required": ["partner_id", "give", "get"], "additionalProperties": False,
        },
    },
    {
        "name": "counteroffers",
        "description": "For a trade the other team would turn down: changes of one or two players that leave "
                       "them about even in projected wins and still raise my title odds. Up to three, best "
                       "for me first.",
        "input_schema": {
            "type": "object",
            "properties": {
                "partner_id": {"type": "string"},
                "give": {"type": "array", "items": {"type": "string"}},
                "get": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["partner_id", "give", "get"], "additionalProperties": False,
        },
    },
    {
        "name": "find_trades",
        "description": "Search for trades that raise my title odds and that the other team would likely "
                       "accept. Slow (up to a minute). partner_id \"\" searches every team.",
        "input_schema": {
            "type": "object",
            "properties": {
                "partner_id": {"type": "string", "description": "A team id, or \"\" for every team."},
                "max_players": {"type": "integer", "description": "Players per side, 1 to 3. 2 is usual."},
            },
            "required": ["partner_id", "max_players"], "additionalProperties": False,
        },
    },
    {
        "name": "this_week",
        "description": "My matchup this week (chance to win, projections), the lineup changes that raise it, "
                       "and the best free-agent pickups for this week.",
        "input_schema": {"type": "object", "properties": {}, "required": [], "additionalProperties": False},
    },
    {
        "name": "evaluate_pickup",
        "description": "Simulate the season with a free-agent pickup: the change in my title odds, playoff "
                       "odds and this week's chance to win. drop_id \"\" drops my least valuable player.",
        "input_schema": {
            "type": "object",
            "properties": {"add_id": {"type": "string"}, "drop_id": {"type": "string"}},
            "required": ["add_id", "drop_id"], "additionalProperties": False,
        },
    },
    {
        "name": "who_to_root_for",
        "description": "This week's other games, by how much each result moves my title and playoff odds.",
        "input_schema": {"type": "object", "properties": {}, "required": [], "additionalProperties": False},
    },
    {
        "name": "luck",
        "description": "Each team's record against the record its weekly scores deserved (playing every "
                       "team every week), and how my last week went.",
        "input_schema": {"type": "object", "properties": {}, "required": [], "additionalProperties": False},
    },
]

STAGES = {
    "league_overview": "Reading the standings…",
    "team_roster": "Looking at the roster…",
    "find_player": "Looking players up…",
    "evaluate_trade": "Simulating the trade…",
    "counteroffers": "Trying versions of the deal…",
    "find_trades": "Searching every deal…",
    "this_week": "Checking this week's matchup…",
    "evaluate_pickup": "Simulating the pickup…",
    "who_to_root_for": "Checking this week's games…",
    "luck": "Checking everyone's luck…",
}


def configured() -> bool:
    """Whether credentials for the API look present (an API key, a token, or an `ant` profile)."""
    profile_dir = Path(os.getenv("ANTHROPIC_CONFIG_DIR", Path.home() / ".config" / "anthropic"))
    return bool(os.getenv("ANTHROPIC_API_KEY") or os.getenv("ANTHROPIC_AUTH_TOKEN") or profile_dir.exists())


class AssistantError(Exception):
    """A problem the page shows as a message (no credentials, the API refused)."""


@dataclass
class Conversation:
    league_key: str
    me: str
    messages: list = field(default_factory=list)


@dataclass
class Context:
    """What a tool call needs: the league, my team, and where to put cards for the page."""
    ll: LoadedLeague
    me: str
    with_card: Callable[[LoadedLeague, dict, int], dict]
    cards: list[dict]


class Assistant:
    def __init__(self, with_card: Callable[[LoadedLeague, dict, int], dict]):
        self.with_card = with_card
        self.conversations: dict[str, Conversation] = {}
        self._lock = threading.Lock()
        self._client = None

    def client(self):
        if self._client is None:
            try:
                import anthropic
            except ImportError:
                raise AssistantError("The chat needs the anthropic package: pip install 'fantasygm[ai]'.") from None
            self._client = anthropic.Anthropic()
        return self._client

    def ask(self, ll: LoadedLeague, league_key: str, me: str, question: str, conversation_id: str | None,
            job: Job) -> dict:
        """Answer one question, continuing the conversation when given its id."""
        import anthropic

        with self._lock:
            convo = self.conversations.get(conversation_id or "")
            if convo is None or convo.league_key != league_key or convo.me != me:
                conversation_id = uuid.uuid4().hex[:12]
                convo = Conversation(league_key, me)
                self.conversations[conversation_id] = convo
                while len(self.conversations) > MAX_CONVERSATIONS:
                    self.conversations.pop(next(iter(self.conversations)))

        ctx = Context(ll, me, self.with_card, cards=[])
        convo.messages.append({"role": "user", "content": question})
        system = [
            {"type": "text", "text": SYSTEM, "cache_control": {"type": "ephemeral"}},
            {"type": "text", "text": _context(ll, me)},
        ]
        text = ""
        try:
            for _ in range(MAX_TURNS):
                job.stage = "thinking"
                response = self.client().beta.messages.create(
                    model=MODEL,
                    max_tokens=16000,
                    betas=["server-side-fallback-2026-07-01"],
                    fallbacks="default",
                    output_config={"effort": "medium"},
                    system=system,
                    tools=[{**t, "strict": True} for t in TOOLS],
                    messages=convo.messages,
                )
                convo.messages.append({"role": "assistant", "content": response.content})
                text = "".join(b.text for b in response.content if b.type == "text").strip() or text
                if response.stop_reason == "refusal":
                    text = "I can't help with that one. Ask me about your league: trades, pickups or your lineup."
                    break
                if response.stop_reason == "pause_turn":
                    continue
                calls = [b for b in response.content if b.type == "tool_use"]
                if response.stop_reason != "tool_use" or not calls:
                    break
                results = []
                for call in calls:
                    job.stage = STAGES.get(call.name, "Working…")
                    results.append(_run_tool(ctx, call))
                convo.messages.append({"role": "user", "content": results})
            else:
                text = text or "That took more steps than I allow for one question. Try asking something narrower."
        except anthropic.AuthenticationError:
            raise AssistantError("The Anthropic API key isn't valid. Check ANTHROPIC_API_KEY in your .env file.") from None
        except anthropic.RateLimitError:
            raise AssistantError("The Anthropic API is rate limiting requests. Try again in a minute.") from None
        except anthropic.APIConnectionError:
            raise AssistantError("Couldn't reach the Anthropic API. Check your internet connection.") from None
        except anthropic.APIStatusError as e:
            raise AssistantError(f"The Anthropic API returned an error ({e.status_code}). Try again.") from None
        except TypeError as e:  # the client found no credentials
            if "api_key" in str(e) or "auth" in str(e).lower():
                raise AssistantError(_SETUP) from None
            raise
        job.stage = "done"
        return {"conversation_id": conversation_id, "text": text, "cards": ctx.cards}


_SETUP = ("The chat needs an Anthropic API key. Run `ant auth login`, or add ANTHROPIC_API_KEY to the .env "
          "file next to the app, then restart it.")


def _context(ll: LoadedLeague, me: str) -> str:
    """The league and team this conversation is about, for the system prompt."""
    with ll.lock:
        league = ll.league
        team = league.team(me)
        fmt = "points" if league.scoring.scoring_type.value == "h2h_points" else "categories"
        closed = " Trades are closed for the season." if league.rules.trades_closed(league.current_week) else ""
        return (f"League: {league.name} ({league.sport.value}, head-to-head {fmt}, {len(league.teams)} teams, "
                f"top {league.playoff_teams} make the playoffs). Week {league.current_week} of "
                f"{league.regular_season_weeks} in the regular season.{closed}\n"
                f"You advise: {team.name} (team id {team.id}), record {_record(league.records.get(me))}.")


def _run_tool(ctx: Context, call) -> dict:
    """Run one tool call; errors go back to the model as error results, not exceptions."""
    try:
        args = call.input if isinstance(call.input, dict) else json.loads(call.input)
        out = TOOL_FUNCS[call.name](ctx, **args)
        return {"type": "tool_result", "tool_use_id": call.id, "content": json.dumps(out)}
    except (KeyError, ValueError, TypeError) as e:
        return {"type": "tool_result", "tool_use_id": call.id, "content": f"Error: {e}", "is_error": True}


# --- The tools. Each returns compact JSON for the model and may add cards for the page. ---

def _record(rec) -> str:
    if rec is None:
        return "0-0"
    return f"{rec.wins:g}-{rec.losses:g}" + (f"-{rec.ties:g}" if rec.ties else "")


def _pct(x: float) -> float:
    return round(100 * x, 1)


def _team_name(ctx: Context, team_id: str) -> str:
    return ctx.ll.league.team(team_id).name


def _check_team(ctx: Context, team_id: str) -> None:
    if team_id not in {t.id for t in ctx.ll.league.teams}:
        raise ValueError(f"no team with id {team_id!r}; use league_overview for ids")


def league_overview(ctx: Context) -> dict:
    out, _ = ctx.ll.baseline(SIMS)
    with ctx.ll.lock:
        league = ctx.ll.league
        teams = []
        for t in league.teams:
            o = out.teams[t.id]
            teams.append({
                "id": t.id, "name": t.name, "record": _record(league.records.get(t.id)),
                "projected_wins": round(o.expected_wins, 1), "playoff_odds_pct": _pct(o.playoff_odds),
                "title_odds_pct": _pct(o.title_odds), "mine": t.id == ctx.me,
            })
        teams.sort(key=lambda t: -t["title_odds_pct"])
        return {"week": league.current_week, "regular_season_weeks": league.regular_season_weeks,
                "trades_open": not league.rules.trades_closed(league.current_week), "teams": teams}


def _player_brief(p, ctx: Context, owner: str | None) -> dict:
    sport, league = ctx.ll.sport, ctx.ll.league
    return {
        "id": p.id, "name": p.name, "positions": list(p.positions), "pro_team": p.pro_team,
        "injury": p.injury_status if p.injury_status and p.injury_status.upper() not in ("ACTIVE", "NORMAL", "HEALTHY") else None,
        "owner": owner, "value": round(sport.player_value(p, league), 1),
    }


def team_roster(ctx: Context, team_id: str) -> dict:
    with ctx.ll.lock:
        _check_team(ctx, team_id)
        league, sport = ctx.ll.league, ctx.ll.sport
        t = league.team(team_id)
        players = sorted(t.roster, key=lambda p: sport.player_value(p, league), reverse=True)
        return {"team": t.name, "players": [
            {**_player_brief(p, ctx, None), "stats": {k: round(v, 2) for k, v in sport.display_stats(p, league).items()}}
            for p in players
        ]}


def find_player(ctx: Context, name: str) -> dict:
    q = name.strip().lower()
    if not q:
        raise ValueError("give part of a name")
    with ctx.ll.lock:
        league = ctx.ll.league
        found = []
        for t in league.teams:
            found += [(p, t.name) for p in t.roster if q in p.name.lower()]
        found += [(p, "free agent") for p in league.free_agents if q in p.name.lower()]
        if not found:  # try each word: "lebron" or "james"
            words = [w for w in q.split() if len(w) > 2]
            for t in league.teams:
                found += [(p, t.name) for p in t.roster if any(w in p.name.lower() for w in words)]
            found += [(p, "free agent") for p in league.free_agents if any(w in p.name.lower() for w in words)]
        return {"players": [_player_brief(p, ctx, owner) for p, owner in found[:10]]}


def _side(impact) -> dict:
    return {
        "title_odds_pct": f"{_pct(impact.before.title_odds)} -> {_pct(impact.after.title_odds)}",
        "title_odds_change_pts": _pct(impact.title_odds_change),
        "playoff_odds_change_pts": _pct(impact.playoff_odds_change),
        "projected_wins_change": round(impact.expected_wins_change, 2),
        "roster_moves": [f"picks up {p.name}" for p in (impact.adjustment.added if impact.adjustment else ())]
                        + [f"drops {p.name}" for p in (impact.adjustment.dropped if impact.adjustment else ())],
        "why": list(impact.explanation)[:4],
    }


def _verdict(ctx: Context, theirs_wins: float) -> str:
    even = EVEN_WINS[ctx.ll.league.sport]
    return ("they gain, so they'd likely accept" if theirs_wins > even
            else "about even for them, so they might accept" if theirs_wins >= -even
            else "they lose projected wins, so they'd likely say no")


def evaluate_trade_tool(ctx: Context, partner_id: str, give: list[str], get: list[str]) -> dict:
    me = ctx.me
    _check_team(ctx, partner_id)
    if partner_id == me:
        raise ValueError("pick another team to trade with")
    if not give and not get:
        raise ValueError("add at least one player")
    trade = Trade.two_team(me, give, partner_id, get)
    ll = ctx.ll
    with ll.lock:
        league, sport = ll.league, ll.sport
        after, _ = execute_trade(league, trade, sport)
        baseline, cache = ll.baseline(SIMS)
        impacts = evaluate_trade(league, sport, trade, SIMS, 0, baseline=baseline, cache=cache)
        week = trade_week_change(league, after, sport, me)
        result = serialize.trade_result(league, after, sport, trade, impacts, me, week_change=week)
        ctx.cards.append({"kind": "trade", "result": ctx.with_card(ll, result, SIMS)})
        return {
            "partner": _team_name(ctx, partner_id),
            "mine": _side(impacts[me]), "theirs": _side(impacts[partner_id]),
            "this_week_win_change_pts": None if week is None else _pct(week),
            "their_reaction": _verdict(ctx, impacts[partner_id].expected_wins_change),
        }


def counteroffers_tool(ctx: Context, partner_id: str, give: list[str], get: list[str]) -> dict:
    _check_team(ctx, partner_id)
    ll, me = ctx.ll, ctx.me
    league, sport = ll.league, ll.sport
    baseline, cache = ll.baseline(SIMS)
    found = counteroffers(league, sport, me, partner_id, give, get, n_sims=SIMS, baseline=baseline, cache=cache,
                          lock=ll.lock, even=EVEN_WINS[league.sport])
    out = []
    with ll.lock:
        for c in found:
            s = c.suggestion
            after, _ = execute_trade(league, s.trade, sport)
            week = trade_week_change(league, after, sport, me)
            result = serialize.trade_result(league, after, sport, s.trade, s.impacts, me, s.score, week)
            changes = {k: [p.name for p in getattr(c, k)] for k in ("give_added", "give_removed", "get_added", "get_removed")}
            ctx.cards.append({"kind": "trade", "result": ctx.with_card(ll, result, SIMS),
                              "changes": {k: [serialize.player(p, sport, league) for p in getattr(c, k)]
                                          for k in changes}})
            out.append({"changes": {k: v for k, v in changes.items() if v},
                        "give": [p["name"] for p in result["give"]], "get": [p["name"] for p in result["get"]],
                        "mine": _side(s.impacts[me]), "their_projected_wins_change": round(s.partner.expected_wins_change, 2)})
    return {"counteroffers": out, "note": None if out else "No change of one or two players gets them to about even "
                                                           "while still helping you."}


def find_trades_tool(ctx: Context, partner_id: str, max_players: int) -> dict:
    ll, me = ctx.ll, ctx.me
    if partner_id:
        _check_team(ctx, partner_id)
    league, sport = ll.league, ll.sport
    baseline, cache = ll.baseline(SIMS)
    found = find_trades(league, sport, me, max_players_per_side=max(1, min(3, max_players)),
                        partner_ids=[partner_id] if partner_id else None, top_k=5, n_sims=SIMS,
                        baseline=baseline, cache=cache, lock=ll.lock)
    out = []
    with ll.lock:
        for s in found:
            after, _ = execute_trade(league, s.trade, sport)
            result = serialize.trade_result(league, after, sport, s.trade, s.impacts, me, s.score, s.week_change)
            ctx.cards.append({"kind": "trade", "result": ctx.with_card(ll, result, SIMS)})
            out.append({"partner": result["partner_name"], "give": [p["name"] for p in result["give"]],
                        "get": [p["name"] for p in result["get"]], "mine": _side(s.impacts[me]),
                        "their_projected_wins_change": round(s.partner.expected_wins_change, 2)})
    return {"trades": out}


def this_week(ctx: Context) -> dict:
    ll, me = ctx.ll, ctx.me
    with ll.lock:
        league, sport = ll.league, ll.sport
        m = matchup_outlook(league, sport, me)
        if m is None:
            return {"matchup": None, "reason": no_matchup_reason(league, me)}
        ss = start_sit(league, sport, me)
        plan = stream_plan(league, sport, me)
        return {
            "matchup": {"opponent": league.team(m.opponent_id).name, "win_pct": _pct(m.win),
                        "projections": [{"stat": s.stat, "mine": round(s.mine_proj, 1), "theirs": round(s.theirs_proj, 1),
                                         "win_pct": _pct(s.win)} for s in m.stats]},
            "lineup_changes": [{"start": s.start.name, "sit": s.sit.name, "day": s.day.isoformat() if s.day else None,
                                "win_change_pts": None if s.win_change is None else _pct(s.win_change)}
                               for s in ss.changes],
            "lineup_win_change_pts": None if ss.win_change is None else _pct(ss.win_change),
            "pickups": [{"add": o.add.name, "add_id": o.add.id, "drop": o.drop.name, "drop_id": o.drop.id,
                         "win_change_pts": _pct(o.win_change)} for o in plan.plan[:3]],
        }


def evaluate_pickup(ctx: Context, add_id: str, drop_id: str) -> dict:
    ll, me = ctx.ll, ctx.me
    with ll.lock:
        league, sport = ll.league, ll.sport
        after = execute_add_drop(league, me, add_id, drop_id or None)
        baseline, cache = ll.baseline(SIMS)
        impact = evaluate_add_drop(league, sport, me, add_id, drop_id or None, SIMS, 0, baseline, cache)
        by_id = {p.id: p for p in league.all_players}
        add, drop = by_id[add_id], by_id.get(drop_id or "")
        week = week_win_change(league, sport, me, add, drop)
        result = serialize.add_drop(league, after, sport, add, drop, impact, week_change=week)
        ctx.cards.append({"kind": "pickup", "result": result})
        return {"add": add.name, "drop": result["drop"]["name"] if result.get("drop") else None,
                "mine": _side(impact), "this_week_win_change_pts": None if week is None else _pct(week)}


def who_to_root_for_tool(ctx: Context) -> dict:
    ll, me = ctx.ll, ctx.me
    _, cache = ll.baseline(SIMS)
    with ll.lock:
        league = ll.league
        games = who_to_root_for(league, ll.sport, me, n_sims=SIMS, cache=cache)
        return {"games": [{"root_for": league.team(g.root_for).name,
                           "against": league.team(g.team_b if g.root_for == g.team_a else g.team_a).name,
                           "my_game": g.mine, "title_odds_change_pts": _pct(g.title_change),
                           "playoff_odds_change_pts": _pct(g.playoff_change)} for g in games]}


def luck(ctx: Context) -> dict:
    ll, me = ctx.ll, ctx.me
    with ll.lock:
        rep = serialize.luck(luck_report(ll.league, ll.sport, me), ll.league)
        teams = [{"team": t["name"], "wins": t["wins"], "losses": t["losses"],
                  "deserved_wins": t["deserved_wins"], "luck": t["luck"]} for t in rep["teams"]]
        return {"teams": teams, "my_last_week": rep.get("recap")}


TOOL_FUNCS: dict[str, Callable[..., Any]] = {
    "league_overview": league_overview,
    "team_roster": team_roster,
    "find_player": find_player,
    "evaluate_trade": evaluate_trade_tool,
    "counteroffers": counteroffers_tool,
    "find_trades": find_trades_tool,
    "this_week": this_week,
    "evaluate_pickup": evaluate_pickup,
    "who_to_root_for": who_to_root_for_tool,
    "luck": luck,
}
assert set(TOOL_FUNCS) == {t["name"] for t in TOOLS} == set(STAGES)
