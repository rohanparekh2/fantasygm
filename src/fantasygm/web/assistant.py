"""Ask your GM: a chat that answers questions about the league by running the app's own simulations.

The model gets the engine as tools (trade evaluation, counteroffers, the trade search, lineup and
pickup advice, who to root for, luck) and answers from what they return. Results the page can show
(trades, pickups) come back as cards next to the answer.

Two providers, chosen with FANTASYGM_AI in .env (`groq` or `claude`):
- Groq (the default): an open model on Groq's free tier, through its OpenAI-compatible API. Needs
  a free GROQ_API_KEY. When one model hits its free limit, the next in GROQ_MODELS takes over.
  When all of them are out and Claude is set up too, that question goes to Claude instead of
  waiting (turn off with FANTASYGM_AI_FALLBACK=off).
- Claude: the Messages API. Needs the `anthropic` package and ANTHROPIC_API_KEY or an
  `ant auth login` profile. Each conversation is kept whole, so thinking blocks go back unchanged.
"""

from __future__ import annotations

import json
import os
import re
import threading
import uuid
from dataclasses import dataclass, field
from pathlib import Path
import time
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
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
# Tried in order; each has its own free-tier limits, so a question moves on when one is busy.
GROQ_MODELS = ("openai/gpt-oss-120b", "qwen/qwen3.8-27b", "openai/gpt-oss-20b")
GROQ_HISTORY = 8  # earlier questions and answers kept, without their tool calls, to stay in free limits
GROQ_MAX_WAIT = 65  # seconds to wait out a per-minute token limit, at most, before trying again
GROQ_MAX_TOKENS = 800  # output per request; Groq counts it against the per-minute limit up front
GROQ_REQUEST_TOKENS = 3500  # about what one request uses (prompt and output): skip a model with less left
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
- Trade and pickup tools take player names; use find_player when a name is unclear.
- To judge a trade, call evaluate_trade. If the other team loses projected wins on it, they'd \
likely say no: offer to look for a counteroffer, or call counteroffers if the manager asked what \
would work.
- For pickup questions, call find_pickups (or evaluate_pickup for a player the manager names).
- Any question about a specific trade calls evaluate_trade; trade ideas call find_trades. When the \
manager names players on only one side ("what can I get for X", "is trading X a good idea", "how do \
I get X"), call find_trades with involving set to that player; don't ask what they want back. The \
manager sees each simulated trade as a card, so a trade answer without one is incomplete.
- find_trades searches the whole league and takes a while; use it when the manager wants ideas, \
not to check a specific deal.
- Never answer about a specific trade or pickup without simulating it first (evaluate_trade, \
evaluate_pickup), even when the answer seems obvious.
- Fields ending in _pts are changes in percentage points. Where a tool result has a "summary", \
it says what the numbers mean: rely on it.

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
                       "the change in my chance to win this week, and why, and shows the manager a card. Uneven "
                       "trades are balanced automatically (drops and free-agent pickups). Players can be names "
                       "or ids, and each is put on the side of the team that owns them.",
        "input_schema": {
            "type": "object",
            "properties": {
                "partner_id": {"type": "string", "description": "The other team's id or name, or \"\" for "
                                                               "the team that owns the players in get."},
                "give": {"type": "array", "items": {"type": "string"}, "description": "My players to send."},
                "get": {"type": "array", "items": {"type": "string"}, "description": "Their players to get."},
            },
            "required": ["partner_id", "give", "get"], "additionalProperties": False,
        },
    },
    {
        "name": "counteroffers",
        "description": "For a trade the other team would turn down: changes of one or two players that leave "
                       "them about even in projected wins and still raise my title odds. Up to three, best "
                       "for me first, plus the original trade, each shown as a card. Players and team as in "
                       "evaluate_trade.",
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
                       "accept, each shown as a card. Slow (up to a minute). Use it for trade ideas, including "
                       "\"what can I get for X\" or \"how do I get X\" (set involving).",
        "input_schema": {
            "type": "object",
            "properties": {
                "partner_id": {"type": "string", "description": "A team id or name, or \"\" for every team."},
                "max_players": {"type": "integer", "description": "Most players per side, 1 or 2. 2 is usual."},
                "involving": {"type": "string", "description": "Only trades with this player (name or id), "
                                                              "on either side, or \"\" for any."},
            },
            "required": ["partner_id", "max_players", "involving"], "additionalProperties": False,
        },
    },
    {
        "name": "this_week",
        "description": "My matchup and my best lineup: the start/sit changes that raise my chance to win, "
                       "shown to the manager as a card. Use it for any lineup, start/sit or matchup question. "
                       "week: \"next\" when the question is about next week, next round or the next game, "
                       "otherwise \"this\". For pickups, use find_pickups.",
        "input_schema": {
            "type": "object",
            "properties": {"week": {"type": "string", "enum": ["this", "next"]}},
            "required": ["week"], "additionalProperties": False,
        },
    },
    {
        "name": "find_pickups",
        "description": "The best free-agent pickups for me right now, each simulated (title odds, playoff odds, "
                       "this week's chance to win) and shown to the manager as a card. Use it for any question "
                       "about who to pick up or stream. position: \"\" for any, or one like \"QB\", \"D/ST\", \"C\".",
        "input_schema": {
            "type": "object",
            "properties": {"position": {"type": "string"}},
            "required": ["position"], "additionalProperties": False,
        },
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
    "this_week": "Checking the matchup…",
    "find_pickups": "Trying every free agent…",
    "evaluate_pickup": "Simulating the pickup…",
    "who_to_root_for": "Checking this week's games…",
    "luck": "Checking everyone's luck…",
}


def _claude_configured() -> bool:
    """Whether Anthropic credentials look present (an API key, a token, or an `ant` profile)."""
    profile_dir = Path(os.getenv("ANTHROPIC_CONFIG_DIR", Path.home() / ".config" / "anthropic"))
    return bool(os.getenv("ANTHROPIC_API_KEY") or os.getenv("ANTHROPIC_AUTH_TOKEN") or profile_dir.exists())


def provider() -> str:
    """`groq` or `claude`: FANTASYGM_AI when set, else Groq unless only Claude is set up."""
    chosen = os.getenv("FANTASYGM_AI", "").strip().lower()
    if chosen in ("groq", "claude"):
        return chosen
    if not os.getenv("GROQ_API_KEY") and _claude_configured():
        return "claude"
    return "groq"


def configured() -> bool:
    return bool(os.getenv("GROQ_API_KEY")) if provider() == "groq" else _claude_configured()


def fallback() -> bool:
    """Whether a Groq question goes to Claude when every Groq model is at its limit."""
    off = os.getenv("FANTASYGM_AI_FALLBACK", "").strip().lower() in ("off", "0", "false", "no")
    return provider() == "groq" and not off and _claude_configured()


def status() -> dict:
    """For the page: which provider, whether it's set up, and what to do if not."""
    p = provider()
    return {"configured": configured(), "provider": p, "fallback": fallback(),
            "setup": _GROQ_SETUP if p == "groq" else _SETUP}


GROQ_USAGE = Path(".fantasygm/groq_usage.json")  # each model's daily requests left, as Groq last said
DAY = 86400.0


def _groq_models() -> list[str]:
    custom = os.getenv("GROQ_MODEL", "").strip()
    return [custom] if custom else list(GROQ_MODELS)


class AssistantError(Exception):
    """A problem the page shows as a message (no credentials, the API refused)."""


class GroqExhausted(AssistantError):
    """Every Groq model is at its free limit for longer than a question should wait."""


@dataclass
class Conversation:
    league_key: str
    me: str
    provider: str = "claude"
    messages: list = field(default_factory=list)


@dataclass
class Context:
    """What a tool call needs: the league, my team, and where to put cards for the page."""
    ll: LoadedLeague
    me: str
    with_card: Callable[[LoadedLeague, dict, int], dict]
    cards: list[dict]
    question: str = ""
    nudged: bool = False

    def reminder(self) -> str | None:
        """For a trade or lineup question about to end without its card: what to tell the model, once."""
        if self.nudged:
            return None
        for words, kind, text in _REMINDERS:
            if words.search(self.question) and not any(c["kind"] == kind for c in self.cards):
                self.nudged = True
                return text
        return None


_REMINDERS = (
    (re.compile(r"\b(trade|trades|trading|traded|deal|deals|offer|offers|swap|counter|counteroffer)\b", re.I), "trade",
     "(From the app, not the manager: your answer has no trade card. If the question names both sides of a "
     "trade, call evaluate_trade. If it names players on only one side, or asks for trade ideas, call "
     "find_trades (involving set to the player named) rather than asking what they want back. If it is "
     "about something else, such as the trade deadline, just give your answer again.)"),
    (re.compile(r"\b(start|starting|starts|sit|sitting|bench|benched|lineup|line-up|play|playing|matchup)\b", re.I), "lineup",
     "(From the app, not the manager: your answer has no lineup card. If the question is about who to start "
     "or sit, the lineup or this week's matchup, call this_week. If it is about something else, just give "
     "your answer again.)"),
)
NUDGES = {text for _, _, text in _REMINDERS}


class Assistant:
    def __init__(self, with_card: Callable[[LoadedLeague, dict, int], dict]):
        self.with_card = with_card
        self.conversations: dict[str, Conversation] = {}
        self._lock = threading.Lock()
        self._client = None
        self._http = None  # an httpx.Client for Groq; tests pass one with a mock transport
        self._groq_busy: dict[str, float] = {}  # model -> when its per-minute (or daily) limit resets
        self._usage_path = GROQ_USAGE
        try:  # model -> {"left", "limit", "at"}: kept across restarts
            self._groq_left: dict[str, dict] = json.loads(self._usage_path.read_text())
        except (OSError, ValueError):
            self._groq_left = {}

    def free_left(self) -> int | None:
        """About how many free questions are left: the Groq models' daily requests left (a question
        usually takes one). Groq gives them back gradually, the day's limit over 24 hours, so the
        count rises between questions. None until Groq has reported it, or when the chat isn't on Groq."""
        if provider() != "groq":
            return None
        now, left, limits = time.time(), [], []
        for model in _groq_models():
            if u := self._groq_left.get(model):
                left.append(min(u["limit"], u["left"] + max(0.0, now - u["at"]) * u["limit"] / DAY))
                limits.append(u["limit"])
        if not left:
            return None
        # A model not used since the app started: as far along as the ones that have been (it may have
        # been used before, so not full; backups get less use, so this leans low).
        unknown = len(_groq_models()) - len(left)
        return int(sum(left) * (1 + unknown / len(left)))

    def _note_usage(self, model: str, r) -> None:
        left, limit = _header_float(r, "x-ratelimit-remaining-requests"), _header_float(r, "x-ratelimit-limit-requests")
        if left is None or not limit:
            return
        self._groq_left[model] = {"left": left, "limit": limit, "at": time.time()}
        try:
            self._usage_path.parent.mkdir(parents=True, exist_ok=True)
            self._usage_path.write_text(json.dumps(self._groq_left))
        except OSError:
            pass

    def http(self):
        if self._http is None:
            try:
                import httpx
            except ImportError:
                raise AssistantError("The chat needs the httpx package: pip install 'fantasygm[ai]'.") from None
            self._http = httpx.Client(timeout=90)
        return self._http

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
        which = provider()
        with self._lock:
            convo = self.conversations.get(conversation_id or "")
            if convo is None or convo.league_key != league_key or convo.me != me or convo.provider != which:
                conversation_id = uuid.uuid4().hex[:12]
                convo = Conversation(league_key, me, which)
                self.conversations[conversation_id] = convo
                while len(self.conversations) > MAX_CONVERSATIONS:
                    self.conversations.pop(next(iter(self.conversations)))

        ctx = Context(ll, me, self.with_card, cards=[], question=question)
        start = len(convo.messages)
        convo.messages.append({"role": "user", "content": question})
        answered_by = which
        if which == "claude":
            text = self._ask_claude(convo.messages, ctx, job)
        else:
            backup = fallback()
            try:
                text = self._ask_groq(convo, ctx, job, can_wait=not backup)
            except GroqExhausted as e:
                if not backup:
                    raise
                text = self._claude_backup(convo, start, ctx, job, e)
                answered_by = "claude"
        job.stage = "done"
        cards = [{k: v for k, v in c.items() if k != "key"} for c in ctx.cards]
        return {"conversation_id": conversation_id, "text": text, "cards": cards, "provider": answered_by,
                "free_left": self.free_left()}

    def write(self, system: str, prompt: str) -> tuple[str, str]:
        """A short piece of writing from given facts, with no tools (the GM's note on the weekly plan):
        (the text, which provider wrote it). One request; it doesn't wait out a busy free tier."""
        job = Job("write")
        if provider() == "claude":
            return self._write_claude(system, prompt), "claude"
        key = os.getenv("GROQ_API_KEY")
        if not key:
            raise AssistantError(_GROQ_SETUP)
        models = _groq_models()
        messages = [{"role": "system", "content": system}, {"role": "user", "content": prompt}]
        for attempt in range(2):  # a model now and then spends its tokens thinking and writes nothing
            try:
                message = self._groq_complete(key, models, messages, [], job, can_wait=False)
            except GroqExhausted:
                if not fallback():
                    raise
                return self._write_claude(system, prompt), "claude"
            if text := (message.get("content") or "").strip():
                return text, "groq"
            models = models[1:] + models[:1] if len(models) > 1 else models
        raise AssistantError("The model wrote nothing.")

    def _write_claude(self, system: str, prompt: str) -> str:
        import anthropic

        try:
            response = self.client().beta.messages.create(
                model=MODEL, max_tokens=4000, betas=["server-side-fallback-2026-07-01"], fallbacks="default",
                output_config={"effort": "low"}, system=system, messages=[{"role": "user", "content": prompt}],
            )
        except anthropic.APIError as e:
            raise AssistantError(f"Claude couldn't write the note: {type(e).__name__}") from None
        return "".join(b.text for b in response.content if b.type == "text").strip()

    def _claude_backup(self, convo: Conversation, start: int, ctx: Context, job: Job, exhausted: GroqExhausted) -> str:
        """Answer a Groq conversation's question with Claude, given the earlier turns as plain text. The
        answer goes back into the Groq conversation, so the next question can go to Groq again."""
        job.stage = "Free tier is busy, asking Claude…"
        messages = _plain_turns(convo.messages[:start]) + [{"role": "user", "content": ctx.question}]
        ctx.nudged = False
        try:
            text = self._ask_claude(_alternate(messages), ctx, job)
        except AssistantError as e:
            raise AssistantError(f"{exhausted} The Claude backup didn't work either: {e}") from None
        del convo.messages[start + 1:]  # Groq's unfinished steps for this question
        convo.messages.append({"role": "assistant", "content": text})
        return text

    def _ask_claude(self, messages: list, ctx: Context, job: Job) -> str:
        """Run Claude's tool loop, adding its turns to messages."""
        import anthropic

        ll, me = ctx.ll, ctx.me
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
                    messages=messages,
                )
                messages.append({"role": "assistant", "content": response.content})
                text = "".join(b.text for b in response.content if b.type == "text").strip() or text
                if response.stop_reason == "refusal":
                    text = "I can't help with that one. Ask me about your league: trades, pickups or your lineup."
                    break
                if response.stop_reason == "pause_turn":
                    continue
                calls = [b for b in response.content if b.type == "tool_use"]
                if response.stop_reason != "tool_use" or not calls:
                    if nudge := ctx.reminder():
                        messages.append({"role": "user", "content": nudge})
                        continue
                    break
                results = []
                for call in calls:
                    job.stage = STAGES.get(call.name, "Working…")
                    results.append(_run_tool(ctx, call))
                messages.append({"role": "user", "content": results})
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
        return text

    # --- Groq: OpenAI-style chat completions with function tools. ---

    def _ask_groq(self, convo: Conversation, ctx: Context, job: Job, can_wait: bool = True) -> str:
        key = os.getenv("GROQ_API_KEY")
        if not key:
            raise AssistantError(_GROQ_SETUP)
        models = _groq_models()
        system = {"role": "system", "content": SYSTEM + "\n\n" + _context(ctx.ll, ctx.me)}
        tools = [{"type": "function", "function": {"name": t["name"], "description": t["description"],
                                                   "parameters": t["input_schema"]}} for t in TOOLS]
        start = len(convo.messages) - 1  # this question
        text = ""
        for turn in range(MAX_TURNS):
            job.stage = "thinking"
            messages = [system, *_groq_history(convo.messages, start)]
            # Small models answer from thin air when allowed: the first step of every question is a tool call.
            message = self._groq_complete(key, models, messages, tools, job, "required" if turn == 0 else "auto",
                                         can_wait)
            calls = message.get("tool_calls") or []
            content = (message.get("content") or "").strip()
            convo.messages.append({"role": "assistant", "content": content,
                                   **({"tool_calls": [{"id": c["id"], "type": "function", "function": c["function"]}
                                                      for c in calls]} if calls else {})})
            text = content or text
            if not calls:
                if nudge := ctx.reminder():
                    convo.messages.append({"role": "user", "content": nudge})
                    continue
                break
            written: list[str | None] = []
            for c in calls:
                name = c["function"]["name"]
                job.stage = STAGES.get(name, "Working…")
                try:
                    args = json.loads(c["function"].get("arguments") or "{}")
                    out, failed = _call_tool(ctx, name, args if isinstance(args, dict) else {})
                except ValueError:
                    out, failed = "Error: the arguments weren't valid JSON.", True
                convo.messages.append({"role": "tool", "tool_call_id": c["id"], "content": out})
                written.append(None if failed else _written_answer(name, json.loads(out)))
            # The free tier allows few requests a day: when the tools' results say it all (their cards show
            # the detail), the reply is written from them rather than asking the model again.
            if all(written):
                text = "\n\n".join(dict.fromkeys(written))
                convo.messages.append({"role": "assistant", "content": text})
                break
        else:
            text = text or "That took more steps than I allow for one question. Try asking something narrower."
        return text

    def _groq_complete(self, key: str, models: list[str], messages: list, tools: list, job: Job,
                       tool_choice: str = "auto", can_wait: bool = True) -> dict:
        """One completion from the first model that isn't at its limit. A model that hits its limit, or is
        about to, sits out until it resets; only when every model is out does the question wait (or, with
        can_wait False, give up at once so Claude can answer instead)."""
        import httpx

        waits = 0
        while True:
            now = time.time()
            ready = [m for m in models if self._groq_busy.get(m, 0) <= now]
            for model in ready:
                body = {"model": model, "messages": messages, "max_completion_tokens": GROQ_MAX_TOKENS,
                        "temperature": 0.3}
                if tools:
                    body |= {"tools": tools, "tool_choice": tool_choice}
                if model.startswith("openai/gpt-oss"):
                    body["reasoning_effort"] = "low"
                elif model.startswith("qwen/"):
                    body["reasoning_format"] = "hidden"  # its thinking stays out of the answer
                for attempt in range(2):
                    try:
                        r = self.http().post(GROQ_URL, json=body, headers={"Authorization": f"Bearer {key}"})
                    except httpx.HTTPError:
                        raise AssistantError("Couldn't reach Groq. Check your internet connection.") from None
                    if r.status_code == 400 and _groq_code(r) == "tool_use_failed" and attempt == 0:
                        continue  # the model wrote a broken tool call; one more try usually works
                    break
                self._note_usage(model, r)
                if r.status_code == 200:
                    left = _header_float(r, "x-ratelimit-remaining-tokens")
                    if left is not None and left < GROQ_REQUEST_TOKENS:  # the next request would fail: rest it
                        self._groq_busy[model] = time.time() + _retry_after(r)
                    message = r.json()["choices"][0]["message"]
                    if message.get("content"):
                        message["content"] = re.sub(r"<think>.*?</think>", "", message["content"], flags=re.S).strip()
                    return message
                if r.status_code in (401, 403):
                    raise AssistantError("The Groq API key isn't valid. Check GROQ_API_KEY in your .env file.")
                if r.status_code in (413, 429):  # at this model's free limit: rest it and try the next model
                    self._groq_busy[model] = time.time() + _retry_after(r)
                    continue
                if r.status_code == 404 or _groq_code(r) == "model_not_found":
                    if len(models) > 1:  # Groq retired it: the others carry on
                        self._groq_busy[model] = time.time() + 86400
                        continue
                    raise AssistantError(f"Groq doesn't offer the model {model}. Check GROQ_MODEL in your .env file.")
                if r.status_code == 400 and _groq_code(r) == "tool_use_failed":
                    raise AssistantError("The free model got confused calling the app's tools. Try rewording the question.")
                raise AssistantError(f"Groq returned an error ({r.status_code}). Try again.")
            wait = min(self._groq_busy.get(m, 0) for m in models) - time.time()
            if can_wait and wait <= GROQ_MAX_WAIT and waits < 2:
                job.stage = f"Free tier is busy, waiting {max(1, round(wait))}s…"
                time.sleep(max(0.0, wait) + 0.5)
                waits += 1
                continue
            raise GroqExhausted("The free Groq tier is used up for now. Try again later, or add "
                                "ANTHROPIC_API_KEY to .env so Claude answers when Groq is out.")


_SETUP = ("The chat is set to Claude and needs an Anthropic API key. Run `ant auth login`, or add "
          "`ANTHROPIC_API_KEY` to the `.env` file next to the app, then restart it.")
_GROQ_SETUP = ("The chat runs on Groq's free tier. Get a free key at console.groq.com/keys, add "
               "`GROQ_API_KEY` to the `.env` file next to the app, then restart it.")


def _groq_history(messages: list, start: int) -> list:
    """Older turns as plain questions and answers (their tool calls dropped, to stay in free limits),
    then the last turn and this one whole, so a follow-up knows the players and teams just looked up."""
    questions = [i for i, m in enumerate(messages[:start]) if m["role"] == "user" and m["content"] not in NUDGES]
    last = questions[-1] if questions else start
    older = [m for m in messages[:last] if (m["role"] == "user" and m["content"] not in NUDGES)
             or (m["role"] == "assistant" and m["content"] and not m.get("tool_calls"))]
    return older[-GROQ_HISTORY:] + messages[last:]


def _plain_turns(messages: list) -> list:
    """A Groq conversation's questions and final answers, without tool calls or the app's reminders."""
    return [{"role": m["role"], "content": m["content"]} for m in messages
            if (m["role"] == "user" and isinstance(m["content"], str) and m["content"] not in NUDGES)
            or (m["role"] == "assistant" and m["content"] and not m.get("tool_calls"))][-GROQ_HISTORY:]


def _alternate(messages: list) -> list:
    """Messages starting with a question and alternating roles, merging neighbours with the same role
    (a question left without an answer after an error, for one)."""
    out: list = []
    for m in messages:
        if not out and m["role"] != "user":
            continue
        if out and out[-1]["role"] == m["role"]:
            out[-1] = {"role": m["role"], "content": out[-1]["content"] + "\n\n" + m["content"]}
        else:
            out.append(dict(m))
    return out


def _groq_code(r) -> str | None:
    try:
        return r.json()["error"].get("code")
    except (ValueError, KeyError, TypeError, AttributeError):
        return None


def _header_float(r, name: str) -> float | None:
    try:
        return float(r.headers[name])
    except (KeyError, ValueError):
        return None


def _retry_after(r) -> float:
    """Seconds until the limit that was hit resets: retry-after, else Groq's token reset ("1m2.5s")."""
    try:
        return float(r.headers["retry-after"])
    except (KeyError, ValueError):
        pass
    reset = r.headers.get("x-ratelimit-reset-tokens", "")
    m = re.fullmatch(r"(?:(\d+)h)?(?:(\d+)m(?!s))?(?:([\d.]+)s)?|([\d.]+)ms", reset)
    if not reset or not m:
        return 60.0
    if m.group(4):
        return float(m.group(4)) / 1000
    h, mins, secs = (float(g) if g else 0.0 for g in m.groups()[:3])
    return h * 3600 + mins * 60 + secs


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


def _call_tool(ctx: Context, name: str, args: dict) -> tuple[str, bool]:
    """Run one tool: (its JSON result, False), or (an error message for the model, True)."""
    if name not in TOOL_FUNCS:
        return f"Error: there's no tool called {name}.", True
    try:
        return json.dumps(TOOL_FUNCS[name](ctx, **args)), False
    except (KeyError, ValueError, TypeError) as e:
        return f"Error: {e}", True


def _run_tool(ctx: Context, call) -> dict:
    """Run one Claude tool call; errors go back to the model as error results, not exceptions."""
    try:
        args = call.input if isinstance(call.input, dict) else json.loads(call.input)
    except ValueError as e:
        args, bad = None, f"Error: {e}"
    out, failed = _call_tool(ctx, call.name, args) if args is not None else (bad, True)
    return {"type": "tool_result", "tool_use_id": call.id, "content": out, **({"is_error": True} if failed else {})}


def _odds(side: dict) -> str:
    before, after = side["title_odds_pct"].split(" -> ")
    return f"title odds {before}% → {after}% ({side['title_odds_change_pts']:+} points)"


def _week(pts) -> str:
    return f", chance to win this week {pts:+} points" if pts else ""


def _trade_line(t: dict) -> str:
    return (f"With **{t['partner']}**: give {' and '.join(t['give'])}, get {' and '.join(t['get'])}. "
            f"Your {_odds(t['mine'])}.").replace("Your title odds", "Your title odds go", 1)


def _offer(text: str) -> str:
    return re.sub(r"^(The offer as asked|Counteroffer \d+): ", "", text)


def _written_answer(name: str, r: dict) -> str | None:
    """The reply for a tool whose result answers the question by itself, with its cards showing the
    detail; None when the model should read the result and answer (lookups, rosters, the standings)."""
    if name == "evaluate_trade":
        return r["summary"]
    if name == "counteroffers":
        if not r["counteroffers"]:
            return f"{_offer(r['original'])}\n\n{r['note']}"
        lines = "\n".join(f"- {_offer(c['summary'])}" for c in r["counteroffers"])
        return f"{_offer(r['original'])}\n\nChanges that get it to about even for them:\n{lines}"
    if name == "find_trades":
        if r["trades"]:
            lines = "\n".join(f"- {_trade_line(t)}" for t in r["trades"])
            return f"Trades that raise your title odds and that the other team would likely accept:\n{lines}"
        if "closest_offer" not in r:
            return "No trade turned up that helps you and that the other team would likely accept."
        text = ("No trade turned up that helps you and that the other team would likely accept. "
                f"The closest straight swap: {_offer(r['closest_offer'])}")
        if r["counteroffers"]:
            text += "\n\nChanges that get it to about even for them:\n" + "\n".join(
                f"- {_offer(c['summary'])}" for c in r["counteroffers"])
        return text
    if name == "this_week":
        return r.get("summary") or r.get("reason")
    if name == "find_pickups":
        if not r["pickups"]:
            return r.get("note")
        return "Best pickups:\n" + "\n".join(
            f"- Add **{p['add']}**" + (f", drop {p['drop']}" if p["drop"] else "") + f": {_odds(p['mine'])}"
            + _week(p.get("this_week_win_change_pts")) + "." for p in r["pickups"])
    if name == "evaluate_pickup":
        drop = f" and dropping {r['drop']}" if r["drop"] else ""
        return f"Adding {r['add']}{drop}: your {_odds(r['mine'])}{_week(r.get('this_week_win_change_pts'))}.".replace(
            "your title odds", "your title odds go", 1)
    if name == "who_to_root_for":
        if not r["games"]:
            return "No game this week moves your title odds enough to matter."
        return "This week:\n" + "\n".join(f"- {g['summary']}" for g in r["games"])
    if name == "luck":
        return r.get("summary")
    return None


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


def _resolve_team(ctx: Context, ref: str) -> str | None:
    """A team id from an id or a name ("" -> None)."""
    ref = (ref or "").strip()
    if not ref:
        return None
    teams = ctx.ll.league.teams
    for t in teams:
        if t.id == ref or t.name.lower() == ref.lower():
            return t.id
    close = [t for t in teams if ref.lower() in t.name.lower()]
    if len(close) == 1:
        return close[0].id
    raise ValueError(f"no team called {ref!r}; teams: " + ", ".join(f"{t.name} ({t.id})" for t in teams))


def _resolve_player(ctx: Context, ref: str):
    """A rostered or free-agent player from an id or a name, or a clear error naming the candidates."""
    league = ctx.ll.league
    players = league.all_players
    for p in players:
        if p.id == ref:
            return p
    q = ref.strip().lower()
    exact = [p for p in players if p.name.lower() == q]
    close = exact or [p for p in players if q and q in p.name.lower()]
    if len(close) == 1:
        return close[0]
    if not close:
        raise ValueError(f"no player called {ref!r}; try find_player")
    raise ValueError(f"{ref!r} could be " + ", ".join(f"{p.name} ({p.id})" for p in close[:6]) + "; pass the id")


def _arrange(ctx: Context, partner_ref: str, give: list[str], get: list[str]) -> tuple[str, list[str], list[str]]:
    """(partner id, my players, theirs), with each player put on the side of the team that owns them,
    and the partner taken from the players when not given."""
    league = ctx.ll.league
    owner = {p.id: t for t in league.teams for p in t.roster}
    partner = _resolve_team(ctx, partner_ref)
    mine, theirs = [], []
    for ref in [*give, *get]:
        p = _resolve_player(ctx, ref)
        t = owner.get(p.id)
        if t is None:
            raise ValueError(f"{p.name} is a free agent: use evaluate_pickup for free agents")
        if t.id == ctx.me:
            mine.append(p.id)
            continue
        if partner is None:
            partner = t.id
        if t.id != partner:
            raise ValueError(f"{p.name} is on {t.name} (team id {t.id}), not {league.team(partner).name}: "
                             "a trade here is with one team")
        theirs.append(p.id)
    if partner is None:
        raise ValueError("say which team to trade with (partner_id), or name one of their players in get")
    if partner == ctx.me:
        raise ValueError("pick another team to trade with")
    if not mine and not theirs:
        raise ValueError("add at least one player")
    return partner, list(dict.fromkeys(mine)), list(dict.fromkeys(theirs))


def _add_trade_card(ctx: Context, card: dict) -> None:
    """A trade card for the page, once per deal."""
    r = card["result"]
    key = ("trade", r.get("partner"), tuple(sorted(p["id"] for p in r["give"])),
           tuple(sorted(p["id"] for p in r["get"])))
    if all(c.get("key") != key for c in ctx.cards):
        ctx.cards.append({**card, "key": key})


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
    partner_id, give, get = _arrange(ctx, partner_id, give, get)
    trade = Trade.two_team(me, give, partner_id, get)
    ll = ctx.ll
    with ll.lock:
        league, sport = ll.league, ll.sport
        after, _ = execute_trade(league, trade, sport)
        baseline, cache = ll.baseline(SIMS)
        impacts = evaluate_trade(league, sport, trade, SIMS, 0, baseline=baseline, cache=cache)
        week = trade_week_change(league, after, sport, me)
        result = serialize.trade_result(league, after, sport, trade, impacts, me, week_change=week)
        _add_trade_card(ctx, {"kind": "trade", "result": ctx.with_card(ll, result, SIMS)})
        mine = impacts[me]
        reaction = _verdict(ctx, impacts[partner_id].expected_wins_change)
        names = lambda side: " and ".join(p["name"] for p in result[side]) or "nothing"
        return {
            "summary": (f"You give {names('give')} and get {names('get')}. Your title odds go from "
                        f"{_pct(mine.before.title_odds)}% to {_pct(mine.after.title_odds)}% "
                        f"({_pct(mine.title_odds_change):+} points). For {_team_name(ctx, partner_id)}: {reaction}."),
            "partner": _team_name(ctx, partner_id),
            "mine": _side(mine), "theirs": _side(impacts[partner_id]),
            "this_week_win_change_pts": None if week is None else _pct(week),
            "their_reaction": reaction,
        }


def counteroffers_tool(ctx: Context, partner_id: str, give: list[str], get: list[str]) -> dict:
    partner_id, give, get = _arrange(ctx, partner_id, give, get)
    original = evaluate_trade_tool(ctx, partner_id, give, get)  # its card shows next to the counteroffers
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
            _add_trade_card(ctx, {"kind": "trade", "result": ctx.with_card(ll, result, SIMS),
                                  "changes": {k: [serialize.player(p, sport, league) for p in getattr(c, k)]
                                          for k in changes}})
            mine = s.impacts[me]
            out.append({"summary": f"Counteroffer {len(out) + 1}: you give {' and '.join(p['name'] for p in result['give'])} "
                                   f"and get {' and '.join(p['name'] for p in result['get'])}. Your title odds go from "
                                   f"{_pct(mine.before.title_odds)}% to {_pct(mine.after.title_odds)}% "
                                   f"({_pct(mine.title_odds_change):+} points); about even for them.",
                        "changes": {k: v for k, v in changes.items() if v},
                        "give": [p["name"] for p in result["give"]], "get": [p["name"] for p in result["get"]],
                        "mine": _side(s.impacts[me]), "their_projected_wins_change": round(s.partner.expected_wins_change, 2)})
    return {"original": "The offer as asked: " + original["summary"], "counteroffers": out, "note": None if out else "No change of one or two players gets them to about even "
                                                           "while still helping you."}


def find_trades_tool(ctx: Context, partner_id: str, max_players: int, involving: str = "") -> dict:
    ll, me = ctx.ll, ctx.me
    partner = _resolve_team(ctx, partner_id)
    target = _resolve_player(ctx, involving) if involving.strip() else None
    if target is not None and partner is None:  # their player: search only the team that has him
        owner = next((t.id for t in ll.league.teams if any(p.id == target.id for p in t.roster)), None)
        if owner is None:
            raise ValueError(f"{target.name} is a free agent: use evaluate_pickup")
        partner = owner if owner != me else None
    league, sport = ll.league, ll.sport
    baseline, cache = ll.baseline(SIMS)
    size = max(1, min(2, max_players))  # 3-for-3 multiplies the search many times over
    # The page's own search for my team usually ran already: its screen and simulations are reused.
    found = find_trades(league, sport, me, max_players_per_side=size,
                        partner_ids=[partner] if partner else None, top_k=30 if target else 5, n_sims=SIMS,
                        baseline=baseline, cache=cache, lock=ll.lock,
                        screened=ll.screen(me, size, partner), known=ll.trade_impacts)
    if target is not None:
        found = [s for s in found if any(m.player_id == target.id for m in s.trade.moves)][:5]
    out = []
    with ll.lock:
        for s in found:
            after, _ = execute_trade(league, s.trade, sport)
            result = serialize.trade_result(league, after, sport, s.trade, s.impacts, me, s.score, s.week_change)
            _add_trade_card(ctx, {"kind": "trade", "result": ctx.with_card(ll, result, SIMS)})
            out.append({"partner": result["partner_name"], "give": [p["name"] for p in result["give"]],
                        "get": [p["name"] for p in result["get"]], "mine": _side(s.impacts[me]),
                        "their_projected_wins_change": round(s.partner.expected_wins_change, 2)})
    if out:
        return {"trades": out}
    offer = _closest_offer(ctx, partner, target)
    if offer is None:
        return {"trades": [], "note": "No trade that helps me and that they'd likely accept turned up."}
    tried = counteroffers_tool(ctx, *offer)  # simulates the offer and its fixes, each shown as a card
    return {"trades": [], "note": "The search found no trade they'd likely accept, so the closest offer was "
                                  "simulated instead, with counteroffers that fix it if any exist.",
            "closest_offer": tried["original"], "counteroffers": tried["counteroffers"]}


def _closest_offer(ctx: Context, partner: str | None, target) -> tuple[str, list[str], list[str]] | None:
    """When the search finds nothing, a straight swap to simulate: the target (or the partner's most valuable
    player) for the player of mine closest in value, or my target for theirs. None without a team or player."""
    ll, me = ctx.ll, ctx.me
    league, sport = ll.league, ll.sport
    value = lambda p: sport.player_value(p, league)
    tradeable = lambda t: [p for p in t.roster if not p.injured_slot]
    def closest(pool, player):  # same position first, then nearest in value
        same = [p for p in pool if set(p.positions) & set(player.positions)]
        return min(same or pool, key=lambda p: abs(value(p) - value(player)), default=None)
    mine = tradeable(league.team(me))
    if target is not None and any(p.id == target.id for p in mine):  # trading him away
        teams = [league.team(partner)] if partner else [t for t in league.teams if t.id != me]
        back = closest([p for t in teams for p in tradeable(t)], target)
        if back is None:
            return None
        tid = next(t.id for t in teams if any(p.id == back.id for p in t.roster))
        return tid, [target.id], [back.id]
    if target is None:
        if partner is None:
            return None
        target = max(tradeable(league.team(partner)), key=value, default=None)
        if target is None:
            return None
    owner = partner or next(t.id for t in league.teams if any(p.id == target.id for p in t.roster))
    give = closest(mine, target)
    return (owner, [give.id], [target.id]) if give else None


_NEXT_WEEK = re.compile(r"\bnext\s+(week|round|matchup|game|weekend)\b|\bupcoming\b", re.I)


def _moves(ss) -> str:
    return "; ".join(
        f"start {c.start.name} over {c.sit.name}" + (f" on {c.day:%A}" if c.day else "")
        + (f" ({c.change:+.2f} categories)" if ss.objective == "categories expected"
           else f" ({_pct(c.win_change):+} points to win)" if c.win_change is not None else "") for c in ss.changes)


def _named(ctx: Context, ss) -> str:
    """What the lineup does with the players of mine the question names (by full or last name)."""
    q = ctx.question.lower()
    if not q:
        return ""
    roster = ctx.ll.league.team(ctx.me).roster
    last = {}
    for p in roster:
        last.setdefault(p.name.split()[-1].lower(), []).append(p)
    named = [p for p in roster if p.name.lower() in q
             or (len(k := p.name.split()[-1].lower()) >= 4 and len(last[k]) == 1 and re.search(rf"\b{re.escape(k)}\b", q))]
    if not named:
        return ""
    starting = {x.player.id: x for x in ss.lineup}
    sitting = {x.player.id: x for x in ss.bench}
    bits = []
    for p in named:
        if p.id in starting:
            bits.append(f"{p.name} starts ({starting[p.id].projection:.1f} projected)")
        elif p.id in sitting:
            bits.append(f"{p.name} sits ({sitting[p.id].projection:.1f} projected)")
        elif ss.lineup or ss.bench:
            bits.append(f"{p.name} has no projection that week (a bye, injury or his game is over)")
    return (" " + "; ".join(bits) + ".") if bits else ""


def _add_lineup_card(ctx: Context, ss, win: float) -> None:
    if not any(c["kind"] == "lineup" for c in ctx.cards):
        ctx.cards.append({"kind": "lineup", "result": serialize.start_sit(ss, ctx.ll.sport, ctx.ll.league), "win": win})


def _lineup_changes(ss) -> list[dict]:
    return [{"start": s.start.name, "sit": s.sit.name, "day": s.day.isoformat() if s.day else None,
             "win_change_pts": None if s.win_change is None else _pct(s.win_change)} for s in ss.changes]


def this_week(ctx: Context, week: str = "this") -> dict:
    ll, me = ctx.ll, ctx.me
    with ll.lock:
        league, sport = ll.league, ll.sport
        if week == "next" or _NEXT_WEEK.search(ctx.question):
            return _next_week(ctx, "")
        m = matchup_outlook(league, sport, me)
        if m is None:
            reason = no_matchup_reason(league, me)
            if reason.startswith("You have a bye"):  # still in it: the lineup that counts is next round's
                return _next_week(ctx, "You have a bye this round, so your lineup doesn't count this week. ")
            return {"matchup": None, "reason": reason}
        ss = start_sit(league, sport, me)
        _add_lineup_card(ctx, ss, m.win)
        moves = _moves(ss)
        summary = (f"Against {league.team(m.opponent_id).name} you have a {_pct(m.win)}% chance to win. "
                   + (f"Best lineup changes: {moves}." if moves else "Your lineup is already the best one.")
                   + _named(ctx, ss))
        return {
            "summary": summary,
            "matchup": {"opponent": league.team(m.opponent_id).name, "win_pct": _pct(m.win),
                        "projections": [{"stat": s.stat, "mine": round(s.mine_proj, 1), "theirs": round(s.theirs_proj, 1),
                                         "win_pct": _pct(s.win)} for s in m.stats]},
            "lineup_changes": _lineup_changes(ss),
            "lineup_win_change_pts": None if ss.win_change is None else _pct(ss.win_change),
            "pickups": "Not here: call find_pickups.",
        }


def _next_week(ctx: Context, lead: str) -> dict:
    """The best lineup for the week after this one (the next playoff round, once in the playoffs).
    Called with the league lock held."""
    league, sport, me = ctx.ll.league, ctx.ll.sport, ctx.me
    week = league.current_week + 1
    playoffs = week > league.regular_season_weeks
    if league.current_week > league.regular_season_weeks:
        reason = no_matchup_reason(league, me)
        if reason.startswith("Your season is over"):
            return {"matchup": None, "reason": reason}
    ss = start_sit(league, sport, me, week=week)
    when = "next round" if playoffs else f"week {week}"
    if not ss.lineup:
        return {"matchup": None, "week": week, "reason": lead + (ss.note or f"No lineup to set for {when} yet.")}
    _add_lineup_card(ctx, ss, ss.best)
    opp = ss.opponent_id
    advance = " if you advance" if playoffs and not lead and league.matchup_for(me, league.current_week) else ""
    vs = (f"against {league.team(opp).name}" if opp
          else "against an average playoff team (your opponent isn't set yet)" if playoffs
          else "against an average team (no opponent is set yet)")
    moves = _moves(ss)
    head = f"For {when}{advance}, {vs}, you'd have a {_pct(ss.best)}% chance to win with your best lineup. "
    summary = (lead + head[0].upper() + head[1:]
               + (f"Changes from your usual lineup: {moves}." if moves else "Your usual lineup is already the best one.")
               + _named(ctx, ss))
    return {
        "summary": summary, "week": week,
        "matchup": {"opponent": league.team(opp).name if opp else None, "win_pct": _pct(ss.best)},
        "lineup": [{"slot": x.slot, "player": x.player.name, "projection": round(x.projection, 1)} for x in ss.lineup],
        "bench": [{"player": x.player.name, "projection": round(x.projection, 1)} for x in ss.bench],
        "lineup_changes": _lineup_changes(ss),
        "pickups": "Not here: call find_pickups.",
    }


PICKUP_CARDS = 2  # pickups find_pickups simulates and shows


_POSITION_ALIASES = {"DEF": "DST", "DEFENSE": "DST", "DEFENCE": "DST", "KICKER": "K"}


def _norm_position(position: str) -> str:
    p = position.strip().upper().replace("/", "").replace(" ", "")
    return _POSITION_ALIASES.get(p, p)


def _position_matches(player, position: str) -> bool:
    want = _norm_position(position)
    return not want or any(_norm_position(p) == want for p in player.positions)


def find_pickups(ctx: Context, position: str) -> dict:
    ll, me = ctx.ll, ctx.me
    with ll.lock:
        plan = stream_plan(ll.league, ll.sport, me)
        ranked = plan.plan + [o for o in plan.options if o not in plan.plan]
        picks, seen = [], set()
        for o in ranked:  # the best drop for each free agent, a few free agents
            if _position_matches(o.add, position) and o.add.id not in seen:
                seen.add(o.add.id)
                picks.append(o)
        picks = picks[:PICKUP_CARDS]
        out = []
        for o in picks:
            res = evaluate_pickup(ctx, o.add.id, o.drop.id)
            out.append({**res, "why": o.headline or None})
        if not out:
            return {"pickups": [], "note": plan.note or ("No free agent at that position helps." if position
                                                         else "No pickup helps right now."), "rules": plan.rules}
        return {"summary": " ".join(f"Add {p['add']}, drop {p['drop']}: title odds "
                                    f"{p['mine']['title_odds_change_pts']:+} points." for p in out),
                "pickups": out, "rules": plan.rules}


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
        key = (add.id, drop.id if drop else None)
        if all(c.get("key") != key for c in ctx.cards):
            ctx.cards.append({"kind": "pickup", "result": result, "key": key})
        return {"add": add.name, "drop": result["drop"]["name"] if result.get("drop") else None,
                "mine": _side(impact), "this_week_win_change_pts": None if week is None else _pct(week)}


def who_to_root_for_tool(ctx: Context) -> dict:
    ll, me = ctx.ll, ctx.me
    _, cache = ll.baseline(SIMS)
    with ll.lock:
        league = ll.league
        games = who_to_root_for(league, ll.sport, me, n_sims=SIMS, cache=cache)
        out = []
        for g in games:
            if g.root_for is None:
                continue
            a = league.team(g.root_for).name
            b = league.team(g.team_b if g.root_for == g.team_a else g.team_a).name
            title, playoff = _pct(g.title_change), _pct(g.playoff_change)
            if g.mine:
                summary = (f"Your own game against {b}: win or lose, your odds barely change." if not (title or playoff)
                           else f"Your own game: beating {b} is worth {title:+} points of title odds"
                                + (f" and {playoff:+} of playoff odds." if playoff else "."))
            else:
                which, pts = ("title", title) if title else ("playoff", playoff)
                summary = (f"Root for {a} over {b}: your {which} odds are {pts:+} points better if {a} wins "
                           f"than if {b} wins.")
            out.append({"summary": summary, "root_for": a, "against": b, "my_game": g.mine,
                        "title_odds_change_pts": _pct(g.title_change),
                        "playoff_odds_change_pts": _pct(g.playoff_change)})
        return {"games": out}


def luck(ctx: Context) -> dict:
    ll, me = ctx.ll, ctx.me
    with ll.lock:
        rep = serialize.luck(luck_report(ll.league, ll.sport, me), ll.league)
        teams = [{"team": t["name"], "wins": t["wins"], "losses": t["losses"],
                  "deserved_wins": t["deserved_wins"], "luck": t["luck"]} for t in rep["teams"]]
        mine = next((t for t in rep["teams"] if t.get("team_id", t.get("id")) == me), None)
        summary = None
        if mine is not None:
            l = mine["luck"]
            summary = (f"{mine['name']} is {mine['wins']:g}-{mine['losses']:g}; its weekly scores deserved "
                       f"{mine['deserved_wins']} wins, so it has been "
                       + (f"lucky: {l} more wins than deserved." if l > 0.25 else
                          f"unlucky: {-l} fewer wins than deserved." if l < -0.25 else "about as lucky as deserved."))
        return {"summary": summary, "note": "luck = wins minus deserved wins; positive means luckier than the scores deserved.",
                "teams": teams, "my_last_week": rep.get("recap")}


TOOL_FUNCS: dict[str, Callable[..., Any]] = {
    "league_overview": league_overview,
    "team_roster": team_roster,
    "find_player": find_player,
    "evaluate_trade": evaluate_trade_tool,
    "counteroffers": counteroffers_tool,
    "find_trades": find_trades_tool,
    "this_week": this_week,
    "find_pickups": find_pickups,
    "evaluate_pickup": evaluate_pickup,
    "who_to_root_for": who_to_root_for_tool,
    "luck": luck,
}
assert set(TOOL_FUNCS) == {t["name"] for t in TOOLS} == set(STAGES)
