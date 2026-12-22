"""Your GM: a weekly game plan for your team, and alerts when news changes your lineup.

The plan is made on the server once a week (when the league moves to a new week, or the first time
the page asks), from the app's own engines: the lineup that gives the best chance to win, the pickup
worth making (with a waiver bid in a budget league), the best trade the other team would likely take,
injuries to watch, and the game to root for. The AI writes a short note on top, from those numbers
only; without it (no key, the free tier used up) the note is written from a template.

Alerts come from reloads of the league (the auto-refresh and the injury-news check): when a player on
your team changes status, the best lineup is worked out before and after, and the alert says what to
do about it: start someone else, start him again, or nothing.

Accounts that are signed in somewhere have their leagues watched: loaded, kept fresh by the
auto-refresh, and given a plan each week, whether or not the page is open. Plans and alerts are kept
in the accounts database (web.accounts, gm_notes); the demo leagues' plans live in memory.
FANTASYGM_GM=off stops the background watching (plans are still made when the page asks).
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from dataclasses import dataclass
from typing import Callable

from fantasygm.engine import (
    evaluate_add_drop, execute_trade, find_trades, matchup_outlook, start_sit, stream_plan, who_to_root_for,
)
from fantasygm.engine.faab import faab_bids
from fantasygm.engine.luck import _arrays, _outcome, _result
from fantasygm.engine.week import no_matchup_reason
from fantasygm.models import League, Player, ScoringType, Sport
from fantasygm.web import serialize
from fantasygm.web.store import Job, LoadedLeague, PlayerUpdate, Source, Store, status_label

log = logging.getLogger(__name__)

SIMS = 2000  # for the pickup's waiver bid, the trade search and who to root for (as the page uses)
ALERT_SIMS = 4000  # each of the two lineups an alert compares
TRADE_SIZE = 2  # players a side, as the page's trade search
WATCH_MINUTES = 10
PLANS_PER_DAY = 5  # plans an account can ask to have made again, a day
HISTORY = 6  # earlier weeks' plans shown

SEVERITY = {"Healthy": 0, "Questionable": 1, "Day-to-day": 1, "Game-time decision": 1, "Probable": 0,
            "Doubtful": 2, "Out": 3, "IR": 3, "Suspended": 3}

WRITER_SYSTEM = """You are the general manager for one fantasy team, writing a short note at the top of \
this week's game plan. Write two to four short sentences in plain words: what's at stake this week, \
then the move that matters most and why. Use only the facts and numbers given, written as they are \
(62%, +4.1 points); never make up a number, a player or news. If the team has no game this week, \
say what to do to be ready for the next one. "where_the_season_is" says where the team stands: \
follow it exactly, and say what it means for this team rather than repeating it. If "this_weeks_game" is given, the team plays this week. The steps are listed \
under your note, so don't go through every one. No markdown, no lists, no greeting, no sign-off."""

Writer = Callable[[str, str], tuple[str, str]]  # (system, prompt) -> (text, who wrote it)


def enabled() -> bool:
    return os.getenv("FANTASYGM_GM", "on").strip().lower() not in ("off", "0", "false", "no")


def _pct(x: float) -> str:
    if 0 < x < 0.01:
        return "under 1%"
    if 0.99 < x < 1:
        return "over 99%"
    return f"{round(100 * x)}%"


def _pts(x: float) -> str:
    return f"{100 * x:+.1f} points"


def _names(ps: list[Player]) -> str:
    names = [p.name for p in ps]
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


def _brief(p: Player) -> dict:
    return {"id": p.id, "name": p.name}


def _step(kind: str, title: str, detail: str = "", value: float | None = None, unit: str | None = None,
          tab: str = "home", players: list[Player] = (), **extra) -> dict:
    return {"kind": kind, "title": title, "detail": detail, "value": None if value is None else round(value, 4),
            "unit": unit, "tab": tab, "players": [_brief(p) for p in players], **extra}


# --- The weekly plan ---

def _injury_step(league: League, team_id: str) -> dict | None:
    """Players on the team's active roster who are hurt, with the news on them (football)."""
    from fantasygm.data import news

    week = league.current_week
    hurt = [p for p in league.team(team_id).roster
            if not p.injured_slot and (status_label(p) != "Healthy" or not p.available(week))]
    if not hurt:
        return None
    lines = []
    for p in hurt:
        label = status_label(p) if status_label(p) != "Healthy" else "Out this week"
        line = f"{p.name}: {label}"
        note = news.desk().note(p, week) if news.enabled() and p.sport is Sport.FOOTBALL else None
        if note and note.get("summary"):
            line += f". {note['summary'].rstrip('.')}"
        lines.append(line + ".")
    return _step("injuries", f"Keep an eye on {_names(hurt)}", " ".join(lines), tab="lineup", players=hurt)


def _lineup_step(league: League, sport, team_id: str) -> dict | None:
    ss = start_sit(league, sport, team_id)
    if not ss.changes:
        return None
    first, more = ss.changes[0], len(ss.changes) - 1
    title = f"Start {first.start.name} over {first.sit.name}" + (f" on {first.day:%A}" if first.day else "")
    cats = ss.objective == "categories expected"
    detail = first.reason + (f" And {more} more lineup {'change' if more == 1 else 'changes'}." if more else "")
    value, unit = (ss.best - ss.by_points, "categories") if cats else (ss.win_change, "win")
    return _step("lineup", title, detail.strip(), value, unit, "lineup", [first.start, first.sit])


def _pickup_step(ll: LoadedLeague, team_id: str) -> dict | None:
    league, sport = ll.league, ll.sport
    sp = stream_plan(league, sport, team_id)
    if not sp.plan:
        return None
    o = sp.plan[0]
    if sp.objective == "categories":
        value, unit = (o.total if abs(o.later) >= 0.005 else o.expected_wins_change), "categories"
    elif sp.objective == "title":
        value, unit = o.total, "title"
    else:
        value, unit = (o.total if len(o.weeks) > 1 else o.win_change), "win"
    detail = o.headline or ""
    bid = None
    if league.rules.faab_budget is not None:
        baseline, cache = ll.baseline(SIMS)
        impact = evaluate_add_drop(league, sport, team_id, o.add.id, o.drop.id, SIMS, 0, baseline, cache)
        b = faab_bids(league, team_id, [impact.title_odds_change])[0]
        if b is not None:
            bid = b.amount
            detail = (detail.rstrip(".") + ". " if detail else "") + f"If he's on waivers, bid ${b.amount}."
    more = len(sp.plan) - 1
    if more:
        detail += f" {more} more {'pickup' if more == 1 else 'pickups'} on the list."
    return _step("pickup", f"Add {o.add.name}, drop {o.drop.name}", detail.strip(), value, unit, "pickups",
                 [o.add, o.drop], bid=bid)


def _trade_step(ll: LoadedLeague, team_id: str) -> dict | None:
    """The best trade the other team would likely take. Don't call it holding the league's lock."""
    league, sport = ll.league, ll.sport
    if league.rules.trades_closed(league.current_week):
        return None
    baseline, cache = ll.baseline(SIMS)
    found = find_trades(league, sport, team_id, max_players_per_side=TRADE_SIZE, top_k=3, n_sims=SIMS,
                        baseline=baseline, cache=cache, lock=ll.lock, screened=ll.screen(team_id, TRADE_SIZE),
                        known=ll.trade_impacts)
    if not found:
        return None
    s = found[0]
    with ll.lock:
        t = serialize.trade_result(league, execute_trade(league, s.trade, sport)[0], sport, s.trade, s.impacts,
                                   team_id, s.score, s.week_change)
    give = [p for p in league.team(team_id).roster if p.id in {x["id"] for x in t["give"]}]
    get = [p for x in t["get"] for p in league.all_players if p.id == x["id"]]
    units = "category wins" if league.scoring.scoring_type is ScoringType.H2H_CATEGORIES else "wins"
    detail = f"{t['partner_name']} loses no projected {units} on it, so they'd likely say yes."
    if len(found) > 1:
        detail += f" {len(found) - 1} more {'deal' if len(found) == 2 else 'deals'} in Trades."
    return _step("trade", f"Offer {_names(give)} to {t['partner_name']} for {_names(get)}", detail,
                 t["mine"]["title_odds_change"], "title", "finder", give + get,
                 partner=t["partner"], give=[p.id for p in give], get=[p.id for p in get])


def _root_step(ll: LoadedLeague, team_id: str) -> dict | None:
    _, cache = ll.baseline(SIMS)
    with ll.lock:
        league = ll.league
        games = who_to_root_for(league, ll.sport, team_id, n_sims=SIMS, cache=cache)
        g = next((g for g in games if not g.mine and g.root_for and g.title_change >= 0.001), None)
        if g is None:
            return None
        fav = league.team(g.root_for).name
        other = league.team(g.team_b if g.root_for == g.team_a else g.team_a).name
        return _step("root", f"Root for {fav} over {other}", "Nothing to do, just watch.", g.title_change,
                     "title", "standings")


def make_plan(ll: LoadedLeague, team_id: str, writer: Writer | None = None,
              stage: Callable[[str], None] = lambda s: None) -> dict:
    """This week's plan for the team: the matchup, the steps in order, and the GM's note."""
    league, sport = ll.league, ll.sport
    week = league.current_week
    steps: list[dict] = []
    with ll.lock:
        stage("Checking your matchup…")
        m = matchup_outlook(league, sport, team_id)
        matchup = None if m is None else {"opponent_id": m.opponent_id, "opponent": league.team(m.opponent_id).name,
                                          "win": round(m.win, 4)}
        bye = no_matchup_reason(league, team_id) if m is None else None
        if (s := _injury_step(league, team_id)) is not None:
            steps.append(s)
        if m is not None:
            stage("Checking every lineup…")
            if (s := _lineup_step(league, sport, team_id)) is not None:
                steps.insert(0, s)
        stage("Trying every free agent…")
        if (s := _pickup_step(ll, team_id)) is not None:
            steps.append(s)
    stage("Searching for trades…")
    try:
        if (s := _trade_step(ll, team_id)) is not None:
            steps.append(s)
    except Exception as e:  # the rest of the plan still stands
        log.warning("The plan's trade search failed: %s", e)
    # The pickup and the trade, bigger first when they're measured the same way.
    moves = [s for s in steps if s["kind"] in ("pickup", "trade")]
    if len(moves) == 2 and moves[0]["unit"] == moves[1]["unit"] and (moves[1]["value"] or 0) > (moves[0]["value"] or 0):
        i, j = steps.index(moves[0]), steps.index(moves[1])
        steps[i], steps[j] = steps[j], steps[i]
    stage("Finding who to root for…")  # on a bye most of all: the other games are all that's left
    if (s := _root_step(ll, team_id)) is not None:
        steps.append(s)

    team = league.team(team_id)
    plan = {"week": week, "made_at": time.time(), "team_id": team_id, "team_name": team.name,
            "matchup": matchup, "bye": bye, "steps": steps, "sport": league.sport.value}
    stage("Writing your plan…")
    plan["take"], plan["written_by"] = _take(plan, league, writer)
    return plan


def _facts(plan: dict, league: League) -> str:
    rec = league.records.get(plan["team_id"])
    facts = {
        "team": plan["team_name"], "league": league.name, "sport": plan["sport"], "week": plan["week"],
        "record": None if rec is None else f"{rec.wins:g}-{rec.losses:g}" + (f"-{rec.ties:g}" if rec.ties else ""),
        "where_the_season_is": _stage(league, plan["team_id"]),
        "this_weeks_game": None if plan["matchup"] is None else
                           {"opponent": plan["matchup"]["opponent"], "chance_to_win": _pct(plan["matchup"]["win"])},
        "no_game_this_week": plan["bye"],
        "steps": [{"move": s["title"], "why": s["detail"], **({"worth": _worth(s)} if s["value"] is not None else {})}
                  for s in plan["steps"]],
    }
    return json.dumps(facts, indent=1)


def _stage(league: League, team_id: str) -> str:
    """Where the team's season stands this week, in words, so the note doesn't guess."""
    week = league.current_week
    m = league.matchup_for(team_id, week)
    if week <= league.regular_season_weeks:
        return (f"regular season, week {week} of {league.regular_season_weeks}; the top {league.playoff_teams} "
                "teams make the playoffs")
    if m is not None and m.kind == "consolation":
        return ("playoffs, but this team is in the consolation bracket: it's out of the title race, and this "
                "week's game is for pride and final placing only")
    if m is not None:
        return "playoffs, winners bracket: win this week's game to stay alive for the title"
    if team_id in league.eliminated:
        return "playoffs: this team has been knocked out and has no more games"
    return "playoffs: this team has a bye this round and is still alive for the title"


def _worth(s: dict) -> str:
    v, unit = s["value"], s["unit"]
    if unit == "categories":
        return f"{v:+.2f} categories expected"
    if unit == "title":
        return f"{_pts(v)} of title odds"
    return f"{_pts(v)} on the chance to win"


def _take(plan: dict, league: League, writer: Writer | None) -> tuple[str, str | None]:
    """The GM's note: written by the AI from the plan's facts, or from a template without it."""
    if writer is not None:
        try:
            text, by = writer(WRITER_SYSTEM, "This week's facts:\n" + _facts(plan, league))
            if text.strip():
                return text.strip(), by
        except Exception as e:  # no key, the free tier is used up, an outage: the template will do
            log.warning("The GM's note fell back to the template: %s", e)
    return template_take(plan), None


def template_take(plan: dict) -> str:
    steps = [s for s in plan["steps"] if s["kind"] not in ("injuries", "root")]
    if plan["matchup"]:
        win, opp = plan["matchup"]["win"], plan["matchup"]["opponent"]
        first = (f"You're a long shot against {opp} this week ({_pct(win)} to win)." if win < 0.1 else
                 f"You're a big favorite against {opp} this week ({_pct(win)} to win)." if win > 0.9 else
                 f"You're {_pct(win)} to beat {opp} this week.")
    else:
        first = (plan["bye"] or "You have no game this week.").rstrip(".") + "."
    if not steps:
        return first + " Your team is set: no lineup change, pickup or trade helps right now."
    top = steps[0]
    rest = f" After that, {steps[1]['title'][0].lower() + steps[1]['title'][1:]}." if len(steps) > 1 else ""
    return f"{first} The move that matters most: {top['title'][0].lower() + top['title'][1:]} ({_worth(top)}).{rest}"


def outcome(plan: dict, league: League, sport) -> dict | None:
    """How a past week went: the result and score, when the league has the week's final lines."""
    week, team = plan["week"], plan["team_id"]
    if week >= league.current_week or plan.get("matchup") is None:
        return None
    lines = league.results.get(week, {})
    opp = plan["matchup"]["opponent_id"]
    if team not in lines or opp not in lines:
        return None
    w, l, _ = _result(sport, league, _arrays(lines[team], league), _arrays(lines[opp], league))
    out = {"result": _outcome(w, l)}
    if league.scoring.scoring_type is ScoringType.H2H_POINTS:
        out["score"], out["opponent_score"] = round(lines[team].get("FPTS", 0.0), 1), round(lines[opp].get("FPTS", 0.0), 1)
    else:
        out["score"], out["opponent_score"] = w, l
    return out


# --- Alerts ---

def _starters(ss) -> tuple[set[str], str | None]:
    """The best lineup's starters (football), or the first day's (basketball), and that day."""
    if ss is None:
        return set(), None
    if ss.days:
        d, starters, _ = ss.days[0]
        return {x.player.id for x in starters}, d.isoformat()
    return {x.player.id for x in ss.lineup}, None


def _lineup(ll: LoadedLeague, team_id: str, day: str | None = None):
    try:
        with ll.lock:
            if ll.league.matchup_for(team_id, ll.league.current_week) is None:
                return None
            ss = start_sit(ll.league, ll.sport, team_id, n_sims=ALERT_SIMS)
    except Exception as e:
        log.warning("Lineup for an alert failed: %s", e)
        return None
    return ss


def make_alerts(old: LoadedLeague, new: LoadedLeague, team_id: str, updates: list[PlayerUpdate]) -> list[dict]:
    """What each change on the team means for its lineup. Players whose game is over, and players in
    an IR slot, are left out."""
    from fantasygm.data import news

    league = new.league
    week = league.current_week
    prog = league.progress_for(week)
    done = prog.finished if prog else set()
    roster = {p.id: p for p in league.team(team_id).roster}
    mine = [u for u in updates if u.team_id == team_id and u.player_id in roster
            and u.player_id not in done and not roster[u.player_id].injured_slot]
    if not mine:
        return []
    same_week = old.league.current_week == week
    before_ss = _lineup(old, team_id) if same_week and any(u.kind == "status" for u in mine) else None
    after_ss = _lineup(new, team_id) if any(u.kind == "status" for u in mine) else None
    before, day = _starters(before_ss)
    after, _ = _starters(after_ss)
    by_id = {p.id: p for p in league.all_players}
    names = lambda ids: _names([by_id[i] for i in ids if i in by_id])
    chance = (after_ss.best if after_ss is not None and after_ss.objective == "chance to win" else None)

    out = []
    for u in mine:
        p = roster[u.player_id]
        alert = {"player": _brief(p), "before": u.before, "after": u.after, "kind": u.kind, "day": day,
                 "dedupe": f"{week}:{u.player_id}:{u.kind}:{u.after}"}
        if u.kind == "team":
            out.append({**alert, "level": "info", "title": f"{p.name} is now on {u.after}",
                        "text": "His new team's schedule and role change his outlook. Check his projection.",
                        "tab": "team"})
            continue
        worse = SEVERITY.get(u.after, 1) > SEVERITY.get(u.before, 1)
        was, now = p.id in before, p.id in after
        if after_ss is None:
            level, text = "info", ("You have no game this week, so nothing to change yet."
                                   if league.matchup_for(team_id, week) is None else "Check your lineup before his game.")
        elif worse and was and not now:
            subs = sorted(after - before)
            level = "act"
            if subs:
                text = f"Start {names(subs)} in his place."
            else:
                text = "No one on your bench can take his spot: pick someone up."
                alert["tab"] = "pickups"
        elif worse and now and SEVERITY.get(u.after, 1) >= 3:  # ruled out, but the projections haven't caught up
            level, text = "act", "He's ruled out: start someone else in his place."
        elif worse and now:
            level, text = "watch", "He's still in your best lineup. Check again before his game."
        elif worse:
            level, text = "info", "He wasn't in your best lineup, so nothing changes."
        elif now and not was and before_ss is not None:
            sat = sorted(before - after)
            level, text = "act", (f"Start him again over {names(sat)}." if sat else "Put him back in your lineup.")
        elif now:
            level, text = "info", "He's in your best lineup."
        else:
            level, text = "info", "Your best lineup doesn't change."
        note = news.desk().note(p, week) if news.enabled() and p.sport is Sport.FOOTBALL else None
        out.append({"tab": "lineup", **alert, "level": level, "title": f"{p.name}: {u.before} → {u.after}", "text": text,
                    "news": note.get("summary") if note else None,
                    "win": None if chance is None else round(chance, 4)})
    return out


# --- Keeping plans and alerts, and watching leagues ---

@dataclass
class _Slot:
    owner: int | None
    key: str
    team: str


class GM:
    def __init__(self, store: Store, writer: Writer | None = None):
        self.store = store
        self.writer = writer
        self.accounts = store.accounts
        self._demo: dict[tuple[str, str, int], dict] = {}  # (league key, team, week) -> plan
        self._making: dict[tuple, Job] = {}
        self._viewed: dict[tuple[int, str], str] = {}  # (owner, league key) -> the team last looked at
        self.failed: dict[tuple, str] = {}  # (owner, league key, team, week) -> why its plan couldn't be made
        self._lock = threading.Lock()
        store.on_reload = self.on_reload

    # Plans

    def _slot(self, ll: LoadedLeague, team: str) -> _Slot:
        return _Slot(ll.source.owner, ll.source.key, team)

    def plans(self, ll: LoadedLeague, team: str, limit: int = HISTORY + 1) -> list[dict]:
        s = self._slot(ll, team)
        if s.owner is None:
            found = [p for (k, t, _), p in self._demo.items() if (k, t) == (s.key, team)]
            return sorted(found, key=lambda p: -p["week"])[:limit]
        return self.accounts.notes(s.owner, s.key, team, "plan", limit)

    def plan(self, ll: LoadedLeague, team: str) -> dict | None:
        week = ll.league.current_week
        return next((p for p in self.plans(ll, team) if p["week"] == week), None)

    def history(self, ll: LoadedLeague, team: str) -> list[dict]:
        week = ll.league.current_week
        past = [p for p in self.plans(ll, team) if p["week"] < week][:HISTORY]
        with ll.lock:
            return [{**p, "outcome": outcome(p, ll.league, ll.sport)} for p in past]

    def making(self, ll: LoadedLeague, team: str) -> Job | None:
        job = self._making.get((ll.source.owner, ll.source.key, team, ll.league.current_week))
        return job if job is not None and job.status == "running" else None

    def start(self, ll: LoadedLeague, team: str, again: bool = False, refund: Callable[[], None] | None = None) -> Job | None:
        """Make this week's plan in the background, unless there is one (or one is being made). With
        `again`, make it over. Returns the job making it, if any."""
        s = self._slot(ll, team)
        week = ll.league.current_week
        slot = (s.owner, s.key, team, week)
        with self._lock:
            running = self._making.get(slot)
            if running is not None and running.status == "running":
                return running
            if not again and (self.plan(ll, team) is not None or slot in self.failed):
                return None
            self.failed.pop(slot, None)

            def work(job: Job) -> dict:
                try:
                    plan = make_plan(ll, team, self.writer, stage=lambda text: setattr(job, "stage", text))
                except Exception as e:  # said on the page; tried again when asked, or next week
                    log.warning("Making a plan for %s failed: %s", s.key, e)
                    self.failed[slot] = f"{type(e).__name__}: {e}"
                    if refund:
                        refund()
                    raise
                self.save(s, plan)
                job.stage = "done"
                return {"week": plan["week"]}

            job = self.store.start_job(work, owner=s.owner)
            self._making[slot] = job
            for k in [k for k, j in self._making.items() if j.status != "running" and k != slot]:
                del self._making[k]
            return job

    def save(self, s: _Slot, plan: dict) -> None:
        if s.owner is None:
            self._demo[(s.key, s.team, plan["week"])] = plan
            while len(self._demo) > 100:
                self._demo.pop(next(iter(self._demo)))
        else:
            self.accounts.add_note(s.owner, s.key, s.team, "plan", plan["week"], f"week {plan['week']}", plan,
                                   replace=True)

    # Alerts

    def alerts(self, ll: LoadedLeague, team: str, limit: int = 20) -> list[dict]:
        s = self._slot(ll, team)
        if s.owner is None:
            return []
        return self.accounts.notes(s.owner, s.key, team, "alert", limit)

    def seen(self, ll: LoadedLeague, team: str) -> None:
        s = self._slot(ll, team)
        if s.owner is not None:
            self.accounts.mark_seen(s.owner, s.key, team, "alert")

    def viewed(self, ll: LoadedLeague, team: str) -> None:
        if ll.source.owner is not None:
            self._viewed[(ll.source.owner, ll.source.key)] = team

    def team_for(self, ll: LoadedLeague) -> str | None:
        """Whose plan and alerts to make in the background: the platform's my-team, else the one last looked at."""
        team = ll.league.my_team_id or self._viewed.get((ll.source.owner, ll.source.key))
        return team if team and any(t.id == team for t in ll.league.teams) else None

    def on_reload(self, source: Source, old: LoadedLeague, new: LoadedLeague, updates: list[PlayerUpdate]) -> None:
        """Called by the store after a league reloads, with what changed: alerts, and a plan for a new week."""
        if source.demo or source.owner is None:
            return
        team = self.team_for(new)
        if team is None:
            return
        if new.league.current_week != old.league.current_week:
            self.start(new, team)
        if not any(u.team_id == team for u in updates):
            return

        def work() -> None:
            try:
                for a in make_alerts(old, new, team, updates):
                    self.accounts.add_note(source.owner, source.key, team, "alert", new.league.current_week,
                                           a.pop("dedupe"), a)
            except Exception as e:
                log.warning("Alerts for %s failed: %s", source.key, e)

        threading.Thread(target=work, name="fantasygm-alerts", daemon=True).start()

    # Watching

    def watch_once(self) -> int:
        """Load the leagues of every signed-in account and make sure each has this week's plan.
        Returns how many plans were started."""
        started = 0
        for uid in self.accounts.active_users():
            for source in self.store.visible(uid):
                if source.demo:
                    continue
                try:
                    ll = self.store.get(source.key, user_id=uid)
                except Exception as e:  # a login that needs renewing, an outage: try next round
                    log.info("Watching %s: couldn't load it (%s)", source.key, e)
                    continue
                team = self.team_for(ll)
                if team is not None and self.plan(ll, team) is None and self.start(ll, team) is not None:
                    started += 1
        return started

    def start_watching(self, minutes: float = WATCH_MINUTES) -> None:
        if minutes <= 0 or not enabled():
            return

        def loop() -> None:
            time.sleep(20)
            while True:
                try:
                    self.watch_once()
                except Exception as e:
                    log.warning("Watching leagues failed: %s", e)
                time.sleep(minutes * 60)

        threading.Thread(target=loop, name="fantasygm-gm", daemon=True).start()
