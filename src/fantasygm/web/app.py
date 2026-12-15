"""The HTTP API, plus the built frontend (src/fantasygm/web/static) when present.

Run with `fantasygm serve`. Simulation endpoints are plain `def`s, so FastAPI
runs them in its thread pool; the trade search runs as a background job the
page polls for progress.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from fantasygm.adapters.base import NeedsLogin
from fantasygm.config import ConfigError
from fantasygm.engine import (
    category_plan, counteroffers, evaluate_add_drop, evaluate_trade, execute_add_drop, execute_trade, find_pickups, find_trades,
    matchup_outlook, start_sit, stream_plan, who_to_root_for,
)
from fantasygm.engine.counter import EVEN_WINS
from fantasygm.engine.luck import luck_report
from fantasygm.engine.streaming import trade_week_change, week_win_change
from fantasygm.engine.week import no_matchup_reason, week_odds
from fantasygm.loader import current_season
from fantasygm.models import Platform, ScoringType, Sport, Trade
from fantasygm.web import cards, connections, history
from fantasygm.web import serialize
from fantasygm.web.assistant import Assistant, AssistantError, status as assistant_status_info
from fantasygm.web.store import Job, LoadedLeague, Store

log = logging.getLogger(__name__)

STATIC_DIR = Path(__file__).parent / "static"

class EvaluateRequest(BaseModel):
    me: str
    partner: str
    give: list[str] = Field(default_factory=list)
    get: list[str] = Field(default_factory=list)
    sims: int = Field(2000, ge=100, le=20000)


class AskRequest(BaseModel):
    me: str
    question: str = Field(min_length=1, max_length=2000)
    conversation_id: str | None = Field(None, max_length=40)


class SearchRequest(BaseModel):
    me: str
    partner: str | None = None
    max_players: int = Field(2, ge=1, le=3)
    top: int = Field(8, ge=1, le=25)
    sims: int = Field(2000, ge=100, le=10000)
    # Only deals that don't lower the partner's title odds (off: their projected points are the bar).
    protect_partner_title: bool = False


class AddDropRequest(BaseModel):
    me: str
    add: str
    drop: str | None = None
    sims: int = Field(2000, ge=100, le=20000)


class PickupsRequest(BaseModel):
    me: str
    sims: int = Field(2000, ge=100, le=10000)
    top: int = Field(8, ge=1, le=25)


class PlanRequest(BaseModel):
    me: str
    sims: int = Field(2000, ge=100, le=10000)


class ConnectRequest(BaseModel):
    platform: str
    sport: str
    league_id: str = Field(min_length=1, max_length=200)
    label: str = Field("", max_length=80)
    espn_s2: str | None = Field(None, max_length=2000)
    swid: str | None = Field(None, max_length=200)
    sleeper_username: str | None = Field(None, max_length=100)


class LoginRequest(BaseModel):
    code: str = Field(min_length=1)


def create_app(store: Store | None = None) -> FastAPI:
    app = FastAPI(title="fantasygm", version="0.1.0")
    if store is None:
        store = Store()
        # Reload open platform leagues in the background so injury news shows up on its own.
        store.start_auto_refresh(float(os.getenv("FANTASYGM_REFRESH_MINUTES", "30")))
    app.state.store = store

    # --- Errors: setup problems become messages the page can show ---

    @app.exception_handler(ConfigError)
    def config_error(_: Request, e: ConfigError):
        return JSONResponse(status_code=400, content={"detail": str(e)})

    @app.exception_handler(NeedsLogin)
    def needs_login(_: Request, e: NeedsLogin):
        return JSONResponse(
            status_code=401,
            content={"detail": f"Log in to {e.platform.value.title()} to load this league.",
                     "login": {"platform": e.platform.value, "url": e.url}},
        )

    @app.exception_handler(NotImplementedError)
    def not_supported(_: Request, e: NotImplementedError):
        return JSONResponse(status_code=501, content={"detail": f"Not supported yet: {e}"})

    def loaded(key: str, refresh: bool = False) -> LoadedLeague:
        try:
            return store.get(key, refresh)
        except KeyError:
            raise HTTPException(404, f"No league source {key!r}") from None

    def with_card(ll: LoadedLeague, result: dict, n_sims: int) -> dict:
        """A trade result with the id of its shareable card."""
        context = {"league_name": ll.league.name, "week": ll.league.current_week, "n_sims": n_sims}
        return {**result, "card_id": store.save_card(result, context)}

    @app.get("/api/cards/{card_id}.svg")
    def trade_card(card_id: str):
        found = store.cards.get(card_id)
        if found is None:
            raise HTTPException(404, "No such card (cards last until the app restarts).")
        draw = cards.recap_card_svg if found[1].get("kind") == "recap" else cards.trade_card_svg
        return Response(draw(*found), media_type="image/svg+xml",
                        headers={"Cache-Control": "private, max-age=3600"})

    def check_team(ll: LoadedLeague, team_id: str) -> None:
        if team_id not in {t.id for t in ll.league.teams}:
            raise HTTPException(404, f"No team {team_id!r} in {ll.league.name}")

    # --- Leagues ---

    @app.get("/api/sources")
    def sources():
        return [
            {"key": s.key, "label": s.label, "sport": s.sport.value, "platform": s.platform.value,
             "demo": s.demo, "loaded": s.key in store.leagues, "removable": s.connection is not None}
            for s in store.sources.values()
        ]

    @app.get("/api/connect/options")
    def connect_options():
        s = store.settings
        return {
            "platforms": [
                {"platform": p.value, "name": connections.NAMES[p], "sports": [x.value for x in sports],
                 "ready": p is not Platform.YAHOO or bool(s.yahoo_consumer_key and s.yahoo_consumer_secret)}
                for p, sports in connections.SUPPORTED.items()
            ],
            "football_season": current_season(Sport.FOOTBALL),
        }

    @app.post("/api/sources")
    def connect(body: ConnectRequest):
        try:
            c = connections.validate(connections.Connection(
                Platform(body.platform), Sport(body.sport), body.league_id, body.label, body.espn_s2, body.swid,
                body.sleeper_username,
            ))
        except ValueError as e:
            raise HTTPException(400, str(e)) from None
        if c.platform is Platform.YAHOO and not (store.settings.yahoo_consumer_key and store.settings.yahoo_consumer_secret):
            raise ConfigError("Yahoo needs the app's YAHOO_CONSUMER_KEY and YAHOO_CONSUMER_SECRET in .env first.")
        source = store.connect(c)
        return {"key": source.key, "label": source.label}

    @app.delete("/api/sources/{key}")
    def disconnect(key: str):
        try:
            store.disconnect(key)
        except KeyError:
            raise HTTPException(404, "Only leagues connected in the app can be removed here.") from None
        return {"ok": True}

    @app.get("/api/sleeper/leagues")
    def sleeper_leagues(username: str = Query(min_length=1, max_length=100)):
        try:
            return connections.sleeper_leagues(username, current_season(Sport.FOOTBALL))
        except ValueError as e:
            raise HTTPException(404, str(e)) from None

    @app.post("/api/espn/browser-cookies")
    def espn_browser_cookies(request: Request):
        """Read the ESPN login from this computer's browsers. POST, so other sites can't trigger it
        cross-origin, and only for requests addressed to localhost, so DNS rebinding can't either."""
        host = (request.headers.get("host") or "").rsplit(":", 1)[0].strip("[]")
        if host not in ("127.0.0.1", "localhost", "::1"):
            raise HTTPException(403, "Importing browser cookies only works when the app is opened at localhost.")
        try:
            return connections.espn_browser_cookies()
        except ValueError as e:
            raise HTTPException(404, str(e)) from None

    @app.get("/api/leagues/{key}")
    def league(key: str, refresh: bool = False):
        ll = loaded(key, refresh)
        return serialize.league_summary(key, ll.league, ll.source.demo, ll.loaded_at, ll.updates)

    @app.get("/api/leagues/{key}/outlook")
    def outlook(key: str, sims: int = Query(2000, ge=100, le=20000)):
        ll = loaded(key)
        out, _ = ll.baseline(sims)
        demo = ll.source is not None and ll.source.demo
        past = [] if demo else history.record(key, ll.league.current_week, out)
        return {**serialize.season_outlook(out), "history": past}

    @app.get("/api/leagues/{key}/players/{player_id}")
    def player_detail(key: str, player_id: str):
        """One player, for the player panel: who has him and where his value ranks at his position."""
        ll = loaded(key)
        with ll.lock:
            league, sport = ll.league, ll.sport
            owner = next((t for t in league.teams if any(p.id == player_id for p in t.roster)), None)
            p = next((p for p in league.all_players if p.id == player_id), None)
            if p is None:
                raise HTTPException(404, "No such player in this league.")
            pos = p.positions[0] if p.positions else ""
            peers = sorted((q for q in league.all_players if pos in q.positions),
                           key=lambda q: sport.player_value(q, league), reverse=True)
            return {
                "player": serialize.player(p, sport, league),
                "team_id": owner.id if owner else None,
                "team_name": owner.name if owner else None,
                "position": pos,
                "position_rank": next(i for i, q in enumerate(peers, 1) if q.id == p.id),
                "position_count": len(peers),
            }

    @app.get("/api/leagues/{key}/teams/{team_id}")
    def team(key: str, team_id: str):
        ll = loaded(key)
        check_team(ll, team_id)
        with ll.lock:
            league, sport = ll.league, ll.sport
            t = league.team(team_id)
            players = sorted(
                (serialize.player(p, sport, league) for p in t.roster), key=lambda p: p["value"], reverse=True
            )
            return {
                "id": t.id,
                "name": t.name,
                "players": players,
                "profile": serialize._profile(sport.profile(t, league)),
            }

    @app.get("/api/leagues/{key}/free-agents")
    def free_agents(key: str, limit: int = Query(50, ge=1, le=200)):
        ll = loaded(key)
        with ll.lock:
            league, sport = ll.league, ll.sport
            players = sorted(
                (serialize.player(p, sport, league) for p in league.free_agents),
                key=lambda p: p["value"], reverse=True,
            )
            return players[:limit]

    # --- Trades ---

    @app.post("/api/leagues/{key}/evaluate")
    def evaluate(key: str, body: EvaluateRequest):
        ll = loaded(key)
        check_team(ll, body.me)
        check_team(ll, body.partner)
        if body.me == body.partner:
            raise HTTPException(400, "Pick a different team to trade with.")
        if not body.give and not body.get:
            raise HTTPException(400, "Add at least one player to the trade.")
        trade = Trade.two_team(body.me, body.give, body.partner, body.get)
        with ll.lock:
            league, sport = ll.league, ll.sport
            try:
                after, _ = execute_trade(league, trade, sport)
            except ValueError as e:
                raise HTTPException(400, str(e)) from None
            baseline, cache = ll.baseline(body.sims)
            impacts = evaluate_trade(league, sport, trade, body.sims, 0, baseline=baseline, cache=cache)
            week = trade_week_change(league, after, sport, body.me)
            return with_card(ll, serialize.trade_result(league, after, sport, trade, impacts, body.me,
                                                        week_change=week), body.sims)

    @app.post("/api/leagues/{key}/counteroffers")
    def counter(key: str, body: EvaluateRequest):
        """Small changes to a trade that the other team would accept and that still help me."""
        ll = loaded(key)
        check_team(ll, body.me)
        check_team(ll, body.partner)
        if body.me == body.partner:
            raise HTTPException(400, "Pick a different team to trade with.")

        def work(job: Job) -> dict:
            league, sport = ll.league, ll.sport
            job.stage = "baseline"
            baseline, cache = ll.baseline(body.sims)
            job.stage = "screening"

            def progress(i: int, n: int) -> None:
                job.stage, job.progress, job.total = "simulating", i, n

            found = counteroffers(league, sport, body.me, body.partner, body.give, body.get, n_sims=body.sims,
                                  baseline=baseline, cache=cache, progress=progress, lock=ll.lock,
                                  even=EVEN_WINS[league.sport])
            job.stage = "done"
            out = []
            with ll.lock:
                for c in found:
                    s = c.suggestion
                    after, _ = execute_trade(league, s.trade, sport)
                    week = trade_week_change(league, after, sport, body.me)
                    out.append({
                        **{k: [serialize.player(p, sport, league) for p in getattr(c, k)]
                           for k in ("give_added", "give_removed", "get_added", "get_removed")},
                        "result": with_card(ll, serialize.trade_result(league, after, sport, s.trade, s.impacts, body.me,
                                                                       s.score, week), body.sims),
                    })
            return {"counteroffers": out}

        return {"job_id": store.start_job(work).id}

    @app.post("/api/leagues/{key}/search")
    def search(key: str, body: SearchRequest):
        ll = loaded(key)
        check_team(ll, body.me)
        if body.partner is not None:
            check_team(ll, body.partner)

        def work(job: Job) -> dict:
            league, sport = ll.league, ll.sport
            job.stage = "baseline"
            baseline, cache = ll.baseline(body.sims)
            job.stage = "screening"
            screened = ll.screen(body.me, body.max_players, body.partner)

            def progress(i: int, n: int) -> None:
                job.stage, job.progress, job.total = "simulating", i, n

            # Takes the league's lock a trade at a time, so the rest of the app stays responsive.
            # The screen and each simulated trade are kept, so the chat's searches reuse them.
            suggestions = find_trades(
                league, sport, body.me, max_players_per_side=body.max_players,
                partner_ids=[body.partner] if body.partner else None, top_k=body.top,
                n_sims=body.sims, progress=progress, baseline=baseline, cache=cache, lock=ll.lock,
                protect_partner_title=body.protect_partner_title, screened=screened, known=ll.trade_impacts,
            )
            job.stage = "done"
            with ll.lock:
                return {
                    "suggestions": [
                        with_card(ll, serialize.trade_result(
                            league, execute_trade(league, s.trade, sport)[0], sport, s.trade, s.impacts,
                            body.me, s.score, s.week_change,
                        ), body.sims)
                        for s in suggestions
                    ]
                }

        return {"job_id": store.start_job(work).id}

    # --- This week ---

    @app.get("/api/leagues/{key}/matchup")
    def matchup(key: str, team: str):
        ll = loaded(key)
        check_team(ll, team)
        with ll.lock:
            m = matchup_outlook(ll.league, ll.sport, team)
            if m is None:
                return {"matchup": None, "reason": no_matchup_reason(ll.league, team)}
            return {"matchup": serialize.matchup(m, ll.league), "reason": None}

    @app.get("/api/leagues/{key}/luck")
    def luck(key: str, team: str):
        """Each team's record against what its weekly scores deserved, and the team's last week."""
        ll = loaded(key)
        check_team(ll, team)
        with ll.lock:
            out = serialize.luck(luck_report(ll.league, ll.sport, team), ll.league)
            season = out["teams"]
            mine = next((t for t in season if t["team_id"] == team), None)
            if out["recap"]:
                context = {"kind": "recap", "league_name": ll.league.name, "units": out["units"], "season": mine,
                           "luck_rank": season.index(mine) + 1 if mine else None, "teams": len(season)}
                out["recap"]["card_id"] = store.save_card(out["recap"], context)
            return out

    @app.get("/api/leagues/{key}/root-for")
    def root_for(key: str, team: str, sims: int = Query(2000, ge=100, le=20000)):
        """This week's games, by what each is worth to the team: who to root for."""
        ll = loaded(key)
        check_team(ll, team)
        _, cache = ll.baseline(sims)
        with ll.lock:
            league = ll.league
            games = who_to_root_for(league, ll.sport, team, n_sims=sims, cache=cache)
            odds = week_odds(league, ll.sport)
            return {"week": league.current_week, "games": [serialize.game_stakes(g, league, odds) for g in games]}

    @app.get("/api/leagues/{key}/week-odds")
    def week_odds_all(key: str):
        """Every team's chance to win its matchup this week, for the standings."""
        ll = loaded(key)
        with ll.lock:
            odds = week_odds(ll.league, ll.sport)
            return {"week": ll.league.current_week, "teams": [
                {"team_id": o.team_id, "opponent_id": o.opponent_id, "opponent_name": ll.league.team(o.opponent_id).name,
                 "win": serialize.r(o.win), "tie": serialize.r(o.tie)}
                for o in odds.values()
            ]}

    @app.get("/api/leagues/{key}/streams")
    def streams(key: str, team: str):
        ll = loaded(key)
        check_team(ll, team)
        with ll.lock:
            return serialize.stream_plan(stream_plan(ll.league, ll.sport, team), ll.sport, ll.league)

    @app.get("/api/leagues/{key}/startsit")
    def startsit(key: str, team: str):
        ll = loaded(key)
        check_team(ll, team)
        with ll.lock:
            return serialize.start_sit(start_sit(ll.league, ll.sport, team), ll.sport, ll.league)

    # --- Free-agent moves ---

    @app.post("/api/leagues/{key}/add-drop")
    def add_drop(key: str, body: AddDropRequest):
        ll = loaded(key)
        check_team(ll, body.me)
        with ll.lock:
            league, sport = ll.league, ll.sport
            try:
                after = execute_add_drop(league, body.me, body.add, body.drop)
            except ValueError as e:
                raise HTTPException(400, str(e)) from None
            baseline, cache = ll.baseline(body.sims)
            impact = evaluate_add_drop(league, sport, body.me, body.add, body.drop, body.sims, 0, baseline, cache)
            by_id = {p.id: p for p in league.all_players}
            add, drop = by_id[body.add], by_id.get(body.drop or "")
            week = week_win_change(league, sport, body.me, add, drop)
            return serialize.add_drop(league, after, sport, add, drop, impact, week_change=week)

    @app.post("/api/leagues/{key}/pickups")
    def pickups(key: str, body: PickupsRequest):
        ll = loaded(key)
        check_team(ll, body.me)

        def work(job: Job) -> dict:
            with ll.lock:
                league, sport = ll.league, ll.sport
                job.stage = "baseline"
                baseline, cache = ll.baseline(body.sims)
                job.stage = "screening"

                def progress(i: int, n: int) -> None:
                    job.stage, job.progress, job.total = "simulating", i, n

                found = find_pickups(
                    league, sport, body.me, n_sims=body.sims, top_k=body.top,
                    baseline=baseline, cache=cache, progress=progress,
                )
                job.stage = "done"
                return {"suggestions": serialize.pickups(found, league, body.me, sport)}

        return {"job_id": store.start_job(work).id}

    @app.post("/api/leagues/{key}/category-plan")
    def plan(key: str, body: PlanRequest):
        ll = loaded(key)
        check_team(ll, body.me)
        if ll.league.scoring.scoring_type is ScoringType.H2H_POINTS or not hasattr(ll.sport, "category_rates"):
            raise HTTPException(400, "The category plan is for category leagues.")

        def work(job: Job) -> dict:
            with ll.lock:
                league, sport = ll.league, ll.sport
                job.stage = "baseline"
                baseline, cache = ll.baseline(body.sims)
                job.stage = "screening"

                def progress(i: int, n: int) -> None:
                    job.stage, job.progress, job.total = "simulating", i, n

                found = category_plan(league, sport, body.me, baseline=baseline, cache=cache, progress=progress)
                job.stage = "done"
                out = serialize.category_plan(found, sport, league)
                out["trades"] = [with_card(ll, t, baseline.n_sims) for t in out["trades"]]
                return out

        return {"job_id": store.start_job(work).id}

    # --- Ask your GM ---

    assistant = Assistant(with_card)

    @app.get("/api/assistant")
    def assistant_status():
        return {**assistant_status_info(), "free_left": assistant.free_left()}

    @app.post("/api/leagues/{key}/ask")
    def ask(key: str, body: AskRequest):
        """Answer a question about the league, in the background: the model may run several simulations."""
        ll = loaded(key)
        check_team(ll, body.me)

        def work(job: Job) -> dict:
            try:
                return assistant.ask(ll, key, body.me, body.question, body.conversation_id, job)
            except AssistantError as e:
                return {"conversation_id": body.conversation_id, "text": None, "cards": [], "error": str(e)}

        return {"job_id": store.start_job(work, chat=True).id}

    @app.get("/api/jobs/{job_id}")
    def job(job_id: str):
        j = store.jobs.get(job_id)
        if j is None:
            raise HTTPException(404, "No such job (it may have expired).")
        return {"id": j.id, "status": j.status, "stage": j.stage, "progress": j.progress, "total": j.total,
                "result": j.result, "error": j.error}

    # --- Yahoo login ---

    def yahoo():
        s = store.settings
        if not (s.yahoo_consumer_key and s.yahoo_consumer_secret):
            return None
        from fantasygm.adapters.yahoo import YahooAdapter
        return YahooAdapter(s.yahoo_consumer_key, s.yahoo_consumer_secret, interactive=False)

    @app.get("/api/auth/yahoo")
    def yahoo_status():
        y = yahoo()
        if y is None:
            return {"configured": False, "authorized": False, "url": None}
        return {"configured": True, "authorized": y.is_authorized(), "url": y.authorize_url()}

    @app.post("/api/auth/yahoo")
    def yahoo_login(body: LoginRequest):
        y = yahoo()
        if y is None:
            raise ConfigError("Set YAHOO_CONSUMER_KEY and YAHOO_CONSUMER_SECRET in .env first.")
        try:
            y.complete_login(body.code)
        except ValueError as e:
            raise HTTPException(400, str(e)) from None
        return {"configured": True, "authorized": True, "url": y.authorize_url()}

    # --- Frontend ---

    if (STATIC_DIR / "index.html").exists():
        app.mount("/assets", StaticFiles(directory=STATIC_DIR / "assets"), name="assets")

        @app.get("/{path:path}", include_in_schema=False)
        def spa(path: str):
            if path.startswith("api/"):
                raise HTTPException(404)
            file = STATIC_DIR / path
            if path and file.is_file() and STATIC_DIR.resolve() in file.resolve().parents:
                return FileResponse(file)
            return FileResponse(STATIC_DIR / "index.html")
    else:
        @app.get("/", include_in_schema=False)
        def not_built():
            return HTMLResponse(
                "<h1>fantasygm API is running</h1><p>The frontend isn't built yet: "
                "<code>cd frontend &amp;&amp; npm install &amp;&amp; npm run build</code>, "
                "or run <code>npm run dev</code> there. API docs: <a href='/docs'>/docs</a>.</p>"
            )

    return app
