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
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from fantasygm.adapters.base import NeedsLogin
from fantasygm.config import ConfigError
from fantasygm.engine import (
    evaluate_add_drop, evaluate_trade, execute_add_drop, execute_trade, find_pickups, find_trades,
    matchup_outlook, start_sit, stream_plan,
)
from fantasygm.engine.week import no_matchup_reason
from fantasygm.models import Trade
from fantasygm.web import serialize
from fantasygm.web.store import Job, LoadedLeague, Store

log = logging.getLogger(__name__)

STATIC_DIR = Path(__file__).parent / "static"


class EvaluateRequest(BaseModel):
    me: str
    partner: str
    give: list[str] = Field(default_factory=list)
    get: list[str] = Field(default_factory=list)
    sims: int = Field(2000, ge=100, le=20000)


class SearchRequest(BaseModel):
    me: str
    partner: str | None = None
    max_players: int = Field(2, ge=1, le=3)
    top: int = Field(8, ge=1, le=25)
    sims: int = Field(2000, ge=100, le=10000)


class AddDropRequest(BaseModel):
    me: str
    add: str
    drop: str | None = None
    sims: int = Field(2000, ge=100, le=20000)


class PickupsRequest(BaseModel):
    me: str
    sims: int = Field(2000, ge=100, le=10000)
    top: int = Field(8, ge=1, le=25)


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

    def check_team(ll: LoadedLeague, team_id: str) -> None:
        if team_id not in {t.id for t in ll.league.teams}:
            raise HTTPException(404, f"No team {team_id!r} in {ll.league.name}")

    # --- Leagues ---

    @app.get("/api/sources")
    def sources():
        return [
            {"key": s.key, "label": s.label, "sport": s.sport.value, "platform": s.platform.value,
             "demo": s.demo, "loaded": s.key in store.leagues}
            for s in store.sources.values()
        ]

    @app.get("/api/leagues/{key}")
    def league(key: str, refresh: bool = False):
        ll = loaded(key, refresh)
        return serialize.league_summary(key, ll.league, ll.source.demo, ll.loaded_at, ll.updates)

    @app.get("/api/leagues/{key}/outlook")
    def outlook(key: str, sims: int = Query(2000, ge=100, le=20000)):
        ll = loaded(key)
        out, _ = ll.baseline(sims)
        return serialize.season_outlook(out)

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
            return serialize.trade_result(league, after, sport, trade, impacts, body.me)

    @app.post("/api/leagues/{key}/search")
    def search(key: str, body: SearchRequest):
        ll = loaded(key)
        check_team(ll, body.me)
        if body.partner is not None:
            check_team(ll, body.partner)

        def work(job: Job) -> dict:
            with ll.lock:
                league, sport = ll.league, ll.sport
                job.stage = "baseline"
                baseline, cache = ll.baseline(body.sims)
                job.stage = "screening"

                def progress(i: int, n: int) -> None:
                    job.stage, job.progress, job.total = "simulating", i, n

                suggestions = find_trades(
                    league, sport, body.me, max_players_per_side=body.max_players,
                    partner_ids=[body.partner] if body.partner else None, top_k=body.top,
                    n_sims=body.sims, progress=progress, baseline=baseline, cache=cache,
                )
                job.stage = "done"
                return {
                    "suggestions": [
                        serialize.trade_result(
                            league, execute_trade(league, s.trade, sport)[0], sport, s.trade, s.impacts,
                            body.me, s.score,
                        )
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
            return serialize.add_drop(league, after, sport, by_id[body.add], by_id.get(body.drop or ""), impact)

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
                return {"suggestions": [
                    serialize.pickup(s, league, execute_add_drop(league, body.me, s.add.id, s.drop.id), sport)
                    for s in found
                ]}

        return {"job_id": store.start_job(work).id}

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
