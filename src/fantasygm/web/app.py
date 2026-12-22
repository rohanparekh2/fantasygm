"""The HTTP API, plus the built frontend (src/fantasygm/web/static) when present.

Run with `fantasygm serve`. Simulation endpoints are plain `def`s, so FastAPI
runs them in its thread pool; the trade search runs as a background job the
page polls for progress.

Anyone can open the demo leagues. Connecting a league takes an account (web.accounts): a session
cookie says who's asking, and every league endpoint answers only for leagues that account can see.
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
from fantasygm.engine.lineups import week_side
from fantasygm.engine.week import no_matchup_reason, week_odds
from fantasygm.loader import current_season
from fantasygm.models import Platform, ScoringType, Sport, Trade
from fantasygm.web import cards, connections, history
from fantasygm.web.accounts import AccountError, User, daily_limit
from fantasygm.web import serialize
from fantasygm.web.assistant import Assistant, AssistantError, status as assistant_status_info
from fantasygm.web.gm import GM, PLANS_PER_DAY
from fantasygm.web.live import LiveDesk
from fantasygm.web.store import Job, LoadedLeague, Store

log = logging.getLogger(__name__)

STATIC_DIR = Path(__file__).parent / "static"

class EvaluateRequest(BaseModel):
    me: str
    partner: str
    give: list[str] = Field(default_factory=list)
    get: list[str] = Field(default_factory=list)
    sims: int = Field(2000, ge=100, le=20000)


CHAT_PER_DAY = 25  # each account's questions a day (FANTASYGM_CHAT_PER_DAY); a question usually takes 1-3 requests


class AskRequest(BaseModel):
    me: str
    question: str = Field(min_length=1, max_length=2000)
    conversation_id: str | None = Field(None, max_length=40)


class TeamRequest(BaseModel):
    me: str = Field(min_length=1, max_length=100)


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
    code: str = Field(min_length=1, max_length=200)


class AccountRequest(BaseModel):
    email: str = Field(min_length=1, max_length=254)
    password: str = Field(min_length=1, max_length=200)


class PasswordRequest(BaseModel):
    password: str = Field(min_length=1, max_length=200)
    new_password: str | None = Field(None, max_length=200)


SESSION_COOKIE = "fgm_session"
UNSAFE = {"POST", "PUT", "PATCH", "DELETE"}


def signups_open(accounts) -> bool:
    """FANTASYGM_SIGNUPS=closed lets only the first account be made (a copy for you and nobody else)."""
    return os.getenv("FANTASYGM_SIGNUPS", "open").lower() != "closed" or accounts.count() == 0


def create_app(store: Store | None = None) -> FastAPI:
    app = FastAPI(title="fantasygm", version="0.1.0")
    watch = store is None
    if store is None:
        store = Store()
        # Reload open platform leagues in the background so injury news shows up on its own.
        store.start_auto_refresh(float(os.getenv("FANTASYGM_REFRESH_MINUTES", "30")))
        # Injury news from the web for injured rostered players (data/news.py; FANTASYGM_NEWS=off to stop).
        store.start_news_checks()
    app.state.store = store
    accounts = store.accounts
    accounts.prune_sessions()

    @app.middleware("http")
    async def same_origin_only(request: Request, call_next):
        """A change (POST, DELETE...) must come from this app's own pages, not another site using
        the visitor's cookie. Browsers send Origin with those requests; it has to match the host."""
        if request.method in UNSAFE and request.url.path.startswith("/api/"):
            origin = request.headers.get("origin")
            if origin and origin != "null":
                host = origin.split("://", 1)[-1]
                if host != request.headers.get("host"):
                    return JSONResponse(status_code=403, content={"detail": "Requests from other sites aren't allowed."})
            elif origin == "null":
                return JSONResponse(status_code=403, content={"detail": "Requests from other sites aren't allowed."})
        return await call_next(request)

    def user_of(request: Request) -> User | None:
        return accounts.session_user(request.cookies.get(SESSION_COOKIE))

    def uid(request: Request) -> int | None:
        u = user_of(request)
        return u.id if u else None

    def need_user(request: Request) -> User:
        u = user_of(request)
        if u is None:
            raise HTTPException(401, {"message": "Sign in first.", "account": True})
        return u

    def set_session(response: Response, request: Request, user: User) -> None:
        secure = request.url.scheme == "https" or os.getenv("FANTASYGM_SECURE_COOKIES", "").lower() in ("1", "true", "yes")
        response.set_cookie(SESSION_COOKIE, accounts.start_session(user.id), max_age=30 * 86400, httponly=True,
                            samesite="lax", secure=secure, path="/")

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

    @app.exception_handler(HTTPException)
    def http_error(_: Request, e: HTTPException):
        if isinstance(e.detail, dict):  # {"message", "account": True}: the page shows the sign-in form
            return JSONResponse(status_code=e.status_code, content={"detail": e.detail["message"], **{
                k: v for k, v in e.detail.items() if k != "message"}}, headers=e.headers)
        return JSONResponse(status_code=e.status_code, content={"detail": e.detail}, headers=e.headers)

    @app.exception_handler(NotImplementedError)
    def not_supported(_: Request, e: NotImplementedError):
        return JSONResponse(status_code=501, content={"detail": f"Not supported yet: {e}"})

    def loaded(request: Request, key: str, refresh: bool = False) -> LoadedLeague:
        user = uid(request)
        try:
            return store.get(key, refresh, user_id=user)
        except KeyError:
            if user is None and not key.startswith("demo-"):
                raise HTTPException(401, {"message": "Sign in to open this league.", "account": True}) from None
            raise HTTPException(404, f"No league {key!r} in your account.") from None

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

    # --- Accounts ---

    @app.get("/api/account")
    def account(request: Request):
        u = user_of(request)
        return {"user": {"email": u.email} if u else None, "signups": signups_open(accounts)}

    def sign_in_response(request: Request, user: User, **extra) -> JSONResponse:
        response = JSONResponse({"user": {"email": user.email}, **extra})
        set_session(response, request, user)
        return response

    def client_key(request: Request) -> str:
        return "ip:" + (request.client.host if request.client else "?")

    @app.post("/api/account/signup")
    def signup(request: Request, body: AccountRequest):
        if not signups_open(accounts):
            raise HTTPException(403, "New accounts are closed on this copy of fantasygm.")
        if accounts.throttle.blocked(client_key(request) + ":signup"):
            raise HTTPException(429, "Too many new accounts from here. Try again in a few minutes.")
        try:
            user = accounts.create_user(body.email, body.password)
        except AccountError as e:
            raise HTTPException(400, str(e)) from None
        accounts.throttle.fail(client_key(request) + ":signup")  # counts accounts made, not failures
        return sign_in_response(request, user, moved=store.move_in_legacy(user.id))

    @app.post("/api/account/login")
    def login(request: Request, body: AccountRequest):
        keys = ("email:" + body.email.strip().lower(), client_key(request))
        if accounts.throttle.blocked(*keys):
            raise HTTPException(429, "Too many tries. Wait 15 minutes, then sign in again.")
        user = accounts.authenticate(body.email, body.password)
        if user is None:
            accounts.throttle.fail(*keys)
            raise HTTPException(400, "That email and password don't match an account.")
        accounts.throttle.clear(keys[0])
        return sign_in_response(request, user)

    @app.post("/api/account/logout")
    def logout(request: Request):
        accounts.end_session(request.cookies.get(SESSION_COOKIE))
        response = JSONResponse({"ok": True})
        response.delete_cookie(SESSION_COOKIE, path="/")
        return response

    def recheck(request: Request, user: User, password: str) -> None:
        """Changing the password or deleting the account asks for the password again."""
        key = "email:" + user.email
        if accounts.throttle.blocked(key) or accounts.authenticate(user.email, password) is None:
            accounts.throttle.fail(key)
            raise HTTPException(400, "That password isn't right.")

    @app.post("/api/account/password")
    def change_password(request: Request, body: PasswordRequest):
        user = need_user(request)
        recheck(request, user, body.password)
        try:
            accounts.change_password(user.id, body.new_password or "")
        except AccountError as e:
            raise HTTPException(400, str(e)) from None
        accounts.end_other_sessions(user.id, request.cookies.get(SESSION_COOKIE))
        return {"ok": True}

    @app.post("/api/account/delete")
    def delete_account(request: Request, body: PasswordRequest):
        """The account, its saved leagues and their logins, gone for good."""
        user = need_user(request)
        recheck(request, user, body.password)
        accounts.delete_user(user.id)
        store.forget_user(user.id)
        response = JSONResponse({"ok": True})
        response.delete_cookie(SESSION_COOKIE, path="/")
        return response

    # --- Leagues ---

    @app.get("/api/sources")
    def sources(request: Request):
        user = uid(request)
        return [
            {"key": s.key, "label": s.label, "sport": s.sport.value, "platform": s.platform.value,
             "demo": s.demo, "loaded": (s.owner, s.key) in store.leagues, "removable": s.connection is not None}
            for s in store.visible(user)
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
    def connect(request: Request, body: ConnectRequest):
        user = need_user(request)
        try:
            c = connections.validate(connections.Connection(
                Platform(body.platform), Sport(body.sport), body.league_id, body.label, body.espn_s2, body.swid,
                body.sleeper_username,
            ))
        except ValueError as e:
            raise HTTPException(400, str(e)) from None
        if c.platform is Platform.YAHOO and not (store.settings.yahoo_consumer_key and store.settings.yahoo_consumer_secret):
            raise ConfigError("Yahoo needs the app's YAHOO_CONSUMER_KEY and YAHOO_CONSUMER_SECRET in .env first.")
        source = store.connect(user.id, c)
        return {"key": source.key, "label": source.label}

    @app.delete("/api/sources/{key}")
    def disconnect(request: Request, key: str):
        user = need_user(request)
        try:
            store.disconnect(user.id, key)
        except KeyError:
            raise HTTPException(404, "Only leagues connected in the app can be removed here.") from None
        return {"ok": True}

    @app.get("/api/sleeper/leagues")
    def sleeper_leagues(request: Request, username: str = Query(min_length=1, max_length=100)):
        need_user(request)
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
        need_user(request)
        try:
            return connections.espn_browser_cookies()
        except ValueError as e:
            raise HTTPException(404, str(e)) from None

    @app.get("/api/leagues/{key}")
    def league(request: Request, key: str, refresh: bool = False):
        ll = loaded(request, key, refresh)
        return serialize.league_summary(key, ll.league, ll.source.demo, ll.loaded_at, ll.updates)

    @app.get("/api/leagues/{key}/outlook")
    def outlook(request: Request, key: str, sims: int = Query(2000, ge=100, le=20000)):
        ll = loaded(request, key)
        out, _ = ll.baseline(sims)
        demo = ll.source is not None and ll.source.demo
        past = [] if demo else history.record(key, ll.league.current_week, out)
        return {**serialize.season_outlook(out), "history": past}

    @app.get("/api/leagues/{key}/players/{player_id}")
    def player_detail(request: Request, key: str, player_id: str):
        """One player, for the player panel: who has him and where his value ranks at his position."""
        ll = loaded(request, key)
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
    def team(request: Request, key: str, team_id: str):
        ll = loaded(request, key)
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
    def free_agents(request: Request, key: str, limit: int = Query(50, ge=1, le=200)):
        ll = loaded(request, key)
        with ll.lock:
            league, sport = ll.league, ll.sport
            players = sorted(
                (serialize.player(p, sport, league) for p in league.free_agents),
                key=lambda p: p["value"], reverse=True,
            )
            return players[:limit]

    # --- Trades ---

    @app.post("/api/leagues/{key}/evaluate")
    def evaluate(request: Request, key: str, body: EvaluateRequest):
        ll = loaded(request, key)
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
    def counter(request: Request, key: str, body: EvaluateRequest):
        """Small changes to a trade that the other team would accept and that still help me."""
        ll = loaded(request, key)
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

        return {"job_id": store.start_job(work, owner=uid(request)).id}

    @app.post("/api/leagues/{key}/search")
    def search(request: Request, key: str, body: SearchRequest):
        ll = loaded(request, key)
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

        return {"job_id": store.start_job(work, owner=uid(request)).id}

    # --- This week ---

    @app.get("/api/leagues/{key}/matchup")
    def matchup(request: Request, key: str, team: str):
        ll = loaded(request, key)
        check_team(ll, team)
        with ll.lock:
            league, sport = ll.league, ll.sport
            m = matchup_outlook(league, sport, team)
            # Each side's lineup: yours (even on a bye, so you can see your team), then theirs.
            opponent = m.opponent_id if m else None
            sides = [serialize.week_side(week_side(league, sport, t), sport, league)
                     for t in (team, opponent) if t is not None]
            if m is None:
                return {"matchup": None, "reason": no_matchup_reason(league, team), "sides": sides}
            return {"matchup": serialize.matchup(m, league), "reason": None, "sides": sides}

    @app.get("/api/leagues/{key}/luck")
    def luck(request: Request, key: str, team: str):
        """Each team's record against what its weekly scores deserved, and the team's last week."""
        ll = loaded(request, key)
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
    def root_for(request: Request, key: str, team: str, sims: int = Query(2000, ge=100, le=20000)):
        """This week's games, by what each is worth to the team: who to root for."""
        ll = loaded(request, key)
        check_team(ll, team)
        _, cache = ll.baseline(sims)
        with ll.lock:
            league = ll.league
            games = who_to_root_for(league, ll.sport, team, n_sims=sims, cache=cache)
            odds = week_odds(league, ll.sport)
            return {"week": league.current_week, "games": [serialize.game_stakes(g, league, odds) for g in games]}

    @app.get("/api/leagues/{key}/week-odds")
    def week_odds_all(request: Request, key: str):
        """Every team's chance to win its matchup this week, for the standings."""
        ll = loaded(request, key)
        with ll.lock:
            odds = week_odds(ll.league, ll.sport)
            return {"week": ll.league.current_week, "teams": [
                {"team_id": o.team_id, "opponent_id": o.opponent_id, "opponent_name": ll.league.team(o.opponent_id).name,
                 "win": serialize.r(o.win), "tie": serialize.r(o.tie)}
                for o in odds.values()
            ]}

    @app.get("/api/leagues/{key}/streams")
    def streams(request: Request, key: str, team: str):
        ll = loaded(request, key)
        check_team(ll, team)
        with ll.lock:
            return serialize.stream_plan(stream_plan(ll.league, ll.sport, team), ll.sport, ll.league)

    @app.get("/api/leagues/{key}/startsit")
    def startsit(request: Request, key: str, team: str):
        ll = loaded(request, key)
        check_team(ll, team)
        with ll.lock:
            return serialize.start_sit(start_sit(ll.league, ll.sport, team), ll.sport, ll.league)

    # --- Free-agent moves ---

    @app.post("/api/leagues/{key}/add-drop")
    def add_drop(request: Request, key: str, body: AddDropRequest):
        ll = loaded(request, key)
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
    def pickups(request: Request, key: str, body: PickupsRequest):
        ll = loaded(request, key)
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

        return {"job_id": store.start_job(work, owner=uid(request)).id}

    @app.post("/api/leagues/{key}/category-plan")
    def plan(request: Request, key: str, body: PlanRequest):
        ll = loaded(request, key)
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

        return {"job_id": store.start_job(work, owner=uid(request)).id}

    # --- Ask your GM ---

    assistant = Assistant(with_card)

    def chat_per_day() -> int:
        return daily_limit("FANTASYGM_CHAT_PER_DAY", CHAT_PER_DAY)

    @app.get("/api/assistant")
    def assistant_status(request: Request):
        """The chat's setup, the questions the free tier has left (shared by everyone), and the
        account's own questions left today (None when signed out: asking needs an account)."""
        user, limit = user_of(request), chat_per_day()
        mine = max(limit - accounts.used(user.id, "chat"), 0) if user else None
        return {**assistant_status_info(), "free_left": assistant.free_left(), "per_day": limit, "left_today": mine}

    @app.post("/api/leagues/{key}/ask")
    def ask(request: Request, key: str, body: AskRequest):
        """Answer a question about the league, in the background: the model may run several simulations.
        Each account gets FANTASYGM_CHAT_PER_DAY questions a day, so nobody can use up the free tier
        (or the paid fallback) for everyone else."""
        user = need_user(request)
        ll = loaded(request, key)
        check_team(ll, body.me)
        limit = chat_per_day()
        if not accounts.take(user.id, "chat", limit):
            raise HTTPException(429, f"You've asked your {limit} questions for today. You get {limit} more tomorrow."
                                if limit else "The chat is turned off here.")

        def work(job: Job) -> dict:
            try:
                # Conversations are kept per account: another account's conversation id starts a new one.
                out = assistant.ask(ll, f"{ll.source.owner}:{user.id}:{key}", body.me, body.question,
                                    body.conversation_id, job)
            except AssistantError as e:
                accounts.give_back(user.id, "chat")  # not answered: it doesn't count
                out = {"conversation_id": body.conversation_id, "text": None, "cards": [], "error": str(e)}
            except Exception:
                accounts.give_back(user.id, "chat")
                raise
            return {**out, "left_today": max(limit - accounts.used(user.id, "chat"), 0)}

        return {"job_id": store.start_job(work, chat=True, owner=user.id).id}

    # --- Your GM: the weekly game plan and alerts ---

    def gm_writer(system: str, prompt: str) -> tuple[str, str]:
        if os.getenv("FANTASYGM_GM_AI", "on").strip().lower() in ("off", "0", "false", "no"):
            raise AssistantError("The GM's note is set to the template.")
        return assistant.write(system, prompt)

    gm = GM(store, gm_writer)
    app.state.gm = gm
    if watch:
        gm.start_watching()

    def plans_left(user: User | None) -> int | None:
        return None if user is None else max(daily_limit("FANTASYGM_PLANS_PER_DAY", PLANS_PER_DAY)
                                              - accounts.used(user.id, "plan"), 0)

    def gm_state(request: Request, ll: LoadedLeague, team: str) -> dict:
        job = gm.making(ll, team)
        plan = gm.plan(ll, team)
        failed = gm.failed.get((ll.source.owner, ll.source.key, team, ll.league.current_week))
        return {
            "week": ll.league.current_week, "plan": plan,
            "making": None if job is None else {"stage": job.stage},
            "failed": failed if plan is None and job is None else None,
            "history": gm.history(ll, team), "alerts": gm.alerts(ll, team), "plans_left": plans_left(user_of(request)),
        }

    @app.get("/api/leagues/{key}/gm")
    def gm_get(request: Request, key: str, team: str):
        """This week's plan for the team (started if there isn't one), earlier weeks' and its alerts.
        While a plan is being made, `making` says what it's on: ask again in a few seconds."""
        ll = loaded(request, key)
        check_team(ll, team)
        gm.viewed(ll, team)
        gm.start(ll, team)
        return gm_state(request, ll, team)

    @app.post("/api/leagues/{key}/gm/plan")
    def gm_again(request: Request, key: str, body: TeamRequest):
        """Make this week's plan over, with what's changed since (a few times a day per account)."""
        user = need_user(request)
        ll = loaded(request, key)
        check_team(ll, body.me)
        if gm.making(ll, body.me) is None:
            limit = daily_limit("FANTASYGM_PLANS_PER_DAY", PLANS_PER_DAY)
            if not accounts.take(user.id, "plan", limit):
                raise HTTPException(429, f"You've updated your plan {limit} {'time' if limit == 1 else 'times'} today. You can again tomorrow, "
                                         "or on its own when the week changes.")
            gm.start(ll, body.me, again=True, refund=lambda: accounts.give_back(user.id, "plan"))
        return gm_state(request, ll, body.me)

    @app.post("/api/leagues/{key}/gm/seen")
    def gm_seen(request: Request, key: str, body: TeamRequest):
        ll = loaded(request, key)
        check_team(ll, body.me)
        gm.seen(ll, body.me)
        return {"ok": True}

    # --- Game day: live scores, the chance to win as games are played, lineup fixes ---

    live_desk = LiveDesk(store, team_for=gm.team_for)
    app.state.live = live_desk
    if watch:
        live_desk.start_watching()

    @app.get("/api/leagues/{key}/live")
    def live(request: Request, key: str, team: str):
        """The team's game right now: both lineups as set with points so far, the chance to win and how
        it moved, who decides it, and lineup changes still possible. `refresh_seconds`: when to ask again."""
        ll = loaded(request, key)
        check_team(ll, team)
        gm.viewed(ll, team)
        return live_desk.state(ll, team)

    @app.get("/api/jobs/{job_id}")
    def job(request: Request, job_id: str):
        j = store.jobs.get(job_id)
        if j is None or j.owner != uid(request):
            raise HTTPException(404, "No such job (it may have expired).")
        return {"id": j.id, "status": j.status, "stage": j.stage, "progress": j.progress, "total": j.total,
                "result": j.result, "error": j.error}

    # --- Yahoo login ---

    def yahoo(user: User):
        """The app's Yahoo login for this account: its tokens are sealed in the account."""
        s = store.settings
        if not (s.yahoo_consumer_key and s.yahoo_consumer_secret):
            return None
        from fantasygm.adapters.yahoo import YahooAdapter
        return YahooAdapter(s.yahoo_consumer_key, s.yahoo_consumer_secret, interactive=False,
                            token_store=accounts.yahoo_tokens(user.id))

    @app.get("/api/auth/yahoo")
    def yahoo_status(request: Request):
        y = yahoo(need_user(request))
        if y is None:
            return {"configured": False, "authorized": False, "url": None}
        return {"configured": True, "authorized": y.is_authorized(), "url": y.authorize_url()}

    @app.post("/api/auth/yahoo")
    def yahoo_login(request: Request, body: LoginRequest):
        y = yahoo(need_user(request))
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
