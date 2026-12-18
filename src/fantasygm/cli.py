"""Command-line interface.

  fantasygm outlook                        playoff and title odds for every team
  fantasygm roster [TEAM]                  a roster ranked by player value
  fantasygm evaluate --give A --get B,C    simulate one trade
  fantasygm suggest                        search the league for trades
  fantasygm streams                        this week's pickups: what, for whom and when
  fantasygm startsit                       this week's lineup with the best chance to win
  fantasygm plan                           the categories that decide your season, and moves that fit
  fantasygm serve                          the web app, at http://127.0.0.1:8000
  fantasygm secret-key                     a new key for sealing saved league logins (FANTASYGM_SECRET_KEY)

Common options: --sport basketball|football, --platform yahoo|espn|sleeper|fake,
--league ID, --me TEAM, --sims N. League ids default to the ones in .env.
"""

from __future__ import annotations

import argparse
import logging
import sys

from fantasygm.config import ConfigError
from fantasygm.engine import TradeImpact, evaluate_trade, find_trades, simulate_season
from fantasygm.ids.crosswalk import normalize_name
from fantasygm.models import League, Platform, Player, ScoringType, Sport, Team, Trade
from fantasygm.sports import SportModule


def load_league(args: argparse.Namespace) -> tuple[League, SportModule]:
    sport = Sport(args.sport)
    if args.platform == "fake":
        from fantasygm.fake import fake_basketball_league, fake_football_league
        from fantasygm.sports import BasketballModule, FootballModule
        if sport is Sport.BASKETBALL:
            league, proj = fake_basketball_league(seed=7)
            return league, BasketballModule(proj)
        league, proj = fake_football_league(seed=7)
        return league, FootballModule(proj)

    from fantasygm.loader import load
    platform = Platform(args.platform) if args.platform else None
    return load(sport, platform, args.league, args.season, refresh=args.refresh)


# --- Lookups ---

def find_team(league: League, query: str | None) -> Team:
    if query is None:
        if league.my_team_id is None:
            raise SystemExit("Couldn't tell which team is yours: pass --me TEAM.")
        return league.team(league.my_team_id)
    q = query.lower()
    matches = [t for t in league.teams if t.id == query or t.name.lower() == q] or [
        t for t in league.teams if q in t.name.lower()
    ]
    if len(matches) != 1:
        names = ", ".join(t.name for t in (matches or league.teams))
        raise SystemExit(f"{'Ambiguous' if matches else 'No'} team matching {query!r}. Teams: {names}")
    return matches[0]


def find_player(query: str, teams: list[Team]) -> tuple[Player, Team]:
    q, raw = normalize_name(query), query.strip().lower()
    roster = [(p, t) for t in teams for p in t.roster]
    matches = (
        [(p, t) for p, t in roster if p.name.lower() == raw]
        or [(p, t) for p, t in roster if normalize_name(p.name) == q]
        or [(p, t) for p, t in roster if q in normalize_name(p.name)]
    )
    if len(matches) != 1:
        found = ", ".join(f"{p.name} ({t.name})" for p, t in matches) or "none"
        raise SystemExit(f"{'Ambiguous' if matches else 'No'} player matching {query!r} (found: {found})")
    return matches[0]


# --- Output ---

def pct(x: float) -> str:
    return f"{x:6.1%}"


def change(x: float) -> str:
    return f"{x * 100:+.1f} pts"


def print_impact(league: League, impact: TradeImpact, wins_label: str) -> None:
    b, a = impact.before, impact.after
    team = league.team(impact.team_id)
    print(f"  {team.name}")
    print(f"    title odds    {pct(b.title_odds)} -> {pct(a.title_odds)}  ({change(impact.title_odds_change)})")
    print(f"    playoff odds  {pct(b.playoff_odds)} -> {pct(a.playoff_odds)}  ({change(impact.playoff_odds_change)})")
    print(f"    {wins_label:<13} {b.expected_wins:6.1f} -> {a.expected_wins:6.1f}")
    if impact.adjustment:
        for p in impact.adjustment.added:
            print(f"    picks up free agent {p.name}")
        for p in impact.adjustment.dropped:
            print(f"    drops {p.name}")
    for line in impact.explanation:
        print(f"    - {line}")


def wins_label(league: League) -> str:
    return "category wins" if league.sport is Sport.BASKETBALL else "wins"


def describe_trade(league: League, trade: Trade, me: str) -> str:
    names = {p.id: p.name for p in league.all_players}
    give = [names[m.player_id] for m in trade.moves if m.from_team == me]
    get = [names[m.player_id] for m in trade.moves if m.to_team == me]
    partner = next(t for t in trade.team_ids if t != me)
    return f"You give {', '.join(give)}  |  You get {', '.join(get)}  (from {league.team(partner).name})"


# --- Commands ---

def cmd_outlook(args, league: League, sport: SportModule) -> None:
    out = simulate_season(league, sport, args.sims, args.seed)
    print(f"{league.name}: {league.sport.value}, week {league.current_week}, {args.sims} simulations\n")
    print(f"  {'team':<28} {'record':>11} {wins_label(league) + ' (final)':>22} {'playoffs':>9} {'title':>7}")
    for o in sorted(out.teams.values(), key=lambda o: (o.title_odds, o.playoff_odds), reverse=True):
        rec = league.records.get(o.team_id)
        record = f"{rec.wins:.0f}-{rec.losses:.0f}-{rec.ties:.0f}" if rec else "-"
        mark = "*" if o.team_id == league.my_team_id else " "
        print(f"{mark} {league.team(o.team_id).name[:28]:<28} {record:>11} {o.expected_wins:22.1f}"
              f" {pct(o.playoff_odds):>9} {pct(o.title_odds):>7}")


def cmd_roster(args, league: League, sport: SportModule) -> None:
    team = find_team(league, args.team or args.me)
    print(f"{team.name}, ranked by player value\n")
    for p in sorted(team.roster, key=lambda p: sport.player_value(p, league), reverse=True):
        status = f"  [{p.injury_status}]" if p.injury_status else ""
        print(f"  {sport.player_value(p, league):7.2f}  {p.name:<26} {'/'.join(p.positions):<10} {p.pro_team or ''}{status}")


def cmd_streams(args, league: League, sport: SportModule) -> None:
    """This week's pickups: the plan within the league's limits, then the other options."""
    from fantasygm.engine import matchup_outlook, stream_plan

    me = find_team(league, args.me)
    m = matchup_outlook(league, sport, me.id, n_sims=args.sims, seed=args.seed)
    if m is not None and m.stats and m.stats[0].leverage is not None:
        print("Categories in play this week: your chance to win each, and what a small push in it alone\n"
              "(about one good game) is worth in chance to win"
              + (" the week:" if league.scoring.scoring_type is not ScoringType.H2H_CATEGORIES else " it:"))
        for s in sorted(m.stats, key=lambda s: -(s.leverage or 0)):
            print(f"  {s.stat:<6} {s.win:4.0%}  {s.leverage * 100:+4.0f} pts{'  (punted)' if s.punted else ''}")
        print()
    plan = stream_plan(league, sport, me.id, n_sims=args.sims, seed=args.seed)
    print(f"Pickups: {plan.rules}" + (f" ({plan.adds_left} left)" if plan.adds_left is not None else ""))
    print("Streaming spots: " + (", ".join(p.name for p in plan.replaceable) or "none"))
    if plan.note and not plan.options:
        print(plan.note)
        return
    print("\nThe plan:")
    for i, o in enumerate(plan.plan, 1):
        print(f"  {i}. {o.reasons[0]}")
    print("\nBest pickups:")
    for o in plan.options:
        print(f"  {o.add.name} for {o.drop.name}")
        for line in o.reasons[1:]:
            print(f"      {line}")


def cmd_startsit(args, league: League, sport: SportModule) -> None:
    """The lineup with the best chance to win this week, and where it differs from the usual one."""
    from fantasygm.engine import start_sit

    me = find_team(league, args.me)
    s = start_sit(league, sport, me.id, seed=args.seed)
    if s.note and not (s.lineup or s.days):
        print(s.note)
        return
    pct = s.objective == "chance to win"
    fmt = (lambda v: f"{v:.1%}") if pct else (lambda v: f"{v:.2f}")
    print(f"Week {s.week}: {s.objective} {fmt(s.best)} with this lineup, {fmt(s.by_points)} with the usual one"
          + (" (highest projections)" if s.lineup else " (by season value)"))
    if s.note:
        print(s.note)
    if s.locked:
        print("Already played: " + ", ".join(p.name for p in s.locked))
    for x in s.lineup:
        print(f"  {x.slot:<9} {x.player.name:<26} {x.projection:5.1f}{'  [' + x.player.injury_status + ']' if x.player.injury_status else ''}")
    for d, starters, sitting in s.days:
        if sitting:
            print(f"  {d:%a %b %d}: sit {', '.join(x.player.name for x in sitting)}")
    print("\nChanges from the usual lineup:" if s.changes else "\nSame as the usual lineup.")
    for c in s.changes:
        print(f"  {c.reason}" if c.reason else f"  Start {c.start.name} over {c.sit.name}")
    if s.close_calls:
        print("\nClose calls:")
        for c in s.close_calls[:5]:
            when = f"{c.day:%a}: " if c.day else ""
            print(f"  {when}{c.start.name} instead of {c.sit.name}: "
                  + (f"{c.change * 100:+.1f} pts" if pct else f"{c.change:+.2f} categories"))


ROLE_LABELS = {"push": "push", "hold": "", "spare": "spare: won anyway", "punt": "punt: lost anyway",
               "low": "worth little"}


def push_label(stat: str, amount: float, sport: SportModule, league: League) -> str:
    """One push in a category's own units: '+4.8 STL', '+1.6% FG%', '-6.8 TO'."""
    cat = next(c for c in sport.categories(league) if c.stat == stat)
    sign = "+" if cat.higher_is_better else "-"
    if cat.is_ratio:
        return f"{sign}{amount * 100:.1f}% {stat}" if cat.makes != "AST" else f"{sign}{amount:.2f} {stat}"
    return f"{sign}{amount:.1f} {stat}"


def cmd_plan(args, league: League, sport: SportModule) -> None:
    """The rest-of-season category plan: which categories decide the season, and moves that fit."""
    from fantasygm.engine import category_plan

    me = find_team(league, args.me)

    def progress(i: int, n: int) -> None:
        print(f"\rSimulating moves: {i}/{n}", end="", file=sys.stderr, flush=True)

    try:
        plan = category_plan(league, sport, me.id, n_sims=args.sims, seed=args.seed, progress=progress)
    except NotImplementedError as e:
        raise SystemExit(str(e)) from None
    print(file=sys.stderr)
    print(f"{me.name}: playoffs {pct(plan.playoff_odds)}, title {pct(plan.title_odds)}")
    if plan.note:
        print(plan.note)
        return
    each = league.scoring.scoring_type is ScoringType.H2H_CATEGORIES
    print("\nWhat a push in each category, every week left, is worth (most first). Win rates: in a typical week"
          "\nagainst the league, and against the teams you'd likely meet in the playoffs.\n")
    print(f"  {'push a week':<14} {'league':>6} {'playoffs':>8}  {'reg. season':>13} {'beat opp.':>9} {'title':>7}")
    for n in plan.needs:
        po = f"{n.playoff_win_rate:.0%}" if n.playoff_win_rate is not None else "-"
        reg = f"{n.regular_wins:+.1f} {'cats' if each else 'wins'}"
        print(f"  {push_label(n.stat, n.nudge, sport, league):<14} {n.win_rate:>6.0%} {po:>8}  {reg:>13}"
              f" {n.playoff_win_change * 100:>+7.1f}pt {change(n.title_odds_change):>7}  {ROLE_LABELS[n.role]}")
    if plan.opponents:
        print("\nLikely playoff opponents:")
        for o in plan.opponents[:5]:
            print(f"  {league.team(o.team_id).name:<28} meet {o.meet:4.0%}, you'd win {o.win:4.0%}")
    print("\nYour players by fit: worth to your team over the best free agent, a straight-line estimate in\n"
          "title-odds points (right for ordinary swaps, too high for stars; for comparing players):")
    for f in plan.keep:
        flag = "  worth more to others" if f in plan.sell else ""
        print(f"  {f.player.name:<26} {f.fit * 100:+6.1f}  ({', '.join(f.helps)}){flag}")
    if plan.targets:
        print("\nOn other teams, fitting you better than their value suggests:")
        for f in plan.targets[:6]:
            print(f"  {f.player.name:<26} {league.team(f.team_id).name[:24]:<24} {f.fit * 100:+6.1f}"
                  f" ({', '.join(f.helps)}), {f.surplus * 100:+.1f} more than his value suggests")
    if plan.pickups:
        print("\nPickups (simulated):")
        for s in plan.pickups:
            print(f"  Add {s.add.name}, drop {s.drop.name}: title {change(s.impact.title_odds_change)},"
                  f" playoffs {change(s.impact.playoff_odds_change)}")
    if plan.trades:
        print("\nTrades toward your categories (simulated; the other team gains expected wins):")
        for s in plan.trades:
            print(f"  {describe_trade(league, s.trade, me.id)}")
            print(f"      title {change(s.mine.title_odds_change)}, playoffs {change(s.mine.playoff_odds_change)}")


def cmd_evaluate(args, league: League, sport: SportModule) -> None:
    me = find_team(league, args.me)
    others = [t for t in league.teams if t.id != me.id]
    give = [find_player(n, [me])[0] for n in args.give.split(",") if n.strip()]
    got = [find_player(n, others) for n in args.get.split(",") if n.strip()]
    partners = {t.id for _, t in got}
    if len(partners) != 1:
        raise SystemExit("All players you get must come from the same team.")
    partner = partners.pop()
    trade = Trade.two_team(me.id, [p.id for p in give], partner, [p.id for p, _ in got])

    print(describe_trade(league, trade, me.id))
    print(f"Simulating the rest of the season {args.sims} times with and without the trade...\n")
    impacts = evaluate_trade(league, sport, trade, args.sims, args.seed)
    for tid in (me.id, partner):
        print_impact(league, impacts[tid], wins_label(league))
        print()


def cmd_suggest(args, league: League, sport: SportModule) -> None:
    me = find_team(league, args.me)
    partner_ids = [find_team(league, args.partner).id] if args.partner else None

    def progress(i: int, n: int) -> None:
        print(f"\rSimulating candidate trades: {i}/{n}", end="", file=sys.stderr, flush=True)

    print(f"Searching for trades for {me.name}...", file=sys.stderr)
    suggestions = find_trades(
        league, sport, me.id, max_players_per_side=args.max_players, partner_ids=partner_ids,
        top_k=args.top, n_sims=args.sims, seed=args.seed, progress=progress,
        protect_partner_title=args.protect_partner_title,
    )
    print(file=sys.stderr)
    if not suggestions:
        print("No trades found that help you without hurting the other team's projections. "
              "Try --max-players 3 or more --sims.")
        return
    for i, s in enumerate(suggestions, 1):
        print(f"\n{i}. {describe_trade(league, s.trade, me.id)}")
        print_impact(league, s.mine, wins_label(league))
        p = s.partner
        print(f"  {league.team(p.team_id).name}: {wins_label(league)} {p.expected_wins_change:+.1f}, "
              f"title odds {change(p.title_odds_change)}")


def cmd_serve(args) -> None:
    try:
        import uvicorn
    except ImportError:
        raise SystemExit("The web app needs: pip install -e '.[web]'") from None
    print(f"fantasygm running at http://{args.host}:{args.port}  (Ctrl+C to stop)")
    uvicorn.run("fantasygm.web.app:create_app", factory=True, host=args.host, port=args.port, reload=args.reload)


def cmd_backtest_nfl(args) -> None:
    """Score the NFL projection model against the simple average on past weeks."""
    try:
        from fantasygm.data.nfl import AVAILABILITY_SEASONS, load_nflverse, load_reports
        from fantasygm.data.nflmodel import NflModel, backtest
    except ImportError:
        raise SystemExit("The NFL model needs: pip install -e '.[nfl]'") from None
    seasons = sorted(args.seasons)
    realistic = not args.known_actives
    print(f"Loading nflverse {seasons[0] - 1}-{seasons[-1]}...")
    data = load_nflverse([seasons[0] - 1, *seasons])
    injuries, snaps = data["injuries"], data["snaps"]
    if realistic:  # each injury designation's chance of playing is fit on earlier seasons
        older = range(seasons[0] - AVAILABILITY_SEASONS, seasons[0] - 1)
        print(f"Loading injury reports {older.start}-{older.stop - 1}...")
        reports = load_reports(older)
        injuries = {**reports["injuries"], **injuries}
        snaps = reports["snaps"] + snaps
    # League-wide coefficients (game script) from the season before the first one tested.
    model = NflModel(data["player_games"], data["team_games"], data["games"], {"rec": args.ppr},
                     data["snaps"], fit_seasons=[seasons[0] - 1])
    weeks = [(s, w) for s in seasons for w in range(args.first_week, 19)]
    print(f"Projecting weeks {args.first_week}+ of {', '.join(map(str, seasons))} with only earlier data "
          f"({args.ppr:g} PPR, {'injury reports only' if realistic else 'told who played'})...")
    if args.fit_residuals:  # the simulation's distribution of misses (fantasygm/sports/nfl_residuals.json)
        import json

        from fantasygm.sports.nflsim import RESIDUALS_FILE, fit_residuals
        result = backtest(model, weeks, min_points=0.0, realistic=True, injuries=injuries, snaps=snaps)
        table = fit_residuals((r[4], r[5], r[6]) for r in result.records if r[1] <= 17)
        RESIDUALS_FILE.write_text(json.dumps(table, indent=1))
        print(f"Wrote {RESIDUALS_FILE} from {len(result.records)} projections")
        return
    result = backtest(model, weeks, realistic=realistic, injuries=injuries, snaps=snaps)
    print(result.summary())
    if realistic:
        from fantasygm.data.nflcalib import calibrate, new_correlated, old_method
        opponents = {}
        for g in data["games"]:
            opponents[(g["season"], g["week"], g["home_team"])] = g["away_team"]
            opponents[(g["season"], g["week"], g["away_team"])] = g["home_team"]
        print("Weekly matchups, random lineups of projected starters, decided by what they scored:")
        print(calibrate(result.records, opponents, {"old simulation": old_method, "current simulation": new_correlated},
                        matchups_per_week=args.matchups))


def cmd_backtest_nba(args) -> None:
    """Score the NBA model on past seasons: its game projections against the old blend and against
    usual minutes and rates alone, then the simulation's weekly win probabilities (calibration)."""
    from fantasygm.data.nbacalib import all_games_sampler, calibrate, new_sampler, old_sampler, scheduled_weeks
    from fantasygm.data.nbacontext import Replay, evaluate, fit_context
    from fantasygm.data.nbaextra import load_odds, load_rotations
    from fantasygm.data.nbalogs import load_game_logs, load_positions
    from fantasygm.loader import current_season

    seasons = sorted(args.seasons)
    first = seasons[0] - 3  # context is fit on the two seasons before each test season, which need one more
    years = list(range(first, seasons[-1] + 1))
    print(f"Loading NBA game logs {first}-{seasons[-1]}...")
    rows = load_game_logs(years, current=current_season(Sport.BASKETBALL))
    replay = Replay(rows, load_positions(years), load_odds(years), rotations=load_rotations(years))
    print("Replaying every game with only what was known before it...")
    games = replay.run(range(first + 1, seasons[-1] + 1))
    for season in seasons:
        ctx = fit_context([g for g in games if g.season in (season - 2, season - 1)])
        print(f"\n{season}-{(season + 1) % 100:02d} (context fit on the two seasons before), from November 1:")
        print(evaluate([g for g in games if g.season == season],
                       {"blend": "blend", "usual min x rates": "core", "in context": ctx}).table())
        print("Weekly win chances, synthetic 10-player teams, from each week's start (missed games count zero):")
        print(calibrate(scheduled_weeks(games, ctx, season), {
            "old simulation": (1, old_sampler), "new, plays every game": (0, all_games_sampler),
            "new, with play chances": (0, new_sampler)}, matchups_per_week=args.matchups).summary())


def cmd_backtest_streams(args) -> None:
    """Replay past weeks: does following the streaming plan win more than standing pat?"""
    import sys as _sys

    from fantasygm.data import streamcalib

    def progress(i: int, n: int) -> None:
        print(f"\r  week {i} of {n}", end="", file=_sys.stderr, flush=True)

    if args.sport == "basketball":
        from fantasygm.data.nbacontext import Replay, fit_context
        from fantasygm.data.nbaextra import load_odds, load_rotations
        from fantasygm.data.nbalogs import load_game_logs, load_positions
        from fantasygm.loader import current_season

        seasons = sorted(args.seasons)
        years = list(range(seasons[0] - 3, seasons[-1] + 1))
        print(f"Loading NBA game logs {years[0]}-{years[-1]} and replaying them...")
        rows = load_game_logs(years, current=current_season(Sport.BASKETBALL))
        games = Replay(rows, load_positions(years), load_odds(years), rotations=load_rotations(years)).run(
            range(years[0] + 1, seasons[-1] + 1))
        for season in seasons:
            ctx = fit_context([g for g in games if g.season in (season - 2, season - 1)])
            weeks = streamcalib.nba_weeks(games, ctx, season)
            print(f"\n{season}-{(season + 1) % 100:02d}, from November 1 ({len(weeks)} weeks):")
            r = streamcalib.backtest_nba(weeks, n_sims=args.sims, progress=progress)
            print("\n" + r.summary())
        return
    from fantasygm.data.nfl import AVAILABILITY_SEASONS, load_nflverse, load_reports
    from fantasygm.data.nflmodel import NflModel, backtest

    seasons = sorted(args.seasons)
    print(f"Loading nflverse {seasons[0] - 1}-{seasons[-1]} and injury reports...")
    data = load_nflverse([seasons[0] - 1, *seasons])
    reports = load_reports(range(seasons[0] - AVAILABILITY_SEASONS, seasons[0] - 1))
    model = NflModel(data["player_games"], data["team_games"], data["games"], {"rec": 0.5}, data["snaps"],
                     fit_seasons=[seasons[0] - 1])
    print("Projecting every week from the injury report...")
    result = backtest(model, [(s, w) for s in seasons for w in range(1, 18)], min_points=0.0, realistic=True,
                      injuries={**reports["injuries"], **data["injuries"]}, snaps=reports["snaps"] + data["snaps"])
    opponents = {}
    for g in data["games"]:
        opponents[(g["season"], g["week"], g["home_team"])] = g["away_team"]
        opponents[(g["season"], g["week"], g["away_team"])] = g["home_team"]
    r = streamcalib.backtest_nfl(result.records, opponents, seasons, n_sims=args.sims, progress=progress)
    print("\n" + r.summary())


def cmd_compare_projections(args) -> None:
    """Score our logged football projections against ESPN's, once the games are final."""
    from fantasygm.adapters.espn import PROJECTION_LOG_DIR
    from fantasygm.data.projlog import ProjectionLog, compare

    files = sorted(PROJECTION_LOG_DIR.glob("*.jsonl"))
    if args.league:
        files = [f for f in files if f"-{args.league}-" in f.name]
    if not files:
        raise SystemExit(f"No projection logs in {PROJECTION_LOG_DIR}/ yet. They're written each time an ESPN "
                         "football league loads with FOOTBALL_PROJECTIONS=blend or model.")
    for f in files:
        print(f"{f.stem}:")
        print(compare(ProjectionLog(f).scored()).summary("ESPN"))


def main(argv: list[str] | None = None) -> None:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--sport", choices=[s.value for s in Sport], default="basketball")
    common.add_argument("--platform", choices=["yahoo", "espn", "sleeper", "fake"], help="default: yahoo for basketball, espn for football")
    common.add_argument("--league", help="league id (default: from .env)")
    common.add_argument("--season", type=int, help="season start year (default: current)")
    common.add_argument("--me", help="your team name (default: the logged-in user's team)")
    common.add_argument("--sims", type=int, default=2000, help="simulations per scenario (default 2000)")
    common.add_argument("--seed", type=int, default=0)
    common.add_argument("--refresh", action="store_true", help="refetch league and stats instead of using the cache")
    common.add_argument("-v", "--verbose", action="store_true")

    parser = argparse.ArgumentParser(prog="fantasygm", description="Fantasy GM: trades, pickups and streaming, judged by playoff and title odds.")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("outlook", parents=[common], help="playoff and title odds for every team")
    roster = sub.add_parser("roster", parents=[common], help="a roster ranked by player value")
    roster.add_argument("team", nargs="?")
    sub.add_parser("streams", parents=[common], help="this week's pickups: what, for whom and when")
    sub.add_parser("startsit", parents=[common], help="this week's lineup with the best chance to win")
    sub.add_parser("plan", parents=[common], help="the categories that decide your season, and moves that fit")
    ev = sub.add_parser("evaluate", parents=[common], help="simulate one trade")
    ev.add_argument("--give", required=True, help="comma-separated players you send")
    ev.add_argument("--get", required=True, help="comma-separated players you receive")
    sg = sub.add_parser("suggest", parents=[common], help="search the league for trades")
    sg.add_argument("--max-players", type=int, default=2, help="most players per side (default 2)")
    sg.add_argument("--protect-partner-title", action="store_true",
                    help="only deals that don't lower the other team's title odds")
    sg.add_argument("--partner", help="only trade with this team")
    sg.add_argument("--top", type=int, default=5)
    sv = sub.add_parser("serve", help="run the web app")
    sv.add_argument("--host", default="127.0.0.1")
    sv.add_argument("--port", type=int, default=8000)
    sv.add_argument("--reload", action="store_true", help="restart on code changes (development)")
    sub.add_parser("secret-key", help="print a new key for FANTASYGM_SECRET_KEY (seals saved league logins)")

    bt = sub.add_parser("backtest-nfl", help="measure the NFL projection model on past weeks")
    bt.add_argument("--seasons", type=int, nargs="+", default=[2025], help="seasons to test (default 2025)")
    bt.add_argument("--ppr", type=float, default=0.5, help="points per reception (default 0.5)")
    bt.add_argument("--first-week", type=int, default=4, help="first week projected (default 4)")
    bt.add_argument("--known-actives", action="store_true",
                    help="tell both methods who played, instead of only that week's injury report")
    bt.add_argument("--matchups", type=int, default=300, help="synthetic matchups per week for calibration")
    bt.add_argument("--fit-residuals", action="store_true",
                    help="refit the simulation's distribution of misses from these seasons (use earlier ones)")

    bn = sub.add_parser("backtest-nba", help="measure the NBA projection model on past games")
    bn.add_argument("--seasons", type=int, nargs="+", default=[2025], help="season start years (default 2025)")
    bn.add_argument("--matchups", type=int, default=50, help="synthetic matchups per week for calibration")

    bs = sub.add_parser("backtest-streams", help="replay past weeks: does the streaming plan beat standing pat?")
    bs.add_argument("--sport", choices=["basketball", "football"], default="basketball")
    bs.add_argument("--seasons", type=int, nargs="+", default=[2025], help="season start years (default 2025)")
    bs.add_argument("--sims", type=int, default=1000, help="simulations per option (default 1000)")

    cp = sub.add_parser("compare-projections", help="score our football projections against ESPN's so far")
    cp.add_argument("--league", help="only this league id")

    args = parser.parse_args(argv)
    if args.command == "secret-key":
        from fantasygm.web.vault import new_key
        print(new_key())
        return None
    if args.command == "compare-projections":
        return cmd_compare_projections(args)
    if args.command == "backtest-nba":
        return cmd_backtest_nba(args)
    if args.command == "backtest-streams":
        return cmd_backtest_streams(args)
    if args.command == "backtest-nfl":
        return cmd_backtest_nfl(args)
    if args.command == "serve":
        logging.basicConfig(level=logging.INFO, format="%(message)s")
        return cmd_serve(args)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING, format="%(message)s")
    if args.command == "suggest" and args.sims == 2000:
        args.sims = 1000  # many trades to simulate; 1000 each keeps the search quick
    try:
        league, sport = load_league(args)
    except ConfigError as e:
        raise SystemExit(str(e)) from None
    {"outlook": cmd_outlook, "roster": cmd_roster, "evaluate": cmd_evaluate, "suggest": cmd_suggest,
     "streams": cmd_streams, "startsit": cmd_startsit, "plan": cmd_plan}[args.command](
        args, league, sport
    )


if __name__ == "__main__":
    main()
