"""Engine objects -> JSON-ready dicts for the API."""

from __future__ import annotations

from datetime import datetime, timezone

from fantasygm.engine import (
    CategoryPlan, Fit, GameStakes, MatchupOutlook, PickupSuggestion, SeasonOutlook, StartSit, StreamOption, StreamPlan, Swap, TeamOutlook,
    TradeImpact,
)
from fantasygm.engine.faab import FaabBid, faab_bids
from fantasygm.engine.lineups import Side, Spot
from fantasygm.engine.luck import LuckReport
from fantasygm.models import League, Player, ScoringType, Sport, Trade
from fantasygm.sports import SportModule


def r(x: float | None, digits: int = 4) -> float | None:
    return None if x is None else round(float(x), digits)


def _news(p: Player, league: League) -> dict | None:
    """The injury news behind a player's status, when the app has looked it up (data/news.py)."""
    from fantasygm.data import news

    if p.sport is not Sport.FOOTBALL or not news.hurt(p) or not news.enabled():
        return None
    return news.desk().note(p, league.current_week)


def player(p: Player, sport: SportModule, league: League) -> dict:
    return {
        "id": p.id,
        "name": p.name,
        "positions": list(p.positions),
        "pro_team": p.pro_team,
        "injury_status": p.injury_status,
        "out_until_week": p.out_until_week,
        "injured_slot": p.injured_slot,
        "news": _news(p, league),
        "value": r(sport.player_value(p, league), 2),
        "stats": {k: r(v, 3) for k, v in sport.display_stats(p, league).items()},
    }


def league_summary(key: str, league: League, demo: bool, loaded_at: float = 0.0, updates=()) -> dict:
    cats = [c.stat for c in league.scoring.categories]
    return {
        "key": key,
        "demo": demo,
        "loaded_at": datetime.fromtimestamp(loaded_at, timezone.utc).isoformat() if loaded_at else None,
        "updates": [
            {"at": datetime.fromtimestamp(u.at, timezone.utc).isoformat(), "player_id": u.player_id, "name": u.name,
             "team_id": u.team_id, "pro_team": u.pro_team, "before": u.before, "after": u.after, "kind": u.kind}
            for u in updates
        ],
        "id": league.id,
        "name": league.name,
        "sport": league.sport.value,
        "platform": league.platform.value,
        "season": league.season,
        "current_week": league.current_week,
        "regular_season_weeks": league.regular_season_weeks,
        "playoff_teams": league.playoff_teams,
        "scoring_notes": list(league.scoring_notes),
        "trade_deadline": league.rules.trade_deadline.isoformat() if league.rules.trade_deadline else None,
        "trade_deadline_week": league.rules.trade_deadline_week,
        "trades_closed": league.rules.trades_closed(league.current_week),
        "faab": None if league.rules.faab_budget is None else {
            "budget": league.rules.faab_budget, "left": dict(league.rules.faab_left)},
        "scoring_type": league.scoring.scoring_type.value,
        "categories": cats,
        "wins_label": "category wins" if cats and league.scoring.scoring_type is ScoringType.H2H_CATEGORIES else "wins",
        "my_team_id": league.my_team_id,
        "progress": (
            {"week": league.progress.week, "as_of": league.progress.as_of.isoformat() if league.progress.as_of else None}
            if league.progress else None
        ),
        "teams": [
            {
                "id": t.id,
                "name": t.name,
                "manager": t.manager,
                "record": _record(league, t.id),
                "roster_size": len(t.roster),
            }
            for t in league.teams
        ],
    }


def _record(league: League, team_id: str) -> dict | None:
    rec = league.records.get(team_id)
    return {"wins": rec.wins, "losses": rec.losses, "ties": rec.ties} if rec else None


def team_outlook(o: TeamOutlook) -> dict:
    return {
        "team_id": o.team_id,
        "expected_wins": r(o.expected_wins, 2),
        "expected_losses": r(o.expected_losses, 2),
        "expected_ties": r(o.expected_ties, 2),
        "playoff_odds": r(o.playoff_odds),
        "title_odds": r(o.title_odds),
    }


def season_outlook(out: SeasonOutlook) -> dict:
    return {"n_sims": out.n_sims, "teams": [team_outlook(o) for o in out.teams.values()]}


def _profile(profile: dict) -> dict:
    """Round the floats in a sport module's profile."""
    def clean(v):
        if isinstance(v, float):
            return r(v)
        if isinstance(v, dict):
            return {k: clean(x) for k, x in v.items()}
        if isinstance(v, list):
            return [clean(x) for x in v]
        return v
    return clean(profile)


def impact(i: TradeImpact, before: League, after: League, sport: SportModule) -> dict:
    adj = i.adjustment
    return {
        "team_id": i.team_id,
        "team_name": before.team(i.team_id).name,
        "before": team_outlook(i.before),
        "after": team_outlook(i.after),
        "title_odds_change": r(i.title_odds_change),
        "playoff_odds_change": r(i.playoff_odds_change),
        "expected_wins_change": r(i.expected_wins_change, 2),
        "added": [player(p, sport, before) for p in (adj.added if adj else ())],
        "dropped": [player(p, sport, before) for p in (adj.dropped if adj else ())],
        "explanation": list(i.explanation),
        "profile_before": _profile(sport.profile(before.team(i.team_id), before)),
        "profile_after": _profile(sport.profile(after.team(i.team_id), after, opponents=before)),
    }


def trade_result(
    league: League, after: League, sport: SportModule, trade: Trade, impacts: dict[str, TradeImpact],
    me: str, score: float | None = None, week_change: float | None = None,
) -> dict:
    by_id = {p.id: p for p in league.all_players}
    partner = next(t for t in trade.team_ids if t != me)
    return {
        "me": me,
        "partner": partner,
        "partner_name": league.team(partner).name,
        "give": [player(by_id[m.player_id], sport, league) for m in trade.moves if m.from_team == me],
        "get": [player(by_id[m.player_id], sport, league) for m in trade.moves if m.to_team == me],
        "score": r(score) if score is not None else None,
        "week_change": r(week_change) if week_change is not None else None,
        "mine": impact(impacts[me], league, after, sport),
        "theirs": impact(impacts[partner], league, after, sport),
    }


def round_name(league: League, week: int) -> str | None:
    """The playoff round a week is, by name; None in the regular season."""
    rnd = league.playoff_round(week)
    if rnd is None:
        return None
    rounds = (league.playoff_teams - 1).bit_length()
    return "Championship" if rnd == rounds else "Semifinals" if rnd == rounds - 1 else f"Round {rnd}"


def matchup(m: MatchupOutlook, league: League) -> dict:
    return {
        "week": m.week,
        "kind": m.kind,
        "round": league.playoff_round(m.week),
        "round_name": round_name(league, m.week),
        "opponent_id": m.opponent_id,
        "opponent_name": league.team(m.opponent_id).name,
        "n_sims": m.n_sims,
        "in_progress": m.in_progress,
        "win": r(m.win),
        "tie": r(m.tie),
        "expected_wins": r(m.expected_wins, 3),
        "stats": [
            {
                "stat": s.stat, "higher_is_better": s.higher_is_better, "win": r(s.win), "tie": r(s.tie),
                "mine_now": None if s.mine_now is None else r(s.mine_now),
                "theirs_now": None if s.theirs_now is None else r(s.theirs_now),
                "mine_proj": r(s.mine_proj), "theirs_proj": r(s.theirs_proj),
                "leverage": None if s.leverage is None else r(s.leverage), "punted": s.punted,
            }
            for s in m.stats
        ],
        "punts": m.punts,
    }


def week_side(side: Side, sport: SportModule, league: League) -> dict:
    """One side of this week's matchup: its lineup slot by slot (football) or its games left (basketball)."""
    def spot(x: Spot) -> dict:
        return {"slot": x.slot, "player": player(x.player, sport, league) if x.player else None,
                "projection": None if x.projection is None else r(x.projection, 1), "games": x.games,
                "points": None if x.points is None else r(x.points, 1), "state": x.state}

    return {
        "team_id": side.team_id,
        "name": league.team(side.team_id).name,
        "so_far": None if side.so_far is None else r(side.so_far, 1),
        "projected": None if side.projected is None else r(side.projected, 1),
        "starters": [spot(x) for x in side.starters],
        "bench": [spot(x) for x in side.bench],
    }


def stream(o: StreamOption, sport: SportModule, league: League) -> dict:
    return {
        "add": player(o.add, sport, league),
        "drop": player(o.drop, sport, league),
        "games_left": o.games_left,
        "win_change": r(o.win_change),
        "expected_wins_change": r(o.expected_wins_change, 3),
        "stat_changes": [{"stat": st, "before": r(b), "after": r(a)} for st, b, a in o.stat_changes],
        "start": o.start.isoformat() if o.start else None,
        "move_on": o.move_on.isoformat() if o.move_on else None,
        "drop_games": o.drop_games,
        "weeks": [{"week": w, "win_change": r(c)} for w, c in o.weeks],
        "score": r(o.total, 6),
        "later": r(o.later, 3),
        "headline": o.headline,
        "reasons": list(o.reasons),
        "schedule": [
            {
                "week": s.week, "round_name": round_name(league, s.week), "counts": s.counts, "worth": r(s.worth),
                "win_change": None if s.win_change is None else r(s.win_change),
                **{side: {"opponent": pw.opponent, "points": None if pw.points is None else round(pw.points, 1),
                          "usual": None if pw.usual is None else round(pw.usual, 1), "starts": pw.starts}
                   for side, pw in (("add", s.add), ("drop", s.drop))},
            }
            for s in o.schedule
        ],
        "days": [{"day": d.day.isoformat(), "add": d.add, "drop": d.drop} for d in o.days],
    }


def stream_plan(p: StreamPlan, sport: SportModule, league: League) -> dict:
    return {
        "options": [stream(o, sport, league) for o in p.options],
        "plan": [stream(o, sport, league) for o in p.plan],
        "adds_left": p.adds_left,
        "rules": p.rules,
        "note": p.note,
        "replaceable": [player(x, sport, league) for x in p.replaceable],
        "objective": p.objective,
        "stakes": [{"week": w, "worth": r(v)} for w, v in sorted(p.stakes.items())],
    }


def _swap(s: Swap, sport: SportModule, league: League) -> dict:
    return {
        "start": player(s.start, sport, league), "sit": player(s.sit, sport, league),
        "change": r(s.change), "points_change": r(s.points_change, 2),
        "day": s.day.isoformat() if s.day else None, "reason": s.reason,
        "win_change": r(s.win_change) if s.win_change is not None else None,
    }


def luck(rep: LuckReport, league: League) -> dict:
    units = "categories" if league.scoring.scoring_type is ScoringType.H2H_CATEGORIES else "wins"
    rc = rep.recap
    return {
        "units": units,
        "weeks": rep.weeks,
        "teams": [{
            "team_id": t.team_id, "name": league.team(t.team_id).name, "weeks": t.weeks,
            "wins": r(t.wins, 2), "losses": r(t.losses, 2), "ties": r(t.ties, 2),
            "all_play_wins": r(t.all_play_wins, 2), "all_play_losses": r(t.all_play_losses, 2),
            "all_play_ties": r(t.all_play_ties, 2), "deserved_wins": r(t.deserved_wins, 2), "luck": r(t.luck, 2),
            "points": r(t.points, 2) if t.points is not None else None,
        } for t in sorted(rep.teams.values(), key=lambda t: -t.luck) if t.weeks],
        "recap": None if rc is None else {
            "week": rc.week, "team_id": rc.team_id, "team_name": league.team(rc.team_id).name,
            "opponent_id": rc.opponent_id, "opponent_name": league.team(rc.opponent_id).name,
            "result": rc.result, "score": r(rc.score, 2), "opponent_score": r(rc.opponent_score, 2),
            "lines": [{"stat": x.stat, "mine": r(x.mine, 4), "theirs": r(x.theirs, 4), "result": x.result}
                      for x in rc.lines],
            "beat": rc.beat, "lost_to": rc.lost_to, "teams": rc.teams, "rank": rc.rank, "luck": r(rc.luck, 3),
            "top_team": league.team(rc.top_team).name,
            "luckiest": league.team(rc.luckiest).name if rc.luckiest else None,
            "unluckiest": league.team(rc.unluckiest).name if rc.unluckiest else None,
        },
    }


def game_stakes(g: GameStakes, league: League, odds: dict) -> dict:
    """One of this week's games and what it's worth to the team; `odds` from week_odds."""
    def side(tid: str) -> dict:
        o = odds.get(tid)
        return {"team_id": tid, "name": league.team(tid).name, "win": r(o.win) if o else None}

    return {
        "week": g.week, "a": side(g.team_a), "b": side(g.team_b), "root_for": g.root_for, "mine": g.mine,
        "title_change": r(g.title_change), "playoff_change": r(g.playoff_change),
    }


def start_sit(s: StartSit, sport: SportModule, league: League) -> dict:
    def pick(x) -> dict:
        return {"slot": x.slot, "player": player(x.player, sport, league), "projection": r(x.projection, 2)}

    return {
        "week": s.week,
        "opponent_name": league.team(s.opponent_id).name if s.opponent_id else None,
        "objective": s.objective,
        "best": r(s.best),
        "by_points": r(s.by_points),
        "lineup": [pick(x) for x in s.lineup],
        "bench": [pick(x) for x in s.bench],
        "days": [{"day": d.isoformat(), "starters": [pick(x) for x in st], "sitting": [pick(x) for x in sit]}
                 for d, st, sit in s.days],
        "changes": [_swap(x, sport, league) for x in s.changes],
        "close_calls": [_swap(x, sport, league) for x in s.close_calls],
        "locked": [player(p, sport, league) for p in s.locked],
        "note": s.note,
        "win_change": r(s.win_change) if s.win_change is not None else None,
    }


def add_drop(
    league: League, after: League, sport: SportModule, add: Player, drop: Player | None, i: TradeImpact,
    score: float | None = None, week_change: float | None = None,
) -> dict:
    return {
        "add": player(add, sport, league),
        "drop": player(drop, sport, league) if drop else None,
        "score": r(score) if score is not None else None,
        "week_change": r(week_change) if week_change is not None else None,
        "impact": impact(i, league, after, sport),
    }


def pickup(s: PickupSuggestion, league: League, after: League, sport: SportModule, bid: FaabBid | None = None) -> dict:
    return {**add_drop(league, after, sport, s.add, s.drop, s.impact, s.score, s.week_change), "bid": faab_bid(bid)}


def pickups(found: list[PickupSuggestion], league: League, team_id: str, sport: SportModule) -> list[dict]:
    """A list of pickups, each with a waiver bid if the league uses a budget."""
    from fantasygm.engine.moves import execute_add_drop

    bids = faab_bids(league, team_id, [s.impact.title_odds_change for s in found])
    return [pickup(s, league, execute_add_drop(league, team_id, s.add.id, s.drop.id), sport, b)
            for s, b in zip(found, bids)]


def faab_bid(b: FaabBid | None) -> dict | None:
    if b is None:
        return None
    return {"amount": b.amount, "fair": r(b.fair, 2), "left": r(b.left, 2),
            "max_rival": r(b.max_rival, 2) if b.max_rival is not None else None,
            "weeks_left": b.weeks_left, "capped": b.capped}


def _fit(f: Fit, sport: SportModule, league: League) -> dict:
    return {
        "player": player(f.player, sport, league),
        "team_id": f.team_id,
        "team_name": league.team(f.team_id).name if f.team_id else None,
        "fit": r(f.fit), "expected": r(f.expected), "surplus": r(f.surplus),
        "helps": list(f.helps),
    }


def category_plan(p: CategoryPlan, sport: SportModule, league: League) -> dict:
    from fantasygm.engine.trades import execute_trade

    return {
        "team_id": p.team_id,
        "playoff_odds": r(p.playoff_odds), "title_odds": r(p.title_odds),
        "note": p.note,
        "needs": [{
            "stat": n.stat, "role": n.role, "push": r(n.nudge, 4),
            "win_rate": r(n.win_rate),
            "playoff_win_rate": r(n.playoff_win_rate) if n.playoff_win_rate is not None else None,
            "regular_wins": r(n.regular_wins, 3), "playoff_win_change": r(n.playoff_win_change),
            "playoff_odds_change": r(n.playoff_odds_change), "title_odds_change": r(n.title_odds_change),
            "title_from_playoffs": r(n.title_from_playoffs), "worth": r(n.worth),
        } for n in p.needs],
        "opponents": [{
            "team_id": o.team_id, "name": league.team(o.team_id).name, "meet": r(o.meet), "win": r(o.win),
            "categories": {s: r(v) for s, v in o.categories.items()},
        } for o in p.opponents],
        "keep": [_fit(f, sport, league) for f in p.keep],
        "sell": [_fit(f, sport, league) for f in p.sell],
        "targets": [_fit(f, sport, league) for f in p.targets],
        "pickups": pickups(p.pickups, league, p.team_id, sport),
        "trades": [trade_result(league, execute_trade(league, s.trade, sport)[0], sport, s.trade, s.impacts,
                                p.team_id, s.score, s.week_change) for s in p.trades],
    }


# --- Game day ---

from fantasygm.sports.lineup import NON_STARTING  # noqa: E402

def _when(d) -> str | None:
    return d.isoformat() if d is not None else None


def live_spot(s, sport: SportModule, league: League) -> dict:
    return {"player": player(s.player, sport, league), "slot": s.slot, "state": s.state, "points": r(s.points, 2),
            "projection": r(s.projection, 2), "kickoff": _when(s.kickoff), "game": s.game, "status": s.status,
            "good": r(s.good), "bad": r(s.bad)}


def live_side(side, sport: SportModule, league: League) -> dict | None:
    if side is None:
        return None
    return {"team_id": side.team_id, "name": league.team(side.team_id).name, "points": r(side.points, 2),
            "projected": r(side.projected, 1), "low": r(side.low, 1), "high": r(side.high, 1),
            "playing": side.playing, "to_play": side.to_play,
            "starters": [live_spot(s, sport, league) for s in side.starters],
            "bench": [live_spot(s, sport, league) for s in side.bench]}


def live_matchup(m, sport: SportModule, league: League) -> dict:
    return {
        "week": m.week, "kind": m.kind, "status": m.status, "on_now": m.on_now,
        "win": r(m.win), "tie": r(m.tie), "opponent_id": m.opponent_id,
        "opponent_name": league.team(m.opponent_id).name if m.opponent_id else None,
        "mine": live_side(m.mine, sport, league), "theirs": live_side(m.theirs, sport, league),
        "fixes": [{"start": player(f.start, sport, league), "sit": player(f.sit, sport, league) if f.sit else None,
                   "slot": f.slot, "win_change": r(f.win_change), "reason": f.reason, "deadline": _when(f.deadline)}
                  for f in m.fixes],
        "swing": [{"team_id": tid, "mine": tid == m.team_id, **live_spot(s, sport, league)} for tid, s in m.swing],
        "next_kickoff": _when(m.next_kickoff), "lineups_as_set": m.lineups_as_set, "n_sims": m.n_sims,
        # The starting slots in order, one per spot, so the two lineups line up slot by slot.
        "slots": [s for s, n in league.scoring.lineup_slots.items() if s not in NON_STARTING for _ in range(n)],
    }
