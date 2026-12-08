"""Game context for NBA projections: who's out, the opponent, pace, rest, and the betting line.

The core model (fantasygm.data.nbamodel) gives each player's usual minutes and per-minute rates.
This layer adjusts them for one specific game:

1. **Minutes.** Minutes freed by teammates who are out go to the players who are in. How much
   each one gets depends on his role size (a 10-minute backup absorbs more than a 36-minute
   star, who has little room left) and whether the missing player plays his position. Minutes
   are counted relative to recent games: if a player has already missed several games, his
   teammates' recent minutes already reflect that, so less is "freed" now. A player coming back
   takes minutes back the same way. Blowouts (from the line's expected margin) cut starters'
   minutes and add bench minutes. Second nights of back-to-backs and the first few games back
   from an injury are learned minute multipliers.
2. **Usage.** A team takes about the same number of shots whoever plays. When the players in the
   lineup would, at their usual rates, take fewer shots (or assists, free throws, turnovers...)
   than the team normally does, they absorb part of the gap, each in proportion to his own
   rate. Their efficiency drops a little as their usage rises.
3. **Opponent and pace.** Each stat is scaled by how much of it the opponent allows (shrunk by
   sample size) and by the expected pace of the game. With a betting line, the total sets pace
   and the spread sets the expected margin (lines already price in injuries).

Every effect is fit on training seasons (fit_context) and checked on later ones (evaluate), one
at a time, so each earns its place. The replay records each team-game's context before tip-off;
fitting and projecting are then quick functions of those records.
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Iterable

import numpy as np

from fantasygm.data.nbalogs import GameRow
from fantasygm.data.nbamodel import (
    LEAGUE_FG, LEAGUE_FT, NINE_CAT, PCTS, RATES, BlendBaseline, NbaModel, box_score, category_values,
    to_statline,
)

TEAM_HALF_LIFE = 15.0  # games, for team totals, stats allowed and ratings
PRES_SHORT, PRES_LONG, PRES_LONG_WEIGHT = 2.0, 20.0, 0.5  # like the minutes average
ROSTER_GAMES = 25  # players seen in the team's last this-many games are on its roster
MIN_BINS = (12.0, 20.0, 28.0, 34.0)  # role sizes, by usual minutes
BLOWOUT_START = 6.0  # expected margin beyond which starters sit more
HOME_EDGE = 2.5
RAMP_MISSED, RAMP_GAMES = 3, 5  # a return after 3+ missed games ramps up over 5 games
OPP_SHRINK = 15.0  # games of league average mixed into each team's stats allowed
MAX_MINUTES = 44.0
TEAM_MINUTES = 241.5  # 240 plus average overtime
USAGE_POWER = 0.0  # >0: players with a bigger share of a stat absorb more of a missing teammate's
IDX = {k: i for i, k in enumerate(RATES)}
# Our stat -> the opponent's stat whose lineup strength affects it (injured defenders).
COUNTERPART = {"OREB": "DREB", "DREB": "OREB", "TOV": "STL", "FGA": "BLK"}
SUB_SHRINK = 10.0  # substitutions of pseudo-evidence before trusting who replaces whom
PERIOD_ENDS = (12.0, 24.0, 36.0, 48.0, 53.0, 58.0, 63.0, 68.0)


@dataclass
class PlayerCtx:
    pid: int
    group: str
    u: float  # usual minutes when he plays
    rate: np.ndarray  # per minute, RATES order
    pct: np.ndarray  # PCTS order
    pres: float  # share of the team's recent games he played
    ramp: int  # 0, or k for his k-th game back from an absence
    actual: dict[str, float] | None = None  # box score (app names) and raw shooting
    raw: dict[str, float] | None = None
    prob: float = 1.0  # chance he plays (1 in backtests, which know who played)
    # Minutes freed by teammates who are out, weighted by how often he's the one who replaces them
    # (from substitution patterns); 0 without rotation data.
    replaces: float = 0.0


@dataclass
class TeamGame:
    season: int
    day: date
    game_id: str
    team: str
    opp: str
    home: bool
    players: list[PlayerCtx]
    vac: dict[str, float]  # minutes freed by position group (negative: reclaimed by returning players)
    team_rate: np.ndarray  # the team's usual stats per player-minute (team per-game totals / 240)
    opp_factor: np.ndarray  # stats the opponent allows vs league average, shrunk
    pace: float  # expected possessions vs the team's usual
    margin_model: float  # expected margin from ratings (home edge included)
    margin_line: float | None
    total_ratio: float | None  # the line's total vs the two teams' usual combined points
    b2b: bool
    # The team's typical recent lineup's production per minute: every roster player's rates,
    # weighted by his usual minutes times how often he's played lately.
    typical_rate: np.ndarray | None = None
    # The opponent's lineup tonight vs its typical one, per stat (below 1: its rebounders or
    # rim protectors are out). Applied through COUNTERPART.
    opp_lineup: np.ndarray | None = None


@dataclass
class Context:
    """Fitted effects. Turn pieces off with `use` to measure each one."""
    minutes: dict[int, np.ndarray] = field(default_factory=dict)  # bin -> [intercept, same pos, other, blowout]
    ramp: list[float] = field(default_factory=lambda: [1.0] * RAMP_GAMES)
    b2b: float = 1.0
    absorb: np.ndarray = field(default_factory=lambda: np.zeros(len(RATES)))
    opp: np.ndarray = field(default_factory=lambda: np.zeros(len(RATES)))
    pace: np.ndarray = field(default_factory=lambda: np.zeros(len(RATES)))
    line_total: np.ndarray = field(default_factory=lambda: np.zeros(len(RATES)))
    opp_lineup: np.ndarray = field(default_factory=lambda: np.zeros(len(RATES)))  # by our stat
    efficiency: float = 0.0
    rim: float = 0.0  # FG% change per unit of the opponent's rim protection (blocks) out
    # "rest" (back-to-back minutes) is off: once a player is known to play, the second night
    # doesn't change his minutes (fitted factor about 1.005); its effect is on resting outright.
    use: set[str] = field(default_factory=lambda: {"minutes", "replacement", "conserve", "usage", "opponent",
                                                   "defenders", "ramp", "lines"})


def min_bin(u: float) -> int:
    return sum(u >= b for b in MIN_BINS)


def _decay(h: float) -> float:
    return 0.5 ** (1.0 / h)


class Replay:
    """Replays games in order, recording each team-game's context before tip-off."""

    def __init__(self, rows: list[GameRow], positions: dict[int, str] | None = None,
                 odds: dict[tuple[date, str, str], tuple] | None = None,
                 schedule: dict[str, Iterable[date]] | None = None,
                 rotations: dict[str, list[list]] | None = None):
        self.rows = rows
        self.rotations = rotations or {}
        self.subs: dict[int, dict[int, float]] = defaultdict(lambda: defaultdict(float))  # out -> in -> count
        team_days: dict[str, set[date]] = defaultdict(set)
        for r in rows:
            team_days[r.team].add(r.day)
        for team, days in (schedule or {}).items():  # future games too, to count games missed
            team_days[team].update(days)
        self.team_days = {t: sorted(d) for t, d in team_days.items()}
        self.model = NbaModel(positions, self.team_days)
        self.blend = BlendBaseline()
        self.odds = odds or {}
        n = len(RATES)
        self.team_tot: dict[str, np.ndarray] = defaultdict(lambda: np.zeros(n + 3))  # + PTS, POSS, allowed PTS
        self.team_n: dict[str, float] = defaultdict(float)
        self.allowed: dict[str, np.ndarray] = defaultdict(lambda: np.zeros(n))
        self.league = np.zeros(n + 2)
        self.league_n = 0.0
        self.pres: dict[str, dict[int, list[float]]] = defaultdict(dict)  # team -> pid -> [short, long, last game #]
        self.team_count: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0, 0])
        self.ramp: dict[int, int] = {}
        self.last_team_day: dict[str, date] = {}
        self._dt, self._ds, self._dl = _decay(TEAM_HALF_LIFE), _decay(PRES_SHORT), _decay(PRES_LONG)

    # --- Context before a game ---

    def roster(self, team: str) -> list[int]:
        """Players seen in the team's last ROSTER_GAMES games (traded players drop off as they play elsewhere)."""
        count = self.team_count[team][2]
        return [pid for pid, e in self.pres[team].items() if count - e[2] < ROSTER_GAMES
                and self.model.players.get(pid) is not None and self.model.players[pid].team == team]

    def presence(self, team: str, pid: int) -> float:
        e = self.pres[team].get(pid)
        c = self.team_count[team]
        if e is None or c[0] <= 0:
            return 0.0
        return (1 - PRES_LONG_WEIGHT) * e[0] / c[0] + PRES_LONG_WEIGHT * e[1] / c[1]

    def _line(self, day: date, home: str, away: str) -> tuple[float | None, float | None]:
        for d in (day, day - timedelta(days=1), day + timedelta(days=1)):
            if (d, home, away) in self.odds:
                return self.odds[(d, home, away)]
        return None, None

    def context(self, team: str, opp: str, home: bool, day: date, season: int, game_id: str,
                actives: Iterable[int], out: Iterable[int] | None = None,
                probs: dict[int, float] | None = None, opp_actives: Iterable[int] | None = None,
                opp_probs: dict[int, float] | None = None) -> TeamGame:
        """The context for one team in one game. `actives`: who may play, with `probs` the chance
        each does (default 1). `out`: who's known out (default: everyone on the recent roster
        who isn't active)."""
        m = self.model
        actives = list(actives)
        active_set = set(actives)
        count = self.team_count[team][2]
        roster = [pid for pid, e in self.pres[team].items() if count - e[2] < ROSTER_GAMES]
        out = [pid for pid in roster if pid not in active_set] if out is None else list(out)
        vac: dict[str, float] = defaultdict(float)
        freed: dict[int, float] = {}
        for pid in out:
            b = m.base(pid)
            if b is not None:
                freed[pid] = b[0] * self.presence(team, pid)
                vac[m.group(pid)] += freed[pid]
        typ_num, typ_den = np.zeros(len(RATES)), 0.0
        for pid in set(roster) | active_set:
            b = m.base(pid)
            if b is not None:
                w = b[0] * self.presence(team, pid)
                typ_num += w * b[1]
                typ_den += w
        players = []
        for pid in actives:
            b = m.base(pid)
            if b is None:
                continue
            u, rate, pct = b
            pres = self.presence(team, pid)
            vac[m.group(pid)] -= u * (1 - pres)
            p = m.players[pid]
            ramp = 0
            if p.last_day is not None and p.season == season:
                missed = m._missed(p.team, p.last_day, day) if p.team == team else 0
                if missed >= RAMP_MISSED:
                    ramp = 1
                elif 0 < self.ramp.get(pid, 0) < RAMP_GAMES:
                    ramp = self.ramp[pid] + 1
            replaces = 0.0
            for j, mins in freed.items():
                s = self.subs.get(j)
                if s:
                    replaces += mins * s.get(pid, 0.0) / (sum(s.values()) + SUB_SHRINK)
            players.append(PlayerCtx(pid, m.group(pid), u, rate, pct, pres, ramp,
                                     prob=(probs or {}).get(pid, 1.0), replaces=replaces))

        league_pg = self.league / self.league_n if self.league_n else None
        n = len(RATES)

        def per_game(t: str) -> np.ndarray | None:
            return self.team_tot[t] / self.team_n[t] if self.team_n.get(t, 0) > 0 else None

        tg, og = per_game(team), per_game(opp)
        if league_pg is None:
            team_rate = np.zeros(n)
            opp_factor = np.ones(n)
            pace, margin, total_ratio = 1.0, 0.0, None
        else:
            team_rate = (tg[:n] if tg is not None else league_pg[:n]) / 240.0
            k = OPP_SHRINK
            on = self.team_n.get(opp, 0.0)
            allowed = (self.allowed[opp] + k * league_pg[:n]) / (on + k) if on else league_pg[:n]
            opp_factor = allowed / np.maximum(league_pg[:n], 1e-9)
            poss_t = tg[n + 1] if tg is not None else league_pg[n + 1]
            poss_o = og[n + 1] if og is not None else league_pg[n + 1]
            pace = (poss_t + poss_o) / 2 / max(poss_t, 1e-9)
            net_t = (tg[n] - tg[n + 2]) if tg is not None else 0.0
            net_o = (og[n] - og[n + 2]) if og is not None else 0.0
            margin = (net_t - net_o) / 2 + (HOME_EDGE if home else -HOME_EDGE)
            total_ratio = None
        hm, aw = (team, opp) if home else (opp, team)
        line_margin, line_total = self._line(day, hm, aw)
        if line_margin is not None and not home:
            line_margin = -line_margin
        if line_total is not None and tg is not None and og is not None:
            usual = (tg[n] + tg[n + 2] + og[n] + og[n + 2]) / 2  # both teams' usual game totals
            total_ratio = line_total / max(usual, 1e-9)
        b2b = self.last_team_day.get(team) == day - timedelta(days=1)
        return TeamGame(season, day, game_id, team, opp, home, players, dict(vac), team_rate, opp_factor,
                        pace, margin, line_margin, total_ratio, b2b,
                        typ_num / typ_den if typ_den > 0 else None,
                        self.lineup_strength(opp, opp_actives, opp_probs) if opp_actives is not None else None)

    def lineup_strength(self, team: str, actives: Iterable[int], probs: dict[int, float] | None = None
                        ) -> np.ndarray | None:
        """A lineup's per-minute rates vs the team's typical lineup's (each weighted by minutes)."""
        m = self.model
        cur, cur_w, typ, typ_w = np.zeros(len(RATES)), 0.0, np.zeros(len(RATES)), 0.0
        for pid in actives:
            b = m.base(pid)
            if b is not None:
                w = b[0] * (probs or {}).get(pid, 1.0)
                cur += w * b[1]
                cur_w += w
        for pid in self.roster(team):
            b = m.base(pid)
            if b is not None:
                w = b[0] * self.presence(team, pid)
                typ += w * b[1]
                typ_w += w
        if cur_w <= 0 or typ_w <= 0:
            return None
        return (cur / cur_w) / np.maximum(typ / typ_w, 1e-9)

    # --- After the game ---

    def update(self, game_rows: list[GameRow]) -> None:
        by_team: dict[str, list[GameRow]] = defaultdict(list)
        for r in game_rows:
            by_team[r.team].append(r)
        totals = {}
        n = len(RATES)
        for team, rs in by_team.items():
            t = np.zeros(n + 2)
            for r in rs:
                t[:n] += [r.stats[k] for k in RATES]
                t[n] += r.stats["PTS"]
            s = {k: sum(r.stats[k] for r in rs) for k in ("FGA", "FTA", "OREB", "TOV")}
            t[n + 1] = s["FGA"] + 0.44 * s["FTA"] - s["OREB"] + s["TOV"]
            totals[team] = t
        for team, rs in by_team.items():
            opp = next((o for o in by_team if o != team), None)
            t = totals[team]
            allowed_pts = totals[opp][n] if opp else 0.0
            self.team_tot[team] = self.team_tot[team] * self._dt + np.append(t, allowed_pts)
            self.team_n[team] = self.team_n[team] * self._dt + 1
            if opp:
                self.allowed[team] = self.allowed[team] * self._dt + totals[opp][:n]
            self.league = self.league * 0.999 + t
            self.league_n = self.league_n * 0.999 + 1
            c = self.team_count[team]
            c[0], c[1], c[2] = c[0] * self._ds + 1, c[1] * self._dl + 1, c[2] + 1
            entries = self.pres[team]
            for e in entries.values():
                e[0] *= self._ds
                e[1] *= self._dl
            for r in rs:
                if r.stats["MIN"] <= 0:
                    continue
                e = entries.setdefault(r.player_id, [0.0, 0.0, c[2]])
                e[0] += 1
                e[1] += 1
                e[2] = c[2]
            self.last_team_day[team] = rs[0].day
        # Ramp counters, using each player's state before this game.
        for r in game_rows:
            if r.stats["MIN"] <= 0:
                continue
            p = self.model.players.get(r.player_id)
            k = 0
            if p is not None and p.last_day is not None and p.season == r.season and p.team == r.team:
                if self.model._missed(r.team, p.last_day, r.day) >= RAMP_MISSED:
                    k = 1
                elif 0 < self.ramp.get(r.player_id, 0) < RAMP_GAMES:
                    k = self.ramp[r.player_id] + 1
            self.ramp[r.player_id] = k
        if game_rows and game_rows[0].game_id in self.rotations:
            self._learn_substitutions(self.rotations[game_rows[0].game_id])
        for r in game_rows:
            self.model.update(r)
            self.blend.update(r)

    def _learn_substitutions(self, stints: list[list]) -> None:
        """Who checked in when each player checked out (not at the end of a period)."""
        by_team: dict[int, tuple[dict, dict]] = defaultdict(lambda: (defaultdict(list), defaultdict(list)))
        for team_id, pid, t_in, t_out in stints:
            outs, ins = by_team[team_id]
            if not any(abs(t_out - e) < 0.02 for e in PERIOD_ENDS):
                outs[round(t_out, 2)].append(int(pid))
            if t_in > 0.02 and not any(abs(t_in - e) < 0.02 for e in PERIOD_ENDS):
                ins[round(t_in, 2)].append(int(pid))
        for outs, ins in by_team.values():
            for t, gone in outs.items():
                came = ins.get(t)
                if not came:
                    continue
                w = 1.0 / (len(gone) * len(came))
                for j in gone:
                    for i in came:
                        self.subs[j][i] += w

    def run(self, record_seasons: Iterable[int]) -> list[TeamGame]:
        """Replay every game; return the team-games of `record_seasons` with actual results attached."""
        record = set(record_seasons)
        games: dict[str, list[GameRow]] = defaultdict(list)
        order = []
        for r in self.rows:
            if r.game_id not in games:
                order.append(r.game_id)
            games[r.game_id].append(r)
        out = []
        for gid in order:
            rs = games[gid]
            if rs[0].season in record:
                teams = {r.team for r in rs}
                played = {t: [r.player_id for r in rs if r.team == t and r.stats["MIN"] > 0] for t in teams}
                for team in teams:
                    mine = [r for r in rs if r.team == team and r.stats["MIN"] > 0]
                    if not mine:
                        continue
                    opp = next((t for t in teams if t != team), mine[0].opp)
                    tg = self.context(team, opp, mine[0].home, mine[0].day, mine[0].season, gid,
                                      [r.player_id for r in mine], opp_actives=played.get(opp, []))
                    by_pid = {r.player_id: r for r in mine}
                    for p in tg.players:
                        r = by_pid[p.pid]
                        p.actual = to_statline(r.stats)
                        p.raw = dict(r.stats)
                        p.blend = self.blend.project(p.pid, r.season)  # type: ignore[attr-defined]
                    out.append(tg)
            self.update(rs)
        return out


# --- Projection from a context ---

def opponent_lineup(tg: TeamGame) -> np.ndarray:
    """Per our stat: the opponent's lineup strength in its counterpart (1 where there's none).
    Inverted, so a weaker opposing rebounding lineup gives a factor above 1 for our rebounds."""
    out = np.ones(len(RATES))
    if tg.opp_lineup is None:
        return out
    for ours, theirs in COUNTERPART.items():
        out[IDX[ours]] = 1.0 / max(tg.opp_lineup[IDX[theirs]], 1e-3)
    return out


USAGE_REFERENCE = "typical"  # or "team": the team's per-game totals (includes garbage time)


def reference_rate(tg: TeamGame) -> np.ndarray:
    """What the lineup's production per minute is compared with, to find the usage gap."""
    if USAGE_REFERENCE == "typical" and tg.typical_rate is not None:
        return tg.typical_rate
    return tg.team_rate


def game_margin(tg: TeamGame, ctx: Context) -> float:
    if "lines" in ctx.use and tg.margin_line is not None:
        return tg.margin_line
    return tg.margin_model


def project_minutes(tg: TeamGame, ctx: Context) -> list[float]:
    margin = abs(game_margin(tg, ctx))
    total_vac = sum(tg.vac.values())
    out = []
    for p in tg.players:
        m = p.u
        if "ramp" in ctx.use and p.ramp:
            m *= ctx.ramp[p.ramp - 1]
        if "rest" in ctx.use and tg.b2b and p.u >= 24:
            m *= ctx.b2b
        if "minutes" in ctx.use and ctx.minutes:
            c = ctx.minutes.get(min_bin(p.u))
            if c is not None:
                same = tg.vac.get(p.group, 0.0) if p.group != "*" else 0.0
                blow = max(margin - BLOWOUT_START, 0.0) * (p.u - 24.0) / 12.0
                m += c[0] + c[1] * same + c[2] * (total_vac - same) + c[3] * blow
                if len(c) > 4 and "replacement" in ctx.use:
                    m += c[4] * p.replaces
        out.append(min(max(m, 0.5), MAX_MINUTES))
    if "conserve" in ctx.use and len(out) >= 8:
        # A team plays 240 minutes: spread any shortfall or excess by room to move (more to
        # players far from both zero and the cap), keeping the learned who-absorbs-what pattern.
        probs = [p.prob for p in tg.players]
        for _ in range(3):
            gap = TEAM_MINUTES - sum(q * m for q, m in zip(probs, out))  # expected team minutes
            room = [q * m * (MAX_MINUTES - m) for q, m in zip(probs, out)]
            total = sum(room)
            if abs(gap) < 0.1 or total <= 0:
                break
            out = [min(max(m + gap * r / total / max(q, 1e-3), 0.5), MAX_MINUTES)
                   for m, r, q in zip(out, room, probs)]
    return out


def project_game(tg: TeamGame, ctx: Context, minutes: list[float] | None = None) -> list[dict[str, float]]:
    """Each player's expected box score for this game (same order as tg.players)."""
    mins = project_minutes(tg, ctx) if minutes is None else minutes
    rates = []
    for p in tg.players:
        r = p.rate.copy()
        if "opponent" in ctx.use:
            r *= np.power(np.maximum(tg.opp_factor, 1e-3), ctx.opp)
            r *= tg.pace ** ctx.pace
        if "lines" in ctx.use and tg.total_ratio is not None:
            r *= tg.total_ratio ** ctx.line_total
        if "defenders" in ctx.use and tg.opp_lineup is not None:
            r *= np.power(np.maximum(opponent_lineup(tg), 1e-3), ctx.opp_lineup)
        rates.append(r)
    mults = [np.ones(len(RATES)) for _ in tg.players]
    if "usage" in ctx.use and tg.players:
        probs = [p.prob for p in tg.players]
        total_min = sum(q * m for q, m in zip(probs, mins))
        produced = sum(q * m * r for q, m, r in zip(probs, mins, rates)) / max(total_min, 1e-9)
        gap = ctx.absorb * np.clip(reference_rate(tg) / np.maximum(produced, 1e-9) - 1.0, -0.5, 1.0)
        if USAGE_POWER:
            # Shares of the gap grow with each player's rate relative to the lineup's; the
            # minute-weighted mean weight is 1, so the team total is unchanged.
            w = [np.power(np.maximum(r, 1e-9) / np.maximum(produced, 1e-9), USAGE_POWER) for r in rates]
            norm = sum(q * m * r * wi for q, m, r, wi in zip(probs, mins, rates, w)) / np.maximum(
                sum(q * m * r for q, m, r in zip(probs, mins, rates)), 1e-9)
            mults = [1.0 + gap * wi / np.maximum(norm, 1e-9) for wi in w]
        else:
            mults = [1.0 + gap for _ in tg.players]
    out = []
    for p, m, r, mult in zip(tg.players, mins, rates, mults):
        pct = p.pct.copy()
        if "usage" in ctx.use:
            pct[0] *= 1.0 - ctx.efficiency * (mult[IDX["FGA"]] - 1.0)
        if "defenders" in ctx.use and tg.opp_lineup is not None:
            pct[0] *= 1.0 + ctx.rim * (1.0 - tg.opp_lineup[IDX["BLK"]])  # their shot blockers out: easier finishes
        out.append(box_score(m, r * mult, pct))
    return out


# --- Fitting ---

def _lstsq(x: list[list[float]], y: list[float]) -> np.ndarray:
    a, b = np.array(x), np.array(y)
    return np.linalg.lstsq(a, b, rcond=None)[0]


def fit_context(games: list[TeamGame], use: Iterable[str] | None = None) -> Context:
    """Fit every effect on `games` (training seasons only)."""
    ctx = Context()
    if use is not None:
        ctx.use = set(use)
    players = [(tg, p) for tg in games for p in tg.players if p.actual]
    # Ramp and back-to-back: minute multipliers relative to ordinary games.
    ratio = lambda ps: sum(p.actual["MIN"] for _, p in ps) / max(sum(p.u for _, p in ps), 1e-9)
    normal = ratio([(tg, p) for tg, p in players if not p.ramp and not tg.b2b])
    ctx.ramp = [min(ratio([x for x in players if x[1].ramp == k]) / normal, 1.1) if any(x[1].ramp == k for x in players)
                else 1.0 for k in range(1, RAMP_GAMES + 1)]
    regulars = [(tg, p) for tg, p in players if p.u >= 24 and not p.ramp]
    ctx.b2b = ratio([x for x in regulars if x[0].b2b]) / ratio([x for x in regulars if not x[0].b2b])
    # Minutes absorption and blowouts, by role size.
    rows: dict[int, tuple[list, list]] = defaultdict(lambda: ([], []))
    for tg, p in players:
        base = p.u * (ctx.ramp[p.ramp - 1] if p.ramp else 1.0) * (ctx.b2b if tg.b2b and p.u >= 24 else 1.0)
        same = tg.vac.get(p.group, 0.0) if p.group != "*" else 0.0
        other = sum(tg.vac.values()) - same
        blow = max(abs(game_margin(tg, ctx)) - BLOWOUT_START, 0.0) * (p.u - 24.0) / 12.0
        x, y = rows[min_bin(p.u)]
        x.append([1.0, same, other, blow] + ([p.replaces] if "replacement" in ctx.use else []))
        y.append(p.actual["MIN"] - base)
    ctx.minutes = {b: _lstsq(x, y) for b, (x, y) in rows.items() if len(y) > 50}
    # Usage, opponent, pace and the line's total: per team-game, per stat, the log of
    # (actual team total / what the players produce at their usual rates in their actual minutes).
    n = len(RATES)
    xs: dict[int, list] = defaultdict(list)
    ys: dict[int, list] = defaultdict(list)
    eff_x, eff_y = [], []
    for tg in games:
        ps = [p for p in tg.players if p.actual]
        if len(ps) < 5:
            continue
        mins = np.array([p.actual["MIN"] for p in ps])
        rate = np.array([p.rate for p in ps])
        produced = (mins[:, None] * rate).sum(0)
        actual = np.array([sum(p.raw[k] for p in ps) for k in RATES])
        gap = np.clip(reference_rate(tg) / np.maximum(produced / mins.sum(), 1e-9) - 1.0, -0.5, 1.0)
        tr = math.log(tg.total_ratio) if tg.total_ratio else 0.0
        ol = np.log(np.maximum(opponent_lineup(tg), 1e-3))
        for k in range(n):
            if produced[k] > 0.5 and actual[k] > 0:
                xs[k].append([gap[k], math.log(max(tg.opp_factor[k], 1e-3)), math.log(max(tg.pace, 1e-3)), tr, ol[k]])
                ys[k].append(math.log(actual[k] / produced[k]))
        fga = sum(p.raw["FGA"] for p in ps)
        exp_fgm = sum(p.raw["FGA"] * p.pct[0] for p in ps)
        if fga > 20 and exp_fgm > 0:
            eff_x.append([gap[IDX["FGA"]], (1.0 - tg.opp_lineup[IDX["BLK"]]) if tg.opp_lineup is not None else 0.0])
            eff_y.append(sum(p.raw["FGM"] for p in ps) / exp_fgm - 1.0)
    for k in range(n):
        if len(ys[k]) > 100:
            x = np.array(xs[k])
            y = np.array(ys[k])
            coef = np.linalg.lstsq(np.c_[np.ones(len(y)), x], y, rcond=None)[0]
            ctx.absorb[k], ctx.opp[k], ctx.pace[k], ctx.line_total[k] = (
                min(max(coef[1], 0.0), 1.0), min(max(coef[2], 0.0), 1.5), min(max(coef[3], 0.0), 2.0),
                min(max(coef[4], 0.0), 2.0))
            if RATES[k] in COUNTERPART:
                ctx.opp_lineup[k] = min(max(coef[5], 0.0), 1.5)
    if eff_x:
        x, y = np.array(eff_x), np.array(eff_y)
        coef = np.linalg.lstsq(np.c_[np.ones(len(y)), x], y, rcond=None)[0]
        absorb = ctx.absorb[IDX["FGA"]]
        ctx.efficiency = min(max(-coef[1] / max(absorb, 1e-3), 0.0), 0.5) if absorb > 0 else 0.0
        ctx.rim = min(max(coef[2], 0.0), 0.3)
    return ctx


# --- Evaluation ---

@dataclass
class ContextResult:
    n_games: int
    n_weeks: int
    game_rmse: dict[str, dict[str, float]]
    week_rmse: dict[str, dict[str, float]]
    game_sd: dict[str, float]
    week_sd: dict[str, float]

    def score(self, method: str, weekly: bool = False) -> float:
        err, sd = (self.week_rmse, self.week_sd) if weekly else (self.game_rmse, self.game_sd)
        return sum(err[method][c] / sd[c] for c in NINE_CAT) / len(NINE_CAT)

    def table(self, base: str = "blend") -> str:
        cols = [*NINE_CAT, "FPTS", "MIN"]
        out = [f"RMSE per game ({self.n_games} player-games) and per week ({self.n_weeks} player-weeks)",
               "  " + f"{'':<22}" + "".join(f"{c:>7}" for c in cols) + f"{'9-cat':>8}{'vs ' + base:>10}{'week 9-cat':>12}{'vs ' + base:>10}"]
        for m in self.game_rmse:
            g, w = self.score(m), self.score(m, True)
            out.append("  " + f"{m:<22}" + "".join(f"{self.game_rmse[m][c]:7.3f}" for c in cols)
                       + f"{g:8.4f}{(1 - g / self.score(base)) * 100:+9.1f}%{w:12.4f}{(1 - w / self.score(base, True)) * 100:+9.1f}%")
        return "\n".join(out)


def evaluate(games: list[TeamGame], methods: dict[str, Context | str], first_day: tuple[int, int] = (11, 1)
             ) -> ContextResult:
    """RMSE per game and per week (sum of each game's projection) for each method: a fitted
    Context, "core" (usual minutes and rates, no context) or "blend" (the old production model)."""
    errs: dict[str, dict[str, list[float]]] = {m: defaultdict(list) for m in methods}
    actual_vals: dict[str, list[float]] = defaultdict(list)
    weeks: dict[tuple, dict] = {}
    core = Context(use=set())
    for tg in games:
        if tg.day < date(tg.season, *first_day):
            continue
        ps = [p for p in tg.players if p.actual]
        if not ps or any(getattr(p, "blend", None) is None for p in ps):
            ps = [p for p in ps if getattr(p, "blend", None) is not None]
        if not ps:
            continue
        sub = TeamGame(**{**tg.__dict__, "players": tg.players})
        projs: dict[str, dict[int, dict]] = {}
        for name, method in methods.items():
            if method == "blend":
                projs[name] = {p.pid: p.blend for p in ps}
            else:
                ctx = core if method == "core" else method
                lines = project_game(sub, ctx)
                projs[name] = {p.pid: line for p, line in zip(tg.players, lines)}
        for p in ps:
            act = category_values(p.actual)
            for c, v in act.items():
                actual_vals[c].append(v)
            wk = weeks.setdefault((p.pid, tg.day.isocalendar()[:2]),
                                  {"actual": defaultdict(float), "proj": {m: defaultdict(float) for m in methods}})
            for k, v in p.actual.items():
                wk["actual"][k] += v
            for name in methods:
                line = projs[name][p.pid]
                pv = category_values(line)
                for c, v in act.items():
                    errs[name][c].append((pv[c] - v) ** 2)
                for k, v in line.items():
                    wk["proj"][name][k] += v
    week_errs: dict[str, dict[str, list[float]]] = {m: defaultdict(list) for m in methods}
    week_vals: dict[str, list[float]] = defaultdict(list)
    for w in weeks.values():
        act = category_values(w["actual"])
        for c, v in act.items():
            week_vals[c].append(v)
        for name in methods:
            pv = category_values(w["proj"][name])
            for c, v in act.items():
                week_errs[name][c].append((pv[c] - v) ** 2)

    def sd(xs):
        mu = sum(xs) / len(xs)
        return math.sqrt(sum((x - mu) ** 2 for x in xs) / len(xs)) or 1.0

    return ContextResult(
        n_games=len(actual_vals["PTS"]), n_weeks=len(weeks),
        game_rmse={m: {c: math.sqrt(sum(v) / len(v)) for c, v in e.items()} for m, e in errs.items()},
        week_rmse={m: {c: math.sqrt(sum(v) / len(v)) for c, v in e.items()} for m, e in week_errs.items()},
        game_sd={c: sd(v) for c, v in actual_vals.items()},
        week_sd={c: sd(v) for c, v in week_vals.items()},
    )
