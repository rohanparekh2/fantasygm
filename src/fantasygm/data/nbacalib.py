"""Are simulated weekly win probabilities right? Synthetic head-to-head weeks from real games.

For each week of a test season, random ten-player fantasy teams are drawn from real players who
played that week, paired off, and every category is decided by what actually happened. Each
method predicts each category's win probability by simulation, from projections made before each
game. A good method has a low Brier score (mean squared error of the probabilities) and is
calibrated: of the categories it calls 70/30, the favorite wins about 70% of the time.

Games played are taken as known (each player's actual games that week), so this measures the
projections and their spread, not who sits out.
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import date
from typing import Callable, Iterable, Mapping

import numpy as np

from fantasygm.data.nbacontext import Context, TeamGame, project_game
from fantasygm.sports.basketball import NINE_CAT
from fantasygm.sports.nbasim import play_chances, sample_week

TEAM_SIZE = 10
MIN_MINUTES = 20.0  # fantasy-relevant players: projected this many minutes a game
SIMS = 400
BINS = [i / 10 for i in range(11)]
# The simulation before M5: guessed game-to-game spread of each stat, as a fraction of its average.
OLD_CV = {"FGA": 0.30, "FTA": 0.60, "3PM": 0.65, "PTS": 0.35, "REB": 0.40, "AST": 0.45, "STL": 0.80, "BLK": 0.90,
          "TO": 0.60}


def actual_line(raw: Mapping[str, float]) -> dict[str, float]:
    return {"FGM": raw["FGM"], "FGA": raw["FGA"], "FTM": raw["FTM"], "FTA": raw["FTA"], "3PM": raw["FG3M"],
            "PTS": raw["PTS"], "REB": raw["REB"], "AST": raw["AST"], "STL": raw["STL"], "BLK": raw["BLK"],
            "TO": raw["TOV"]}


def old_sampler(rng: np.random.Generator, games: list[Mapping[str, float]], n: int) -> dict[str, np.ndarray]:
    """The previous simulation: one per-game average x games, normal spread with fixed CVs."""
    g = len(games)
    avg = {k: sum(x.get(k, 0.0) for x in games) / g for k in ("FGM", "FGA", "FTM", "FTA", "3PM", "PTS", "REB",
                                                              "AST", "STL", "BLK", "TO")}

    def counting(stat: str) -> np.ndarray:
        mean = avg.get(stat, 0.0)
        return np.rint(np.clip(rng.normal(mean * g, mean * OLD_CV.get(stat, 0.5) * math.sqrt(g), n), 0, None))

    out = {}
    for cat in NINE_CAT:
        if cat.is_ratio:
            att = counting(cat.attempts)
            pct = min(max(avg[cat.makes] / avg[cat.attempts], 0.0), 1.0) if avg[cat.attempts] else 0.0
            out[cat.attempts], out[cat.makes] = att, rng.binomial(att.astype(np.int64), pct).astype(float)
        else:
            out[cat.stat] = counting(cat.stat)
    return out


def new_sampler(rng: np.random.Generator, games: list[Mapping[str, float]], n: int) -> dict[str, np.ndarray]:
    return sample_week(rng, games, n)


def all_games_sampler(rng: np.random.Generator, games: list[Mapping[str, float]], n: int) -> dict[str, np.ndarray]:
    """The new sampler, assuming he plays every game."""
    return sample_week(rng, [{k: v for k, v in g.items() if k not in ("P_PLAY", "P_RETURN")} for g in games], n)


@dataclass
class Calibration:
    n: int
    brier: dict[str, float]
    log_loss: dict[str, float]
    bins: dict[str, list[tuple[float, float, int]]]  # method -> (mean predicted, observed, count) per bin
    by_category: dict[str, dict[str, float]] = field(default_factory=dict)  # method -> category -> Brier

    def worst_gap(self, method: str) -> float:
        return max((abs(p - o) for p, o, c in self.bins[method] if c >= 100), default=0.0)

    def summary(self) -> str:
        out = [f"{self.n} category matchups (synthetic weeks, {TEAM_SIZE}-player teams)",
               f"  {'':<26}{'Brier':>8}{'log loss':>10}{'worst bin gap':>15}"]
        for m in self.brier:
            out.append(f"  {m:<26}{self.brier[m]:8.4f}{self.log_loss[m]:10.4f}{self.worst_gap(m) * 100:13.1f} pts")
        out.append("  calibration (predicted -> how often the favorite actually won):")
        for m, bins in self.bins.items():
            out.append(f"    {m:<24}" + "  ".join(f"{p:.2f}->{o:.2f}" for p, o, c in bins if c >= 100))
        out.append("  Brier by category: " + "; ".join(
            f"{m}: " + " ".join(f"{c} {v:.3f}" for c, v in cats.items()) for m, cats in self.by_category.items()))
        return "\n".join(out)


def player_weeks(games: Iterable[TeamGame], ctx: Context, season: int
                 ) -> dict[tuple, list[tuple[dict, dict, dict]]]:
    """(iso week, pid) -> [(model projection, old blend projection, actual box score)] per game."""
    out: dict[tuple, list] = defaultdict(list)
    for tg in games:
        if tg.season != season or tg.day < date(tg.season, 11, 1):
            continue
        for p, line in zip(tg.players, project_game(tg, ctx)):
            blend = getattr(p, "blend", None)
            if p.raw is None or blend is None:
                continue
            out[(tg.day.isocalendar()[:2], p.pid)].append((line, blend, actual_line(p.raw)))
    return out


ZERO = {k: 0.0 for k in ("FGM", "FGA", "FTM", "FTA", "3PM", "PTS", "REB", "AST", "STL", "BLK", "TO")}


def scheduled_weeks(games: Iterable[TeamGame], ctx: Context, season: int, healthy_minutes: float = 20.0
                    ) -> dict[tuple, list[tuple[dict, dict, dict]]]:
    """Like `player_weeks`, but over every game his team plays that week, seen from the week's
    start: players who played the team's last two games before the week (each `healthy_minutes`+).
    A game he missed counts zero; his projection for it is his latest one. Each model line
    carries its chances of playing from `play_chances`; the blend line doesn't (the old simulation assumed
    every game is played)."""
    by_team: dict[str, list[TeamGame]] = defaultdict(list)
    for tg in sorted(games, key=lambda g: g.day):
        if tg.season == season:
            by_team[tg.team].append(tg)
    out: dict[tuple, list] = defaultdict(list)
    for team, tgs in by_team.items():
        last: dict[int, tuple[dict, dict]] = {}  # pid -> latest (model, blend) projection
        recent: list[dict[int, float]] = []  # minutes by pid, the team's latest games
        weeks: dict[tuple, list[TeamGame]] = defaultdict(list)
        for tg in tgs:
            weeks[tg.day.isocalendar()[:2]].append(tg)
        for wk, wgames in sorted(weeks.items()):
            start_ok = wgames[0].day >= date(season, 11, 1) and len(recent) >= 2
            healthy = ({pid for pid, m in recent[-1].items() if m >= healthy_minutes and
                        recent[-2].get(pid, 0.0) >= healthy_minutes} if start_ok else set())
            healthy &= set(last)
            for k, tg in enumerate(wgames, 1):
                lines = dict(zip((p.pid for p in tg.players), project_game(tg, ctx)))
                played = {p.pid: p for p in tg.players}
                for pid in healthy:
                    p = played.get(pid)
                    model = dict(lines[pid]) if p is not None else dict(last[pid][0])
                    blend = getattr(p, "blend", None) if p is not None else None
                    blend = blend or last[pid][1]
                    model.update(play_chances(k, tg.b2b))
                    actual = actual_line(p.raw) if p is not None and p.raw is not None else dict(ZERO)
                    out[(wk, pid)].append((model, blend, actual))
                for p in tg.players:
                    if getattr(p, "blend", None) is not None:
                        last[p.pid] = (dict(lines[p.pid]), p.blend)
                recent.append({p.pid: (p.raw or {}).get("MIN", 0.0) for p in tg.players})
    return out


def calibrate(
    weeks: dict[tuple, list[tuple[dict, dict, dict]]],
    methods: dict[str, tuple[int, Callable]],  # name -> (0: model projection, 1: blend; sampler)
    matchups_per_week: int = 40,
    seed: int = 0,
) -> Calibration:
    rng = np.random.default_rng(seed)
    by_week: dict[tuple, list] = defaultdict(list)
    for (wk, pid), gs in weeks.items():
        if sum(g[0].get("MIN", 0.0) for g in gs) / len(gs) >= MIN_MINUTES:  # projected minutes
            by_week[wk].append(pid)
    preds: dict[str, list[float]] = defaultdict(list)
    cats_pred: dict[str, dict[str, list[tuple[float, float]]]] = {m: defaultdict(list) for m in methods}
    outcomes: list[float] = []
    for wk, pool in sorted(by_week.items()):
        if len(pool) < 2 * TEAM_SIZE:
            continue
        for _ in range(matchups_per_week):
            picks = rng.choice(len(pool), 2 * TEAM_SIZE, replace=False)
            teams = [[pool[i] for i in picks[:TEAM_SIZE]], [pool[i] for i in picks[TEAM_SIZE:]]]
            actual = [defaultdict(float), defaultdict(float)]
            for t, team in enumerate(teams):
                for pid in team:
                    for _, _, a in weeks[(wk, pid)]:
                        for k, v in a.items():
                            actual[t][k] += v
            sims = {}
            for name, (which, sampler) in methods.items():
                tot = [defaultdict(lambda: np.zeros(SIMS)), defaultdict(lambda: np.zeros(SIMS))]
                for t, team in enumerate(teams):
                    for pid in team:
                        draws = sampler(rng, [g[which] for g in weeks[(wk, pid)]], SIMS)
                        for k, v in draws.items():
                            tot[t][k] = tot[t][k] + v
                sims[name] = tot
            for cat in NINE_CAT:
                def value(s):
                    if cat.is_ratio:
                        a = np.asarray(s[cat.attempts], dtype=float)
                        return np.where(a > 0, np.asarray(s[cat.makes], dtype=float) / np.maximum(a, 1e-9), 0.0)
                    return np.asarray(s[cat.stat], dtype=float)
                diff = value(actual[0]) - value(actual[1])
                diff = diff if cat.higher_is_better else -diff
                won = 1.0 if diff > 0 else 0.0 if diff < 0 else 0.5
                outcomes.append(won)
                for name in methods:
                    d = value(sims[name][0]) - value(sims[name][1])
                    d = d if cat.higher_is_better else -d
                    p = float(np.mean(d > 0) + 0.5 * np.mean(d == 0))
                    preds[name].append(p)
                    cats_pred[name][cat.stat].append((p, won))
    y = np.array(outcomes)
    brier, logloss, bins, by_cat = {}, {}, {}, {}
    for name, ps in preds.items():
        p = np.array(ps)
        brier[name] = float(np.mean((p - y) ** 2))
        q = np.clip(p, 0.01, 0.99)
        logloss[name] = float(-np.mean(y * np.log(q) + (1 - y) * np.log(1 - q)))
        # Fold to the favorite's side so each bin reads "predicted favorite wins x% -> observed".
        fav = np.where(p >= 0.5, p, 1 - p)
        hit = np.where(p >= 0.5, y, 1 - y)
        rows = []
        for lo, hi in zip(BINS[5:], BINS[6:]):
            mk = (fav >= lo) & ((fav < hi) | (hi == 1.0))
            if mk.sum():
                rows.append((float(fav[mk].mean()), float(hit[mk].mean()), int(mk.sum())))
        bins[name] = rows
        by_cat[name] = {c: float(np.mean([(pp - w) ** 2 for pp, w in v])) for c, v in cats_pred[name].items()}
    return Calibration(len(outcomes), brier, logloss, bins, by_cat)
