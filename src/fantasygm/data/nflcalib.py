"""Are simulated football matchup win probabilities right? Synthetic weeks from real games.

Each week of a test season, random starting lineups (QB, 2 RB, 2 WR, TE, FLEX, K, DST) are drawn
from players the model projected as starters, paired off, and decided by the points they
actually scored. Projections are the realistic backtest's (made before kickoff from the
injury report; a player who then sat scores zero). Each simulation method gives the chance the
first lineup wins; scored by Brier score and calibration, as in fantasygm.data.nbacalib.
"""

from __future__ import annotations

import math
import zlib
from collections import defaultdict
from typing import Callable, Iterable

import numpy as np

from fantasygm.sports import nflsim

LINEUP = ("QB", "RB", "RB", "WR", "WR", "TE", "FLEX", "K", "DST")
STARTER = {"QB": 12.0, "RB": 6.0, "WR": 6.0, "TE": 4.0, "K": 5.0, "DST": 0.0}  # projected points
OLD_CV = {"QB": 0.35, "RB": 0.50, "WR": 0.55, "TE": 0.60, "K": 0.45, "DST": 0.70}  # before M6
SIMS = 4000

# A record: (season, week, team, player id, position, actual, projected).
# A method: (generator, records, opponents, n) -> player id -> n simulated points, all from one
# simulated NFL week (so shared shocks span both lineups).
Method = Callable[[np.random.Generator, list[tuple], dict, int], dict[str, np.ndarray]]


def old_method(rng: np.random.Generator, records: list[tuple], opponents: dict, n: int) -> dict[str, np.ndarray]:
    """Independent normal draws, spread a fixed fraction of the projection."""
    return {r[3]: r[6] + max(abs(r[6]) * OLD_CV[r[4]], 1.0) * rng.standard_normal(n) for r in records}


def _new(correlated: bool) -> Method:
    def method(rng: np.random.Generator, records: list[tuple], opponents: dict, n: int) -> dict[str, np.ndarray]:
        base = int(rng.integers(1 << 62))

        def stream(name: str) -> np.random.Generator:
            return np.random.default_rng([base, zlib.crc32(name.encode())])

        info = {r[3]: (r[4], r[2] if correlated else None,
                       opponents.get((r[0], r[1], r[2])) if correlated else None) for r in records}
        lat = nflsim.latents(n, info, stream)
        return {r[3]: nflsim.points(r[4], r[6], lat[r[3]]) for r in records}
    return method


new_independent = _new(False)
new_correlated = _new(True)


def draw_lineup(rng: np.random.Generator, pool: dict[str, list[tuple]], taken: set) -> list[tuple] | None:
    out = []
    for slot in LINEUP:
        cands = [r for pos in (("RB", "WR", "TE") if slot == "FLEX" else (slot,)) for r in pool.get(pos, [])
                 if r[3] not in taken]
        if not cands:
            return None
        r = cands[int(rng.integers(len(cands)))]
        taken.add(r[3])
        out.append(r)
    return out


def calibrate(records: Iterable[tuple], opponents: dict, methods: dict[str, Method], matchups_per_week: int = 60,
              seed: int = 0) -> str:
    """Brier score, log loss and calibration of each method's chance that lineup A beats B."""
    rng = np.random.default_rng(seed)
    weeks: dict[tuple, dict[str, list[tuple]]] = defaultdict(lambda: defaultdict(list))
    for r in records:
        if r[6] >= STARTER.get(r[4], math.inf) and r[1] <= 17:
            weeks[(r[0], r[1])][r[4]].append(r)
    preds: dict[str, list[float]] = defaultdict(list)
    outcomes: list[float] = []
    for _, pool in sorted(weeks.items()):
        for _ in range(matchups_per_week):
            taken: set = set()
            a, b = draw_lineup(rng, pool, taken), draw_lineup(rng, pool, taken)
            if a is None or b is None:
                break
            diff = sum(r[5] for r in a) - sum(r[5] for r in b)
            outcomes.append(1.0 if diff > 0 else 0.0 if diff < 0 else 0.5)
            seed_m = int(rng.integers(1 << 62))
            for name, method in methods.items():
                draws = method(np.random.default_rng(seed_m), a + b, opponents, SIMS)
                ta, tb = sum(draws[r[3]] for r in a), sum(draws[r[3]] for r in b)
                preds[name].append(float(np.mean(ta > tb) + 0.5 * np.mean(ta == tb)))
    return report(preds, np.array(outcomes))


def report(preds: dict[str, list[float]], y: np.ndarray) -> str:
    out = [f"{len(y)} synthetic matchups (9-man lineups of projected starters)",
           f"  {'':<28}{'Brier':>8}{'log loss':>10}{'worst bin gap':>15}"]
    cal = []
    for name, ps in preds.items():
        p = np.array(ps)
        q = np.clip(p, 0.01, 0.99)
        fav, hit = np.where(p >= 0.5, p, 1 - p), np.where(p >= 0.5, y, 1 - y)
        rows = []
        for lo in (0.5, 0.6, 0.7, 0.8, 0.9):
            mk = (fav >= lo) & (fav < lo + 0.1 if lo < 0.9 else fav <= 1.0)
            if mk.sum() >= 50:
                rows.append((fav[mk].mean(), hit[mk].mean(), int(mk.sum())))
        gap = max((abs(a - b) for a, b, _ in rows), default=0.0)
        out.append(f"  {name:<28}{np.mean((p - y) ** 2):8.4f}{-np.mean(y * np.log(q) + (1 - y) * np.log(1 - q)):10.4f}"
                   f"{gap * 100:13.1f} pts")
        cal.append(f"    {name:<26}" + "  ".join(f"{a:.2f}->{b:.2f}" for a, b, _ in rows))
    return "\n".join(out + ["  calibration (predicted -> how often the favorite actually won):"] + cal)
