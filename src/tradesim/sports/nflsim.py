"""Simulating football players' weeks from projected fantasy points.

What the realistic backtest's misses say (2023-2024 seasons, projections made before kickoff
from the injury report; see docs/model-plan.md, M6):

- **Misses are wide and skewed.** A starting QB projected for 18 misses by about 8 points, a
  7-point RB by more than 6. Outcomes bunch near zero (injuries mid-game, a role that vanished)
  with a long upside tail (touchdowns). So each player's draw comes from the actual distribution
  of misses for his position and projection level (`RESIDUALS`, fit by `fit_residuals`), not a
  normal curve.
- **Teammates and opponents move together.** A QB and his receivers: +0.30. Opposing QBs
  (shootouts): +0.15. A defense against the QB it faces: -0.38. Two receivers on one team are
  about independent (they split the targets their QB's good day brings).

The draws are linked through a Gaussian copula: each NFL team's passing game gets a shock (part
of it shared with its opponent: the game's pace and scoring), its QB follows it, its receivers
lean on it, and the opposing defense leans against it. Each shock comes from a random stream
named for the team or game, so every fantasy team sees the same NFL week (common random numbers).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Iterable

import numpy as np

QUANTILES = np.linspace(0.005, 0.995, 41)
BINS = {"QB": (8.0, 15.0), "RB": (5.0, 10.0, 15.0), "WR": (5.0, 10.0, 15.0), "TE": (5.0, 10.0), "K": (),
        "DST": (5.0,)}
RESIDUALS_FILE = Path(__file__).with_name("nfl_residuals.json")
GAME_SHARE = 0.15  # of a team's passing shock that's the game's (opposing QBs correlate this much)
RECEIVER_LOAD = 0.30  # receivers on their QB's shock (QB-receiver correlation; two receivers: 0.09)
DEFENSE_LOAD = 0.38  # a defense against the opposing QB's shock
FALLBACK_CV = {"QB": 0.45, "RB": 0.85, "WR": 0.85, "TE": 0.85, "K": 0.6, "DST": 0.8}


def _bin(pos: str, mean: float) -> int:
    return sum(mean >= edge for edge in BINS.get(pos, ()))


def fit_residuals(records: Iterable[tuple], min_projection: float = 1.0) -> dict:
    """Per position and projection bin: the mean projection, the spread of misses, and the
    quantiles of the standardized miss. `records`: (position, actual, projected) tuples."""
    groups: dict[tuple[str, int], list[tuple[float, float]]] = {}
    for pos, actual, proj in records:
        if proj >= min_projection and pos in BINS:
            groups.setdefault((pos, _bin(pos, proj)), []).append((actual, proj))
    out: dict = {}
    for (pos, b), rows in sorted(groups.items()):
        if len(rows) < 40:
            continue
        a, m = np.array(rows).T
        r = a - m
        sd = float(r.std())
        out.setdefault(pos, []).append({
            "bin": b, "n": len(rows), "mean": float(m.mean()), "sd": sd,
            "z": [round(float(q), 4) for q in np.quantile((r - r.mean()) / sd, QUANTILES)],
            "bias": float(r.mean()),
        })
    return out


def load_residuals(path: Path = RESIDUALS_FILE) -> dict:
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return {}


RESIDUALS = load_residuals()


def _table(pos: str, residuals: dict) -> list[dict]:
    return residuals.get(pos) or residuals.get({"FB": "RB"}.get(pos, ""), [])


def spread(pos: str, mean: float, residuals: dict | None = None) -> float:
    """Standard deviation of a player's points around his projection."""
    rows = _table(pos, RESIDUALS if residuals is None else residuals)
    if not rows:
        return max(abs(mean) * FALLBACK_CV.get(pos, 0.8), 1.0)
    xs, ys = [r["mean"] for r in rows], [r["sd"] for r in rows]
    return float(np.interp(mean, xs, ys)) if len(rows) > 1 else ys[0]


def _norm_cdf(x: np.ndarray) -> np.ndarray:
    # Abramowitz-Stegun 7.1.26 (error below 1.5e-7); numpy has no erf.
    z = np.abs(x) / math.sqrt(2.0)
    t = 1.0 / (1.0 + 0.3275911 * z)
    poly = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))))
    erf = 1.0 - poly * np.exp(-z * z)
    return 0.5 * (1.0 + np.sign(x) * erf)


def points(pos: str, mean: float, latent: np.ndarray, residuals: dict | None = None) -> np.ndarray:
    """A player's points for each standard-normal `latent` draw: his projection plus a miss from
    his position and projection level's distribution (the latent's quantile in it)."""
    res = RESIDUALS if residuals is None else residuals
    rows = _table(pos, res)
    if not rows:
        return mean + spread(pos, mean, res) * latent
    row = min(rows, key=lambda r: abs(r["bin"] - _bin(pos, mean)))
    z = np.interp(_norm_cdf(latent), QUANTILES, row["z"])
    return mean + spread(pos, mean, res) * z


def loadings(pos: str, team: str | None, opp: str | None) -> dict[str, float]:
    """A player's weights on the shared shocks: each team's passing shock ("team:X") is part its
    own, part its game's ("game:X:Y"). Two players' correlation is the dot product of theirs."""
    if not team:
        return {}

    def qb(t: str, o: str | None) -> dict[str, float]:
        if not o:
            return {f"team:{t}": 1.0}
        return {f"team:{t}": math.sqrt(1 - GAME_SHARE), "game:" + ":".join(sorted((t, o))): math.sqrt(GAME_SHARE)}

    if pos == "QB":
        return qb(team, opp)
    if pos in ("WR", "TE"):
        return {k: RECEIVER_LOAD * v for k, v in qb(team, opp).items()}
    if pos == "DST" and opp:
        return {k: -DEFENSE_LOAD * v for k, v in qb(opp, team).items()}
    return {}


def correlation(a: dict[str, float], b: dict[str, float]) -> float:
    return sum(v * b.get(k, 0.0) for k, v in a.items())


def latents(n: int, positions: dict[str, tuple[str, str | None, str | None]], stream) -> dict[str, np.ndarray]:
    """Correlated standard-normal draws for players: id -> (position, NFL team, opponent).
    `stream(name)` gives a numpy Generator for a named shock (a team's, a game's, a player's)."""
    shocks: dict[str, np.ndarray] = {}
    out = {}
    for pid, (pos, team, opp) in positions.items():
        load = loadings(pos, team, opp)
        z = np.zeros(n)
        for k, v in load.items():
            if k not in shocks:
                shocks[k] = stream("nfl-" + k).standard_normal(n)
            z += v * shocks[k]
        out[pid] = z + math.sqrt(max(1 - sum(v * v for v in load.values()), 0.0)) * stream(pid).standard_normal(n)
    return out
