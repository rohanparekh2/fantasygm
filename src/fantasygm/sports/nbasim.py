"""Simulating a basketball player's week, game by game, from projected box scores.

What the residuals of the projection model say (fit on a held-out season, see the M5 notes in
docs/model-plan.md):

- **Minutes carry most of the randomness.** Given a player's actual minutes, his counting stats
  are almost exactly Poisson (variance / mean 0.9-1.2), and his makes are binomial given his
  attempts (no extra hot-hand spread). Free throws come in pairs, so their attempts vary twice
  as much. Minutes themselves miss the projection by about 6 minutes a game whatever the role:
  15% for a 36-minute starter, over 50% for a 10-minute backup.
- **A little of the miss lasts all week** (a role change, a slump): about 8% of the minutes
  spread and 4% of the per-minute production spread is shared by a player's games in a week.

So each simulated game draws minutes (gamma, around the projection times a weekly factor), then
Poisson counts at the projected per-minute rates (times a weekly factor), then binomial makes.
Points, double-doubles and triple-doubles follow from each game's draws, so they're consistent
with the categories.
"""

from __future__ import annotations

from typing import Iterable, Mapping

import numpy as np

# Spread of a game's minutes around the projection, by projected minutes (fit on residuals).
MINUTES_SD = ((5.0, 5.0), (10.0, 6.2), (20.0, 6.5), (28.0, 5.7), (36.0, 5.3), (44.0, 5.0))
WEEK_MINUTES_SD = 0.078  # weekly minutes factor (lognormal sd)
WEEK_RATE_SD = 0.066  # weekly per-minute production factor
THREE_PCT_DEFAULT = 0.36  # for projections without 3-point attempts
DOUBLE_STATS = ("PTS", "REB", "AST", "STL", "BLK")
# Whether a regular plays (2022-2025 game logs; players who played their team's last two games,
# 20+ minutes each). Absences cluster: injuries last, so after a missed game he plays the next one
# only about half the time. (Not a back-to-back, second night of one.)
PLAY_FIRST = (0.946, 0.896)  # his team's next game
PLAY_AFTER_PLAYED = (0.935, 0.892)
PLAY_AFTER_MISSED = ((0.572, 0.52), (0.477, 0.435), (0.423, 0.385))  # 2nd, 3rd, 4th+ game ahead


def play_chances(ahead: int, back_to_back: bool) -> dict[str, float]:
    """A game's chance of playing, `ahead` games from now (1 = the next), for a regular healthy
    now: "P_PLAY" if he played the game before (or it's the next one), "P_RETURN" if he missed it."""
    b = 1 if back_to_back else 0
    if ahead <= 1:
        return {"P_PLAY": PLAY_FIRST[b], "P_RETURN": PLAY_FIRST[b]}
    return {"P_PLAY": PLAY_AFTER_PLAYED[b], "P_RETURN": PLAY_AFTER_MISSED[min(ahead, 4) - 2][b]}


def minutes_sd(m: float) -> float:
    pts = MINUTES_SD
    if m <= pts[0][0]:
        return pts[0][1]
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        if m <= x1:
            return y0 + (y1 - y0) * (m - x0) / (x1 - x0)
    return pts[-1][1]


def _gamma(rng: np.random.Generator, mean: np.ndarray, sd: float) -> np.ndarray:
    mean = np.maximum(mean, 1e-6)
    shape = (mean / sd) ** 2
    return rng.gamma(shape, mean / shape)


def sample_week(
    rng: np.random.Generator,
    games: Iterable[Mapping[str, float]],
    n: int,
    points: Mapping[str, float] | None = None,
    weekly: bool = True,
    per_game: list | None = None,
) -> dict[str, np.ndarray]:
    """Totals over the player's games (one projected box score each, in order), n simulations.
    A game's "P_PLAY" (default 1) is the chance he plays it if he played the game before, and
    "P_RETURN" (default P_PLAY) if he missed it; its other stats are his line if he plays.

    Returns FGM, FGA, FTM, FTA, 3PM, 3PA, PTS, REB, OREB, DREB, AST, STL, BLK, TO, DD, TD, MIN,
    and FPTS when `points` (stat -> points, including DD and TD bonuses) is given. `weekly=False`
    leaves out the week-long factors (for one game's own spread). Pass a list as `per_game` to get
    each game's own simulated line appended to it (same draws as the totals).
    """
    games = [g for g in games if g]
    keys = ("FGM", "FGA", "FTM", "FTA", "3PM", "3PA", "PTS", "REB", "OREB", "DREB", "AST", "STL", "BLK", "TO",
            "DD", "TD", "MIN")
    out = {k: np.zeros(n) for k in keys}
    if not games:
        if points is not None:
            out["FPTS"] = np.zeros(n)
        return out
    if weekly:
        week_min = np.exp(rng.normal(-WEEK_MINUTES_SD ** 2 / 2, WEEK_MINUTES_SD, n))
        week_rate = np.exp(rng.normal(-WEEK_RATE_SD ** 2 / 2, WEEK_RATE_SD, n))
    else:
        week_min = week_rate = np.ones(n)
    fpts = np.zeros(n)
    played_last = np.ones(n, dtype=bool)
    for g in games:
        proj_min = g.get("MIN") or 30.0
        mins = _gamma(rng, proj_min * week_min, minutes_sd(proj_min))
        scale = mins / proj_min * week_rate  # this game's minutes and form, relative to the projection

        def count(mean: float) -> np.ndarray:
            return rng.poisson(np.maximum(mean, 0.0) * scale).astype(float)

        fga, fgm = g.get("FGA", 0.0), g.get("FGM", 0.0)
        tpm = g.get("3PM", 0.0)
        tpa = g.get("3PA") or (tpm / THREE_PCT_DEFAULT if tpm else 0.0)
        tpa = min(tpa, fga)
        two_a, two_m = max(fga - tpa, 0.0), max(fgm - tpm, 0.0)
        p2 = min(two_m / two_a, 1.0) if two_a > 0 else 0.0
        p3 = min(tpm / tpa, 1.0) if tpa > 0 else 0.0
        a2, a3 = count(two_a), count(tpa)
        fta_mean, ftm_mean = g.get("FTA", 0.0), g.get("FTM", 0.0)
        a_ft = 2.0 * count(fta_mean / 2.0)  # free throws come in pairs
        pft = min(ftm_mean / fta_mean, 1.0) if fta_mean > 0 else 0.0
        m2, m3 = rng.binomial(a2.astype(np.int64), p2), rng.binomial(a3.astype(np.int64), p3)
        m_ft = rng.binomial(a_ft.astype(np.int64), pft)
        if "OREB" in g and "DREB" in g:
            oreb, dreb = count(g["OREB"]), count(g["DREB"])
        else:
            oreb, dreb = np.zeros(n), count(g.get("REB", 0.0))
        scale_pts, implied = _points_scale(g)
        pts = (2 * m2 + 3 * m3 + m_ft) * scale_pts if implied > 0 else 2.0 * count(g.get("PTS", 0.0) / 2.0)
        line = {
            "FGM": m2 + m3, "FGA": a2 + a3, "FTM": m_ft, "FTA": a_ft, "3PM": m3, "3PA": a3, "PTS": pts,
            "OREB": oreb, "DREB": dreb, "REB": oreb + dreb,
            "AST": count(g.get("AST", 0.0)), "STL": count(g.get("STL", 0.0)),
            "BLK": count(g.get("BLK", 0.0)), "TO": count(g.get("TO", 0.0)), "MIN": mins,
        }
        if "P_PLAY" in g:  # he might sit this one: a zero line
            q = np.where(played_last, g["P_PLAY"], g.get("P_RETURN", g["P_PLAY"]))
            played_last = rng.random(n) < q
            line = {k: v * played_last for k, v in line.items()}
        tens = sum((line[s] >= 10).astype(float) for s in DOUBLE_STATS)
        line["DD"] = (tens >= 2).astype(float)
        line["TD"] = (tens >= 3).astype(float)
        for k in keys:
            out[k] += line[k]
        if points is not None:
            game_pts = sum(pts * line[k] for k, pts in points.items() if k in line)
            fpts += game_pts
            line["FPTS"] = game_pts
        if per_game is not None:
            per_game.append(line)
    if points is not None:
        out["FPTS"] = fpts
    return out


def _points_scale(g: Mapping[str, float]) -> tuple[float, float]:
    """Points come from the made shots; if the projection's PTS disagrees with 2*FGM + 3PM + FTM
    (a platform's own projections), scale them to its PTS. Returns (scale, implied points)."""
    implied = 2 * g.get("FGM", 0.0) + g.get("3PM", 0.0) + g.get("FTM", 0.0)
    if implied <= 0:
        return 1.0, 0.0
    return (g["PTS"] / implied if g.get("PTS") is not None else 1.0), implied


def expected_points(game: Mapping[str, float], points: Mapping[str, float]) -> float:
    """A projected game's fantasy points (without DD/TD bonuses, which need the joint draws)."""
    return sum(pts * game.get(k, 0.0) for k, pts in points.items() if k not in ("DD", "TD"))


def _parts(g: Mapping[str, float]) -> dict[str, float]:
    """Variance of one game's stats given its minutes (the Poisson and binomial part), as
    `sample_week` draws them, plus the squared relative spread of the game's minutes ("_c2")."""
    fga, fgm, tpm = g.get("FGA", 0.0), g.get("FGM", 0.0), g.get("3PM", 0.0)
    fta, ftm = g.get("FTA", 0.0), g.get("FTM", 0.0)
    pft = min(ftm / fta, 1.0) if fta > 0 else 0.0
    two_m = max(fgm - tpm, 0.0)
    ft_var = ftm * (1 + pft)  # makes from paired attempts: mean p*mu, variance p*(1+p)*mu
    proj_min = g.get("MIN") or 30.0
    out = {k: max(g.get(k, 0.0), 0.0) for k in ("FGM", "FGA", "3PM", "3PA", "REB", "OREB", "DREB", "AST", "STL",
                                                 "BLK", "TO")}
    scale_pts, implied = _points_scale(g)
    pts_var = (4 * two_m + 9 * tpm + ft_var) * scale_pts ** 2 if implied > 0 else 2 * g.get("PTS", 0.0)
    out.update({"FTA": 2 * fta, "FTM": ft_var, "PTS": pts_var, "MIN": 0.0,
                "_c2": (minutes_sd(proj_min) / proj_min) ** 2})
    return out


def _mean(g: Mapping[str, float], stat: str) -> float:
    """A projected game's expected stat, as `sample_week` draws it."""
    if stat == "PTS":
        scale, implied = _points_scale(g)
        return implied * scale if implied > 0 else g.get("PTS", 0.0)
    if stat == "REB" and "REB" not in g:
        return g.get("OREB", 0.0) + g.get("DREB", 0.0)
    return g.get(stat, 0.0)


def play_marginals(games: list[Mapping[str, float]]) -> tuple[list[float], np.ndarray]:
    """Each game's chance he plays, and the covariance of the played indicators (the chain in
    `sample_week`)."""
    k = len(games)
    a = [g.get("P_PLAY", 1.0) for g in games]
    r = [g.get("P_RETURN", g.get("P_PLAY", 1.0)) for g in games]
    m, prev = [], 1.0
    for i in range(k):
        prev = prev * a[i] + (1 - prev) * r[i]
        m.append(prev)
    cov = np.zeros((k, k))
    for i in range(k):
        cov[i, i] = m[i] * (1 - m[i])
        cond = 1.0  # P(plays game j | plays game i)
        for j in range(i + 1, k):
            cond = cond * a[j] + (1 - cond) * r[j]
            cov[i, j] = cov[j, i] = m[i] * (cond - m[j])
    return m, cov


def week_moments(games: Iterable[Mapping[str, float]], stats: Iterable[str]) -> dict[str, tuple[float, float]]:
    """Mean and variance of each stat's weekly total over these games, matching `sample_week`:
    per-game counting luck, per-game minutes spread, whether he plays (absences cluster), and
    the week-long factors shared by all the games."""
    games = [g for g in games if g]
    shared = WEEK_MINUTES_SD ** 2 + WEEK_RATE_SD ** 2
    parts = [_parts(g) for g in games]
    m, cov = play_marginals(games)
    out = {}
    for s in stats:
        mu = np.array([_mean(g, s) for g in games])
        given = np.array([p.get(s, x) + x ** 2 * p["_c2"] for p, x in zip(parts, mu)])  # if he plays
        mean = float(np.dot(m, mu))
        var = float(np.dot(m, given) + mu @ cov @ mu)
        out[s] = (mean, var + mean ** 2 * shared)
    return out


JOINT = ("FPTS", "DD", "TD")  # need a game's stats jointly: moments by simulation
JOINT_SIMS = 4000
_joint_cache: dict[tuple, dict[str, tuple[float, float]]] = {}


def joint_moments(game: Mapping[str, float], points: Mapping[str, float] | None) -> dict[str, tuple[float, float]]:
    """Mean and variance of one game's fantasy points, double-double and triple-double (without
    the weekly factors), by simulating it. Cached: the same projection gives the same answer."""
    key = (tuple(sorted(game.items())), tuple(sorted((points or {}).items())))
    if key not in _joint_cache:
        if len(_joint_cache) > 20000:
            _joint_cache.clear()
        d = sample_week(np.random.default_rng(0), [game], JOINT_SIMS, points or {}, weekly=False)
        _joint_cache[key] = {k: (float(d[k].mean()), float(d[k].var())) for k in JOINT}
    return _joint_cache[key]


def game_parts(game: Mapping[str, float], stats: Iterable[str],
               points: Mapping[str, float] | None = None) -> dict[str, tuple[float, float]]:
    """One projected game's mean and variance of each stat if he plays it, without the week-long
    factors. FPTS needs `points`."""
    p = _parts(game)
    out = {}
    for s in stats:
        if s in JOINT:
            mu, v = joint_moments(game, points)[s]
        else:
            mu = _mean(game, s)
            v = p.get(s, mu) + mu ** 2 * p["_c2"]
        out[s] = (mu, v)
    return out


def game_moments(game: Mapping[str, float], games: float, stats: Iterable[str],
                 points: Mapping[str, float] | None = None) -> dict[str, tuple[float, float]]:
    """Mean and variance of weekly totals over `games` copies of one projected game he plays
    (games may be fractional: a typical week's average). FPTS needs `points`."""
    shared = WEEK_MINUTES_SD ** 2 + WEEK_RATE_SD ** 2
    return {s: (mu * games, games * v + (mu * games) ** 2 * shared)
            for s, (mu, v) in game_parts(game, stats, points).items()}


def typical_week(game: Mapping[str, float], games: float, stats: Iterable[str],
                 points: Mapping[str, float] | None = None,
                 chances: Mapping[str, float] | None = None) -> dict[str, tuple[float, float]]:
    """Mean and variance of weekly totals over `games` copies of one projected game, each played
    with `chances` ("P_PLAY", "P_RETURN" as in `sample_week`; None: he plays them all). Missing
    games, which cluster, take whole games' production away: far more spread in points or
    rebounds than in steals. A fractional `games` (a typical week's average) interpolates
    between the whole counts on either side."""
    parts = game_parts(game, stats, points)
    shared = WEEK_MINUTES_SD ** 2 + WEEK_RATE_SD ** 2

    def whole(k: int) -> dict[str, tuple[float, float]]:
        played, together = _played(k, chances)
        return {s: (mu * played, v * played + mu * mu * together + (mu * played) ** 2 * shared)
                for s, (mu, v) in parts.items()}

    lo = int(games)
    frac = games - lo
    low = whole(lo)
    if frac <= 0:
        return low
    high = whole(lo + 1)
    return {s: ((1 - frac) * low[s][0] + frac * high[s][0], (1 - frac) * low[s][1] + frac * high[s][1])
            for s in parts}


_played_cache: dict[tuple, tuple[float, float]] = {}


def _played(k: int, chances: Mapping[str, float] | None) -> tuple[float, float]:
    """Expected games played out of k, and the sum of the played indicators' covariances."""
    if k <= 0:
        return 0.0, 0.0
    if not chances:
        return float(k), 0.0
    key = (k, chances.get("P_PLAY"), chances.get("P_RETURN"))
    if key not in _played_cache:
        m, cov = play_marginals([dict(chances)] * k)
        _played_cache[key] = (float(sum(m)), float(cov.sum()))
    return _played_cache[key]
