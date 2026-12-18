"""How likely an NFL player on the injury report is to play, and how big his role is if he does.

Learned from nflverse injury reports joined with snap counts: for every
(game status, last practice) combination and position group, the share of
players who played, and their offensive snap share relative to their normal
one (their median over their previous few games). Sparse cells are shrunk
toward the status-level rate, which is shrunk toward the overall rate.

The same is learned for the team's next few games (`chance_ahead`): a player listed Out, or
Questionable without practicing, often misses the next game too. Without this, a player hurt now
would count as fully healthy from next week on, however he was listed.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from statistics import median
from typing import Iterable

SHRINK = 20.0  # pseudo-observations pulling a cell toward its parent
NORMAL_GAMES = 4  # games that define a player's normal snap share
MIN_NORMAL = 0.25  # fit only on players who normally play this much (regulars)
REGULARS_ONLY = True  # backups on the report (a healthy QB2 never takes a snap) would read as "didn't play"
MAX_AHEAD = 3  # games ahead learned separately; later ones use the last


def position_group(pos: str | None) -> str:
    pos = (pos or "").upper()
    if pos in ("QB", "RB", "WR", "TE", "K"):
        return pos
    if pos == "FB":
        return "RB"
    return "OTHER"


@dataclass
class AvailabilityModel:
    # (status, practice, group) -> [weight played, weight total, sum role ratio, n role]
    cells: dict[tuple[str, str, str], list[float]] = field(default_factory=dict)
    # games ahead (1..MAX_AHEAD) -> the same cells, for the team's k-th game after the report's
    ahead: dict[int, dict[tuple[str, str, str], list[float]]] = field(default_factory=dict)

    def _stats(self, key, cells=None) -> list[float]:
        return (self.cells if cells is None else cells).get(key, [0.0, 0.0, 0.0, 0.0])

    def _smoothed(self, keys: list, idx_num: int, idx_den: int, default: float, cells=None) -> float:
        """Shrink from the most specific key to the least: each level is the prior for the next."""
        value = default
        for key in reversed(keys):  # least specific first
            s = self._stats(key, cells)
            value = (s[idx_num] + SHRINK * value) / (s[idx_den] + SHRINK)
        return value

    def _keys(self, status: str, practice: str, pos: str) -> list:
        g = position_group(pos)
        return [(status, practice, g), (status, practice, "*"), (status, "*", "*"), ("*", "*", "*")]

    def p_play(self, status: str | None, practice: str | None = None, pos: str | None = None) -> float:
        status, practice = status or "", practice or ""
        if status == "Out":
            return 0.0
        return self._smoothed(self._keys(status, practice, pos or ""), 0, 1, 0.9)

    def role(self, status: str | None, practice: str | None = None, pos: str | None = None) -> float:
        """Expected snap share if he plays, relative to his normal share."""
        status, practice = status or "", practice or ""
        return self._smoothed(self._keys(status, practice, pos or ""), 2, 3, 1.0)

    def chance(self, status: str | None, practice: str | None = None, pos: str | None = None) -> tuple[float, float]:
        """(chance he plays, his role if he does relative to a healthy player's, capped at 1)."""
        if (status or "") == "Out":
            return (0.0, 0.0)
        healthy = self.role("", "Full") or 1.0
        return (self.p_play(status, practice, pos), min(self.role(status, practice, pos) / healthy, 1.0))

    def chance_ahead(self, status: str | None, practice: str | None, pos: str | None,
                     games_ahead: int) -> tuple[float, float]:
        """(chance he plays, role if he does) in his team's `games_ahead`-th game after the one this
        report is for (1 = the next game). Unlike this week's, Out isn't 0: many are back by then.

        Relative to a healthy regular at his position that many games out (who plays about 90% of
        them: new injuries, benchings). The simulation already carries that risk for everyone, so
        only the extra risk of being hurt now counts here."""
        if games_ahead <= 0:
            return self.chance(status, practice, pos)
        cells = self.ahead.get(min(games_ahead, MAX_AHEAD))
        if not cells:
            return (1.0, 1.0)
        keys = self._keys(status or "", practice or "", pos or "")
        healthy_keys = self._keys("", "Full", pos or "")
        p = self._smoothed(keys, 0, 1, 0.9, cells) / max(self._smoothed(healthy_keys, 0, 1, 0.9, cells), 1e-6)
        role = self._smoothed(keys, 2, 3, 1.0, cells) / max(self._smoothed(healthy_keys, 2, 3, 1.0, cells), 1e-6)
        return (min(p, 1.0), min(role, 1.0))

    def table(self) -> list[tuple[str, str, int, float, float]]:
        """(status, practice, players, P(play), role) for each status/practice combination."""
        rows = []
        for (status, practice, g), s in sorted(self.cells.items()):
            if g == "*" and practice != "*" and status != "*" and s[1] >= 30:
                rows.append((status or "(practice only)", practice or "-", int(s[1]),
                             self.p_play(status, practice), self.role(status, practice)))
        return rows


def platform_status(status: str | None) -> str | None:
    """A platform's injury designation as an injury-report game status (None if it isn't one)."""
    s = (status or "").upper().replace(" ", "_")
    if s in ("Q", "QUESTIONABLE", "GTD", "DAY_TO_DAY"):
        return "Questionable"
    if s in ("D", "DOUBTFUL"):
        return "Doubtful"
    if s in ("O", "OUT", "IR", "INJURY_RESERVE", "PUP", "NFI", "SUS", "SUSPENSION"):
        return "Out"
    return None


def fit_availability(injuries: dict, snaps: Iterable[dict], seasons: Iterable[int]) -> AvailabilityModel:
    """Fit on injury reports from `seasons` (keep the seasons you test on out of this)."""
    seasons = set(seasons)
    played: dict[tuple[int, int, str], float] = {}
    history: dict[str, list[tuple[int, int, float]]] = defaultdict(list)
    for r in snaps:
        key = (r["season"], r["week"], r["player_id"])
        if r["played"]:
            played[key] = r["offense_pct"]
            if r["offense_pct"] > 0:
                history[r["player_id"]].append((r["season"], r["week"], r["offense_pct"]))
    for h in history.values():
        h.sort()

    def normal_share(pid: str, season: int, week: int) -> float | None:
        before = [pct for s, w, pct in history.get(pid, []) if (s, w) < (season, week)][-NORMAL_GAMES:]
        return median(before) if len(before) >= 2 else None

    # Each team's game weeks, to find the k-th game after a report's (byes skipped).
    team_weeks: dict[tuple[int, str], list[int]] = defaultdict(set)
    for r in snaps:
        if r.get("team"):
            team_weeks[(r["season"], r["team"])].add(r["week"])
    team_weeks = {k: sorted(v) for k, v in team_weeks.items()}

    def add(cells: dict, status: str, practice: str, g: str, pct: float | None, normal: float) -> None:
        ratio = min(pct / normal, 1.5) if pct is not None else None
        for key in ((status, practice, g), (status, practice, "*"), (status, "*", "*"), ("*", "*", "*")):
            s = cells.setdefault(key, [0.0, 0.0, 0.0, 0.0])
            s[0] += 1.0 if pct is not None else 0.0
            s[1] += 1.0
            if ratio is not None:
                s[2] += ratio
                s[3] += 1.0

    model = AvailabilityModel()
    for (season, week, pid), entry in injuries.items():
        if season not in seasons:
            continue
        status, practice, g = entry["status"], entry["practice"], position_group(entry["position"])
        normal = normal_share(pid, season, week)
        regular = normal is not None and normal >= MIN_NORMAL
        if REGULARS_ONLY and not regular:
            continue
        if status != "Out":  # this week's Out is certain: nothing to learn
            add(model.cells, status, practice, g, played.get((season, week, pid)), normal)
        later = [w for w in team_weeks.get((season, entry.get("team")), ()) if w > week]
        for k, w in enumerate(later[:MAX_AHEAD], 1):
            add(model.ahead.setdefault(k, {}), status, practice, g, played.get((season, w, pid)), normal)
    return model
