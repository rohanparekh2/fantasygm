"""A running record of our projections next to a platform's, scored once the games are played.

Platforms don't publish the history of their projections, so the only way to compare is to write
both down before kickoff, every time the league loads, and score them afterwards. Each league gets
one append-only JSON-lines file with two kinds of rows:

    {"t": "...", "week": 14, "pid": "espn:123", "name": ..., "pos": "WR", "kickoff": "...",
     "platform": 12.4, "model": 13.1}          # a projection, logged when it changes
    {"t": "...", "week": 13, "pid": "espn:123", "actual": 17.2}   # the platform's final score

A projection counts if it was logged before the player's kickoff; the last such one is scored.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Iterable

WEIGHTS = [i / 10 for i in range(11)]  # blend weights on our model to score
MIN_POINTS = 3.0  # score players either source projects at least this high (skip deep benches)


@dataclass
class Projection:
    pid: str
    name: str
    pos: str
    kickoff: datetime | None
    platform: float | None
    model: float | None


class ProjectionLog:
    def __init__(self, path: str | Path):
        self.path = Path(path)

    def _rows(self) -> list[dict]:
        if not self.path.exists():
            return []
        out = []
        for line in self.path.read_text().splitlines():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:  # a partly written last line
                continue
        return out

    def _append(self, rows: Iterable[dict]) -> int:
        rows = list(rows)
        if rows:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a") as f:
                for r in rows:
                    f.write(json.dumps(r) + "\n")
        return len(rows)

    def record(self, week: int, projections: Iterable[Projection], now: datetime | None = None) -> int:
        """Log this week's projections, skipping games already started and unchanged numbers."""
        now = now or datetime.now()
        last: dict[str, tuple] = {}
        for r in self._rows():
            if r.get("week") == week and "actual" not in r:
                last[r["pid"]] = (r.get("platform"), r.get("model"))
        rows = []
        for p in projections:
            if p.kickoff is not None and p.kickoff <= now:
                continue
            values = (_round(p.platform), _round(p.model))
            if values == (None, None) or last.get(p.pid) == values:
                continue
            rows.append({
                "t": now.isoformat(timespec="seconds"), "week": week, "pid": p.pid, "name": p.name, "pos": p.pos,
                "kickoff": p.kickoff.isoformat(timespec="seconds") if p.kickoff else None,
                "platform": values[0], "model": values[1],
            })
        return self._append(rows)

    def record_actuals(self, actuals: dict[tuple[str, int], float], now: datetime | None = None) -> int:
        """Log final scores, (pid, week) -> points, for players we logged projections for."""
        now = now or datetime.now()
        rows = self._rows()
        projected = {(r["pid"], r["week"]) for r in rows if "actual" not in r}
        have = {(r["pid"], r["week"]): r["actual"] for r in rows if "actual" in r}
        new = [
            {"t": now.isoformat(timespec="seconds"), "week": w, "pid": pid, "actual": round(float(v), 2)}
            for (pid, w), v in actuals.items()
            if (pid, w) in projected and v is not None and have.get((pid, w)) != round(float(v), 2)
        ]
        return self._append(new)

    def scored(self) -> list[tuple[str, int, str, float, float, float]]:
        """(pid, week, position, actual, platform, model) for every player-week with both
        projections logged before kickoff and a final score."""
        latest: dict[tuple[str, int], dict] = {}
        actual: dict[tuple[str, int], float] = {}
        for r in self._rows():
            key = (r["pid"], r["week"])
            if "actual" in r:
                actual[key] = r["actual"]
                continue
            if r.get("kickoff") and r["t"] >= r["kickoff"]:
                continue
            prev = latest.get(key, {})
            latest[key] = {**prev, **{k: v for k, v in r.items() if v is not None}}
        out = []
        for key, r in latest.items():
            if key in actual and r.get("platform") is not None and r.get("model") is not None:
                out.append((key[0], key[1], r.get("pos", ""), actual[key], r["platform"], r["model"]))
        return out


@dataclass
class Comparison:
    n: int
    weeks: list[int]
    platform_mae: float
    model_mae: float
    blend_mae: dict[float, float]  # weight on the model -> MAE
    platform_bias: float
    model_bias: float
    by_position: dict[str, tuple[int, float, float]] = field(default_factory=dict)  # pos -> (n, platform, model)

    @property
    def best_weight(self) -> float:
        return min(self.blend_mae, key=self.blend_mae.get)

    def summary(self, platform: str = "platform") -> str:
        if not self.n:
            return "Nothing to score yet: projections are scored once their games are final."
        best = self.best_weight
        lines = [
            f"{self.n} player-games, weeks {', '.join(map(str, self.weeks))}",
            f"  mean abs error   {platform} {self.platform_mae:.2f}   ours {self.model_mae:.2f}",
            f"  bias             {platform} {self.platform_bias:+.2f}   ours {self.model_bias:+.2f}",
            f"  best blend       {best:.0%} ours: MAE {self.blend_mae[best]:.2f} "
            f"(50/50: {self.blend_mae[0.5]:.2f})",
        ]
        for pos, (n, a, b) in sorted(self.by_position.items()):
            lines.append(f"  {pos:<4} n={n:<4} {platform} {a:.2f}  ours {b:.2f}")
        if self.n < 300:
            lines.append("  (a small sample: weekly scores are noisy, so read the blend weight loosely)")
        return "\n".join(lines)


def compare(rows: list[tuple[str, int, str, float, float, float]], min_points: float = MIN_POINTS) -> Comparison:
    rows = [r for r in rows if max(r[4], r[5]) >= min_points]
    if not rows:
        return Comparison(0, [], math.nan, math.nan, {w: math.nan for w in WEIGHTS}, 0.0, 0.0)

    def mae(rs, f):
        return sum(abs(r[3] - f(r)) for r in rs) / len(rs)

    by_pos: dict[str, list] = {}
    for r in rows:
        by_pos.setdefault(r[2], []).append(r)
    return Comparison(
        n=len(rows),
        weeks=sorted({r[1] for r in rows}),
        platform_mae=mae(rows, lambda r: r[4]),
        model_mae=mae(rows, lambda r: r[5]),
        blend_mae={w: mae(rows, lambda r, w=w: w * r[5] + (1 - w) * r[4]) for w in WEIGHTS},
        platform_bias=sum(r[4] - r[3] for r in rows) / len(rows),
        model_bias=sum(r[5] - r[3] for r in rows) / len(rows),
        by_position={p: (len(v), mae(v, lambda r: r[4]), mae(v, lambda r: r[5])) for p, v in by_pos.items()},
    )


def _round(v: float | None) -> float | None:
    return None if v is None else round(float(v), 2)
