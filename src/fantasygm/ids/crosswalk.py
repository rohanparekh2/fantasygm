"""Matching players across sources.

Leagues come from Yahoo or ESPN; stats come from nba_api and nflverse. Each
uses its own player ids, so every player gets one canonical id and we record
which platform ids map to it:
  - NBA: "nba:<nba.com player id>"
  - NFL: "nfl:<gsis id>". nflverse's ff_playerids table already lists ESPN,
    Yahoo and Sleeper ids for each player, so football mapping is mostly a lookup.
"""

from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path

from fantasygm.models import Platform

_SUFFIXES = {"jr", "sr", "ii", "iii", "iv", "v"}


def normalize_name(name: str) -> str:
    """'Nikola Jokić' -> 'nikola jokic'; 'Jaren Jackson Jr.' -> 'jaren jackson'."""
    s = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    s = s.lower().replace(".", "").replace("'", "")
    s = re.sub(r"[^a-z]+", " ", s)
    return " ".join(t for t in s.split() if t not in _SUFFIXES)


class PlayerCrosswalk:
    """(platform, platform player id) -> canonical id, saved as JSON."""

    def __init__(self, path: str | Path = ".cache/crosswalk.json"):
        self.path = Path(path)
        self._map: dict[str, str] = json.loads(self.path.read_text()) if self.path.exists() else {}

    @staticmethod
    def _key(platform: Platform, platform_id: str) -> str:
        return f"{platform.value}:{platform_id}"

    def get(self, platform: Platform, platform_id: str) -> str | None:
        return self._map.get(self._key(platform, platform_id))

    def set(self, platform: Platform, platform_id: str, canonical_id: str) -> None:
        self._map[self._key(platform, platform_id)] = canonical_id

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self._map, indent=2, sort_keys=True))

    @staticmethod
    def match_by_name(
        name: str, pro_team: str | None, candidates: dict[str, tuple[str, str | None]]
    ) -> str | None:
        """Find the canonical id whose (name, pro team) matches.

        `candidates` maps canonical id -> (name, pro team). Exact match on the
        normalized name; the team breaks ties between players with the same name.
        TODO: fuzzy fallback for nicknames ("Cam" vs "Cameron").
        """
        target = normalize_name(name)
        hits = [cid for cid, (n, _) in candidates.items() if normalize_name(n) == target]
        if len(hits) > 1 and pro_team:
            hits = [cid for cid in hits if candidates[cid][1] == pro_team]
        return hits[0] if len(hits) == 1 else None
