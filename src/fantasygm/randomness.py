"""Deterministic random streams keyed by (seed, week, player).

The same seed, player and week always produce the same draws, no matter which
team the player is on. When we simulate a league with and without a trade under
the same seed, every player has the identical "luck" in both worlds, so the
difference between the two runs is the trade's effect, not simulation noise
(the "common random numbers" technique). This lets small but real changes in
title odds show up with a few thousand simulations instead of millions.
"""

from __future__ import annotations

import zlib

import numpy as np


def _stable_hash(key: str) -> int:
    # Python's hash() is randomized per process; crc32 is stable across runs.
    return zlib.crc32(key.encode())


class RandomSource:
    def __init__(self, seed: int = 0):
        self.seed = seed

    def for_player(self, player_id: str, week: int) -> np.random.Generator:
        return np.random.default_rng([self.seed, week, _stable_hash(player_id)])

    def for_key(self, key: str) -> np.random.Generator:
        return np.random.default_rng([self.seed, _stable_hash(key)])
