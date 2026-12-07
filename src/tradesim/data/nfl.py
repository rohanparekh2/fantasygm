"""NFL projections from nflverse (pip install -e '.[data]'). Not built yet.

Football projections currently come from the platform (see adapters/espn.py).
nflverse would make them platform-independent, which Yahoo football and
Sleeper leagues need:
  - weekly player stats via nflreadpy, scored with the league's settings and
    averaged with recency weighting; bye weeks from the schedule
  - nflverse's ff_playerids table maps gsis ids to ESPN / Yahoo / Sleeper ids
  - backtest: replay a finished season week by week and check whether the
    simulator's playoff odds were well calibrated
"""
