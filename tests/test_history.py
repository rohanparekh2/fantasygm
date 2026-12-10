from datetime import date

from fantasygm.demo import demo_football
from fantasygm.engine import simulate_season
from fantasygm.web import history


def test_one_entry_a_day_oldest_first(tmp_path):
    league, sport = demo_football()
    out = simulate_season(league, sport, 200, 0)
    history.record("espn-football-1", 9, out, tmp_path, today=date(2026, 11, 2))
    history.record("espn-football-1", 10, out, tmp_path, today=date(2026, 11, 9))
    entries = history.record("espn-football-1", 10, out, tmp_path, today=date(2026, 11, 9))
    assert [e["date"] for e in entries] == ["2026-11-02", "2026-11-09"]
    assert entries[-1]["week"] == 10 and set(entries[-1]["title"]) == {t.id for t in league.teams}
    assert history.load("espn-football-1", tmp_path) == entries
    assert history.load("other", tmp_path) == []
