"""The projection log: ours vs a platform's, written before kickoff and scored afterwards."""

from datetime import datetime, timedelta

from fantasygm.data.projlog import Projection, ProjectionLog, compare

NOW = datetime(2026, 12, 6, 9, 0)


def test_logs_before_kickoff_and_scores_after(tmp_path):
    plog = ProjectionLog(tmp_path / "espn-1-2026.jsonl")
    kick = NOW + timedelta(hours=4)
    rows = [Projection("espn:1", "A", "WR", kick, 10.0, 14.0), Projection("espn:2", "B", "RB", kick, 12.0, 8.0)]
    assert plog.record(14, rows, NOW) == 2
    assert plog.record(14, rows, NOW + timedelta(minutes=30)) == 0  # unchanged: not written again
    # Injury news moves our number an hour before kickoff; that's the one scored.
    late = [Projection("espn:1", "A", "WR", kick, 10.0, 12.0)]
    assert plog.record(14, late, NOW + timedelta(hours=3)) == 1
    # Changes after kickoff aren't logged.
    assert plog.record(14, [Projection("espn:1", "A", "WR", kick, 2.0, 2.0)], kick + timedelta(minutes=5)) == 0
    assert plog.record_actuals({("espn:1", 14): 13.0, ("espn:2", 14): 9.0, ("espn:3", 14): 20.0}) == 2
    assert plog.record_actuals({("espn:1", 14): 13.0}) == 0
    scored = sorted(plog.scored())
    assert scored == [("espn:1", 14, "WR", 13.0, 10.0, 12.0), ("espn:2", 14, "RB", 9.0, 12.0, 8.0)]
    c = compare(scored)
    assert c.n == 2 and c.platform_mae == 3.0 and c.model_mae == 1.0
    assert c.best_weight == 0.8 and c.blend_mae[0.5] == 1.5  # errors offset: 0.8 x ours misses by 1.4 and 0.2
    assert "ours 1.00" in c.summary("ESPN")


def test_empty_log(tmp_path):
    assert "Nothing to score" in compare(ProjectionLog(tmp_path / "none.jsonl").scored()).summary()
