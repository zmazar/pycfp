import polars as pl
import pytest
from sqlalchemy import select, update

from pycfp.db.models import Game, Pick
from pycfp.db.session import session_scope
from pycfp.ingest.sync import sync
from pycfp.model import strategy as strat
from pycfp.model.picks import Slot, assign_confidence, grade
from pycfp.services import picks, results
from tests.test_sync import FakeAdapter, raw_schedule

# ---------- pure logic ----------

def test_assign_confidence_orders_by_edge():
    out = assign_confidence([Slot(1, 0.5), Slot(2, 9.0), Slot(3, 3.0)])
    assert out == {1: 1, 2: 3, 3: 2}


def test_assign_confidence_keeps_pins_and_fills_rest():
    out = assign_confidence([Slot(1, 0.5, pinned=3), Slot(2, 9.0), Slot(3, 3.0), Slot(4, 1.0)])
    assert out[1] == 3 and sorted(out.values()) == [1, 2, 3, 4]
    assert out[2] == 4  # biggest edge gets the highest free value


def test_assign_confidence_ignores_clashing_and_out_of_range_pins():
    out = assign_confidence([Slot(1, 1, pinned=2), Slot(2, 2, pinned=2), Slot(3, 3, pinned=99)])
    assert out[1] == 2 and sorted(out.values()) == [1, 2, 3]


@pytest.mark.parametrize("picked_home,home,away,spread,expected", [
    (True, 30, 20, -7.0, ("win", 5)),    # home -7 wins by 10: covers
    (False, 30, 20, -7.0, ("loss", 0)),
    (True, 27, 20, -7.0, ("push", 0)),
    (False, 20, 24, 3.5, ("win", 5)),    # home +3.5 loses by 4: away covers
])
def test_grade(picked_home, home, away, spread, expected):
    assert grade(picked_home, home, away, spread, 5) == expected


# ---------- service flow with a fake season ----------

def _two_bowls(season):
    df = raw_schedule(season)
    return df.with_columns(pl.lit("postseason").alias("season_type"),
                           pl.Series("notes", ["Bowl A", "Bowl B"]),
                           pl.Series("start_date", ["2099-12-20T17:00:00.000Z"] * 2),
                           pl.lit(False).alias("completed"),
                           pl.lit(None, pl.Int64).alias("home_points"),
                           pl.lit(None, pl.Int64).alias("away_points"))


@pytest.fixture
def pick_set(monkeypatch):
    a = FakeAdapter()
    a.sched.make = _two_bowls
    a.lines.make = lambda s: pl.DataFrame({
        "game_source_id": [str(1 + s * 10), str(2 + s * 10)], "provider": ["p", "p"],
        "spread": [-3.0, 7.0], "over_under": [50.0, 50.0], "home_ml": [None, None],
        "away_ml": [None, None]})
    sync(a, [2025])
    with session_scope() as s:  # ids by source id: insert order is not guaranteed
        by_source = dict(s.execute(select(Game.source_id, Game.id)).all())
    ids = [by_source[str(1 + 2025 * 10)], by_source[str(2 + 2025 * 10)]]
    edges = {ids[0]: 1.0, ids[1]: -5.0}  # game 1: small home edge, game 2: big away edge

    def fake_predict(sport, season, definition):
        spreads = {ids[0]: -3.0, ids[1]: 7.0}
        return pl.DataFrame({"game_id": ids, "spread": [spreads[i] for i in ids],
                             "pred_margin": [edges[i] - spreads[i] for i in ids]})

    monkeypatch.setattr(strat, "predict", fake_predict)
    vid = strat.register({"name": "t", "sport": "cfb", "pool_type": "ats_confidence",
                          "trained_on": [2024], "sigma": 14.0, "coefficients": {}})
    sid = picks.create_pick_set("test", "cfb", 2025, vid)
    picks.generate(sid)
    return sid, ids


def _board(sid):
    return {r.game_id: r for r in picks.board(sid)}


def test_generate_picks_sides_and_confidence(pick_set):
    sid, (g1, g2) = pick_set
    b = _board(sid)
    assert b[g1].picked_home and b[g1].confidence == 1
    assert not b[g2].picked_home and b[g2].confidence == 2


def test_flip_and_move_survive_regenerate(pick_set):
    sid, (g1, g2) = pick_set
    picks.flip(sid, g1)
    picks.move(sid, g1, 0)  # drag to the top
    picks.generate(sid)
    b = _board(sid)
    assert not b[g1].picked_home and b[g1].confidence == 2 and b[g1].source == "override"
    assert b[g2].confidence == 1


def test_locked_pick_does_not_change_and_grades_on_locked_line(pick_set):
    sid, (_g1, g2) = pick_set
    picks.lock(sid, g2)
    with pytest.raises(picks.PickError):
        picks.flip(sid, g2)
    with session_scope() as s:  # line moves after locking; game 2 then finishes
        s.execute(update(Pick).where(Pick.game_id == g2).values(spread=1.0))
        s.execute(update(Game).where(Game.id == g2).values(
            home_score=20, away_score=14, completed=True))
    results.grade_set(sid)
    # home won by 6 at the locked +7: home covers by 13, so the away pick loses
    sm = results.summary(sid)
    assert (sm.wins, sm.losses, sm.pending, sm.points) == (0, 1, 1, 0)


def test_started_pick_survives_its_line_disappearing(pick_set):
    """ESPN drops a game's odds at kickoff; regenerating must keep the pick, not delete it."""
    from datetime import datetime

    from pycfp.db.models import BettingLine

    sid, ids = pick_set
    before = {r.game_id: (r.confidence, r.pick_team) for r in picks.board(sid)}
    with session_scope() as s:
        s.get(Game, ids[0]).start_date = datetime(2000, 1, 1)  # kicked off
        s.execute(BettingLine.__table__.delete().where(BettingLine.game_id == ids[0]))
    assert picks.generate(sid) == 2
    after = {r.game_id: (r.confidence, r.pick_team) for r in picks.board(sid)}
    assert after == before


def test_lines_missing_from_a_refresh_are_kept():
    from pycfp.db.models import BettingLine
    from pycfp.ingest.sync import write_lines

    sync(FakeAdapter(), [2025])
    with session_scope() as s:
        gids = dict(s.execute(select(Game.source_id, Game.id)).all())
        line = lambda src, spread: {"game_source_id": src, "provider": "espn", "spread": spread,
                                    "over_under": None, "home_ml": None, "away_ml": None}
        a, b = str(1 + 2025 * 10), str(2 + 2025 * 10)
        write_lines(s, "cfb", "x", 2025, pl.DataFrame([line(a, -3.0), line(b, 4.0)]))
        write_lines(s, "cfb", "x", 2025, pl.DataFrame([line(b, 5.5)]))  # a has kicked off
        got = dict(s.execute(select(BettingLine.game_id, BettingLine.spread)
                             .where(BettingLine.provider == "espn")).all())
    assert got == {gids[a]: -3.0, gids[b]: 5.5}
