import numpy as np
import polars as pl
from fastapi.testclient import TestClient

from pycfp.analysis.factor_study import MIN_GAMES, estimate, run_factor_study
from pycfp.db.models import Game
from pycfp.db.session import session_scope
from pycfp.model import factors as fx
from pycfp.services import picks
from pycfp.web.app import app
from tests.test_picks import pick_set  # noqa: F401  (fixture)


def _teams(game_id):
    with session_scope() as s:
        g = s.get(Game, game_id)
        return g.home_team_id, g.away_team_id


def test_adjustment_math():
    w = {"qb_out": -4.0, "starters_out": -1.0, "near_home": 2.0}
    assert fx.adjustment({"qb_out": 1}, {}, w) == -4.0
    assert fx.adjustment({"near_home": 1}, {"starters_out": 3}, w) == 5.0


def test_weights_seed_and_update():
    assert fx.get_weights()["qb_out"] == -4.0
    fx.set_weight("qb_out", -6.5)
    assert fx.get_weights()["qb_out"] == -6.5


def test_factor_flips_pick_and_survives_regenerate(pick_set):  # noqa: F811
    sid, (g1, _g2) = pick_set
    home, _away = _teams(g1)
    assert picks.board(sid)[-1].picked_home  # g1: small home edge (+1)
    fx.set_game_factors(g1, home, {"qb_out": 1, "starters_out": 0}, note="QB opted out")
    picks.generate(sid)
    row = {r.game_id: r for r in picks.board(sid)}[g1]
    assert not row.picked_home and row.factor_adjustment == -4.0 and row.source == "factors"
    assert row.home_factors == ["QB out"] and row.home_note == "QB opted out"


def test_estimate_recovers_a_known_effect():
    rng = np.random.default_rng(1)
    n = 60
    d_qb = rng.choice([-1.0, 0.0, 1.0], size=n)
    margin = -4.0 * d_qb + rng.normal(scale=1.0, size=n)
    df = pl.DataFrame({"margin": margin, "pred_margin": np.zeros(n)} | {
        f"d_{f.key}": (d_qb if f.key == "qb_out" else np.zeros(n)) for f in fx.FACTORS
    } | {f"any_{f.key}": ((d_qb != 0) if f.key == "qb_out" else np.zeros(n, bool))
         for f in fx.FACTORS})
    est = {e.key: e for e in estimate(df, fx.get_weights())}
    assert abs(est["qb_out"].est_points + 4.0) < 0.6
    assert est["coach_change"].est_points is None  # too few flagged games
    assert est["qb_out"].n_games >= MIN_GAMES


def test_factor_study_with_no_data_says_so(tmp_path):
    path = run_factor_study("cfb", [2025], tmp_path)
    assert "No finished bowls have factors entered yet" in path.read_text(encoding="utf-8")


def test_factor_web_routes(pick_set):  # noqa: F811
    sid, (g1, _g2) = pick_set
    _home, away = _teams(g1)
    client = TestClient(app)
    r = client.get(f"/board/{sid}/factors/{g1}")
    assert r.status_code == 200 and "Starting QB out" in r.text
    r = client.post(f"/board/{sid}/factors/{g1}",
                    data={f"{away}__coach_change": "on", f"{away}__starters_out": "2",
                          f"{away}__note": "interim HC"})
    assert r.status_code == 200 and "Factors saved" in r.text and "HC gone" in r.text
    vals, _ = fx.factors_for_games([g1])
    assert vals[g1][away] == {"coach_change": 1.0, "starters_out": 2.0}
    assert client.get("/factors").status_code == 200
    r = client.post("/factors/near_home", data={"points": "3"}, follow_redirects=False)
    assert r.status_code == 303 and fx.get_weights()["near_home"] == 3.0
