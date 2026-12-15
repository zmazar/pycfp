import numpy as np
import polars as pl

from pycfp.analysis.bowl_study import Model, conf_points, noise_ceiling, wilson


def test_conf_points_rewards_correct_confident_picks():
    certainty = np.array([0.1, 0.4, 0.3])  # ranks 1, 3, 2
    assert conf_points(certainty, np.array([False, True, False])) == (3, 6)
    assert conf_points(certainty, np.array([True, True, True])) == (6, 6)


def test_wilson_interval_contains_estimate():
    lo, hi = wilson(30, 50)
    assert lo < 0.6 < hi and 0.45 < lo and hi < 0.75


def test_noise_ceiling_grows_with_number_of_stats():
    assert noise_ceiling(1, 40, sims=500) < noise_ceiling(200, 40, sims=500)


def test_ols_model_is_symmetric_and_recovers_signal():
    rng = np.random.default_rng(0)
    x = rng.normal(size=200)
    df = pl.DataFrame({
        "game_id": range(200), "season": [1] * 200,
        "d_x": x, "margin": 3 * x + rng.normal(scale=0.5, size=200),
    })
    m = Model("t", "t", ["d_x"], "ols").fit(df)
    assert abs(m.coefs["d_x"] - 3) < 0.2
    margin, p = m.predict(pl.DataFrame({"d_x": [1.0, -1.0, 0.0]}))
    assert margin[0] == -margin[1] and abs(p[2] - 0.5) < 1e-9  # no home bias
