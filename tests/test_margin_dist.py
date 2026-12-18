import numpy as np
import polars as pl

from pycfp.analysis.bowl_study import Model
from pycfp.analysis.margin_dist import cover_probs, key_weights


def test_key_weights_find_spikes():
    rng = np.random.default_rng(0)
    margins = rng.integers(-30, 31, 5000)
    margins = np.r_[margins, np.full(400, 3), np.full(400, -7)]
    w = key_weights(margins)
    assert w[0] == 0
    assert w[3] > 1.5 and w[7] > 1.5 and 0.6 < w[5] < 1.2


def test_cover_probs_plain_curve_is_symmetric_and_key_numbers_add_pushes():
    ph, pa = cover_probs(np.array([0.0]), 14.0, np.array([1.5]), None)
    assert abs(ph[0] + pa[0] - 1) < 1e-9 and ph[0] > pa[0]
    w = np.r_[0.0, np.ones(100)]
    w[3] = 3.0
    ph, pa = cover_probs(np.array([3.0]), 14.0, np.array([-3.0]), w)
    push = 1 - ph[0] - pa[0]
    plain_push = 1 - sum(cover_probs(np.array([3.0]), 14.0, np.array([-3.0]), None))
    assert push > 2 * plain_push


def test_median_model_ignores_blowout():
    rng = np.random.default_rng(1)
    n = 120
    x = rng.normal(0, 5, n)
    y = 2 * x + rng.normal(0, 1, n)
    y[:6] += 80  # blowouts
    df = pl.DataFrame({"game_id": np.arange(n), "margin": y, "d_x": x})
    med = Model("m", "", ["d_x"], "median").fit(df)
    ols = Model("o", "", ["d_x"], "ols").fit(df)
    assert abs(med.coefs["d_x"] - 2) < abs(ols.coefs.get("d_x", 0) - 2) + 0.05
