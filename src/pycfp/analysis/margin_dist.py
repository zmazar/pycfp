"""Key-number-aware cover probabilities.

Final margins are not a smooth bell curve: they pile up on 3, 7, 10, 14 (field goals and
touchdowns) and never land on 0. This module measures how much more (or less) often each
margin happens than its neighbours, from past regular-season games, and uses that to turn a
predicted margin into the chance each side covers a given spread.

P(margin = k) is proportional to normal_pdf((k - predicted) / sigma) * weight(|k|), over
integer k != 0. weight(k) = how common |margin| = k is relative to the average of nearby
margins (1.0 = ordinary, ~2 = a key number like 3 or 7).
"""

from __future__ import annotations

import numpy as np
import polars as pl
from scipy.stats import norm

GRID = 100  # margins considered: -GRID..GRID
WEIGHT_MAX = 40  # beyond this margin the data is too thin; weight = 1
HALF_WINDOW = 3  # neighbours on each side used as the "ordinary" level


def key_weights(margins: np.ndarray) -> np.ndarray:
    """weights[k] for |margin| = k, k = 0..GRID. weights[0] = 0 (no ties in football)."""
    a = np.abs(np.asarray(margins, dtype=int))
    a = a[(a > 0) & (a <= WEIGHT_MAX + HALF_WINDOW)]
    h = np.bincount(a, minlength=WEIGHT_MAX + HALF_WINDOW + 1).astype(float) + 0.5
    w = np.ones(GRID + 1)
    w[0] = 0.0
    for k in range(1, WEIGHT_MAX + 1):
        lo, hi = max(1, k - HALF_WINDOW), k + HALF_WINDOW
        w[k] = h[k] / h[lo:hi + 1].mean()
    return w


def regular_season_margins(games: pl.DataFrame) -> np.ndarray:
    """Margins of completed regular-season games that had a betting line (i.e. mostly FBS).
    Bowls are excluded, so bowl outcomes never shape the weights."""
    reg = games.filter(
        (pl.col("season_type") == "regular") & pl.col("home_score").is_not_null()
        & pl.col("away_score").is_not_null() & pl.col("spread").is_not_null()
    )
    return (reg["home_score"] - reg["away_score"]).to_numpy()


def cover_probs(pred_margin: np.ndarray, sigma: np.ndarray | float, spread: np.ndarray,
                weights: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
    """(P(home covers), P(away covers)) per game; the remainder is the chance of a push.
    weights=None gives the plain bell curve on integer margins (no key numbers)."""
    pred = np.asarray(pred_margin, dtype=float)[:, None]
    sig = np.broadcast_to(np.asarray(sigma, dtype=float), pred.shape[:1])[:, None]
    ks = np.arange(-GRID, GRID + 1)
    p = norm.pdf((ks[None, :] - pred) / sig)
    w = weights if weights is not None else np.r_[0.0, np.ones(GRID)]
    p = p * w[np.abs(ks)][None, :]
    p /= p.sum(axis=1, keepdims=True)
    cover = ks[None, :] + np.asarray(spread, dtype=float)[:, None]
    return (p * (cover > 0)).sum(axis=1), (p * (cover < 0)).sum(axis=1)
