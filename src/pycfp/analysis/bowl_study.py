"""Which stats pick bowl games best?

Everything is evaluated leave-one-season-out (LOSO): any choice (a stat's direction, model
weights, regularization) is made on the other seasons and scored on the held-out season.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import polars as pl
import yaml
from scipy.stats import binomtest, norm
from sklearn.linear_model import (
    LassoCV,
    LinearRegression,
    LogisticRegressionCV,
    QuantileRegressor,
)
from sklearn.model_selection import GroupKFold

from pycfp.analysis.features import (
    bowl_frame,
    leakage_check,
    load_games,
    pre_bowl_snapshot_labels,
)
from pycfp.analysis.margin_dist import cover_probs, key_weights, regular_season_margins


class LeakageError(RuntimeError):
    pass

ATS_BREAKEVEN = 0.524  # -110 juice
CORE_FEATURES = [
    "d_fpi.fpi", "d_res.adj_margin", "d_off.EPA_per_play", "d_def.EPA_per_play",
    "d_talent.talent_composite", "d_ctx.home_field",
]
# Added AFTER the first study run showed raw stats fail because they ignore opponent
# strength. Their scores are therefore somewhat optimistic (chosen with hindsight).
ADJ_FEATURES = ["d_fpi.fpi", "d_adj.net.EPA_per_play", "d_ctx.p4", "d_ctx.home_field"]
MIN_N_SHARE = 0.75  # single-stat ranking: stat must separate the teams in >=75% of games
BOOTSTRAP = 2000
MEDIAN_ALPHAS = np.logspace(-3, 0.5, 12)  # L1 strengths tried for the median models
# Models also ranked with key-number-aware cover chances in the ATS pool table
KEYNUM_MODELS = ("lasso_all_mkt", "median_all_mkt", "median_lasso_mkt")


# ---------- helpers ----------

def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (math.nan, math.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def conf_points(certainty: np.ndarray, correct: np.ndarray) -> tuple[int, int]:
    """Confidence pool: most certain pick gets N points, least certain 1."""
    order = np.argsort(np.argsort(certainty, kind="stable"), kind="stable") + 1
    return int(order[correct].sum()), int(len(certainty) * (len(certainty) + 1) // 2)


def _augment(x: np.ndarray, y: np.ndarray, groups: np.ndarray):
    """Add mirrored rows (swap home/away) so models have no built-in home bias."""
    return np.vstack([x, -x]), np.concatenate([y, -y]), np.concatenate([groups, groups])


def _matrix(df: pl.DataFrame, cols: list[str]) -> np.ndarray:
    return df.select([pl.col(c).cast(pl.Float64).fill_null(0.0) for c in cols]).to_numpy()


# ---------- 1. single-stat hit rates ----------

def single_stat_table(df: pl.DataFrame, feats: list[str], target: int) -> pl.DataFrame:
    seasons = sorted(df["season"].unique().to_list())
    margin = df["margin"].to_numpy().astype(float)
    cover = df["cover_margin"].to_numpy().astype(float)
    season = df["season"].to_numpy()
    rows = []
    for f in feats:
        x = df[f].cast(pl.Float64).to_numpy()
        rec = {"feature": f}
        su_k = su_n = ats_k = ats_n = 0
        for s in seasons:
            train = (season != s) & ~np.isnan(x)
            if train.sum() < 10 or np.nanstd(x[train]) == 0:
                continue
            direction = np.sign(np.corrcoef(x[train], margin[train])[0, 1]) or 1.0
            test = (season == s) & ~np.isnan(x) & (x != 0)
            pick = np.sign(direction * x[test])  # +1 = home team
            su_hit = pick == np.sign(margin[test])
            ats_mask = cover[test] != 0
            ats_hit = pick[ats_mask] == np.sign(cover[test][ats_mask])
            su_k += su_hit.sum()
            su_n += len(su_hit)
            ats_k += ats_hit.sum()
            ats_n += len(ats_hit)
            if s == target:
                rec |= {
                    "direction": "higher" if direction > 0 else "lower",
                    f"su_{target}": su_hit.mean(), f"n_{target}": len(su_hit),
                    f"ats_{target}": ats_hit.mean() if len(ats_hit) else math.nan,
                }
        if su_n == 0:
            continue
        lo, hi = wilson(su_k, su_n)
        rec |= {
            "su_loso": su_k / su_n, "su_ci_low": lo, "su_ci_high": hi, "n_loso": su_n,
            "ats_loso": ats_k / ats_n if ats_n else math.nan,
            "p_su": binomtest(int(su_k), su_n, 0.5, alternative="greater").pvalue,
        }
        rows.append(rec)
    return pl.DataFrame(rows).sort("su_loso", descending=True)


def noise_ceiling(n_features: int, n_games: int, sims: int = 2000, seed: int = 7) -> float:
    """Expected best hit rate if every stat were an independent coin flip."""
    rng = np.random.default_rng(seed)
    best = rng.binomial(n_games, 0.5, size=(sims, n_features)).max(axis=1) / n_games
    return float(best.mean())


# ---------- 2. baselines ----------

def baselines(df: pl.DataFrame) -> pl.DataFrame:
    rows = []
    for label, part in [*[(str(s), g) for (s,), g in df.group_by("season")], ("pooled", df)]:
        fav = part.filter(pl.col("spread") != 0)
        fav_pick = -np.sign(fav["spread"].to_numpy())  # +1 = home favored
        su = (fav_pick == np.sign(fav["margin"].to_numpy())).mean()
        c = fav.filter(pl.col("cover_margin") != 0)
        ats = (-np.sign(c["spread"].to_numpy()) == np.sign(c["cover_margin"].to_numpy())).mean()
        rows.append({"season": label, "games": part.height, "favorite_su": su,
                     "favorite_ats": ats, "dog_ats": 1 - ats})
    return pl.DataFrame(rows).sort("season")


# ---------- 3. models ----------

@dataclass
class Model:
    name: str
    description: str
    features: list[str]
    kind: str  # ols / lasso / logit / market / median / median_post
    uses_market: bool = False
    post_hoc: bool = False
    coefs: dict[str, float] = field(default_factory=dict)
    sigma: float = 14.0

    def fit(self, train: pl.DataFrame) -> Model:
        y = train["margin"].to_numpy().astype(float)
        groups = train["game_id"].to_numpy()
        if self.kind == "market":
            pred = -train["spread"].to_numpy()
            self.sigma = float(np.std(y - pred))
            return self
        x = _matrix(train, self.features)
        xa, ya, ga = _augment(x, y, groups)
        cv = list(GroupKFold(n_splits=5).split(xa, ya, ga))
        if self.kind == "ols":
            m = LinearRegression(fit_intercept=False).fit(xa, ya)
            coef = m.coef_
        elif self.kind == "lasso":
            scale = xa.std(axis=0)
            scale[scale == 0] = 1
            m = LassoCV(fit_intercept=False, cv=cv, n_alphas=50, max_iter=20000).fit(xa / scale, ya)
            coef = m.coef_ / scale
        elif self.kind == "median":
            coef = _median_l1(xa, ya, cv)
        elif self.kind == "median_post":
            # lasso picks the stats, then an unpenalized median (least absolute error) fit
            scale = xa.std(axis=0)
            scale[scale == 0] = 1
            sel = LassoCV(fit_intercept=False, cv=cv, n_alphas=50, max_iter=20000).fit(
                xa / scale, ya).coef_ != 0
            coef = np.zeros(xa.shape[1])
            if sel.any():
                coef[sel] = QuantileRegressor(quantile=0.5, alpha=0.0, fit_intercept=False,
                                              solver="highs").fit(xa[:, sel], ya).coef_
        elif self.kind == "logit":
            scale = xa.std(axis=0)
            scale[scale == 0] = 1
            m = LogisticRegressionCV(
                Cs=12, cv=cv, penalty="l1", solver="liblinear", fit_intercept=False,
                scoring="neg_log_loss", max_iter=5000,
            ).fit(xa / scale, (ya > 0).astype(int))
            coef = m.coef_[0] / scale
        else:
            raise ValueError(self.kind)
        self.coefs = {f: float(c) for f, c in zip(self.features, coef) if abs(c) > 1e-12}
        if self.kind == "logit":
            self.sigma = 14.0  # placeholder; implied margins rescaled below
            logits = x @ coef
            # sigma linking logit to margin scale: fit margin ~ logit
            k = float(np.dot(logits, y) / np.dot(logits, logits)) if np.any(logits) else 1.0
            self._logit_to_margin = k
            self.sigma = float(np.std(y - k * logits))
        else:
            self.sigma = float(np.std(y - x @ coef))
        return self

    def predict(self, test: pl.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Returns (predicted home margin, home win probability)."""
        if self.kind == "market":
            m = -test["spread"].to_numpy().astype(float)
            return m, norm.cdf(m / self.sigma)
        x = _matrix(test, self.features)
        coef = np.array([self.coefs.get(f, 0.0) for f in self.features])
        if self.kind == "logit":
            logits = x @ coef
            return logits * self._logit_to_margin, 1 / (1 + np.exp(-logits))
        m = x @ coef
        return m, norm.cdf(m / self.sigma)


def _median_l1(xa: np.ndarray, ya: np.ndarray, cv) -> np.ndarray:
    """L1-penalized median regression; penalty chosen by grouped CV on absolute error."""
    scale = xa.std(axis=0)
    scale[scale == 0] = 1
    xs = xa / scale

    def fit(alpha, x, y):
        return QuantileRegressor(quantile=0.5, alpha=alpha, fit_intercept=False,
                                 solver="highs").fit(x, y)

    cv_err = [np.mean([np.abs(ya[te] - fit(a, xs[tr], ya[tr]).predict(xs[te])).mean()
                       for tr, te in cv]) for a in MEDIAN_ALPHAS]
    return fit(MEDIAN_ALPHAS[int(np.argmin(cv_err))], xs, ya).coef_ / scale


def model_specs(feats: list[str]) -> list[Model]:
    mkt = "d_mkt.spread_edge"
    return [
        Model("market", "Pick the betting favorite (spread only)", [], "market", True),
        Model("fpi", "ESPN FPI difference (+ home field)", ["d_fpi.fpi", "d_ctx.home_field"], "ols"),
        Model("core", "6 headline stats: FPI, adj. margin, off/def EPA, talent, home field",
              CORE_FEATURES, "ols"),
        Model("market_fpi", "Spread + FPI difference", [mkt, "d_fpi.fpi", "d_ctx.home_field"],
              "ols", True),
        Model("market_core", "Spread + the 6 headline stats", [mkt, *CORE_FEATURES], "ols", True),
        Model("lasso_all", f"Lasso over all {len(feats)} stats (no market)", feats, "lasso"),
        Model("lasso_all_mkt", "Lasso over all stats + spread", [mkt, *feats], "lasso", True),
        Model("logit_all", "L1 logistic (win/loss) over all stats", feats, "logit"),
        Model("median_all_mkt", "Median regression (L1) over all stats + spread", [mkt, *feats],
              "median", True),
        Model("median_lasso_mkt", "Lasso picks the stats, then median regression on them",
              [mkt, *feats], "median_post", True),
        Model("adj", "FPI + opponent-adjusted net EPA + P4 flag + home field (post-hoc)",
              ADJ_FEATURES, "ols", post_hoc=True),
        Model("market_adj", "Spread + the 'adj' stats (post-hoc)", [mkt, *ADJ_FEATURES], "ols",
              True, post_hoc=True),
    ]


def evaluate(df: pl.DataFrame, feats: list[str], target: int):
    seasons = sorted(df["season"].unique().to_list())
    preds = []
    for spec in model_specs(feats):
        for s in seasons:
            train, test = df.filter(pl.col("season") != s), df.filter(pl.col("season") == s)
            m = Model(spec.name, spec.description, spec.features, spec.kind, spec.uses_market,
                      spec.post_hoc)
            m.fit(train)
            margin_hat, p_home = m.predict(test)
            preds.append(test.select("game_id", "season", "home_name", "away_name", "event_name",
                                     "margin", "spread", "cover_margin").with_columns(
                pl.lit(spec.name).alias("model"),
                pl.Series("pred_margin", margin_hat),
                pl.Series("p_home", p_home),
                pl.lit(m.sigma).alias("sigma"),
            ))
    preds = pl.concat(preds).with_columns(
        (pl.col("pred_margin") + pl.col("spread")).alias("ats_edge"),
    )
    return preds, _score(preds, target)


def _score(preds: pl.DataFrame, target: int) -> pl.DataFrame:
    rows = []
    for (model,), g in preds.group_by("model", maintain_order=True):
        rec = {"model": model}
        for label, part in [(str(target), g.filter(pl.col("season") == target)), ("loso", g)]:
            p = part["p_home"].to_numpy()
            y = (part["margin"].to_numpy() > 0)
            su_correct = (p > 0.5) == y
            pts = maxpts = 0
            for (_,), sg in part.group_by("season"):
                sp = sg["p_home"].to_numpy()
                c = (sp > 0.5) == (sg["margin"].to_numpy() > 0)
                a, b = conf_points(np.abs(sp - 0.5), c)
                pts, maxpts = pts + a, maxpts + b
            pc = np.clip(p, 1e-6, 1 - 1e-6)
            ll = float(-np.mean(y * np.log(pc) + (1 - y) * np.log(1 - pc)))
            ats = part.filter((pl.col("cover_margin") != 0) & (pl.col("ats_edge").abs() > 1e-9))
            ats_correct = (np.sign(ats["ats_edge"].to_numpy())
                           == np.sign(ats["cover_margin"].to_numpy()))
            rec |= {
                f"su_{label}": su_correct.mean(),
                f"conf_pts_{label}": pts / maxpts,
                f"logloss_{label}": ll,
                f"ats_{label}": ats_correct.mean() if len(ats_correct) else math.nan,
                f"ats_n_{label}": len(ats_correct),
            }
            if label == "loso" and len(ats_correct):
                rec["ats_p_vs_50"] = binomtest(int(ats_correct.sum()), len(ats_correct), 0.5,
                                               alternative="greater").pvalue
        rows.append(rec)
    return pl.DataFrame(rows)


def bootstrap_vs_market(preds: pl.DataFrame, b: int = BOOTSTRAP, seed: int = 11) -> pl.DataFrame:
    """Paired bootstrap over games (within season): P(model beats market)."""
    rng = np.random.default_rng(seed)
    wide = preds.pivot(on="model", index=["game_id", "season", "margin"], values="p_home")
    y = (wide["margin"].to_numpy() > 0).astype(float)
    seasons = wide["season"].to_numpy()
    idx_by_season = [np.flatnonzero(seasons == s) for s in np.unique(seasons)]
    samples = np.stack([
        np.concatenate([rng.choice(ix, size=len(ix)) for ix in idx_by_season]) for _ in range(b)
    ])

    def ll(p):
        p = np.clip(p, 1e-6, 1 - 1e-6)
        return -(y * np.log(p) + (1 - y) * np.log(1 - p))

    base_p = wide["market"].to_numpy()
    base_ll, base_hit = ll(base_p), ((base_p > 0.5) == (y > 0)).astype(float)
    rows = []
    for name in [c for c in wide.columns if c not in ("game_id", "season", "margin", "market")]:
        p = wide[name].to_numpy()
        d_ll = base_ll - ll(p)  # positive = model better
        d_hit = ((p > 0.5) == (y > 0)).astype(float) - base_hit
        rows.append({
            "model": name,
            "p_better_logloss": float((d_ll[samples].mean(axis=1) > 0).mean()),
            "p_more_su_correct": float((d_hit[samples].mean(axis=1) > 0).mean()),
            "su_diff_games": int(d_hit.sum()),
        })
    return pl.DataFrame(rows)


def disagreements(preds: pl.DataFrame, model: str, season: int) -> pl.DataFrame:
    w = preds.filter(pl.col("season") == season)
    m = w.filter(pl.col("model") == model).select(
        "game_id", "event_name", "home_name", "away_name", "margin", "spread",
        pl.col("p_home").alias("p_model"))
    k = w.filter(pl.col("model") == "market").select("game_id", pl.col("p_home").alias("p_mkt"))
    d = m.join(k, on="game_id").filter((pl.col("p_model") > 0.5) != (pl.col("p_mkt") > 0.5))
    return d.select(
        "event_name",
        pl.when(pl.col("p_mkt") > 0.5).then(pl.col("home_name")).otherwise(pl.col("away_name"))
        .alias("favorite"),
        pl.when(pl.col("p_model") > 0.5).then(pl.col("home_name")).otherwise(pl.col("away_name"))
        .alias("model_pick"),
        pl.max_horizontal(pl.col("p_model"), 1 - pl.col("p_model")).alias("model_conf"),
        pl.when(pl.col("margin") > 0).then(pl.col("home_name")).otherwise(pl.col("away_name"))
        .alias("winner"),
    ).with_columns((pl.col("model_pick") == pl.col("winner")).alias("model_right"))


def _null_conf_pvalue(n_by_season: list[int], observed_share: float, sims: int = 20000,
                      seed: int = 5) -> float:
    """P(coin-flip picks score >= observed share of max confidence points)."""
    rng = np.random.default_rng(seed)
    total = np.zeros(sims)
    maxpts = 0
    for n in n_by_season:
        ranks = np.arange(1, n + 1)
        total += (rng.random((sims, n)) < 0.5) @ ranks
        maxpts += n * (n + 1) // 2
    return float(((total / maxpts) >= observed_share - 1e-12).mean())


def keynum_edges(preds: pl.DataFrame, models: tuple[str, ...],
                 weights: np.ndarray) -> dict[str, pl.DataFrame]:
    """For each model, a signed score whose sign is the side with the better key-number-aware
    chance to cover and whose size is that chance (so ranking by |score| = ranking by it)."""
    out = {}
    for name in models:
        g = preds.filter((pl.col("model") == name) & pl.col("spread").is_not_null())
        if not g.height:
            continue
        ph, pa = cover_probs(g["pred_margin"].to_numpy(), g["sigma"].to_numpy(),
                             g["spread"].to_numpy(), weights)
        win = np.maximum(ph, pa) / np.maximum(ph + pa, 1e-12)  # chance of winning, if not a push
        out[f"{name}+keys"] = g.select("game_id").with_columns(
            pl.Series("ats_edge", np.where(ph >= pa, win, -win)))
    return out


def ats_confidence_table(preds: pl.DataFrame, df: pl.DataFrame, target: int,
                         extra: dict[str, pl.DataFrame] | None = None) -> pl.DataFrame:
    """Confidence pool against the spread: pick the cover side of every game, most points on the
    biggest edge. Pushes score 0 (the game still takes up a confidence slot).
    extra: more strategies as game_id -> signed score (sign = side, size = ranking)."""
    games = df.select("game_id", "season", "spread", "cover_margin").filter(
        pl.col("spread").is_not_null())
    edges = {
        name: g.select("game_id", "ats_edge")
        for (name,), g in preds.filter(pl.col("model") != "market").group_by("model")
    }
    # Simple rules (no stats): always the underdog / always the favorite, sure-est on big spreads
    edges["rule_underdog"] = games.select("game_id", pl.col("spread").alias("ats_edge"))
    edges["rule_favorite"] = games.select("game_id", (-pl.col("spread")).alias("ats_edge"))
    edges |= extra or {}

    rows = []
    for name, e in edges.items():
        g = games.join(e, on="game_id")
        rec = {"strategy": name}
        for label, part in [(str(target), g.filter(pl.col("season") == target)), ("loso", g)]:
            pts = maxpts = wins = decided = 0
            sizes = []
            for (_,), sg in part.group_by("season"):
                edge, cover = sg["ats_edge"].to_numpy(), sg["cover_margin"].to_numpy()
                correct = (np.sign(edge) == np.sign(cover)) & (cover != 0)
                a, b = conf_points(np.abs(edge), correct)
                pts, maxpts = pts + a, maxpts + b
                wins += int(correct.sum())
                decided += int((cover != 0).sum())
                sizes.append(len(sg))
            rec[f"ats_conf_pts_{label}"] = pts / maxpts if maxpts else math.nan
            rec[f"ats_record_{label}"] = f"{wins}-{decided - wins}"
            if label == "loso":
                rec["p_vs_coinflips"] = _null_conf_pvalue(sizes, pts / maxpts)
        rows.append(rec)
    return pl.DataFrame(rows).sort("ats_conf_pts_loso", descending=True)


def calibration(preds: pl.DataFrame, models: list[str], bins: int = 5) -> pl.DataFrame:
    out = []
    for name in models:
        g = preds.filter(pl.col("model") == name).with_columns(
            pl.max_horizontal(pl.col("p_home"), 1 - pl.col("p_home")).alias("p_pick"),
            ((pl.col("p_home") > 0.5) == (pl.col("margin") > 0)).alias("hit"),
        )
        g = g.with_columns(pl.col("p_pick").qcut(bins, labels=[f"Q{i+1}" for i in range(bins)],
                                                 allow_duplicates=True).alias("bucket"))
        out.append(g.group_by("bucket").agg(
            pl.lit(name).alias("model"), pl.len().alias("games"),
            pl.col("p_pick").mean().alias("predicted"), pl.col("hit").mean().alias("actual"),
        ).sort("bucket"))
    return pl.concat(out).select("model", "bucket", "games", "predicted", "actual")


# ---------- 4. report ----------

def _fmt(df: pl.DataFrame, pct: tuple[str, ...] = (), dec: dict[str, int] | None = None) -> str:
    dec = dec or {}
    cols = df.columns
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in df.iter_rows(named=True):
        cells = []
        for c in cols:
            v = r[c]
            if v is None or (isinstance(v, float) and math.isnan(v)):
                cells.append("–")
            elif c in pct or (isinstance(v, float) and any(c.startswith(p) for p in pct)):
                cells.append(f"{v:.1%}")
            elif isinstance(v, float):
                cells.append(f"{v:.{dec.get(c, 3)}f}")
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def run_study(sport: str, seasons: list[int], target: int, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    problems = leakage_check(sport, seasons, load_games(sport, seasons))
    if problems:
        raise LeakageError("; ".join(problems))
    df, feats = bowl_frame(sport, seasons)
    n_target = df.filter(pl.col("season") == target).height

    singles = single_stat_table(df, feats, target)
    min_n = int(MIN_N_SHARE * df.height)
    ranked_singles = singles.filter(pl.col("n_loso") >= min_n)
    base = baselines(df)
    preds, scores = evaluate(df, feats, target)
    cal = calibration(preds, ["market", "market_fpi", "lasso_all_mkt", "adj"])
    boot = bootstrap_vs_market(preds)
    weights = key_weights(regular_season_margins(load_games(sport, seasons)))
    ats_conf = ats_confidence_table(preds, df, target, keynum_edges(preds, KEYNUM_MODELS, weights))
    ceiling_target = noise_ceiling(len(feats), n_target)
    ceiling_pooled = noise_ceiling(len(feats), df.height)

    # Final fits on all seasons (for the candidate strategy and to show selected stats)
    finals = {m.name: m.fit(df) for m in model_specs(feats)}
    lasso_sel = sorted(finals["lasso_all"].coefs.items(), key=lambda kv: -abs(kv[1]))
    lasso_mkt_sel = sorted(finals["lasso_all_mkt"].coefs.items(), key=lambda kv: -abs(kv[1]))

    # Candidate (straight-up / confidence pools): the model with the fewest features that
    # beats the market on LOSO confidence points AND on log loss in >= 80% of bootstrap
    # resamples. Otherwise: just pick the favorites.
    n_feat = {n: len(m.features) + (1 if m.uses_market else 0) for n, m in finals.items()}
    scored = scores.join(boot, on="model", how="left").with_columns(
        pl.col("model").replace_strict(n_feat, return_dtype=pl.Int64).alias("n_feat"))
    market = scored.filter(pl.col("model") == "market").row(0, named=True)
    winners = scored.filter(
        (pl.col("model") != "market")
        & (pl.col("conf_pts_loso") > market["conf_pts_loso"])
        & (pl.col("p_better_logloss") >= 0.8)
    ).sort(["n_feat", "conf_pts_loso"], descending=[False, True])
    best = winners.row(0, named=True) if winners.height else market
    chosen = finals[best["model"]]
    # ATS confidence pool (the user's pool format): best LOSO share of max points
    ats_top = ats_conf.row(0, named=True)
    ats_best = scored.filter(pl.col("model") == ats_top["strategy"])
    ats_best = ats_best.row(0, named=True) if ats_best.height else {
        "model": ats_top["strategy"], "ats_loso": math.nan, "ats_p_vs_50": math.nan}
    rival = scored.filter(pl.col("model") != "market").sort("logloss_loso").row(0, named=True)
    candidate = {
        "sport": sport, "trained_on": seasons, "model": chosen.name,
        "description": chosen.description, "kind": chosen.kind,
        "sigma": round(chosen.sigma, 3),
        "coefficients": {k: round(v, 6) for k, v in chosen.coefs.items()},
        "loso": {k: round(float(best[k]), 4) for k in
                 ("su_loso", "conf_pts_loso", "ats_loso", "logloss_loso")},
        "market_loso": {k: round(float(market[k]), 4) for k in
                        ("su_loso", "conf_pts_loso", "logloss_loso")},
        "post_hoc": chosen.post_hoc,
        "ats_confidence_pool": {
            "strategy": ats_top["strategy"],
            "conf_pts_loso": round(float(ats_top["ats_conf_pts_loso"]), 4),
            "record_loso": ats_top["ats_record_loso"],
            "p_vs_coinflips": round(float(ats_top["p_vs_coinflips"]), 4),
            "key_numbers": ats_top["strategy"].endswith("+keys"),
            "coefficients": ({k: round(v, 6) for k, v in
                              finals[ats_top["strategy"].removesuffix("+keys")].coefs.items()}
                             if ats_top["strategy"].removesuffix("+keys") in finals else "rule"),
        },
        "status": "candidate: review before freezing into model/strategy.yaml",
    }
    (out_dir / "strategy_candidate.yaml").write_text(yaml.safe_dump(candidate, sort_keys=False))

    singles.write_csv(out_dir / "single_stats.csv")
    scored.write_csv(out_dir / "model_scores.csv")
    ats_conf.write_csv(out_dir / "ats_confidence.csv")
    preds.write_csv(out_dir / "bowl_predictions_loso.csv")

    labels = pre_bowl_snapshot_labels(sport, seasons)
    headline = singles.filter(pl.col("feature").is_in(
        CORE_FEATURES + ["d_res.win_pct", "d_res.avg_margin", "d_ctx.p4", "d_bpi.teampredptdiff",
                         "d_talent.blue_chip_ratio"]))
    tgt = str(target)
    single_cols = ["feature", "direction", f"su_{tgt}", f"ats_{tgt}", "su_loso", "su_ci_low",
                   "su_ci_high", "ats_loso"]
    pct = (f"su_{tgt}", f"ats_{tgt}", "su_loso", "su_ci_low", "su_ci_high", "ats_loso")
    model_cols = ["model", f"su_{tgt}", f"conf_pts_{tgt}", f"ats_{tgt}", "su_loso",
                  "conf_pts_loso", "ats_loso", "ats_p_vs_50", "logloss_loso", "p_better_logloss"]
    single_cols = [*single_cols, "n_loso"]
    disagree = disagreements(preds, rival["model"], target)
    desc = pl.DataFrame([{"model": m.name, "what": m.description} for m in finals.values()])

    md = f"""# Bowl study: which stats pick bowl games best?

Seasons: {", ".join(map(str, seasons))} · held-out focus season: **{target}** ({n_target} bowl/CFP games)
· total {df.height} games · {len(feats)} candidate stats.

**Method.** Every number below is *out-of-sample*: for each season, a stat's direction
("higher is better" or not) and every model's weights are learned on the *other* seasons, then
scored on that season ("LOSO" = leave one season out). Features use only pre-bowl data:
regular-season per-game averages (conference title games included), ESPN FPI from the last
regular-season snapshot ({", ".join(f"{s}: {v}" for s, v in labels.items())}), and recruiting
talent. Season-final ratings are excluded because they include bowl results.
Leakage check passed: every FPI snapshot used is dated before that season's first bowl.

## 1. Baselines to beat

{_fmt(base, pct=("favorite_su", "favorite_ats", "dog_ats"))}

ATS breakeven at standard -110 pricing is {ATS_BREAKEVEN:.1%}.

## 2. Model comparison

{_fmt(desc)}

{_fmt(scored.select(model_cols), pct=(f"su_{tgt}", f"conf_pts_{tgt}", f"ats_{tgt}", "su_loso",
                                     "conf_pts_loso", "ats_loso", "p_better_logloss"))}

- `su` = straight-up winners correct · `conf_pts` = share of max confidence-pool points
  (most certain pick = N points) · `ats` = against-the-spread record (pushes excluded;
  market-only model has no ATS opinion) · `ats_p_vs_50` = chance of an ATS record this good
  from coin flips · `logloss` lower is better · `p_better_logloss` = share of 2000 paired
  bootstrap resamples in which the model beats the market's log loss (80%+ needed to count).
  Models marked post-hoc were added after the first run and are optimistic.

## 3. Confidence pool AGAINST THE SPREAD (your pool's format)

Pick the cover side of every game; the biggest edge gets the most points. `rule_underdog` /
`rule_favorite` use no stats: always the dog / favorite, most points on the biggest spreads.
A coin flipper averages 50% of max points.

{_fmt(ats_conf, pct=(f"ats_conf_pts_{tgt}", "ats_conf_pts_loso"), dec={"p_vs_coinflips": 3})}

`p_vs_coinflips` = chance that random picks score at least this well (lower = more convincing).

`+keys` = the same model's predicted margin, but the side and the ranking come from the chance
to cover with **key numbers** counted (margins of 3, 7, 10, 14... are more common than a bell
curve says; pushes excluded). Without `+keys`, ranking is by the size of the edge, which is
the same as ranking by a plain bell-curve cover chance. `median_*` models predict the median
margin (least absolute error) instead of the mean, so blowouts pull them less.

Key-number weights (how often a final margin of k happens vs. nearby margins; regular-season
games with a line, {", ".join(map(str, seasons))}; bowls excluded):
{", ".join(f"{k}: {weights[k]:.2f}" for k in (1, 2, 3, 4, 6, 7, 8, 10, 14, 17, 21))}

## 3b. Headline stats ("pick the team that's better in X")

{_fmt(headline.select([c for c in single_cols if c in headline.columns]), pct=pct)}

## 4. Top 20 single stats by out-of-sample hit rate (all seasons, n ≥ {min_n})

{_fmt(ranked_singles.head(20).select([c for c in single_cols if c in singles.columns]), pct=pct)}

**Noise warning.** With {len(feats)} stats tested, the best one looks good by luck alone: if
every stat were an independent coin flip, the top one would be expected to hit
**{ceiling_target:.0%}** on {n_target} games and **{ceiling_pooled:.0%}** on {df.height}.
Only stats well above that ceiling, or the 95% interval clearly above 50%, should be trusted.
Many stats are near-duplicates (e.g. several EPA variants), so treat the top of this list as
a family of related signals, not 20 independent findings.

## 5. What the lasso keeps (fit on all seasons)

Without market: {", ".join(f"`{k}` ({v:+.3g})" for k, v in lasso_sel[:12]) or "nothing (no stat survives regularization)"}

With market: {", ".join(f"`{k}` ({v:+.3g})" for k, v in lasso_mkt_sel[:12]) or "nothing"}

## 6. Calibration (are confident picks right more often?)

{_fmt(cal, pct=("predicted", "actual"))}

## 7. {target}: games where the best stats model (`{rival["model"]}`) disagreed with the favorite

{_fmt(disagree, pct=("model_conf",)) if disagree.height else "None."}

## 8. Candidate strategy

**Straight-up / confidence pools:** **{best["model"]}** ({chosen.description}).
LOSO {best["su_loso"]:.1%} straight-up, {best["conf_pts_loso"]:.1%} of max confidence points
(market alone: {market["su_loso"]:.1%}, {market["conf_pts_loso"]:.1%}).
{"No stats model beat the favorites convincingly, so the candidate is: pick the favorite, most confident on the biggest spreads." if best["model"] == "market" else ""}

**Confidence pool against the spread (your format):** **{ats_top["strategy"]}** —
{ats_top["ats_conf_pts_loso"]:.1%} of max points out of sample, record {ats_top["ats_record_loso"]}
(p = {ats_top["p_vs_coinflips"]:.2f} vs. coin flips).
{"Not statistically significant: the edge over random picks could be luck." if ats_top["p_vs_coinflips"] > 0.05 else ""}

Saved to `strategy_candidate.yaml` for review; not yet frozen.

**Not in the data (rules/overrides territory):** player opt-outs and transfers, coaching
changes before the bowl, motivation (CFP snub, "happy to be here"), travel distance, and
injuries. These are the main reasons bowls differ from regular-season games.
"""
    path = out_dir / f"bowl_study_{target}.md"
    path.write_text(md, encoding="utf-8")
    return path
