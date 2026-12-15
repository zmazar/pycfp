"""How much is each game factor worth? Estimated from finished bowls that have factors entered.

Method: for every completed bowl, residual = actual home margin - the frozen strategy's predicted
home margin (which already includes the betting line). Regress residuals on the factor
differences (home value - away value, per factor) with no intercept: each coefficient is the
points that factor is worth beyond what the strategy (and the market) already priced in.
Lines used are closing lines, so if the market already reacted to an opt-out, the estimate
will be near 0 even when the opt-out mattered on the field.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
from sqlalchemy import select

from pycfp.db.models import Game
from pycfp.db.session import session_scope
from pycfp.model import factors as fx
from pycfp.model import strategy as strat
from pycfp.model.picks import grade

MIN_GAMES = 8  # games with the factor (on either side) needed before estimating it


@dataclass
class FactorEstimate:
    key: str
    label: str
    n_games: int
    current_points: float
    est_points: float | None
    est_se: float | None

    @property
    def ci(self) -> tuple[float, float] | None:
        if self.est_points is None or self.est_se is None:
            return None
        return self.est_points - 1.96 * self.est_se, self.est_points + 1.96 * self.est_se


def flagged_games(sport: str, seasons: list[int], definition: dict) -> pl.DataFrame:
    """Completed bowls in `seasons` with at least one factor, with residuals and factor diffs."""
    with session_scope() as s:
        games = {g.id: g for g in s.scalars(select(Game).where(
            Game.sport == sport, Game.season.in_(seasons), Game.is_postseason_event.is_(True),
            Game.completed.is_(True)))}
    factor_map, _ = fx.factors_for_games(list(games))
    if not factor_map:
        return pl.DataFrame()
    rows = []
    for season in sorted({games[g].season for g in factor_map}):
        preds = {r["game_id"]: r for r in strat.predict(sport, season, definition).to_dicts()}
        for gid, teams in factor_map.items():
            g = games[gid]
            if g.season != season or gid not in preds or preds[gid]["spread"] is None:
                continue
            home, away = teams.get(g.home_team_id, {}), teams.get(g.away_team_id, {})
            rec = {"game_id": gid, "season": season,
                   "margin": g.home_score - g.away_score,
                   "home_score": g.home_score, "away_score": g.away_score,
                   "pred_margin": preds[gid]["pred_margin"], "spread": preds[gid]["spread"]}
            for f in fx.FACTORS:
                rec[f"d_{f.key}"] = home.get(f.key, 0.0) - away.get(f.key, 0.0)
                rec[f"any_{f.key}"] = bool(home.get(f.key) or away.get(f.key))
            rows.append(rec)
    return pl.DataFrame(rows)


def estimate(df: pl.DataFrame, weights: dict[str, float]) -> list[FactorEstimate]:
    out = []
    usable = [f for f in fx.FACTORS
              if not df.is_empty() and df[f"any_{f.key}"].sum() >= MIN_GAMES]
    coefs: dict[str, tuple[float, float]] = {}
    if usable:
        x = df.select([f"d_{f.key}" for f in usable]).to_numpy().astype(float)
        y = (df["margin"] - df["pred_margin"]).to_numpy().astype(float)
        beta, *_ = np.linalg.lstsq(x, y, rcond=None)
        dof = max(1, len(y) - len(usable))
        sigma2 = float(((y - x @ beta) ** 2).sum() / dof)
        try:
            cov = sigma2 * np.linalg.inv(x.T @ x)
            ses = np.sqrt(np.clip(np.diag(cov), 0, None))
        except np.linalg.LinAlgError:
            ses = [math.nan] * len(usable)
        coefs = {f.key: (float(b), float(se)) for f, b, se in zip(usable, beta, ses)}
    for f in fx.FACTORS:
        n = 0 if df.is_empty() else int(df[f"any_{f.key}"].sum())
        b, se = coefs.get(f.key, (None, None))
        out.append(FactorEstimate(f.key, f.label, n, weights[f.key], b, se))
    return out


def with_and_without(df: pl.DataFrame, weights: dict[str, float]) -> dict[str, tuple[int, int]]:
    """ATS record on flagged games: strategy alone vs. strategy + current factor points."""
    res = {"strategy only": [0, 0], "with factors": [0, 0]}
    for r in df.iter_rows(named=True):
        adj = sum(r[f"d_{f.key}"] * weights[f.key] for f in fx.FACTORS)
        for label, margin in (("strategy only", r["pred_margin"]),
                              ("with factors", r["pred_margin"] + adj)):
            result, _ = grade(margin + r["spread"] >= 0, r["home_score"], r["away_score"],
                              r["spread"], 1)
            if result != "push":
                res[label][0 if result == "win" else 1] += 1
    return {k: (w, lo) for k, (w, lo) in res.items()}


def run_factor_study(sport: str, seasons: list[int], out_dir: Path) -> Path:
    definition = strat.load()
    weights = fx.get_weights()
    df = flagged_games(sport, seasons, definition)
    ests = estimate(df, weights)
    for e in ests:
        fx.save_estimate(e.key, e.est_points, e.est_se, e.n_games)

    lines = [
        "# Game factor study",
        "",
        (f"Seasons: {', '.join(map(str, seasons))} · finished bowls with factors entered: "
        f"**{df.height}** · strategy: {definition['name']} (version {definition['version_id']})"),
        "",
        ("Each estimate is the points a factor is worth *beyond* what the strategy and the "
        "closing line already priced in (residual regression, no intercept). Factors need "
        f"{MIN_GAMES}+ flagged games before they are estimated."),
        "",
        "| factor | games flagged | current points | estimated points | 95% interval |",
        "|---|---|---|---|---|",
    ]
    for e in ests:
        est = "–" if e.est_points is None else f"{e.est_points:+.1f}"
        ci = "–" if e.ci is None else f"{e.ci[0]:+.1f} to {e.ci[1]:+.1f}"
        lines.append(f"| {e.label} | {e.n_games} | {e.current_points:+.1f} | {est} | {ci} |")
    lines.append("")
    if df.is_empty():
        lines += [
            ("**No finished bowls have factors entered yet**, so there is no evidence to tune "
            "the point values. The current values are starting guesses. Enter factors on the "
            "picks board; once those games finish, re-run this study."),
        ]
    else:
        ww = with_and_without(df, weights)
        lines += ["## Would the current point values have helped?", "",
                  "| picks | ATS record on flagged games |", "|---|---|"]
        lines += [f"| {k} | {w}-{lo} |" for k, (w, lo) in ww.items()]
        lines += ["", "Small samples: a few games either way is noise."]
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "factor_study.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path
