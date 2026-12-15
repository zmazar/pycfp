"""Frozen pick strategies: train, freeze, load and predict.

A strategy definition is a small dict (stored as YAML in model/strategy.yaml and in the
strategy_version table): the model name, raw-unit coefficients on d_* features, sigma, the
seasons it was trained on and the study metrics that justified it.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import polars as pl
import yaml
from sqlalchemy import func, select

from pycfp.db.models import StrategyVersion
from pycfp.db.session import session_scope

STRATEGY_FILE = Path(__file__).with_name("strategy.yaml")
DEFAULT_MODEL = "lasso_all_mkt"
POOL_TYPE = "ats_confidence"


def train(sport: str, seasons: list[int], model: str = DEFAULT_MODEL) -> dict[str, Any]:
    """Fit `model` (a bowl_study model name) on the given seasons' bowls."""
    from pycfp.analysis.bowl_study import model_specs
    from pycfp.analysis.features import bowl_frame

    df, feats = bowl_frame(sport, seasons)
    spec = next((m for m in model_specs(feats) if m.name == model), None)
    if spec is None:
        raise ValueError(f"unknown model {model!r}")
    fitted = spec.fit(df)
    return {
        "name": model,
        "sport": sport,
        "pool_type": POOL_TYPE,
        "description": fitted.description,
        "kind": fitted.kind,
        "trained_on": sorted(seasons),
        "sigma": round(float(fitted.sigma), 4),
        "coefficients": {k: float(v) for k, v in fitted.coefs.items() if abs(v) > 1e-9},
    }


def freeze(sport: str, candidate_path: Path, out: Path = STRATEGY_FILE) -> dict[str, Any]:
    """Freeze the study's ATS-confidence candidate: refit it on the candidate's seasons,
    attach the study metrics, write YAML and register a strategy_version row."""
    cand = yaml.safe_load(candidate_path.read_text(encoding="utf-8"))
    pool = cand["ats_confidence_pool"]
    if pool.get("coefficients") == "rule":
        raise ValueError(f"candidate {pool['strategy']!r} is a rule, not a model; nothing to freeze")
    definition = train(sport, cand["trained_on"], pool["strategy"])
    definition["study"] = {
        "conf_pts_loso": pool["conf_pts_loso"],
        "record_loso": pool["record_loso"],
        "p_vs_coinflips": pool["p_vs_coinflips"],
    }
    definition["frozen_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    out.write_text(yaml.safe_dump(definition, sort_keys=False), encoding="utf-8")
    definition["version_id"] = register(definition)
    return definition


def register(definition: dict[str, Any]) -> int:
    """Store a definition as a strategy_version (reusing an identical existing one)."""
    body = {k: v for k, v in definition.items() if k not in ("frozen_at", "version_id")}
    text = yaml.safe_dump(body, sort_keys=True)
    with session_scope() as s:
        for sv in s.scalars(select(StrategyVersion).where(StrategyVersion.name == body["name"])):
            if sv.definition == text:
                return sv.id
        version = (s.scalar(select(func.max(StrategyVersion.version))
                            .where(StrategyVersion.name == body["name"])) or 0) + 1
        sv = StrategyVersion(
            name=body["name"], version=version, sport=body["sport"], pool_type=body["pool_type"],
            trained_on=",".join(map(str, body["trained_on"])), definition=text,
        )
        s.add(sv)
        s.flush()
        return sv.id


def load(path: Path = STRATEGY_FILE) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError("No frozen strategy. Run `pycfp strategy freeze` first.")
    definition = yaml.safe_load(path.read_text(encoding="utf-8"))
    definition["version_id"] = register(definition)
    return definition


def load_version(version_id: int) -> dict[str, Any]:
    with session_scope() as s:
        sv = s.get(StrategyVersion, version_id)
        if sv is None:
            raise KeyError(f"strategy_version {version_id} not found")
        definition = yaml.safe_load(sv.definition)
    definition["version_id"] = version_id
    return definition


def predict(sport: str, season: int, definition: dict[str, Any]) -> pl.DataFrame:
    """Per postseason game: pred_margin (home), ats_edge = pred_margin + spread, and the
    side the strategy takes against the spread. Games without a line get null edges."""
    from pycfp.analysis.features import bowl_frame

    df, _ = bowl_frame(sport, [season])
    coefs: dict[str, float] = definition["coefficients"]
    terms = [
        (pl.col(f).cast(pl.Float64).fill_null(0.0) if f in df.columns else pl.lit(0.0)) * c
        for f, c in coefs.items()
    ]
    pred = pl.sum_horizontal(terms) if terms else pl.lit(0.0)
    out = df.with_columns(pred.alias("pred_margin")).select("game_id", "spread", "pred_margin")
    return out.with_columns(
        (pl.col("pred_margin") + pl.col("spread")).alias("ats_edge"),
    ).with_columns(
        pl.when(pl.col("ats_edge").is_null()).then(None)
        .when(pl.col("ats_edge") >= 0).then(pl.lit("home")).otherwise(pl.lit("away"))
        .alias("side")
    )
