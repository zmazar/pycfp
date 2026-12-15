"""Per-game factors (opt-outs, coaching changes, pseudo home crowd) and their point values.

A factor is entered for one team in one game. Its points (negative = hurts that team) shift the
model's predicted margin before rules and overrides:
    home margin += sum(home value x points) - sum(away value x points)
Default points are starting guesses; the factor study estimates them from finished games.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone

from sqlalchemy import delete, select

from pycfp.db.models import FactorWeight, GameFactor
from pycfp.db.session import session_scope


@dataclass(frozen=True)
class FactorDef:
    key: str
    label: str
    kind: str  # "bool" or "count"
    default_points: float
    group: str
    max_count: int = 1


FACTORS: tuple[FactorDef, ...] = (
    FactorDef("qb_out", "Starting QB out", "bool", -4.0, "Opt-outs / injuries"),
    FactorDef("starters_out", "Other key starters out", "count", -1.0, "Opt-outs / injuries", 15),
    FactorDef("coach_change", "Head coach gone (interim or new)", "bool", -1.5, "Coaching"),
    FactorDef("coordinators_out", "Coordinators gone", "count", -0.5, "Coaching", 3),
    FactorDef("near_home", "Bowl near campus (home-ish crowd)", "bool", 2.0, "Location / crowd"),
)
BY_KEY = {f.key: f for f in FACTORS}

# {game_id: {team_id: {factor_key: value}}}
FactorMap = dict[int, dict[int, dict[str, float]]]


def get_weights() -> dict[str, float]:
    """Current points per factor (seeds defaults on first use)."""
    with session_scope() as s:
        rows = {w.factor_key: w for w in s.scalars(select(FactorWeight))}
        for f in FACTORS:
            if f.key not in rows:
                w = FactorWeight(factor_key=f.key, points=f.default_points, source="default")
                s.add(w)
                rows[f.key] = w
        return {k: w.points for k, w in rows.items() if k in BY_KEY}


def weight_rows() -> list[FactorWeight]:
    get_weights()
    with session_scope() as s:
        rows = {w.factor_key: w for w in s.scalars(select(FactorWeight))}
    return [rows[f.key] for f in FACTORS]


def set_weight(key: str, points: float, source: str = "user") -> None:
    if key not in BY_KEY:
        raise KeyError(key)
    get_weights()
    with session_scope() as s:
        w = s.get(FactorWeight, key)
        w.points, w.source, w.updated_at = float(points), source, datetime.now(timezone.utc)


def save_estimate(key: str, points: float | None, se: float | None, n: int) -> None:
    get_weights()
    with session_scope() as s:
        w = s.get(FactorWeight, key)
        w.est_points, w.est_se, w.est_n = points, se, n
        w.est_at = datetime.now(timezone.utc)


def set_game_factors(game_id: int, team_id: int, values: dict[str, float],
                     note: str | None = None) -> None:
    """Replace one team's factors for one game. Zero/empty values are removed."""
    with session_scope() as s:
        s.execute(delete(GameFactor).where(GameFactor.game_id == game_id,
                                           GameFactor.team_id == team_id))
        for key, value in values.items():
            f = BY_KEY.get(key)
            if f is None or not value:
                continue
            v = 1.0 if f.kind == "bool" else float(max(0, min(f.max_count, value)))
            s.add(GameFactor(game_id=game_id, team_id=team_id, factor_key=key, value=v,
                             note=note or None))
        if note and not any(values.values()):  # keep a note even with no factors set
            s.add(GameFactor(game_id=game_id, team_id=team_id, factor_key="note", value=0.0,
                             note=note))


def factors_for_games(game_ids: list[int]) -> tuple[FactorMap, dict[tuple[int, int], str]]:
    """Factor values and notes, keyed by game then team."""
    out: FactorMap = {}
    notes: dict[tuple[int, int], str] = {}
    if not game_ids:
        return out, notes
    with session_scope() as s:
        for gf in s.scalars(select(GameFactor).where(GameFactor.game_id.in_(game_ids))):
            if gf.note:
                notes[(gf.game_id, gf.team_id)] = gf.note
            if gf.factor_key in BY_KEY:
                out.setdefault(gf.game_id, {}).setdefault(gf.team_id, {})[gf.factor_key] = gf.value
    return out, notes


def adjustment(home: dict[str, float], away: dict[str, float], weights: dict[str, float]) -> float:
    """Points added to the home team's predicted margin."""
    side = lambda vals: sum(v * weights.get(k, 0.0) for k, v in vals.items())
    return side(home) - side(away)


def describe(values: dict[str, float]) -> list[str]:
    """Short badges, e.g. ['QB out', '3 starters out']."""
    out = []
    for f in FACTORS:
        v = values.get(f.key)
        if not v:
            continue
        short = {"qb_out": "QB out", "starters_out": "starters out", "coach_change": "HC gone",
                 "coordinators_out": "coord. gone", "near_home": "near home"}[f.key]
        out.append(short if f.kind == "bool" else f"{int(v)} {short}")
    return out
