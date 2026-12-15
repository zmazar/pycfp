"""Sport adapter interface.

An adapter tells the generic sync engine which datasets exist for a sport, how to load each
one (always through the budget gate) and how to turn the raw frame into one of the
canonical shapes below. Nothing outside `pycfp.sports` imports sportsdataverse.

Canonical frames, by DatasetSpec.kind (source ids are strings):
  teams          source_id, name, abbreviation, conference
  games          source_id, season, season_type, week, start_date (UTC datetime),
                 home_source_id, away_source_id, home_name, away_name, neutral_site,
                 home_score, away_score, event_name, playoff_round, is_postseason_event
  lines          game_source_id, provider, spread (home-relative), over_under, home_ml, away_ml
  scores         source_id (game), home_score, away_score, completed
  team_stat      team_source_id, season, stat_key, value
  team_rating    team_source_id, season, system, as_of, value
  team_game_stat team_source_id, game_source_id, season, stat_key, value
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import date
from typing import Any, Literal, Protocol

import polars as pl

Kind = Literal["teams", "games", "lines", "scores", "team_stat", "team_rating", "team_game_stat"]

# Order matters: teams and games must exist before rows that reference them.
KIND_ORDER: tuple[Kind, ...] = (
    "teams", "games", "lines", "scores", "team_stat", "team_rating", "team_game_stat"
)


@dataclass(frozen=True)
class DatasetSpec:
    name: str  # dataset name, used for the cache path and fetch_log
    kind: Kind
    loader: Callable[..., Any]  # sportsdataverse function, called as loader(seasons=season)
    normalize: Callable[[pl.DataFrame, int], pl.DataFrame]  # (raw, season) -> canonical frame
    live: bool = False  # True: changes during the season (schedule, lines) -> refreshed on a TTL
    current_only: bool = False  # only fetched for the current season (e.g. live ESPN odds)
    params: Callable[[int], dict[str, Any]] | None = None  # loader kwargs; default seasons=season
    cache_as: str | None = None  # share another dataset's raw response (no extra call)

    @property
    def cache_name(self) -> str:
        return self.cache_as or self.name

    def loader_kwargs(self, season: int) -> dict[str, Any]:
        return self.params(season) if self.params else {"seasons": season}


class SportAdapter(Protocol):
    sport: str
    margin_sigma: float  # std-dev of (actual - predicted) margin, for win probabilities
    home_field: float  # points for a true home game (0 at neutral sites)

    def current_season(self, today: date | None = None) -> int: ...

    def datasets(self) -> list[DatasetSpec]: ...


_REGISTRY: dict[str, Callable[[], SportAdapter]] = {}


def register(sport: str):
    def deco(factory: Callable[[], SportAdapter]):
        _REGISTRY[sport] = factory
        return factory

    return deco


def get_adapter(sport: str) -> SportAdapter:
    if sport not in _REGISTRY:
        import pycfp.sports.cfb  # noqa: F401  (registers adapters on import)
    try:
        return _REGISTRY[sport]()
    except KeyError:
        raise ValueError(f"Unknown sport {sport!r}; known: {sorted(_REGISTRY)}") from None


# ---------- shared normalization helpers ----------

ID_COLS = {"season", "season_type", "season_type_id", "week", "game_id", "team_id"}


def melt_numeric(
    df: pl.DataFrame, id_cols: list[str], *, prefix: str = "", exclude: set[str] = frozenset()
) -> pl.DataFrame:
    """Wide numeric columns -> long (id_cols..., stat_key, value). Non-numeric columns are dropped."""
    value_cols = [
        c for c, t in zip(df.columns, df.dtypes)
        if c not in id_cols and c not in exclude and c not in ID_COLS and t.is_numeric()
    ]
    if not value_cols:
        return pl.DataFrame()
    long = df.select(id_cols + [pl.col(c).cast(pl.Float64) for c in value_cols]).unpivot(
        index=id_cols, on=value_cols, variable_name="stat_key", value_name="value"
    )
    if prefix:
        long = long.with_columns((pl.lit(prefix) + pl.col("stat_key")).alias("stat_key"))
    return long.filter(pl.col("value").is_not_null() & pl.col("value").is_finite())
