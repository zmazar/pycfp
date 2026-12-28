"""Generic "fetch as needed" sync: adapter datasets -> budget gate -> canonical frames -> DB.

Decision per (dataset, season):
  past season, already in fetch_log            -> skip (no call, no DB work)
  current season, live dataset, cache < TTL    -> skip
  current season, live dataset, cache stale    -> refresh call (priority "refresh")
  not in fetch_log but cached on disk          -> ingest from cache (no call)
  otherwise                                    -> one bulk call
"""

from __future__ import annotations

import logging
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

import polars as pl
from sqlalchemy import delete, insert, select, update
from sqlalchemy.orm import Session

from pycfp.config import get_settings
from pycfp.db.models import (
    BettingLine,
    FetchLog,
    Game,
    Team,
    TeamGameStat,
    TeamRating,
    TeamStat,
)
from pycfp.db.session import session_scope
from pycfp.ingest import budget
from pycfp.sports.base import KIND_ORDER, DatasetSpec, SportAdapter

log = logging.getLogger(__name__)
CHUNK = 5000


@dataclass
class SyncResult:
    dataset: str
    season: int
    action: str  # skipped / cached / fetched / planned / failed
    rows: int = 0
    detail: str = ""


def sync(
    adapter: SportAdapter,
    seasons: Iterable[int],
    *,
    datasets: Iterable[str] | None = None,
    force: bool = False,
    refresh_stats: bool = False,
) -> list[SyncResult]:
    """Sync the given seasons. `force` refetches everything; `refresh_stats` refetches the
    current season's non-live datasets (do this once after conference championships)."""
    current = adapter.current_season()
    ttl = timedelta(hours=get_settings().current_season_ttl_hours)
    specs = sorted(adapter.datasets(), key=lambda s: KIND_ORDER.index(s.kind))
    if datasets:
        wanted = set(datasets)
        specs = [s for s in specs if s.name in wanted]

    results: list[SyncResult] = []
    for season in sorted(seasons):
        for spec in specs:
            if spec.current_only and season < current:
                continue
            results.append(
                _sync_one(adapter, spec, season, current, ttl, force, refresh_stats)
            )
    return results


def _sync_one(adapter, spec: DatasetSpec, season, current, ttl, force, refresh_stats):
    sport = adapter.sport
    is_current = season >= current
    logged = _fetch_log(sport, spec.name, season)
    path = budget.cache_path(sport, spec.cache_name, str(season))
    age = budget.cache_age(path)

    refetch = force or (is_current and refresh_stats and not spec.live)
    max_age = ttl if (is_current and spec.live) else None
    stale = age is None or (max_age is not None and age > max_age)

    if logged and not refetch and not stale and not _cache_newer(path, logged):
        return SyncResult(spec.name, season, "skipped")

    try:
        raw = budget.fetch(
            spec.loader,
            sport=sport,
            dataset=spec.cache_name,
            cache_key=str(season),
            max_age=max_age,
            priority="refresh" if is_current else "bulk",
            force=refetch,
            **spec.loader_kwargs(season),
        )
    except budget.BudgetExceeded:
        raise
    except Exception as exc:  # one bad dataset should not stop the rest
        log.exception("fetch failed: %s %s", spec.name, season)
        return SyncResult(spec.name, season, "failed", detail=repr(exc)[:200])

    if raw is None:  # dry run: a call would be made
        return SyncResult(spec.name, season, "planned")
    if budget.in_dry_run():  # dry run: would ingest from cache, no call
        return SyncResult(spec.name, season, "cached", raw.height, "dry run: not written")
    action = "cached" if (age is not None and not refetch and not stale) else "fetched"
    if raw.is_empty():
        return SyncResult(spec.name, season, action, 0, "no rows (not published yet?)")

    frame = spec.normalize(raw, season)
    with session_scope() as s:
        n = WRITERS[spec.kind](s, sport, spec.name, season, frame)
        _log_fetch(s, sport, spec.name, season, n)
    return SyncResult(spec.name, season, action, n)


# ---------- fetch_log ----------

def _cache_newer(path, logged: FetchLog) -> bool:
    """True when the raw cache was rewritten after this dataset was last ingested. Happens
    when datasets share a response (cache_as): the first one refetches, and the others must
    still ingest the new file instead of treating it as already seen."""
    if not path.exists():
        return False
    ingested = logged.fetched_at
    if ingested.tzinfo is None:  # SQLite hands back naive datetimes; they are stored in UTC
        ingested = ingested.replace(tzinfo=timezone.utc)
    return datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc) > ingested


def _fetch_log(sport: str, dataset: str, season: int) -> FetchLog | None:
    with session_scope() as s:
        return s.scalar(
            select(FetchLog).where(
                FetchLog.sport == sport, FetchLog.dataset == dataset, FetchLog.season == season
            )
        )


def _log_fetch(s: Session, sport: str, dataset: str, season: int, rows: int) -> None:
    row = s.scalar(
        select(FetchLog).where(
            FetchLog.sport == sport, FetchLog.dataset == dataset, FetchLog.season == season
        )
    )
    now = datetime.now(timezone.utc)
    if row:
        row.fetched_at, row.row_count = now, rows
    else:
        s.add(FetchLog(sport=sport, dataset=dataset, season=season, fetched_at=now, row_count=rows))


# ---------- writers: canonical frame -> tables ----------

def _rows(df: pl.DataFrame) -> list[dict]:
    return df.to_dicts()


def _bulk_insert(s: Session, model, rows: list[dict]) -> None:
    for i in range(0, len(rows), CHUNK):
        s.execute(insert(model), rows[i : i + CHUNK])


def _team_ids(s: Session, sport: str) -> dict[str, int]:
    return dict(s.execute(select(Team.source_id, Team.id).where(Team.sport == sport)).all())


def _game_ids(s: Session, sport: str, season: int) -> dict[str, int]:
    return dict(
        s.execute(
            select(Game.source_id, Game.id).where(Game.sport == sport, Game.season == season)
        ).all()
    )


def _upsert(s: Session, model, sport: str, rows: list[dict], existing: dict[str, int]) -> None:
    new = [r | {"sport": sport} for r in rows if r["source_id"] not in existing]
    old = [r | {"id": existing[r["source_id"]]} for r in rows if r["source_id"] in existing]
    _bulk_insert(s, model, new)
    if old:
        s.execute(update(model), old)


def write_teams(s: Session, sport, dataset, season, df: pl.DataFrame) -> int:
    _upsert(s, Team, sport, _rows(df), _team_ids(s, sport))
    return df.height


def _ensure_teams_from_games(s: Session, sport: str, df: pl.DataFrame) -> dict[str, int]:
    """Create any team referenced by a game but missing from the teams dataset."""
    ids = _team_ids(s, sport)
    sides = [
        df.select(
            pl.col(f"{side}_source_id").alias("source_id"),
            pl.col(f"{side}_name").alias("name"),
            pl.col(f"{side}_abbreviation").alias("abbreviation"),
            pl.col(f"{side}_conference").alias("conference"),
        )
        for side in ("home", "away")
    ]
    teams = pl.concat(sides).drop_nulls("source_id").unique("source_id", keep="last")
    missing = teams.filter(~pl.col("source_id").is_in(list(ids)))
    if missing.height:
        _bulk_insert(s, Team, [r | {"sport": sport} for r in _rows(missing)])
        ids = _team_ids(s, sport)
    return ids


GAME_COLS = (
    "source_id", "season", "season_type", "week", "start_date", "neutral_site",
    "home_conference", "away_conference", "home_score", "completed",
    "away_score", "event_name", "playoff_round", "is_postseason_event",
)


def write_games(s: Session, sport, dataset, season, df: pl.DataFrame) -> int:
    team_ids = _ensure_teams_from_games(s, sport, df)
    rows = []
    for r in _rows(df):
        home, away = team_ids.get(r["home_source_id"]), team_ids.get(r["away_source_id"])
        if home is None or away is None:
            continue
        rows.append({k: r[k] for k in GAME_COLS} | {"home_team_id": home, "away_team_id": away})
    existing = dict(
        s.execute(select(Game.source_id, Game.id).where(Game.sport == sport)).all()
    )
    _upsert(s, Game, sport, rows, existing)
    return len(rows)


def write_lines(s: Session, sport, dataset, season, df: pl.DataFrame) -> int:
    """Replace each (game, provider) line that the new data has. Lines missing from it are
    kept: ESPN drops a game's odds once it kicks off, and that last line is the one the
    game is graded against."""
    game_ids = _game_ids(s, sport, season)
    now = datetime.now(timezone.utc)
    rows = [
        {k: v for k, v in r.items() if k != "game_source_id"}
        | {"game_id": game_ids[r["game_source_id"]], "fetched_at": now}
        for r in _rows(df)
        if r["game_source_id"] in game_ids
    ]
    by_provider: dict[str, set[int]] = {}
    for r in rows:
        by_provider.setdefault(r["provider"], set()).add(r["game_id"])
    for provider, ids in by_provider.items():
        s.execute(delete(BettingLine).where(
            BettingLine.provider == provider, BettingLine.game_id.in_(ids)))
    _bulk_insert(s, BettingLine, rows)
    return len(rows)


def write_scores(s: Session, sport, dataset, season, df: pl.DataFrame) -> int:
    """Update scores/completion of games that already exist (never creates games)."""
    ids = _game_ids(s, sport, season)
    rows = [
        {"id": ids[r["source_id"]], "home_score": r["home_score"], "away_score": r["away_score"],
         "completed": r["completed"]}
        for r in _rows(df) if r["source_id"] in ids
    ]
    if rows:
        s.execute(update(Game), rows)
    return len(rows)


def _write_long(s, model, sport, dataset, season, df, *, per_game: bool) -> int:
    team_ids = _team_ids(s, sport)
    game_ids = _game_ids(s, sport, season) if per_game else {}
    # Only this sport's rows: team ids are per-sport, so filter through them.
    s.execute(
        delete(model).where(
            model.season == season,
            model.source == dataset,
            model.team_id.in_(select(Team.id).where(Team.sport == sport)),
        )
    )
    rows = []
    for r in _rows(df):
        tid = team_ids.get(r.pop("team_source_id"))
        if tid is None:
            continue
        if per_game:
            gid = game_ids.get(r.pop("game_source_id"))
            if gid is None:
                continue
            r["game_id"] = gid
        rows.append(r | {"team_id": tid, "source": dataset, "season": season})
    _bulk_insert(s, model, rows)
    return len(rows)


def write_team_stat(s, sport, dataset, season, df):
    return _write_long(s, TeamStat, sport, dataset, season, df, per_game=False)


def write_team_rating(s, sport, dataset, season, df):
    return _write_long(s, TeamRating, sport, dataset, season, df, per_game=False)


def write_team_game_stat(s, sport, dataset, season, df):
    return _write_long(s, TeamGameStat, sport, dataset, season, df, per_game=True)


WRITERS = {
    "teams": write_teams,
    "games": write_games,
    "lines": write_lines,
    "scores": write_scores,
    "team_stat": write_team_stat,
    "team_rating": write_team_rating,
    "team_game_stat": write_team_game_stat,
}
