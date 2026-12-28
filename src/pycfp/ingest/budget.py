"""The single gate for outbound SportsDataverse calls.

SportsDataverse allows ~1000 calls/month, so every call made by an adapter goes through
`fetch()`:

1. If the raw parquet cache already has the result, return it (no call).
2. In dry-run mode, record the planned call and return None (no call).
3. Otherwise check the monthly budget, make the call, log it in `api_call`,
   and write the result to the raw cache before returning it.
"""

from __future__ import annotations

import hashlib
import json
import logging
import warnings
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import polars as pl
from sqlalchemy import func, select

from pycfp.config import get_settings
from pycfp.db.models import ApiCall
from pycfp.db.session import session_scope

log = logging.getLogger(__name__)


class BudgetExceeded(RuntimeError):
    """Raised instead of making a call that would exceed the monthly limit."""


@dataclass
class PlannedCall:
    sport: str
    function: str
    params: dict[str, Any]


@dataclass
class _DryRun:
    calls: list[PlannedCall] = field(default_factory=list)


_dry_run: _DryRun | None = None


@contextmanager
def dry_run() -> Iterator[list[PlannedCall]]:
    """Within this block, `fetch` records the calls it would make instead of making them."""
    global _dry_run
    prev, _dry_run = _dry_run, _DryRun()
    try:
        yield _dry_run.calls
    finally:
        _dry_run = prev


def in_dry_run() -> bool:
    return _dry_run is not None


def _month_start(now: datetime) -> datetime:
    return now.replace(day=1, hour=0, minute=0, second=0, microsecond=0)


def calls_this_month(now: datetime | None = None) -> int:
    now = now or datetime.now(timezone.utc)
    with session_scope() as s:
        return s.scalar(
            select(func.count(ApiCall.id)).where(ApiCall.called_at >= _month_start(now))
        ) or 0


def usage_by_function(now: datetime | None = None) -> list[tuple[str, int]]:
    now = now or datetime.now(timezone.utc)
    with session_scope() as s:
        rows = s.execute(
            select(ApiCall.function, func.count(ApiCall.id))
            .where(ApiCall.called_at >= _month_start(now))
            .group_by(ApiCall.function)
            .order_by(func.count(ApiCall.id).desc())
        ).all()
    return [(f, n) for f, n in rows]


def _params_hash(function: str, params: dict[str, Any]) -> str:
    blob = json.dumps({"f": function, "p": params}, sort_keys=True, default=str)
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def cache_path(sport: str, dataset: str, key: str) -> Path:
    return get_settings().raw_cache_dir / sport / dataset / f"{key}.parquet"


def cache_age(path: Path) -> timedelta | None:
    if not path.exists():
        return None
    mtime = datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc)
    return datetime.now(timezone.utc) - mtime


def _check_budget(priority: str) -> None:
    settings = get_settings()
    used = calls_this_month()
    # Bulk (historical) loads may not dip into the reserve kept for current-season refreshes.
    limit = settings.api_monthly_limit
    if priority == "bulk":
        limit -= settings.api_reserve
    if used >= limit:
        raise BudgetExceeded(
            f"SportsDataverse budget reached: {used} calls this month "
            f"(limit {limit} for {priority} calls)."
        )
    if used + 1 >= settings.api_monthly_limit * settings.api_warn_fraction:
        warnings.warn(
            f"SportsDataverse usage at {used + 1}/{settings.api_monthly_limit} calls this month",
            stacklevel=3,
        )


def fetch(
    fn: Callable[..., Any],
    *,
    sport: str,
    dataset: str,
    cache_key: str,
    max_age: timedelta | None = None,
    priority: str = "bulk",
    force: bool = False,
    **params: Any,
) -> pl.DataFrame | None:
    """Return `fn(**params)` as a polars DataFrame, using the raw cache when possible.

    max_age: refetch when the cached file is older than this (None = never expires,
             which is right for completed seasons).
    priority: "bulk" (historical loads, cannot use the reserve) or "refresh"
              (current-season lines/schedule, may use the reserve).
    """
    path = cache_path(sport, dataset, cache_key)
    age = cache_age(path)
    if not force and age is not None and (max_age is None or age <= max_age):
        return pl.read_parquet(path)

    function = getattr(fn, "__name__", str(fn))
    if _dry_run is not None:
        planned = PlannedCall(sport, function, params)
        # Datasets sharing one response (cache_as) would make it once: count it once.
        if planned not in _dry_run.calls:
            _dry_run.calls.append(planned)
        return None

    _check_budget(priority)
    record = ApiCall(
        sport=sport,
        function=function,
        params_hash=_params_hash(function, params),
        params=json.dumps(params, sort_keys=True, default=str),
    )
    try:
        result = fn(**params)
    except Exception as exc:  # the attempt still counts against the quota
        record.ok, record.error = False, repr(exc)[:2000]
        with session_scope() as s:
            s.add(record)
        raise

    df = _to_polars(result)
    record.rows_returned = df.height
    with session_scope() as s:
        s.add(record)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(path)
    log.info("fetched %s(%s): %d rows -> %s", function, params, df.height, path)
    return df


def _to_polars(result: Any) -> pl.DataFrame:
    if isinstance(result, pl.DataFrame):
        return result
    if result is None:
        return pl.DataFrame()
    if hasattr(result, "to_dict") and hasattr(result, "columns"):  # pandas
        return pl.from_pandas(result)
    if isinstance(result, list):
        return pl.DataFrame(result)
    if isinstance(result, dict):  # raw ESPN payload: keep it as one JSON row
        return pl.DataFrame({"raw_json": [json.dumps(result, default=str)]})
    raise TypeError(f"Unsupported SportsDataverse result type: {type(result)!r}")
