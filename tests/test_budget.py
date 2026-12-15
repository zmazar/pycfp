from datetime import timedelta

import polars as pl
import pytest

from pycfp.ingest import budget


class FakeLoader:
    __name__ = "load_cfb_fake"

    def __init__(self):
        self.calls = 0

    def __call__(self, **kwargs):
        self.calls += 1
        return pl.DataFrame({"season": [kwargs["seasons"]], "x": [1]})


def _fetch(fn, season=2025, **kw):
    return budget.fetch(fn, sport="cfb", dataset="fake", cache_key=str(season), seasons=season, **kw)


def test_second_fetch_uses_cache():
    fn = FakeLoader()
    df1 = _fetch(fn)
    df2 = _fetch(fn)
    assert fn.calls == 1
    assert df1.equals(df2)
    assert budget.calls_this_month() == 1


def test_force_and_max_age_refetch():
    fn = FakeLoader()
    _fetch(fn)
    _fetch(fn, force=True)
    _fetch(fn, max_age=timedelta(seconds=-1))  # anything cached counts as stale
    assert fn.calls == 3


def test_dry_run_makes_no_calls():
    fn = FakeLoader()
    with budget.dry_run() as planned:
        assert _fetch(fn) is None
    assert fn.calls == 0
    assert [p.function for p in planned] == ["load_cfb_fake"]
    assert budget.calls_this_month() == 0


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_refuses_at_limit(monkeypatch):
    monkeypatch.setenv("PYCFP_API_MONTHLY_LIMIT", "3")
    monkeypatch.setenv("PYCFP_API_RESERVE", "1")
    budget.get_settings.cache_clear()
    fn = FakeLoader()
    _fetch(fn, 2021)
    _fetch(fn, 2022)
    with pytest.raises(budget.BudgetExceeded):  # bulk calls cannot use the reserve
        _fetch(fn, 2023)
    _fetch(fn, 2026, priority="refresh")  # a current-season refresh can
    with pytest.raises(budget.BudgetExceeded):
        _fetch(fn, 2027, priority="refresh")
    assert fn.calls == 3


def test_warns_near_limit(monkeypatch):
    monkeypatch.setenv("PYCFP_API_MONTHLY_LIMIT", "10")
    monkeypatch.setenv("PYCFP_API_RESERVE", "0")
    budget.get_settings.cache_clear()
    fn = FakeLoader()
    for season in range(7):
        _fetch(fn, season)
    with pytest.warns(UserWarning, match="8/10"):
        _fetch(fn, 100)


def test_failed_call_is_counted():
    def load_cfb_broken(**kwargs):
        raise ConnectionError("boom")

    with pytest.raises(ConnectionError):
        budget.fetch(load_cfb_broken, sport="cfb", dataset="x", cache_key="1", seasons=1)
    assert budget.calls_this_month() == 1
