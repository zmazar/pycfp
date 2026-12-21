from datetime import date

import polars as pl
from sqlalchemy import func, select

from pycfp.db.models import BettingLine, Game, Team, TeamGameStat
from pycfp.db.session import session_scope
from pycfp.ingest import budget
from pycfp.ingest.sync import sync
from pycfp.sports.base import DatasetSpec
from pycfp.sports.cfb import norm_games


class Loader:
    def __init__(self, name, make):
        self.__name__, self.make, self.calls = name, make, 0

    def __call__(self, seasons):
        self.calls += 1
        return self.make(seasons)


def raw_schedule(season):
    return pl.DataFrame({
        "game_id": [1 + season * 10, 2 + season * 10], "season": [season] * 2, "week": [5, 1],
        "season_type": ["regular", "postseason"], "start_date": ["2025-10-01T17:00:00.000Z"] * 2,
        "home_id": [10, 10], "away_id": [20, 30], "home_team": ["A", "A"],
        "away_team": ["B", "C"], "home_abbreviation": ["A", "A"], "away_abbreviation": ["B", "C"],
        "home_conference": ["X", "X"], "away_conference": ["Y", "Z"],
        "neutral_site": [False, True], "home_points": [21, 30], "away_points": [14, 31],
        "completed": [True, True], "playoff_bowl_name": [None, None],
        "notes": [None, "Test Bowl"], "playoff_round": [None, None], "fbs_game": [True, True],
    })


class FakeAdapter:
    sport, margin_sigma, home_field = "cfb", 14.0, 2.5

    def __init__(self):
        self.sched = Loader("load_sched", raw_schedule)
        self.lines = Loader("load_lines", lambda s: pl.DataFrame(
            {"game_source_id": [str(2 + s * 10)], "provider": ["p"], "spread": [-3.5],
             "over_under": [50.0], "home_ml": [None], "away_ml": [None]}))
        self.box = Loader("load_box", lambda s: pl.DataFrame(
            {"team_source_id": ["10", "20"], "game_source_id": [str(1 + s * 10)] * 2,
             "season": [s, s], "stat_key": ["yds", "yds"], "value": [400.0, 300.0]}))

    def current_season(self, today: date | None = None) -> int:
        return 2026

    def datasets(self):
        ident = lambda df, season: df
        return [
            DatasetSpec("box", "team_game_stat", self.box, ident),
            DatasetSpec("lines", "lines", self.lines, ident, live=True),
            DatasetSpec("schedule", "games", self.sched, norm_games, live=True),
        ]


def counts():
    with session_scope() as s:
        return tuple(s.scalar(select(func.count(m.id))) for m in (Team, Game, BettingLine, TeamGameStat))


def test_sync_is_idempotent_and_call_efficient():
    a = FakeAdapter()
    sync(a, [2024, 2025])
    first = counts()
    assert first == (3, 4, 2, 4)
    assert budget.calls_this_month() == 6

    results = sync(a, [2024, 2025])  # past seasons already synced: no calls, no writes
    assert {r.action for r in results} == {"skipped"}
    assert counts() == first
    assert budget.calls_this_month() == 6


def test_reingest_from_cache_makes_no_calls():
    a = FakeAdapter()
    sync(a, [2024])
    with session_scope() as s:  # simulate a wiped database, raw cache kept
        for m in (TeamGameStat, BettingLine, Game, Team):
            s.execute(m.__table__.delete())
        from pycfp.db.models import FetchLog
        s.execute(FetchLog.__table__.delete())
    results = sync(a, [2024])
    assert {r.action for r in results} == {"cached"}
    assert counts() == (3, 2, 1, 2)
    assert budget.calls_this_month() == 3


def test_bowl_flag_and_event_name():
    sync(FakeAdapter(), [2025])
    with session_scope() as s:
        bowl = s.scalar(select(Game).where(Game.is_postseason_event.is_(True)))
    assert bowl.event_name == "Test Bowl" and bowl.neutral_site


def test_dry_run_writes_nothing():
    with budget.dry_run() as planned:
        sync(FakeAdapter(), [2024])
    assert len(planned) == 3 and counts() == (0, 0, 0, 0)


def test_espn_scoreboard_odds_parser():
    import json

    from pycfp.sports.cfb import norm_espn_scoreboard_odds

    payload = {"events": [
        {"id": "9", "competitions": [{"odds": [{
            "provider": {"name": "DraftKings"}, "spread": -6.5, "overUnder": 53.5,
            "moneyline": {"home": {"close": {"odds": "-238"}}, "away": {"close": {"odds": "+195"}}},
        }]}]},
        {"id": "10", "competitions": [{}]},  # TBD playoff slot: no odds
    ]}
    out = norm_espn_scoreboard_odds(pl.DataFrame({"raw_json": [json.dumps(payload)]}), 2026)
    assert out.to_dicts() == [{"game_source_id": "9", "provider": "DraftKings", "spread": -6.5,
                               "over_under": 53.5, "home_ml": -238.0, "away_ml": 195.0}]


def test_current_only_dataset_skipped_for_past_seasons():
    a = FakeAdapter()
    live = Loader("load_live", lambda **kw: pl.DataFrame())
    specs = a.datasets()
    a.datasets = lambda: [*specs, DatasetSpec("live", "lines", live, lambda df, s: df,
                                              live=True, current_only=True,
                                              params=lambda s: {"dates": s})]
    with budget.dry_run() as planned:
        sync(a, [2025, 2026])
    assert [p.function for p in planned].count("load_live") == 1


def test_norm_games_infers_cfp_round_from_notes():
    notes = [
        "College Football Playoff Quarterfinal at the Rose Bowl Presented by Prudential",
        "College Football Playoff First Round Game",
        "College Football Playoff Semifinal at the Vrbo Fiesta Bowl",
        "CFP National Championship Pres. by AT&T",
        "FCS Championship - Semifinals",
        "Capital One Orange Bowl",
        None,
    ]
    n = len(notes)
    raw = raw_schedule(2026)[[1] * n].with_columns(
        pl.Series("game_id", range(n)), pl.Series("notes", notes),
        pl.Series("playoff_round", ["quarterfinal"] + [None] * (n - 1), pl.String),
    )
    got = dict(norm_games(raw, 2026).select("source_id", "playoff_round").iter_rows())
    assert [got[str(i)] for i in range(n)] == [
        "quarterfinal", "first_round", "semifinal", "championship", None, None, None]
