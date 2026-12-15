"""Sport-agnostic ORM models. Every sport-specific row carries a `sport` code ("cfb", "mbb")."""

from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    pass


class Team(Base):
    __tablename__ = "team"
    __table_args__ = (UniqueConstraint("sport", "source_id"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    sport: Mapped[str] = mapped_column(String(8), index=True)
    source_id: Mapped[str] = mapped_column(String(32))  # ESPN team id
    name: Mapped[str] = mapped_column(String(128))
    abbreviation: Mapped[str | None] = mapped_column(String(16))
    conference: Mapped[str | None] = mapped_column(String(64))


class Game(Base):
    __tablename__ = "game"
    __table_args__ = (UniqueConstraint("sport", "source_id"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    sport: Mapped[str] = mapped_column(String(8), index=True)
    source_id: Mapped[str] = mapped_column(String(32))  # ESPN game id
    season: Mapped[int] = mapped_column(Integer, index=True)
    season_type: Mapped[str] = mapped_column(String(16))  # regular / postseason
    week: Mapped[int | None] = mapped_column(Integer)
    start_date: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    home_team_id: Mapped[int] = mapped_column(ForeignKey("team.id"))
    away_team_id: Mapped[int] = mapped_column(ForeignKey("team.id"))
    neutral_site: Mapped[bool] = mapped_column(Boolean, default=False)
    home_conference: Mapped[str | None] = mapped_column(String(64))  # as of this game's season
    away_conference: Mapped[str | None] = mapped_column(String(64))
    home_score: Mapped[int | None] = mapped_column(Integer)
    away_score: Mapped[int | None] = mapped_column(Integer)
    completed: Mapped[bool] = mapped_column(Boolean, default=False)
    event_name: Mapped[str | None] = mapped_column(String(128))  # e.g. bowl name
    playoff_round: Mapped[str | None] = mapped_column(String(64))
    is_postseason_event: Mapped[bool] = mapped_column(Boolean, default=False, index=True)

    home_team: Mapped[Team] = relationship(foreign_keys=[home_team_id])
    away_team: Mapped[Team] = relationship(foreign_keys=[away_team_id])
    lines: Mapped[list[BettingLine]] = relationship(back_populates="game")


class BettingLine(Base):
    __tablename__ = "betting_line"
    __table_args__ = (UniqueConstraint("game_id", "provider"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    game_id: Mapped[int] = mapped_column(ForeignKey("game.id"), index=True)
    provider: Mapped[str] = mapped_column(String(64))
    spread: Mapped[float | None] = mapped_column(Float)  # home-relative: -7 = home favored by 7
    over_under: Mapped[float | None] = mapped_column(Float)
    home_ml: Mapped[float | None] = mapped_column(Float)
    away_ml: Mapped[float | None] = mapped_column(Float)
    fetched_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

    game: Mapped[Game] = relationship(back_populates="lines")


class TeamStat(Base):
    """Long-format stats so any sport's stat set fits without schema changes."""

    __tablename__ = "team_stat"
    __table_args__ = (UniqueConstraint("team_id", "season", "source", "stat_key"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    team_id: Mapped[int] = mapped_column(ForeignKey("team.id"), index=True)
    season: Mapped[int] = mapped_column(Integer, index=True)
    source: Mapped[str] = mapped_column(String(64))
    stat_key: Mapped[str] = mapped_column(String(96))
    value: Mapped[float | None] = mapped_column(Float)


class TeamGameStat(Base):
    """Per-game team stats (long format). Pre-bowl features aggregate only games before the bowl."""

    __tablename__ = "team_game_stat"
    __table_args__ = (UniqueConstraint("team_id", "game_id", "source", "stat_key"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    team_id: Mapped[int] = mapped_column(ForeignKey("team.id"), index=True)
    game_id: Mapped[int] = mapped_column(ForeignKey("game.id"), index=True)
    season: Mapped[int] = mapped_column(Integer, index=True)
    source: Mapped[str] = mapped_column(String(64))
    stat_key: Mapped[str] = mapped_column(String(96))
    value: Mapped[float | None] = mapped_column(Float)


class TeamRating(Base):
    """Rating snapshots. as_of is 'final' (may include postseason!) or a week label like 2-w15."""

    __tablename__ = "team_rating"
    __table_args__ = (UniqueConstraint("team_id", "season", "system", "as_of"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    team_id: Mapped[int] = mapped_column(ForeignKey("team.id"), index=True)
    season: Mapped[int] = mapped_column(Integer, index=True)
    source: Mapped[str] = mapped_column(String(64))
    system: Mapped[str] = mapped_column(String(32))  # sp, fpi, srs, power_index, model...
    value: Mapped[float | None] = mapped_column(Float)
    as_of: Mapped[str] = mapped_column(String(32), default="final")  # week label or date


class FetchLog(Base):
    """One row per (sport, dataset, season) that has been ingested; drives 'fetch as needed'."""

    __tablename__ = "fetch_log"
    __table_args__ = (UniqueConstraint("sport", "dataset", "season"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    sport: Mapped[str] = mapped_column(String(8))
    dataset: Mapped[str] = mapped_column(String(64))
    season: Mapped[int] = mapped_column(Integer)
    fetched_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    row_count: Mapped[int] = mapped_column(Integer, default=0)


class ApiCall(Base):
    """Every outbound SportsDataverse call, used to enforce the monthly budget."""

    __tablename__ = "api_call"

    id: Mapped[int] = mapped_column(primary_key=True)
    sport: Mapped[str] = mapped_column(String(8))
    function: Mapped[str] = mapped_column(String(96))
    params_hash: Mapped[str] = mapped_column(String(64))
    params: Mapped[str] = mapped_column(Text)
    called_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, index=True)
    rows_returned: Mapped[int | None] = mapped_column(Integer)
    ok: Mapped[bool] = mapped_column(Boolean, default=True)
    error: Mapped[str | None] = mapped_column(Text)


class StrategyVersion(Base):
    """A frozen pick strategy. Picks link here so results can be traced to the exact model."""

    __tablename__ = "strategy_version"
    __table_args__ = (UniqueConstraint("name", "version"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(64))
    version: Mapped[int] = mapped_column(Integer)
    sport: Mapped[str] = mapped_column(String(8))
    pool_type: Mapped[str] = mapped_column(String(24))
    trained_on: Mapped[str] = mapped_column(String(64))
    definition: Mapped[str] = mapped_column(Text)  # the strategy YAML
    frozen_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class PickSet(Base):
    __tablename__ = "pick_set"
    __table_args__ = (UniqueConstraint("name", "sport", "season"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(128))
    sport: Mapped[str] = mapped_column(String(8))
    season: Mapped[int] = mapped_column(Integer)
    pool_type: Mapped[str] = mapped_column(String(24))  # ats_confidence / confidence / ats
    rules: Mapped[str | None] = mapped_column(Text)  # comma-separated enabled rule names
    strategy_version_id: Mapped[int | None] = mapped_column(ForeignKey("strategy_version.id"))
    archived: Mapped[bool] = mapped_column(Boolean, default=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class Pick(Base):
    __tablename__ = "pick"
    __table_args__ = (UniqueConstraint("pick_set_id", "game_id"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    pick_set_id: Mapped[int] = mapped_column(ForeignKey("pick_set.id", ondelete="CASCADE"))
    game_id: Mapped[int] = mapped_column(ForeignKey("game.id"))
    picked_team_id: Mapped[int] = mapped_column(ForeignKey("team.id"))
    confidence_pts: Mapped[int | None] = mapped_column(Integer)
    source: Mapped[str] = mapped_column(String(16))  # model / rule / override
    win_prob: Mapped[float | None] = mapped_column(Float)
    cover_prob: Mapped[float | None] = mapped_column(Float)
    pred_margin: Mapped[float | None] = mapped_column(Float)
    ats_edge: Mapped[float | None] = mapped_column(Float)  # pred_margin + spread (home-relative)
    factor_adjustment: Mapped[float | None] = mapped_column(Float)  # home pts added by factors
    spread: Mapped[float | None] = mapped_column(Float)  # current line when generated
    spread_at_pick: Mapped[float | None] = mapped_column(Float)  # frozen when locked
    locked_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    result: Mapped[str | None] = mapped_column(String(8))  # win / loss / push
    points_earned: Mapped[int | None] = mapped_column(Integer)
    strategy_version_id: Mapped[int | None] = mapped_column(ForeignKey("strategy_version.id"))
    note: Mapped[str | None] = mapped_column(Text)


class Override(Base):
    __tablename__ = "override"
    __table_args__ = (UniqueConstraint("pick_set_id", "game_id"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    pick_set_id: Mapped[int] = mapped_column(ForeignKey("pick_set.id", ondelete="CASCADE"))
    game_id: Mapped[int] = mapped_column(ForeignKey("game.id"))
    picked_team_id: Mapped[int | None] = mapped_column(ForeignKey("team.id"))
    confidence_pts: Mapped[int | None] = mapped_column(Integer)
    note: Mapped[str | None] = mapped_column(Text)


class GameFactor(Base):
    """A per-game, per-team factor the user entered (e.g. QB out). Facts about the game, not a
    pick set, so every pick set and future analysis can use them."""

    __tablename__ = "game_factor"
    __table_args__ = (UniqueConstraint("game_id", "team_id", "factor_key"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    game_id: Mapped[int] = mapped_column(ForeignKey("game.id"), index=True)
    team_id: Mapped[int] = mapped_column(ForeignKey("team.id"))
    factor_key: Mapped[str] = mapped_column(String(32))
    value: Mapped[float] = mapped_column(Float)  # 1/0 for yes/no factors, a count otherwise
    note: Mapped[str | None] = mapped_column(Text)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class FactorWeight(Base):
    """Points a factor is worth (from the affected team's side), plus the latest data estimate."""

    __tablename__ = "factor_weight"

    factor_key: Mapped[str] = mapped_column(String(32), primary_key=True)
    points: Mapped[float] = mapped_column(Float)
    source: Mapped[str] = mapped_column(String(16), default="default")  # default / user / estimate
    est_points: Mapped[float | None] = mapped_column(Float)
    est_se: Mapped[float | None] = mapped_column(Float)
    est_n: Mapped[int | None] = mapped_column(Integer)
    est_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
