"""Game queries shared by the CLI and (later) the web API."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

from sqlalchemy import select
from sqlalchemy.orm import aliased, selectinload

from pycfp.db.models import Game, Team
from pycfp.db.session import session_scope

# Preferred line provider when a game has several.
PROVIDER_PRIORITY = ("core_odds_api", "DraftKings", "consensus", "default")


@dataclass
class GameRow:
    game_id: int
    start_date: datetime | None
    home: str
    away: str
    spread: float | None  # home-relative
    over_under: float | None
    home_score: int | None
    away_score: int | None
    event: str | None
    playoff_round: str | None


def list_games(sport: str, season: int, *, postseason_only: bool = True) -> list[GameRow]:
    home, away = aliased(Team), aliased(Team)
    q = (
        select(Game, home.name, away.name)
        .join(home, Game.home_team_id == home.id)
        .join(away, Game.away_team_id == away.id)
        .where(Game.sport == sport, Game.season == season)
        .options(selectinload(Game.lines))
        .order_by(Game.start_date)
    )
    if postseason_only:
        q = q.where(Game.is_postseason_event.is_(True))
    out = []
    with session_scope() as s:
        for g, home_name, away_name in s.execute(q).all():
            line = min(
                g.lines,
                key=lambda ln: PROVIDER_PRIORITY.index(ln.provider)
                if ln.provider in PROVIDER_PRIORITY else len(PROVIDER_PRIORITY),
                default=None,
            )
            out.append(GameRow(
                g.id, g.start_date, home_name, away_name,
                line.spread if line else None, line.over_under if line else None,
                g.home_score, g.away_score, g.event_name, g.playoff_round,
            ))
    return out
