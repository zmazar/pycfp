"""Grade ATS confidence picks and summarize. Results are written back to `pick`, so the DB keeps
a permanent record (pick, line, edge, strategy version, outcome) for future analysis."""

from __future__ import annotations

from dataclasses import dataclass

from sqlalchemy import select

from pycfp.db.models import Game, Pick
from pycfp.db.session import session_scope
from pycfp.model.picks import grade


def grade_set(set_id: int) -> int:
    """Grade every pick whose game is final. Returns the number graded."""
    n = 0
    with session_scope() as s:
        for p, g in s.execute(
            select(Pick, Game).join(Game, Game.id == Pick.game_id).where(Pick.pick_set_id == set_id)
        ).all():
            line = p.spread_at_pick if p.spread_at_pick is not None else p.spread
            if not g.completed or g.home_score is None or line is None:
                p.result, p.points_earned = None, None
                continue
            p.result, p.points_earned = grade(
                p.picked_team_id == g.home_team_id, g.home_score, g.away_score, line,
                p.confidence_pts or 0)
            n += 1
    return n


@dataclass
class Summary:
    games: int
    wins: int
    losses: int
    pushes: int
    pending: int
    points: int
    max_points: int  # N(N+1)/2
    graded_max: int  # max points among graded games
    still_possible: int  # confidence of pending games

    @property
    def record(self) -> str:
        return f"{self.wins}-{self.losses}" + (f"-{self.pushes}" if self.pushes else "")

    @property
    def pct_of_graded(self) -> float | None:
        return self.points / self.graded_max if self.graded_max else None

    @property
    def pct_of_max(self) -> float | None:
        return self.points / self.max_points if self.max_points else None


def summary(set_id: int) -> Summary:
    with session_scope() as s:
        picks = list(s.scalars(select(Pick).where(Pick.pick_set_id == set_id)))
    graded = [p for p in picks if p.result is not None]
    pending = [p for p in picks if p.result is None]
    return Summary(
        games=len(picks),
        wins=sum(p.result == "win" for p in graded),
        losses=sum(p.result == "loss" for p in graded),
        pushes=sum(p.result == "push" for p in graded),
        pending=len(pending),
        points=sum(p.points_earned or 0 for p in graded),
        max_points=len(picks) * (len(picks) + 1) // 2,
        graded_max=sum(p.confidence_pts or 0 for p in graded),
        still_possible=sum(p.confidence_pts or 0 for p in pending),
    )
