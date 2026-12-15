"""Pure pick logic (no DB): confidence assignment and ATS grading."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Slot:
    game_id: int
    edge: float  # |ats_edge|: how strongly the strategy likes its side
    pinned: int | None = None  # confidence fixed by a lock or a user override


def assign_confidence(slots: list[Slot]) -> dict[int, int]:
    """Confidence 1..N. Pinned values stay put (first pin wins on a clash; pins outside 1..N
    are ignored); every other game gets the free values in order of edge, biggest edge ->
    highest free value."""
    n = len(slots)
    taken: dict[int, int] = {}
    for s in slots:
        if s.pinned is not None and 1 <= s.pinned <= n and s.pinned not in taken.values():
            taken[s.game_id] = s.pinned
    free = sorted(set(range(1, n + 1)) - set(taken.values()))
    rest = sorted((s for s in slots if s.game_id not in taken), key=lambda s: (s.edge, -s.game_id))
    out = dict(taken)
    for s, value in zip(rest, free):
        out[s.game_id] = value
    return out


def grade(picked_home: bool, home_score: int, away_score: int, spread: float,
          confidence: int) -> tuple[str, int]:
    """ATS result for one pick. spread is home-relative (-7 = home favored by 7)."""
    cover = (home_score - away_score) + spread  # > 0: home covered
    if cover == 0:
        return "push", 0
    won = (cover > 0) == picked_home
    return ("win", confidence) if won else ("loss", 0)
