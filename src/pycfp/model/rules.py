"""User rules: adjustments applied between the model and the user's overrides.

The user will define rules later. A rule receives the game and the model's prediction and
returns a (possibly) adjusted prediction; enable rules per pick set (pick_set.rules,
comma-separated names).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass


@dataclass
class Prediction:
    game_id: int
    home: str
    away: str
    event: str | None
    spread: float
    pred_margin: float

    @property
    def ats_edge(self) -> float:
        return self.pred_margin + self.spread


Rule = Callable[[Prediction], Prediction]
RULES: dict[str, Rule] = {}


def rule(name: str):
    """Decorator: @rule("my_rule") registers a rule."""

    def deco(fn: Rule) -> Rule:
        RULES[name] = fn
        return fn

    return deco


def apply_rules(pred: Prediction, enabled: list[str]) -> Prediction:
    for name in enabled:
        if name not in RULES:
            raise KeyError(f"Unknown rule {name!r}; known: {sorted(RULES)}")
        pred = RULES[name](pred)
    return pred
