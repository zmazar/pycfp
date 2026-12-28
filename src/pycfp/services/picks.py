"""Pick sets for the ATS confidence pool: generate, override, reorder, lock, board."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone

from scipy.stats import norm
from sqlalchemy import delete, select

from pycfp.db.models import Game, Override, Pick, PickSet
from pycfp.db.session import session_scope
from pycfp.model import factors as fx
from pycfp.model import strategy as strat
from pycfp.model.picks import Slot, assign_confidence
from pycfp.model.rules import Prediction, apply_rules
from pycfp.services.games import list_games


class PickError(ValueError):
    pass


# ---------- pick sets ----------

def create_pick_set(name: str, sport: str, season: int, strategy_version_id: int | None = None,
                    rules: list[str] | None = None) -> int:
    if strategy_version_id is None:
        strategy_version_id = strat.load()["version_id"]
    with session_scope() as s:
        if s.scalar(select(PickSet).where(PickSet.name == name, PickSet.sport == sport,
                                          PickSet.season == season)):
            raise PickError(f"A pick set named {name!r} already exists for {sport} {season}")
        ps = PickSet(name=name, sport=sport, season=season, pool_type=strat.POOL_TYPE,
                     strategy_version_id=strategy_version_id,
                     rules=",".join(rules) if rules else None)
        s.add(ps)
        s.flush()
        return ps.id


def list_pick_sets(include_archived: bool = False) -> list[PickSet]:
    with session_scope() as s:
        q = select(PickSet).order_by(PickSet.season.desc(), PickSet.created_at.desc())
        if not include_archived:
            q = q.where(PickSet.archived.is_(False))
        return list(s.scalars(q))


def get_pick_set(set_id: int) -> PickSet:
    with session_scope() as s:
        ps = s.get(PickSet, set_id)
        if ps is None:
            raise PickError(f"Pick set {set_id} not found")
        return ps


def archive_pick_set(set_id: int, archived: bool = True) -> None:
    with session_scope() as s:
        s.get(PickSet, set_id).archived = archived


# ---------- generation ----------

def _started(game: Game, now: datetime) -> bool:
    start = game.start_date
    if start is not None and start.tzinfo is None:
        start = start.replace(tzinfo=timezone.utc)
    return game.completed or (start is not None and start <= now)


def generate(set_id: int) -> int:
    """(Re)build picks: strategy -> game factors -> rules -> overrides -> confidence 1..N.
    Locked picks, and picks on games that already started, never change."""
    ps = get_pick_set(set_id)
    definition = strat.load_version(ps.strategy_version_id)
    sigma = float(definition.get("sigma") or 14.0)
    rules = [r for r in (ps.rules or "").split(",") if r]
    preds = {r["game_id"]: r for r in strat.predict(ps.sport, ps.season, definition).to_dicts()}
    games = {g.game_id: g for g in list_games(ps.sport, ps.season, postseason_only=True)}
    pool = [gid for gid, g in games.items() if g.spread is not None and gid in preds]
    now = datetime.now(timezone.utc)

    with session_scope() as s:
        picked = set(s.scalars(select(Pick.game_id).where(Pick.pick_set_id == set_id)))
        game_rows = {g.id: g for g in s.scalars(
            select(Game).where(Game.id.in_(set(pool) | picked)))}
    factor_map, _ = fx.factors_for_games(pool)
    weights = fx.get_weights()

    with session_scope() as s:
        existing = {p.game_id: p for p in s.scalars(select(Pick).where(Pick.pick_set_id == set_id))}
        overrides = {o.game_id: o for o in s.scalars(
            select(Override).where(Override.pick_set_id == set_id))}

        frozen: dict[int, Pick] = {}
        for gid, p in existing.items():
            g = game_rows.get(gid)
            if p.locked_at is None and g is not None and _started(g, now):
                p.locked_at, p.spread_at_pick = now, p.spread_at_pick or p.spread
            if p.locked_at is not None:
                frozen[gid] = p
        # A frozen pick stays in the set even if its game left the pool (e.g. the source
        # dropped the line at kickoff): dropping it would delete a pick that is already in.
        pool += [gid for gid in frozen if gid not in pool]

        decided: dict[int, dict] = {}
        slots = []
        for gid in pool:
            if gid in frozen:
                slots.append(Slot(gid, abs(frozen[gid].ats_edge or 0), frozen[gid].confidence_pts))
                continue
            g, r, row = games[gid], preds[gid], game_rows[gid]
            teams = factor_map.get(gid, {})
            adj = fx.adjustment(teams.get(row.home_team_id, {}), teams.get(row.away_team_id, {}),
                                weights)
            pred = apply_rules(
                Prediction(gid, g.home, g.away, g.event, g.spread, r["pred_margin"] + adj), rules)
            home_side = pred.ats_edge >= 0
            source = ("rule" if pred.pred_margin != r["pred_margin"] + adj
                      else "factors" if adj else "model")
            ov = overrides.get(gid)
            if ov is not None and ov.picked_team_id is not None:
                home_side = ov.picked_team_id == row.home_team_id
                source = "override"
            p_home_cover = float(norm.cdf(pred.ats_edge / sigma))
            decided[gid] = {
                "picked_team_id": row.home_team_id if home_side else row.away_team_id,
                "source": source,
                "pred_margin": pred.pred_margin,
                "ats_edge": pred.ats_edge,
                "factor_adjustment": adj,
                "spread": g.spread,
                "cover_prob": p_home_cover if home_side else 1 - p_home_cover,
                "win_prob": float(norm.cdf(pred.pred_margin / sigma)) if home_side
                else float(norm.cdf(-pred.pred_margin / sigma)),
            }
            pinned = ov.confidence_pts if ov is not None else None
            slots.append(Slot(gid, abs(pred.ats_edge), pinned))

        confidence = assign_confidence(slots)
        for gid, fields in decided.items():
            p = existing.get(gid)
            if p is None:
                p = Pick(pick_set_id=set_id, game_id=gid)
                s.add(p)
            for k, v in fields.items():
                setattr(p, k, v)
            p.confidence_pts = confidence[gid]
            p.strategy_version_id = ps.strategy_version_id
        for gid, p in frozen.items():  # a frozen pick can be renumbered only if it clashed
            p.confidence_pts = confidence[gid]
        stale = [gid for gid in existing if gid not in pool and gid not in frozen]
        if stale:
            s.execute(delete(Pick).where(Pick.pick_set_id == set_id, Pick.game_id.in_(stale)))
    return len(pool)


# ---------- user actions (each regenerates) ----------

def _pick(s, set_id: int, game_id: int) -> Pick:
    p = s.scalar(select(Pick).where(Pick.pick_set_id == set_id, Pick.game_id == game_id))
    if p is None:
        raise PickError("No pick for that game; generate picks first")
    return p


def _override(s, set_id: int, game_id: int) -> Override:
    ov = s.scalar(select(Override).where(Override.pick_set_id == set_id,
                                         Override.game_id == game_id))
    if ov is None:
        ov = Override(pick_set_id=set_id, game_id=game_id)
        s.add(ov)
    return ov


def flip(set_id: int, game_id: int) -> None:
    """Take the other side of the spread (keeps the game's confidence)."""
    with session_scope() as s:
        p, g = _pick(s, set_id, game_id), s.get(Game, game_id)
        if p.locked_at:
            raise PickError("Pick is locked")
        ov = _override(s, set_id, game_id)
        ov.picked_team_id = g.away_team_id if p.picked_team_id == g.home_team_id else g.home_team_id
        if ov.confidence_pts is None:
            ov.confidence_pts = p.confidence_pts
    generate(set_id)


def set_confidence(set_id: int, game_id: int, value: int) -> None:
    """Pin a game's confidence. Any other override pinned to the same value is unpinned."""
    with session_scope() as s:
        if _pick(s, set_id, game_id).locked_at:
            raise PickError("Pick is locked")
        taken = s.scalar(select(Pick).where(Pick.pick_set_id == set_id,
                                            Pick.confidence_pts == value,
                                            Pick.game_id != game_id))
        if taken is not None and taken.locked_at:
            raise PickError(f"Confidence {value} belongs to a locked pick")
        for other in s.scalars(select(Override).where(Override.pick_set_id == set_id,
                                                       Override.confidence_pts == value,
                                                       Override.game_id != game_id)):
            other.confidence_pts = None
        _override(s, set_id, game_id).confidence_pts = value
    generate(set_id)


def move(set_id: int, game_id: int, new_index: int) -> None:
    """Board drag-and-drop: rows are shown highest confidence first, index 0 = top."""
    with session_scope() as s:
        n = len(list(s.scalars(select(Pick.id).where(Pick.pick_set_id == set_id))))
    set_confidence(set_id, game_id, max(1, min(n, n - new_index)))


def clear_override(set_id: int, game_id: int) -> None:
    with session_scope() as s:
        s.execute(delete(Override).where(Override.pick_set_id == set_id,
                                         Override.game_id == game_id))
    generate(set_id)


def set_note(set_id: int, game_id: int, note: str) -> None:
    with session_scope() as s:
        _pick(s, set_id, game_id).note = note.strip() or None


def lock(set_id: int, game_id: int | None = None, locked: bool = True) -> int:
    """Lock (freeze side, confidence and the current line) one pick, or all when game_id is None."""
    now = datetime.now(timezone.utc)
    with session_scope() as s:
        q = select(Pick).where(Pick.pick_set_id == set_id)
        if game_id is not None:
            q = q.where(Pick.game_id == game_id)
        picks = list(s.scalars(q))
        for p in picks:
            if locked and p.locked_at is None:
                p.locked_at, p.spread_at_pick = now, p.spread
            elif not locked and p.result is None:
                p.locked_at, p.spread_at_pick = None, None
        return len(picks)


# ---------- board ----------

@dataclass
class BoardRow:
    game_id: int
    start_date: datetime | None
    event: str | None
    playoff_round: str | None
    home: str
    away: str
    spread: float | None  # line used: locked line if locked, else current
    current_spread: float | None
    picked_home: bool
    pick_team: str
    pick_line: float | None  # the line from the picked team's perspective
    confidence: int | None
    ats_edge: float | None
    cover_prob: float | None
    source: str
    overridden_side: bool
    pinned: bool
    locked: bool
    note: str | None
    result: str | None
    points: int | None
    home_score: int | None
    away_score: int | None
    factor_adjustment: float | None = None
    home_factors: list[str] | None = None
    away_factors: list[str] | None = None
    home_note: str | None = None
    away_note: str | None = None


BOARD_ORDERS = ("confidence", "date")


def board(set_id: int, order: str = "confidence") -> list[BoardRow]:
    """Rows for a pick set, highest confidence first, or by kickoff when order="date"
    (confidence values are unchanged either way)."""
    ps = get_pick_set(set_id)
    games = {g.game_id: g for g in list_games(ps.sport, ps.season, postseason_only=True)}
    with session_scope() as s:
        picks = list(s.scalars(select(Pick).where(Pick.pick_set_id == set_id)))
        overrides = {o.game_id: o for o in s.scalars(
            select(Override).where(Override.pick_set_id == set_id))}
        team_ids = {g.id: (g.home_team_id, g.away_team_id) for g in s.scalars(
            select(Game).where(Game.id.in_([p.game_id for p in picks])))}
    home_ids = {gid: t[0] for gid, t in team_ids.items()}
    factor_map, notes = fx.factors_for_games(list(team_ids))
    rows = []
    for p in picks:
        g = games.get(p.game_id)
        if g is None:
            continue
        picked_home = p.picked_team_id == home_ids[p.game_id]
        line = p.spread_at_pick if p.spread_at_pick is not None else p.spread
        ov = overrides.get(p.game_id)
        rows.append(BoardRow(
            game_id=p.game_id, start_date=g.start_date, event=g.event,
            playoff_round=g.playoff_round, home=g.home, away=g.away, spread=line,
            current_spread=g.spread, picked_home=picked_home,
            pick_team=g.home if picked_home else g.away,
            pick_line=None if line is None else (line if picked_home else -line),
            confidence=p.confidence_pts, ats_edge=p.ats_edge, cover_prob=p.cover_prob,
            source=p.source, overridden_side=bool(ov and ov.picked_team_id is not None),
            pinned=bool(ov and ov.confidence_pts is not None), locked=p.locked_at is not None,
            note=p.note, result=p.result, points=p.points_earned,
            home_score=g.home_score, away_score=g.away_score,
            factor_adjustment=p.factor_adjustment,
            home_factors=fx.describe(factor_map.get(p.game_id, {}).get(team_ids[p.game_id][0], {})),
            away_factors=fx.describe(factor_map.get(p.game_id, {}).get(team_ids[p.game_id][1], {})),
            home_note=notes.get((p.game_id, team_ids[p.game_id][0])),
            away_note=notes.get((p.game_id, team_ids[p.game_id][1])),
        ))
    rows.sort(key=lambda r: -(r.confidence or 0))
    if order == "date":  # stable: same kickoff keeps the confidence order
        rows.sort(key=lambda r: (r.start_date is None, r.start_date or datetime.min))
    return rows
