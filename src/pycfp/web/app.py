"""Local single-user web app: picks board, overrides, results. Routes are thin; logic is in
pycfp.services (shared with the CLI)."""

from __future__ import annotations

import warnings
from datetime import datetime, timezone
from pathlib import Path

from fastapi import FastAPI, Form, Request
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from sqlalchemy import func, select

from pycfp.config import PROJECT_ROOT, get_settings
from pycfp.db.models import FetchLog, Game
from pycfp.db.session import session_scope
from pycfp.ingest import budget
from pycfp.model import factors as fx
from pycfp.services import picks, results
from pycfp.sports.base import get_adapter

HERE = Path(__file__).parent
LIVE_DATASETS = ["schedule", "betting", "espn_scoreboard_post", "espn_scores_post"]

app = FastAPI(title="pycfp")
app.mount("/static", StaticFiles(directory=HERE / "static"), name="static")
templates = Jinja2Templates(directory=HERE / "templates")


def _line(v: float | None) -> str:
    if v is None:
        return "–"
    return "PK" if v == 0 else f"{v:+g}"


def _when(d: datetime | None) -> str:
    return d.astimezone().strftime("%a %b %d %I:%M %p") if d else "TBD"


templates.env.filters["line"] = _line
templates.env.filters["when"] = _when


def _common(request: Request, **ctx) -> dict:
    settings = get_settings()
    return {"request": request, "calls_used": budget.calls_this_month(),
            "calls_limit": settings.api_monthly_limit, **ctx}


def _board_ctx(request: Request, set_id: int, error: str | None = None,
               message: str | None = None) -> dict:
    ps = picks.get_pick_set(set_id)
    results.grade_set(set_id)
    current = get_adapter(ps.sport).current_season()
    order = _order(request)
    return _common(request, ps=ps, rows=picks.board(set_id, order), order=order,
                   summary=results.summary(set_id),
                   is_current=ps.season >= current, error=error, message=message)


def _order(request: Request) -> str:
    """Board row order: ?order= on the page link, else the remembered cookie."""
    order = request.query_params.get("order") or request.cookies.get("order")
    return order if order in picks.BOARD_ORDERS else "confidence"


def _board_partial(request: Request, set_id: int, **kw) -> HTMLResponse:
    return templates.TemplateResponse(request, "_board.html", _board_ctx(request, set_id, **kw))


def _act(request: Request, set_id: int, fn, *args) -> HTMLResponse:
    """Run a pick action and re-render the board; show PickErrors as a banner."""
    try:
        fn(set_id, *args)
    except picks.PickError as exc:
        return _board_partial(request, set_id, error=str(exc))
    return _board_partial(request, set_id)


# ---------- pages ----------

@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    sets = picks.list_pick_sets()
    cookie = request.cookies.get("set_id")
    ids = {ps.id for ps in sets}
    if cookie and cookie.isdigit() and int(cookie) in ids:
        return RedirectResponse(f"/board/{cookie}", status_code=303)
    if sets:
        return RedirectResponse(f"/board/{sets[0].id}", status_code=303)
    return RedirectResponse("/sets", status_code=303)


@app.get("/board/{set_id}", response_class=HTMLResponse)
def board_page(request: Request, set_id: int):
    resp = templates.TemplateResponse(request, "board.html", _board_ctx(request, set_id))
    resp.set_cookie("set_id", str(set_id), samesite="strict")
    resp.set_cookie("order", _order(request), samesite="strict")
    return resp


@app.get("/results/{set_id}", response_class=HTMLResponse)
def results_page(request: Request, set_id: int):
    ctx = _board_ctx(request, set_id)
    ctx["rows"] = sorted(ctx["rows"], key=lambda r: (r.start_date is None, r.start_date))
    return templates.TemplateResponse(request, "results.html", ctx)


@app.get("/sets", response_class=HTMLResponse)
def sets_page(request: Request, error: str | None = None):
    summaries = {ps.id: results.summary(ps.id) for ps in picks.list_pick_sets(True)}
    return templates.TemplateResponse(request, "sets.html", _common(
        request, sets=picks.list_pick_sets(True), summaries=summaries, error=error,
        default_season=get_adapter("cfb").current_season()))


@app.post("/sets")
def create_set(request: Request, name: str = Form(...), season: int = Form(...),
               sport: str = Form("cfb")):
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            sid = picks.create_pick_set(name.strip(), sport, season)
            picks.generate(sid)
    except (picks.PickError, FileNotFoundError) as exc:
        return sets_page(request, error=str(exc))
    return RedirectResponse(f"/board/{sid}", status_code=303)


@app.post("/sets/{set_id}/archive")
def archive_set(set_id: int, archived: bool = Form(True)):
    picks.archive_pick_set(set_id, archived)
    return RedirectResponse("/sets", status_code=303)


# ---------- board actions (HTMX, return the #board partial) ----------

@app.post("/board/{set_id}/generate", response_class=HTMLResponse)
def generate(request: Request, set_id: int):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return _act(request, set_id, picks.generate)


@app.post("/board/{set_id}/flip/{game_id}", response_class=HTMLResponse)
def flip(request: Request, set_id: int, game_id: int):
    return _act(request, set_id, picks.flip, game_id)


@app.post("/board/{set_id}/move", response_class=HTMLResponse)
def move(request: Request, set_id: int, game_id: int = Form(...), index: int = Form(...)):
    return _act(request, set_id, picks.move, game_id, index)


@app.post("/board/{set_id}/reset/{game_id}", response_class=HTMLResponse)
def reset(request: Request, set_id: int, game_id: int):
    return _act(request, set_id, picks.clear_override, game_id)


@app.post("/board/{set_id}/note/{game_id}", response_class=HTMLResponse)
def note(request: Request, set_id: int, game_id: int, note: str = Form("")):
    return _act(request, set_id, picks.set_note, game_id, note)


@app.post("/board/{set_id}/lock/{game_id}", response_class=HTMLResponse)
def lock_one(request: Request, set_id: int, game_id: int, locked: bool = Form(True)):
    return _act(request, set_id, lambda sid, gid: picks.lock(sid, gid, locked), game_id)


@app.post("/board/{set_id}/lock-all", response_class=HTMLResponse)
def lock_all(request: Request, set_id: int, locked: bool = Form(True)):
    return _act(request, set_id, lambda sid: picks.lock(sid, None, locked))


# ---------- refresh lines & scores (shows the call cost first) ----------

def _sync_live(sport: str, season: int):
    from pycfp.ingest.sync import sync

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return sync(get_adapter(sport), [season], datasets=LIVE_DATASETS)


@app.get("/board/{set_id}/refresh", response_class=HTMLResponse)
def refresh_preview(request: Request, set_id: int):
    ps = picks.get_pick_set(set_id)
    with budget.dry_run() as planned:
        _sync_live(ps.sport, ps.season)
    with session_scope() as s:
        last = s.scalar(select(func.max(FetchLog.fetched_at)).where(
            FetchLog.sport == ps.sport, FetchLog.season == ps.season,
            FetchLog.dataset.in_(LIVE_DATASETS)))
    if last is not None and last.tzinfo is None:  # stored as UTC; SQLite drops the tz
        last = last.replace(tzinfo=timezone.utc)
    return templates.TemplateResponse(request, "_refresh.html", _common(
        request, ps=ps, planned=planned, last_fetched=last,
        ttl_hours=get_settings().current_season_ttl_hours))


@app.post("/board/{set_id}/refresh", response_class=HTMLResponse)
def refresh(request: Request, set_id: int):
    ps = picks.get_pick_set(set_id)
    before = budget.calls_this_month()
    try:
        _sync_live(ps.sport, ps.season)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            picks.generate(set_id)
    except budget.BudgetExceeded as exc:
        return _board_partial(request, set_id, error=str(exc))
    used = budget.calls_this_month() - before
    return _board_partial(request, set_id,
                          message=f"Lines and scores refreshed ({used} API call(s)).")


# ---------- game factors (per game, per team) ----------

def _game_teams(game_id: int) -> dict:
    with session_scope() as s:
        g = s.get(Game, game_id)
        return {"game_id": g.id, "event": g.event_name, "completed": g.completed,
                "teams": [(g.away_team_id, g.away_team.name), (g.home_team_id, g.home_team.name)]}


@app.get("/board/{set_id}/factors/{game_id}", response_class=HTMLResponse)
def factors_form(request: Request, set_id: int, game_id: int):
    game = _game_teams(game_id)
    values, notes = fx.factors_for_games([game_id])
    return templates.TemplateResponse(request, "_factors_form.html", {
        "request": request, "set_id": set_id, "game": game, "defs": fx.FACTORS,
        "weights": fx.get_weights(), "values": values.get(game_id, {}),
        "notes": {tid: notes.get((game_id, tid)) for tid, _ in game["teams"]},
    })


@app.post("/board/{set_id}/factors/{game_id}", response_class=HTMLResponse)
async def factors_save(request: Request, set_id: int, game_id: int):
    form = await request.form()
    for team_id, _ in _game_teams(game_id)["teams"]:
        values = {}
        for f in fx.FACTORS:
            raw = form.get(f"{team_id}__{f.key}")
            if f.kind == "bool":
                values[f.key] = 1.0 if raw else 0.0
            else:
                try:
                    values[f.key] = float(raw or 0)
                except ValueError:
                    values[f.key] = 0.0
        fx.set_game_factors(game_id, team_id, values, (form.get(f"{team_id}__note") or "").strip())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        picks.generate(set_id)
    return _board_partial(request, set_id, message="Factors saved; picks regenerated "
                                                   "(locked picks don't change).")


def _regenerate_open_sets() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for ps in picks.list_pick_sets():
            if ps.season >= get_adapter(ps.sport).current_season():
                picks.generate(ps.id)


@app.get("/factors", response_class=HTMLResponse)
def factors_page(request: Request, message: str | None = None):
    report = PROJECT_ROOT / "reports" / "factor_study.md"
    return templates.TemplateResponse(request, "factors.html", _common(
        request, defs={f.key: f for f in fx.FACTORS}, rows=fx.weight_rows(), message=message,
        report_exists=report.exists()))


@app.post("/factors/{key}")
def factor_set(key: str, points: float = Form(...)):
    fx.set_weight(key, points, "user")
    _regenerate_open_sets()
    return RedirectResponse("/factors?message=Saved; open pick sets regenerated.", status_code=303)


@app.post("/factors/{key}/use-estimate")
def factor_use_estimate(key: str):
    row = next(r for r in fx.weight_rows() if r.factor_key == key)
    if row.est_points is not None:
        fx.set_weight(key, round(row.est_points, 1), "estimate")
        _regenerate_open_sets()
    return RedirectResponse("/factors?message=Estimate applied.", status_code=303)


@app.post("/factors-study")
def factor_study():
    from pycfp.analysis.factor_study import run_factor_study

    current = get_adapter("cfb").current_season()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        run_factor_study("cfb", list(range(current - 3, current + 1)), PROJECT_ROOT / "reports")
    return RedirectResponse("/factors?message=Factor study re-run.", status_code=303)
