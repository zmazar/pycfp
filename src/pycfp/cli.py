"""`pycfp` command line."""

from __future__ import annotations

import logging
from collections import Counter

import typer

from pycfp.config import PROJECT_ROOT, get_settings
from pycfp.ingest import budget

app = typer.Typer(help="Pick college bowl games from SportsDataverse data.", no_args_is_help=True)


def _parse_seasons(spec: str | None, current: int) -> list[int]:
    """'2024-2026', '2023,2025' or None (current + 2 back)."""
    if not spec:
        return [current - 2, current - 1, current]
    out: set[int] = set()
    for part in spec.split(","):
        if "-" in part:
            a, b = part.split("-")
            out.update(range(int(a), int(b) + 1))
        else:
            out.add(int(part))
    return sorted(out)


@app.callback()
def main(verbose: bool = typer.Option(False, "--verbose", "-v")) -> None:
    logging.basicConfig(level=logging.INFO if verbose else logging.WARNING, format="%(message)s")


@app.command("init-db")
def init_db() -> None:
    """Create or upgrade the database schema (alembic upgrade head)."""
    from alembic.config import Config

    from alembic import command

    command.upgrade(Config(str(PROJECT_ROOT / "alembic.ini")), "head")
    typer.echo(f"Database ready: {get_settings().database_url}")


@app.command()
def sync(
    sport: str = typer.Option("cfb", help="Sport code"),
    seasons: str | None = typer.Option(None, help="e.g. 2024-2026 or 2023,2025"),
    dataset: list[str] | None = typer.Option(None, "--dataset", "-d", help="Limit datasets"),
    force: bool = typer.Option(False, help="Refetch even if already synced (uses calls!)"),
    refresh_stats: bool = typer.Option(
        False, help="Refetch current-season stats/ratings (once, after conf. championships)"
    ),
    dry_run: bool = typer.Option(False, "--dry-run", help="Show the calls that would be made"),
) -> None:
    """Fetch data as needed and store it in the database."""
    from pycfp.ingest.sync import sync as run_sync
    from pycfp.sports.base import get_adapter

    adapter = get_adapter(sport)
    season_list = _parse_seasons(seasons, adapter.current_season())
    before = budget.calls_this_month()

    def run():
        return run_sync(
            adapter, season_list, datasets=dataset, force=force, refresh_stats=refresh_stats
        )

    if dry_run:
        with budget.dry_run() as planned:
            results = run()
    else:
        results = run()

    for r in results:
        if r.action != "skipped":
            detail = f"  {r.detail}" if r.detail else ""
            typer.echo(f"{r.season} {r.dataset:<12} {r.action:<8} {r.rows:>8} rows{detail}")
    counts = Counter(r.action for r in results)
    typer.echo("Summary: " + ", ".join(f"{k}={v}" for k, v in sorted(counts.items())))
    if dry_run:
        typer.echo(f"Dry run: would make {len(planned)} SportsDataverse call(s).")
    else:
        used = budget.calls_this_month()
        typer.echo(f"API calls: {used - before} this run, {used}/"
                   f"{get_settings().api_monthly_limit} this month.")


@app.command("budget")
def show_budget() -> None:
    """Show SportsDataverse calls used this month."""
    settings = get_settings()
    used = budget.calls_this_month()
    typer.echo(f"{used}/{settings.api_monthly_limit} calls used this month "
               f"({settings.api_reserve} reserved for current-season refreshes).")
    for fn, n in budget.usage_by_function():
        typer.echo(f"  {fn:<32} {n}")


@app.command()
def games(
    sport: str = typer.Option("cfb"),
    season: int | None = typer.Option(None, help="Default: current season"),
    bowls: bool = typer.Option(True, "--bowls/--all", help="Only postseason (bowl/CFP) games"),
) -> None:
    """List games with betting lines."""
    from pycfp.services.games import list_games
    from pycfp.sports.base import get_adapter

    season = season or get_adapter(sport).current_season()
    rows = list_games(sport, season, postseason_only=bowls)
    if not rows:
        typer.echo(f"No games stored for {sport} {season}. Run `pycfp sync` first.")
        raise typer.Exit(1)
    for g in rows:
        when = g.start_date.strftime("%m-%d") if g.start_date else "  -  "
        line = f"{g.spread:+.1f}" if g.spread is not None else "  n/a"
        score = f"{g.away_score}-{g.home_score}" if g.home_score is not None else ""
        cfp = "[CFP] " if g.playoff_round else ""
        typer.echo(f"{when}  {g.away:<24} @ {g.home:<24} {line:>6}  {score:<7} "
                   f"{cfp}{g.event or ''}")
    typer.echo(f"{len(rows)} games; spread is home-relative (negative = home favored).")


@app.command()
def study(
    sport: str = typer.Option("cfb"),
    seasons: str | None = typer.Option(None, help="Seasons to study, e.g. 2023-2025"),
    target: int | None = typer.Option(None, help="Focus season (default: latest studied)"),
    out: str = typer.Option("reports", help="Output directory"),
) -> None:
    """Which stats would have picked past bowls best? (no API calls)"""
    import warnings
    from pathlib import Path

    from pycfp.analysis.bowl_study import run_study
    from pycfp.sports.base import get_adapter

    current = get_adapter(sport).current_season()
    season_list = _parse_seasons(seasons, current - 1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        path = run_study(sport, season_list, target or max(season_list), Path(out))
    typer.echo(f"Report: {path}")


@app.command("factor-study")
def factor_study_cmd(
    sport: str = typer.Option("cfb"),
    seasons: str | None = typer.Option(None, help="Default: the last 4 seasons incl. current"),
    out: str = typer.Option("reports"),
) -> None:
    """Estimate game-factor point values from finished, flagged bowls (no API calls)."""
    import warnings
    from pathlib import Path

    from pycfp.analysis.factor_study import run_factor_study
    from pycfp.sports.base import get_adapter

    current = get_adapter(sport).current_season()
    season_list = (_parse_seasons(seasons, current) if seasons
                   else list(range(current - 3, current + 1)))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        typer.echo(f"Report: {run_factor_study(sport, season_list, Path(out))}")


# ---------- strategy ----------

strategy_app = typer.Typer(help="Frozen pick strategy.", no_args_is_help=True)
app.add_typer(strategy_app, name="strategy")


@strategy_app.command("freeze")
def strategy_freeze(
    sport: str = typer.Option("cfb"),
    candidate: str = typer.Option("reports/strategy_candidate.yaml", help="Study output"),
) -> None:
    """Freeze the study's ATS-confidence candidate into model/strategy.yaml."""
    import warnings
    from pathlib import Path

    from pycfp.model import strategy as strat

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        d = strat.freeze(sport, Path(candidate))
    typer.echo(f"Frozen {d['name']} (version id {d['version_id']}), trained on {d['trained_on']}")
    typer.echo(f"Study: {d['study']}")


@strategy_app.command("show")
def strategy_show() -> None:
    """Show the frozen strategy."""
    import yaml

    from pycfp.model import strategy as strat

    typer.echo(yaml.safe_dump(strat.load(), sort_keys=False))


# ---------- picks ----------

picks_app = typer.Typer(help="ATS confidence pick sets.", no_args_is_help=True)
app.add_typer(picks_app, name="picks")


def _fmt_line(v: float | None) -> str:
    return "n/a" if v is None else f"{v:+.1f}"


@picks_app.command("new")
def picks_new(name: str, sport: str = typer.Option("cfb"),
              season: int | None = typer.Option(None)) -> None:
    """Create a pick set (uses the frozen strategy) and generate its picks."""
    from pycfp.services import picks
    from pycfp.sports.base import get_adapter

    season = season or get_adapter(sport).current_season()
    sid = picks.create_pick_set(name, sport, season)
    n = picks.generate(sid)
    typer.echo(f"Pick set {sid} '{name}' ({sport} {season}): {n} games")


@picks_app.command("list")
def picks_list(all_: bool = typer.Option(False, "--all", help="Include archived")) -> None:
    from pycfp.services import picks

    for ps in picks.list_pick_sets(all_):
        typer.echo(f"{ps.id:>3}  {ps.sport} {ps.season}  {ps.name}{'  (archived)' if ps.archived else ''}")


@picks_app.command("generate")
def picks_generate(set_id: int) -> None:
    """Regenerate picks (overrides and locked picks are kept)."""
    from pycfp.services import picks

    typer.echo(f"{picks.generate(set_id)} games")


@picks_app.command("show")
def picks_show(set_id: int) -> None:
    from pycfp.services import picks

    for r in picks.board(set_id):
        flags = ("L" if r.locked else " ") + ("O" if r.overridden_side or r.pinned else " ")
        res = f"{r.result} {r.points}" if r.result else ""
        typer.echo(f"{r.confidence:>3} {flags} {r.pick_team:<28} {_fmt_line(r.pick_line):>6}  "
                   f"edge {abs(r.ats_edge or 0):4.1f}  {'[CFP] ' if r.playoff_round else ''}"
                   f"{r.event or ''}  {res}")


@picks_app.command("flip")
def picks_flip(set_id: int, game_id: int) -> None:
    """Take the other side of a game."""
    from pycfp.services import picks

    picks.flip(set_id, game_id)


@picks_app.command("conf")
def picks_conf(set_id: int, game_id: int, value: int) -> None:
    """Pin a game's confidence value."""
    from pycfp.services import picks

    picks.set_confidence(set_id, game_id, value)


@picks_app.command("lock")
def picks_lock(set_id: int, game_id: int | None = typer.Argument(None),
               unlock: bool = typer.Option(False, "--unlock")) -> None:
    """Lock one pick (or all) at the current line; --unlock to undo."""
    from pycfp.services import picks

    n = picks.lock(set_id, game_id, locked=not unlock)
    typer.echo(f"{'Unlocked' if unlock else 'Locked'} {n} pick(s)")


@app.command()
def results(set_id: int) -> None:
    """Grade finished games and show the pick set's score."""
    from pycfp.services import results as res

    res.grade_set(set_id)
    s = res.summary(set_id)
    pct = f"{s.pct_of_graded:.1%}" if s.pct_of_graded is not None else "-"
    typer.echo(f"Record {s.record}, {s.pending} pending · points {s.points} "
               f"(of {s.graded_max} possible so far, {pct}) · max {s.max_points} · "
               f"still in play {s.still_possible}")


@app.command()
def web(host: str = typer.Option("127.0.0.1"), port: int = typer.Option(8000),
        reload: bool = typer.Option(False)) -> None:
    """Run the local web app."""
    import uvicorn

    uvicorn.run("pycfp.web.app:app", host=host, port=port, reload=reload)


if __name__ == "__main__":
    app()
