"""Pre-bowl feature snapshots.

Snapshot rule: a bowl's features use only information available before the postseason:
  - per-game stats averaged over REGULAR-SEASON games only (conference title games included)
  - FPI from the last regular-season snapshot ("2-wNN"); postseason snapshots ("3-w..") excluded
  - season-final `ratings.*` are never used (they include bowl results)
  - talent composite (recruiting, known before the season)
Each bowl row holds home-minus-away differences ("d_<feature>") plus the market spread.
"""

from __future__ import annotations

import polars as pl
from sqlalchemy import text

from pycfp.db.session import get_engine

P4 = {"SEC", "Big Ten", "Big 12", "ACC", "Pac-12"}
P4_INDEPENDENTS = {"Notre Dame Fighting Irish"}

# Per-game sources aggregated into season means. adv_team is offense-only, so its
# defensive mirror ("def.*" = what opponents did against this team) is also built.
PER_GAME_SOURCES = ("adv_team", "team_box", "power_index")
DEF_MIRROR_SOURCES = ("adv_team", "team_box")


def _read(sql: str, **params) -> pl.DataFrame:
    with get_engine().connect() as conn:
        return pl.read_database(
            text(sql), conn, execute_options={"parameters": params}, infer_schema_length=None
        )


def load_games(sport: str, seasons: list[int]) -> pl.DataFrame:
    seasons_sql = ",".join(str(int(s)) for s in seasons)
    games = _read(
        f"""
        select g.id as game_id, g.season, g.season_type, g.start_date, g.neutral_site,
               g.home_team_id, g.away_team_id, ht.name as home_name, at.name as away_name,
               g.home_conference, g.away_conference, g.home_score, g.away_score,
               g.event_name, g.playoff_round, g.is_postseason_event
        from game g
        join team ht on ht.id = g.home_team_id
        join team at on at.id = g.away_team_id
        where g.sport = :sport and g.season in ({seasons_sql})
        """,
        sport=sport,
    ).with_columns(  # SQLite returns booleans as integers and datetimes as strings
        pl.col("neutral_site").cast(pl.Boolean), pl.col("is_postseason_event").cast(pl.Boolean)
    )
    if games["start_date"].dtype == pl.String:
        games = games.with_columns(
            pl.col("start_date").str.replace(r"(\+00:00)?$", "")
            .str.to_datetime(strict=False).dt.replace_time_zone("UTC")
        )
    lines = _read(
        f"""
        select bl.game_id, bl.spread, bl.over_under from betting_line bl
        join game g on g.id = bl.game_id
        where g.sport = :sport and g.season in ({seasons_sql})
        order by bl.provider = 'core_odds_api' desc, bl.provider = 'DraftKings' desc
        """,
        sport=sport,
    ).unique("game_id", keep="first")
    return games.join(lines, on="game_id", how="left")


def _team_results(games: pl.DataFrame, fpi: pl.DataFrame) -> pl.DataFrame:
    """Win %, margin and strength of schedule from completed regular-season games."""
    reg = games.filter(
        (pl.col("season_type") == "regular") & pl.col("home_score").is_not_null()
    )
    sides = []
    for us, them, sign in (("home", "away", 1), ("away", "home", -1)):
        sides.append(reg.select(
            "season",
            pl.col(f"{us}_team_id").alias("team_id"),
            pl.col(f"{them}_team_id").alias("opp_id"),
            ((pl.col("home_score") - pl.col("away_score")) * sign).alias("margin"),
        ))
    long = pl.concat(sides)
    opp_fpi = fpi.select("season", pl.col("team_id").alias("opp_id"), pl.col("fpi.fpi").alias("opp_fpi"))
    long = long.join(opp_fpi, on=["season", "opp_id"], how="left")
    return long.group_by("season", "team_id").agg(
        pl.len().alias("res.games"),
        (pl.col("margin") > 0).mean().alias("res.win_pct"),
        pl.col("margin").mean().alias("res.avg_margin"),
        pl.col("margin").filter(pl.col("opp_fpi").is_not_null()).mean().alias("res.avg_margin_fbs"),
        pl.col("opp_fpi").mean().alias("res.sos_fpi"),
        # margin adjusted for opponent strength (simple SRS-like: margin + opponent FPI)
        (pl.col("margin") + pl.col("opp_fpi")).filter(pl.col("opp_fpi").is_not_null())
        .mean().alias("res.adj_margin"),
    )


def _fpi_pre_bowl(sport: str, seasons: list[int]) -> pl.DataFrame:
    seasons_sql = ",".join(str(int(s)) for s in seasons)
    r = _read(
        f"""
        select tr.team_id, tr.season, tr.as_of, tr.system, tr.value from team_rating tr
        join team t on t.id = tr.team_id
        where t.sport = :sport and tr.source = 'fpi_weekly' and tr.as_of like '2-w%'
          and tr.season in ({seasons_sql})
        """,
        sport=sport,
    )
    last = r.group_by("season").agg(pl.col("as_of").max().alias("as_of"))
    r = r.join(last, on=["season", "as_of"])
    drop = ("fpi.season_type", "fpi.week", "fpi.projectedt", "fpi.rankchange7days")
    wide = r.pivot(on="system", index=["team_id", "season"], values="value")
    return wide.drop([c for c in drop if c in wide.columns])


def pre_bowl_snapshot_labels(sport: str, seasons: list[int]) -> dict[int, str]:
    """Which FPI snapshot each season uses (for the report and the leakage test)."""
    fpi = _read(
        "select tr.season, max(tr.as_of) as as_of from team_rating tr join team t on t.id = "
        "tr.team_id where t.sport = :sport and tr.source = 'fpi_weekly' and tr.as_of like '2-w%' "
        "group by tr.season",
        sport=sport,
    )
    return {r["season"]: r["as_of"] for r in fpi.to_dicts() if r["season"] in seasons}


def leakage_check(sport: str, seasons: list[int], games: pl.DataFrame) -> list[str]:
    """Return violations: an FPI snapshot used for a season dated at/after that season's first bowl.

    (Per-game stats are restricted to regular-season games in SQL, so they cannot leak.)
    """
    from pycfp.ingest.budget import cache_path

    problems = []
    labels = pre_bowl_snapshot_labels(sport, seasons)
    for season, label in labels.items():
        first_bowl = games.filter(
            (pl.col("season") == season) & pl.col("is_postseason_event")
        )["start_date"].min()
        path = cache_path(sport, "fpi_weekly", str(season))
        if first_bowl is None or not path.exists():
            problems.append(f"{season}: cannot verify FPI snapshot {label} (missing data)")
            continue
        week = int(label.split("-w")[1])
        raw = pl.read_parquet(path).filter((pl.col("season_type") == 2) & (pl.col("week") == week))
        updated = raw["last_updated"].str.to_datetime(strict=False, time_zone="UTC").max()
        if updated is None or updated >= first_bowl:
            problems.append(f"{season}: FPI {label} updated {updated} >= first bowl {first_bowl}")
    return problems


def _per_game_means(sport: str, seasons: list[int], games: pl.DataFrame) -> pl.DataFrame:
    seasons_sql = ",".join(str(int(s)) for s in seasons)
    src_sql = ",".join(f"'{s}'" for s in PER_GAME_SOURCES)
    stats = _read(
        f"""
        select s.team_id, s.game_id, s.season, s.source, s.stat_key, s.value
        from team_game_stat s join game g on g.id = s.game_id
        where g.sport = :sport and g.season_type = 'regular'
          and s.season in ({seasons_sql}) and s.source in ({src_sql})
        """,
        sport=sport,
    )
    prefix = {"adv_team": "off.", "team_box": "off.", "power_index": ""}
    stats = stats.with_columns(
        (pl.col("source").replace_strict(prefix, default="") + pl.col("stat_key")).alias("feat")
    )
    off = stats.group_by("season", "team_id", "feat").agg(pl.col("value").mean())

    # Defensive mirror: the opponent's offensive numbers in the same game.
    pairs = games.select("game_id", "home_team_id", "away_team_id")
    mirror = stats.filter(pl.col("source").is_in(DEF_MIRROR_SOURCES)).join(pairs, on="game_id")
    mirror = mirror.with_columns(
        pl.when(pl.col("team_id") == pl.col("home_team_id"))
        .then(pl.col("away_team_id")).otherwise(pl.col("home_team_id")).alias("def_team_id"),
        ("def." + pl.col("stat_key")).alias("feat"),
    )
    deff = (
        mirror.group_by("season", "def_team_id", "feat").agg(pl.col("value").mean())
        .rename({"def_team_id": "team_id"})
    )
    long = pl.concat([off, deff.select(off.columns), _opponent_adjusted(stats, pairs)])
    return long.pivot(on="feat", index=["season", "team_id"], values="value")


ADJUSTED_STATS = ("EPA_per_play", "EPA_passing_per_play", "EPA_rushing_per_play")


def _opponent_adjusted(stats: pl.DataFrame, pairs: pl.DataFrame) -> pl.DataFrame:
    """One-pass opponent adjustment for EPA stats.

    adj.off.X = mean over games of (our X in that game - opponent's season avg X allowed)
    adj.def.X = mean over games of (X we allowed - opponent's season avg X gained)
    Lower adj.def is better. Raw per-game stats flatter teams with weak schedules.
    """
    epa = stats.filter(
        (pl.col("source") == "adv_team") & pl.col("stat_key").is_in(ADJUSTED_STATS)
    ).select("season", "game_id", "team_id", "stat_key", "value")
    opp = pairs.select(
        "game_id",
        pl.struct(a="home_team_id", b="away_team_id").alias("pair"),
    )
    epa = epa.join(opp, on="game_id").with_columns(
        pl.when(pl.col("team_id") == pl.col("pair").struct.field("a"))
        .then(pl.col("pair").struct.field("b"))
        .otherwise(pl.col("pair").struct.field("a")).alias("opp_id")
    ).drop("pair")
    gained = epa.group_by("season", "team_id", "stat_key").agg(pl.col("value").mean().alias("gained"))
    allowed = epa.group_by("season", "opp_id", "stat_key").agg(
        pl.col("value").mean().alias("allowed")).rename({"opp_id": "team_id"})
    g = epa.join(  # opponent's season average allowed / gained
        allowed.rename({"team_id": "opp_id", "allowed": "opp_allowed"}),
        on=["season", "opp_id", "stat_key"], how="left",
    ).join(
        gained.rename({"team_id": "opp_id", "gained": "opp_gained"}),
        on=["season", "opp_id", "stat_key"], how="left",
    )
    adj_off = g.group_by("season", "team_id", "stat_key").agg(
        (pl.col("value") - pl.col("opp_allowed")).mean().alias("value")
    ).with_columns(("adj.off." + pl.col("stat_key")).alias("feat"))
    adj_def = g.group_by("season", "opp_id", "stat_key").agg(
        (pl.col("value") - pl.col("opp_gained")).mean().alias("value")
    ).rename({"opp_id": "team_id"}).with_columns(("adj.def." + pl.col("stat_key")).alias("feat"))
    out = pl.concat([adj_off, adj_def.select(adj_off.columns)])
    net = (
        out.with_columns(
            pl.when(pl.col("feat").str.starts_with("adj.off."))
            .then(pl.col("value")).otherwise(-pl.col("value")).alias("signed"))
        .group_by("season", "team_id", "stat_key").agg(pl.col("signed").sum().alias("value"))
        .with_columns(("adj.net." + pl.col("stat_key")).alias("feat"))
    )
    return pl.concat([out, net.select(adj_off.columns)]).select("season", "team_id", "feat", "value")


def _talent(sport: str, seasons: list[int]) -> pl.DataFrame:
    seasons_sql = ",".join(str(int(s)) for s in seasons)
    t = _read(
        f"""
        select ts.team_id, ts.season, 'talent.' || ts.stat_key as feat, ts.value
        from team_stat ts join team t on t.id = ts.team_id
        where t.sport = :sport and ts.source = 'team_talent' and ts.season in ({seasons_sql})
        """,
        sport=sport,
    )
    return t.pivot(on="feat", index=["team_id", "season"], values="value")


def team_features(sport: str, seasons: list[int], games: pl.DataFrame) -> pl.DataFrame:
    fpi = _fpi_pre_bowl(sport, seasons)
    out = fpi
    for part in (_team_results(games, fpi), _per_game_means(sport, seasons, games),
                 _talent(sport, seasons)):
        out = out.join(part, on=["season", "team_id"], how="left")
    return out


def bowl_frame(sport: str, seasons: list[int]) -> tuple[pl.DataFrame, list[str]]:
    """One row per postseason event with outcomes, market line and d_<feature> differences."""
    games = load_games(sport, seasons)
    feats = team_features(sport, seasons, games)
    fcols = [c for c in feats.columns if c not in ("season", "team_id")]

    bowls = games.filter(pl.col("is_postseason_event"))
    home = feats.rename({c: f"h_{c}" for c in fcols} | {"team_id": "home_team_id"})
    away = feats.rename({c: f"a_{c}" for c in fcols} | {"team_id": "away_team_id"})
    df = bowls.join(home, on=["season", "home_team_id"], how="left").join(
        away, on=["season", "away_team_id"], how="left"
    )

    p4 = lambda side: (
        pl.col(f"{side}_conference").is_in(list(P4)) | pl.col(f"{side}_name").is_in(list(P4_INDEPENDENTS))
    ).cast(pl.Float64)
    df = df.with_columns(
        *[(pl.col(f"h_{c}") - pl.col(f"a_{c}")).alias(f"d_{c}") for c in fcols],
        (p4("home") - p4("away")).alias("d_ctx.p4"),
        (~pl.col("neutral_site")).cast(pl.Float64).alias("d_ctx.home_field"),
        (pl.col("home_score") - pl.col("away_score")).alias("margin"),
        pl.col("playoff_round").is_not_null().alias("is_cfp"),
    )
    df = df.with_columns(
        (pl.col("margin") + pl.col("spread")).alias("cover_margin"),
        (-pl.col("spread")).alias("d_mkt.spread_edge"),  # positive = home favored
    )
    dcols = [c for c in df.columns if c.startswith("d_")]
    keep = [
        "game_id", "season", "start_date", "event_name", "playoff_round", "is_cfp",
        "home_name", "away_name", "home_score", "away_score", "margin", "spread", "cover_margin",
        "over_under",
    ]
    return df.select(keep + dcols), [c for c in dcols if c != "d_mkt.spread_edge"]
