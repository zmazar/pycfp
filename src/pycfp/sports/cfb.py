"""College football adapter over sportsdataverse.cfb."""

from __future__ import annotations

import json
from datetime import date

import polars as pl

from pycfp.sports.base import DatasetSpec, melt_numeric, register

SPORT = "cfb"


def _sid(col: str) -> pl.Expr:
    return pl.col(col).cast(pl.Int64).cast(pl.String)


def _utc(col: str) -> pl.Expr:
    return (
        pl.col(col)
        .str.replace(r"Z$", "")
        .str.to_datetime(strict=False, time_zone="UTC")
    )


# ---------- normalizers: raw sportsdataverse frame -> canonical frame (see sports/base.py) ----------

def norm_teams(df: pl.DataFrame, season: int) -> pl.DataFrame:
    return df.select(
        _sid("team_id").alias("source_id"),
        pl.coalesce("display_name", "school", "location").alias("name"),
        pl.col("abbreviation"),
        pl.coalesce("conference_short_name", "conference_name").alias("conference"),
    ).unique("source_id", keep="last")


_CFP_PREFIX = r"(?i)^(College Football Playoff|CFP)\b"
_CFP_ROUNDS = [  # checked in order; the prefix keeps FCS/D-II/D-III "Semifinal" games out
    (r"(?i)\bfirst round\b", "first_round"),
    (r"(?i)\bquarterfinal", "quarterfinal"),
    (r"(?i)\bsemifinal", "semifinal"),
    (r"(?i)\bnational championship\b", "championship"),
]


def _playoff_round_from_notes() -> pl.Expr:
    """The source leaves the playoff_* columns empty until a CFP game's teams are known, but
    `notes` already names it ("College Football Playoff Quarterfinal at the Rose Bowl")."""
    notes = pl.col("notes").fill_null("")
    expr = pl.lit(None, pl.String)
    for pattern, rnd in reversed(_CFP_ROUNDS):
        expr = pl.when(notes.str.contains(pattern)).then(pl.lit(rnd)).otherwise(expr)
    return pl.when(notes.str.contains(_CFP_PREFIX)).then(expr).otherwise(None)


def norm_games(df: pl.DataFrame, season: int) -> pl.DataFrame:
    is_post = pl.col("season_type") == "postseason"
    return df.select(
        _sid("game_id").alias("source_id"),
        pl.col("season").cast(pl.Int64),
        pl.col("season_type"),
        pl.col("week").cast(pl.Int64),
        _utc("start_date").alias("start_date"),
        _sid("home_id").alias("home_source_id"),
        _sid("away_id").alias("away_source_id"),
        pl.col("home_team").alias("home_name"),
        pl.col("away_team").alias("away_name"),
        pl.col("home_abbreviation"),
        pl.col("away_abbreviation"),
        pl.col("home_conference"),
        pl.col("away_conference"),
        pl.col("neutral_site").fill_null(False),
        pl.col("home_points").alias("home_score"),
        pl.col("away_points").alias("away_score"),
        pl.when(pl.col("completed").fill_null(False)).then(True).otherwise(False).alias("completed"),
        # CFP games carry playoff_bowl_name; other bowls only have the name in `notes`.
        pl.coalesce("playoff_bowl_name", "notes").alias("event_name"),
        pl.coalesce("playoff_round", _playoff_round_from_notes()).alias("playoff_round"),
        (is_post & pl.col("fbs_game").fill_null(False)).alias("is_postseason_event"),
    ).unique("source_id", keep="last")


def norm_lines(df: pl.DataFrame, season: int) -> pl.DataFrame:
    return df.filter(pl.col("game_spread_available").fill_null(True)).select(
        _sid("game_id").alias("game_source_id"),
        pl.col("odds_source").fill_null("default").alias("provider"),
        pl.col("home_team_spread").alias("spread"),
        pl.col("over_under"),
        pl.lit(None, pl.Float64).alias("home_ml"),
        pl.lit(None, pl.Float64).alias("away_ml"),
    ).unique(["game_source_id", "provider"], keep="last")


def _american(odds) -> float | None:
    try:
        return float(str(odds).replace("EVEN", "100"))
    except (TypeError, ValueError):
        return None


def norm_espn_scoreboard_odds(df: pl.DataFrame, season: int) -> pl.DataFrame:
    """Raw ESPN scoreboard JSON (one row, column raw_json) -> lines. ESPN's `spread` is
    home-relative (negative = home favored), the same convention as the betting_line table."""
    rows = []
    for raw in df["raw_json"]:
        for event in json.loads(raw).get("events", []):
            comp = event["competitions"][0]
            for o in comp.get("odds") or []:
                ml = o.get("moneyline") or {}
                rows.append({
                    "game_source_id": str(event["id"]),
                    "provider": (o.get("provider") or {}).get("name") or "espn",
                    "spread": o.get("spread"),
                    "over_under": o.get("overUnder"),
                    "home_ml": _american(((ml.get("home") or {}).get("close") or {}).get("odds")),
                    "away_ml": _american(((ml.get("away") or {}).get("close") or {}).get("odds")),
                })
    schema = {"game_source_id": pl.String, "provider": pl.String, "spread": pl.Float64,
              "over_under": pl.Float64, "home_ml": pl.Float64, "away_ml": pl.Float64}
    return pl.DataFrame(rows, schema=schema).filter(pl.col("spread").is_not_null()).unique(
        ["game_source_id", "provider"], keep="first")


def norm_espn_scoreboard_scores(df: pl.DataFrame, season: int) -> pl.DataFrame:
    """Raw ESPN scoreboard JSON -> scores for games that have started."""
    rows = []
    for raw in df["raw_json"]:
        for event in json.loads(raw).get("events", []):
            comp = event["competitions"][0]
            status = (comp.get("status") or event.get("status") or {}).get("type") or {}
            if status.get("state") == "pre":
                continue
            side = {c.get("homeAway"): c for c in comp.get("competitors", [])}
            try:
                home, away = int(side["home"]["score"]), int(side["away"]["score"])
            except (KeyError, TypeError, ValueError):
                continue
            rows.append({"source_id": str(event["id"]), "home_score": home, "away_score": away,
                         "completed": bool(status.get("completed"))})
    schema = {"source_id": pl.String, "home_score": pl.Int64, "away_score": pl.Int64,
              "completed": pl.Boolean}
    return pl.DataFrame(rows, schema=schema)


def norm_talent(df: pl.DataFrame, season: int) -> pl.DataFrame:
    df = df.with_columns(_sid("team_id").alias("team_source_id"), pl.lit(season).alias("season"))
    return melt_numeric(df, ["team_source_id", "season"])


def norm_ratings_final(df: pl.DataFrame, season: int) -> pl.DataFrame:
    """End-of-season ratings. NOTE: these include postseason games -> not usable pre-bowl."""
    df = df.with_columns(_sid("team_id").alias("team_source_id"), pl.lit(season).alias("season"))
    return (
        melt_numeric(df, ["team_source_id", "season"], prefix="ratings.")
        .rename({"stat_key": "system"})
        .with_columns(pl.lit("final").alias("as_of"))
    )


def norm_fpi_weekly(df: pl.DataFrame, season: int) -> pl.DataFrame:
    df = df.with_columns(
        _sid("team_id").alias("team_source_id"),
        pl.lit(season).alias("season"),
        pl.format(
            "{}-w{}", pl.col("season_type"), pl.col("week").cast(pl.String).str.zfill(2)
        ).alias("as_of"),
    )
    return (
        melt_numeric(
            df, ["team_source_id", "season", "as_of"], prefix="fpi.", exclude={"run_date_time_key"}
        )
        .rename({"stat_key": "system"})
        # same team/week can appear in more than one snapshot run; keep the last
        .unique(["team_source_id", "season", "as_of", "system"], keep="last")
    )


def _per_game(df: pl.DataFrame, season: int, team_col: str, prefix: str = "") -> pl.DataFrame:
    df = df.with_columns(
        _sid(team_col).alias("team_source_id"),
        _sid("game_id").alias("game_source_id"),
        pl.lit(season).alias("season"),
    )
    return melt_numeric(
        df, ["team_source_id", "game_source_id", "season"], prefix=prefix, exclude={team_col}
    ).unique(["team_source_id", "game_source_id", "stat_key"], keep="last")


def norm_adv_team(df: pl.DataFrame, season: int) -> pl.DataFrame:
    return _per_game(df, season, "pos_team_id")


def norm_power_index(df: pl.DataFrame, season: int) -> pl.DataFrame:
    return _per_game(df, season, "team_id", prefix="bpi.")


def norm_team_box(df: pl.DataFrame, season: int) -> pl.DataFrame:
    """ESPN box scores are strings: '5-12' -> _made/_att, '31:20' -> minutes, else float."""
    stat_cols = [c for c, t in zip(df.columns, df.dtypes) if t == pl.String and c not in (
        "team_abbreviation", "team_name", "home_away", "season_type")]
    exprs: list[pl.Expr] = []
    for c in stat_cols:
        parts = pl.col(c).str.split_exact("-", 1)
        if c == "possessionTime":
            mmss = pl.col(c).str.split_exact(":", 1)
            exprs.append(
                (mmss.struct.field("field_0").cast(pl.Float64, strict=False)
                 + mmss.struct.field("field_1").cast(pl.Float64, strict=False) / 60).alias(c)
            )
        elif c in ("thirdDownEff", "fourthDownEff", "completionAttempts", "totalPenaltiesYards"):
            exprs.append(parts.struct.field("field_0").cast(pl.Float64, strict=False).alias(f"{c}_a"))
            exprs.append(parts.struct.field("field_1").cast(pl.Float64, strict=False).alias(f"{c}_b"))
        else:
            exprs.append(pl.col(c).cast(pl.Float64, strict=False).alias(c))
    df = df.select("team_id", "game_id", *exprs)
    return _per_game(df, season, "team_id", prefix="box.")


# ---------- adapter ----------

class CFBAdapter:
    sport = SPORT
    margin_sigma = 14.0  # refit by the bowl study
    home_field = 2.5

    def current_season(self, today: date | None = None) -> int:
        today = today or date.today()
        # Bowls in January belong to the previous fall's season.
        return today.year if today.month >= 8 else today.year - 1

    def datasets(self) -> list[DatasetSpec]:
        from sportsdataverse import cfb  # imported lazily: heavy import

        return [
            DatasetSpec("teams", "teams", cfb.load_cfb_teams, norm_teams),
            DatasetSpec("schedule", "games", cfb.load_cfb_schedule, norm_games, live=True),
            DatasetSpec("betting", "lines", cfb.load_cfb_betting, norm_lines, live=True),
            # Bulk betting releases lag for upcoming games; ESPN's raw scoreboard has current
            # lines for all postseason games in ONE call.
            DatasetSpec(
                "espn_scoreboard_post", "lines", cfb.espn_cfb_scoreboard,
                norm_espn_scoreboard_odds, live=True, current_only=True,
                params=lambda season: {"dates": season, "season_type": 3, "groups": 80,
                                       "return_parsed": False},
            ),
            # Same raw response as above (cache_as): scores cost no extra call.
            DatasetSpec(
                "espn_scores_post", "scores", cfb.espn_cfb_scoreboard,
                norm_espn_scoreboard_scores, live=True, current_only=True,
                cache_as="espn_scoreboard_post",
                params=lambda season: {"dates": season, "season_type": 3, "groups": 80,
                                       "return_parsed": False},
            ),
            DatasetSpec("team_talent", "team_stat", cfb.load_cfb_team_talent, norm_talent),
            DatasetSpec("ratings", "team_rating", cfb.load_cfb_ratings, norm_ratings_final),
            DatasetSpec("fpi_weekly", "team_rating", cfb.load_cfb_fpi_weekly, norm_fpi_weekly),
            DatasetSpec("adv_team", "team_game_stat", cfb.load_cfb_adv_team, norm_adv_team),
            DatasetSpec("team_box", "team_game_stat", cfb.load_cfb_team_box, norm_team_box),
            DatasetSpec("power_index", "team_game_stat", cfb.load_cfb_power_index, norm_power_index),
        ]


register(SPORT)(CFBAdapter)
