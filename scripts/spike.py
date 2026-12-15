"""Phase 1 data spike: fetch one season of each dataset through the budget gate and
print its columns. Results land in the raw cache, so later syncs reuse them for free."""

import sys

import polars as pl
import sportsdataverse.cfb as cfb

from pycfp.ingest import budget

SEASON = int(sys.argv[1]) if len(sys.argv) > 1 else 2025
DATASETS = {
    "schedule": cfb.load_cfb_schedule,
    "teams": cfb.load_cfb_teams,
    "betting": cfb.load_cfb_betting,
    "ratings": cfb.load_cfb_ratings,
    "team_box": cfb.load_cfb_team_box,
    "team_talent": cfb.load_cfb_team_talent,
    "fpi_weekly": cfb.load_cfb_fpi_weekly,
    "power_index": cfb.load_cfb_power_index,
    "adv_team": cfb.load_cfb_adv_team,
}

for name, fn in DATASETS.items():
    try:
        df = budget.fetch(fn, sport="cfb", dataset=name, cache_key=str(SEASON), seasons=SEASON)
    except Exception as exc:
        print(f"\n## {name}: ERROR {exc!r}")
        continue
    print(f"\n## {name}: {df.height} rows x {df.width} cols")
    print(", ".join(f"{c}:{t}" for c, t in zip(df.columns, df.dtypes)))
print(f"\nAPI calls this month: {budget.calls_this_month()}")
