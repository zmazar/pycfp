# pycfp

Pick college football bowl games against the spread using
[SportsDataverse](https://github.com/sportsdataverse/sportsdataverse-py) data. pycfp stores
schedules, betting lines, ratings and team stats in a local SQLite database. It turns them into
ATS confidence pick sets, which you can manage from a command line or a small local web app.

## Requirements

- Python 3.10 or newer
- Internet access the first time you sync data. Later syncs reuse the local cache.

## Setup

```powershell
# from the project root
python -m venv .venv
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned   # PowerShell, once: allow Activate.ps1 to run
.venv\Scripts\Activate.ps1        # PowerShell
# source .venv/Scripts/activate   # Git Bash on Windows
# source .venv/bin/activate       # macOS / Linux

pip install -e ".[dev]"
```

This installs the `pycfp` command into the virtual environment.

Windows blocks PowerShell scripts by default, so `Activate.ps1` fails with "running scripts is
disabled on this system". The `Set-ExecutionPolicy` line fixes this for your user account, and you
only need to run it once. If you'd rather allow scripts only in the current window, use
`Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` instead.

### Create the database

```powershell
pycfp init-db
```

This runs the Alembic migrations. By default the database is `data/pycfp.db`, and the
`data/` folder is created if it doesn't exist. Run the command again after pulling new
migrations.

## Load data

```powershell
pycfp sync --dry-run   # list the API calls a sync would make, without making them
pycfp sync             # fetch the current season and the two before it
pycfp sync --seasons 2022-2025
```

SportsDataverse allows about **1,000 calls a month**. Every call goes through a budget gate that
caches the raw result under `data/raw/` and logs the call, so data you already have costs nothing
to load again. Use these options with care:

- `--force` fetches data again even if it's already stored. This uses calls.
- `--refresh-stats` fetches current-season stats and ratings again. Run it once, after the
  conference championships.
- `-d/--dataset NAME` limits the sync to one dataset, such as `-d betting`.

Check how many calls you've used:

```powershell
pycfp budget
```

To see the stored bowl games and their lines:

```powershell
pycfp games            # this season's bowls
pycfp games --season 2024 --all
```

## Run the web app

```powershell
pycfp web              # http://127.0.0.1:8000
pycfp web --reload     # restart automatically when code changes
pycfp web --host 0.0.0.0 --port 8080
```

The web app is for a single local user and has no login. From it you can:

- **Sets**: create, open and archive pick sets.
- **Board**: reorder confidence values by dragging, flip a pick to the other side, lock picks at
  the current line, add notes, and refresh lines and scores. A refresh shows the API calls it will
  make before it runs.
- **Factors**: set per-game adjustments, such as injuries or opt-outs, and their point values.
- **Results**: see graded picks and the running score.

## Command-line workflow

The CLI and the web app use the same services, so you can use either one.

```powershell
pycfp picks new "My bowl picks"     # create a set from the frozen strategy and generate picks
pycfp picks list
pycfp picks show 1
pycfp picks flip 1 <game_id>        # take the other side
pycfp picks conf 1 <game_id> 25     # pin a confidence value
pycfp picks lock 1                  # lock all picks at the current lines (--unlock to undo)
pycfp picks generate 1              # regenerate; overrides and locks are kept
pycfp results 1                     # grade finished games and show the score
```

Run `pycfp --help` or `pycfp <command> --help` to see every option. Add `-v` for verbose logging.

## Studies and the pick strategy

New pick sets use the frozen strategy in
[src/pycfp/model/strategy.yaml](src/pycfp/model/strategy.yaml). To retrain it, run these
commands. They make no API calls.

```powershell
pycfp study --seasons 2023-2025     # backtest which stats picked past bowls best → reports/
pycfp factor-study                  # estimate game-factor point values from finished bowls
pycfp strategy freeze               # freeze reports/strategy_candidate.yaml into strategy.yaml
pycfp strategy show
```

The reports are written to `reports/`, which git ignores.

## Configuration

To change a setting, set a `PYCFP_*` environment variable or put the setting in a `.env` file in
the project root.

| Variable                         | Default            | Meaning                                       |
|----------------------------------|--------------------|-----------------------------------------------|
| `PYCFP_DATA_DIR`                 | `./data`           | Database and raw API cache                    |
| `PYCFP_DB_URL`                   | SQLite in data dir | Any SQLAlchemy URL                            |
| `PYCFP_API_MONTHLY_LIMIT`        | `1000`             | Monthly SportsDataverse call budget           |
| `PYCFP_API_RESERVE`              | `100`              | Calls held back for current-season refreshes  |
| `PYCFP_API_WARN_FRACTION`        | `0.8`              | Warn after using this share of the budget     |
| `PYCFP_CURRENT_SEASON_TTL_HOURS` | `12`               | How long current-season data stays fresh      |

The "current season" is the year of the fall it started in, so bowls played in January count
toward the previous year.

## Development

```powershell
pytest
ruff check .
```

Each test gets its own temporary database and cache directory, so running the tests doesn't
touch `data/`.
