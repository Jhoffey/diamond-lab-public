"""Settings in one place, so no script hard-codes a path.

Set DIAMOND_CSV_DIRS (folders separated by os.pathsep) to point at your
combined season CSVs, or drop them in data/seasons/.
"""
import os
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent

# Folders searched, in order, for a season's combined CSV.
_env_dirs = os.environ.get("DIAMOND_CSV_DIRS")
SEASON_CSV_DIRS = (
    [Path(d) for d in _env_dirs.split(os.pathsep) if d]
    if _env_dirs
    else [
        PROJECT_DIR / "data" / "seasons",
        Path.home() / "OneDrive" / "Documents" / "trackman_files" / "combined",
        Path.home() / "OneDrive" / "Documents",
    ]
)

# The SQLite database is one file. Swapping to Postgres later means
# changing only this line, e.g. "postgresql://user:pass@localhost/diamond".
# DIAMOND_DB_URL overrides it (the tests point it at a throwaway file).
DATABASE_URL = os.environ.get("DIAMOND_DB_URL", f"sqlite:///{PROJECT_DIR / 'data' / 'diamond.db'}")
