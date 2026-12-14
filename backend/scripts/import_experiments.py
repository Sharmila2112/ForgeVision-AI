"""Import training runs from a model directory into the database.

Usage (from backend/):
    python scripts/import_experiments.py --models models

Reads each run's metadata.json and checks its checkpoint hash. Requires the database configured by FV_DATABASE_URL.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.db.session import get_session_factory  # noqa: E402
from app.services.experiments import import_run_directories  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", type=Path, required=True, help="directory containing one folder per run")
    args = parser.parse_args()

    with get_session_factory()() as session:
        result = import_run_directories(session, args.models)
    for name in result.imported:
        print(f"imported  {name}")
    for line in result.skipped:
        print(f"skipped   {line}")
    print(f"{len(result.imported)} imported, {len(result.skipped)} skipped")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
