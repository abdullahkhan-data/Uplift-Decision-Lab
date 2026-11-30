"""Copy a finished run's shareable outputs into ``results/<name>/`` and ``site/data/``.

Usage: ``uv run python scripts/publish_run.py runs/hillstrom hillstrom``

Only aggregate outputs are published (metrics, curves, per-decile tables, the memo).
Fitted models and customer-level data stay in the git-ignored ``runs/`` directory.
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

from uplift_lab.export import export_site_data

ROOT = Path(__file__).resolve().parents[1]


def main(run_dir: Path, name: str) -> None:
    """Publish ``run_dir`` under ``name``."""
    target = ROOT / "results" / name
    target.mkdir(parents=True, exist_ok=True)
    for filename in ("results.json", "memo.md", "memo.html"):
        shutil.copyfile(run_dir / filename, target / filename)
    export_site_data(run_dir, ROOT / "site" / "data", name=name)
    print(f"published {run_dir} -> {target} and site/data ({name})")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    main(Path(sys.argv[1]), sys.argv[2])
