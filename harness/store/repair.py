"""Store repair after reboots / disk stalls (docs/AUTONOMY.md §1).

Removes records that must be re-run, so the resumable orchestrator redoes those cells:
  - false crashes: outcome == "crash" from a docker-command timeout, although the run left a
    non-empty trajectory (container cleanup timing out during a disk stall);
  - contaminated energy (only for stores passed via --energy): idle baseline above
    IDLE_MAX_W, i.e. a co-tenant held GPU-1 during the idle window.

Nothing is deleted: each removed row is appended to `<store>.removed.jsonl` and its run
directory is renamed with a `.<reason>_invalid` suffix.

Usage:
    python -m harness.store.repair --stores store/a.sqlite ... --energy store/a.sqlite ...
"""

from __future__ import annotations

import argparse
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from ..analysis.report import IDLE_MAX_W

_TRAJ_NAMES = ("CameraTrajectory.txt", "traj_tum.txt", "CameraTrajectory_TUM.txt")


def _has_trajectory(run_dir: Path) -> bool:
    return any((run_dir / n).is_file() and (run_dir / n).stat().st_size > 0 for n in _TRAJ_NAMES)


def _reason(row: sqlite3.Row, energy: bool) -> str | None:
    extra = json.loads(row["extra_json"] or "{}")
    if (row["outcome"] == "crash" and "timed out" in str(extra.get("extra_json_error", ""))
            and row["raw_log_dir"] and _has_trajectory(Path(row["raw_log_dir"]))):
        return "false_crash"
    if energy and (extra.get("idle_baseline_w") or 0) > IDLE_MAX_W:
        return "contaminated"
    return None


def repair(store: Path, energy: bool = False, root: Path = Path(".")) -> list[tuple[str, str]]:
    """Remove rows needing a re-run; returns [(cell_key, reason)]."""
    if not store.is_file():
        return []
    with sqlite3.connect(store) as c:
        c.row_factory = sqlite3.Row
        bad = [(r, why) for r in c.execute("SELECT * FROM runs").fetchall()
               if (why := _reason(r, energy))]
        if not bad:
            return []
        stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
        with open(f"{store}.removed.jsonl", "a") as log:
            for r, why in bad:
                log.write(json.dumps(dict(r, removed_reason=why, removed_utc=stamp)) + "\n")
        for r, why in bad:
            c.execute("DELETE FROM runs WHERE cell_key = ?", (r["cell_key"],))
    for r, why in bad:
        d = root / r["raw_log_dir"] if r["raw_log_dir"] else None
        if d is not None and d.is_dir():
            dst = d.with_name(f"{d.name}.{why}_invalid")
            if dst.exists():
                dst = d.with_name(f"{d.name}.{why}_invalid.{stamp.replace(':', '')}")
            d.rename(dst)
    return [(r["cell_key"], why) for r, why in bad]


def main() -> None:
    ap = argparse.ArgumentParser(description="Remove false crashes / contaminated energy rows.")
    ap.add_argument("--stores", nargs="*", type=Path, default=[])
    ap.add_argument("--energy", nargs="*", type=Path, default=[],
                    help="stores whose energy must be clean (contaminated rows are re-run)")
    a = ap.parse_args()
    energy = {p.resolve() for p in a.energy}
    for s in dict.fromkeys(a.stores + a.energy):
        for key, why in repair(s, energy=s.resolve() in energy):
            print(f"{s}: removed {why}: {key}")


if __name__ == "__main__":
    main()
