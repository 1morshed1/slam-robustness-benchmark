"""Render metrics (official Photo-SLAM-eval) into the store's psnr/ssim/lpips columns.

Rendering systems only; ORB-SLAM3 builds no renderable map and stays NULL. The eval pass is
offline (`scripts/eval_render.sh`), outside any energy window.

Usage:
    python -m harness.eval.render_store --store S --pending   # run dirs still to evaluate
    python -m harness.eval.render_store --store S             # ingest finished evals
"""

from __future__ import annotations

import argparse
import sqlite3
from pathlib import Path

from .metrics import eval_quality

RENDER_SYSTEMS = ("photo_slam", "gs_icp_slam")


def _rows(store: Path):
    with sqlite3.connect(store) as c:
        c.row_factory = sqlite3.Row
        q = ("SELECT cell_key, raw_log_dir FROM runs WHERE outcome='ok' AND raw_log_dir IS NOT NULL "
             f"AND system IN ({','.join('?' * len(RENDER_SYSTEMS))})")
        return c.execute(q, RENDER_SYSTEMS).fetchall()


def pending(store: Path, root: Path = Path(".")) -> list[str]:
    """Run dirs of successful rendering runs with no finished eval attempt (no DONE marker)."""
    return [r["raw_log_dir"] for r in _rows(store)
            if (root / r["raw_log_dir"]).is_dir()
            and not (root / r["raw_log_dir"] / "official_eval" / "DONE").is_file()]


def ingest(store: Path, root: Path = Path(".")) -> int:
    """Write psnr/ssim/lpips for every run with eval output; returns rows updated."""
    n = 0
    updates = []
    for r in _rows(store):
        d = root / r["raw_log_dir"] / "official_eval"
        if (d / "psnr.txt").is_file():
            q = eval_quality(d)
            updates.append((q.psnr, q.ssim, q.lpips, r["cell_key"]))
    with sqlite3.connect(store) as c:
        for u in updates:
            n += c.execute("UPDATE runs SET psnr=?, ssim=?, lpips=? WHERE cell_key=?", u).rowcount
    return n


def main() -> None:
    ap = argparse.ArgumentParser(description="Official render metrics into a result store.")
    ap.add_argument("--store", type=Path, required=True)
    ap.add_argument("--pending", action="store_true", help="print run dirs still to evaluate")
    a = ap.parse_args()
    if a.pending:
        for d in pending(a.store):
            print(d)
    else:
        print(f"{a.store}: {ingest(a.store)} rows with render metrics")


if __name__ == "__main__":
    main()
