"""Accuracy-only store from energy-contaminated runs that `repair` removed.

A co-tenant holding GPU-1 memory raises the idle baseline (energy unusable) but does not change
pose accuracy (AUTONOMY §4). Each contaminated row in `<store>.removed.jsonl` becomes one run in
the target store, energy fields cleared, cell_key suffixed with its pass so repeated passes of
the same cell stay separate runs. Rebuilt from scratch on every call (idempotent).

Usage:
    python -m harness.store.salvage --removed store/a.sqlite.removed.jsonl --out store/a_acc.sqlite
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from .db import ResultStore

ENERGY_FIELDS = ("joules_total", "joules_per_frame", "joules_per_keyframe", "avg_power_w",
                 "dynamic_joules", "edp", "power_source")


def salvage(removed: Path, out: Path) -> int:
    out.unlink(missing_ok=True)
    store = ResultStore(out)
    seen: Counter = Counter()
    for line in removed.read_text().splitlines():
        r = json.loads(line)
        if r.get("removed_reason") != "contaminated":
            continue
        key = r.pop("cell_key")
        seen[key] += 1
        extra = json.loads(r.pop("extra_json") or "{}")
        extra.pop("idle_baseline_w", None)
        row = {k: v for k, v in r.items() if k not in ENERGY_FIELDS}
        store.upsert(f"{key}|salvage{seen[key]}", {**extra, **row})
    return sum(seen.values())


def main() -> None:
    ap = argparse.ArgumentParser(description="Accuracy-only store from contaminated-energy runs.")
    ap.add_argument("--removed", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    print(f"{a.out}: {salvage(a.removed, a.out)} runs")


if __name__ == "__main__":
    main()
