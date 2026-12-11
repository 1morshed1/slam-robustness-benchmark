"""Upload existing results to Weights & Biases: one table per store, report figures, and an
artifact with every store + reports/latest. Needs WANDB_API_KEY (or `wandb login`).

    WANDB_API_KEY=... .venv/bin/python scripts/upload_wandb.py [--project gs-slam]
"""
from __future__ import annotations

import argparse
import sqlite3
import subprocess
from pathlib import Path

import pandas as pd
import wandb

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", default="gs-slam")
    ap.add_argument("--entity", default=None)
    a = ap.parse_args()

    sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                         capture_output=True, text=True).stdout.strip()
    stores = sorted((ROOT / "store").glob("*.sqlite"))
    run = wandb.init(project=a.project, entity=a.entity, name=f"results-{sha}",
                     job_type="upload", config={"git_commit": sha, "n_stores": len(stores)})

    for p in stores:
        with sqlite3.connect(p) as c:
            df = pd.read_sql_query("select * from runs", c)
        run.log({f"store/{p.stem}": wandb.Table(dataframe=df)})
        print(f"{p.stem}: {len(df)} rows")

    report = ROOT / "reports" / "latest"
    run.log({f"report/{png.stem}": wandb.Image(str(png)) for png in sorted(report.glob("*.png"))})

    art = wandb.Artifact("gs-slam-results", type="results", metadata={"git_commit": sha})
    for p in stores + sorted((ROOT / "store").glob("*.removed.jsonl")):
        art.add_file(str(p), name=f"store/{p.name}")
    art.add_dir(str(report), name="reports/latest")
    run.log_artifact(art)
    run.finish()


if __name__ == "__main__":
    main()
