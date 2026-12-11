#!/usr/bin/env bash
cd /workspace/projects/gs-slam
export POLL_S=10 PYTHONUNBUFFERED=1
for c in p3_depth p3_smoke_gs; do
  .venv/bin/python -m harness.orchestrator.run --config harness/orchestrator/configs/$c.yaml \
    --store store/${c}_energy.sqlite --out-root runs/${c}_energy --wait-gpu --idle-baseline-s 10 \
    >> logs/${c}_energy.log 2>&1
done
