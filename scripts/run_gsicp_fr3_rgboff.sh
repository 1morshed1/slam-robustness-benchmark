#!/usr/bin/env bash
# GS-ICP fr3 photometric-off ablation (docs/gsicp-fr3-mechanism-task.md, geometry path).
set -u
cd "$(dirname "$0")/.."

echo "=== p3_gsicp_fr3_rgboff start $(date -Is)"
.venv/bin/python -u -m harness.orchestrator.run \
  --config harness/orchestrator/configs/p3_gsicp_fr3_rgboff.yaml \
  --store store/p3_gsicp_fr3_rgboff.sqlite --out-root runs/p3_gsicp_fr3_rgboff \
  --idle-baseline-s 10 --shuffle 20261028
echo "=== p3_gsicp_fr3_rgboff exit=$? $(date -Is)"
echo RGBOFF_DONE
