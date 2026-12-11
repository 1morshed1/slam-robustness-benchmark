#!/usr/bin/env bash
# GS-ICP fr3 mediator test (mechanism task, update D), after the photometric-off ablation.
set -u
cd "$(dirname "$0")/.."

until grep -q '^RGBOFF_DONE' logs/gsicp_fr3_rgboff.log 2>/dev/null; do sleep 60; done

echo "=== p3_gsicp_fr3_mechlog start $(date -Is)"
.venv/bin/python -u -m harness.orchestrator.run \
  --config harness/orchestrator/configs/p3_gsicp_fr3_mechlog.yaml \
  --store store/p3_gsicp_fr3_mechlog.sqlite --out-root runs/p3_gsicp_fr3_mechlog \
  --idle-baseline-s 10 --shuffle 20261029
echo "=== p3_gsicp_fr3_mechlog exit=$? $(date -Is)"
echo MECHLOG_DONE
