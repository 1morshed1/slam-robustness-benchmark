#!/usr/bin/env bash
# GS-ICP fr3 gaussian-noise follow-up, run after the hardening chain.
set -u
cd "$(dirname "$0")/.."

until grep -q '^HARDENING_DONE' logs/hardening_chain.log 2>/dev/null; do sleep 60; done

echo "=== p3_gsicp_fr3_gauss start $(date -Is)"
.venv/bin/python -u -m harness.orchestrator.run \
  --config harness/orchestrator/configs/p3_gsicp_fr3_gauss.yaml \
  --store store/p3_gsicp_fr3_gauss.sqlite --out-root runs/p3_gsicp_fr3_gauss --idle-baseline-s 10
echo "=== p3_gsicp_fr3_gauss exit=$? $(date -Is)"
echo FOLLOWUP_DONE
