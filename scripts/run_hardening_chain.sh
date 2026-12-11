#!/usr/bin/env bash
# Headline-hardening grids (docs/headline-hardening-task.md §1, §3), after the P3 chain finishes.
set -u
cd "$(dirname "$0")/.."

until grep -q '^CHAIN_DONE' logs/p3_chain_3.log 2>/dev/null; do sleep 60; done

grid() {
  echo "=== $1 start $(date -Is)"
  .venv/bin/python -u -m harness.orchestrator.run --config "harness/orchestrator/configs/$1.yaml" \
    --store "store/$1.sqlite" --out-root "runs/$1" --idle-baseline-s 10
  echo "=== $1 exit=$? $(date -Is)"
}

grid p3_orb_mono
grid p3_rgbd_gauss_variants
echo HARDENING_DONE
