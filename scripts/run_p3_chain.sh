#!/usr/bin/env bash
# Sequential P3 chain (one orchestrator at a time): MASt3R fr1 RGB grid, then MASt3R fr2/fr3,
# then the reduced RGB-D fr2/fr3 grid. Each grid waits for its pregen log to report success.
set -u
cd "$(dirname "$0")/.."

wait_ok() {
  for log in "$@"; do
    until grep -q '^PREGEN_EXIT=' "$log" 2>/dev/null; do sleep 60; done
    grep -q '^PREGEN_EXIT=0$' "$log" || { echo "pregen failed: $log"; exit 1; }
  done
}

grid() {  # grid <config> [<store/out name, default = config>]
  echo "=== $1 start $(date -Is)"
  .venv/bin/python -m harness.orchestrator.run --config "harness/orchestrator/configs/$1.yaml" \
    --store "store/${2:-$1}.sqlite" --out-root "runs/${2:-$1}" --idle-baseline-s 10
  echo "=== $1 exit=$? $(date -Is)"
}

if [ "${1:-}" != "--skip-done" ]; then
  wait_ok logs/pregen_variants_fr1.log
  grid p3_mast3r_rgb
fi
wait_ok logs/pregen_rgbd_dataset_freiburg2_xyz.log logs/pregen_rgbd_dataset_freiburg3_long_office_household.log
grid p3_mast3r_fr23
grid p3_mast3r_fr23_det p3_mast3r_fr23
grid p3_fr23
echo CHAIN_DONE
