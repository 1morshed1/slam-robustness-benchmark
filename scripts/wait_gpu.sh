#!/usr/bin/env bash
# Wait until GPU-1 looks free enough for a Photo-SLAM / GS job.
# Default: free >= 40000 MiB, util <= 5% and power <= 45 W for STABLE consecutive samples.
# The power bound matches the report's idle-baseline exclusion (IDLE_MAX_W): a co-tenant that
# only holds memory keeps the GPU clocked up (~90 W idle), and every run would be excluded.
set -euo pipefail

GPU_INDEX="${GPU_INDEX:-1}"
MIN_FREE_MIB="${MIN_FREE_MIB:-40000}"
MAX_UTIL="${MAX_UTIL:-5}"
MAX_POWER_W="${MAX_POWER_W:-45}"
STABLE="${STABLE:-3}"
POLL_S="${POLL_S:-30}"
LOG="${LOG:-/tmp/wait_gpu${GPU_INDEX}.log}"

ok=0
echo "$(date -Is) waiting on GPU-${GPU_INDEX}: free>=${MIN_FREE_MIB}MiB util<=${MAX_UTIL}% power<=${MAX_POWER_W}W x${STABLE}" | tee -a "$LOG"
while true; do
  IFS=', ' read -r free util power < <(nvidia-smi -i "$GPU_INDEX" \
    --query-gpu=memory.free,utilization.gpu,power.draw --format=csv,noheader,nounits)
  echo "$(date -Is) GPU-${GPU_INDEX} free=${free}MiB util=${util}% power=${power}W" | tee -a "$LOG"
  if (( free >= MIN_FREE_MIB && util <= MAX_UTIL )) && (( ${power%.*} <= MAX_POWER_W )); then
    ok=$((ok + 1))
    echo "  consecutive ok ${ok}/${STABLE}" | tee -a "$LOG"
    if (( ok >= STABLE )); then
      echo "$(date -Is) GPU-${GPU_INDEX} ready" | tee -a "$LOG"
      exit 0
    fi
  else
    ok=0
  fi
  sleep "$POLL_S"
done
