#!/usr/bin/env bash
# Resumable sweep queue (docs/AUTONOMY.md). Safe to call repeatedly (cron @reboot + */30):
# exits if another queue or any orchestrator is running; otherwise repairs the stores and runs
# the queued sweeps in order. Finished cells are skipped by the orchestrator, so each call
# resumes where the previous one died. Contaminated energy rows are removed by repair and
# re-run (at most MAX_PASSES per sweep per call).
set -u
ROOT=/workspace/projects/gs-slam
cd "$ROOT" || exit 1
export PATH=/usr/local/cuda-12.8/bin:/usr/local/bin:/usr/bin:/bin
export HOME=/workspace
export DOCKER_HOST=tcp://localhost:2376 DOCKER_TLS_VERIFY=1 DOCKER_CERT_PATH=$HOME/.docker/certs
export POLL_S=10 PYTHONUNBUFFERED=1
MAX_PASSES=3
LOG=logs/autoqueue.log
PY=.venv/bin/python

exec 9> /tmp/gs-slam-autoqueue.lock
flock -n 9 || exit 0
if pgrep -f "harness.orchestrator.run|run_p3_energy.sh|eval_render.sh" > /dev/null; then
  exit 0
fi

# config -> store/run/log stem. All are idle-gated energy-clean sweeps (GPU-1 only).
# "render" = offline official render eval of the clean stores (between sweeps, never during one).
QUEUE=(
  "p3_depth:p3_depth_energy"
  "p3_smoke_gs:p3_smoke_gs_energy"
  "render"
)
RENDER_STORES=(store/p2_clean_multiseq.sqlite)

log() { echo "$(date -u +%FT%TZ) $*" >> "$LOG"; }

render_eval() {
  for s in "${RENDER_STORES[@]}"; do
    mapfile -t todo < <($PY -m harness.eval.render_store --store "$s" --pending)
    log "render eval $s: ${#todo[@]} pending"
    [ "${#todo[@]}" -gt 0 ] && scripts/eval_render.sh "${todo[@]}" >> logs/render_eval.log 2>&1
    $PY -m harness.eval.render_store --store "$s" >> "$LOG" 2>&1
  done
}

log "autoqueue start (uptime: $(uptime -p))"
$PY -m harness.store.repair --stores store/*.sqlite >> "$LOG" 2>&1

for item in "${QUEUE[@]}"; do
  [ "$item" = render ] && { render_eval; continue; }
  cfg=${item%%:*}; stem=${item#*:}
  [ -f "harness/orchestrator/configs/$cfg.yaml" ] || { log "skip $cfg (no config)"; continue; }
  for pass in $(seq 1 $MAX_PASSES); do
    log "run $cfg -> $stem (pass $pass)"
    $PY -m harness.orchestrator.run --config "harness/orchestrator/configs/$cfg.yaml" \
      --store "store/$stem.sqlite" --out-root "runs/$stem" --wait-gpu --idle-baseline-s 10 \
      >> "logs/$stem.log" 2>&1
    removed=$($PY -m harness.store.repair --energy "store/$stem.sqlite" | tee -a "$LOG" | wc -l)
    [ "$removed" -eq 0 ] && break
  done
done
log "autoqueue done"
