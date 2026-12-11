#!/usr/bin/env bash
# MonoGS RGB-D TUM entrypoint (upstream configs/rgbd/tum/<seq>.yaml; GUI, wandb, periodic
# trajectory plots and the built-in render eval are off so the run window holds SLAM only).
# Writes traj_tum.txt (all frames, patched), point_cloud/final/point_cloud.ply, monogs.log
# under /out.
set -euo pipefail

DATA=/data
OUT=/out
ROOT=/opt/MonoGS
SEQ=rgbd_dataset_freiburg1_desk

while [[ $# -gt 0 ]]; do
  case "$1" in
    --data) DATA="$2"; shift 2 ;;
    --out)  OUT="$2"; shift 2 ;;
    --seq)  SEQ="$2"; shift 2 ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done

case "$SEQ" in
  rgbd_dataset_freiburg1_desk) BASE=fr1_desk ;;
  rgbd_dataset_freiburg2_xyz) BASE=fr2_xyz ;;
  rgbd_dataset_freiburg3_long_office_household) BASE=fr3_office ;;
  *) echo "no MonoGS config for $SEQ" >&2; exit 2 ;;
esac

mkdir -p "$OUT"
# slam.py names its results dir from the last 3 components of dataset_path.
mkdir -p /work/tum
ln -sfn "$DATA" "/work/tum/$SEQ"
DATA="/work/tum/$SEQ"
cd "$ROOT"
CFG=configs/rgbd/tum/harness.yaml
cat > "$CFG" <<EOF
inherit_from: "configs/rgbd/tum/${BASE}.yaml"
Dataset:
  dataset_path: "${DATA}"
Results:
  save_results: True
  save_dir: "${OUT}/monogs"
  save_trj: False
  use_gui: False
  eval_rendering: False
  use_wandb: False
EOF

# The trajectory is written when tracking ends; the multiprocess shutdown after that can crash
# (CUDA IPC "invalid device context") or hang, so it gets a grace period and is then killed.
python3 slam.py --config "$CFG" > "$OUT/monogs.log" 2>&1 &
PID=$!
while kill -0 "$PID" 2>/dev/null; do
  if [[ -n "$(find "$OUT/monogs" -name traj_tum.txt 2>/dev/null)" ]]; then
    for _ in $(seq 60); do kill -0 "$PID" 2>/dev/null || break; sleep 2; done
    if kill -0 "$PID" 2>/dev/null; then
      echo "slam.py still running 120 s after the trajectory was written; killing" >> "$OUT/monogs.log"
      pkill -9 -f "multiprocessing" || true
      kill -9 "$PID" || true
    fi
    break
  fi
  sleep 5
done
wait "$PID" || echo "slam.py exited with status $?" >> "$OUT/monogs.log"

RES="$(find "$OUT/monogs" -name traj_tum.txt | head -1)"
if [[ -z "$RES" || ! -s "$RES" ]]; then
  echo "MonoGS did not write a TUM trajectory" >&2
  exit 1
fi
RES_DIR="$(dirname "$RES")"
cp -f "$RES" "$OUT/traj_tum.txt"
cp -f "$RES" "$OUT/CameraTrajectory.txt"
[[ -d "$RES_DIR/point_cloud" ]] && cp -r "$RES_DIR/point_cloud" "$OUT/"
[[ -d "$RES_DIR/plot" ]] && cp -r "$RES_DIR/plot" "$OUT/"
wc -l "$OUT/CameraTrajectory.txt"
