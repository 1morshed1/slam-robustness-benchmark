#!/usr/bin/env bash
# GS-ICP-SLAM TUM entrypoint (30 FPS-limited mode, tum.sh hyperparameters; tum.sh uses the
# same hyperparameters for all three TUM sequences, only the camera config differs).
# Writes traj_tum.txt (patched), scene.ply, gs_icp_slam.log under /out.
set -euo pipefail

DATA=/data
OUT=/out
ROOT=/opt/GS_ICP_SLAM
MODE=limited
SEQ=rgbd_dataset_freiburg1_desk

while [[ $# -gt 0 ]]; do
  case "$1" in
    --data) DATA="$2"; shift 2 ;;
    --out)  OUT="$2"; shift 2 ;;
    --unlimited) MODE=unlimited; shift ;;
    --seq)  SEQ="$2"; shift 2 ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done

SCRIPT=gs_icp_slam.py
[[ "$MODE" == unlimited ]] && SCRIPT=gs_icp_slam_unlimit.py

mkdir -p "$OUT"
cd "$ROOT"
python3 "$SCRIPT" \
  --dataset_path "$DATA" \
  --config "configs/TUM/${SEQ}.txt" \
  --output_path "$OUT" \
  --keyframe_th 0.81 \
  --knn_maxd 99999.0 \
  --overlapped_th 1e-3 \
  --max_correspondence_distance 0.03 \
  --trackable_opacity_th 0.09 \
  --overlapped_th2 1e-3 \
  --downsample_rate 5 \
  --save_results \
  2>&1 | tee "$OUT/gs_icp_slam.log"

if [[ ! -s "$OUT/traj_tum.txt" ]]; then
  echo "GS-ICP-SLAM did not write a TUM trajectory" >&2
  exit 1
fi
cp -f "$OUT/traj_tum.txt" "$OUT/CameraTrajectory.txt"
wc -l "$OUT/CameraTrajectory.txt"
