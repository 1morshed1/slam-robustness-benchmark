#!/usr/bin/env bash
# Photo-SLAM TUM RGB-D entrypoint (no_viewer). Writes CameraTrajectory_TUM.txt under /out.
set -euo pipefail

DATA=/data
OUT=/out
ROOT=/opt/Photo-SLAM
SEQ=rgbd_dataset_freiburg1_desk

while [[ $# -gt 0 ]]; do
  case "$1" in
    --data) DATA="$2"; shift 2 ;;
    --out)  OUT="$2"; shift 2 ;;
    --seq)  SEQ="$2"; shift 2 ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done

mkdir -p "$OUT"
cd "$OUT"

# Per-sequence ORB config + bundled associations, as in scripts/tum_rgbd.sh (paper script);
# the gaussian mapper config is the shared tum_rgbd.yaml there too.
NAME="tum_${SEQ#rgbd_dataset_}"
ORB_CFG="${ROOT}/cfg/ORB_SLAM3/RGB-D/TUM/${NAME}.yaml"
if [[ ! -f "$ORB_CFG" ]]; then
  echo "no Photo-SLAM ORB config for sequence $SEQ ($ORB_CFG)" >&2
  exit 2
fi
ASSOC="${DATA}/associations.txt"
BUNDLED="${ROOT}/cfg/ORB_SLAM3/RGB-D/TUM/associations/${NAME}.txt"
if [[ -f "$BUNDLED" ]]; then
  ASSOC="$BUNDLED"
fi
echo "seq=$SEQ orb_cfg=$ORB_CFG assoc=$ASSOC"

VOCAB="${ROOT}/ORB-SLAM3/Vocabulary/ORBvoc.txt"
GS_CFG="${ROOT}/cfg/gaussian_mapper/RGB-D/TUM/tum_rgbd.yaml"
BIN="${ROOT}/bin/tum_rgbd"

"$BIN" "$VOCAB" "$ORB_CFG" "$GS_CFG" "$DATA" "$ASSOC" "$OUT" no_viewer \
  | tee "$OUT/photo_slam.log"

# Canonical name for harness eval
if [[ -f "$OUT/CameraTrajectory_TUM.txt" ]]; then
  cp -f "$OUT/CameraTrajectory_TUM.txt" "$OUT/CameraTrajectory.txt"
fi

if [[ ! -s "$OUT/CameraTrajectory.txt" ]]; then
  echo "Photo-SLAM did not write a TUM trajectory" >&2
  exit 1
fi

wc -l "$OUT/CameraTrajectory.txt"
