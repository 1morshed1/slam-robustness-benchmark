#!/usr/bin/env bash
# Official Photo-SLAM-eval on finished Photo-SLAM / GS-ICP-SLAM run dirs (TUM fr1/fr2/fr3).
# One protocol for every renderer: the final map rendered at every tracked frame vs
# undistorted GT (fr1/fr2 camera.yaml; fr3 images are already undistorted) → eval.txt
# (psnr/ssim/lpips) + per-frame psnr/ssim/lpips.txt, copied into RUN_DIR/official_eval/.
# GS-ICP dirs are first laid out like Photo-SLAM's (gsicp_to_pse.py). Offline: never run
# this during an energy sweep on the same GPU.
# Usage: scripts/eval_render.sh RUN_DIR [RUN_DIR ...]
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
C="harness_photo_slam_eval_$$"
# GS-ICP's own per-sequence intrinsics (configs/TUM/*.txt in its image): W H fx fy.
declare -A GSICP_CAM=([1]="640 480 517.3 516.5" [2]="640 480 520.9 521.0" [3]="640 480 535.4 539.2")
declare -A COPIED=()

docker create --name "$C" --gpus device=1 -e CUDA_VISIBLE_DEVICES=0 \
  harness/photo_slam_eval:x86 sleep infinity >/dev/null
trap 'docker rm -f "$C" >/dev/null 2>&1 || true' EXIT
docker start "$C" >/dev/null
docker exec "$C" mkdir -p /data /res /src
docker cp containers/photo_slam_eval/gsicp_to_pse.py "$C:/opt/Photo-SLAM-eval/"

# Non-detached exec gets cut short on this host; launch detached and poll a marker.
run_detached() {  # marker, command
  docker exec -d "$C" bash -c "$2; echo \$? > $1"
  until docker cp "$C:$1" - >/dev/null 2>&1; do sleep 5; done
}

for run in "$@"; do
  run="${run%/}"
  seq="$(grep -o 'rgbd_dataset_freiburg[123][^/]*' <<< "$run" | head -1)"
  fr="${seq:21:1}"
  # Non-detached exec exit codes are always 0 here, so track copies on the host side.
  if [ -z "${COPIED[$seq]:-}" ]; then
    COPIED[$seq]=1
    docker cp "datasets/tum/$seq" "$C:/data/"
    [ "$fr" = 3 ] || docker exec "$C" cp "/opt/Photo-SLAM-eval/TUM/fr$fr/camera.yaml" "/data/$seq/"
  fi
  name="$(echo "$run" | tr '/' '_')"
  case "$run" in
    */photo_slam/*)
      docker cp "$run" "$C:/res/$name" ;;
    */gs_icp_slam/*)
      docker cp "$run" "$C:/src/$name"
      run_detached "/src/$name.CONVERTED" \
        "cd /opt/Photo-SLAM-eval && python3 gsicp_to_pse.py /src/$name /res/$name ${GSICP_CAM[$fr]} > /src/$name.convert.log 2>&1 && rm -rf /src/$name" ;;
    *) echo "$run: unknown system, skipped" >&2; continue ;;
  esac
  run_detached "/res/$name/DONE" \
    "mkdir -p /res/$name && cd /opt/Photo-SLAM-eval && python3 run.py /res/$name /data/$seq > /res/$name/eval.log 2>&1"
  mkdir -p "$run/official_eval"
  for f in eval.txt eval.log psnr.txt ssim.txt lpips.txt metrics_traj.txt DONE; do
    docker cp "$C:/res/$name/$f" "$run/official_eval/$f" 2>/dev/null || true
  done
  docker cp "$C:/src/$name.convert.log" "$run/official_eval/convert.log" 2>/dev/null || true
  docker exec "$C" rm -rf "/res/$name"
  echo "$run: $(tr '\n' ' ' < "$run/official_eval/eval.txt" 2>/dev/null)"
done
