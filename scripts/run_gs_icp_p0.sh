#!/usr/bin/env bash
# Phase-0 GS-ICP-SLAM: REPEATS clean TUM runs (SEQ, default fr1/desk) (30 FPS-limited mode), each
# gated on an idle GPU-1. Mapping runs in parallel with tracking, so contention
# changes map quality — every repeat waits for wait_gpu.sh first.
# Records both evo ATE-RMSE (harness) and the upstream-printed metrics: upstream's
# "ATE RMSE" is actually the mean aligned translation error, and its PSNR/SSIM/LPIPS
# are depth-masked renders at final poses (not the Photo-SLAM-eval protocol).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

export PYTHONUNBUFFERED=1
REPEATS="${REPEATS:-3}"
export SEQ="${SEQ:-rgbd_dataset_freiburg1_desk}"
OUT_BASE="${OUT_BASE:-runs/gs_icp_p0_${SEQ#rgbd_dataset_}}"
[[ "$SEQ" == rgbd_dataset_freiburg1_desk ]] && OUT_BASE="${OUT_BASE/freiburg1_desk/fr1_desk}"

for ((r = 0; r < REPEATS; r++)); do
  if [[ -f "$OUT_BASE/r${r}/p0_summary.json" ]]; then
    echo "$(date -Is) r${r} already done, skipping"; continue
  fi
  echo "$(date -Is) repeat r${r}: waiting for GPU-1"
  "$ROOT/scripts/wait_gpu.sh"
  gpu_state="$(nvidia-smi -i 1 --query-gpu=memory.free,utilization.gpu --format=csv,noheader,nounits)"
  echo "$(date -Is) starting GS-ICP-SLAM P0 r${r} (clean ${SEQ})"
  OUT="$OUT_BASE/r${r}" GPU_STATE="$gpu_state" .venv/bin/python - <<'PY'
import json
import os
import re
from pathlib import Path

from harness.adapters import systems
from harness.datasets.loaders import load_tum_rgbd
from harness.eval.metrics import eval_accuracy

stream = load_tum_rgbd(Path("datasets/tum") / os.environ["SEQ"])
out = Path(os.environ["OUT"])
out.mkdir(parents=True, exist_ok=True)
adapter = systems.GsIcpSlam()
omp = os.environ.get("OMP_THREADS")
if omp:
    adapter.env = {"OMP_NUM_THREADS": omp}
print("image", adapter.image, "commit", adapter.commit, "needs_gpu", adapter.needs_gpu)
result = adapter.run(stream, out, timeout_s=3600)
print(result)
free_mib, util = (v.strip() for v in os.environ["GPU_STATE"].split(","))
summary = {
    "outcome": result.outcome.value,
    "error": result.error_detail,
    "gpu1_at_start": {"free_mib": int(free_mib), "util_pct": int(util)},
    # G-ICP tracking is CPU/OpenMP-bound; host oversubscription slows tracking
    "host_load1_at_start": os.getloadavg()[0],
    "host_ncpu": os.cpu_count(),
    "omp_threads": int(adapter.env["OMP_NUM_THREADS"]) if "OMP_NUM_THREADS" in adapter.env else None,
}
log = out / "gs_icp_slam.log"
if log.is_file():
    text = log.read_text(errors="replace")
    for key, pat in {
        "upstream_system_fps": r"System FPS:\s*([\d.]+)",
        "upstream_ate_mean_cm": r"ATE RMSE:\s*([\d.]+)",
        "upstream_psnr": r"PSNR:\s*([\d.]+)",
        "upstream_ssim": r"SSIM:\s*([\d.]+)",
        "upstream_lpips": r"LPIPS:\s*([\d.]+)",
    }.items():
        m = re.findall(pat, text)
        summary[key] = float(m[-1]) if m else None
if result.trajectory_path and stream.gt_trajectory:
    acc = eval_accuracy(result.trajectory_path, stream.gt_trajectory)
    summary.update({
        "ate_rmse": acc.ate_rmse,
        "rpe_trans": acc.rpe_trans,
        "rpe_rot": acc.rpe_rot,
        "n_valid": acc.n_valid,
    })
    print(f"ATE-RMSE={acc.ate_rmse:.4f} m")
(out / "p0_summary.json").write_text(json.dumps(summary, indent=2))
print(json.dumps(summary))
PY
done
echo "$(date -Is) all ${REPEATS} repeats done"
