"""Lay out a GS-ICP-SLAM run dir the way Photo-SLAM-eval's run.py expects a Photo-SLAM one.

run.py loads `<it>_shutdown/ply/point_cloud/iteration_<it>/point_cloud.ply` with an SH-degree-3
model and renders it at every pose in `CameraTrajectory_TUM.txt` with intrinsics from
`ply/cameras.json`. GS-ICP saves an SH-degree-0 `scene.ply`; the 45 `f_rest_*` coefficients
are added as zeros, which renders exactly the same colours (higher SH bands contribute 0).
GS-ICP's modified rasterizer reads rot_0..3 as (x, y, z, w); standard 3DGS (and the eval) reads
(w, x, y, z), so the quaternion is reordered.
`render_time.txt` / `TrackingTime.txt` only feed run.py's timing lines (unused) and are dummies.

Usage (inside harness/photo_slam_eval:x86):
    python3 gsicp_to_pse.py SRC_RUN_DIR DST_DIR W H FX FY
"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np
from plyfile import PlyData, PlyElement

src, dst = Path(sys.argv[1]), Path(sys.argv[2])
w, h, fx, fy = int(sys.argv[3]), int(sys.argv[4]), float(sys.argv[5]), float(sys.argv[6])

ply_dir = dst / "0_shutdown" / "ply"
(ply_dir / "point_cloud" / "iteration_0").mkdir(parents=True, exist_ok=True)

v = PlyData.read(str(src / "scene.ply"))["vertex"].data
assert not any(n.startswith("f_rest_") for n in v.dtype.names), "expected SH degree 0"
dtype = v.dtype.descr + [(f"f_rest_{i}", "<f4") for i in range(45)]
out = np.zeros(v.shape, dtype=dtype)
for n in v.dtype.names:
    out[n] = v[n]
for dst_i, src_i in enumerate((3, 0, 1, 2)):
    out[f"rot_{dst_i}"] = v[f"rot_{src_i}"]
PlyData([PlyElement.describe(out, "vertex")]).write(
    str(ply_dir / "point_cloud" / "iteration_0" / "point_cloud.ply"))

(ply_dir / "cameras.json").write_text(json.dumps([dict(width=w, height=h, fx=fx, fy=fy)]))
(dst / "0_shutdown" / "render_time.txt").write_text("0 0\n0 0\n")
(dst / "TrackingTime.txt").write_text("0\n0\n0\n0\n")
shutil.copy(src / "traj_tum.txt", dst / "CameraTrajectory_TUM.txt")
print(f"{dst}: {len(out)} gaussians, {w}x{h} fx={fx} fy={fy}")
