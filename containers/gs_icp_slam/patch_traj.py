"""Make GS-ICP-SLAM write a TUM-format trajectory (it only prints ATE upstream)."""
from pathlib import Path

p = Path("/opt/GS_ICP_SLAM/mp_Tracker.py")
src = p.read_text()
anchor = "        self.final_pose[:,:,:] = torch.tensor(self.poses).float()\n"
assert src.count(anchor) == 1, "tracker anchor not found"
patch = anchor + (
    "        from scipy.spatial.transform import Rotation as _R\n"
    "        with open(os.path.join(self.output_path, 'traj_tum.txt'), 'w') as _f:\n"
    "            for _path, _T in zip(self.trajmanager.color_paths, self.poses):\n"
    "                _ts = os.path.basename(_path)[:-4]\n"
    "                _q = _R.from_matrix(np.asarray(_T)[:3, :3]).as_quat()\n"
    "                _t = np.asarray(_T)[:3, 3]\n"
    "                _f.write(f\"{_ts} {_t[0]:.6f} {_t[1]:.6f} {_t[2]:.6f} \"\n"
    "                         f\"{_q[0]:.6f} {_q[1]:.6f} {_q[2]:.6f} {_q[3]:.6f}\\n\")\n"
)
p.write_text(src.replace(anchor, patch))
print("patched", p)
