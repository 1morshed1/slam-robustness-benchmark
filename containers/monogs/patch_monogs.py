"""Make MonoGS write a per-frame TUM trajectory and the final map (upstream saves keyframes only)."""
from pathlib import Path

ROOT = Path("/opt/MonoGS")


def sub(path: Path, old: str, new: str) -> None:
    src = path.read_text()
    assert src.count(old) == 1, f"anchor not found in {path}: {old!r}"
    path.write_text(src.replace(old, new))
    print("patched", path)


ds = ROOT / "utils/dataset.py"
sub(ds,
    "        self.color_paths, self.poses, self.depth_paths, self.frames = [], [], [], []\n",
    "        self.color_paths, self.poses, self.depth_paths, self.frames = [], [], [], []\n"
    "        self.timestamps = []\n")
sub(ds,
    "            self.color_paths += [os.path.join(datapath, image_data[i, 1])]\n",
    "            self.color_paths += [os.path.join(datapath, image_data[i, 1])]\n"
    "            self.timestamps += [image_data[i, 0]]\n")
sub(ds,
    "        parser = TUMParser(dataset_path)\n"
    "        self.num_imgs = parser.n_img\n",
    "        parser = TUMParser(dataset_path)\n"
    "        self.timestamps = parser.timestamps\n"
    "        self.num_imgs = parser.n_img\n")

# evo 1.11's traj_colormap breaks on matplotlib 3.9 and the crash hangs the run; skip the
# plot, keep the printed ATE and stats json.
sub(ROOT / "utils/eval_utils.py",
    "    plot_mode = evo.tools.plot.PlotMode.xy\n",
    "    return ape_stat\n    plot_mode = evo.tools.plot.PlotMode.xy\n")

sub(ROOT / "slam.py",
    "        self.frontend.run()\n        backend_queue.put([\"pause\"])\n",
    "        self.frontend.run()\n        backend_queue.put([\"pause\"])\n"
    "        if self.save_dir is not None:\n"
    "            import numpy as np\n"
    "            import trimesh\n"
    "            with open(os.path.join(self.save_dir, 'traj_tum.txt'), 'w') as _f:\n"
    "                for _i in sorted(self.frontend.cameras):\n"
    "                    _cam = self.frontend.cameras[_i]\n"
    "                    _w2c = np.eye(4)\n"
    "                    _w2c[:3, :3] = _cam.R.cpu().numpy()\n"
    "                    _w2c[:3, 3] = _cam.T.cpu().numpy()\n"
    "                    _c2w = np.linalg.inv(_w2c)\n"
    "                    _qw, _qx, _qy, _qz = trimesh.transformations.quaternion_from_matrix(_c2w)\n"
    "                    _t = _c2w[:3, 3]\n"
    "                    _f.write(f'{self.dataset.timestamps[_i]} {_t[0]:.6f} {_t[1]:.6f} {_t[2]:.6f} '\n"
    "                             f'{_qx:.6f} {_qy:.6f} {_qz:.6f} {_qw:.6f}\\n')\n"
    "            save_gaussians(self.frontend.gaussians, self.save_dir, 'final', final=True)\n")
