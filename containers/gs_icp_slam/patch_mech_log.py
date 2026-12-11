"""GSICP_MECH_LOG=<dir>: log per-frame G-ICP residuals and per-keyframe mapper depth loss.

Default off; when unset the code path is unchanged. Writes <dir>/tracker.csv
(frame, t, overlap_ratio, mean_dist, median_dist, tracking_kf) and <dir>/mapper.csv
(frame, t, depth_l1, rgb_l1) for iterations that train on a freshly added keyframe.
"""
from pathlib import Path


def sub(path: Path, old: str, new: str) -> None:
    src = path.read_text()
    assert src.count(old) == 1, f"{path.name}: anchor not found: {old!r}"
    path.write_text(src.replace(old, new))


root = Path("/opt/GS_ICP_SLAM")
tracker, mapper = root / "mp_Tracker.py", root / "mp_Mapper.py"

sub(tracker,
    "                # Mapping keyframe\n"
    "                if (self.from_last_tracking_keyframe) % self.keyframe_freq == 0:\n",
    "                if os.environ.get('GSICP_MECH_LOG'):\n"
    "                    with open(os.environ['GSICP_MECH_LOG'] + '/tracker.csv', 'a') as _f:\n"
    "                        _f.write(f\"{self.iteration_images},{time.time():.3f},\"\n"
    "                                 f\"{len_corres/distances.shape[0]:.5f},{float(np.mean(distances)):.6g},\"\n"
    "                                 f\"{float(np.median(distances)):.6g},{int(if_tracking_keyframe)}\\n\")\n"
    "                # Mapping keyframe\n"
    "                if (self.from_last_tracking_keyframe) % self.keyframe_freq == 0:\n")

sub(mapper,
    "                    new_keyframe = True\n",
    "                    new_keyframe = True\n"
    "                    _mech_kf = True\n")
sub(mapper,
    "                    train_idx = random.choice(range(len(self.mapping_cams)))\n",
    "                    train_idx = random.choice(range(len(self.mapping_cams)))\n"
    "                    _mech_kf = False\n")
sub(mapper,
    "                loss_d = Ll1_d\n",
    "                loss_d = Ll1_d\n"
    "                if _mech_kf and os.environ.get('GSICP_MECH_LOG'):\n"
    "                    with open(os.environ['GSICP_MECH_LOG'] + '/mapper.csv', 'a') as _f:\n"
    "                        _f.write(f\"{int(viewpoint_cam.cam_idx[0])},{time.time():.3f},\"\n"
    "                                 f\"{Ll1_d.item():.6g},{Ll1.item():.6g}\\n\")\n")
print("patched", tracker, mapper)
