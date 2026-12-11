"""Run MASt3R-SLAM on one TUM sequence and write a per-frame TUM trajectory.

Runs host-side with the `gfm-slam` project's conda env (edgeslam) and MASt3R-SLAM checkout,
which are used read-only. This mirrors upstream main.py with the paper's eval config
(config/eval_calib.yaml: calibrated, single-threaded, every 2nd frame). Upstream saves keyframe
poses only. Here each tracked frame's pose relative to its reference keyframe is recorded and
composed with that keyframe's final optimised pose. Frames that fall into relocalisation are
not written (they count as lost).

Usage (cwd must be the MASt3R-SLAM checkout, which loads checkpoints by relative path):
    python run_mast3r.py --dataset <dir>/tum/<rgbd_dataset_freiburgN_...> --out <dir>
"""
import argparse
import os
import pathlib
import sys
import time

sys.path.insert(0, os.getcwd())

import lietorch
import torch
import torch.multiprocessing as mp

from mast3r_slam.config import config, load_config
from mast3r_slam.dataloader import load_dataset
from mast3r_slam.frame import Mode, SharedKeyframes, SharedStates, create_frame
from mast3r_slam.lietorch_utils import as_SE3
from mast3r_slam.mast3r_utils import load_mast3r, mast3r_inference_mono
from mast3r_slam.tracker import FrameTracker

import main as upstream


def run(dataset_path: str, out: pathlib.Path, cfg_path: str) -> None:
    device = "cuda:0"
    load_config(cfg_path)
    manager = mp.Manager()
    dataset = load_dataset(dataset_path)
    dataset.subsample(config["dataset"]["subsample"])
    h, w = dataset.get_img_shape()[0]
    keyframes = SharedKeyframes(manager, h, w)
    states = SharedStates(manager, h, w)
    model = load_mast3r(device=device)
    model.share_memory()
    K = None
    if config["use_calib"]:
        K = torch.from_numpy(dataset.camera_intrinsics.K_frame).to(device, dtype=torch.float32)
        keyframes.set_intrinsics(K)
    tracker = FrameTracker(model, keyframes, device)
    backend = mp.Process(target=upstream.run_backend, args=(config, model, states, keyframes, K))
    backend.start()

    # frame index -> (keyframe index, Sim3 pose of the frame in that keyframe's frame)
    rel: dict[int, tuple[int, lietorch.Sim3]] = {}
    t0 = time.time()
    for i in range(len(dataset)):
        mode = states.get_mode()
        _, img = dataset[i]
        T_WC = lietorch.Sim3.Identity(1, device=device) if i == 0 else states.get_frame().T_WC
        frame = create_frame(i, img, T_WC, img_size=dataset.img_size, device=device)
        add_new_kf = False
        if mode == Mode.INIT:
            X, C = mast3r_inference_mono(model, frame)
            frame.update_pointmap(X, C)
            keyframes.append(frame)
            states.queue_global_optimization(len(keyframes) - 1)
            states.set_mode(Mode.TRACKING)
            states.set_frame(frame)
            rel[i] = (0, lietorch.Sim3.Identity(1, device=device))
            continue
        if mode == Mode.TRACKING:
            add_new_kf, _, try_reloc = tracker.track(frame)
            if try_reloc:
                states.set_mode(Mode.RELOC)
            else:
                k = len(keyframes) - 1
                rel[i] = (k, keyframes[k].T_WC.inv() * frame.T_WC)
            states.set_frame(frame)
        elif mode == Mode.RELOC:
            X, C = mast3r_inference_mono(model, frame)
            frame.update_pointmap(X, C)
            states.set_frame(frame)
            states.queue_reloc()
            while config["single_thread"]:
                with states.lock:
                    if states.reloc_sem.value == 0:
                        break
                time.sleep(0.01)
        if add_new_kf:
            keyframes.append(frame)
            k = len(keyframes) - 1
            rel[i] = (k, lietorch.Sim3.Identity(1, device=device))
            states.queue_global_optimization(k)
            while config["single_thread"]:
                with states.lock:
                    if len(states.global_optimizer_tasks) == 0:
                        break
                time.sleep(0.01)
    states.set_mode(Mode.TERMINATED)
    backend.join()
    wall = time.time() - t0

    out.mkdir(parents=True, exist_ok=True)
    with open(out / "traj_tum.txt", "w") as f:
        for i in sorted(rel):
            k, T_kf = rel[i]
            T = as_SE3(keyframes[k].T_WC * T_kf)
            x, y, z, qx, qy, qz, qw = T.data.numpy().reshape(-1)
            f.write(f"{dataset.timestamps[i]} {x} {y} {z} {qx} {qy} {qz} {qw}\n")
    # upstream's keyframe-only trajectory (what the paper's ATE is computed on)
    with open(out / "keyframes_tum.txt", "w") as f:
        for k in range(len(keyframes)):
            kf = keyframes[k]
            x, y, z, qx, qy, qz, qw = as_SE3(kf.T_WC).data.numpy().reshape(-1)
            f.write(f"{dataset.timestamps[kf.frame_id]} {x} {y} {z} {qx} {qy} {qz} {qw}\n")
    print(f"frames {len(dataset)} tracked {len(rel)} keyframes {len(keyframes)} "
          f"wall {wall:.1f} s fps {len(dataset) / wall:.2f}")


if __name__ == "__main__":
    mp.set_start_method("spawn")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_grad_enabled(False)
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--config", default="config/eval_calib.yaml")
    a = ap.parse_args()
    run(a.dataset, a.out, a.config)
