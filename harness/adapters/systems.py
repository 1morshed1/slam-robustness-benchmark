"""Concrete adapter stubs, one per system-under-test (plan §3).

Each is a thin registration + metadata now; run() shells out to the system's container
(built under containers/<name>/). Fill run() during Phase 0 bring-up. Keeping them here
as declared stubs lets the orchestrator build/validate the experiment matrix before any
system actually runs.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import time
from pathlib import Path

from ..datasets.feeder import FixedRateFeeder
from ..datasets.frame import FrameStream, Modality
from .base import AdapterResult, RunOutcome, SLAMAdapter, register


class _ContainerAdapter(SLAMAdapter):
    """Base for systems that execute inside their own Docker image.

    `_invoke()` mounts stream dir + out_dir, runs the pinned image, and maps
    exit codes into RunOutcome. Shared crash/timeout/lost-track handling.
    """

    image: str = ""
    #: relative path of the TUM trajectory written by the container entrypoint
    traj_name: str = "trajectory.txt"
    #: classical ORB does not need a GPU; GS/GFM images will set True
    needs_gpu: bool = False
    #: substring matched in `docker top` while the detached job runs
    poll_process: str = "rgbd_tum"
    #: docker --shm-size; torch.multiprocessing SUTs bus-error on the 64 MB default
    shm_size: str | None = None
    #: extra container env vars (e.g. OMP_NUM_THREADS)
    env: dict[str, str] = {}

    def _env_flags(self) -> list[str]:
        return [a for k, v in self.env.items() for a in ("-e", f"{k}={v}")]

    def _detached_launch_bash(self) -> str:
        """Bash that backgrounds the SUT inside the container and prints PID."""
        return (
            "mkdir -p /out && cd /out && "
            "nohup /opt/ORB_SLAM3/Examples/RGB-D/rgbd_tum "
            "/opt/ORB_SLAM3/Vocabulary/ORBvoc.txt "
            "/opt/ORB_SLAM3/Examples/RGB-D/TUM1.yaml "
            "/data /data/associations.txt "
            ">/out/run.log 2>&1 & echo $!"
        )

    def run(self, stream: FrameStream, out_dir: Path, *, timeout_s: float) -> AdapterResult:
        # Accept FixedRateFeeder or FrameStream — orchestrator may pass either.
        if isinstance(stream, FixedRateFeeder):
            root = stream.stream.root
            fps = stream.fps
            n_frames = len(stream.stream)
            on_marker = stream.on_marker
            inner = stream.stream
        else:
            root = stream.root
            fps = stream.fps
            n_frames = len(stream)
            on_marker = None
            inner = stream

        out_dir.mkdir(parents=True, exist_ok=True)
        return self._invoke(inner, root, out_dir, timeout_s=timeout_s,
                            fps=fps, n_frames=n_frames, on_marker=on_marker)

    def _invoke(
        self,
        stream: FrameStream,
        data_root: Path,
        out_dir: Path,
        *,
        timeout_s: float,
        fps: float,
        n_frames: int,
        on_marker,
    ) -> AdapterResult:
        meta_path = out_dir / "stream_meta.json"
        meta_path.write_text(json.dumps({
            "dataset": stream.dataset,
            "sequence": stream.sequence,
            "fps": fps,
            "n_frames": n_frames,
            "modalities": sorted(m.value for m in stream.modalities),
            "associations": stream.meta.get("associations"),
            "gt_trajectory": str(stream.gt_trajectory) if stream.gt_trajectory else None,
        }, indent=2))

        t0 = time.monotonic()
        if on_marker is not None:
            on_marker(0, t0)

        # Prefer bind-mount `docker run`. On hosts where OPA blocks `-v`, fall back to
        # create + docker cp + exec + docker cp (office shared box).
        result = self._invoke_with_mounts(data_root, out_dir, timeout_s)
        if result is None:
            result = self._invoke_with_cp(data_root, out_dir, timeout_s)

        if on_marker is not None:
            on_marker(max(n_frames - 1, 0), time.monotonic())
        return result

    def _invoke_with_mounts(
        self, data_root: Path, out_dir: Path, timeout_s: float,
    ) -> AdapterResult | None:
        cmd = ["docker", "run", "--rm"]
        if self.needs_gpu:
            cmd += ["--gpus", "device=1", "-e", "CUDA_VISIBLE_DEVICES=0"]
        if self.shm_size:
            cmd += ["--shm-size", self.shm_size]
        cmd += self._env_flags()
        cmd += [
            "-v", f"{data_root.resolve()}:/data:ro",
            "-v", f"{out_dir.resolve()}:/out",
            self.image,
            "--data", "/data",
            "--out", "/out",
        ]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s)
        except subprocess.TimeoutExpired:
            return AdapterResult(
                outcome=RunOutcome.TIMEOUT, trajectory_path=None,
                error_detail=f"timeout after {timeout_s}s",
            )
        except FileNotFoundError:
            return AdapterResult(
                outcome=RunOutcome.CRASH, trajectory_path=None,
                error_detail="docker not found on PATH",
            )
        stderr = proc.stderr or ""
        (out_dir / "docker_stdout.log").write_text(proc.stdout or "")
        (out_dir / "docker_stderr.log").write_text(stderr)
        if proc.returncode == 125 and "authorization denied" in stderr:
            return None  # signal fallback to cp/exec
        return self._finalize_traj(out_dir, proc.returncode, f"exit={proc.returncode}")

    def _invoke_with_cp(
        self, data_root: Path, out_dir: Path, timeout_s: float,
    ) -> AdapterResult:
        """OPA-safe path: no bind mounts; copy data in/out of a long-lived container."""
        name = f"harness_{self.name}_{int(time.time())}"
        create = [
            "docker", "run", "-d", "--name", name,
            "--entrypoint", "sleep", self.image, str(max(int(timeout_s) + 60, 120)),
        ]
        if self.needs_gpu:
            create[2:2] = ["--gpus", "device=1", "-e", "CUDA_VISIBLE_DEVICES=0"]
        if self.shm_size:
            create[2:2] = ["--shm-size", self.shm_size]
        create[2:2] = self._env_flags()
        try:
            c = subprocess.run(create, capture_output=True, text=True, timeout=60)
            if c.returncode != 0:
                return AdapterResult(
                    outcome=RunOutcome.CRASH, trajectory_path=None,
                    error_detail=f"docker create failed: {c.stderr}",
                )
            subprocess.run(
                ["docker", "exec", name, "mkdir", "-p", "/data", "/out"],
                check=False, capture_output=True, timeout=30,
            )
            cp_in = subprocess.run(
                ["docker", "cp", f"{data_root.resolve()}/.", f"{name}:/data/"],
                capture_output=True, text=True, timeout=600,
            )
            if cp_in.returncode != 0:
                return AdapterResult(
                    outcome=RunOutcome.CRASH, trajectory_path=None,
                    error_detail=f"docker cp in failed: {cp_in.stderr}",
                )
            # Detached in-container run: capturing docker-exec stdout on this host can
            # SIGPIPE/kill the SUT mid-sequence. Launch inside the container, then poll.
            launch = self._detached_launch_bash()
            launch_proc = subprocess.run(
                ["docker", "exec", name, "bash", "-lc", launch],
                capture_output=True, text=True, timeout=60,
            )
            if launch_proc.returncode != 0:
                return AdapterResult(
                    outcome=RunOutcome.CRASH, trajectory_path=None,
                    error_detail=f"launch failed: {launch_proc.stderr}",
                )
            needle = self.poll_process
            # Poll until process exits or timeout.
            # The entrypoint may not have exec'd the SUT yet on the first poll: only treat
            # "absent" as finished once it was seen, or after a startup grace period.
            deadline = time.monotonic() + timeout_s
            startup_deadline = time.monotonic() + 120.0
            seen = False
            finished = False
            while time.monotonic() < deadline:
                top = subprocess.run(
                    ["docker", "top", name],
                    capture_output=True, text=True, timeout=30,
                )
                if needle in (top.stdout or ""):
                    seen = True
                elif seen or time.monotonic() > startup_deadline:
                    finished = True
                    break
                time.sleep(2.0)
            if not finished:
                subprocess.run(
                    ["docker", "cp", f"{name}:/out/.", f"{out_dir.resolve()}/"],
                    capture_output=True, text=True, timeout=120,
                )
                subprocess.run(
                    ["docker", "exec", name, "bash", "-lc",
                     f"pkill -9 -f {needle!s} || true"],
                    capture_output=True, timeout=30,
                )
                return AdapterResult(
                    outcome=RunOutcome.TIMEOUT, trajectory_path=None,
                    error_detail=f"timeout after {timeout_s}s",
                )
            # Copy logs + trajectory out
            subprocess.run(
                ["docker", "cp", f"{name}:/out/.", f"{out_dir.resolve()}/"],
                capture_output=True, text=True, timeout=120,
            )
            run_log = out_dir / "run.log"
            if run_log.is_file():
                (out_dir / "docker_stdout.log").write_text(run_log.read_text())
            # Prefer SUT-specific traj name, then ORB/Photo canonical aliases.
            traj = out_dir / self.traj_name
            for alt in ("CameraTrajectory.txt", "CameraTrajectory_TUM.txt"):
                if not traj.is_file() or traj.stat().st_size == 0:
                    cand = out_dir / alt
                    if cand.is_file() and cand.stat().st_size > 0:
                        traj = cand
                        break
            if not traj.is_file() or traj.stat().st_size == 0:
                return AdapterResult(
                    outcome=RunOutcome.LOST_TRACK,
                    trajectory_path=None,
                    error_detail=f"no trajectory written ({needle})",
                )
            return self._finalize_traj(out_dir, 0, f"detached {needle}")
        finally:
            subprocess.run(
                ["docker", "rm", "-f", name],
                capture_output=True, timeout=60,
            )

    def _finalize_traj(
        self, out_dir: Path, returncode: int, detail: str,
    ) -> AdapterResult:
        traj = out_dir / self.traj_name
        if not traj.is_file():
            # common ORB-SLAM3 name
            alt = out_dir / "CameraTrajectory.txt"
            if alt.is_file():
                traj = alt
        if returncode != 0:
            outcome = RunOutcome.OOM if returncode == 137 else RunOutcome.CRASH
            return AdapterResult(
                outcome=outcome,
                trajectory_path=traj if traj.is_file() else None,
                error_detail=detail,
            )
        if not traj.is_file() or traj.stat().st_size == 0:
            return AdapterResult(
                outcome=RunOutcome.LOST_TRACK, trajectory_path=None,
                error_detail="no trajectory written",
            )
        canon = out_dir / "CameraTrajectory.txt"
        if traj.resolve() != canon.resolve():
            shutil.copy2(traj, canon)
        return AdapterResult(outcome=RunOutcome.OK, trajectory_path=canon)


# --- Classical --------------------------------------------------------------
@register
class OrbSlam3(_ContainerAdapter):
    name = "orb_slam3"
    family = "classical"
    required_modality = Modality.RGBD
    supported_modalities = frozenset({
        Modality.MONO, Modality.STEREO, Modality.RGBD, Modality.VI,
    })
    renders = False
    image = "harness/orb_slam3:x86"
    traj_name = "CameraTrajectory.txt"
    needs_gpu = False

    def __init__(self) -> None:
        self._settings = "/opt/ORB_SLAM3/Examples/RGB-D/TUM1.yaml"
        lock = Path(__file__).resolve().parents[2] / "containers" / "orb_slam3" / "commit.lock"
        if lock.is_file():
            for line in lock.read_text().splitlines():
                if line.startswith("commit:"):
                    self.commit = line.split(":", 1)[1].strip()
                    break

    def _invoke(self, stream: FrameStream, data_root: Path, out_dir: Path, **kw) -> AdapterResult:
        # TUM calibration differs per camera (fr1/fr2/fr3); ORB ships TUM{1,2,3}.yaml.
        m = re.search(r"freiburg([123])_", stream.sequence)
        if stream.dataset != "tum" or not m:
            return AdapterResult(
                outcome=RunOutcome.CRASH, trajectory_path=None,
                error_detail=f"no ORB-SLAM3 RGB-D settings for {stream.dataset}/{stream.sequence}",
            )
        self._settings = f"/opt/ORB_SLAM3/Examples/RGB-D/TUM{m.group(1)}.yaml"
        return super()._invoke(stream, data_root, out_dir, **kw)

    def _detached_launch_bash(self) -> str:
        return (
            "mkdir -p /out && cd /out && "
            "nohup /opt/ORB_SLAM3/Examples/RGB-D/rgbd_tum "
            "/opt/ORB_SLAM3/Vocabulary/ORBvoc.txt "
            f"{self._settings} "
            "/data /data/associations.txt "
            ">/out/run.log 2>&1 & echo $!"
        )


@register
class OrbSlam3Mono(OrbSlam3):
    """Monocular control for MASt3R-SLAM: same tracker on RGB only, Sim3-aligned. The `-mono`
    tag adds a per-frame trajectory writer (containers/orb_slam3/patch_mono.py)."""
    name = "orb_slam3_mono"
    required_modality = Modality.MONO
    supported_modalities = frozenset({Modality.MONO, Modality.RGBD})
    align_scale = True
    frame_list = "rgb.txt"
    image = "harness/orb_slam3:x86-mono"
    poll_process = "mono_tum"

    def _invoke_with_mounts(self, data_root: Path, out_dir: Path, timeout_s: float):
        return None  # the image entrypoint is RGB-D; always launch mono_tum via exec

    def _detached_launch_bash(self) -> str:
        return (
            "mkdir -p /out && cd /out && "
            "nohup /opt/ORB_SLAM3/Examples/Monocular/mono_tum "
            "/opt/ORB_SLAM3/Vocabulary/ORBvoc.txt "
            f"{self._settings.replace('/RGB-D/', '/Monocular/')} /data "
            ">/out/run.log 2>&1 & echo $!"
        )


@register
class OpenVins(_ContainerAdapter):
    name = "openvins"
    family = "classical"
    required_modality = Modality.VI
    renders = False
    image = "harness/openvins:x86"


# --- GS-SLAM ----------------------------------------------------------------
@register
class PhotoSlam(_ContainerAdapter):
    name = "photo_slam"
    family = "gs"
    required_modality = Modality.RGBD  # also mono/stereo
    supported_modalities = frozenset({Modality.RGBD, Modality.MONO, Modality.STEREO})
    renders = True
    image = "harness/photo_slam:x86"
    traj_name = "CameraTrajectory_TUM.txt"
    needs_gpu = True
    poll_process = "tum_rgbd"
    #: sequences with a bundled ORB config + association list under cfg/ORB_SLAM3/RGB-D/TUM/
    tum_sequences = frozenset({
        "rgbd_dataset_freiburg1_desk",
        "rgbd_dataset_freiburg2_xyz",
        "rgbd_dataset_freiburg3_long_office_household",
    })

    def __init__(self) -> None:
        self._sequence = "rgbd_dataset_freiburg1_desk"
        lock = Path(__file__).resolve().parents[2] / "containers" / "photo_slam" / "commit.lock"
        if lock.is_file():
            for line in lock.read_text().splitlines():
                if line.startswith("commit:"):
                    self.commit = line.split(":", 1)[1].strip()
                    break

    def _invoke(self, stream: FrameStream, data_root: Path, out_dir: Path, **kw) -> AdapterResult:
        if stream.sequence not in self.tum_sequences:
            return AdapterResult(
                outcome=RunOutcome.CRASH, trajectory_path=None,
                error_detail=f"no Photo-SLAM camera config for sequence {stream.sequence!r}",
            )
        self._sequence = stream.sequence
        return super()._invoke(stream, data_root, out_dir, **kw)

    def _detached_launch_bash(self) -> str:
        # Prefer entrypoint (handles bundled associations + no_viewer).
        return (
            "mkdir -p /out && "
            f"nohup /opt/entrypoint.sh --data /data --out /out --seq {self._sequence} "
            ">/out/run.log 2>&1 & echo $!"
        )


@register
class GsIcpSlam(_ContainerAdapter):
    name = "gs_icp_slam"
    family = "gs"
    required_modality = Modality.RGBD
    renders = True
    image = "harness/gs_icp_slam:x86"
    traj_name = "traj_tum.txt"
    needs_gpu = True
    poll_process = "gs_icp_slam"
    shm_size = "8g"
    #: fast_gicp defaults to all host threads; on the 48-thread rig that oversubscribes
    #: against the mapper and tracking collapses to ~5 FPS. 16 = paper rig (7800X3D 8C/16T).
    env = {"OMP_NUM_THREADS": "16"}
    #: sequences with a camera config under GS_ICP_SLAM/configs/TUM/
    tum_sequences = frozenset({
        "rgbd_dataset_freiburg1_desk",
        "rgbd_dataset_freiburg2_xyz",
        "rgbd_dataset_freiburg3_long_office_household",
    })

    def __init__(self) -> None:
        self._sequence = "rgbd_dataset_freiburg1_desk"
        lock = Path(__file__).resolve().parents[2] / "containers" / "gs_icp_slam" / "commit.lock"
        if lock.is_file():
            for line in lock.read_text().splitlines():
                if line.startswith("commit:"):
                    self.commit = line.split(":", 1)[1].strip()
                    break

    def _invoke(self, stream: FrameStream, data_root: Path, out_dir: Path, **kw) -> AdapterResult:
        if stream.sequence not in self.tum_sequences:
            return AdapterResult(
                outcome=RunOutcome.CRASH, trajectory_path=None,
                error_detail=f"no GS-ICP camera config for sequence {stream.sequence!r}",
            )
        self._sequence = stream.sequence
        return super()._invoke(stream, data_root, out_dir, **kw)

    def _detached_launch_bash(self) -> str:
        return (
            "mkdir -p /out && "
            f"nohup /opt/entrypoint.sh --data /data --out /out --seq {self._sequence} "
            ">/out/run.log 2>&1 & echo $!"
        )


@register
class GsIcpSlamRgbOff(GsIcpSlam):
    """Ablation: mapper trains on depth loss only, so RGB never shapes the G-ICP target."""

    name = "gs_icp_slam_rgboff"
    image = "harness/gs_icp_slam:x86-rgboff"
    env = {**GsIcpSlam.env, "GSICP_RGB_LOSS_WEIGHT": "0"}


@register
class GsIcpSlamMechLog(GsIcpSlam):
    """Default GS-ICP plus per-frame G-ICP residual / per-keyframe depth-loss logs in /out."""

    name = "gs_icp_slam_mechlog"
    image = "harness/gs_icp_slam:x86-mechlog"
    env = {**GsIcpSlam.env, "GSICP_MECH_LOG": "/out"}


@register
class MonoGS(_ContainerAdapter):
    name = "monogs"
    family = "gs"
    required_modality = Modality.RGBD
    supported_modalities = frozenset({Modality.RGBD, Modality.MONO})
    renders = True
    image = "harness/monogs:x86"
    traj_name = "traj_tum.txt"
    needs_gpu = True
    #: the entrypoint outlives slam.py (shutdown watchdog + copying outputs)
    poll_process = "entrypoint.sh"
    shm_size = "8g"
    #: sequences with an upstream config under MonoGS/configs/rgbd/tum/
    tum_sequences = frozenset({
        "rgbd_dataset_freiburg1_desk",
        "rgbd_dataset_freiburg2_xyz",
        "rgbd_dataset_freiburg3_long_office_household",
    })

    def __init__(self) -> None:
        self._sequence = "rgbd_dataset_freiburg1_desk"
        lock = Path(__file__).resolve().parents[2] / "containers" / "monogs" / "commit.lock"
        if lock.is_file():
            for line in lock.read_text().splitlines():
                if line.startswith("commit:"):
                    self.commit = line.split(":", 1)[1].strip()
                    break

    def _invoke(self, stream: FrameStream, data_root: Path, out_dir: Path, **kw) -> AdapterResult:
        if stream.sequence not in self.tum_sequences:
            return AdapterResult(
                outcome=RunOutcome.CRASH, trajectory_path=None,
                error_detail=f"no MonoGS config for sequence {stream.sequence!r}",
            )
        self._sequence = stream.sequence
        return super()._invoke(stream, data_root, out_dir, **kw)

    def _detached_launch_bash(self) -> str:
        return (
            "mkdir -p /out && "
            f"nohup /opt/entrypoint.sh --data /data --out /out --seq {self._sequence} "
            ">/out/run.log 2>&1 & echo $!"
        )


@register
class SplaTAM(_ContainerAdapter):
    """Known-slow — included as quality/energy ceiling (plan §3.3)."""
    name = "splatam"
    family = "gs"
    required_modality = Modality.RGBD
    renders = True
    image = "harness/splatam:x86"


# --- GFM-SLAM ---------------------------------------------------------------
@register
class Mast3rSlam(SLAMAdapter):
    """Host-side: runs containers/mast3r_slam/run_mast3r.py with the `gfm-slam` project's conda
    env and MASt3R-SLAM checkout (sm_120 build already done there; both used read-only).
    Monocular RGB with the paper's eval config (calibrated, every 2nd frame); depth is ignored."""
    name = "mast3r_slam"
    family = "gfm"
    required_modality = Modality.MONO
    supported_modalities = frozenset({Modality.MONO, Modality.RGBD})
    renders = True
    align_scale = True
    frame_list = "rgb.txt"
    frame_stride = 2  # eval_calib.yaml subsample
    ext = Path("/workspace/projects/gfm-slam/ext/MASt3R-SLAM")
    python = Path("/workspace/miniconda3/envs/edgeslam/bin/python")
    env = {"OMP_NUM_THREADS": "12"}
    oom_attempts = 20
    oom_wait_s = 120
    tum_sequences = frozenset({
        "rgbd_dataset_freiburg1_desk",
        "rgbd_dataset_freiburg2_xyz",
        "rgbd_dataset_freiburg3_long_office_household",
    })

    def __init__(self) -> None:
        lock = Path(__file__).resolve().parents[2] / "containers" / "mast3r_slam" / "commit.lock"
        if lock.is_file():
            for line in lock.read_text().splitlines():
                if line.startswith("commit:"):
                    self.commit = line.split(":", 1)[1].strip()
                    break

    def run(self, stream, out_dir: Path, *, timeout_s: float) -> AdapterResult:
        import os
        import signal

        on_marker = stream.on_marker if isinstance(stream, FixedRateFeeder) else None
        inner = stream.stream if isinstance(stream, FixedRateFeeder) else stream
        if inner.sequence not in self.tum_sequences:
            return AdapterResult(outcome=RunOutcome.CRASH, trajectory_path=None,
                                 error_detail=f"no MASt3R-SLAM calibration for {inner.sequence!r}")
        out_dir = out_dir.resolve()  # the runner's cwd is the MASt3R-SLAM checkout
        out_dir.mkdir(parents=True, exist_ok=True)
        # MASt3R-SLAM picks its loader from a "tum" path component and the camera from "freiburgN"
        link = out_dir / "data" / "tum" / inner.sequence
        link.parent.mkdir(parents=True, exist_ok=True)
        if not link.exists():
            link.symlink_to(Path(inner.root).resolve())
        runner = Path(__file__).resolve().parents[2] / "containers" / "mast3r_slam" / "run_mast3r.py"
        env = {**os.environ, **self.env, "CUDA_VISIBLE_DEVICES": "1", "PYTHONUNBUFFERED": "1",
               "LD_LIBRARY_PATH": str(self.python.parents[1] / "lib/python3.10/site-packages/torch/lib")}
        traj = out_dir / "traj_tum.txt"
        # GPU-1 is shared: a CUDA OOM before any trajectory is the co-tenants' failure, not
        # MASt3R-SLAM's, so wait and retry (deterministic system, so a retry is the same run).
        for attempt in range(1, self.oom_attempts + 1):
            if on_marker is not None:
                on_marker(0, time.monotonic())
            with open(out_dir / "run.log", "w") as log:
                proc = subprocess.Popen(
                    [str(self.python), str(runner), "--dataset", str(link), "--out", str(out_dir)],
                    cwd=self.ext, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                # an OOM in a worker process leaves the main process hanging, so watch the log
                deadline, oom = time.monotonic() + timeout_s, False
                while (rc := proc.poll()) is None:
                    oom = not traj.is_file() and \
                        "out of memory" in (out_dir / "run.log").read_text(errors="replace")
                    if oom or time.monotonic() > deadline:
                        os.killpg(proc.pid, signal.SIGKILL)
                        rc = proc.wait()
                        break
                    time.sleep(5)
                if not oom and rc == -signal.SIGKILL and time.monotonic() > deadline:
                    return AdapterResult(outcome=RunOutcome.TIMEOUT, trajectory_path=None,
                                         error_detail=f"timeout after {timeout_s}s")
            oom = oom or "out of memory" in (out_dir / "run.log").read_text(errors="replace")
            if traj.is_file() or not oom or attempt == self.oom_attempts:
                break
            shutil.copy2(out_dir / "run.log", out_dir / f"run_oom{attempt}.log")
            time.sleep(self.oom_wait_s)
        if on_marker is not None:
            on_marker(max(len(inner) - 1, 0), time.monotonic())
        if not traj.is_file() or traj.stat().st_size == 0:
            outcome = RunOutcome.CRASH if rc != 0 else RunOutcome.LOST_TRACK
            return AdapterResult(outcome=outcome, trajectory_path=None,
                                 error_detail=f"no trajectory (exit={rc}, attempts={attempt})")
        # a nonzero exit after the trajectory is written is a teardown crash, not a SLAM failure
        canon = out_dir / "CameraTrajectory.txt"
        shutil.copy2(traj, canon)
        return AdapterResult(outcome=RunOutcome.OK, trajectory_path=canon,
                             error_detail=None if rc == 0 else f"exit={rc} after trajectory")


@register
class VggtSlam(_ContainerAdapter):
    """Stretch target (plan §3)."""
    name = "vggt_slam"
    family = "gfm"
    required_modality = Modality.MONO
    renders = True
    image = "harness/vggt_slam:x86"
