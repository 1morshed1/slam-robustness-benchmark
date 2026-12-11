"""Smoke tests: the decision-independent scaffold imports and its pure logic works.

These pass on the office rig today with only numpy installed (cv2/PIL optional). They
guard the contracts a filler builds against: matrix expansion, energy integration,
corruption registry + seeding, adapter registry.
"""

from __future__ import annotations

import numpy as np
import pytest


def test_registries_populated():
    from harness.adapters.base import REGISTRY
    from harness.adapters import systems  # noqa: F401  (import registers)
    from harness.corruptions import CORRUPTIONS

    assert {"orb_slam3", "photo_slam", "mast3r_slam"} <= set(REGISTRY)
    assert {"gaussian-noise", "jpeg-compression", "defocus-blur", "motion-blur"} <= set(CORRUPTIONS)


def test_cpu_threads_pinned_per_system():
    from pathlib import Path

    from harness.adapters import systems
    from harness.orchestrator.run import _apply_container_env, _load_config

    cfg = _load_config(Path(__file__).resolve().parents[1] / "harness/orchestrator/configs/smoke.yaml")
    assert cfg.cpu_threads == {"gs_icp_slam": 16}
    gs, orb = systems.GsIcpSlam(), systems.OrbSlam3()
    _apply_container_env(gs, cfg, "gs_icp_slam")
    _apply_container_env(orb, cfg, "orb_slam3")
    assert gs.env == {"OMP_NUM_THREADS": "16"}
    assert orb.env == {}
    assert systems.GsIcpSlam.env == {"OMP_NUM_THREADS": "16"}  # class default not mutated

    p2 = _load_config(Path(__file__).resolve().parents[1] / "harness/orchestrator/configs/p2_clean.yaml")
    gs = systems.GsIcpSlam()
    _apply_container_env(gs, p2, "gs_icp_slam")
    assert gs.env == {"OMP_NUM_THREADS": "16", "GSICP_SKIP_EVAL": "1"}


def test_matrix_expansion_and_pruning():
    from harness.orchestrator.matrix import ExperimentConfig, expand_matrix

    cfg = ExperimentConfig(
        systems=["orb_slam3", "photo_slam"],
        sequences=[("tum", "fr1_desk", "rgbd")],
        corruptions=["gaussian-noise"],
        severities=[1, 3, 5],
        fine_severities=[1, 2, 3, 4, 5],
        fine_subset_systems=["photo_slam"],
        repeats=2,
    )
    cells = expand_matrix(cfg)
    # clean control: 2 systems * 1 seq * 2 repeats = 4
    clean = [c for c in cells if c.severity == 0]
    assert len(clean) == 4
    # orb_slam3 (coarse 3 sev) vs photo_slam (fine 5 sev), * 2 repeats
    orb = [c for c in cells if c.system == "orb_slam3" and c.severity > 0]
    photo = [c for c in cells if c.system == "photo_slam" and c.severity > 0]
    assert len(orb) == 3 * 2
    assert len(photo) == 5 * 2
    # no duplicates
    assert len(cells) == len(set(cells))


def test_energy_integration_constant_power():
    from harness.power.base import PowerLog, PowerSample
    from harness.eval.energy import integrate_energy

    # 10 W constant for 2 s, markers at t=0,1,2 → 10 J per 1 s frame window.
    log = PowerLog(source="test", rails=("gpu",))
    for i in range(21):
        t = i * 0.1
        log.samples.append(PowerSample(t, {"gpu": 10.0}))
    log.markers = [(0, 0.0), (1, 1.0), (2, 2.0)]
    m = integrate_energy(log)
    assert abs(m.joules_total - 20.0) < 1e-6
    assert abs(m.joules_per_frame - 10.0) < 1e-6

    # Sparse markers (container adapters mark only first/last frame): 20 J over 100 frames.
    log.markers = [(0, 0.0), (100, 2.0)]
    log.idle_baseline_w = 4.0
    m = integrate_energy(log)
    assert abs(m.joules_per_frame - 0.2) < 1e-6
    assert m.n_frames == 100
    assert abs(m.dynamic_joules - (20.0 - 4.0 * 2.0)) < 1e-6
    assert abs(m.avg_power_w - 10.0) < 1e-6


def test_corruption_determinism_and_severity():
    from harness.corruptions import CORRUPTIONS

    img = (np.arange(4 * 4 * 3) % 256).reshape(4, 4, 3).astype(np.uint8)
    noise = CORRUPTIONS["gaussian-noise"]
    a = noise.apply(img, 3, np.random.default_rng(42))
    b = noise.apply(img, 3, np.random.default_rng(42))
    assert np.array_equal(a, b)                       # deterministic given seed
    assert a.dtype == np.uint8 and a.shape == img.shape
    # higher severity → larger perturbation on average
    lo = noise.apply(img, 1, np.random.default_rng(0)).astype(int)
    hi = noise.apply(img, 5, np.random.default_rng(0)).astype(int)
    assert np.abs(hi - img).mean() > np.abs(lo - img).mean()


def test_depth_corruptions_keep_invalid_and_scale():
    from harness.corruptions import CORRUPTIONS

    rng0 = np.random.default_rng(1)
    depth = rng0.integers(2500, 20000, size=(48, 64)).astype(np.uint16)  # 0.5–4 m
    depth[:8] = 0                                                        # invalid rows
    for name in ("depth-noise", "depth-noise-corr", "depth-holes", "depth-quantization"):
        c = CORRUPTIONS[name]
        assert c.modality == "depth"
        a = c.apply(depth, 3, np.random.default_rng(7))
        assert np.array_equal(a, c.apply(depth, 3, np.random.default_rng(7)))
        assert a.dtype == np.uint16 and a.shape == depth.shape
        assert not a[:8].any()                                           # invalid stays invalid
        lo = c.apply(depth, 1, np.random.default_rng(0)).astype(int)
        hi = c.apply(depth, 5, np.random.default_rng(0)).astype(int)
        assert np.abs(hi - depth).mean() > np.abs(lo - depth).mean()
    q = CORRUPTIONS["depth-quantization"].apply(depth, 5, np.random.default_rng(0))
    assert (q[8:] > 0).all() and not (q[8:] % 400).any()                 # 80 mm = 400 units
    # correlated noise: same per-pixel magnitude as iid, but neighbours move together
    flat = np.full((64, 64), 10000, dtype=np.uint16)                      # 2 m plane
    iid = CORRUPTIONS["depth-noise"].apply(flat, 5, np.random.default_rng(0)).astype(float)
    cor = CORRUPTIONS["depth-noise-corr"].apply(flat, 5, np.random.default_rng(0)).astype(float)
    assert 0.7 < cor.std() / iid.std() < 1.3
    nbr = lambda a: np.corrcoef(a[:, :-1].ravel(), a[:, 1:].ravel())[0, 1]
    assert nbr(cor) > 0.8 and abs(nbr(iid)) < 0.1
    holes = CORRUPTIONS["depth-holes"].apply(depth, 5, np.random.default_rng(0))
    assert abs((holes[8:] == 0).mean() - 0.5) < 0.1


def test_tum_loader_and_feeder(tmp_path):
    from harness.datasets.frame import Modality
    from harness.datasets.feeder import FixedRateFeeder
    from harness.datasets.loaders import load_tum_rgbd, write_associations

    root = tmp_path / "rgbd_dataset_freiburg1_desk"
    (root / "rgb").mkdir(parents=True)
    (root / "depth").mkdir()
    # minimal 2-frame synthetic TUM layout
    import numpy as np
    try:
        import cv2
    except Exception:
        cv2 = None
    for i, name in enumerate(("a", "b")):
        rgb = root / "rgb" / f"{name}.png"
        depth = root / "depth" / f"{name}.png"
        if cv2 is not None:
            cv2.imwrite(str(rgb), np.zeros((8, 8, 3), np.uint8))
            cv2.imwrite(str(depth), np.zeros((8, 8), np.uint16))
        else:
            rgb.write_bytes(b"\x89PNG\r\n\x1a\n")
            depth.write_bytes(b"\x89PNG\r\n\x1a\n")
    (root / "rgb.txt").write_text("1.0 rgb/a.png\n1.1 rgb/b.png\n")
    (root / "depth.txt").write_text("1.0 depth/a.png\n1.1 depth/b.png\n")
    (root / "groundtruth.txt").write_text(
        "# ts tx ty tz qx qy qz qw\n1.0 0 0 0 0 0 0 1\n1.1 0 0 0 0 0 0 1\n"
    )
    write_associations(
        root / "associations.txt",
        [(1.0, "rgb/a.png", 1.0, "depth/a.png"),
         (1.1, "rgb/b.png", 1.1, "depth/b.png")],
    )
    stream = load_tum_rgbd(root)
    assert len(stream) == 2
    assert Modality.RGBD in stream.modalities
    marks = []
    feeder = FixedRateFeeder(stream, target_fps=100.0, on_marker=lambda i, t: marks.append(i))
    frames = list(feeder)
    assert len(frames) == 2 and marks == [0, 1]


def test_corruption_variants_independent(tmp_path):
    cv2 = pytest.importorskip("cv2")  # [rig] extra
    from harness.corruptions.pregenerate import pregenerate
    from harness.orchestrator.matrix import Cell
    from harness.orchestrator.run import corrupted_root

    src = tmp_path / "datasets" / "tum" / "seq"
    (src / "rgb").mkdir(parents=True)
    (src / "depth").mkdir()
    img = np.random.default_rng(0).integers(0, 255, (16, 16, 3), dtype=np.uint8)
    cv2.imwrite(str(src / "rgb" / "a.png"), img)
    cv2.imwrite(str(src / "depth" / "a.png"), np.full((16, 16), 5000, np.uint16))
    (src / "rgb.txt").write_text("1.0 rgb/a.png\n")
    (src / "depth.txt").write_text("1.0 depth/a.png\n")
    (src / "associations.txt").write_text("1.0 rgb/a.png 1.0 depth/a.png\n")
    dst = tmp_path / "datasets_corrupted" / "tum" / "seq"
    for v in (0, 1, 2):
        pregenerate(src, dst, ["gaussian-noise"], [3], variant=v)
    v0 = cv2.imread(str(dst / "gaussian-noise/sev3/rgb/a.png"))
    pregenerate(src, tmp_path / "again", ["gaussian-noise"], [3], sequence_id="seq")
    v0b = cv2.imread(str(tmp_path / "again/gaussian-noise/sev3/rgb/a.png"))
    v1 = cv2.imread(str(dst / "gaussian-noise/sev3_v1/rgb/a.png"))
    v2 = cv2.imread(str(dst / "gaussian-noise/sev3_v2/rgb/a.png"))
    assert np.array_equal(v0, v0b)
    assert not np.array_equal(v0, v1) and not np.array_equal(v1, v2)

    cell = Cell("mast3r_slam", "tum", "seq", "mono", "gaussian-noise", 3, 7, "default")
    root = corrupted_root(tmp_path / "datasets", cell, 7 % 5)
    assert root.name == "sev3_v2"
    assert corrupted_root(tmp_path / "datasets", cell).name == "sev3"


def test_orb_slam3_accepts_rgbd():
    from harness.adapters import systems  # noqa: F401
    from harness.adapters.base import REGISTRY
    from harness.datasets.frame import FrameStream, Modality
    from pathlib import Path

    adapter = REGISTRY["orb_slam3"]()
    stream = FrameStream(
        dataset="tum", sequence="x", root=Path("."),
        frames=[], modalities=frozenset({Modality.RGBD, Modality.MONO}),
    )
    assert adapter.can_run(stream)


def test_summarize_median_and_fail_rate(tmp_path):
    from harness.store.db import ResultStore
    from harness.store.summarize import summarize

    store = ResultStore(tmp_path / "r.sqlite")
    base = dict(system="orb_slam3", dataset="tum", sequence="s", modality="rgbd",
                corruption="none", severity=0, power_mode="default", hardware_tier="office_rig")
    for r, (outcome, ate) in enumerate([("ok", 0.01), ("ok", 0.02), ("ok", 0.09),
                                        ("lost_track", None)]):
        store.upsert(f"k{r}", dict(base, run_id=f"id{r}", repeat=r, outcome=outcome, ate_rmse=ate))
    (s,) = summarize(store.db_path)
    assert s["n"] == 4 and s["n_fail"] == 1 and abs(s["fail_rate"] - 0.25) < 1e-9
    assert abs(s["ate_median"] - 0.02) < 1e-9       # median ignores the failed run
    assert abs(s["ate_max"] - 0.09) < 1e-9


def test_report_clean_table_energy(tmp_path):
    from harness.analysis.report import clean_table
    from harness.store.db import ResultStore

    store = ResultStore(tmp_path / "p2.sqlite")
    base = dict(system="photo_slam", dataset="tum", sequence="rgbd_dataset_freiburg1_desk",
                modality="rgbd", corruption="none", severity=0, power_mode="default",
                hardware_tier="office_rig", outcome="ok", ate_rmse=0.02)
    # 100 frames: total 500 J → 5 J/frame; dynamic 300 J → 3 J/frame. Third run's idle
    # window had a co-tenant (90 W) → excluded from energy but kept for accuracy.
    for r, idle in enumerate([35.0, 36.0, 90.0]):
        store.upsert(f"k{r}", dict(base, run_id=f"id{r}", repeat=r, joules_total=500.0,
                                   joules_per_frame=5.0, dynamic_joules=300.0,
                                   idle_baseline_w=idle, wall_s=40.0))
    (row,) = clean_table(store.db_path)
    assert row["n"] == 3 and row["n_energy"] == 2 and row["n_energy_excluded"] == 1
    assert abs(row["dyn_jpf"] - 3.0) < 1e-9 and abs(row["ate_med"] - 0.02) < 1e-9


def test_report_robustness_energy(tmp_path):
    from harness.analysis.report import robustness_energy
    from harness.store.db import ResultStore

    (tmp_path / "store").mkdir()
    store = ResultStore(tmp_path / "store" / "p3_depth_energy.sqlite")
    base = dict(system="gs_icp_slam", dataset="tum", sequence="rgbd_dataset_freiburg1_desk",
                modality="rgbd", corruption="depth-noise", severity=3, power_mode="default",
                hardware_tier="office_rig", joules_total=1000.0, wall_s=40.0)
    # 100 frames each. Two converged at 3 J/frame, two diverged at 4 J/frame, one with a
    # co-tenant idle window (excluded), one ORB run (CPU-only, ignored).
    runs = [("ok", 0.03, 300.0, 35.0), ("ok", 0.04, 300.0, 35.0), ("ok", 0.9, 400.0, 35.0),
            ("lost_track", None, 400.0, 35.0), ("ok", 0.03, 300.0, 90.0)]
    for r, (outcome, ate, dyn, idle) in enumerate(runs):
        store.upsert(f"k{r}", dict(base, run_id=f"id{r}", repeat=r, outcome=outcome, ate_rmse=ate,
                                   joules_per_frame=10.0, dynamic_joules=dyn, idle_baseline_w=idle))
    store.upsert("orb", dict(base, system="orb_slam3", run_id="orb", repeat=0, outcome="ok",
                             ate_rmse=0.02, joules_per_frame=10.0, dynamic_joules=0.0,
                             idle_baseline_w=35.0))
    (row,) = robustness_energy(tmp_path)
    assert row["n"] == 5 and row["n_excluded"] == 1 and row["n_conv"] == 2 and row["n_fail"] == 2
    assert abs(row["conv_jpf"] - 3.0) < 1e-9 and abs(row["fail_jpf"] - 4.0) < 1e-9
    assert abs(row["rn_jpf"] - 1400.0 / 200.0) < 1e-9   # failures cost energy, deliver no frames


def test_render_metrics_ingest_and_report(tmp_path):
    """Official per-frame eval output → store psnr/ssim/lpips → render table without ORB."""
    from harness.analysis.report import render_table, write_markdown
    from harness.eval.render_store import ingest, pending
    from harness.store.db import ResultStore

    store = ResultStore(tmp_path / "p2.sqlite")
    base = dict(dataset="tum", sequence="rgbd_dataset_freiburg2_xyz", modality="rgbd",
                corruption="none", severity=0, power_mode="default", hardware_tier="office_rig",
                outcome="ok", ate_rmse=0.01)
    # Frames off by a uniform 0.1 / 0.01 (images in [0,1]) → PSNR 20 / 40 dB, run mean 30 dB.
    for r, (system, psnrs) in enumerate([("photo_slam", [20.0, 40.0]), ("photo_slam", [20.0, 20.0]),
                                         ("gs_icp_slam", None), ("orb_slam3", None)]):
        d = tmp_path / "runs" / f"r{r}"
        d.mkdir(parents=True)
        if psnrs:
            (d / "official_eval").mkdir()
            np.savetxt(d / "official_eval" / "psnr.txt", psnrs)
            np.savetxt(d / "official_eval" / "ssim.txt", [0.8, 0.6])
            np.savetxt(d / "official_eval" / "lpips.txt", [0.2, 0.3])
            (d / "official_eval" / "DONE").write_text("0\n")
        store.upsert(f"k{r}", dict(base, system=system, run_id=f"id{r}", repeat=r,
                                   raw_log_dir=str(d)))
    assert pending(store.db_path) == [str(tmp_path / "runs" / "r2")]   # ORB never pending
    assert ingest(store.db_path) == 2
    (row,) = render_table(store.db_path)
    assert row["system"] == "photo_slam" and row["n"] == 2
    assert abs(row["psnr"][0] - 25.0) < 1e-9 and abs(row["ssim"][0] - 0.7) < 1e-9
    write_markdown([], [], tmp_path / "r.md", rq=[row])
    md = (tmp_path / "r.md").read_text()
    assert "## Render quality" in md and "| Photo-SLAM | freiburg2_xyz | 2 | 25.00" in md
    render_section = md.split("## Render quality")[1].split("## Caveats")[0]
    assert "ORB-SLAM3 |" not in render_section


def test_salvage_and_drift_tail(tmp_path):
    """Contaminated runs → accuracy-only store (energy cleared, passes kept apart) → drift tail."""
    import json as _json
    import sqlite3 as _sq
    from harness.analysis.report import _run_energy, drift_tail
    from harness.store.salvage import salvage

    (tmp_path / "store").mkdir()
    base = dict(system="gs_icp_slam", dataset="tum", sequence="rgbd_dataset_freiburg1_desk",
                modality="rgbd", corruption="none", severity=0, repeat=0, outcome="ok",
                joules_total=900.0, joules_per_frame=1.5, dynamic_joules=400.0, run_id="x",
                removed_reason="contaminated")
    # Same cell removed in two passes (ATE 3 cm, then 30 cm drift) + one false crash (ignored).
    rows = [dict(base, cell_key="c0", ate_rmse=0.03, extra_json=_json.dumps({"idle_baseline_w": 90})),
            dict(base, cell_key="c0", ate_rmse=0.30, extra_json=_json.dumps({"idle_baseline_w": 91})),
            dict(base, cell_key="c1", outcome="crash", extra_json="{}", removed_reason="false_crash")]
    removed = tmp_path / "removed.jsonl"
    removed.write_text("\n".join(_json.dumps(r) for r in rows))
    out = tmp_path / "store" / "p2_gsicp_drift_acc.sqlite"
    assert salvage(removed, out) == 2 and salvage(removed, out) == 2      # idempotent
    with _sq.connect(out) as c:
        c.row_factory = _sq.Row
        got = c.execute("SELECT * FROM runs ORDER BY cell_key").fetchall()
    assert [r["cell_key"] for r in got] == ["c0|salvage1", "c0|salvage2"]
    assert all(_run_energy(r) is None for r in got)                      # energy never reused
    by_tau = {r["tau"]: r for r in drift_tail(tmp_path)}
    assert (by_tau[0.1]["k"], by_tau[0.1]["n"]) == (1, 2) and by_tau[0.5]["k"] == 0
    assert by_tau[0.1]["per_seq"] == {"freiburg1_desk": (1, 2)}


def test_store_repair_false_crash_and_contaminated(tmp_path):
    import json as _json
    from harness.store.db import ResultStore
    from harness.store.repair import repair

    store = ResultStore(tmp_path / "e.sqlite")
    base = dict(system="photo_slam", dataset="tum", sequence="s", modality="rgbd",
                corruption="none", severity=0, power_mode="default", hardware_tier="office_rig")
    dirs = {}
    for name in ("false", "genuine", "dirty", "clean"):
        dirs[name] = tmp_path / "runs" / name
        dirs[name].mkdir(parents=True)
    (dirs["false"] / "CameraTrajectory.txt").write_text("1 0 0 0 0 0 0 1\n")
    timeout = "Command '['docker', 'rm', '-f', 'x']' timed out after 60 seconds"
    store.upsert("false", dict(base, run_id="a", repeat=0, outcome="crash",
                               raw_log_dir=str(dirs["false"]), extra_json_error=timeout))
    store.upsert("genuine", dict(base, run_id="b", repeat=1, outcome="crash",
                                 raw_log_dir=str(dirs["genuine"]), extra_json_error=timeout))
    store.upsert("dirty", dict(base, run_id="c", repeat=2, outcome="ok", ate_rmse=0.02,
                               raw_log_dir=str(dirs["dirty"]), idle_baseline_w=90.0))
    store.upsert("clean", dict(base, run_id="d", repeat=3, outcome="ok", ate_rmse=0.02,
                               raw_log_dir=str(dirs["clean"]), idle_baseline_w=35.0))

    assert repair(store.db_path, energy=False) == [("false", "false_crash")]
    assert repair(store.db_path, energy=True) == [("dirty", "contaminated")]
    assert store.has_cell("genuine") and store.has_cell("clean")  # no trajectory → real crash
    assert (tmp_path / "runs" / "false.false_crash_invalid").is_dir()
    assert (tmp_path / "runs" / "dirty.contaminated_invalid").is_dir()
    removed = [_json.loads(l) for l in open(f"{store.db_path}.removed.jsonl")]
    assert [r["cell_key"] for r in removed] == ["false", "dirty"]


def test_summarize_outcome_taxonomy(tmp_path):
    """converged / diverged / hard-fail split + threshold sensitivity (plan §7)."""
    from harness.store.db import ResultStore
    from harness.store.summarize import summarize

    store = ResultStore(tmp_path / "r.sqlite")
    base = dict(system="orb_slam3", dataset="tum", sequence="s", modality="rgbd",
                corruption="gaussian-noise", severity=5, power_mode="default",
                hardware_tier="office_rig")
    # 6 converged (~2-3.6 cm), 4 diverged (~125 cm, still "ok"), 0 hard failures —
    # the real bimodal gaussian-noise sev5 shape.
    ates = [0.020, 0.021, 0.030, 0.033, 0.035, 0.036, 1.25, 1.26, 1.27, 1.28]
    for r, ate in enumerate(ates):
        store.upsert(f"k{r}", dict(base, run_id=f"id{r}", repeat=r, outcome="ok", ate_rmse=ate))

    (s,) = summarize(store.db_path, catastrophic_ate_m=0.5)
    assert s["n"] == 10 and s["n_converged"] == 6 and s["n_diverged"] == 4
    assert s["n_hard_fail"] == 0 and s["fail_rate"] == 0.0
    assert abs(s["catastrophic_rate"] - 0.4) < 1e-9  # diverged counted as failure
    assert s["ate_max"] <= 0.5                        # stats over converged only
    assert abs(s["div_median"] - 1.265) < 1e-9

    # No accuracy.json on disk → coverage unknown → counted as full, nothing partial.
    assert s["n_partial"] == 0 and s["n_cov_unknown"] == 10

    # Bimodal gap → split is stable across any threshold between the modes.
    for thr in (0.1, 0.25, 0.5, 1.0):
        (s,) = summarize(store.db_path, catastrophic_ate_m=thr)
        assert abs(s["catastrophic_rate"] - 0.4) < 1e-9


def test_summarize_partial_coverage_bucket(tmp_path):
    """coverage = poses written / frames fed; a good-ATE run below κ is partial, not converged."""
    import json

    from harness.store.db import ResultStore
    from harness.store.summarize import summarize

    seq = tmp_path / "datasets" / "tum" / "s"
    seq.mkdir(parents=True)
    (seq / "associations.txt").write_text("# header\n" + "".join(f"{i} a {i} b\n" for i in range(100)))
    store = ResultStore(tmp_path / "store" / "r.sqlite")
    base = dict(system="orb_slam3", dataset="tum", sequence="s", modality="rgbd",
                corruption="jpeg-compression", severity=1, power_mode="default",
                hardware_tier="office_rig", outcome="ok", ate_rmse=0.03)
    for r, written in enumerate([100, 70]):
        d = tmp_path / "runs" / f"r{r}"
        d.mkdir(parents=True)
        (d / "accuracy.json").write_text(json.dumps({"n_frames": written, "n_valid": written}))
        store.upsert(f"k{r}", dict(base, run_id=f"id{r}", repeat=r, raw_log_dir=f"runs/r{r}"))

    (s,) = summarize(store.db_path)
    assert s["n_converged"] == 1 and s["n_partial"] == 1 and s["catastrophic_rate"] == 0.0
    assert abs(s["part_median"] - 0.03) < 1e-9 and abs(s["cov_median"] - 0.85) < 1e-9
    (s,) = summarize(store.db_path, min_coverage=0.5)
    assert s["n_converged"] == 2 and s["n_partial"] == 0
