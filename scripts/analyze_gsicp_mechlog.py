"""Mediator read-out for the GS-ICP fr3 mechanism task (update D).

Per run: G-ICP residuals per frame (tracker.csv), mapper depth L1 per new keyframe (mapper.csv),
per-frame position error after aligning on the first ALIGN_N frames, drift onset = first frame
with error > ONSET_M. Compares clean vs noisy, noisy bad vs good, and each bad run's pre-onset
window against the good runs at the same frames (same scene content).
"""
from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path

import numpy as np
from scipy.stats import mannwhitneyu, spearmanr, wilcoxon

STORE = Path("store/p3_gsicp_fr3_mechlog.sqlite")
GT = Path("datasets/tum/rgbd_dataset_freiburg3_long_office_household/groundtruth.txt")
ALIGN_N, ONSET_M, BAD_M = 100, 0.10, 0.10
PRE = (300, 30)    # frames before onset: [onset-300, onset-30)
TRACK_COLS = ("overlap", "mean_dist", "median_dist")


def load_tum(p: Path) -> np.ndarray:
    return np.array([[float(x) for x in l.split()[:4]] for l in p.read_text().splitlines()
                     if l.strip() and not l.startswith("#")])


def umeyama_se3(a: np.ndarray, b: np.ndarray):
    ma, mb = a.mean(0), b.mean(0)
    u, _, vt = np.linalg.svd((b - mb).T @ (a - ma))
    s = np.eye(3)
    s[2, 2] = np.sign(np.linalg.det(u @ vt))
    r = u @ s @ vt
    return r, mb - r @ ma


def frame_errors(traj: np.ndarray, gt: np.ndarray) -> np.ndarray:
    idx = np.clip(np.searchsorted(gt[:, 0], traj[:, 0]), 1, len(gt) - 1)
    idx -= (traj[:, 0] - gt[idx - 1, 0]) < (gt[idx, 0] - traj[:, 0])
    ok = np.abs(gt[idx, 0] - traj[:, 0]) < 0.02
    err = np.full(len(traj), np.nan)
    a, b = traj[ok, 1:4], gt[idx[ok], 1:4]
    r, t = umeyama_se3(a[:ALIGN_N], b[:ALIGN_N])
    err[ok] = np.linalg.norm((a @ r.T + t) - b, axis=1)
    return err


def load_run(d: Path, gt: np.ndarray) -> dict:
    tr = np.loadtxt(d / "tracker.csv", delimiter=",", ndmin=2)
    mp = np.loadtxt(d / "mapper.csv", delimiter=",", ndmin=2)
    n = int(tr[:, 0].max()) + 1
    track = {c: np.full(n, np.nan) for c in TRACK_COLS}
    for j, c in enumerate(TRACK_COLS):
        track[c][tr[:, 0].astype(int)] = tr[:, 2 + j]
    depth = np.full(n, np.nan)
    m = mp[mp[:, 0] < n]
    depth[m[:, 0].astype(int)] = m[:, 2]
    err = frame_errors(load_tum(d / "traj_tum.txt"), gt)[:n]
    above = np.where(err > ONSET_M)[0]
    return {**track, "depth_l1": depth, "err": err,
            "onset": int(above[0]) if len(above) else None}


def med(x) -> float:
    x = np.asarray(x, float)
    return float(np.nanmedian(x)) if np.isfinite(x).any() else float("nan")


def main() -> None:
    gt = load_tum(GT)
    rows = sqlite3.connect(STORE).execute(
        "select severity, repeat, ate_rmse, raw_log_dir from runs").fetchall()
    runs = []
    for sev, rep, ate, d in rows:
        r = load_run(Path(d), gt)
        r.update(sev=sev, rep=rep, ate=ate, bad=ate is not None and ate > BAD_M)
        runs.append(r)
    metrics = TRACK_COLS + ("depth_l1",)
    out: dict = {"n": len(runs)}

    clean = [r for r in runs if r["sev"] == 0]
    noisy = [r for r in runs if r["sev"] > 0]
    nb, ng = [r for r in noisy if r["bad"]], [r for r in noisy if not r["bad"]]
    out["counts"] = {"clean_bad": sum(r["bad"] for r in clean), "clean": len(clean),
                     "noisy_bad": len(nb), "noisy": len(noisy)}

    # run level, restricted to frames before the earliest onset in the compared groups is not
    # possible for good runs; use whole-run medians and pre-onset medians separately
    out["run_level"] = {}
    for m in metrics:
        c, n_ = [med(r[m]) for r in clean], [med(r[m]) for r in noisy]
        b, g = [med(r[m]) for r in nb], [med(r[m]) for r in ng]
        out["run_level"][m] = {
            "clean_med": med(c), "noisy_med": med(n_), "p_clean_noisy": float(mannwhitneyu(c, n_).pvalue),
            "bad_med": med(b), "good_med": med(g), "p_bad_good": float(mannwhitneyu(b, g).pvalue),
            "rho_ate_noisy": float(spearmanr([med(r[m]) for r in noisy], [r["ate"] for r in noisy])[0]),
        }

    # early window (frames 100-600): before any onset in most runs, clean vs noisy
    lo, hi = 100, 600
    out["early_window"] = {m: {
        "clean_med": med([med(r[m][lo:hi]) for r in clean]),
        "noisy_med": med([med(r[m][lo:hi]) for r in noisy]),
        "p": float(mannwhitneyu([med(r[m][lo:hi]) for r in clean],
                                [med(r[m][lo:hi]) for r in noisy]).pvalue)} for m in metrics}

    # event-aligned: bad run (any severity) pre-onset window vs good runs at the same frames
    good = [r for r in runs if not r["bad"]]
    ev = {m: [] for m in metrics}
    onsets = []
    for r in runs:
        if not r["bad"] or r["onset"] is None or r["onset"] < PRE[0]:
            continue
        o = r["onset"]
        onsets.append({"sev": r["sev"], "rep": r["rep"], "onset": o, "ate": r["ate"]})
        for m in metrics:
            w = slice(o - PRE[0], o - PRE[1])
            ref = med([med(g[m][w]) for g in good])
            ev[m].append((med(r[m][w]), ref))
    out["onsets"] = onsets
    out["pre_onset_vs_good_same_frames"] = {}
    for m, pairs in ev.items():
        pairs = [(a, b) for a, b in pairs if np.isfinite(a) and np.isfinite(b)]
        if len(pairs) < 3:
            continue
        a, b = np.array(pairs).T
        out["pre_onset_vs_good_same_frames"][m] = {
            "n": len(pairs), "bad_med": med(a), "good_med": med(b),
            "frac_bad_worse": float(np.mean(a > b) if m != "overlap" else np.mean(a < b)),
            "p_wilcoxon": float(wilcoxon(a, b).pvalue)}
    json.dump(out, sys.stdout, indent=1)


if __name__ == "__main__":
    main()
