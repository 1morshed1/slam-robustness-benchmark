"""Figures + tables from the result stores (analysis notebooks 01 and 02 of the README).

Reads derived metrics from the sqlite stores only (never raw logs), so every number is
traceable to a stored run. Outputs into --out:
    pareto_clean.png   clean accuracy × dynamic GPU energy, per system × sequence (01)
    robustness.png     catastrophic rate + converged median ATE vs severity (02)
    report.md          the same data as tables, with the caveats that bound it

Usage:
    python -m harness.analysis.report --out reports/latest
"""

from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path

import numpy as np

from ..store.summarize import MIN_COVERAGE, summarize

#: Idle baselines above this mean a co-tenant held GPU-1 during the idle window
#: (clean idle on the rig is 33–38 W); such runs are excluded from energy statistics.
IDLE_MAX_W = 45.0
TAUS_M = (0.5, 0.1)
#: RGB-D systems first, then the monocular (Sim3) block, so mono is compared with mono.
SYSTEMS = ("orb_slam3", "photo_slam", "gs_icp_slam", "orb_slam3_mono", "mast3r_slam")
LABEL = {"orb_slam3": "ORB-SLAM3", "photo_slam": "Photo-SLAM", "gs_icp_slam": "GS-ICP",
         "orb_slam3_mono": "ORB-SLAM3 (mono, Sim3)", "mast3r_slam": "MASt3R-SLAM (mono, Sim3)"}
COLOR = {"orb_slam3": "#4c72b0", "photo_slam": "#dd8452", "gs_icp_slam": "#55a868",
         "orb_slam3_mono": "#8172b3", "mast3r_slam": "#c44e52"}
MARKER = {"freiburg1_desk": "o", "freiburg2_xyz": "s", "freiburg3_long_office_household": "^"}

CLEAN_STORE = "store/p2_clean_multiseq.sqlite"
ROBUST_SEQ = "rgbd_dataset_freiburg1_desk"
#: (store, systems taken from it). Severity 0 comes from CLEAN_STORE for every system.
ROBUST_STORES = (
    ("store/results.sqlite", {"orb_slam3"}),
    ("store/p3_smoke_gs.sqlite", {"photo_slam", "gs_icp_slam"}),
    ("store/p3_depth.sqlite", set(SYSTEMS)),
    ("store/p3_depth_corr_acc.sqlite", {"gs_icp_slam"}),
    ("store/p3_mast3r_rgb.sqlite", {"mast3r_slam"}),
    ("store/p3_orb_mono.sqlite", {"orb_slam3_mono"}),
)
#: Gaussian-noise reruns of the RGB-D systems on the same 5 realisations MASt3R-SLAM saw. When
#: present, they replace the single-realisation gaussian cells above.
GAUSS_VARIANTS_STORE = "store/p3_rgbd_gauss_variants.sqlite"
#: GS-ICP fr3 gaussian-noise follow-up (20 clean + 20 per cell, one session, 5 realisations).
GSICP_FR3_STORE = "store/p3_gsicp_fr3_gauss.sqlite"
#: Reduced grid on fr2/fr3 (5 repeats; each store carries its own clean control).
FR23_STORES = ("store/p3_fr23.sqlite", "store/p3_mast3r_fr23.sqlite")
#: Clean GS-ICP runs pooled for the drift-tail estimate (accuracy only).
DRIFT_STORES = ("store/p2_clean.sqlite", "store/p2_clean_multiseq.sqlite",
                "store/p2_gsicp_drift_acc.sqlite")
DRIFT_TAUS_M = (0.05, 0.1, 0.25, 0.5)
#: Idle-gated reruns of the P3 grid (energy is only trusted from these), and the trusted
#: accuracy stores they reproduce.
ENERGY_STORES = (
    ("store/p3_depth_energy.sqlite", set(SYSTEMS)),
    ("store/p3_smoke_gs_energy.sqlite", {"photo_slam", "gs_icp_slam"}),
)
CROSSCHECK_PAIRS = (
    ("store/p3_depth.sqlite", "store/p3_depth_energy.sqlite"),
    ("store/p3_smoke_gs.sqlite", "store/p3_smoke_gs_energy.sqlite"),
)
#: ORB-SLAM3 is CPU-only: its GPU-rail energy is ≈0 and not comparable, so it is left out.
GPU_SYSTEMS = ("photo_slam", "gs_icp_slam")
CROSSCHECK_RATE_PP = 30.0
CROSSCHECK_MED_REL = 0.5
CROSSCHECK_MED_ABS_M = 0.01
RGB_CORRUPTIONS = ("gaussian-noise", "jpeg-compression", "defocus-blur")
DEPTH_CORRUPTIONS = ("depth-noise", "depth-noise-corr", "depth-holes", "depth-quantization")
#: Corruptions with no random component: every realisation is byte-identical.
DETERMINISTIC_INPUTS = ("none", "jpeg-compression", "defocus-blur")


def _short(seq: str) -> str:
    return seq.removeprefix("rgbd_dataset_")


def _run_energy(r) -> tuple[float, float] | str | None:
    """(dynamic J, frames) for one run; "excluded" if a co-tenant held GPU-1 during the
    idle window; None if no energy was recorded."""
    if not (r["joules_per_frame"] and r["dynamic_joules"] is not None):
        return None
    if (json.loads(r["extra_json"] or "{}").get("idle_baseline_w") or 0) > IDLE_MAX_W:
        return "excluded"
    # n_frames = marked-window frames; the marked window spans the whole sampled run.
    return r["dynamic_joules"], r["joules_total"] / r["joules_per_frame"]


def clean_table(store: Path) -> list[dict]:
    """Per system × sequence: ATE stats (both taus) + dynamic GPU J/frame + wall."""
    cells = {t: {(s["system"], s["sequence"]): s for s in summarize(store, t)} for t in TAUS_M}
    with sqlite3.connect(store) as c:
        c.row_factory = sqlite3.Row
        rows = c.execute("SELECT system, sequence, joules_total, joules_per_frame, "
                         "dynamic_joules, extra_json FROM runs WHERE corruption='none'").fetchall()
    energy: dict[tuple, list[float]] = {}
    wall: dict[tuple, list[float]] = {}
    excluded: dict[tuple, int] = {}
    for r in rows:
        k = (r["system"], r["sequence"])
        x = json.loads(r["extra_json"] or "{}")
        wall.setdefault(k, []).append(x.get("wall_s") or np.nan)
        e = _run_energy(r)
        if e == "excluded":
            excluded[k] = excluded.get(k, 0) + 1
        elif e is not None:
            energy.setdefault(k, []).append(e[0] / e[1])
    out = []
    for k, s in sorted(cells[0.5].items(), key=lambda kv: (SYSTEMS.index(kv[0][0]), kv[0][1])):
        e = energy.get(k, [])
        out.append(dict(
            system=k[0], sequence=_short(k[1]), n=s["n"],
            ate_med=s.get("ate_median"), ate_q1=s.get("ate_q1"), ate_q3=s.get("ate_q3"),
            cat05=s["catastrophic_rate"], cat01=cells[0.1][k]["catastrophic_rate"],
            dyn_jpf=float(np.median(e)) if e else None,
            dyn_jpf_q=(float(np.percentile(e, 25)), float(np.percentile(e, 75))) if e else None,
            n_energy=len(e), n_energy_excluded=excluded.get(k, 0),
            wall_s=float(np.nanmedian(wall[k])),
        ))
    return out


def render_table(store: Path) -> list[dict]:
    """Per rendering system × sequence: official Photo-SLAM-eval PSNR/SSIM/LPIPS median [IQR]
    over clean runs that have render metrics. ORB-SLAM3 renders nothing and is absent."""
    with sqlite3.connect(store) as c:
        rows = c.execute("SELECT system, sequence, psnr, ssim, lpips FROM runs WHERE "
                         "corruption='none' AND psnr IS NOT NULL").fetchall()
    cells: dict[tuple, list] = {}
    for s, seq, *m in rows:
        if s in GPU_SYSTEMS:
            cells.setdefault((s, seq), []).append(m)
    out = []
    for (s, seq), ms in sorted(cells.items(), key=lambda kv: (GPU_SYSTEMS.index(kv[0][0]), kv[0][1])):
        a = np.array(ms, dtype=float)
        stats = {k: (float(np.median(a[:, i])), float(np.percentile(a[:, i], 25)),
                     float(np.percentile(a[:, i], 75))) for i, k in enumerate(("psnr", "ssim", "lpips"))}
        out.append(dict(system=s, sequence=_short(seq), n=len(ms), **stats))
    return out


def _wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def drift_tail(root: Path, system: str = "gs_icp_slam") -> list[dict]:
    """Clean-run rate of ATE > τ (hard failures count as above), pooled over DRIFT_STORES,
    per τ: overall with a 95% Wilson interval, and per sequence."""
    ates: dict[str, list[float]] = {}
    for store in DRIFT_STORES:
        if not (root / store).is_file():
            continue
        with sqlite3.connect(root / store) as c:
            for seq, outcome, ate in c.execute(
                    "SELECT sequence, outcome, ate_rmse FROM runs WHERE system=? AND corruption='none'",
                    (system,)):
                ates.setdefault(_short(seq), []).append(ate if outcome == "ok" else np.inf)
    if not ates:
        return []
    pooled = np.concatenate([np.array(v, dtype=float) for v in ates.values()])
    out = []
    for tau in DRIFT_TAUS_M:
        k = int((pooled > tau).sum())
        out.append(dict(tau=tau, k=k, n=len(pooled), ci=_wilson(k, len(pooled)),
                        per_seq={s: (int((np.array(v, dtype=float) > tau).sum()), len(v))
                                 for s, v in sorted(ates.items())}))
    return out


def _rob_row(s: dict, s01: dict, **extra) -> dict:
    return dict(
        system=s["system"], corruption=s["corruption"], severity=s["severity"],
        n=s["n"], ate_med=s.get("ate_median"),
        cat05=s["catastrophic_rate"], cat01=s01["catastrophic_rate"],
        n_partial=s["n_partial"], part_med=s.get("part_median"), cov=s["cov_median"], **extra,
    )


def robustness_table(root: Path) -> list[dict]:
    """fr1/desk cells: severity 0 from the clean store, corruptions from the sweep stores."""
    out = []
    variants = (root / GAUSS_VARIANTS_STORE).is_file()
    for store, systems in ((CLEAN_STORE, set(SYSTEMS)), *ROBUST_STORES):
        if not (root / store).is_file():
            continue
        per_tau = {t: summarize(root / store, t) for t in TAUS_M}
        for i, s in enumerate(per_tau[0.5]):
            if s["system"] not in systems or s["sequence"] != ROBUST_SEQ:
                continue
            if variants and s["corruption"] == "gaussian-noise" \
                    and s["system"] in ("orb_slam3", "photo_slam", "gs_icp_slam"):
                continue
            out.append(_rob_row(s, per_tau[0.1][i]))
    if variants:
        per_tau = {t: summarize(root / GAUSS_VARIANTS_STORE, t) for t in TAUS_M}
        out += [_rob_row(s, per_tau[0.1][i]) for i, s in enumerate(per_tau[0.5])
                if s["sequence"] == ROBUST_SEQ]
    return out


def gsicp_fr3_followup(root: Path) -> list[dict]:
    if not (root / GSICP_FR3_STORE).is_file():
        return []
    with sqlite3.connect(root / GSICP_FR3_STORE) as c:
        rows = c.execute("SELECT corruption, severity, outcome, ate_rmse FROM runs").fetchall()
    cells: dict[tuple, list[float]] = {}
    for cor, sev, outcome, ate in rows:
        cells.setdefault((cor, sev), []).append(ate if outcome == "ok" else np.inf)
    return [dict(corruption=cor, severity=sev, n=len(v), k10=int((np.array(v) > 0.10).sum()),
                 med=float(np.median(v)), max=float(np.max(v)))
            for (cor, sev), v in sorted(cells.items(), key=lambda kv: (kv[0][0] != "none", kv[0]))]


def gauss_variants_check(root: Path) -> list[dict]:
    """Single-realisation vs 5-realisation gaussian cells of the RGB-D systems; flags a
    catastrophic-rate move of ≥ CROSSCHECK_RATE_PP."""
    if not (root / GAUSS_VARIANTS_STORE).is_file():
        return []
    old = {}
    for store, systems in ROBUST_STORES:
        if (root / store).is_file():
            for s in summarize(root / store):
                if s["system"] in systems and s["corruption"] == "gaussian-noise" \
                        and s["sequence"] == ROBUST_SEQ:
                    old[(s["system"], s["severity"])] = s
    out = []
    for s in summarize(root / GAUSS_VARIANTS_STORE):
        o = old.get((s["system"], s["severity"]))
        if o is None or s["sequence"] != ROBUST_SEQ:
            continue
        move = 100 * (s["catastrophic_rate"] - o["catastrophic_rate"])
        out.append(dict(system=s["system"], severity=s["severity"], old=o["catastrophic_rate"],
                        new=s["catastrophic_rate"], n_old=o["n"], n_new=s["n"],
                        flag=abs(move) >= CROSSCHECK_RATE_PP))
    return out


def robustness_fr23(root: Path) -> list[dict]:
    """fr2/xyz and fr3/office cells from the reduced grid, clean control included."""
    out = []
    for store in FR23_STORES:
        if not (root / store).is_file():
            continue
        per_tau = {t: summarize(root / store, t) for t in TAUS_M}
        for i, s in enumerate(per_tau[0.5]):
            out.append(_rob_row(s, per_tau[0.1][i], sequence=_short(s["sequence"])))
    return out


def robustness_energy(root: Path, tau: float = 0.5) -> list[dict]:
    """Idle-gated fr1/desk energy per system × corruption × severity (GPU systems only).

    conv_jpf : dynamic J/frame over converged runs only (three-bucket split).
    fail_jpf : the same over diverged/failed runs, reported separately (energy-to-failure).
    rn_jpf   : robustness-normalized energy = all dynamic J in the cell / frames delivered by
               converged runs (a diverged or failed run delivers no usable frames); inf if none.
    """
    cells: dict[tuple, dict] = {}
    for store, systems in ((CLEAN_STORE, set(SYSTEMS)), *ENERGY_STORES):
        if not (root / store).is_file():
            continue
        with sqlite3.connect(root / store) as c:
            c.row_factory = sqlite3.Row
            rows = c.execute("SELECT system, sequence, corruption, severity, outcome, ate_rmse, "
                             "joules_total, joules_per_frame, dynamic_joules, extra_json "
                             "FROM runs").fetchall()
        for r in rows:
            if r["system"] not in systems or r["system"] not in GPU_SYSTEMS \
                    or r["sequence"] != ROBUST_SEQ:
                continue
            k = (r["system"], r["corruption"], r["severity"])
            d = cells.setdefault(k, dict(n=0, n_excluded=0, conv=[], fail=[], j=0.0, frames=0.0))
            d["n"] += 1
            e = _run_energy(r)
            if e == "excluded":
                d["n_excluded"] += 1
                continue
            if e is None:
                continue
            converged = r["outcome"] == "ok" and r["ate_rmse"] is not None and r["ate_rmse"] <= tau
            (d["conv"] if converged else d["fail"]).append(e[0] / e[1])
            d["j"] += e[0]
            d["frames"] += e[1] if converged else 0.0
    out = []
    for (system, cor, sev), d in sorted(cells.items(), key=lambda kv: [str(v) for v in kv[0]]):
        out.append(dict(
            system=system, corruption=cor, severity=sev, n=d["n"],
            n_excluded=d["n_excluded"], n_conv=len(d["conv"]), n_fail=len(d["fail"]),
            conv_jpf=float(np.median(d["conv"])) if d["conv"] else None,
            conv_jpf_q=(float(np.percentile(d["conv"], 25)), float(np.percentile(d["conv"], 75)))
            if d["conv"] else None,
            fail_jpf=float(np.median(d["fail"])) if d["fail"] else None,
            rn_jpf=d["j"] / d["frames"] if d["frames"] else float("inf"),
        ))
    return out


def accuracy_crosscheck(root: Path) -> list[dict]:
    """Compare the idle-gated rerun's accuracy against the trusted P3 stores, cell by cell.

    Flagged when the catastrophic rate moves by >= CROSSCHECK_RATE_PP points, or both converged
    medians exist and differ by > CROSSCHECK_MED_REL relative AND > CROSSCHECK_MED_ABS_M.
    """
    out = []
    for trusted, rerun in CROSSCHECK_PAIRS:
        if not ((root / trusted).is_file() and (root / rerun).is_file()):
            continue
        a = {(s["system"], s["corruption"], s["severity"]): s for s in summarize(root / trusted)}
        for s in summarize(root / rerun):
            k = (s["system"], s["corruption"], s["severity"])
            if k not in a:
                continue
            t = a[k]
            d_rate = 100 * (s["catastrophic_rate"] - t["catastrophic_rate"])
            m0, m1 = t.get("ate_median"), s.get("ate_median")
            med_shift = (m0 is not None and m1 is not None and abs(m1 - m0) > CROSSCHECK_MED_ABS_M
                         and abs(m1 - m0) > CROSSCHECK_MED_REL * m0)
            out.append(dict(system=k[0], corruption=k[1], severity=k[2], n_trusted=t["n"],
                            n_rerun=s["n"], cat_trusted=t["catastrophic_rate"],
                            cat_rerun=s["catastrophic_rate"], med_trusted=m0, med_rerun=m1,
                            flagged=abs(d_rate) >= CROSSCHECK_RATE_PP or med_shift))
    return out


def _curve(rob: list[dict], system: str, corruption: str, key: str):
    clean = [r for r in rob if r["system"] == system and r["corruption"] == "none"]
    pts = sorted((r["severity"], r[key]) for r in rob
                 if r["system"] == system and r["corruption"] == corruption)
    if clean:
        pts = [(0, clean[0][key])] + pts
    return [p[0] for p in pts], [np.nan if p[1] is None else p[1] for p in pts]


def _plain_log_ticks(ax) -> None:
    from matplotlib.ticker import FuncFormatter

    fmt = FuncFormatter(lambda v, _: f"{v:g}")
    ax.yaxis.set_major_formatter(fmt)
    ax.yaxis.set_minor_formatter(fmt)
    ax.tick_params(axis="y", which="minor", labelsize=7)


def plot_pareto(clean: list[dict], path: Path) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    for r in clean:
        if r["ate_med"] is None or r["dyn_jpf"] is None:
            continue
        x, y = max(r["dyn_jpf"], 0.0), 100 * r["ate_med"]
        ax.errorbar(x, y, yerr=[[y - 100 * r["ate_q1"]], [100 * r["ate_q3"] - y]],
                    xerr=[[x - max(r["dyn_jpf_q"][0], 0.0)], [max(r["dyn_jpf_q"][1], 0.0) - x]],
                    fmt=MARKER[r["sequence"]], color=COLOR[r["system"]], ms=8, capsize=3)
    for s in SYSTEMS:
        if any(r["system"] == s for r in clean):
            ax.plot([], [], "o", color=COLOR[s], label=LABEL[s])
    for q, m in MARKER.items():
        ax.plot([], [], m, color="gray", label=q.replace("_long_office_household", "_office"))
    ax.set_yscale("log")
    _plain_log_ticks(ax)
    ax.set_xlabel("dynamic GPU energy per frame (J)  [GPU-1 rail, office rig — not edge]")
    ax.set_ylabel("ATE-RMSE, converged median (cm)")
    ax.set_title("Clean TUM RGB-D: accuracy × energy\n(median, IQR bars, 10 repeats)", fontsize=10)
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_robustness(rob: list[dict], path: Path) -> None:
    import matplotlib.pyplot as plt

    cors = RGB_CORRUPTIONS + DEPTH_CORRUPTIONS
    fig, axes = plt.subplots(2, len(cors), figsize=(3.0 * len(cors), 5.6), sharex=True)
    for j, cor in enumerate(cors):
        top, bot = axes[0, j], axes[1, j]
        for k, s in enumerate(SYSTEMS):
            dx = 0.12 * (k - (len(SYSTEMS) - 1) / 2)  # side-by-side so overlapping curves stay visible
            for tau, ls in zip(TAUS_M, ("-", ":")):
                xs, ys = _curve(rob, s, cor, "cat05" if tau == 0.5 else "cat01")
                top.plot([x + dx for x in xs], [100 * y for y in ys], ls, marker="o", ms=4,
                         color=COLOR[s])
            xs, ys = _curve(rob, s, cor, "ate_med")
            bot.plot([x + dx for x in xs], [100 * y for y in ys], "-", marker="o", ms=4,
                     color=COLOR[s])
        top.set_title(cor + (" (RGB)" if cor in RGB_CORRUPTIONS else " (depth)"), fontsize=9)
        top.set_ylim(-5, 105)
        bot.set_yscale("log")
        _plain_log_ticks(bot)
        bot.set_xlabel("severity")
        bot.set_xticks([0, 1, 3, 5])
        for a in (top, bot):
            a.grid(True, which="both", alpha=0.3)
    axes[0, 0].set_ylabel("catastrophic rate (%)\nsolid τ=0.5 m, dotted τ=0.1 m")
    axes[1, 0].set_ylabel("converged median ATE (cm)")
    for s in SYSTEMS:
        axes[0, -1].plot([], [], color=COLOR[s], label=LABEL[s])
    axes[0, -1].legend(fontsize=8)
    fig.suptitle("fr1/desk robustness, 10 repeats per point (MASt3R-SLAM: 5 realisations); "
                 "severity 0 = clean runs")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_robustness_energy(ren: list[dict], path: Path) -> None:
    import matplotlib.pyplot as plt

    have = {r["corruption"] for r in ren}
    cors = tuple(c for c in RGB_CORRUPTIONS + DEPTH_CORRUPTIONS if c in have)
    top = 300.0  # J/frame; cells with no converged run (rn = inf) are drawn as × at this level
    fig, axes = plt.subplots(1, len(cors), figsize=(3.0 * len(cors), 3.6), sharey=True)
    for ax, cor in zip(axes, cors):
        for k, s in enumerate(GPU_SYSTEMS):
            dx = 0.12 * (k - 0.5)
            pts = sorted((r["severity"], r["rn_jpf"], r["conv_jpf"]) for r in ren
                         if r["system"] == s and r["corruption"] in ("none", cor))
            if not any(r["corruption"] == cor and r["system"] == s for r in ren):
                continue
            xs = [p[0] + dx for p in pts]
            rn = [p[1] if np.isfinite(p[1]) else np.nan for p in pts]
            ax.plot(xs, rn, "-", marker="o", ms=4, color=COLOR[s])
            ax.plot(xs, [np.nan if p[2] is None else p[2] for p in pts], ":", color=COLOR[s])
            inf_x = [x for x, p in zip(xs, pts) if not np.isfinite(p[1])]
            ax.plot(inf_x, [top] * len(inf_x), "x", ms=8, mew=2, color=COLOR[s])
        ax.set_title(cor + (" (RGB)" if cor in RGB_CORRUPTIONS else " (depth)"), fontsize=9)
        ax.set_yscale("log")
        ax.set_ylim(1, top * 1.4)
        _plain_log_ticks(ax)
        ax.set_xticks([0, 1, 3, 5])
        ax.set_xlabel("severity")
        ax.grid(True, which="both", alpha=0.3)
    axes[0].set_ylabel("dynamic GPU J per usable frame\nsolid: robustness-normalized\n"
                       "dotted: converged runs only")
    for s in GPU_SYSTEMS:
        axes[-1].plot([], [], color=COLOR[s], label=LABEL[s])
    axes[-1].plot([], [], "x", color="gray", label="no converged run")
    axes[-1].legend(fontsize=8)
    fig.suptitle("fr1/desk robustness energy (idle-gated reruns, GPU-1 rail, desktop-relative; "
                 "ORB-SLAM3 omitted: CPU-only)", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _cm(v) -> str:
    return "–" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{100 * v:.2f}"


def _energy_markdown(ren: list[dict], xc: list[dict]) -> list[str]:
    if not ren:
        return []
    L = ["## Robustness energy — fr1/desk, idle-gated reruns", "",
         "Dynamic GPU J/frame (GPU-1 rail, desktop-relative, not edge). Converged = converged "
         "runs only, median [IQR]; to-failure = diverged/failed runs, median; normalized = all "
         "dynamic J / frames delivered by converged runs, a ratio of totals (so mean-like, not a "
         "median; ∞ = no converged run). "
         "n = runs (excluded co-tenant idle windows in brackets).", "",
         "| system | corruption | sev | n | converged J/frame | to-failure J/frame | "
         "normalized J/usable frame |", "|---|---|---|---|---|---|---|"]
    order = ("none",) + RGB_CORRUPTIONS + DEPTH_CORRUPTIONS
    for r in sorted(ren, key=lambda r: (GPU_SYSTEMS.index(r["system"]),
                                        order.index(r["corruption"]), r["severity"])):
        conv = "–" if r["conv_jpf"] is None else (
            f"{r['conv_jpf']:.2f} [{r['conv_jpf_q'][0]:.2f}–{r['conv_jpf_q'][1]:.2f}] ({r['n_conv']})")
        fail = "–" if r["fail_jpf"] is None else f"{r['fail_jpf']:.2f} ({r['n_fail']})"
        rn = "∞ (0 usable frames)" if not np.isfinite(r["rn_jpf"]) else f"{r['rn_jpf']:.2f}"
        n = f"{r['n']}" + (f" [{r['n_excluded']} excl.]" if r["n_excluded"] else "")
        L.append(f"| {LABEL[r['system']]} | {r['corruption']} | {r['severity']} | {n} | "
                 f"{conv} | {fail} | {rn} |")
    L.append("")
    if xc:
        flagged = [r for r in xc if r["flagged"]]
        L += ["### Accuracy cross-check: idle-gated rerun vs trusted P3 accuracy", "",
              f"{len(xc)} cells compared, {len(flagged)} flagged (catastrophic rate moved ≥ "
              f"{CROSSCHECK_RATE_PP:.0f} pp, or converged median moved > "
              f"{100 * CROSSCHECK_MED_REL:.0f}% and > {100 * CROSSCHECK_MED_ABS_M:.0f} cm).", ""]
        if flagged:
            L += ["| system | corruption | sev | catastr. trusted → rerun | median cm trusted → rerun |",
                  "|---|---|---|---|---|"]
            for r in flagged:
                L.append(f"| {LABEL[r['system']]} | {r['corruption']} | {r['severity']} | "
                         f"{r['cat_trusted']:.0%} → {r['cat_rerun']:.0%} | "
                         f"{_cm(r['med_trusted'])} → {_cm(r['med_rerun'])} |")
            L.append("")
    return L


def _render_markdown(rq: list[dict]) -> list[str]:
    if not rq:
        return []
    L = ["## Render quality — clean runs (separate from pose ranking)", "",
         "Official Photo-SLAM-eval for every renderer: final map rendered at every tracked frame "
         "vs undistorted GT, mean over frames per run; median [IQR] over runs. ORB-SLAM3 builds no "
         "renderable map (N/A).", "",
         "| system | sequence | n | PSNR dB | SSIM | LPIPS |", "|---|---|---|---|---|---|"]
    for r in rq:
        f = lambda k, p: f"{r[k][0]:.{p}f} [{r[k][1]:.{p}f}–{r[k][2]:.{p}f}]"
        L.append(f"| {LABEL[r['system']]} | {r['sequence']} | {r['n']} | {f('psnr', 2)} | "
                 f"{f('ssim', 3)} | {f('lpips', 3)} |")
    return L + [""]


def _drift_markdown(dt: list[dict]) -> list[str]:
    if not dt:
        return []
    seqs = list(dt[0]["per_seq"])
    L = ["## GS-ICP clean drift tail (pooled clean runs)", "",
         "Share of clean runs with ATE > τ, 95% Wilson interval; per sequence k/n. Some runs come "
         "from energy-contaminated sweeps (co-tenant held GPU-1 memory, ~0% util): their accuracy "
         "and wall time match idle-GPU runs, so they count here but never in energy.", "",
         "| τ m | pooled | 95% CI | " + " | ".join(seqs) + " |", "|---|---|---|" + "---|" * len(seqs)]
    for r in dt:
        L.append(f"| {r['tau']} | {r['k']}/{r['n']} ({r['k'] / r['n']:.1%}) | "
                 f"{r['ci'][0]:.1%}–{r['ci'][1]:.1%} | "
                 + " | ".join(f"{k}/{n}" for k, n in r["per_seq"].values()) + " |")
    return L + [""]


def _rob_grid(rob: list[dict], cors: tuple[str, ...]) -> list[str]:
    L = ["| corruption | sev | " + " | ".join(LABEL[s] for s in SYSTEMS) + " |",
         "|---|---|" + "---|" * len(SYSTEMS)]
    for cor in ("none",) + cors:
        for sev in sorted({r["severity"] for r in rob if r["corruption"] == cor}):
            cells = []
            for s in SYSTEMS:
                m = [r for r in rob if (r["system"], r["corruption"], r["severity"]) == (s, cor, sev)]
                if not m:
                    cells.append("n/a")
                    continue
                if s == "mast3r_slam" and cor in DETERMINISTIC_INPUTS:
                    ci = " (n_eff=1)"
                else:
                    lo, hi = _wilson(round(m[0]["cat05"] * m[0]["n"]), m[0]["n"])
                    ci = f" [{lo:.0%}–{hi:.0%}]"
                cell = f"{m[0]['cat05']:.0%}{ci} / {m[0]['cat01']:.0%} · {_cm(m[0]['ate_med'])}"
                if m[0]["n_partial"]:
                    cell += (f" · **partial {m[0]['n_partial']}/{m[0]['n']}** "
                             f"({_cm(m[0]['part_med'])} cm on {m[0]['cov']:.0%} of frames)")
                cells.append(cell)
            L.append(f"| {cor} | {sev} | " + " | ".join(cells) + " |")
    return L


def write_markdown(clean: list[dict], rob: list[dict], path: Path,
                   ren: list[dict] | None = None, xc: list[dict] | None = None,
                   rq: list[dict] | None = None, dt: list[dict] | None = None,
                   fr23: list[dict] | None = None, gv: list[dict] | None = None,
                   fu: list[dict] | None = None) -> None:
    L = ["# Results report (generated by `python -m harness.analysis.report`)", "",
         "## Clean baseline — TUM RGB-D, office rig, 10 repeats", "",
         "| system | sequence | n | ATE med [IQR] cm | catastr. τ=0.5 / 0.1 m | "
         "dyn. GPU J/frame med [IQR] | wall s |",
         "|---|---|---|---|---|---|---|"]
    for r in clean:
        if r["dyn_jpf"] is None:
            e = "–"
        elif abs(r["dyn_jpf"]) < 0.05:
            e = "≈0 (CPU-only)"
        else:
            e = f"{r['dyn_jpf']:.2f} [{r['dyn_jpf_q'][0]:.2f}–{r['dyn_jpf_q'][1]:.2f}]"
        if r["n_energy_excluded"]:
            e += f" ({r['n_energy_excluded']} excl.)"
        L.append(f"| {LABEL[r['system']]} | {r['sequence']} | {r['n']} | "
                 f"{_cm(r['ate_med'])} [{_cm(r['ate_q1'])}–{_cm(r['ate_q3'])}] | "
                 f"{r['cat05']:.0%} / {r['cat01']:.0%} | {e} | {r['wall_s']:.0f} |")
    L += ["", "## Robustness — fr1/desk, 10 repeats per cell (MASt3R-SLAM: 5 realisations)",
          "", "Cell = catastrophic rate at τ=0.5 m [95% Wilson CI] / τ=0.1 m · converged median "
          "ATE (cm). With n = 10 a rate is coarse: 3/10 has CI 11–60%. Four buckets: converged "
          f"needs ATE ≤ τ **and** coverage (poses written / frames fed) ≥ κ = {MIN_COVERAGE}; "
          "a run with good ATE on fewer frames is **partial** (shown with its median ATE and "
          "median coverage), not converged. Partial runs are not counted as catastrophic.", ""]
    for title, cors in (("RGB corruptions", RGB_CORRUPTIONS), ("Depth corruptions", DEPTH_CORRUPTIONS)):
        L += [f"### {title}", ""] + _rob_grid(rob, cors) + [""]
    if gv:
        L += ["### Gaussian noise: one realisation vs the same 5 MASt3R-SLAM saw", "",
              "The RGB-D gaussian cells above use 5 realisations (repeat r → realisation r % 5). "
              f"Catastrophic rate at τ = 0.5 m, original single-realisation sweep vs rerun; "
              f"⚠ = moved ≥ {CROSSCHECK_RATE_PP:.0f} pp.", "",
              "| system | sev | 1 realisation | 5 realisations | |", "|---|---|---|---|---|"]
        for r in gv:
            L.append(f"| {LABEL[r['system']]} | {r['severity']} | {r['old']:.0%} (n={r['n_old']}) | "
                     f"{r['new']:.0%} (n={r['n_new']}) | {'⚠' if r['flag'] else ''} |")
        L.append("")
    if fr23:
        L += ["## Robustness — fr2/xyz and fr3/office, reduced grid, 5 repeats per cell", "",
              "Same cell format. Only the corruptions that caused failures on fr1/desk, at "
              "severities 3 and 5; severity 0 is each store's own clean control.", ""]
        for seq in sorted({r["sequence"] for r in fr23}):
            L += [f"### {seq}", ""] + _rob_grid([r for r in fr23 if r["sequence"] == seq],
                                                RGB_CORRUPTIONS + DEPTH_CORRUPTIONS) + [""]
    if fu:
        L += ["### GS-ICP on fr3/office: gaussian noise follow-up", "",
              "GS-ICP tracks on depth only, yet the reduced grid showed gaussian-noise outliers on "
              "fr3. Rerun with 20 clean and 20 runs per cell in one session (same contention), "
              "5 noise realisations.", "",
              "| condition | n | ATE > 10 cm | median ATE (cm) | max (cm) |", "|---|---|---|---|---|"]
        for r in fu:
            L.append(f"| {r['corruption']} sev {r['severity']} | {r['n']} | {r['k10']}/{r['n']} | "
                     f"{_cm(r['med'])} | {_cm(r['max'])} |")
        L += ["", "No run crosses τ = 0.5 m, so this is silent degradation visible only at τ = 0.1 m.",
              "",
              "Replication: the 40-run mechanism-logging rerun, with shuffled cell order, points "
              "the same way: 8/20 noisy (sev 5) vs 3/20 clean > 10 cm (Fisher p = 0.16 on its own; "
              "pooled with the table, 18/40 vs 4/40, p = 0.0009). Logging adds file I/O, so the "
              "pooled figure is approximate.", "",
              "Mechanism: not established (`docs/BLOCKED.md` 2026-10-28, "
              "`scripts/analyze_gsicp_mechlog.py`). Ruled out: co-tenant contention (idle power and "
              "wall time do not separate bad from good runs) and compute load (every run holds the "
              "paced ~30 FPS; map size 2.07 M vs 2.08 M Gaussians clean vs noisy). All 11 drift "
              "onsets in a 40-run logged rerun, clean and noisy, fall at frames 1053–1098, right "
              "after a near-pure rotation (frames 1000–1040); noise raises the chance of breaking "
              "there. The candidate path: at every tracking keyframe G-ICP reloads its target from "
              "map Gaussians optimised with `loss_rgb + 0.1·loss_d`. Removing the RGB term "
              "destabilises clean tracking (4/20 > 10 cm) and leaves noisy runs at 13/40; neither "
              "change is significant. Logged G-ICP residuals and mapper depth error show no "
              "precursor: pose error separates bad runs first (frames 1020–1040), map depth error "
              "rises after it. A path through the photometrically refined map remains possible, "
              "but this mediator check found no precursor in the geometry the tracker registers "
              "against.", ""]
    L += _energy_markdown(ren or [], xc or [])
    L += _drift_markdown(dt or [])
    L += _render_markdown(rq or [])
    L += ["## Caveats", "",
          "- Energy = nvidia-smi GPU-1 rail on the office rig (NVIDIA RTX PRO 6000 Blackwell Server "
          "Edition, 96 GB, per `nvidia-smi -L`; a shared multi-tenant host; no RAPL): desktop-class **relative** "
          "compute cost, **never an edge-energy claim** (no edge device). ORB-SLAM3 is CPU-only, so "
          "its GPU energy reads ≈0 and is not comparable.",
          "- The energy window spans the whole adapter run (container start/copy included), the same "
          "rule for every system; dynamic = total − idle baseline (10 s median before each run). "
          f"Runs with idle baseline > {IDLE_MAX_W:.0f} W (co-tenant on GPU-1) are excluded from energy.",
          ("- Robustness energy comes only from the idle-gated reruns (`*_energy` stores); the "
           "original P3 accuracy sweeps ran with co-tenants on GPU-1, so their energy is unused. "
           "Cross-check flags were inspected run by run: GS-ICP flags are cells whose runs "
           "straddle τ = 0.5 m or are bimodal (same conclusion at τ = 0.1 m); Photo-SLAM flags "
           "come from its bimodal tail (~30% of runs at 3–10 cm) sampled 10 times. Across all "
           "cells there is no systematic shift (Photo-SLAM median 1.68 vs 1.71 cm, rerun better in "
           "11/17 cells), so the trusted accuracy stands."
           if ren else
           "- Robustness energy is not reported: the P3 sweeps ran with co-tenants on GPU-1."),
          "- GS-ICP's tracker is depth-only, so RGB corruptions should not reach it; that holds on "
          "fr1/desk and fr2/xyz, but on fr3/office gaussian noise degrades it (follow-up above; "
          "mechanism unverified). "
          "`depth-noise` is iid "
          "per pixel; `depth-noise-corr` has the same per-pixel σ but a 4 px spatial correlation "
          "(GS-ICP only, 30 runs per cell, accuracy from co-tenant sweeps). Correlated noise is "
          "milder at sev 1 but leaves the sev 3/5 collapse intact, so the fragility is not an "
          "artefact of iid noise.",
          "- τ=0.5 m understates GS-ICP depth failures (e.g. depth-noise sev3: every run ~40 cm off).",
          "- MASt3R-SLAM is monocular (RGB only), so depth corruptions are n/a, and its ATE uses "
          "Sim3 alignment (scale is unobservable) where the RGB-D systems use SE3. It is "
          "deterministic (byte-identical trajectories on repeat), so its spread comes from 5 "
          "independently seeded corruption realisations; the other systems saw one realisation "
          "and their spread is run-to-run nondeterminism. Clean, JPEG and defocus inputs have no "
          "random component, so those MASt3R-SLAM cells are one effective run (n_eff=1, no CI). "
          "Its partial runs come from one mechanism: a single frame whose confident-match share "
          "drops below its 5% threshold (2 of 3 triggers at ≥ 90th-percentile rotation speed) "
          "sends it into relocalisation, which succeeds only once the camera revisits a mapped "
          "view, costing 50–87 consecutive frames. Whether one frame crosses the threshold is "
          "input-specific, so coverage is not monotonic in severity (sev 5 inputs never trigger it).",
          ("- Render metrics are kept out of the pose and energy tables (fairness contract). "
           "GS-ICP ignores lens distortion, so on fr1/fr2 its map is scored against undistorted GT "
           "like every renderer; GS-ICP's paper used its own protocol (no undistortion, "
           "depth-masked), so its numbers there are not comparable with this table. Re-scoring "
           "the same GS-ICP renders under its own protocol gives 17.2 dB (fr1) / 23.2 dB (fr2), "
           "matching P0 (18.0 / 23.7). On fr2 the gap to this table is ~2.4 dB from undistortion "
           "(GS-ICP trains on distorted images) and ~3.5 dB from its depth mask, which scores only "
           "pixels with valid depth (70% of fr2) and so hides unmapped regions."
           if rq else
           "- Pose only: render metrics (PSNR/SSIM/LPIPS) are kept out of these tables (fairness "
           "contract) and are not yet in the stores."), ""]
    path.write_text("\n".join(L))


def main() -> None:
    ap = argparse.ArgumentParser(description="Figures + tables from the result stores.")
    ap.add_argument("--root", type=Path, default=Path("."))
    ap.add_argument("--out", type=Path, default=Path("reports/latest"))
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    clean = clean_table(a.root / CLEAN_STORE)
    rob = robustness_table(a.root)
    ren = robustness_energy(a.root)
    xc = accuracy_crosscheck(a.root)
    plot_pareto(clean, a.out / "pareto_clean.png")
    plot_robustness(rob, a.out / "robustness.png")
    written = ["pareto_clean.png", "robustness.png"]
    if any(r["corruption"] != "none" for r in ren):
        plot_robustness_energy(ren, a.out / "robustness_energy.png")
        written.append("robustness_energy.png")
    write_markdown(clean, rob, a.out / "report.md", ren, xc, render_table(a.root / CLEAN_STORE),
                   drift_tail(a.root), robustness_fr23(a.root), gauss_variants_check(a.root),
                   gsicp_fr3_followup(a.root))
    print(f"wrote {a.out}/" + ", ".join(written + ["report.md"]))


if __name__ == "__main__":
    main()
