# Cross-Family Visual-SLAM Robustness Benchmark

A reproducible harness that compares **classical**, **3D Gaussian Splatting** and **geometric-foundation-model** visual SLAM under controlled image and depth corruption. It measures accuracy, failure rate, render quality and relative GPU compute cost, and treats crashes and lost tracking as first-class outcomes instead of dropping them.

**Status:** ongoing research. Results below are from TUM RGB-D and will change as the study grows.

![Robustness across corruption types and severities](reports/latest/robustness.png)

## Systems

| Family | System | Input | Alignment |
|---|---|---|---|
| Classical | ORB-SLAM3 | RGB-D, mono | SE3 / Sim3 |
| 3D Gaussian Splatting | Photo-SLAM | RGB-D | SE3 |
| 3D Gaussian Splatting | GS-ICP SLAM | RGB-D | SE3 |
| Geometric foundation model | MASt3R-SLAM | mono | Sim3 |

Every system runs in its own pinned container (`containers/*/commit.lock`) behind the same adapter, so evaluation never sees system internals.

## Method

- **Same input contract for every system.** Each adapter consumes the same frame stream at a fixed rate and writes a TUM-format trajectory.
- **Deterministic corruptions.** Gaussian noise, JPEG compression, defocus blur, and depth noise, holes and quantization at severities 1–5, generated to disk with fixed seeds before any run.
- **Repeats are mandatory.** 10 repeats per cell (5 on the reduced grids), reported as medians with IQR and 95% Wilson intervals on failure rates.
- **Four outcome buckets.** A run is *converged* only if ATE ≤ τ **and** it tracked ≥ 90% of frames; good ATE on fewer frames is *partial*; otherwise *catastrophic* or crashed. Rates are reported at τ = 0.5 m and τ = 0.1 m.
- **Energy as relative compute cost.** GPU energy is integrated from `nvidia-smi` samples minus an idle baseline, with runs excluded when another process held the GPU. It is a desktop-GPU relative cost, not an edge-device energy claim.
- **Every run writes a manifest** (commit, versions, config, seed), and the report is regenerated from the result store with one command.

## Findings so far

- **Clean accuracy is close; robustness is not.** On clean TUM sequences ORB-SLAM3 and Photo-SLAM reach 0.4–1.9 cm median ATE, but they fail differently under corruption.
- **Defocus blur breaks feature-based tracking.** At severity 5, ORB-SLAM3 and Photo-SLAM fail in 80–100% of runs on fr2/xyz and fr3/office, while depth-tracking GS-ICP keeps tracking.
- **GS-ICP is fragile to depth corruption.** Depth quantization at severity 3 drives it to 100% failure at τ = 0.1 m on fr2/xyz and fr3/office, where the RGB-D feature-based systems are unaffected.
- **Silent degradation.** On fr3/office, Gaussian RGB noise degrades GS-ICP even though its tracker uses depth only: 18/40 noisy vs 4/40 clean runs exceed 10 cm (Fisher p = 0.0009), with no run crossing τ = 0.5 m. A coarse threshold would miss it.
- **Mono foundation-model SLAM fails by losing frames, not by drifting.** MASt3R-SLAM's partial runs come from one mechanism: a single low-match frame sends it into relocalisation, costing 50–87 consecutive frames.

Full tables, caveats and render-quality results: [`reports/latest/report.md`](reports/latest/report.md).

| Accuracy vs GPU energy (clean) | Robustness-normalized energy |
|---|---|
| ![](reports/latest/pareto_clean.png) | ![](reports/latest/robustness_energy.png) |

## Layout

```
harness/
  adapters/      one adapter per SLAM system (same I/O contract)
  corruptions/   deterministic image and depth corruption generators
  datasets/      loaders and fixed-rate frame feeder
  eval/          ATE (evo), render quality, energy integration
  power/         out-of-process GPU power sampling
  orchestrator/  config-as-code run matrix, resumable runner
  store/         per-run manifests and tidy result store
  analysis/      report and figure generation
containers/      pinned, patched builds of each system
scripts/         run chains and follow-up analyses
reports/latest/  generated report and figures
tests/           scaffold tests (numpy only)
```

## Running

```bash
pip install -e .
python -m harness.orchestrator.run --config harness/orchestrator/configs/p2_clean.yaml
python -m harness.analysis.report
```

Datasets, corrupted datasets and run outputs are not committed. Paths in the scripts assume a `/workspace` root; adjust them for your machine.

## Author

[Md. Morshed Jamal](https://1morshed1.github.io)
