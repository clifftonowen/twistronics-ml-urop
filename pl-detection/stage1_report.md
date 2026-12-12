# Stage 1 Handoff Report: Multi-Fidelity Global Scouting Sweep (RCWA4D)

**Project:** `twistronics-ml-urop` — Dual-Band (`532 nm` / `633 nm`) Unpolarized Linear Optical Filter Optimization
**Status:** `STAGE_1_COMPLETE_AWAITING_REVIEW`
**Scope Compliance:** Strictly Phases 0–4 executed; Stage 2 high-fidelity sampling and surrogate training have **not** been started. `N_m = 3` was **not** executed.

---

## Section A: Execution Plan & Environment Log

- **Repository Commit Hash:** `3eaa225906c4cce029174e8be2371b5bcb58a6d3`
- **Active Git Branch:** `bsay`
- **Python Version & Environment:** `Python 3.14.3` (`.venv/bin/python`; `numpy 2.5.3`, `scipy 1.18.1`, `matplotlib 3.11.2`)
- **Hardware Infrastructure:** Apple M1 Pro, 10 CPU cores (8 performance + 2 efficiency), 16 GB unified RAM; CPU `complex128` execution via Apple Accelerate BLAS/LAPACK (no GPU offload)
- **Fixed Bilayer Geometry (from `pl-detection/initial-discovery.ipynb`):**
  - Lattice constant: `a = 500.0 nm`
  - Slab thickness: `t = 145.0 nm` (`0.29 a`)
  - Circular hole radius: `r = 175.0 nm` (`0.35 a`)
  - Slab material: `Si3N4` (`eps_r = 4.0`, lossless non-dispersive)
  - Hole & interlayer gap medium: `air` (`eps_r = 1.0`)
  - Incidence: normal `(theta_inc, phi_inc) = (0.0°, 0.0°)`
  - Permittivity map resolution: `512 × 512`
- **Configured Sweep Parameters:**
  - **Truncation Order:** `N_m = 2` (fixed for Stage 1 data collection; `N_m = 3` strictly excluded and reserved for final post-optimization verification only)
  - **Total Sample Points:** `N = 80` (plus 1 separate historical baseline evaluation at `theta = 19.0°`, `d = 234.0 nm`)
  - **Sampler:** Optimized 2D Latin Hypercube (`scipy.stats.qmc.LatinHypercube(d=2, optimization="random-cd", seed=42)`, mapped via `scipy.stats.qmc.scale()`)
  - **Domain Limits:** `theta in [0.0°, 90.0°]` (full target `[0.0°, 90.0°]` retained after explicit boundary verification showed zero singularities: `theta = 0.0°` converged in `3.33 s`, `max_res = 1.145e-12`; `theta = 90.0°` converged in `82.45 s`, `max_res = 3.195e-13`), `d in [200.0 nm, 400.0 nm]`
  - **Spectral Grid:** `512.0 nm` to `643.0 nm` (`301` uniform discrete points, spacing `delta_lambda = 0.4367 nm`)
  - **Observable:** `T_total(lambda) = 0.5 * (T_RCP(lambda) + T_LCP(lambda))` (circular dichroism excluded)
  - **Checkpointing:** Atomic incremental writes every `<= 4` simulations to `pl-detection/results/stage1_scouting_results.npz` and `pl-detection/results/stage1_summary.csv`
- **Total Wall-Clock Execution Time:** `00:33:54` (`2,034.2 s` total: Phase 1 `266.4 s` + Phase 2 boundary check `85.8 s` + Phase 2 80-point sweep on 6 workers & baseline `1,682.1 s`)

### Generated Artifacts & Code Files
- `pl-detection/stage1_metrics.py` — Phase 0 fixes (`build_wavelength_grid`, `target_spectrum`, `wmse`), Phase 3 Tier 1 metric (`compute_tier1_metrics`, `verify_tier1_sanity_checks`), Phase 4 greedy basin selection (`select_top_k_basins`)
- `pl-detection/stage1_scouting.py` — Phase 1–4 RCWA4D execution & checkpointing driver
- `pl-detection/initial-discovery.ipynb` — Patched in-place with all three Phase 0 fixes
- `pl-detection/stage1-scouting.ipynb` — New executed Stage 1 notebook containing verification outputs and diagnostic figures
- `pl-detection/results/stage1_scouting_results.npz` — Raw `80 × 301` arrays (`T_RCP`, `T_LCP`, `R_RCP`, `R_LCP`, `T_total`, `cd`, `energy_residual`, coordinates, timing, RAM, solver flags)
- `pl-detection/results/stage1_summary.csv` — 80-row tabular summary manifest with metrics, residuals, and flags
- `pl-detection/results/phase1_benchmark.json` / `.npz` — Phase 1 `N_m in {1, 2}` benchmark outputs
- `pl-detection/results/phase2_boundary_check.json` — Explicit `0.0°` / `90.0°` singularity test results
- `pl-detection/results/baseline_19deg_234nm.npz` — Historical baseline `(19.0°, 234.0 nm)` on the 301-point grid at `N_m = 2`
- `pl-detection/results/stage1_analysis_summary.json` — Complete Phase 3 & Phase 4 machine-readable summary

---

## Section B: Pre-Flight Audit & Verification Results

| Fix Identifier | Component / Function Modified | Test Method Applied | Result Status |
| :--- | :--- | :--- | :---: |
| Fix 1: Spectral Resolution | `pl-detection/stage1_metrics.py::build_wavelength_grid` & `pl-detection/initial-discovery.ipynb` (Cells 6–7) | Grid density evaluation in target passbands: `301` uniform pts across `[512.0, 643.0] nm`; `9` pts in `[530.0, 534.0] nm` (`>= 5`) and `9` pts in `[631.0, 635.0] nm` (`>= 5`) | **PASS** |
| Fix 2: Target Vectorization | `pl-detection/stage1_metrics.py::target_spectrum` & `pl-detection/initial-discovery.ipynb` (Cell 10) | Dimension assertion check: `target_spectrum(np.linspace(500, 700, 350), [532.0, 633.0], 2.0).shape == (350,)` | **PASS** |
| Fix 3: Quadratic Error | `pl-detection/stage1_metrics.py::wmse` & `pl-detection/initial-discovery.ipynb` (Cell 10) | Opposite-sign synthetic residual assertion: `wmse(np.array([0.5, 1.5]), np.array([1.0, 1.0])) == 0.25` (non-zero, no sign cancellation) | **PASS** |

---

## Section C: Convergence & Runtime Benchmark Table

| Coordinate ID | Test Point | theta (deg) | d (nm) | N_m | Runtime (s) | Peak RAM (MB) | max(energy_residual) | Status |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| A-1 | Low-Angle | 5.0 | 300.0 | 1 | 3.18 | 121.6 | `1.745e-13` | CONVERGED |
| A-2 | Low-Angle | 5.0 | 300.0 | 2 | 86.17 | 277.8 | `7.623e-13` | CONVERGED |
| B-1 | Mid-Angle | 45.0 | 300.0 | 1 | 3.07 | 124.0 | `1.580e-13` | CONVERGED |
| B-2 | Mid-Angle | 45.0 | 300.0 | 2 | 86.82 | 279.0 | `5.561e-13` | CONVERGED |
| C-1 | High-Angle | 85.0 | 300.0 | 1 | 3.08 | 123.1 | `2.125e-13` | CONVERGED |
| C-2 | High-Angle | 85.0 | 300.0 | 2 | 84.02 | 279.0 | `6.671e-12` | CONVERGED |

### Truncation Selection Justification
At `N_m = 2` (625 coupled modes) across 301 wavelengths, single-design wall-clock runtime averages `85.67 s` (`84.02–86.82 s`, comfortably under the `180 s` abort limit) with peak resident memory of `~279 MB` per process (`<< 12 GB`), confirming runtime and memory feasibility for the 80-point Stage 1 sweep (`~28 min` wall-clock on 6 parallel workers, `~1.7 GB` aggregate RAM). While lossless energy conservation holds to machine precision at both `N_m = 1` (`1.58e-13` to `2.13e-13`) and `N_m = 2` (`5.56e-13` to `6.67e-12`), the spectral transmission deviation `max |T_total(N_m=1) - T_total(N_m=2)|` reaches `0.249` at `45°` and `0.448` at `5°` and `85°`, confirming that `N_m = 1` is spectrally under-converged and locking Stage 1 to `N_m = 2`. Because small-twist / high-twist configurations (`theta <= 10°` and `theta >= 80°`) exhibit nearly `2x` larger truncation sensitivity than `45°`, all top-ranked candidates in those regimes are explicitly flagged as lower-confidence for post-optimization `N_m = 3` verification.

---

## Section D: Stage 1 Scouting Diagnostics & Top-10 Leaderboard

- **Total Simulation Runs:** `80`
- **Converged Points (`max_res <= 1e-3`):** `80` (`100%`)
- **Flagged / Unconverged Points (`max_res > 1e-3`, NaN, or Exception):** `0`
- **Unconverged Point Coordinates:** None (`max_res` across all 80 points: min `1.805e-13`, median `5.613e-13`, max `1.122e-11`)
- **Tier 1 Sanity Check Verification:** Ideal Dual-Band Filter = `0.9699` (target `0.970`, PASS); Flat Broadband Transmissive Plate = `0.3999` (target `0.400`, PASS)
- **Score_Tier1 Distribution:** `Min = -0.5142`, `Median = -0.4144`, `Max = -0.0327` (`Mean = -0.3211`, `Std = 0.1747`)
- **Broadband Transparency Count (`T_bg > 0.40`):** `80 / 80` (`T_bg in [0.856, 0.929]`, median `0.871`)

### Top-10 Design Leaderboard

| Rank | theta (deg) | d (nm) | max_res | T_peak_532 | lambda_peak_532 (nm) | T_peak_633 | lambda_peak_633 (nm) | T_bg | Score_Tier1 | Flags |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| 1 | 86.87 | 284.22 | `1.60e-12` | 0.951 | 532.52 | 0.971 | 618.98 | 0.868 | `-0.0327` | `LOW-CONF (theta>=80°)`, `T_bg>0.40` |
| 2 | 5.89 | 287.45 | `5.30e-13` | 0.951 | 532.52 | 0.985 | 618.11 | 0.866 | `-0.0361` | `LOW-CONF (theta<=10°)`, `T_bg>0.40` |
| 3 | 9.76 | 392.48 | `3.19e-13` | 0.998 | 530.34 | 0.967 | 618.11 | 0.869 | `-0.0363` | `LOW-CONF (theta<=10°)`, `T_bg>0.40` |
| 4 | 78.58 | 298.75 | `2.98e-13` | 0.953 | 532.52 | 0.986 | 618.11 | 0.872 | `-0.0388` | `T_bg>0.40` |
| 5 | 70.22 | 305.70 | `2.89e-13` | 0.956 | 533.40 | 0.987 | 618.11 | 0.866 | `-0.0475` | `T_bg>0.40` |
| 6 | 50.56 | 288.38 | `4.05e-13` | 0.949 | 532.52 | 0.981 | 618.11 | 0.893 | `-0.0534` | `T_bg>0.40` |
| 7 | 55.37 | 293.21 | `3.39e-13` | 0.951 | 531.21 | 0.969 | 618.11 | 0.892 | `-0.0548` | `T_bg>0.40` |
| 8 | 62.21 | 290.53 | `4.08e-13` | 0.948 | 530.34 | 0.977 | 618.11 | 0.877 | `-0.0646` | `T_bg>0.40` |
| 9 | 60.09 | 239.43 | `7.84e-13` | 0.952 | 534.71 | 0.896 | 622.48 | 0.916 | `-0.0672` | `T_bg>0.40` |
| 10 | 32.43 | 277.86 | `5.77e-13` | 0.948 | 533.40 | 0.960 | 618.11 | 0.904 | `-0.0745` | `T_bg>0.40` |

---

## Section E: Proposed Stage 2 Candidate Basins & Bounding Boxes

*(Characteristic LHS spacing over `[0°, 90°] × [200 nm, 400 nm]` for `N = 80`: `Delta_theta_eff = 10.06°`, `Delta_d_eff = 22.36 nm`; proposed `±0.75x` bounding box half-widths: `±7.55°` in `theta`, `±16.77 nm` in `d`.)*

| Basin ID | Center (theta, d) | Score_Tier1 | Min Separation (`D_norm`) | Proposed theta Window | Proposed d Window | Physical Context & Baseline Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| Basin-1 | `(86.87°, 284.22 nm)` | `-0.0327` | N/A (Global Best) | `[79.32°, 90.00°]` | `[267.45, 300.99] nm` | Primary basin; **flagged lower-confidence (`theta >= 80°`, queue for post-optimization `N_m = 3`)**; upper `theta` box clamped at `90.0°`; `C_4` mirror of Basin-2; broadband `T_bg = 0.868` |
| Basin-2 | `(5.89°, 287.45 nm)` | `-0.0361` | `0.900` | `[0.00°, 13.44°]` | `[270.68, 304.22] nm` | Spatially separated secondary basin (`C_4` mirror partner of Basin-1 near `90° - theta = 3.13°`); **flagged lower-confidence (`theta <= 10°`)**; lower `theta` box clamped at `0.0°`; broadband `T_bg = 0.866` |
| Basin-3 | `(9.76°, 392.48 nm)` | `-0.0363` | `0.527` | `[2.21°, 17.31°]` | `[375.71, 400.00] nm` | Spatially separated tertiary basin at large gap (`T_peak_532 = 0.998`); **flagged lower-confidence (`theta <= 10°`)**; upper `d` box clamped at `400.0 nm`; broadband `T_bg = 0.869` |
| Baseline | `(19.00°, 234.00 nm)` | `-0.3633` | `0.795` (to Basin-1) | N/A | N/A | Historical reference from `initial-discovery.ipynb` re-evaluated on the 301-pt grid at `N_m = 2` (`max_res = 6.35e-13`, `T_peak_532 = 0.963 @ 539.95 nm`, `T_peak_633 = 0.982 @ 618.11 nm`, `T_bg = 0.888`); outperformed by all three Stage 1 basins by `+0.33` in `Score_Tier1` |

---

## Section F: Anomalies, Risks & Open Questions for Reviewer

1. **False Positive Broadband Transparency & Strictly Negative Scores (Critical Finding):**
   - **All 80 / 80 designs (`100%`)** plus the historical baseline exhibit severe broadband out-of-band transparency (`T_bg in [0.856, 0.929]`, exceeding the `0.40` flag by `> 2x`).
   - With fixed `Si3N4` (`eps_r = 4.0`), `a = 500 nm`, `t = 145 nm`, `r = 175 nm`, the bilayer operates as a transmissive dielectric slab (`median T_total = 0.941`) with guided-mode reflection dips near `580–600 nm` and a broad reflection roll-off past `620 nm` (`mean T` falls monotonically from `0.965` at `618.1 nm` -> `0.928` at `625.1 nm` -> `0.833` at `633.0 nm` -> `0.651` at `639.9 nm`).
   - Consequently, **`0 / 80` designs** have a local transmission maximum above `625 nm`: `lambda_peak_633` is pinned near the left edge (`618.1 nm`) of `W_633`, giving `p_633 ~ 0.019–0.030`, which combined with the `-0.6 * T_bg ~ -0.52` background penalty forces every `Score_Tier1` negative (`max = -0.0327`, far below `+0.400` for a flat plate and `+0.970` for an ideal dual-band passband filter).

2. **Boundary Clamping:**
   - All three proposed Stage 2 boxes hit domain edges: Basin-1 clamps at `theta = 90.0°`, Basin-2 clamps at `theta = 0.0°`, and Basin-3 (`d = 392.48 nm`) clamps at `d = 400.0 nm`.

3. **Low-Angle / High-Angle Divergence & Confidence Flags:**
   - No unconverged clusters (`max_res > 1e-3`) appeared anywhere in `[0°, 90°]` (`max_res <= 1.12e-11` everywhere).
   - However, **all three Top-3 basins** sit in `theta <= 10°` or `theta >= 80°` and are explicitly flagged as **lower-confidence at `N_m = 2`** (to be queued for `N_m = 3` verification only after optimization finishes). The highest-scoring mid-angle candidates outside `[0°, 10°] U [80°, 90°]` are Rank #4 `(78.58°, 298.75 nm, Score = -0.0388)` and Rank #5 `(70.22°, 305.70 nm, Score = -0.0475)`.

4. **Lattice Symmetry Check (`C_4` Around `theta = 45°`):**
   - **Confirmed to machine precision:** In Phase 1 (`d = 300.0 nm`, `N_m = 2`), `max |T_total(5.0°) - T_total(85.0°)| = 1.919e-12`. Across the 80-point LHS sweep, near-mirror pairs also agree closely (e.g., `(16.04°, 342.56 nm)` vs. `(73.72°, 345.54 nm)` differ by `0.0010` in `Score_Tier1`), and Basin-1 (`86.87°, 284.22 nm`) and Basin-2 (`5.89°, 287.45 nm`) are physical `C_4` mirror equivalents.
   - **Recommendation:** Halve the unpolarized twist-angle search domain to `theta in [0.0°, 45.0°]` in subsequent stages to double sampling density at identical compute cost and prevent duplicate mirror basins.

5. **Compute Bottlenecks & Exact Solver Speedup:**
   - Stock `data_generation.simulate_spectra.simulate_design()` at `N_m = 2` ran at `3.70 s/lambda` (`~1,115 s` per 301-point spectrum, exceeding the `180 s` Phase 1 abort threshold by `6x`), with `82%` of runtime spent in 4 redundant dense `1250 × 1250` `RedhefferStar` calls per wavelength.
   - An exact algebraic bilayer Redheffer contraction in `pl-detection/stage1_scouting.py` (omitting identity vacuum `Sr`/`St` star products, folding the diagonal gap into layer 1, using `O(NM^4)` block-sparse layer contraction, and solving directly for both circular-polarization RHS vectors in `complex128`) reduced runtime by `~13.5x` (`85.7 s` serial; `~115 s` per run under 6-worker contention) while matching stock `simulate_design()` to **`max |Delta T, Delta R| <= 7.0e-15`** across `theta in {5°, 45°, 85°}`. Total Stage 1 wall-clock runtime (`33m 54s`) completed within the initial `25–45 min` projection.

### Decisions Needed From Orchestrator / Lead Researcher Before Stage 2
1. **Physics / Design-Space Go-No-Go:** Because varying `(theta, d)` alone with fixed `Si3N4` (`a = 500 nm`, `t = 145 nm`, `r = 175 nm`) yields `T_bg > 0.85` and strictly negative `Score_Tier1` everywhere, should we:
   - **(Option A — Recommended)** Expand the Stage 2 design space to also vary slab thickness `t`, hole radius `r`, lattice constant `a`, and/or higher-index slab material (`TiO2` `eps_r = 6.25` or `a-Si` `eps_r = 12.25`) to open a genuine low-transmission stopband (`T_bg < 0.20`) with dual passbands at `532 nm` and `633 nm`?
   - **(Option B)** Reformulate the objective as a dual-band **notch / reflection filter** (targeting reflection peaks / transmission dips at `532 nm` and `633 nm`, shifting the observed `580–600 nm` / `640 nm` dips via `a_nm`)?
   - **(Option C)** Proceed with Stage 2 local refinement strictly inside the proposed `(theta, d)` boxes (collapsed to `theta in [0°, 45°]` by `C_4` symmetry, and optionally swapping Basin-1/Basin-2 duplicates for a mid-angle basin such as Rank #4/5)?
2. **Domain Reduction:** Confirm halving the `theta` domain to `[0.0°, 45.0°]` for unpolarized sweeps given exact `C_4` symmetry (`1.92e-12`).

