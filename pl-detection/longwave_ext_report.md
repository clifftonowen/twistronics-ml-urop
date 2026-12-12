# Long-Wavelength Extension Scan Report (`[643.5, 820.0] nm`, `N = 20`, `N_m = 2`)

**Objective:** Extend 20 high-confidence Stage 1 designs (`theta_eq in [10.0°, 45.0°]`) from `643.5 nm` to `820.0 nm` (`250` uniform points, `delta_lambda = 0.7088 nm`), stitch with existing `[512.0, 643.0] nm` spectra (`551` total wavelengths), and evaluate scale-invariant dual-band reflection/notch peak pairs near `633 / 532 = 1.18985`.

**Artifacts Generated:**
- `pl-detection/results/stage1_longwave_ext.npz` — Raw `20 × 250` extension spectra, residuals, timing, RAM
- `pl-detection/results/longwave_ext_analysis.json` — Full stitched peak catalog and pair metrics
- `pl-detection/results/longwave_ext_spectra.png` — Stitched `[512, 820] nm` reflection spectra of Top-6 candidates
- `pl-detection/longwave_extension.py` — Reproducible execution & analysis script

---

## 1. Execution & Convergence Diagnostics

- **Selected Designs (`20` total, deduplicated, `theta_eq in [10.0°, 45.0°]`):**
  - **Top-10 strongest `~590 nm` peak group:** `idx = 49, 16, 14, 68, 45, 34, 61, 0, 22, 19` (`theta_eq in [24.9°, 42.6°]`, `d in [333.9, 399.1] nm`)
  - **Top-10 strongest `638–643 nm` rising-edge group:** `idx = 30, 41, 31, 66, 27, 54, 18, 47, 12, 77` (`theta_eq in [13.3°, 26.8°]`, `d in [206.3, 262.8] nm`)
- **Solver & Geometry:** Exact fast bilayer solver (`simulate_design_exact`) at fixed `N_m = 2` (`N_m = 3` excluded), `a = 500.0 nm`, `t = 145.0 nm`, `r = 175.0 nm`, `Si3N4` (`eps_r = 4.0`), `air` holes/gap, `resolution = 512`.
- **Wall-Clock Runtime:** `6.04 min` across 6 parallel workers (per-design `73.9–97.5 s`, checkpointed every 4 designs).
- **Convergence & Energy Conservation (`20 / 20 CONVERGED`):**
  - `max(energy_residual)` across all 20 runs: **`5.956e-13`** (`<< 1e-3`, PASS)
  - `max(|R_total + T_total - 1.0|)` across all 20 runs: **`1.853e-13`** (`<< 1e-3`, PASS)

---

## 2. Stitched Peak-Pair Ratio Distribution (`[512.0, 820.0] nm`)

Peak detection via `scipy.signal.find_peaks(R_total, height=0.45, prominence=0.20, distance=4)`:

- **Total Distinct Peak Pairs Detected (`lam_2 > lam_1` across 20 designs):** `48` pairs
- **Pairs Within `±4%` of `633 / 532 = 1.18985` (`[1.1423, 1.2374]`):** **`7` pairs** (all from the smaller-gap `top643edge` group, `d in [206.3, 261.0] nm`, `theta_eq in [13.3°, 23.3°]`)
- **All-Pair Ratio Distribution (`48` pairs):**
  - `Min = 1.0263` | `P25 = 1.0502` | `Median = 1.1066` | `P75 = 1.1200` | **`Max = 1.1635`**
  - Note: No pair reached or exceeded `1.18985` at fixed `(t/a = 0.29, r/a = 0.35, d >= 200 nm)`; the closest ratio (`1.1635`) sits `-2.21%` below target.

---

## 3. Top-10 Closest Scale-Invariant Peak Pairs

*(Note: `R_bg` is the mean out-of-band `R_total` across the scaled filter band `[512/s, 643/s]` excluding `±15/s nm` around `lam_1` and `lam_2`; `Q_1, Q_2` are FWHM quality factors `lambda_peak / FWHM`; scaled slab thickness `t' = s * 145 nm` and hole radius `r' = s * 175 nm`.)*

| Rank | Design idx | theta_eq (deg) | d (nm) | lam_1 (nm) | R_1 | Q_1 | lam_2 (nm) | R_2 | Q_2 | Ratio (`lam_2/lam_1`) | R_bg | Scale `s` | lam_2_scaled (err vs 633 nm) | Scaled `a'` (nm) | Scaled `d'` (nm) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 66 | 17.59 | 206.32 | 579.25 | 0.625 | 108.3 | 673.98 | 0.769 | 14.0 | **1.1635** (`-2.21%`) | 0.322 | 0.9184 | 619.01 (`-13.99 nm`) | 459.2 | 189.5 |
| 2 | 12 | 13.25 | 224.51 | 580.12 | 0.737 | 132.2 | 674.69 | 0.828 | 15.0 | **1.1630** (`-2.26%`) | 0.267 | 0.9171 | 618.72 (`-14.28 nm`) | 458.5 | 205.9 |
| 3 | 77 | 13.84 | 243.77 | 581.43 | 0.726 | 145.5 | 676.11 | 0.744 | 14.3 | **1.1628** (`-2.27%`) | 0.234 | 0.9150 | 618.63 (`-14.37 nm`) | 457.5 | 223.0 |
| 4 | 27 | 17.21 | 234.89 | 581.43 | 0.683 | 130.9 | 675.40 | 0.737 | 14.1 | **1.1616** (`-2.37%`) | 0.257 | 0.9150 | 617.98 (`-15.02 nm`) | 457.5 | 214.9 |
| 5 | 41 | 20.75 | 226.07 | 581.87 | 0.641 | 119.3 | 675.40 | 0.776 | 14.5 | **1.1607** (`-2.45%`) | 0.277 | 0.9143 | 617.52 (`-15.48 nm`) | 457.1 | 206.7 |
| 6 | 54 | 20.55 | 261.03 | 584.05 | 0.715 | 144.7 | 676.82 | 0.770 | 13.7 | **1.1588** (`-2.61%`) | 0.226 | 0.9109 | 616.50 (`-16.50 nm`) | 455.4 | 237.8 |
| 7 | 30 | 23.25 | 229.13 | 583.61 | 0.575 | 112.1 | 676.11 | 0.747 | 14.6 | **1.1585** (`-2.64%`) | 0.275 | 0.9116 | 616.31 (`-16.69 nm`) | 455.8 | 208.9 |
| 8 | 45 | 36.26 | 380.76 | 592.35 | 0.951 | 100.7 | 665.47 | 0.974 | 7.1 | 1.1235 (`-5.58%`) | 0.361 | 0.8981 | 597.68 (`-35.32 nm`) | 449.1 | 342.0 |
| 9 | 77 | 13.84 | 243.77 | 602.83 | 0.630 | 175.6 | 676.11 | 0.744 | 14.3 | 1.1216 (`-5.74%`) | 0.287 | 0.8825 | 596.67 (`-36.33 nm`) | 441.3 | 215.1 |
| 10 | 22 | 42.56 | 393.05 | 592.78 | 0.867 | 94.8 | 664.77 | 0.974 | 6.5 | 1.1214 (`-5.75%`) | 0.390 | 0.8975 | 596.60 (`-36.40 nm`) | 448.7 | 352.7 |

*(Ranks 1–7 satisfy the `±4%` criterion; Ranks 8–10 are outside `±4%` and shown for completeness.)*

---

## 4. Key Physical Findings for Locking Stage 2 Geometry & Bounds

1. **The Second Band Exists — and Peaks at `656–677 nm` (Not `690–720 nm`):**
   - Extending past `643 nm` cleanly resolved the second reflection band across all 20 designs, peaking at `656–665 nm` (`R = 0.95–0.99`, very broad `Q ≈ 6.3–10.0`) for large gaps (`d ~ 334–399 nm`), and splitting into a broad double-humped band (`~643 nm` + `~675 nm`, `R = 0.74–0.85`, `Q ≈ 13–15`) for smaller gaps (`d ~ 206–263 nm`).
   - Beyond `~685–695 nm`, a sharp Fano anti-resonance drops `R_total` to `~0.03–0.15` (sitting almost directly on top of `1.19 × lam_1 ≈ 690 nm`), followed by a slow broadband Fabry-Pérot rise to `R ~ 0.55–0.65` at `820 nm`.

2. **Why Fixed `(t/a = 0.29, r/a = 0.35)` Stops `~2.2%` (`14 nm`) Short of `1.18985`:**
   - The `lam_2 / lam_1` ratio shows a clear monotonic increase as interlayer gap `d` decreases (`1.121` at `d = 393 nm` -> `1.159` at `d = 261 nm` -> **`1.1635` at `d = 206 nm`**) due to stronger evanescent coupling between the slabs, and favors moderate twist angles `theta_eq in [13°, 23°]`.
   - However, because `(t/a, r/a)` are frozen, the intrinsic mode-dispersion separation caps at `1.1635` (`-14 nm` error at `633 nm`), AND the `~643–676 nm` reflection band is **broad (`Q ~ 14`, `FWHM ~ 47 nm`)** with an extra mid-band peak near `603–606 nm`, elevating out-of-band `R_bg` to `0.23–0.32`.

3. **Concrete Stage 2 Implications (Awaiting Approval):**
   - **To close the remaining `+2.2%` (`+14 nm`) ratio gap and sharpen `Q_2`:** Stage 2 should **unlock slab thickness `t/a` and hole radius `r/a`** (e.g., `t/a in [0.18, 0.38]`, `r/a in [0.20, 0.42]`) alongside **`theta in [10°, 45°]`** (using `C_4` symmetry to halve `theta` and avoid low-confidence `<= 10°` points) and **`d/a in [0.10, 0.50]`** (allowing smaller gaps `< 200 nm` where evanescent mode splitting is strongest!), while leveraging scale invariance (`a` solved analytically post-hoc as `a' = 500 * 532 / lam_1`) to eliminate `a` as an explicit RCWA search dimension.
   - **Alternative (if strict 2D `(theta, d)` sweep is required):** Lower `d` below `200 nm` (e.g., `d in [50, 220] nm`, `theta in [10°, 30°]`) at `a' ~ 458 nm` to test if stronger near-field coupling at `d < 200 nm` pushes `lam_2 / lam_1` from `1.1635` to `1.1899` — though note `Q_2` will likely remain low (`~14`) unless `t/a` or `r/a` is tuned.

