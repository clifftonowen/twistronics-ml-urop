# Stage 2A Audit Report: 4D Scale-Invariant Dual-Band Reflection/Notch Scouting Sweep (`N = 60`, `N_m = 2`)

**Objective:** Scout 60 dimensionless twisted-bilayer photonic-crystal slab geometries `(theta, d/a, t/a, r/a)` via 4D optimized Latin Hypercube Sampling at fixed `N_m = 2`, identify scale-invariant dual-band reflection/notch peak pairs near `633 / 532 = 1.18985`, and nominate 2–3 distinct unit-cell geometries `(a', t', r')` to freeze for Stage 2B pure 2D `(theta, d)` Bayesian refinement.

**Artifacts Generated:**
- [stage2a_scouting.py](file:///Users/baileysay/Desktop/sutd/twistronics-ml-urop/pl-detection/stage2a_scouting.py) — Reproducible 4D LHS driver, 6-worker RCWA4D runner, checkpointer, scorer, and plotter
- [stage2a_4d_scouting.npz](file:///Users/baileysay/Desktop/sutd/twistronics-ml-urop/pl-detection/results/stage2a_4d_scouting.npz) — Raw `60 × 250` spectra (`f_tilde`, `T_RCP`, `T_LCP`, `R_RCP`, `R_LCP`, `R_total`, `T_total`, `cd`, `energy_residual`), timing, RAM, and metadata
- [stage2a_summary.csv](file:///Users/baileysay/Desktop/sutd/twistronics-ml-urop/pl-detection/results/stage2a_summary.csv) — Per-design convergence, residuals, peak counts, best qualifying pair metrics, physical scaled dimensions, score, and flags
- [stage2a_analysis.json](file:///Users/baileysay/Desktop/sutd/twistronics-ml-urop/pl-detection/results/stage2a_analysis.json) — Full machine-readable diagnostics and ranked candidate tables
- [stage2a_top6_spectra.png](file:///Users/baileysay/Desktop/sutd/twistronics-ml-urop/pl-detection/results/stage2a_top6_spectra.png) — Rescaled `[500, 660] nm` reflection spectra of the Top-6 candidates

---

## 1. Environment, Runtime & Convergence Check

- **Runtime Environment:** `macOS-26.4.1-arm64`, `.venv/bin/python` (`Python 3.14.3`, `numpy 2.5.3`, `scipy 1.18.1`), `6` parallel worker processes (`OMP/OPENBLAS/MKL/VECLIB/NUMEXPR_NUM_THREADS=1`).
- **Solver & Physics:** Exact fast bilayer solver (`simulate_design_exact` from [stage1_scouting.py](file:///Users/baileysay/Desktop/sutd/twistronics-ml-urop/pl-detection/stage1_scouting.py)), lossless non-dispersive `Si3N4` ($\varepsilon_r = 4.0$) with `air` holes and gap ($\varepsilon_r = 1.0$), normal incidence, `512 × 512` permittivity grid, fixed **`N_m = 2`** (`N_m = 3` not run).
- **Sampling & Frequency Grid:** `scipy.stats.qmc.LatinHypercube(d=4, optimization="random-cd", seed=42)` with `n = 60` across `theta_deg in [10.0, 45.0]`, `d/a in [0.05, 0.45]`, `t/a in [0.16, 0.32]`, `r/a in [0.18, 0.38]`; simulated at dimensionless `a = 1.0` over **`250` uniform normalized frequency points** `f_tilde in [0.60, 0.90]` ($\Delta\tilde{f} = 0.001205$).
- **Wall-Clock & Resource Telemetry:**
  - Total wall-clock runtime: **`17.62 min` (`1057.1 s`)** across 6 workers (checkpointed atomically every 4 runs).
  - Per-design runtime: `99.2–112.5 s` (mean `104.9 s`, median `104.3 s`); peak worker RSS: `280.0 MiB`.
- **Convergence & Energy Conservation (`60 / 60 CONVERGED`, `0` failed, `0` unconverged):**
  - `max(energy_residual())` (RCP `|1 - (R_RCP + T_RCP)|`) across all `60 × 250 = 15,000` solves: **`2.483e-11`** (`<< 1e-3`, **PASS**)
  - `max(|1 - (R_LCP + T_LCP)|)`: **`4.075e-11`** (`<< 1e-3`, **PASS**)
  - `max(|1 - (R_total + T_total)|)`: **`8.447e-12`** (`<< 1e-3`, **PASS**)

---

## 2. Pair-Ratio & `Q`-Factor Diagnostics

Peak detection via `scipy.signal.find_peaks(R_total, height=0.50, prominence=0.25, distance=3)` on `R_total(f_tilde) = 0.5 * (R_RCP + R_LCP)`:

- **Peak-Count Distribution Across `60` Designs:** `0` peaks: `7` | `1` peak: `13` | `2` peaks: `25` | `3` peaks: `10` | `4` peaks: `5` (`40 / 60` designs have $\ge 2$ peaks).
- **Closest-Pair Ratio Distribution (across `40` multi-peak designs):** `min = 1.0091`, `P25 = 1.0987`, `median = 1.1317`, `P75 = 1.1714`, `max = 1.2114`.
- **Designs Hitting `±3%` of `633 / 532 = 1.18985` (`[1.154, 1.226]`):** **`15 / 60` designs** (`25.0%`), producing **`18` total qualifying pairs** — a major leap over Stage 1's fixed `(t/a=0.29, r/a=0.35)` longwave extension, where `ratio` capped at `1.1635` (`-2.21%`) and never reached `1.18985`. Stage 2A brackets `1.18985` cleanly on both sides (`1.1548` to `1.2114`), with `idx=5` and `idx=0` at `1.1891` (`-0.38 nm`), `idx=24` at `1.1868` (`-1.65 nm`), and `idx=11` at `1.1941` (`+2.25 nm`).
- **Dual-Sharpness & Low-Background Yield (`min(Q_1, Q_2) >= 30` with `R_bg < 0.25`):**
  - **`1 / 60` designs** strictly satisfies **both** `min(Q_1, Q_2) >= 30` and `R_bg < 0.25`: **`idx=20`** (`Q_1 = 264.1`, `Q_2 = 171.8`, `R_bg = 0.059`, fab-clean, `lam_2' = 614.7 nm` / `-18.3 nm`; ranked #11 solely due to the `sigma = 7.5 nm` Gaussian detuning weight).
  - **Near-misses right on the threshold:**
    - **`idx=23`** (Rank #7): `min(Q_1, Q_2) = 42.8 >= 30` (`Q_1 = 126.0`, `Q_2 = 42.8`), `R_bg = 0.2524` (misses `< 0.25` by `+0.0024`).
    - **`idx=16`** (Rank #6): `R_bg = 0.211 < 0.25`, `min(Q_1, Q_2) = 26.0` (`Q_1 = 95.1`, `Q_2 = 26.0`, misses `>= 30` by `-4.0`).
  - Overall among the 15 hitting designs: `2` achieve `min(Q_1, Q_2) >= 30` (`idx=20, 23`), `5` achieve `R_bg < 0.25` (`idx=20, 24, 38, 16, 0`), `0` trigger any fabrication flag (`a' < 300 nm`, `d' < 20 nm`, or `r' < 50 nm`), and `4` (`idx=0, 1, 10, 37`) carry `Q_EDGE` because a broad long-wavelength reflection shelf stays above half-maximum to `f_tilde = 0.60`.

---

## 3. Top-10 Leaderboard (Unique Designs Ranked by Composite Score)

Composite score formula:
$$\text{Score} = \max\!\big(0,\; \tfrac{1}{2}(R_1 + R_2) - 0.6\,R_{\text{bg}}\big)\;\exp\!\left(-\left(\frac{\lambda_{2,\text{scaled}} - 633.0}{7.5}\right)^2\right)\;\big(0.5 + 0.5\,G_{\text{dual}}\big)\;\text{clip}\!\left(\frac{\log_{10}(\max(\min(Q_1, Q_2), 1))}{\log_{10}(200)},\, 0,\, 1\right)$$

| Rank | idx | $\theta$ ($^\circ$) | $d/a$ | $t/a$ | $r/a$ | $R_1$ | $Q_1$ | $R_2$ | $Q_2$ | Ratio | $\lambda_{2,\text{scaled}}$ (err) | $R_{\text{bg}}$ | $a'$ (nm) | $t'$ (nm) | $r'$ (nm) | $d'$ (nm) | Score | Flags |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | **24** | 15.74 | 0.361 | 0.278 | 0.188 | 0.523 | 355.8 | 0.660 | 17.4 | 1.1868 | 631.4 (-1.6 nm) | **0.115** | 448.0 | 124.5 | 84.3 | 161.6 | **0.2408** | OK |
| 2 | **11** | 12.86 | 0.273 | 0.263 | 0.225 | 0.623 | 192.1 | 0.767 | 12.2 | 1.1941 | 635.3 (+2.3 nm) | 0.285 | 465.3 | 122.4 | 104.6 | 127.2 | **0.2047** | OK |
| 3 | **48** | 42.08 | 0.172 | 0.205 | 0.297 | 0.760 | 7.5 | 0.894 | 8.6 | 1.1809 | 628.2 (-4.8 nm) | 0.512 | 443.5 | 91.1 | 131.7 | 76.4 | **0.1223** | OK |
| 4 | **44** | 42.41 | 0.283 | 0.235 | 0.190 | 0.664 | 7.2 | 0.839 | 114.4 | 1.1863 | 631.1 (-1.9 nm) | 0.601 | 432.7 | 101.6 | 82.3 | 122.6 | **0.1220** | OK |
| 5 | **5** | 27.18 | 0.191 | 0.168 | 0.287 | 0.822 | 7.5 | 0.745 | 3.1 | 1.1891 | 632.6 (-0.4 nm) | 0.502 | 463.4 | 77.7 | 133.0 | 88.7 | **0.0967** | OK |
| 6 | **16** | 34.55 | 0.053 | 0.188 | 0.261 | 0.688 | 95.1 | 0.681 | 26.0 | 1.1702 | 622.5 (-10.5 nm) | **0.211** | 427.5 | 80.3 | 111.6 | 22.6 | **0.0487** | OK |
| 7 | **23** | 19.46 | 0.418 | 0.310 | 0.306 | 0.667 | 126.0 | 0.636 | **42.8** | 1.1667 | 620.7 (-12.3 nm) | 0.252 | 439.7 | 136.2 | 134.7 | 183.7 | **0.0232** | OK |
| 8 | **9** | 26.47 | 0.120 | 0.209 | 0.312 | 0.721 | 6.3 | 0.708 | 7.7 | 1.1704 | 622.7 (-10.3 nm) | 0.443 | 435.9 | 91.0 | 136.1 | 52.3 | **0.0229** | OK |
| 9 | **46** | 39.00 | 0.064 | 0.250 | 0.320 | 0.631 | 10.1 | 0.591 | 8.0 | 1.2114 | 644.5 (+11.5 nm) | 0.399 | 448.0 | 112.2 | 143.3 | 28.5 | **0.0135** | OK |
| 10 | **38** | 10.40 | 0.178 | 0.306 | 0.199 | 0.559 | 210.0 | 0.709 | 9.9 | 1.1619 | 618.1 (-14.9 nm) | **0.146** | 441.6 | 135.1 | 88.0 | 78.5 | **0.0041** | OK |

*(Notable #11 — sole `min(Q_1, Q_2) >= 30 & R_bg < 0.25` design: **`idx=20`**, $\theta=38.51^\circ$, $d/a=0.373$, $t/a=0.317$, $r/a=0.211$, $R_1=0.528$, $Q_1=264.1$, $R_2=0.610$, $Q_2=171.8$, ratio `1.1554`, $\lambda_2'=614.7\text{ nm}$ (`-18.3 nm`), **$R_{\text{bg}}=0.059$**, $a'=428.8\text{ nm}$, $t'=135.9\text{ nm}$, $r'=90.5\text{ nm}$, $d'=159.9\text{ nm}$, Score `0.0013`, `OK`.)*

Diagnostic spectra of Ranks #1–#6 are saved in [stage2a_top6_spectra.png](file:///Users/baileysay/Desktop/sutd/twistronics-ml-urop/pl-detection/results/stage2a_top6_spectra.png). Note visually that Ranks #3–#5 (`idx=48, 44, 5`) ride on high broadband Fabry-Pérot shelves (`R_bg = 0.50–0.60`, `Q_min = 3.1–7.5`) and should **not** be advanced to Stage 2B despite sitting near `1.19`, whereas `idx=24`, `idx=16`, and `idx=20` exhibit genuine low-background guided-mode resonances.

---

## 4. Recommended Candidate Unit-Cell Geometries `(a', t', r')` for Stage 2B (2D `(theta, d)` BO)

Freezing `(a', t', r')` in Stage 2B allows pure 2D Bayesian optimization over `(theta, d)` to tune evanescent mode splitting (closing `10–18 nm` detuning), lift peak reflectivity toward `R > 0.85`, and sharpen `Q_2`. Three physically distinct, 100% fabrication-clean unit-cell geometries stand out:

1. **Candidate Cell 1 — Thin-Slab, Clean-Stopband Regime (`idx=16`, Rank #6):**
   - **Frozen Unit Cell:** **`a' = 427.5 nm`, `t' = 80.3 nm`, `r' = 111.6 nm`** (`t/a = 0.188`, `r/a = 0.261`)
   - **Why Advance:** The **only** top candidate with a clean, isolated two-peak spectrum (zero parasitic mid-band peaks) whose reflection drops back to **`R < 0.08` across `648–680 nm`** (no long-wavelength Fabry-Pérot shelf). Already balanced (`R_1 = 0.688, R_2 = 0.681`, `Q_1 = 95.1, Q_2 = 26.0`, `R_bg = 0.211`) with only `-10.5 nm` (`-1.65%`) detuning.
   - **Suggested Stage 2B 2D Box:** `theta in [15.0°, 45.0°]`, `d in [20.0, 120.0] nm` (starts near `theta = 34.6°, d = 22.6 nm`; monitor `d >= 20 nm` fabrication floor).

2. **Candidate Cell 2 — Thick-Slab, Small-Hole Ultra-High-Q / Ultra-Low-Background Regime (`idx=20`, Rank #11 — sole `min(Q)>=30 & R_bg<0.25` hit):**
   - **Frozen Unit Cell:** **`a' = 428.8 nm`, `t' = 135.9 nm`, `r' = 90.5 nm`** (`t/a = 0.317`, `r/a = 0.211`)
   - **Why Advance:** Best optical selectivity in the entire 60-design sweep — **only two peaks**, **`Q_1 = 264.1`, `Q_2 = 171.8`**, and **`R_bg = 0.059`** (`< 0.01` across `500–520 nm` and `0.034` across `545–610 nm`), with generous fabrication dimensions. Its `-18.3 nm` (`-2.89%`) detuning occurs at a wide gap (`d' = 159.9 nm`, `d/a = 0.373`); reducing `d` in Stage 2B increases evanescent coupling to pull `ratio` up from `1.155` toward `1.190`. *(Note: Stage 2B should use a denser wavelength grid near `532` and `633 nm` because `Q ~ 200` peaks span only ~2.5 steps at `delta_f = 0.0012`, likely under-resolving true peak `R_1, R_2`.)*
   - **Suggested Stage 2B 2D Box:** `theta in [12.0°, 45.0°]`, `d in [40.0, 200.0] nm` (starts near `theta = 38.5°, d = 159.9 nm`).

3. **Candidate Cell 3 — On-Target Thick-Slab Regime (`idx=24`, Rank #1 Leaderboard Winner):**
   - **Frozen Unit Cell:** **`a' = 448.0 nm`, `t' = 124.5 nm`, `r' = 84.3 nm`** (`t/a = 0.278`, `r/a = 0.188`)
   - **Why Advance:** Highest Stage 2A composite score (`0.2408`) and **already locked onto target (`532.0 / 631.4 nm`, `-1.6 nm` error)** with low background (`R_bg = 0.115`) and `Q_1 = 355.8`. Lowest detuning risk for pure 2D `(theta, d)` BO; Stage 2B focuses on raising `R_1` (`0.52 -> >0.85`), sharpening `Q_2` (`17.4 -> >30`), and suppressing the `~570 nm` mid-band Fano spike.
   - **Suggested Stage 2B 2D Box:** `theta in [10.0°, 35.0°]`, `d in [60.0, 220.0] nm` (starts near `theta = 15.7°, d = 161.6 nm`).
   - *(Large-hole fabrication backup: **`idx=23`**, `a' = 439.7 nm, t' = 136.2 nm, r' = 134.7 nm`, `Q_1 = 126.0, Q_2 = 42.8, R_bg = 0.252`, if lithography requires `r' > 120 nm`.)*

---

*Stage 2A complete at fixed `N_m = 2`. Standing by for review before launching Stage 2B Bayesian refinement or any `N_m = 3` verification.*

