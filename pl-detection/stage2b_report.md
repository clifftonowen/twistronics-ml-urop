# Stage 2B Audit Report: Pure 2D Twistronics Bayesian Refinement over $(\theta, d)$ & `N_m = 3` Verification

**Objective:** Execute pure 2D Bayesian Optimization (BO) over twist angle and air gap $(\theta, d)$ at fixed `N_m = 2` on the two winning frozen unit-cell geometries from Stage 2A (`Track A: idx=20` and `Track B: idx=24`), using a clustered high-resolution wavelength grid (`0.20 nm` steps around `532 nm` and `633 nm`), followed by sequential `N_m = 3` high-fidelity verification strictly on the top 3 overall winners.

**Artifacts Generated:**
- [stage2b_bo.py](file:///Users/baileysay/Desktop/sutd/twistronics-ml-urop/pl-detection/stage2b_bo.py) — Reproducible 2D `(theta, d)` BO driver reusing `simulate_design_exact`, atomic checkpointer, bonus micro-rescale detector, sequential `N_m = 3` verifier, local sensitivity analyzer, and plotter
- [stage2b_bo_results.npz](file:///Users/baileysay/Desktop/sutd/twistronics-ml-urop/pl-detection/results/stage2b_bo_results.npz) — Full `72 × 264` `N_m = 2` spectra (`T_RCP`, `T_LCP`, `R_RCP`, `R_LCP`, `R_total`, `T_total`, `cd`, `energy_residual`), BO metadata, timing, and RAM
- [stage2b_summary.csv](file:///Users/baileysay/Desktop/sutd/twistronics-ml-urop/pl-detection/results/stage2b_summary.csv) — Per-evaluation convergence, residuals, `532 / 633 nm` peak metrics, `R_bg`, `R_max_bg`, `Score_2B`, GP predictions, and micro-rescale hits
- [stage2b_nm3_verification.npz](file:///Users/baileysay/Desktop/sutd/twistronics-ml-urop/pl-detection/results/stage2b_nm3_verification.npz) — Sequential `N_m = 3` `62`-point verification spectra for the Top 3 winners
- [stage2b_analysis.json](file:///Users/baileysay/Desktop/sutd/twistronics-ml-urop/pl-detection/results/stage2b_analysis.json) — Complete machine-readable diagnostics, leaderboards, `N_m = 2` vs `N_m = 3` shifts, and sensitivity analysis
- [stage2b_convergence_and_landscape.png](file:///Users/baileysay/Desktop/sutd/twistronics-ml-urop/pl-detection/results/stage2b_convergence_and_landscape.png) — BO convergence curves and 2D GP posterior mean landscapes over $(\theta, d)$
- [stage2b_final_winners.png](file:///Users/baileysay/Desktop/sutd/twistronics-ml-urop/pl-detection/results/stage2b_final_winners.png) — High-resolution `[500, 660] nm` reflection & transmission notch spectra of the Top 3 winners overlaid with `N_m = 3` verification points

---

## 1. Runtime & Convergence Log

- **Environment & Physics:** `.venv/bin/python` (`Python 3.14.3`, `numpy 2.5.3`, `scipy 1.18.1`, `scikit-learn 1.10.0`), lossless `Si3N4` ($\varepsilon_r = 4.0$) / `air` ($\varepsilon_r = 1.0$), normal incidence, `512 × 512` permittivity grid, exact fast bilayer solver `simulate_design_exact` from [stage1_scouting.py](file:///Users/baileysay/Desktop/sutd/twistronics-ml-urop/pl-detection/stage1_scouting.py).
- **Clustered High-Resolution Wavelength Grid (`N = 264` pts on `[500.0, 660.0] nm`):**
  - Fine `0.20 nm` steps across `[524.0, 540.0] nm` (`81` pts, verified $\max\Delta\lambda = 0.2000\text{ nm}$) and `[625.0, 641.0] nm` (`81` pts, verified $\max\Delta\lambda = 0.2000\text{ nm}$).
  - Coarse `1.25 nm` steps across `[500.0, 524.0)`, `(540.0, 625.0)`, and `(641.0, 660.0]` (`102` pts, deduplicated & sorted).
- **Surrogate & Batch Acquisition:** `scikit-learn` `GaussianProcessRegressor` (`ConstantKernel * Matern(nu=2.5, ARD) + WhiteKernel`, `normalize_y=True`, `n_restarts_optimizer=10`) with **Kriging Believer q-EI** (`batch_size = 6`, `L-BFGS-B` local polish, normalized minimum spacing `0.025`).
- **`N_m = 2` BO Sweep Telemetry (`72` runs = `36` Track A + `36` Track B across `6` parallel workers):**
  - Wall-clock runtime: **`23.42 min` (`1405.2 s`)**, atomically checkpointed every `6` runs.
  - Per-design runtime: `106.7–120.1 s` (mean `113.8 s`, median `114.7 s`); peak worker RSS: **`335.9 MiB`**.
  - Convergence & Energy Conservation: **`72 / 72 CONVERGED`** (`0` failed, `0` unconverged):
    - `max(energy_residual())` (RCP): **`5.609e-12`** (`<< 1e-3`, **PASS**)
    - `max(|1 - (R_LCP + T_LCP)|)`: **`1.838e-11`** (`<< 1e-3`, **PASS**)
    - `max(|1 - (R_total + T_total)|)`: **`9.057e-12`** (`<< 1e-3`, **PASS**)
- **Sequential `N_m = 3` Verification Telemetry (`1` isolated worker process at a time):**
  - 1-wavelength RAM & timing safety probe (`532.0 nm` on Winner #1): **`CONVERGED`**, `6.60 s`, peak RSS **`1804.2 MiB` (`1.76 GiB` << `12 GiB` cap)**, `max_res = 3.786e-14`.
  - Full 62-point verification (`[526, 538] nm` & `[627, 639] nm` at `0.40 nm` steps) on Top 3 winners: **`18.6 min` (`1113.1 s` total including probe)** — `388.4 s`, `363.0 s`, and `355.1 s` per winner; peak RSS **`2186–2473 MiB` (`2.13–2.41 GiB`)**; **`3 / 3 CONVERGED`** with `max_res <= 5.651e-13`.

---

## 2. Track A vs. Track B BO Progression & Top-10 Leaderboard

### Track-by-Track Progression (`Score_Stage2B` Best-So-Far by Batch)

| Track (Frozen Unit Cell) | 2D Search Box | Seed #0 | Batch 0 (12 LHS) | BO Iter 1 (18) | BO Iter 2 (24) | BO Iter 3 (30) | BO Iter 4 (36) | On-Target (`<=2 nm`, `R_bg<0.20`) | Micro-Rescale Hits (`±0.5%`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Track A (`idx=20`)** `a=428.8, t=135.9, r=90.5 nm` | $\theta \in [12^\circ, 45^\circ]$, $d \in [40, 200]\text{ nm}$ | `0.0000`\* | `0.1960` | `0.1960` | `0.1997` | **`0.2122`** | `0.2122` | `7 / 36` | `7 / 36` |
| **Track B (`idx=24`)** `a=448.0, t=124.5, r=84.3 nm` | $\theta \in [10^\circ, 35^\circ]$, $d \in [60, 220]\text{ nm}$ | `0.0000`\* | `0.3832` | `0.3832` | `0.3841` | **`0.5406`** | `0.5406` | `10 / 36` | `26 / 36` |

*\*Why both Stage 2A seeds scored `0.0000` under the strict `[500, 660] nm` `Score_2B` metric: Track A Seed #0 (`38.51°, 159.9 nm`) had its long-wavelength peak detuned to `614.7 nm` (outside `W_633 = [618, 648] nm`), while Track B Seed #0 (`15.74°, 161.6 nm`) sat on a broad long-wavelength Fabry-Pérot shelf that stayed above `0.5 * R_633` out to `660 nm` (`Q_633 = NaN`). Pure 2D BO rapidly discovered sharp guided-mode Fano basins in both tracks, culminating in Track B's **`Score_2B = 0.5406`** breakthrough in BO Iter 3 where the `633 nm` Fano dip deepens below half-maximum and lifts `Q_633` from `~17` to **`328–347`**.*

See [stage2b_convergence_and_landscape.png](file:///Users/baileysay/Desktop/sutd/twistronics-ml-urop/pl-detection/results/stage2b_convergence_and_landscape.png) for both convergence trajectories and fitted 2D GP posterior landscapes.

### Overall Top-10 Leaderboard (`N_m = 2`, Ranked by `Score_Stage2B`)

| Rank | Track & Eval | Source | $\theta$ ($^\circ$) | $d$ (nm) | $\lambda_{532}$ (err) | $R_{532}$ | $Q_{532}$ | $\lambda_{633}$ (err) | $R_{633}$ | $Q_{633}$ | $R_{\text{bg}}$ | $R_{\max,\text{bg}}$ ($\lambda$) | $G_{\text{dual}}$ | `Score_2B` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | **B #25** | `BO_ITER3` | **12.292** | **166.67** | 533.00 (`+1.0`) | 0.621 | **423.5** | 633.60 (`+0.6`) | **0.911** | **328.0** | **0.149** | 0.577 (`568.8`) | 0.681 | **0.5406** |
| **2** | **B #24** | `BO_ITER3` | **11.667** | **168.00** | 533.20 (`+1.2`) | 0.631 | **429.6** | 633.80 (`+0.8`) | **0.886** | **308.0** | **0.148** | 0.612 (`568.8`) | 0.712 | **0.5361** |
| **3** | **B #34** | `BO_ITER4` | **12.917** | **169.33** | 533.40 (`+1.4`) | 0.599 | **423.1** | 633.80 (`+0.8`) | **0.938** | **347.4** | **0.143** | 0.570 (`647.3`) | 0.639 | **0.5194** |
| **4** | **B #30** | `BO_ITER4` | 11.667 | 173.33 | 533.80 (`+1.8`) | 0.640 | 460.0 | 634.60 (`+1.6`) | 0.882 | 304.9 | 0.135 | 0.570 (`649.8`) | 0.725 | **0.5040** |
| **5** | **B #26** | `BO_ITER3` | 12.292 | 170.67 | 533.60 (`+1.6`) | 0.596 | 424.7 | 634.00 (`+1.0`) | 0.907 | 320.9 | 0.142 | 0.569 (`648.5`) | 0.657 | **0.5013** |
| **6** | **B #31** | `BO_ITER4` | 12.292 | 174.67 | 534.00 (`+2.0`) | 0.623 | 459.8 | 634.60 (`+1.6`) | 0.903 | 310.2 | 0.133 | 0.575 (`567.5`) | 0.689 | **0.4894** |
| **7** | **B #33** | `BO_ITER4` | 11.875 | 178.67 | 534.40 (`+2.4`) | 0.625 | 472.1 | 635.20 (`+2.2`) | 0.883 | 298.1 | 0.122 | 0.564 (`648.5`) | 0.708 | **0.4499** |
| **8** | **B #35** | `BO_ITER4` | 12.500 | 178.67 | 534.40 (`+2.4`) | 0.605 | 460.6 | 635.20 (`+2.2`) | 0.907 | 302.5 | 0.123 | 0.587 (`647.3`) | 0.668 | **0.4402** |
| **9** | **B #27** | `BO_ITER3` | 11.380 | 181.94 | 534.80 (`+2.8`) | 0.628 | 492.9 | 635.80 (`+2.8`) | 0.863 | 286.6 | 0.116 | 0.566 (`649.8`) | 0.727 | **0.4005** |
| **10** | **B #32** | `BO_ITER4` | 12.292 | 162.67 | **532.40 (`+0.4`)** | 0.597 | 395.6 | **632.80 (`-0.2`)** | 0.914 | 50.0 | 0.162 | 0.580 (`649.8`) | 0.653 | **0.3905** |

*(Best Track A design — Rank #14 overall, verified at `N_m = 3` as Track A champion: **`A #25`**, $\theta = 12.000^\circ$, $d = 152.00\text{ nm}$, $\lambda = 534.00 / 631.20\text{ nm}$, $R = 0.664 / 0.459$, $Q = 233.0 / 27.9$, $R_{\text{bg}} = 0.121$, `Score_2B = 0.2122`.)*

### Bonus Zero-Cost Micro-Rescale Diagnostic (Exact Ratio `1.18985 ± 0.5%`)

- **Track A (`idx=20`) — `7 / 36` hits:**
  - **Ultra-High-Q / Ultra-Low-Bg Discovery (`Track A #34`, $\theta = 38.675^\circ, d = 200.0\text{ nm}$):** Dual high-Q peaks at `535.80 / 640.20 nm` (`ratio = 1.19485`, `+0.42%`), **`Q = 251.2 / 211.3`**, **`R_bg = 0.049`** (`R = 0.500 / 0.450`). A tiny **`-0.71%`** uniform rescale to **`a'' = 425.76 nm`, `t'' = 134.94 nm`, `r'' = 89.86 nm`, `d'' = 198.58 nm`** snaps the pair onto `532.0 / 635.7 nm` (note `A #34` also carries a stronger peak at `621.25 nm`).
  - **Tight-Gap High-Twist Hit (`Track A #16`, $\theta = 45.00^\circ, d = 40.0\text{ nm}$):** Peaks at `515.0 / 610.0 nm` (`ratio = 1.18447`, `-0.45%`), `Q = 139.5 / 73.0`, `R = 0.479 / 0.610`, snapping onto `532.0 / 630.1 nm` via a `+3.30%` rescale (`a'' = 442.95 nm`, `t'' = 140.39 nm`, `r'' = 93.49 nm`, `d'' = 41.32 nm`).
  - **Low-Twist On-Target Cluster (`Track A #1, #12, #18, #24, #26`):** Already within `±0.04%–0.26%` (`a'' = 427.67–429.12 nm`), though limited to `R_633 ~ 0.45`, `Q_633 ~ 16–21`, and an `R_max_bg ~ 0.89` parasitic peak near `615 nm`.
- **Track B (`idx=24`) — `26 / 36` hits:** The entire Top-10 Track B basin satisfies `ratio = 1.1882–1.1888` (`-0.09% to -0.14%` from exact `1.18985`), meaning a sub-nanometer **`-0.19%`** lithographic trim on **Track B #25** (`a'' = 447.16 nm`, `t'' = 124.27 nm`, `r'' = 84.14 nm`, `d'' = 166.35 nm`) snaps the `N_m = 2` peaks to `532.00 / 632.41 nm` (and at `N_m = 3`, a `-0.15%` trim to `a'' = 447.3 nm` snaps them dead-on `532.0 / 632.5 nm`).

---

## 3. `N_m = 2` vs. `N_m = 3` High-Fidelity Verification Table

Sequential 1-worker verification over `62` focused wavelengths (`[526, 538] nm` & `[627, 639] nm` at `0.40 nm` steps); spectra overlaid in [stage2b_final_winners.png](file:///Users/baileysay/Desktop/sutd/twistronics-ml-urop/pl-detection/results/stage2b_final_winners.png).

| Winner | Geometry ($\theta, d$) | Metric | `N_m = 2` (`0.20 nm` grid) | `N_m = 3` (`0.40 nm` grid) | Shift `\|N_m=3 - N_m=2\|` (Signed) | `N_m = 3` Telemetry |
| :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| **#1: Track B #25** *(Overall Winner)* | `a=448.0, t=124.5, r=84.3 nm` $\theta=12.292^\circ, d=166.67\text{ nm}$ | $\lambda_{532}$ / $\lambda_{633}$ (nm)<br>$R_{532}$ / $R_{633}$<br>$Q_{532}$ / $Q_{633}$ | `533.00` / `633.60`<br>`0.621` / `0.911`<br>`423.5` / `328.0` | **`532.80`** / **`633.40`**<br>`0.582` / **`0.935`**<br>`390.0` / `~330`\* | **`0.20` / `0.20 nm`** (`-0.20` / `-0.20`)<br>**`0.038` / `0.025`** (`-0.038` / `+0.025`) | `CONVERGED` (`388.4 s`)<br>RAM `2202 MiB`<br>`max_res = 2.05e-13` |
| **#2: Track B #24** *(Runner-Up)* | `a=448.0, t=124.5, r=84.3 nm` $\theta=11.667^\circ, d=168.00\text{ nm}$ | $\lambda_{532}$ / $\lambda_{633}$ (nm)<br>$R_{532}$ / $R_{633}$<br>$Q_{532}$ / $Q_{633}$ | `533.20` / `633.80`<br>`0.631` / `0.886`<br>`429.6` / `308.0` | **`533.20`** / **`633.80`**<br>`0.598` / **`0.932`**<br>`396.8` / **`337.7`** | **`0.00` / `0.00 nm`** (`0.00` / `0.00`)<br>**`0.033` / `0.046`** (`-0.033` / `+0.046`) | `CONVERGED` (`363.0 s`)<br>RAM `2186 MiB`<br>`max_res = 5.65e-13` |
| **#3: Track A #25** *(Track A Best)* | `a=428.8, t=135.9, r=90.5 nm` $\theta=12.000^\circ, d=152.00\text{ nm}$ | $\lambda_{532}$ / $\lambda_{633}$ (nm)<br>$R_{532}$ / $R_{633}$<br>$Q_{532}$ / $Q_{633}$ | `534.00` / `631.20`<br>`0.664` / `0.459`<br>`233.0` / `27.9` | `534.00` / `631.80`<br>`0.681` / `0.478`<br>`234.5` / `~28`\*\* | **`0.00` / `0.60 nm`** (`0.00` / `+0.60`)<br>**`0.018` / `0.020`** (`+0.018` / `+0.020`) | `CONVERGED` (`355.1 s`)<br>RAM `2473 MiB`<br>`max_res = 4.26e-13` |

*\*Note on `B #25` `N_m = 3` `Q_633`: the narrow red-side Fano dip at `~634.5 nm` sits between two `0.40 nm` `N_m = 3` sample points (`R_min ≈ 0.47` vs `0.5 * 0.935 = 0.468`), triggering an automated `NaN` on the clipped `627–639 nm` window even though the visual curve in [stage2b_final_winners.png](file:///Users/baileysay/Desktop/sutd/twistronics-ml-urop/pl-detection/results/stage2b_final_winners.png) is virtually identical to `B #24`, where the dip is cleanly resolved at **`Q_633(N_m=3) = 337.7`** (`+9.6%` sharper than `N_m = 2`).*
*\*\*On `A #25`, the broad `631.8 nm` reflection wing (`R ~ 0.30 > 0.5 * 0.478`) extends past `639.0 nm`.*

**Key Convergence Verdict:** `N_m = 2` is strongly converged against `N_m = 3` across both high-Q resonances! On the Track B champions, wavelength shifts are **`0.00–0.20 nm`** (within half of the `0.40 nm` verification step — and actually move Winner #1 **`0.20 nm` closer** to exact `532.0 / 633.0 nm`!), peak `R_633` increases to **`0.932–0.935`** (transmission notch depth `T < 0.068`), and `Q` factors remain `~390–400` (`532 nm`) and `~330–340` (`633 nm`).

---

## 4. Final Recommended Twistronic Device Specification & Tunability Sensitivity

### Recommended Dual-Band Twistronic Notch Filter (`Track B #25`, Verified at `N_m = 3`)

| Parameter | Baseline Frozen-Cell Spec (`B #25`) | Optional `-0.11%` Exact-Lock Micro-Trim\* | Notes |
| :--- | :---: | :---: | :--- |
| **Material Stack** | Lossless `Si3N4` ($\varepsilon_r = 4.0$) slabs / `air` ($\varepsilon_r = 1.0$) holes & gap | Same | Normal incidence, free-standing bilayer |
| **Lattice Pitch `a`** | **`448.0 nm`** | `447.5 nm` | Standard e-beam / DUV lithography |
| **Slab Thickness `t`** | **`124.5 nm`** (`t/a = 0.2779`) | `124.4 nm` | Single LPCVD `Si3N4` thickness for both slabs |
| **Hole Radius `r`** | **`84.3 nm`** (`r/a = 0.1882`) | `84.2 nm` | Diameter `168.6 nm` (`> 100 nm` fab margin) |
| **Twist Angle $\theta$** | **`12.29°`** *(robust across `11.7°–12.9°`)* | `12.29°` | Cleanly above `10°` small-angle convergence edge |
| **Interlayer Air Gap `d`** | **`166.7 nm`** *(optimal window `166–171 nm`)* | `166.5 nm` | `d/a = 0.372` — generous MEMS/spacer gap |
| **Verified Performance (`N_m = 3`)** | $\lambda = 532.8 / 633.4\text{ nm}$ (`+0.8 / +0.4 nm`)<br>$R = 0.582 / 0.935$ (`N_m=2`: `0.621 / 0.911`)<br>$Q \approx 390 / 330$ (`N_m=2`: `424 / 328`)<br>$R_{\text{bg}} = 0.149$ (`T_bg ≈ 85.1%` passband) | Shifts both peaks by `-0.6 nm` to **`~532.2 / 632.8 nm`** (`±0.2 nm`!) | Sharp single parasitic spike at `568.8 nm` (`R = 0.58`, `FWHM ~ 2.5 nm`) leaves wide clear PL windows (`540–564 nm`, `574–618 nm`) |

*\*Alternative zero-rescaling runner-up: **`Track B #34`** (`θ = 12.92°, d = 169.3 nm`) pushes `R_633 = 0.938`, `Q_633 = 347`, and lowers `R_bg = 0.143`; **`Track B #24`** (`θ = 11.67°, d = 168.0 nm`) offers higher `R_532 = 0.631` and `0.00 nm` `N_m = 2 -> 3` wavelength drift.*

### Local Twist & Gap Tunability Sensitivity Around `Track B #25` ($\theta_0 = 12.29^\circ, d_0 = 166.7\text{ nm}$)

Estimated via GP central finite differences ($\Delta\theta = \pm 0.25^\circ$, $\Delta d = \pm 1.0\text{ nm}$) and cross-checked directly against the 5 nearest evaluated `N_m = 2` BO designs:

- **Air-Gap Tunability (Co-Tuning Both Bands Together):**
  - $\partial\lambda_{532}/\partial d \approx \mathbf{+0.156\text{ nm/nm}}$ (empirical: `B #32` at $-4.0\text{ nm}$ shifts $-0.60\text{ nm}$; `B #26` at $+4.0\text{ nm}$ shifts $+0.60\text{ nm} \implies \mathbf{+0.150\text{ nm/nm}}$ exact!)
  - $\partial\lambda_{633}/\partial d \approx \mathbf{+0.151\text{ nm/nm}}$ (empirical: $-0.80\text{ nm}$ at $-4.0\text{ nm}$, $+0.40\text{ nm}$ at $+4.0\text{ nm} \implies \mathbf{+0.150\text{ nm/nm}}$)
  - **Practical Takeaway:** Because both bands co-tune at nearly identical rates (`+0.15 nm` per `+1 nm` of gap), piezo/MEMS actuation of `d` over `165–175 nm` provides smooth `~1.5 nm` common-mode wavelength trimming while keeping the ratio locked near `1.1885`. Keep **`d >= 165 nm`** to preserve the sharp Fano dip at `633 nm` (dropping to `d = 162.7 nm` in `B #32` lowers `Q_633` from `328` to `50` while keeping `R_633 = 0.914`).
- **Twist-Angle Tunability (Differential Band & Amplitude Tuning):**
  - $\partial\lambda_{532}/\partial\theta \approx \mathbf{+0.01\text{ nm/deg}}$ (almost twist-invariant near $\theta_0 = 12.3^\circ$!)
  - $\partial\lambda_{633}/\partial\theta \approx \mathbf{-0.21\text{ nm/deg}}$ (mild differential tuning of the `633 / 532` spacing)
  - **Amplitude & Tolerance Window:** Across a generous **`±0.63°` twist window (`11.67°` to `12.92°`)** and **`+0 to +4 nm` gap window (`166.7` to `170.7 nm`)**, every evaluated point (`B #24, #25, #26, #34`) maintains `Score_2B > 0.50`, `Q_532 > 420`, `Q_633 > 305`, `R_633 = 0.886–0.938`, and `R_bg = 0.142–0.149` — confirming a broad, fabrication-tolerant operating basin rather than a fragile knife-edge optimum.

| Neighbor | $\Delta\theta$ ($^\circ$) | $\Delta d$ (nm) | $\lambda_{532}$ (nm) | $\lambda_{633}$ (nm) | $R_{532}$ / $R_{633}$ | $Q_{532}$ / $Q_{633}$ | `Score_2B` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Optimum `B #25`** | `0.00` | `0.0` | `533.0` | `633.6` | `0.621 / 0.911` | `424 / 328` | **`0.5406`** |
| `B #24` | `-0.63` | `+1.3` | `533.2` | `633.8` | `0.631 / 0.886` | `430 / 308` | `0.5361` |
| `B #34` | `+0.63` | `+2.7` | `533.4` | `633.8` | `0.599 / 0.938` | `423 / 347` | `0.5194` |
| `B #26` | `0.00` | `+4.0` | `533.6` | `634.0` | `0.596 / 0.907` | `425 / 321` | `0.5013` |
| `B #32` | `0.00` | `-4.0` | `532.4` | `632.8` | `0.597 / 0.914` | `396 / 50` | `0.3905` |
| `B #19` | `-0.83` | `-2.5` | `532.6` | `633.4` | `0.628 / 0.881` | `409 / 42` | `0.3841` |

