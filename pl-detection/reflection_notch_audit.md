# Stage 1 Zero-Cost Post-Processing Audit: Dual-Band Reflection Bandpass / Transmission Notch Evaluation

**Dataset:** `pl-detection/results/stage1_scouting_results.npz` (`N = 80`, `N_m = 2`) & `pl-detection/results/baseline_19deg_234nm.npz`
**Geometry:** Fixed `Si3N4` (`eps_r = 4.0`, lossless, non-dispersive), `a = 500.0 nm`, `t = 145.0 nm`, `r = 175.0 nm`, `301` uniform wavelengths in `[512.0, 643.0] nm`
**New RCWA4D Simulations Run:** `0` (pure NumPy/SciPy post-processing)
**Diagnostic Plots:** `pl-detection/results/reflection_audit_direct.png`, `pl-detection/results/reflection_audit_peaks.png`

---

## 1. Unpolarized Reflection & Energy Conservation Verification

- **Conservation Check (`max |R_total + T_total - 1.0| < 1e-3`):**
  - 80 LHS designs: **`9.504e-12`** (**PASS**)
  - Historical baseline (`19.0°, 234.0 nm`): **`4.217e-13`** (**PASS**)
- **Out-of-Band Reflection Background `R_bg` Distribution (`W_bg = [512, 517) U (547, 618) nm`, `N = 80`):**
  - `Min = 0.0708`, `Median = 0.1286`, `Max = 0.1441` (baseline `R_bg = 0.1116`).
  - **Key Contrast vs. Transmission Mode:** Unlike transmission (`T_bg in [0.856, 0.929]`), the reflection background is naturally dark (`R_bg < 0.15` across all 80 designs), confirming the `Si3N4` slab physically favors **reflection bandpass / transmission notch** operation over transmission passband operation.

---

## 2. Analysis A — Direct 532 nm / 633 nm Reflection/Notch Score (Fixed `a = 500 nm`)

Applying the exact Phase 3 `Score_Tier1` formula to `R_total(lambda)` (`W_532 = [517, 547] nm`, `W_633 = [618, 643] nm`, `sigma = 7.5 nm`, `beta = 0.6`, dual-band gate `G_dual`, folded twist `theta_eq = min(theta, 90° - theta)`):

- **`Score_Tier1_R` Distribution (`N = 80`):** `Min = -0.0543`, `Median = -0.0192`, `Max = +0.0476`
- **Historical Baseline (`theta = 19.0°`, `theta_eq = 19.0°`, `d = 234.0 nm`):** `R_peak_532 = 0.117 @ 517.24 nm`, `R_peak_633 = 0.805 @ 643.00 nm`, `R_bg = 0.112`, `Score_Tier1_R = +0.0013`

### Top-10 Direct Reflection Leaderboard

| Rank | theta (deg) | theta_eq (deg) | d (nm) | R_peak_532 | lam_532 (nm) | R_peak_633 | lam_633 (nm) | R_bg | Score_Tier1_R | Flags |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| 1 | 52.54 | 37.46 | 201.12 | 0.139 | 517.24 | 0.558 | 639.51 | 0.095 | `+0.0476` | `WEAK-532` |
| 2 | 72.41 | 17.59 | 206.32 | 0.105 | 517.24 | 0.801 | 640.38 | 0.122 | `+0.0454` | `WEAK-532` |
| 3 | 44.23 | 44.23 | 215.59 | 0.138 | 517.24 | 0.639 | 641.25 | 0.107 | `+0.0198` | `WEAK-532` |
| 4 | 11.09 | 11.09 | 218.42 | 0.110 | 517.24 | 0.633 | 641.69 | 0.116 | `+0.0082` | `WEAK-532` |
| 5 | 30.65 | 30.65 | 204.65 | 0.120 | 523.35 | 0.573 | 643.00 | 0.086 | `+0.0076` | `633-EDGE`, `WEAK-532` |
| 6 | 76.75 | 13.25 | 224.51 | 0.112 | 517.24 | 0.723 | 642.13 | 0.120 | `+0.0065` | `WEAK-532` |
| 7 | 81.61 | 8.39 | 256.48 | 0.115 | 517.24 | 0.601 | 641.69 | 0.117 | `+0.0055` | `LOW-CONF`, `WEAK-532` |
| 8 | 66.75 | 23.25 | 229.13 | 0.109 | 517.24 | 0.837 | 643.00 | 0.105 | `+0.0049` | `633-EDGE`, `WEAK-532` |
| 9 | 25.24 | 25.24 | 214.24 | 0.095 | 517.24 | 0.809 | 643.00 | 0.102 | `+0.0045` | `633-EDGE`, `WEAK-532` |
| 10 | 54.78 | 35.22 | 237.44 | 0.132 | 517.24 | 0.555 | 643.00 | 0.071 | `+0.0036` | `633-EDGE`, `WEAK-532` |

**Takeaway (Analysis A):** At fixed `a = 500 nm`, direct 532/633 nm reflection filtering fails (`max Score_Tier1_R = +0.0476`) solely because **no guided-mode reflection resonance exists inside `W_532 = [517, 547] nm`** (`max R_total` across all 80 designs inside `W_532` is `0.1413`). Meanwhile, `W_633` shows strong reflection (`R` up to `0.837`) climbing right into the `643.0 nm` grid edge.

---

## 3. Analysis B — Scale-Invariance Dual-Peak Scan (Target Ratio `633 / 532 = 1.18985`)

Peak detection via `scipy.signal.find_peaks(R_total, height=0.45, prominence=0.20, distance=5)` across all 80 designs:

- **Matching Dual-Peak Pairs within `±3%` of `1.18985` (`[1.154, 1.226]`):** **`0` pairs** (also **`0` pairs** even if thresholds are relaxed to `height >= 0.20, prominence >= 0.10`, or if boundary-padded `643 nm` edge maxima are included).
- **Interior Peak Count Breakdown Across the 80 Designs (`height >= 0.45, prominence >= 0.20`):**
  - `0` interior peaks: `7 / 80` designs
  - `1` strong interior peak: `37 / 80` designs
  - `2` strong interior peaks (coupled bilayer doublet): `35 / 80` designs
  - `>= 3` interior peaks: `1 / 80` designs
  - **Total detected interior peaks:** `110` peaks (`height in [0.451, 0.961]`, median `0.681`; sharp `Q in [85.8, 283.1]`, median `130.4`).
- **Critical Spectral-Window Diagnosis (`512–643 nm` Blind Spot):**
  - For a `1.18985x` partner peak `lam_2` to fall inside `643.0 nm`, the first peak MUST satisfy `lam_1 <= 643.0 / 1.18985 = 540.40 nm`.
  - **0 / 110** interior peaks lie in `[512.0, 540.4] nm` (`max R_total` in `[512.0, 540.4] nm` across all 80 designs is `0.3007` at the left endpoint `512.0 nm`).
  - **110 / 110** interior peaks (`73 / 80` designs) lie in **`[576.19, 606.32] nm`** (`f_tilde = a / lambda in [0.825, 0.868]`). Their `1.18985x` scale-invariant partner would land at **`685.6–721.4 nm`** (`f_tilde in [0.693, 0.730]`) — **43–78 nm past the `643.0 nm` Stage 1 cutoff**.
  - **Strong Near-Edge Activity:** `39 / 80` designs reach `R >= 0.45` in `[638, 643] nm` (`33 / 80` are still monotonically rising at `643.0 nm`, up to `R = 0.837`), indicating a second guided-mode reflection band sits just beyond `643 nm`!
- **Observed Peak Ratios Inside the Existing `512–643 nm` Window:**
  - **Interior coupled doublets (`38` pairs across `36` designs):** All ratios sit in **`[1.0067, 1.0508]`** (median `1.0243`), too closely spaced for `1.190` (widest split: `idx=38`, `theta_eq = 6.96°`, `d = 208.35 nm`, `576.2 nm` & `605.4 nm`, ratio `1.0508`).
  - **Interior peak vs. right-edge `[638, 643] nm` peak (`49` pairs):** Ratios reach **`1.0562–1.1160`** (median `1.0839`), truncated at `643 nm` before the longer-wavelength mode finishes peaking.

### Reference: Strongest Observed Reflection Peaks (for Wide-Band Scouting Alignment)
| Design idx | theta_eq (deg) | d (nm) | lam_1 (nm) | R_1 | Q_1 (FWHM) | Scale `s = 532/lam_1` | Required `lam_2` at `a=500` | Scaled `a'` (nm) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 49 | 34.74 | 376.99 | 592.35 | 0.961 | 100.6 (5.89 nm) | 0.8981 | 704.8 nm *(outside grid)* | 449.1 |
| 16 | 35.68 | 399.07 | 592.35 | 0.958 | 112.4 (5.27 nm) | 0.8981 | 704.8 nm *(outside grid)* | 449.1 |
| 14 | 29.14 | 365.79 | 591.04 | 0.955 | 101.3 (5.84 nm) | 0.9001 | 703.2 nm *(outside grid)* | 450.1 |
| 68 | 28.16 | 383.25 | 591.04 | 0.953 | 137.9 (4.29 nm) | 0.9001 | 703.2 nm *(outside grid)* | 450.1 |
| 45 | 36.26 | 380.76 | 592.35 | 0.951 | 100.7 (5.88 nm) | 0.8981 | 704.8 nm *(outside grid)* | 449.1 |

---

## Executive Recommendation for Stage 2 Setup

1. **Reflection/Notch Mode Is Physically Viable (`R_bg ~ 0.13`, `R_peak` up to `0.961`, `Q ~ 100–280`)**, whereas Transmission Passband Mode is blocked by `T_bg ~ 0.87`.
2. **Why `0` Scale-Invariant Pairs Were Caught Here:** The Stage 1 `[512, 643] nm` window (`span ratio = 1.256`) was **too narrow** to simultaneously observe the `576–606 nm` reflection mode (`f_tilde ~ 0.83–0.87`) AND its `1.19x` partner at `685–721 nm` (`f_tilde ~ 0.69–0.73`), even though `39 / 80` designs are already climbing into a second reflection band right at `638–643 nm`!
3. **Recommended Next Step (Before Full Stage 2):** Run a **wide-band frequency scan** (`f_tilde in [0.55, 1.00]`, i.e., `lambda in [500, 910] nm` at `a = 500 nm`, over `theta in [0°, 45°]` exploiting exact `C_4` symmetry) — optionally alongside testing `t/a` and `r/a` — to capture BOTH the `~590 nm` and `~680–720 nm` reflection resonances simultaneously and immediately identify `lam_2 / lam_1 = 1.18985` scale-invariant dual-band notch designs (`a' ~ 450 nm`).

