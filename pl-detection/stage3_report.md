# Stage 3 Report: Full-Spectrum Surrogate Modeling & 4D Transfer-Learning Benchmark

**Objective:** Build, benchmark, and audit full-spectrum neural and Gaussian-process surrogates strictly on saved `N_m = 2` RCWA4D datasets (**zero new RCWA4D simulations**), quantifying (i) 4D dimensionless pretraining and zero-shot generalization, (ii) 5-fold grouped cross-validation accuracy across 4 surrogate paradigms on Track B, (iii) positive vs. negative transfer across `N_train ∈ {6, 12, 18, 24, 29}`, and (iv) dense `100 × 100` basin inverse-design mapping and speedup vs. RCWA4D.

**Artifacts Generated:**
- [stage3_surrogate.py](file:///Users/baileysay/Desktop/sutd/twistronics-ml-urop/pl-detection/stage3_surrogate.py) — Unified dimensionless 5D dataset builder, 4D pretraining + ablation, all 4 surrogate models, strict 5-fold stratified CV, learning curve, `100 × 100` dense mapper, and plotter (reuses `compute_stage2b_metrics`, `compute_fwhm_q_lambda`, `_find_strongest_peak_in_window`, `wavelength_bin_weights`, and `fit_track_gp` verbatim from [stage2b_bo.py](file:///Users/baileysay/Desktop/sutd/twistronics-ml-urop/pl-detection/stage2b_bo.py), verified `0.0` `Score_2B` diff)
- [stage3_pretrained_4d.pt](file:///Users/baileysay/Desktop/sutd/twistronics-ml-urop/pl-detection/results/stage3_pretrained_4d.pt) — 4D-pretrained `SpectralFiLMNet` checkpoint (140 geometries, 44,080 spectral points) + normalization statistics
- [stage3_metrics.json](file:///Users/baileysay/Desktop/sutd/twistronics-ml-urop/pl-detection/results/stage3_metrics.json) — Complete machine-readable telemetry, loss curves, CV metrics, learning-curve tables, and dense basin candidates
- [stage3_cv_spectra_comparison.png](file:///Users/baileysay/Desktop/sutd/twistronics-ml-urop/pl-detection/results/stage3_cv_spectra_comparison.png) — Held-out 5-fold CV spectral overlays on 4 representative Track B designs (`B #25`, `B #32`, `B #29`, `B #13`)
- [stage3_learning_curve_and_parity.png](file:///Users/baileysay/Desktop/sutd/twistronics-ml-urop/pl-detection/results/stage3_learning_curve_and_parity.png) — 5-fold sample-efficiency curves (`N_train = 6..29`) and 4-model out-of-fold `Score_2B` parity plot
- [stage3_dense_tunability_map.png](file:///Users/baileysay/Desktop/sutd/twistronics-ml-urop/pl-detection/results/stage3_dense_tunability_map.png) — `100 × 100` surrogate-predicted maps of $\lambda_{532}$, $\lambda_{633}$, $R_{633}$, and `Score_2B` over $(\theta, d)$

---

## 1. Dataset Unification, 4D Pretraining Telemetry & Zero-Shot Generalization

### Unified Dimensionless 5D Corpus (Native Spectral Grids, Zero Interpolation)
Every saved RCWA4D design was mapped into the scale-invariant representation $\mathbf{g} = [\theta_{\text{eq}},\, d/a,\, t/a,\, r/a]$ with $C_4$-folded twist angle $\theta_{\text{eq}} = \min(\theta, 90^\circ - \theta)$, native dimensionless frequency $\tilde{f} = a / \lambda$, and target total reflectance $R_{\text{total}} = \tfrac{1}{2}(R_{\text{RCP}} + R_{\text{LCP}}) \in [0, 1]$:

| Dataset Split | Source Files | Unique Geometries | Native Spectral Points | Parameter Coverage |
| :--- | :--- | :---: | :---: | :--- |
| **Pretrain: Stage 1 (+ Ext)** | `stage1_scouting_results.npz` (80) + `stage1_longwave_ext.npz` (20 stitched) | `80` (`20` stitched to `551` pts, `60` at `301` pts) | `29,080` | $a=500\text{ nm}$, $t/a=0.29$, $r/a=0.35$, $d/a \in [0.402, 0.798]$, $\theta_{\text{eq}} \in [0.37^\circ, 44.34^\circ]$ (`18` with $\theta_{\text{eq}} < 10^\circ$) |
| **Pretrain: Stage 2A** | `stage2a_4d_scouting.npz` | `60` (`250` pts each) | `15,000` | 4D LHS: $\theta_{\text{eq}} \in [10.40^\circ, 44.44^\circ]$, $d/a \in [0.053, 0.446]$, $t/a \in [0.162, 0.320]$, $r/a \in [0.183, 0.379]$, $\tilde{f} \in [0.60, 0.90]$ |
| **Total 4D Pretraining Corpus** | Stage 1 (+ Ext) + Stage 2A | **`140`** (`126` train / `14` val) | **`44,080`** | Stratified 10% geometry holdout (`8` Stage 1 + `6` Stage 2A, all $\theta_{\text{eq}} \ge 10^\circ$, `seed=42`) |
| **Ablation (`θ_eq >= 10°`)** | Filtered Stage 1 (`62`) + Stage 2A (`60`) | `122` (`108` train / `14` val) | `38,662` | Drops `18` low-twist Stage 1 designs (`0` in longwave ext); evaluated on the exact same `14` validation geometries |
| **Track B Benchmark** | `stage2b_bo_results.npz` (`track == 'B'`) | **`36`** (`264` clustered pts each) | **`9,504`** | $a=448.0, t=124.5, r=84.3\text{ nm}$ ($t/a=0.2779, r/a=0.1882$); $\theta \in [10^\circ, 34.5^\circ]$, $d \in [62.7, 220]\text{ nm}$ |
| **Track A Zero-Shot Bonus** | `stage2b_bo_results.npz` (`track == 'A'`) | `36` (`264` clustered pts each) | `9,504` | $a=428.8, t=135.9, r=90.5\text{ nm}$ ($t/a=0.3169, r/a=0.2111$); $\theta \in [12^\circ, 45^\circ]$, $d \in [40, 200]\text{ nm}$ |

### Phase A Pretraining Telemetry & `θ_eq >= 10°` Filtering Ablation
Both pretraining runs trained the `SpectralFiLMNet` (`4 → 128 → 128` geometry encoder, `B = 32` log-spaced multi-scale Fourier features over $\tilde{f} \in [0.5, 160.0]$, `3` FiLM residual blocks of width `128`, `LayerNorm`, `SiLU`, `Sigmoid` output; `~181k` params) using `SmoothL1Loss(beta=0.05)`, `AdamW(lr=2e-3, wd=1e-4)`, cosine annealing, batch size `1024`, and patience `35` on the shared `14`-geometry holdout:

| Pretraining Run | Train / Val Geoms | Best Epoch / Ran | Best Train Loss | Best Val Loss | Common Val MAE / RMSE | Runtime | Zero-Shot Track B MAE (Excl. `#0`)\* | Zero-Shot Track A MAE (Excl. `#0`)\* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **All 140 Geometries** *(saved to `stage3_pretrained_4d.pt`)* | `126 / 14` | `5 / 40` | `0.01828` | `0.02719` | `0.0422` / **`0.0713`** | `17.4 s` | **`0.0844`** (`0.0845`) | **`0.0712`** (`0.0715`) |
| **Filtered `θ_eq >= 10°`** (`122` Geoms) | `108 / 14` | `17 / 52` | `0.00555` | **`0.02689`** | **`0.0401`** / `0.0726` | `18.5 s` | `0.0927` (`0.0944`) | `0.0749` (`0.0759`) |
| **Delta (`ge10 - all`)** | `-18` train | `+12` ep | `-0.01273` | `-0.00030` | `-0.0021` / `+0.0013` | `+1.1 s` | `+0.0083` (`+0.0099`) | `+0.0037` (`+0.0044`) |

*\*Data-integrity note: Track B Seed `#0` and Track A Seed `#0` are the `0.1 nm`-rounded physical instantiations of Stage 2A `idx=24` and `idx=20` (4D Euclidean distance `1.49e-4` and `1.15e-4`). Excluding Seed `#0` (`35` unseen designs) leaves zero-shot Track B MAE virtually unchanged (`0.0844 → 0.0845`), confirming genuine out-of-sample 4D generalization.*

**Key Pretraining & Zero-Shot Findings:**
1. **Early Geometry-Space Saturation:** On `126` sparse 4D geometries (`57%` concentrated on Stage 1's fixed `r/a = 0.35` slice), training loss fell from `0.0821` (ep 1) to `0.0030` (ep 40), while validation loss bottomed out rapidly at epoch `5` (`0.02719`, `val_MAE = 0.0422`) before plateauing around `0.030–0.032`.
2. **Effect of Filtering `θ_eq >= 10°`:** Removing the `18` low-twist Stage 1 designs marginally lowered pretraining validation loss (`-0.00030`, `val_MAE` `0.0422 → 0.0401`), consistent with Stage 1's known low-twist `N_m = 2` roughness. However, **zero-shot error on both Stage 2B tracks worsened** (`+0.0083` MAE on Track B, `+0.0037` MAE on Track A) because keeping the `18` extra low-twist designs regularized the $\theta \in [10^\circ, 13^\circ]$ boundary where Track B's optimal basin resides.
3. **Zero-Shot Physical Fidelity:** Before seeing a single Stage 2B spectrum, the 4D-pretrained model predicts Track A and Track B backgrounds remarkably accurately (`|ΔR_bg| = 0.0138` on Track A, `0.0276` on Track B; full-spectrum `MAE = 0.0712` and `0.0844`), but cannot resolve the ultra-narrow `Q ~ 330–460` Fano peaks (`|ΔR_532| = 0.511`, `|Δλ_532| = 5.90 nm`, zero-shot `Score_2B = 0` across Track B) because Stage 1/2A pretraining grids (`Δλ ≈ 0.44–0.90 nm`) are `2.2–4.5×` coarser than Track B's `0.20 nm` fine windows.

---

## 2. Track B 5-Fold Cross-Validation Benchmark (All 4 Models)

**CV Protocol:** Strict **5-fold stratified group-by-design CV** (`seed=42`, fold sizes `[7, 8, 7, 7, 7]`, zero wavelength leakage across designs). Every fold contains exactly one of the top-5 Fano-basin winners (`Fold 0: B #26 [0.501]`, `Fold 1: B #30 [0.504]`, `Fold 2: B #24 [0.536]`, `Fold 3: B #34 [0.519]`, `Fold 4: B #25 [0.541]`). Neural network early-stopping epochs were chosen strictly via an internal `~15%` (`4`-design) validation split inside each training fold, followed by a `2`-seed refit on `100%` of `train_idx` so every model trains on identical geometries without touching the held-out fold.

### Out-of-Fold 5-Fold CV Benchmark Table (`N = 36` Track B Designs, `9,504` Spectral Points)

| Model | Full RMSE | Full MAE | Target-Win MAE | $\|\Delta\lambda_{532}\|$ (nm) | $\|\Delta\lambda_{633}\|$ (nm) | $\|\Delta R_{532}\|$ | $\|\Delta R_{633}\|$ | $\|\Delta R_{\text{bg}}\|$ | `Score_2B` MAE | `Score_2B` $R^2$ | Spearman $\rho$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **M1: Scalar Matérn 5/2 ARD GP** *(Stage 2B Baseline)* | — | — | — | — | — | — | — | — | `0.0950` | `0.627` | `0.711` |
| **M2: PCA + Multi-Output GP** *(`20–23` PCs, `>=99.5%` var)* | **`0.0707`** | `0.0360` | `0.0430` | **`1.76`** | `2.37` | `0.1186` | `0.0771` | `0.0106` | `0.0496` | `0.696` | `0.846` |
| **M3: Scratch Spectral FiLM NN** *(Track B Only, 3× Win Loss)* | `0.0714` | **`0.0300`** | **`0.0333`** | `1.88` | **`1.65`** | **`0.0829`** | `0.0664` | `0.0082` | **`0.0283`** | **`0.808`** | **`0.908`** |
| **M4a: 4D-Transfer FiLM NN (`disc_lr`, 0.1× Enc / 1× Head)** *(Winner)* | `0.0717` | `0.0308` | `0.0355` | `2.92` | `2.16` | `0.0904` | **`0.0521`** | **`0.0067`** | `0.0607` | `0.588` | `0.791` |
| *M4b: 4D-Transfer FiLM NN (`frozen_encoder` ablation)* | `0.0818` | `0.0371` | `0.0448` | `2.89` | `2.55` | `0.3138` | `0.0708` | `0.0074` | `0.1376` | `-0.221` | `0.395` |

### Key Benchmark Insights (See [stage3_cv_spectra_comparison.png](file:///Users/baileysay/Desktop/sutd/twistronics-ml-urop/pl-detection/results/stage3_cv_spectra_comparison.png))
1. **Physics-Structured Full-Spectrum Modeling Beats Scalar GP by `1.9–3.4×`:** Predicting the spectrum $R(\lambda)$ and evaluating `compute_stage2b_metrics` analytically slashes `Score_2B` MAE from **`0.0950` (M1 Scalar GP)** down to **`0.0496` (M2 PCA-GP, `-47.8%`)** and **`0.0283` (M3 Scratch FiLM NN, `-70.2%`, $R^2 = 0.808$, $\rho = 0.908$)**. Scalar GPs fail near the Fano basin cliff because `Score_2B` jumps discontinuously from `0` to `0.54` when the narrow `~634.5 nm` Fano dip crosses `0.5 * R_633`, whereas full-spectrum surrogates learn smooth reflectance fields and let the analytical metric capture the sharp cliff naturally.
2. **Scratch FiLM NN Wins Overall at `N_train = 29`:** While M2 (PCA-GP), M3 (Scratch NN), and M4a (Transfer `disc_lr`) all converge to virtually identical full-spectrum RMSE (`0.0707–0.0717`), M3's 3× target-window loss weighting concentrates representational capacity inside `[524, 540] nm` and `[625, 641] nm`, achieving the best Target-Window MAE (`0.0333` vs. `0.0430` for PCA-GP) and resolving held-out champion **`B #25`** at **`RMSE = 0.016`** and predicted **`Score_2B = 0.527`** vs. true **`0.541`**!
3. **Fine-Tuning Strategy Verdict (`disc_lr` vs. `frozen_encoder`):** Full discriminative-LR fine-tuning (`0.1×` LR on `geom_encoder + freq_in + blocks[0..1]`, `1.0×` LR on `blocks[2] + head`) decisively beats frozen-encoder head tuning across every metric (`Full RMSE 0.0717 vs. 0.0818`, `Score_2B MAE 0.0607 vs. 0.1376`, $R^2$ `0.588 vs. -0.221`). Freezing the 4D encoder prevents the network from sharpening the `532 nm` peak (`|ΔR_532| = 0.314` vs. `0.090`).
4. **Shared Basin-Edge Failure Mode (`B #32`):** On held-out `B #32` (`θ=12.29°, d=162.7 nm`, True `Score_2B = 0.391`), all three spectral models achieve tight spectral fits (`RMSE = 0.040–0.048`), yet all three predict `Score_2B = 0.000` (the lone outlier cluster in [stage3_learning_curve_and_parity.png](file:///Users/baileysay/Desktop/sutd/twistronics-ml-urop/pl-detection/results/stage3_learning_curve_and_parity.png) Panel C). Physically, `B #32` sits right on the `Q_633` half-maximum threshold (`R_dip ≈ 0.44` vs. `0.5 * R_633 = 0.457`), so a tiny `+0.02` smoothing of the trough pushes `R_dip > 0.5 * R_633` and triggers `Q_633 = NaN`.

---

## 3. Data-Efficiency & Positive- vs. Negative-Transfer Verdict (`N_train = 6..29`)

Averaged over all 5 folds using nested stratified training subsets $S_6 \subset S_{12} \subset S_{18} \subset S_{24} \subset S_{29}$ (plotted in [stage3_learning_curve_and_parity.png](file:///Users/baileysay/Desktop/sutd/twistronics-ml-urop/pl-detection/results/stage3_learning_curve_and_parity.png) Panels A–B):

| $N_{\text{train}}$ | PCA-GP RMSE | Scratch NN RMSE | Transfer NN (`disc_lr`) RMSE | Transfer Spectral Gain $\Delta_{\text{RMSE}}$ (`Scr - Trf`) | PCA-GP Win MAE | Scratch NN Win MAE | Transfer NN Win MAE | PCA-GP `Score_2B` MAE | Scratch NN `Score_2B` MAE | Transfer NN `Score_2B` MAE |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`6`** | **`0.1089 ± 0.0063`** | `0.1287 ± 0.0047` | `0.1154 ± 0.0034` | **`+0.0133` (`-10.4%`)** | `0.0779` | `0.0837` | **`0.0754`** | **`0.1309`** | `0.1897` | `0.1964` |
| **`12`** | `0.0920 ± 0.0058` | `0.1042 ± 0.0033` | **`0.0911 ± 0.0036`** | **`+0.0131` (`-12.6%`)** | `0.0616` | `0.0609` | **`0.0518`** | **`0.0786`** | `0.1278` | `0.1549` |
| **`18`** | `0.0807 ± 0.0060` | `0.0821 ± 0.0034` | **`0.0707 ± 0.0018`** | **`+0.0114` (`-13.9%`)** | `0.0522` | `0.0437` | **`0.0375`** | **`0.0794`** | `0.1038` | `0.1010` |
| **`24`** | **`0.0697 ± 0.0050`** | `0.0775 ± 0.0042` | `0.0718 ± 0.0047` | **`+0.0057` (`-7.3%`)** | `0.0432` | `0.0395` | **`0.0353`** | `0.0570` | **`0.0541`** | `0.0639` |
| **`29`** | **`0.0696 ± 0.0058`** | `0.0707 ± 0.0056` | `0.0712 ± 0.0048` | `-0.0005` (`-0.7%`) | `0.0430` | **`0.0334`** | `0.0358` | `0.0507` | **`0.0290`** | `0.0619` |

*(Uncertainties on RMSE are 5-fold standard errors; `N = 29` reflects fold-averaged `28.8` training designs.)*

### Verdict: **Regime-Dependent Positive Transfer on Spectra, Mild Fine-Feature Negative Transfer on Thresholded `Score_2B` at High `N`**
1. **Strong Positive Spectral Transfer at Low-to-Mid Data (`N_train = 6..24`):** 4D pretraining reduces neural full-spectrum RMSE by **`7.3%–13.9%`** across every budget from `6` to `24` designs, and achieves the **lowest Target-Window MAE of all models** across `N = 6, 12, 18, 24`. Notably, at **`N = 18`**, Transfer NN reaches `RMSE = 0.0707` — matching Scratch NN's `N = 29` accuracy with **`38%` fewer RCWA4D simulations** (~`21` minutes of compute saved per track) and beating PCA-GP (`0.0807`) by `12.4%`.
2. **Low-Data Champion (`N <= 18`) for `Score_2B`:** Non-parametric **PCA-GP** dominates `Score_2B` MAE at ultra-low `N = 6–18` (`0.1309 → 0.0794`) because linear PCA interpolation preserves existing sharp Fano shapes without neural smoothing when only `6–18` spectra are observed.
3. **Crossover & Mild Fine-Feature Negative Transfer at `N = 29`:** Once `29` high-resolution Track B designs are available, Scratch NN overtakes both PCA-GP and Transfer NN on Target-Window MAE (`0.0334`) and `Score_2B` MAE (`0.0290` vs. Transfer `0.0619`). Even though Transfer NN retains the best macroscopic accuracy (`|ΔR_633| = 0.0521`, `|ΔR_bg| = 0.0067`), its `0.1×`-LR encoder — pretrained on coarser Stage 1/2A frequency grids and dominated by Stage 1's `r/a = 0.35` slice — slightly damps the sub-nanometer `Q ~ 330` Fano trough at the basin edge (`B #24`, `B #25`, `B #30`), causing a `~0.03` penalty in thresholded `Score_2B` MAE. **Actionable takeaway:** Use **4D Transfer NN** (or **PCA-GP**) to warm-start new unit-cell tracks in the `N = 6–20` scouting phase, then release the `0.1×` encoder bottleneck (full-LR fine-tuning or Scratch FiLM NN) once `N >= 25` dense high-resolution spectra accumulate.

---

## 4. Dense `100 × 100` Inverse-Design & Tunability Map + Speedup Benchmark

Using the winning full-spectrum surrogate (**Model 3: Scratch Spectral FiLM NN**, `3`-seed ensemble retrained on all `36` Track B designs in `37.0 s`), we evaluated a dense **`100 × 100` grid (`10,000` geometries × `264` wavelengths = `2,640,000` spectral evaluations)** across Track B's optimal basin ($\theta \in [10.0^\circ, 15.0^\circ]$, $d \in [155.0, 185.0]\text{ nm}$); see [stage3_dense_tunability_map.png](file:///Users/baileysay/Desktop/sutd/twistronics-ml-urop/pl-detection/results/stage3_dense_tunability_map.png).

### Inference Speedup vs. RCWA4D (`N_m = 2`)

| Benchmark Stage | Surrogate Wall-Clock (`10,000` Designs) | Per-Design Latency | Equivalent RCWA4D Time (`113.8 s/design`) | Speedup Factor |
| :--- | :---: | :---: | :---: | :---: |
| **Spectral Prediction Only (`2.64M` pts)** | **`4.336 s`** | `0.434 ms` | `1,138,000 s` (`13.17 days`) | **`262,479×`** |
| **Verbatim Analytical Metrics (`compute_stage2b_metrics`)** | `1.146 s` | `0.115 ms` | — | — |
| **End-to-End Full-Spectrum + Physics Pipeline** | **`5.482 s`** | **`0.548 ms`** | `1,138,000 s` (`13.17 days`) | **`207,595×`** |

### Basin Topology, Tunability & Suggested Stage 4 Verification Candidates
- **Orthogonal Gap-vs-Twist Control:** Across the `100 × 100` map, air gap $d$ linearly and monotonically redshifts both resonances ($\Delta\lambda_{532}/\Delta d \approx +0.12\text{ nm/nm}$ from `532.0` to `535.6 nm`; $\Delta\lambda_{633}/\Delta d \approx +0.21\text{ nm/nm}$ from `631.0` to `637.5 nm`, matching Stage 2B's RCWA4D slopes), while twist angle $\theta$ weakly perturbs wavelength and acts primarily as a **radiative coupling / $R_{633}$ amplitude valve** (creating a high-reflectance $R_{633} \ge 0.90$ tongue spanning $\theta \in [11.7^\circ, 13.8^\circ],\, d \in [161, 185]\text{ nm}$).
- **Sharp Fano-Basin Boundary & Fabrication Tolerance:** The high-$Q$ basin is bounded by a crisp cliff at $d \approx 160\text{–}163\text{ nm}$ and $\theta \approx 11.0^\circ$ / $13.9^\circ$ where the red-side Fano dip rises above $0.5\,R_{633}$. Inside the basin, **`9.05%` (`905 / 10,000` grid points)** achieves $\widehat{\text{Score}}_{2\text{B}} \ge 0.50$ and **`20.32%`** achieves $\ge 0.45$, confirming a generous operating plateau ($\Delta\theta \approx \pm 1.0^\circ$, $\Delta d \approx \pm 4\text{ nm}$) around `B #25`.
- **Surrogate-Suggested Candidates for Optional Stage 4 Verification (`a=448.0, t=124.5, r=84.3 nm`):**

| Candidate | $\theta$ ($^\circ$) | $d$ (nm) | $\hat{\lambda}_{532}$ / $\hat{\lambda}_{633}$ (nm) | $\hat{R}_{532}$ / $\hat{R}_{633}$ | $\hat{Q}_{532}$ / $\hat{Q}_{633}$ | $\hat{R}_{\text{bg}}$ | $\widehat{\text{Score}}_{2\text{B}}$ | Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Grid Peak (`Ŝ_max`)** | `11.667` | `166.82` | `533.0` / `633.6` | `0.635` / `0.897` | `426.4` / `311.4` | `0.147` | **`0.5502`** | Interpolates `1.18 nm` tighter in gap than `B #24` (`11.67°, 168.0 nm`, `S=0.536`); shifts peaks `-0.2 nm` closer to `532/633` while retaining high `Q_633` |
| **Novel Separated Candidate** *(recommended for Stage 4)* | **`12.727`** | **`166.52`** | `533.0` / `633.6` | `0.617` / **`0.927`** | `422.3` / **`331.6`** | `0.147` | **`0.5415`** | Unexplored eastern lobe between `B #25` (`12.29°`) and `B #34` (`12.92°`, `169.3 nm`); predicts higher $R_{633}$ (`0.927` vs `0.911`) and $Q_{633}$ (`331.6` vs `328.0`) than `B #25` at identical detuning |
| **Reference (`B #25`, RCWA4D True)** | `12.292` | `166.67` | `533.0` / `633.6` | `0.621` / `0.911` | `423.5` / `328.0` | `0.149` | `0.5406` | Stage 2B verified champion (`N_m = 2` / `N_m = 3`) |

