"""Stage 4: Ultra-High-Resolution N_m = 3 Validation, Surrogate Candidate
Verification & Experimental Robustness Stress Tests for Track B Champion (B #25).

Reuses `simulate_design_exact` from `stage1_scouting.py` and exact Stage 2B
metrics (`build_clustered_wavelength_grid`, `compute_stage2b_metrics`,
`compute_fwhm_q_lambda`, `_find_strongest_peak_in_window`) from `stage2b_bo.py`.

Execution structure:
- Part A (N_m = 2, 264-pt clustered grid, parallel workers):
    Closed-loop verification of Stage 3 surrogate-nominated candidates S1 & S2.
- Part B (N_m = 3, 152-pt 0.05 nm grid, strictly 1 isolated worker):
    1-point RAM safety probe (< 3 GB), then B #25, B #25-trim (-0.11%),
    and optional new winner if S1 or S2 beats B #25 by > +0.01 in Part A.
- Part C (N_m = 2, 264-pt clustered grid, 6 parallel workers):
    C1: Polarization & chirality audit (zero new runs; N_m=2 + Part B N_m=3).
    C2: Dispersive LPCVD Si3N4 (Luke et al. 2015 Sellmeier) + scale re-lock a''.
    C3: Off-normal incidence acceptance cone (theta_inc in {0.5, 1.0, 2.0, 5.0} deg).
    C4: Lithographic tolerance corners (t +- 2.0 nm, r +- 2.0 nm) + MEMS/twist recovery.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import resource
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Callable

# Prevent nested BLAS oversubscription inside worker processes
for _var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ.setdefault(_var, "1")

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_stage4")

REPO_ROOT = Path(__file__).resolve().parent.parent
PL_DIR = Path(__file__).resolve().parent
RESULTS_DIR = PL_DIR / "results"
for _p in (str(REPO_ROOT), str(PL_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import find_peaks

import data_generation  # noqa: F401
from data_generation.geometry import square_lattice_holes
from data_generation.parameter_sampler import DesignParams
from data_generation.simulate_spectra import (
    LCP,
    RCP,
    SpectrumResult,
    freqs_from_wavelengths,
    simulate_design,
)
from rcwa4d import rcwa
from rcwa4d.utils import (
    PQ_matrices,
    convmat2D,
    eigen_modes,
    expand_cinc,
    rcwa_initial_conditions,
    scatter_matrices,
)

from stage1_metrics import ENERGY_RESIDUAL_LIMIT
from stage1_scouting import (
    EPS_RESOLUTION,
    HOLE_MATERIAL,
    SLAB_MATERIAL,
    simulate_design_exact,
)
from stage2b_bo import (
    TARGET_LAM_532,
    TARGET_LAM_633,
    TARGET_RATIO,
    WIN_532,
    WIN_633,
    _find_strongest_peak_in_window,
    build_clustered_wavelength_grid,
    compute_fwhm_q_lambda,
    compute_stage2b_metrics,
)

_SM = scatter_matrices()
_PQ = PQ_matrices()
_EM = eigen_modes()
_IC = rcwa_initial_conditions()

# ---------------------------------------------------------------------------
# Stage 4 Configuration & Paths
# ---------------------------------------------------------------------------
STAGE2B_NPZ_PATH = RESULTS_DIR / "stage2b_bo_results.npz"
STAGE3_METRICS_PATH = RESULTS_DIR / "stage3_metrics.json"
STAGE4_NPZ_PATH = RESULTS_DIR / "stage4_validation.npz"
STAGE4_JSON_PATH = RESULTS_DIR / "stage4_metrics.json"
PLOT_NM3_PATH = RESULTS_DIR / "stage4_nm3_highres_fano.png"
PLOT_ROBUST_PATH = RESULTS_DIR / "stage4_robustness_suite.png"

# Exact Track B #25 champion coordinates from Stage 2B
B25_A_NM: float = 448.0
B25_T_NM: float = 124.5
B25_R_NM: float = 84.3
B25_THETA_DEG: float = 12.291666666666666   # 12.292 deg
B25_D_NM: float = 166.66666666666666        # 166.67 nm

# Exact-Lock Micro-Trim (-0.11%)
B25_TRIM_A_NM: float = 447.5
B25_TRIM_T_NM: float = 124.4
B25_TRIM_R_NM: float = 84.2
B25_TRIM_D_NM: float = 166.5
B25_TRIM_THETA_DEG: float = B25_THETA_DEG   # 12.292 deg

# Stage 3 Surrogate-Nominated Track B Candidates (exact Stage 3 grid coords)
CAND_S1_THETA_DEG: float = 11.666666666666666  # 11.667 deg
CAND_S1_D_NM: float = 166.8181818181818        # 166.82 nm
CAND_S2_THETA_DEG: float = 12.727272727272727  # 12.727 deg
CAND_S2_D_NM: float = 166.5151515151515        # 166.52 nm

# Part B Safety Limits
NM3_PROBE_MAX_RAM_MB: float = 3.0 * 1024.0   # < 3 GB probe safety check
NM3_RUN_MAX_RAM_MB: float = 12.0 * 1024.0    # safely under 16 GB RAM
NM3_PROBE_TIMEOUT_S: float = 180.0
NM3_FULL_TIMEOUT_S: float = 3600.0

# Stage 2B empirical tuning slopes around B #25 for Part C4 recovery analysis
STAGE2B_DLAM532_DD: float = 0.150    # nm / nm
STAGE2B_DLAM633_DD: float = 0.150    # nm / nm
STAGE2B_DLAM532_DTH: float = 0.010   # nm / deg
STAGE2B_DLAM633_DTH: float = -0.210  # nm / deg


def _peak_rss_mb() -> float:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return float(rss) / (1024.0 * 1024.0) if sys.platform == "darwin" else float(rss) / 1024.0


# ---------------------------------------------------------------------------
# Wavelength Grids & Dispersive Si3N4 Sellmeier Model
# ---------------------------------------------------------------------------
def build_nm3_highres_grid() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build tight 0.05 nm grid covering the two resonance cores:
      - [531.0, 534.5] nm (71 pts)
      - [631.5, 635.5] nm (81 pts)
    Total: 152 pts.
    """
    w532 = np.round(np.linspace(531.0, 534.5, 71), 4)
    w633 = np.round(np.linspace(631.5, 635.5, 81), 4)
    assert len(w532) == 71 and np.allclose(np.diff(w532), 0.05, atol=1e-9)
    assert len(w633) == 81 and np.allclose(np.diff(w633), 0.05, atol=1e-9)
    w_all = np.concatenate([w532, w633])
    assert len(w_all) == 152
    return w532, w633, w_all


def si3n4_luke2015_n(wavelength_nm: np.ndarray | float) -> np.ndarray | float:
    """LPCVD Si3N4 refractive index n(lambda) from Luke et al., Opt. Lett. 40, 4823 (2015):
        n^2(lam) = 1 + 3.0249*lam^2/(lam^2 - 0.1353406^2) + 40314*lam^2/(lam^2 - 1239.842^2)
    where lam is wavelength in micrometers.
    """
    lam_um = np.asarray(wavelength_nm, dtype=float) * 1e-3
    lam2 = lam_um * lam_um
    n2 = (
        1.0
        + 3.0249 * lam2 / (lam2 - 0.1353406**2)
        + 40314.0 * lam2 / (lam2 - 1239.842**2)
    )
    n_val = np.sqrt(n2)
    return float(n_val) if np.ndim(wavelength_nm) == 0 else n_val


def si3n4_luke2015_eps(wavelength_nm: np.ndarray | float) -> np.ndarray | float:
    n_val = si3n4_luke2015_n(wavelength_nm)
    return n_val * n_val


# ---------------------------------------------------------------------------
# Generalized Exact Fast 4D-RCWA Bilayer Driver (Off-Normal & Dispersive)
# ---------------------------------------------------------------------------
def simulate_design_exact_ext(
    params: DesignParams,
    wavelengths_nm: np.ndarray,
    a_nm: float,
    N: int = 2,
    theta_inc_deg: float = 0.0,
    phi_inc_deg: float = 0.0,
    eps_slab_fn: Callable[[float], float] | None = None,
    slab_material: str = SLAB_MATERIAL,
    hole_material: str = HOLE_MATERIAL,
    resolution: int = EPS_RESOLUTION,
) -> SpectrumResult:
    """Exact algebraic 4D-RCWA bilayer driver generalizing `simulate_design_exact`
    to arbitrary oblique incidence (theta_inc_deg, phi_inc_deg) and dispersive
    slab permittivity eps_slab_fn(wavelength_nm).

    - When theta_inc_deg == 0, phi_inc_deg == 0, and eps_slab_fn is None:
      delegates directly to `stage1_scouting.simulate_design_exact`.
    - When eps_slab_fn is provided: exploits strict linearity of convmat2D so
      e_conv(lam) = eps_hole * I + (eps_slab(lam) - eps_hole) * convmat2D(mask_slab)
      is mathematically identical to rebuilding convmat2D at every wavelength.
    - When theta_inc_deg != 0: sets obj.set_freq_k(freq, (theta_rad, phi_rad))
      and computes exact oblique initial conditions C_inc matching rcwa4d.get_RT.
    """
    wvs = np.asarray(wavelengths_nm, dtype=float)
    if theta_inc_deg == 0.0 and phi_inc_deg == 0.0 and eps_slab_fn is None:
        return simulate_design_exact(
            params,
            wvs,
            a_nm=a_nm,
            N=N,
            slab_material=slab_material,
            hole_material=hole_material,
            resolution=resolution,
        )

    twist_rad = float(np.deg2rad(params.theta_deg))
    theta_rad = float(np.deg2rad(theta_inc_deg))
    phi_rad = float(np.deg2rad(phi_inc_deg))
    if twist_rad == 0.0 and eps_slab_fn is None:
        return simulate_design(
            params,
            wvs,
            a_nm=a_nm,
            N=N,
            slab_material=slab_material,
            hole_material=hole_material,
            theta_inc_deg=theta_inc_deg,
            phi_inc_deg=phi_inc_deg,
            resolution=resolution,
        )

    # Build base permittivity map (or binary slab mask for dispersive mode)
    eps_hole = 1.0
    if eps_slab_fn is not None:
        # mask_slab = 1 in slab, 0 in hole; square_lattice_holes(1.0, r, 0.0) gives exact mask
        mask_slab = square_lattice_holes(1.0, params.radius, eps_hole=0.0, resolution=resolution)
        c_mask = convmat2D(mask_slab, N, N)
        # Initialize rcwa object with nominal eps map at first wavelength
        eps_init = square_lattice_holes(float(eps_slab_fn(float(wvs[0]))), params.radius, eps_hole, resolution)
    else:
        c_mask = None
        eps_init = square_lattice_holes(4.0, params.radius, eps_hole, resolution)

    obj = rcwa(
        epsr_list=[eps_init, None, eps_init],
        thickness_list=[params.thickness, params.gap, params.thickness],
        orientation_list=[1, 1, 2],
        gap_layer_indices=[1],
        twist=twist_rad,
        N=N,
        M=N,
        a=1.0,
        verbose=0,
    )
    freqs = freqs_from_wavelengths(wvs, a_nm)
    n_w = len(freqs)
    NM = obj.NM
    M2 = 2 * NM * NM
    nd = NM * NM
    Wg = np.eye(2 * NM)
    eye_nm = np.eye(NM, dtype=complex)
    e_conv_const = obj.ER[0]
    mu_conv = obj.UR[0]
    t_slab = obj.layer_thicknesses[0]
    d_gap = obj.layer_thicknesses[1]

    # Exact oblique incident wavevector in vacuum (e_r = m_r = 1)
    normal_vec = np.array([0.0, 0.0, -1.0])
    kx_inc = float(np.sin(theta_rad) * np.cos(phi_rad))
    ky_inc = float(np.sin(theta_rad) * np.sin(phi_rad))
    kz_inc = float(np.sqrt(max(0.0, 1.0 - kx_inc**2 - ky_inc**2)))
    K_inc_vec = np.array([kx_inc, ky_inc, kz_inc])
    _, cinc_r, _ = _IC.initial_conditions(K_inc_vec, theta_rad, normal_vec, RCP[0], RCP[1], N, N)
    _, cinc_l, _ = _IC.initial_conditions(K_inc_vec, theta_rad, normal_vec, LCP[0], LCP[1], N, N)
    C_inc = np.hstack([expand_cinc(cinc_r, NM), expand_cinc(cinc_l, NM)]).reshape(2, NM, NM, 2)

    T_RCP = np.empty(n_w, dtype=float)
    T_LCP = np.empty(n_w, dtype=float)
    R_RCP = np.empty(n_w, dtype=float)
    R_LCP = np.empty(n_w, dtype=float)

    B1_11 = np.empty((NM, 2, NM, 2, NM), dtype=complex)
    B1_12 = np.empty((NM, 2, NM, 2, NM), dtype=complex)
    B1_21 = np.empty((NM, 2, NM, 2, NM), dtype=complex)
    B1_22 = np.empty((NM, 2, NM, 2, NM), dtype=complex)
    B2_11 = np.empty((NM, 2, NM, 2, NM), dtype=complex)
    B2_21 = np.empty((NM, 2, NM, 2, NM), dtype=complex)
    diag_idx = np.arange(M2)

    for idx, (lam_nm, freq) in enumerate(zip(wvs, freqs)):
        obj.set_freq_k(float(freq), (theta_rad, phi_rad))
        k0 = obj.k0
        if eps_slab_fn is not None:
            eps_s = float(eps_slab_fn(float(lam_nm)))
            e_conv = eps_hole * eye_nm + (eps_s - eps_hole) * c_mask
        else:
            e_conv = e_conv_const

        b = 0
        for m in range(-N, N + 1):
            for n in range(-N, N + 1):
                Kx1, Ky1, Kzg1 = obj.Kxs[1][m, n], obj.Kys[1][m, n], obj.Kzgs[1][m, n]
                Vg1 = obj.Vgs[1][m, n]
                P1, Q1, _ = _PQ.P_Q_kz(Kx1, Ky1, e_conv, mu_conv)
                W1, lam1 = _EM.eigen_W(P1 @ Q1)
                V1 = _EM.eigen_V(Q1, W1, lam1)
                Al1, Bl1 = _SM.A_B_matrices(W1, Wg, V1, Vg1)
                _, sl1 = _SM.S_layer(Al1, Bl1, t_slab, k0, lam1)

                kzg1_d = np.diag(Kzg1)
                p_vec = np.exp(-1j * np.concatenate([kzg1_d, kzg1_d]) * k0 * d_gap)

                B1_11[b] = sl1["S11"].reshape(2, NM, 2, NM)
                B1_12[b] = (sl1["S12"] * p_vec[None, :]).reshape(2, NM, 2, NM)
                B1_21[b] = (p_vec[:, None] * sl1["S21"]).reshape(2, NM, 2, NM)
                B1_22[b] = ((p_vec[:, None] * sl1["S22"]) * p_vec[None, :]).reshape(2, NM, 2, NM)

                Kx2, Ky2 = obj.Kxs[2][m, n], obj.Kys[2][m, n]
                Vg2 = obj.Vgs[2][m, n]
                P2, Q2, _ = _PQ.P_Q_kz(Kx2, Ky2, e_conv, mu_conv)
                W2, lam2 = _EM.eigen_W(P2 @ Q2)
                V2 = _EM.eigen_V(Q2, W2, lam2)
                Al2, Bl2 = _SM.A_B_matrices(W2, Wg, V2, Vg2)
                _, sl2 = _SM.S_layer(Al2, Bl2, t_slab, k0, lam2)

                B2_11[b] = sl2["S11"].reshape(2, NM, 2, NM)
                B2_21[b] = sl2["S21"].reshape(2, NM, 2, NM)
                b += 1

        F = -np.einsum("jpiqa,aqjrk->pijrak", B1_22, B2_11).reshape(M2, M2)
        F[diag_idx, diag_idx] += 1.0

        u = np.einsum("jpiqa,qajk->pijk", B1_21, C_inc).reshape(M2, 2)
        x = np.linalg.solve(F, u).reshape(2, NM, NM, 2)
        y2 = np.einsum("ipjqb,qibk->pijk", B2_11, x)
        reflected = (
            np.einsum("jpiqa,qajk->pijk", B1_11, C_inc)
            + np.einsum("jpiqa,qajk->pijk", B1_12, y2)
        ).reshape(M2, 2)
        transmitted = np.einsum("ipjqb,qibk->pijk", B2_21, x).reshape(M2, 2)

        kx_diag = np.diag(obj.Kx)
        ky_diag = np.diag(obj.Ky)
        kzr_diag = np.diag(obj.kzr)
        kzt_diag = np.diag(obj.kzt)
        kz_inc_r = np.real(obj.kz_inc)

        for col, (T_arr, R_arr) in enumerate(((T_RCP, R_RCP), (T_LCP, R_LCP))):
            rx = reflected[:nd, col]
            ry = reflected[nd:, col]
            tx = transmitted[:nd, col]
            ty = transmitted[nd:, col]
            rz = (kx_diag * rx + ky_diag * ry) / kzr_diag
            tz = (kx_diag * tx + ky_diag * ty) / kzt_diag
            r_sq = np.abs(rx) ** 2 + np.abs(ry) ** 2 + np.abs(rz) ** 2
            t_sq = np.abs(tx) ** 2 + np.abs(ty) ** 2 + np.abs(tz) ** 2
            R_arr[idx] = float(np.sum(np.real(kzr_diag) * r_sq) / kz_inc_r)
            T_arr[idx] = float(np.sum(np.real(kzt_diag) * t_sq) / kz_inc_r)

    denom = T_RCP + T_LCP
    cd = np.divide(T_RCP - T_LCP, denom, out=np.zeros_like(denom), where=denom > 1e-12)
    return SpectrumResult(
        wavelengths_nm=wvs,
        freqs=freqs,
        T_RCP=T_RCP,
        T_LCP=T_LCP,
        R_RCP=R_RCP,
        R_LCP=R_LCP,
        cd=cd,
    )


# ---------------------------------------------------------------------------
# Worker & Isolated Subprocess Runners
# ---------------------------------------------------------------------------
def _worker_sim(job: dict) -> dict:
    """Execute one RCWA4D simulation job (N_m = 2 or N_m = 3) and return full record."""
    key = str(job["key"])
    a_nm = float(job["a_nm"])
    t_nm = float(job["t_nm"])
    r_nm = float(job["r_nm"])
    theta_deg = float(job["theta_deg"])
    d_nm = float(job["d_nm"])
    n_m = int(job["n_m"])
    theta_inc_deg = float(job.get("theta_inc_deg", 0.0))
    phi_inc_deg = float(job.get("phi_inc_deg", 0.0))
    dispersive = bool(job.get("dispersive_si3n4", False))
    compute_2b = bool(job.get("compute_2b_metrics", True))
    wvs = np.asarray(job["wavelengths_nm"], dtype=float)
    n_w = len(wvs)

    params = DesignParams(
        theta_deg=theta_deg,
        thickness=t_nm / a_nm,
        gap=d_nm / a_nm,
        radius=r_nm / a_nm,
    )
    eps_fn = si3n4_luke2015_eps if dispersive else None

    t0 = time.perf_counter()
    try:
        res = simulate_design_exact_ext(
            params,
            wvs,
            a_nm=a_nm,
            N=n_m,
            theta_inc_deg=theta_inc_deg,
            phi_inc_deg=phi_inc_deg,
            eps_slab_fn=eps_fn,
            slab_material=SLAB_MATERIAL,
            hole_material=HOLE_MATERIAL,
            resolution=EPS_RESOLUTION,
        )
        runtime_s = float(time.perf_counter() - t0)
        peak_ram_mb = _peak_rss_mb()

        t_rcp = np.asarray(res.T_RCP, dtype=float)
        t_lcp = np.asarray(res.T_LCP, dtype=float)
        r_rcp = np.asarray(res.R_RCP, dtype=float)
        r_lcp = np.asarray(res.R_LCP, dtype=float)
        cd = np.asarray(res.cd, dtype=float)
        t_tot = 0.5 * (t_rcp + t_lcp)
        r_tot = 0.5 * (r_rcp + r_lcp)
        e_res = np.asarray(res.energy_residual(), dtype=float)
        e_res_lcp = np.abs(1.0 - (r_lcp + t_lcp))
        e_cons = np.abs(1.0 - (r_tot + t_tot))

        all_fin = bool(
            np.all(np.isfinite(t_rcp))
            and np.all(np.isfinite(t_lcp))
            and np.all(np.isfinite(r_rcp))
            and np.all(np.isfinite(r_lcp))
            and np.all(np.isfinite(e_res))
        )
        max_res = float(np.nanmax(e_res)) if np.any(np.isfinite(e_res)) else float("inf")
        max_res_lcp = float(np.nanmax(e_res_lcp)) if np.any(np.isfinite(e_res_lcp)) else float("inf")
        max_cons = float(np.nanmax(e_cons)) if np.any(np.isfinite(e_cons)) else float("inf")

        if not all_fin or max_res >= ENERGY_RESIDUAL_LIMIT or max_res_lcp >= ENERGY_RESIDUAL_LIMIT:
            status = "UNCONVERGED"
            err_msg = (
                "Non-finite output"
                if not all_fin
                else f"max_res={max_res:.3e}, max_res_lcp={max_res_lcp:.3e}"
            )
        else:
            status = "CONVERGED"
            err_msg = ""

        out = {
            "key": key,
            "label": str(job.get("label", key)),
            "a_nm": a_nm,
            "t_nm": t_nm,
            "r_nm": r_nm,
            "theta_deg": theta_deg,
            "d_nm": d_nm,
            "N_m": n_m,
            "theta_inc_deg": theta_inc_deg,
            "phi_inc_deg": phi_inc_deg,
            "dispersive_si3n4": dispersive,
            "n_wavelengths": int(n_w),
            "runtime_s": runtime_s,
            "peak_ram_mb": peak_ram_mb,
            "max_res": max_res,
            "max_res_lcp": max_res_lcp,
            "max_cons": max_cons,
            "status": status,
            "error_msg": err_msg,
            "wavelengths_nm": wvs,
            "T_RCP": t_rcp,
            "T_LCP": t_lcp,
            "R_RCP": r_rcp,
            "R_LCP": r_lcp,
            "T_total": t_tot,
            "R_total": r_tot,
            "cd": cd,
            "energy_residual": e_res,
        }
        if compute_2b:
            out["metrics_2b"] = compute_stage2b_metrics(wvs, r_tot, a_nm, t_nm, r_nm, d_nm)
        return out
    except Exception as exc:
        nan_arr = np.full(n_w, np.nan, dtype=float)
        return {
            "key": key,
            "label": str(job.get("label", key)),
            "a_nm": a_nm,
            "t_nm": t_nm,
            "r_nm": r_nm,
            "theta_deg": theta_deg,
            "d_nm": d_nm,
            "N_m": n_m,
            "theta_inc_deg": theta_inc_deg,
            "phi_inc_deg": phi_inc_deg,
            "dispersive_si3n4": dispersive,
            "n_wavelengths": int(n_w),
            "runtime_s": float(time.perf_counter() - t0),
            "peak_ram_mb": _peak_rss_mb(),
            "max_res": float("inf"),
            "max_res_lcp": float("inf"),
            "max_cons": float("inf"),
            "status": "FAILED",
            "error_msg": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(),
            "wavelengths_nm": wvs,
            "T_RCP": nan_arr.copy(),
            "T_LCP": nan_arr.copy(),
            "R_RCP": nan_arr.copy(),
            "R_LCP": nan_arr.copy(),
            "T_total": nan_arr.copy(),
            "R_total": nan_arr.copy(),
            "cd": nan_arr.copy(),
            "energy_residual": nan_arr.copy(),
        }


def _mp_isolated_entry(job: dict, out_q) -> None:
    out_q.put(_worker_sim(job))


def run_isolated(job: dict, timeout_s: float) -> dict:
    """Run one job in a freshly spawned isolated process (mandatory for N_m = 3)."""
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    proc = ctx.Process(target=_mp_isolated_entry, args=(job, q))
    proc.start()
    proc.join(timeout=timeout_s)
    if proc.is_alive():
        proc.terminate()
        proc.join(timeout=5)
        if proc.is_alive():
            proc.kill()
            proc.join()
        wvs = np.asarray(job["wavelengths_nm"], dtype=float)
        nan_arr = np.full(len(wvs), np.nan, dtype=float)
        return {
            "key": str(job["key"]),
            "label": str(job.get("label", job["key"])),
            "N_m": int(job["n_m"]),
            "status": "ABORTED_TIMEOUT",
            "runtime_s": float(timeout_s),
            "peak_ram_mb": float("nan"),
            "max_res": float("inf"),
            "max_res_lcp": float("inf"),
            "max_cons": float("inf"),
            "error_msg": f"Exceeded {timeout_s:.0f}s timeout",
            "wavelengths_nm": wvs,
            "T_RCP": nan_arr.copy(),
            "T_LCP": nan_arr.copy(),
            "R_RCP": nan_arr.copy(),
            "R_LCP": nan_arr.copy(),
            "T_total": nan_arr.copy(),
            "R_total": nan_arr.copy(),
            "cd": nan_arr.copy(),
            "energy_residual": nan_arr.copy(),
        }
    return q.get()


def run_parallel_nm2(jobs: list[dict], workers: int = 6) -> dict[str, dict]:
    """Run N_m = 2 jobs in parallel across up to `workers` processes."""
    if not jobs:
        return {}
    out: dict[str, dict] = {}
    n_w = min(workers, len(jobs))
    with ProcessPoolExecutor(max_workers=n_w) as pool:
        futs = {pool.submit(_worker_sim, job): job["key"] for job in jobs}
        for fut in as_completed(futs):
            rec = fut.result()
            out[rec["key"]] = rec
            print(
                f"    [Done {rec['key']}] status={rec['status']} | {rec['runtime_s']:.1f}s "
                f"| RAM={rec['peak_ram_mb']:.0f} MiB | max_res={rec['max_res']:.2e}",
                flush=True,
            )
    return out


# ---------------------------------------------------------------------------
# Atomic Checkpoint Store (stage4_validation.npz)
# ---------------------------------------------------------------------------
ARRAY_FIELDS = (
    "wavelengths_nm",
    "T_RCP",
    "T_LCP",
    "R_RCP",
    "R_LCP",
    "T_total",
    "R_total",
    "cd",
    "energy_residual",
)


def _strip_arrays(rec: dict) -> dict:
    return {k: v for k, v in rec.items() if k not in ARRAY_FIELDS and k != "traceback"}


def load_stage4_checkpoint(npz_path: Path) -> dict[str, dict]:
    """Load any previously completed Stage 4 runs from stage4_validation.npz."""
    if not npz_path.exists():
        return {}
    d = np.load(npz_path, allow_pickle=False)
    if "records_meta_json" not in d:
        return {}
    meta_map = json.loads(str(d["records_meta_json"]))
    records: dict[str, dict] = {}
    for key, meta in meta_map.items():
        rec = dict(meta)
        for f in ARRAY_FIELDS:
            ak = f"{key}__{f}"
            if ak in d:
                rec[f] = np.asarray(d[ak], dtype=float)
        records[key] = rec
    return records


def save_stage4_checkpoint(npz_path: Path, records: dict[str, dict]) -> None:
    """Atomically save all Stage 4 raw spectral arrays & run metadata to stage4_validation.npz."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, np.ndarray] = {}
    meta_map: dict[str, dict] = {}
    for key, rec in sorted(records.items()):
        meta_map[key] = _strip_arrays(rec)
        for f in ARRAY_FIELDS:
            if f in rec and rec[f] is not None:
                arrays[f"{key}__{f}"] = np.asarray(rec[f], dtype=float)
    arrays["records_meta_json"] = np.array(json.dumps(meta_map, indent=2))
    tmp = npz_path.with_name(npz_path.stem + ".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, npz_path)


# ---------------------------------------------------------------------------
# High-Resolution Core & Robustness Diagnostics
# ---------------------------------------------------------------------------
def analyze_highres_core(
    wvs: np.ndarray,
    r_tot: np.ndarray,
    t_tot: np.ndarray,
    r_rcp: np.ndarray,
    r_lcp: np.ndarray,
    t_rcp: np.ndarray,
    t_lcp: np.ndarray,
    cd: np.ndarray,
    target_nm: float,
) -> dict:
    """Analyze a single 0.05 nm N_m = 3 resonance core window."""
    pks, _ = find_peaks(r_tot, prominence=0.05)
    if len(pks) > 0:
        pidx = int(pks[int(np.argmax(r_tot[pks]))])
    else:
        pidx = int(np.argmax(r_tot))

    lam_pk = float(wvs[pidx])
    r_pk = float(r_tot[pidx])
    t_at_pk = float(t_tot[pidx])
    t_min_idx = int(np.argmin(t_tot))
    t_min = float(t_tot[t_min_idx])
    lam_t_min = float(wvs[t_min_idx])

    q_val, fwhm_nm = compute_fwhm_q_lambda(wvs, r_tot, pidx)

    # Half-max left/right crossings explicitly for plotting
    half = 0.5 * r_pk
    l_idx = pidx
    while l_idx > 0 and r_tot[l_idx] > half:
        l_idx -= 1
    if r_tot[l_idx] <= half and l_idx < pidx:
        denom = float(r_tot[l_idx + 1] - r_tot[l_idx])
        lam_l = float(wvs[l_idx]) if denom == 0 else float(wvs[l_idx] + (half - r_tot[l_idx]) / denom * (wvs[l_idx + 1] - wvs[l_idx]))
    else:
        lam_l = float("nan")

    r_idx = pidx
    while r_idx < len(wvs) - 1 and r_tot[r_idx] > half:
        r_idx += 1
    if r_tot[r_idx] <= half and r_idx > pidx:
        denom = float(r_tot[r_idx] - r_tot[r_idx - 1])
        lam_r = float(wvs[r_idx]) if denom == 0 else float(wvs[r_idx - 1] + (half - r_tot[r_idx - 1]) / denom * (wvs[r_idx] - wvs[r_idx - 1]))
    else:
        lam_r = float("nan")

    # Locate red-side Fano minimum (local minimum right of peak)
    right_slice = r_tot[pidx:]
    fano_rel = int(np.argmin(right_slice))
    fano_idx = pidx + fano_rel
    lam_fano_min = float(wvs[fano_idx])
    r_fano_min = float(r_tot[fano_idx])

    # Polarization & chirality at peak and across core
    r_rcp_pk = float(r_rcp[pidx])
    r_lcp_pk = float(r_lcp[pidx])
    t_rcp_pk = float(t_rcp[pidx])
    t_lcp_pk = float(t_lcp[pidx])
    cd_pk = float(cd[pidx])
    r_sum_pk = r_rcp_pk + r_lcp_pk
    cd_r_pk = float((r_rcp_pk - r_lcp_pk) / r_sum_pk) if r_sum_pk > 1e-12 else 0.0
    max_abs_cd_core = float(np.nanmax(np.abs(cd)))
    max_abs_dR_pol = float(np.nanmax(np.abs(r_rcp - r_lcp)))

    # Extinction ratio (notch rejection in dB): -10 log10(T_min)
    er_db = float(-10.0 * np.log10(max(t_min, 1e-12)))

    return {
        "target_nm": float(target_nm),
        "lam_peak": lam_pk,
        "err_nm": float(lam_pk - target_nm),
        "R_peak": r_pk,
        "T_at_peak": t_at_pk,
        "T_min": t_min,
        "lam_T_min": lam_t_min,
        "notch_rejection_dB": er_db,
        "FWHM_nm": float(fwhm_nm),
        "Q": float(q_val),
        "lam_half_left": lam_l,
        "lam_half_right": lam_r,
        "lam_fano_min_red": lam_fano_min,
        "R_fano_min_red": r_fano_min,
        "R_RCP_at_peak": r_rcp_pk,
        "R_LCP_at_peak": r_lcp_pk,
        "T_RCP_at_peak": t_rcp_pk,
        "T_LCP_at_peak": t_lcp_pk,
        "abs_R_RCP_minus_LCP_at_peak": float(abs(r_rcp_pk - r_lcp_pk)),
        "cd_T_at_peak": cd_pk,
        "cd_R_at_peak": cd_r_pk,
        "max_abs_cd_T_in_core": max_abs_cd_core,
        "max_abs_dR_pol_in_core": max_abs_dR_pol,
    }


def load_b25_stage2b_reference() -> dict:
    """Load exact Track B #25 N_m = 2 spectrum & metrics from Stage 2B checkpoint."""
    d = np.load(STAGE2B_NPZ_PATH, allow_pickle=False)
    mask = (d["track"] == "B") & (d["track_eval_idx"] == 25)
    idx = int(np.where(mask)[0][0])
    wvs = np.asarray(d["wavelengths_nm"], dtype=float)
    r_tot = np.asarray(d["R_total"][idx], dtype=float)
    t_tot = np.asarray(d["T_total"][idx], dtype=float)
    r_rcp = np.asarray(d["R_RCP"][idx], dtype=float)
    r_lcp = np.asarray(d["R_LCP"][idx], dtype=float)
    t_rcp = np.asarray(d["T_RCP"][idx], dtype=float)
    t_lcp = np.asarray(d["T_LCP"][idx], dtype=float)
    cd = np.asarray(d["cd"][idx], dtype=float)
    metrics_2b = compute_stage2b_metrics(
        wvs, r_tot, float(d["a_nm"][idx]), float(d["t_nm"][idx]), float(d["r_nm"][idx]), float(d["d_nm"][idx])
    )
    return {
        "a_nm": float(d["a_nm"][idx]),
        "t_nm": float(d["t_nm"][idx]),
        "r_nm": float(d["r_nm"][idx]),
        "theta_deg": float(d["theta_deg"][idx]),
        "d_nm": float(d["d_nm"][idx]),
        "max_res": float(d["max_res"][idx]),
        "max_res_lcp": float(d["max_res_lcp"][idx]),
        "wavelengths_nm": wvs,
        "R_total": r_tot,
        "T_total": t_tot,
        "R_RCP": r_rcp,
        "R_LCP": r_lcp,
        "T_RCP": t_rcp,
        "T_LCP": t_lcp,
        "cd": cd,
        "metrics_2b": metrics_2b,
    }


def extract_polarization_at_peaks(
    wvs: np.ndarray,
    r_tot: np.ndarray,
    r_rcp: np.ndarray,
    r_lcp: np.ndarray,
    t_rcp: np.ndarray,
    t_lcp: np.ndarray,
    cd: np.ndarray,
    win_532: tuple[float, float] = WIN_532,
    win_633: tuple[float, float] = WIN_633,
) -> dict:
    """Extract RCP/LCP reflection, transmission, and CD at 532 and 633 nm peaks."""
    out = {}
    for band, win in (("532", win_532), ("633", win_633)):
        pidx, lam_pk, r_pk, q_pk = _find_strongest_peak_in_window(wvs, r_tot, win)
        r_r = float(r_rcp[pidx])
        r_l = float(r_lcp[pidx])
        t_r = float(t_rcp[pidx])
        t_l = float(t_lcp[pidx])
        cd_t = float(cd[pidx])
        cd_r = float((r_r - r_l) / (r_r + r_l)) if (r_r + r_l) > 1e-12 else 0.0
        # Local window around peak (+-2 nm) for max polarization splitting / CD
        loc = (wvs >= lam_pk - 2.0) & (wvs <= lam_pk + 2.0)
        out[band] = {
            "lam_peak": lam_pk,
            "R_total": r_pk,
            "Q": q_pk,
            "R_RCP": r_r,
            "R_LCP": r_l,
            "T_RCP": t_r,
            "T_LCP": t_l,
            "dR_RCP_minus_LCP": float(r_r - r_l),
            "dT_RCP_minus_LCP": float(t_r - t_l),
            "cd_T": cd_t,
            "cd_R": cd_r,
            "max_abs_cd_T_pm2nm": float(np.nanmax(np.abs(cd[loc]))),
            "max_abs_dR_pol_pm2nm": float(np.nanmax(np.abs(r_rcp[loc] - r_lcp[loc]))),
        }
    return out


def analyze_angular_splitting(wvs: np.ndarray, r_tot: np.ndarray, win: tuple[float, float]) -> list[dict]:
    """Detect all prominent reflection peaks (prominence >= 0.05, height >= 0.25) in `win`."""
    pks, props = find_peaks(r_tot, height=0.25, prominence=0.05)
    found = []
    for p, h, prom in zip(pks, props["peak_heights"], props["prominences"]):
        lam = float(wvs[int(p)])
        if win[0] <= lam <= win[1]:
            q_val, fwhm = compute_fwhm_q_lambda(wvs, r_tot, int(p))
            found.append({
                "lam_nm": lam,
                "R": float(h),
                "prominence": float(prom),
                "Q": float(q_val),
                "FWHM_nm": float(fwhm),
            })
    found.sort(key=lambda x: x["R"], reverse=True)
    return found


def find_dispersive_shifted_peaks(wvs: np.ndarray, r_tot: np.ndarray) -> dict:
    """Locate the shifted 532-band and 633-band peaks under dispersive LPCVD Si3N4
    (n ~ 2.04-2.06 vs 2.00 shifts resonances redward by ~8-16 nm).
    """
    # Search generous redshifted windows: [534, 558] nm and [634, 658] nm
    p1_idx, lam1, r1, q1 = _find_strongest_peak_in_window(wvs, r_tot, (534.0, 558.0))
    p2_idx, lam2, r2, q2 = _find_strongest_peak_in_window(wvs, r_tot, (634.0, 658.0))
    ratio = float(lam2 / lam1) if lam1 > 0 else float("nan")
    ratio_err_pct = float((ratio - TARGET_RATIO) / TARGET_RATIO * 100.0)
    # Geometric mean scale factor minimizing relative error on both bands, plus band-specific scales
    s_532 = float(TARGET_LAM_532 / lam1)
    s_633 = float(TARGET_LAM_633 / lam2)
    s_geom = float(np.sqrt(s_532 * s_633))
    return {
        "lam_532_disp": lam1,
        "R_532_disp": r1,
        "Q_532_disp": q1,
        "lam_633_disp": lam2,
        "R_633_disp": r2,
        "Q_633_disp": q2,
        "ratio_disp": ratio,
        "ratio_err_pct": ratio_err_pct,
        "scale_532": s_532,
        "scale_633": s_633,
        "scale_geom": s_geom,
        "a_pp_532_nm": B25_A_NM * s_532,
        "a_pp_633_nm": B25_A_NM * s_633,
        "a_pp_geom_nm": B25_A_NM * s_geom,
        "t_pp_geom_nm": B25_T_NM * s_geom,
        "r_pp_geom_nm": B25_R_NM * s_geom,
        "d_pp_geom_nm": B25_D_NM * s_geom,
        "predicted_relock_532_nm": lam1 * s_geom,
        "predicted_relock_633_nm": lam2 * s_geom,
    }


def solve_active_recovery(dlam_532: float, dlam_633: float) -> dict:
    """Solve 2x2 linear tuning system for (delta_d_nm, delta_theta_deg) to cancel
    a lithographic shift (dlam_532, dlam_633) using Stage 2B slopes:
        dlam_532 + 0.150 * dd + 0.010 * dth = 0
        dlam_633 + 0.150 * dd - 0.210 * dth = 0
    """
    A = np.array([
        [STAGE2B_DLAM532_DD, STAGE2B_DLAM532_DTH],
        [STAGE2B_DLAM633_DD, STAGE2B_DLAM633_DTH],
    ], dtype=float)
    b = np.array([-dlam_532, -dlam_633], dtype=float)
    sol = np.linalg.solve(A, b)
    dd_nm = float(sol[0])
    dth_deg = float(sol[1])
    new_d = B25_D_NM + dd_nm
    new_th = B25_THETA_DEG + dth_deg
    # Check whether recovered operating point stays inside high-Q basin
    # (d >= 165 nm, d <= 185 nm, theta in [11.0, 13.8] deg)
    in_basin_exact = bool((165.0 <= new_d <= 185.0) and (11.0 <= new_th <= 13.8))
    # Also compute gap-only common-mode recovery (minimizing RMS error on both bands)
    dd_gap_only = float(-0.5 * (dlam_532 + dlam_633) / 0.150)
    res_532_gap = float(dlam_532 + 0.150 * dd_gap_only)
    res_633_gap = float(dlam_633 + 0.150 * dd_gap_only)
    return {
        "delta_d_nm": dd_nm,
        "delta_theta_deg": dth_deg,
        "recovered_d_nm": new_d,
        "recovered_theta_deg": new_th,
        "in_highQ_basin": in_basin_exact,
        "gap_only_delta_d_nm": dd_gap_only,
        "gap_only_recovered_d_nm": B25_D_NM + dd_gap_only,
        "gap_only_residual_532_nm": res_532_gap,
        "gap_only_residual_633_nm": res_633_gap,
    }


# ---------------------------------------------------------------------------
# Self-Test (Verifying Extended Exact Solver vs. RCWA4D Reference)
# ---------------------------------------------------------------------------
def run_self_test() -> None:
    print("=== Stage 4 Self-Test ===", flush=True)
    wvs_264 = build_clustered_wavelength_grid()
    w532, w633, w152 = build_nm3_highres_grid()
    assert len(wvs_264) == 264
    assert len(w152) == 152
    print(f"  Grids OK: 264-pt clustered [{wvs_264[0]}, {wvs_264[-1]}] nm | 152-pt N_m=3 (0.05 nm)", flush=True)

    # Check Luke et al. 2015 Sellmeier values
    n532 = si3n4_luke2015_n(532.0)
    n633 = si3n4_luke2015_n(633.0)
    assert abs(n532 - 2.0559) < 1e-3 and abs(n633 - 2.0394) < 1e-3
    print(f"  Luke et al. 2015 Sellmeier OK: n(532 nm)={n532:.6f}, n(633 nm)={n633:.6f}", flush=True)

    # Cross-check simulate_design_exact_ext against rcwa4d.simulate_design at oblique theta_inc = 5 deg
    params = DesignParams(
        theta_deg=B25_THETA_DEG,
        thickness=B25_T_NM / B25_A_NM,
        gap=B25_D_NM / B25_A_NM,
        radius=B25_R_NM / B25_A_NM,
    )
    test_wvs = np.array([533.0, 633.6], dtype=float)
    res_ref = simulate_design(params, test_wvs, a_nm=B25_A_NM, N=2, theta_inc_deg=5.0, phi_inc_deg=0.0)
    res_ext = simulate_design_exact_ext(params, test_wvs, a_nm=B25_A_NM, N=2, theta_inc_deg=5.0, phi_inc_deg=0.0)
    diff_obl = max(
        float(np.max(np.abs(res_ref.R_RCP - res_ext.R_RCP))),
        float(np.max(np.abs(res_ref.R_LCP - res_ext.R_LCP))),
        float(np.max(np.abs(res_ref.T_RCP - res_ext.T_RCP))),
        float(np.max(np.abs(res_ref.T_LCP - res_ext.T_LCP))),
    )
    res_e = float(np.max(res_ext.energy_residual()))
    print(f"  Oblique 5 deg parity vs rcwa4d: max |Delta R, T| = {diff_obl:.3e} | energy_res = {res_e:.3e}", flush=True)
    assert diff_obl < 1e-12, f"Oblique solver mismatch: {diff_obl}"
    assert res_e < 1e-10, f"Oblique energy residual too large: {res_e}"

    # Cross-check dispersive convmat2D linearity against direct rcwa4d solve at 532.0 nm
    lam_t = 532.0
    eps_t = float(si3n4_luke2015_eps(lam_t))
    eps_map = square_lattice_holes(eps_t, params.radius, 1.0, EPS_RESOLUTION)
    obj_direct = rcwa(
        epsr_list=[eps_map, None, eps_map],
        thickness_list=[params.thickness, params.gap, params.thickness],
        orientation_list=[1, 1, 2],
        gap_layer_indices=[1],
        twist=float(np.deg2rad(params.theta_deg)),
        N=2,
        M=2,
        a=1.0,
        verbose=0,
    )
    obj_direct.set_freq_k(float(B25_A_NM / lam_t), (0.0, 0.0))
    (r_rcp_d, t_rcp_d), _ = obj_direct.get_RT(*RCP)
    (r_lcp_d, t_lcp_d), _ = obj_direct.get_RT(*LCP)
    res_disp = simulate_design_exact_ext(
        params, np.array([lam_t]), a_nm=B25_A_NM, N=2, eps_slab_fn=si3n4_luke2015_eps
    )
    diff_disp = max(
        abs(float(r_rcp_d) - float(res_disp.R_RCP[0])),
        abs(float(r_lcp_d) - float(res_disp.R_LCP[0])),
        abs(float(t_rcp_d) - float(res_disp.T_RCP[0])),
        abs(float(t_lcp_d) - float(res_disp.T_LCP[0])),
    )
    print(f"  Dispersive Sellmeier parity vs rcwa4d: max |Delta R, T| = {diff_disp:.3e}", flush=True)
    assert diff_disp < 1e-12, f"Dispersive solver mismatch: {diff_disp}"
    print("  ALL SELF-TESTS PASSED!", flush=True)


# ---------------------------------------------------------------------------
# Publication-Grade Plotting
# ---------------------------------------------------------------------------
def generate_stage4_plots(
    records: dict[str, dict],
    b25_ref: dict,
    analysis: dict,
) -> None:
    """Generate stage4_nm3_highres_fano.png and stage4_robustness_suite.png."""
    plt.rcParams.update({
        "font.size": 9.5,
        "axes.titlesize": 10.2,
        "axes.labelsize": 9.5,
        "legend.fontsize": 8.0,
    })

    # ======================================================================
    # Plot 1: 0.05 nm N_m = 3 Ultra-High-Resolution Fano Notch Zooms
    # ======================================================================
    nm3_keys = [k for k in ("b_nm3_b25", "b_nm3_b25_trim") if k in records]
    if "b_nm3_new_winner" in records:
        nm3_keys.append("b_nm3_new_winner")

    n_rows = len(nm3_keys)
    fig1, axes1 = plt.subplots(n_rows, 2, figsize=(13.6, 4.5 * n_rows), dpi=200)
    if n_rows == 1:
        axes1 = np.array([axes1])
    plt.subplots_adjust(hspace=0.38, wspace=0.22)

    w532_ref = b25_ref["wavelengths_nm"]
    r_tot_nm2 = b25_ref["R_total"]
    m2_532 = (w532_ref >= 530.5) & (w532_ref <= 535.0)
    m2_633 = (w532_ref >= 631.0) & (w532_ref <= 636.0)

    for row_i, key in enumerate(nm3_keys):
        rec = records[key]
        w_all = rec["wavelengths_nm"]
        w1, w2 = w_all[:71], w_all[71:]
        r_tot = rec["R_total"]
        t_tot = rec["T_total"]
        r_rcp = rec["R_RCP"]
        r_lcp = rec["R_LCP"]

        core_info = analysis["part_b_nm3_highres"]["designs"][key]
        for col_i, (band, slc, w_sub, tgt, col_tgt) in enumerate((
            ("532", slice(0, 71), w1, 532.0, "#2A9D8F"),
            ("633", slice(71, 152), w2, 633.0, "#E76F51"),
        )):
            ax = axes1[row_i, col_i]
            ci = core_info[f"band_{band}"]
            rt = r_tot[slc]
            tt = t_tot[slc]
            rr = r_rcp[slc]
            rl = r_lcp[slc]

            ax.axvline(tgt, color=col_tgt, ls="--", lw=1.3, alpha=0.85, label=f"Target {tgt:.0f} nm")
            ax.plot(w_sub, rt, color="#1D3557", lw=2.2, label="$R_{\\mathrm{total}}$ ($N_m=3$, 0.05 nm)", zorder=4)
            ax.plot(w_sub, tt, color="#457B9D", lw=1.7, ls="-.", label="$T_{\\mathrm{total}}$ notch ($N_m=3$)", zorder=3)
            ax.plot(w_sub, rr, color="#E63946", lw=1.1, ls=":", alpha=0.9, label="$R_{\\mathrm{RCP}}$", zorder=5)
            ax.plot(w_sub, rl, color="#F4A261", lw=1.1, ls=(0, (3, 2)), alpha=0.9, label="$R_{\\mathrm{LCP}}$", zorder=5)

            if key == "b_nm3_b25":
                m2 = m2_532 if band == "532" else m2_633
                ax.scatter(
                    w532_ref[m2], r_tot_nm2[m2],
                    color="#777777", s=16, alpha=0.55, marker="x",
                    label="$R_{\\mathrm{total}}$ ($N_m=2$, 0.20 nm)", zorder=2,
                )

            # Mark peak, T_min, and FWHM bar
            lam_pk = ci["lam_peak"]
            r_pk = ci["R_peak"]
            t_min = ci["T_min"]
            lam_tmin = ci["lam_T_min"]
            ax.scatter([lam_pk], [r_pk], color="#1D3557", s=40, zorder=6)
            ax.scatter([lam_tmin], [t_min], color="#457B9D", marker="v", s=48, zorder=6)

            if np.isfinite(ci["lam_half_left"]) and np.isfinite(ci["lam_half_right"]):
                y_half = 0.5 * r_pk
                ax.annotate(
                    "",
                    xy=(ci["lam_half_right"], y_half),
                    xytext=(ci["lam_half_left"], y_half),
                    arrowprops=dict(arrowstyle="<->", color="#264653", lw=1.4),
                )
                # Place FWHM text neatly away from T_min marker
                if band == "532":
                    fwhm_y, fwhm_va = y_half - 0.045, "top"
                    fwhm_x = 0.5 * (ci["lam_half_left"] + ci["lam_half_right"]) + 0.05
                else:
                    fwhm_y, fwhm_va = y_half + 0.045, "bottom"
                    fwhm_x = 0.5 * (ci["lam_half_left"] + ci["lam_half_right"])
                ax.text(
                    fwhm_x,
                    fwhm_y,
                    f"FWHM = {ci['FWHM_nm']:.2f} nm\nQ = {ci['Q']:.1f}",
                    ha="center", va=fwhm_va, fontsize=7.8, fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#264653", alpha=0.92),
                    zorder=7,
                )

            # Summary annotation box (top-left for 532, top-right for 633 to avoid peak overlap)
            box_txt = (
                f"$\\lambda_{{pk}}$ = {lam_pk:.2f} nm ({ci['err_nm']:+.2f})\n"
                f"$R_{{pk}}$ = {r_pk:.3f} | $T_{{\\min}}$ = {t_min:.3f} ({ci['notch_rejection_dB']:.1f} dB)\n"
                f"$R_{{\\mathrm{{RCP}}}}/R_{{\\mathrm{{LCP}}}}$ = {ci['R_RCP_at_peak']:.3f} / {ci['R_LCP_at_peak']:.3f}\n"
                f"$|\\Delta R_{{\\mathrm{{pol}}}}|$ = {ci['abs_R_RCP_minus_LCP_at_peak']:.4f} | CD$_T$ = {ci['cd_T_at_peak']:+.4f}"
            )
            if band == "532":
                bx, bha = 0.02, "left"
            else:
                bx, bha = 0.98, "right"
            ax.text(
                bx, 0.97, box_txt, transform=ax.transAxes,
                va="top", ha=bha, fontsize=7.5,
                bbox=dict(boxstyle="round,pad=0.28", fc="#FAF9F6", ec="#CCCCCC", alpha=0.94),
                zorder=8,
            )

            short_name = "B #25 Baseline (a=448.0 nm)" if key == "b_nm3_b25" else (
                "B #25-trim (-0.11%, a=447.5 nm)" if key == "b_nm3_b25_trim" else rec["label"]
            )
            ax.set_title(f"{short_name} — {band} nm Band ($N_m = 3$, $\\Delta\\lambda = 0.05$ nm)", fontweight="bold")
            ax.set_xlabel("Wavelength $\\lambda$ (nm)")
            ax.set_ylabel("Reflectance / Transmittance")
            if key == "b_nm3_b25_trim" and band == "633" and "b_nm3_b25_trim_left_ext" in records:
                ext = records["b_nm3_b25_trim_left_ext"]
                ax.plot(ext["wavelengths_nm"], ext["R_total"], color="#1D3557", lw=2.2, zorder=4)
                ax.plot(ext["wavelengths_nm"], ext["T_total"], color="#457B9D", lw=1.7, ls="-.", zorder=3)
                ax.set_xlim(float(ext["wavelengths_nm"][0]), float(w_sub[-1]))
            else:
                ax.set_xlim(float(w_sub[0]), float(w_sub[-1]))
            ax.set_ylim(-0.04, 1.12)
            ax.grid(True, alpha=0.25)
            leg_loc = "lower left" if band == "532" else "lower right"
            ax.legend(loc=leg_loc, fontsize=7.1, framealpha=0.90, ncol=2)

    fig1.suptitle(
        "Stage 4 Part B: Ultra-High-Resolution (0.05 nm) $N_m = 3$ Fano Notch & Polarization Verification",
        fontsize=12.5, fontweight="bold", y=0.99,
    )
    fig1.savefig(PLOT_NM3_PATH, bbox_inches="tight")
    plt.close(fig1)

    # ======================================================================
    # Plot 2: 4-Panel Practical Physical & Fabrication Robustness Suite
    # ======================================================================
    fig2, axes2 = plt.subplots(2, 2, figsize=(14.2, 10.4), dpi=200)
    plt.subplots_adjust(hspace=0.34, wspace=0.24)

    # --- Panel A: Closed-Loop Stage 3 Surrogate vs. RCWA4D (S1, S2, B #25) ---
    ax_a = axes2[0, 0]
    pa = analysis["part_a_surrogate_check"]
    names_a = ["B #25\n(12.29°, 166.7 nm)", "S1 Grid Peak\n(11.67°, 166.8 nm)", "S2 Novel Lobe\n(12.73°, 166.5 nm)"]
    true_scores = [
        pa["b25_reference"]["Score_2B"],
        pa["candidates"]["S1"]["rcwa4d"]["Score_2B"],
        pa["candidates"]["S2"]["rcwa4d"]["Score_2B"],
    ]
    pred_scores = [
        pa["b25_reference"].get("stage3_cv_pred_Score_2B", np.nan),
        pa["candidates"]["S1"]["stage3_pred"]["Score_2B"],
        pa["candidates"]["S2"]["stage3_pred"]["Score_2B"],
    ]
    x_a = np.arange(len(names_a))
    w_bar = 0.34
    bars_pred = ax_a.bar(x_a - w_bar / 2, pred_scores, width=w_bar, color="#5B8FF9", edgecolor="#1D3557", label="Stage 3 SpectralFiLMNet Pred")
    bars_true = ax_a.bar(x_a + w_bar / 2, true_scores, width=w_bar, color="#E76F51", edgecolor="#1D3557", label="True RCWA4D ($N_m=2$)")
    for b in list(bars_pred) + list(bars_true):
        h = b.get_height()
        if np.isfinite(h):
            ax_a.text(b.get_x() + b.get_width() / 2, h + 0.012, f"{h:.4f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    ax_a.set_xticks(x_a)
    ax_a.set_xticklabels(names_a, fontsize=8.5)
    ax_a.set_ylim(0.0, 0.72)
    ax_a.set_ylabel("Score_Stage2B")
    ax_a.set_title("A. Closed-Loop Stage 3 Surrogate Verification ($N_m=2$)", fontweight="bold")
    ax_a.grid(True, axis="y", alpha=0.25)
    ax_a.legend(loc="lower right", framealpha=0.92)

    # Annotate exact peak comparison in Panel A
    s1_r = pa["candidates"]["S1"]["rcwa4d"]
    s2_r = pa["candidates"]["S2"]["rcwa4d"]
    ax_a.text(
        0.02, 0.97,
        f"S1 true: $\\lambda$={s1_r['lam_532']:.1f}/{s1_r['lam_633']:.1f}, R={s1_r['R_532']:.2f}/{s1_r['R_633']:.2f}, Q={s1_r['Q_532']:.0f}/{s1_r['Q_633']:.0f}\n"
        f"S2 true: $\\lambda$={s2_r['lam_532']:.1f}/{s2_r['lam_633']:.1f}, R={s2_r['R_532']:.2f}/{s2_r['R_633']:.2f}, Q={s2_r['Q_532']:.0f}/{s2_r['Q_633']:.0f}",
        transform=ax_a.transAxes, va="top", ha="left", fontsize=7.4,
        bbox=dict(boxstyle="round,pad=0.25", fc="#FAF9F6", ec="#CCCCCC", alpha=0.92),
    )

    # --- Panel B: Real LPCVD Si3N4 Material Dispersion vs Constant n = 2.00 ---
    ax_b = axes2[0, 1]
    disp_rec = records["c2_dispersion"]
    disp_info = analysis["part_c_robustness"]["c2_dispersion"]
    w_264 = b25_ref["wavelengths_nm"]
    ax_b.axvline(532.0, color="#2A9D8F", ls="--", lw=1.1, alpha=0.8)
    ax_b.axvline(633.0, color="#E76F51", ls="--", lw=1.1, alpha=0.8)
    ax_b.plot(w_264, b25_ref["R_total"], color="#1D3557", lw=1.6, label="Constant $n = 2.00$ (B #25)")
    ax_b.plot(w_264, disp_rec["R_total"], color="#E63946", lw=1.6, alpha=0.9, label="LPCVD Si$_3$N$_4$ Sellmeier (Luke 2015)")
    # Overlay refined zoom if present
    if "c2_dispersion_zoom" in records:
        zr = records["c2_dispersion_zoom"]
        zw = zr["wavelengths_nm"]
        mid = len(zw) // 2
        ax_b.plot(zw[:mid], zr["R_total"][:mid], color="#B5179E", lw=2.0, label="Disp. refined 0.20 nm zoom")
        ax_b.plot(zw[mid:], zr["R_total"][mid:], color="#B5179E", lw=2.0)

    # Shift arrows
    l532_d = disp_info["refined_lam_532"]
    l633_d = disp_info["refined_lam_633"]
    ax_b.annotate("", xy=(l532_d, 0.72), xytext=(533.0, 0.72), arrowprops=dict(arrowstyle="->", color="#2A9D8F", lw=1.6))
    ax_b.text(0.5 * (533.0 + l532_d), 0.75, f"+{l532_d - 533.0:.1f} nm", color="#2A9D8F", ha="center", fontsize=8.0, fontweight="bold")
    ax_b.annotate("", xy=(l633_d, 0.96), xytext=(633.6, 0.96), arrowprops=dict(arrowstyle="->", color="#E76F51", lw=1.6))
    ax_b.text(0.5 * (633.6 + l633_d), 0.99, f"+{l633_d - 633.6:.1f} nm", color="#E76F51", ha="center", fontsize=8.0, fontweight="bold")

    ax_b.text(
        0.02, 0.97,
        f"$n(532)={disp_info['n_532']:.3f}$, $n(633)={disp_info['n_633']:.3f}$\n"
        f"Ratio: {disp_info['const_ratio']:.5f} $\\to$ {disp_info['refined_ratio']:.5f} ({disp_info['ratio_delta_pct']:+.2f}%)\n"
        f"Re-lock scale trim: $a'' = {disp_info['relock_a_pp_nm']:.1f}$ nm ({disp_info['relock_shift_pct']:+.2f}%)",
        transform=ax_b.transAxes, va="top", ha="left", fontsize=7.6,
        bbox=dict(boxstyle="round,pad=0.25", fc="#FAF9F6", ec="#CCCCCC", alpha=0.92),
    )
    ax_b.set_xlim(500.0, 660.0)
    ax_b.set_ylim(-0.03, 1.08)
    ax_b.set_xlabel("Wavelength $\\lambda$ (nm)")
    ax_b.set_ylabel("Total Reflectance $R_{\\mathrm{total}}$")
    ax_b.set_title("B. Material Dispersion Shift (Luke et al. 2015 Si$_3$N$_4$)", fontweight="bold")
    ax_b.grid(True, alpha=0.25)
    ax_b.legend(loc="lower left", fontsize=7.6, framealpha=0.9)

    # --- Panel C: Off-Normal Incidence / Angular Acceptance Cone ---
    ax_c = axes2[1, 0]
    ang_rows = analysis["part_c_robustness"]["c3_off_normal"]["sweep"]
    thetas = np.array([r["theta_inc_deg"] for r in ang_rows], dtype=float)
    r532_a = np.array([r["R_532"] for r in ang_rows], dtype=float)
    r633_a = np.array([r["R_633"] for r in ang_rows], dtype=float)
    r532_fix = np.array([r["R_at_b25_533p0"] for r in ang_rows], dtype=float)
    r633_fix = np.array([r["R_at_b25_633p6"] for r in ang_rows], dtype=float)
    sc_a = np.array([r["Score_2B"] for r in ang_rows], dtype=float)

    ax_c.axvspan(0.0, 0.5, color="#2A9D8F", alpha=0.10, label="Dual-band cone ($\\leq 0.5^\\circ$)")
    ax_c.axvspan(0.5, 1.0, color="#E76F51", alpha=0.08, label="633 nm cone ($\\leq 1.0^\\circ$)")
    ax_c.plot(thetas, r633_a, "o-", color="#E76F51", lw=2.1, ms=6, label="$R_{633}$ (band peak)")
    ax_c.plot(thetas, r633_fix, "o:", color="#B5179E", lw=1.4, ms=4.5, label="$R(633.6\\,\\mathrm{nm})$ fixed")
    ax_c.plot(thetas, r532_a, "s-", color="#2A9D8F", lw=2.1, ms=6, label="$R_{532}$ (band peak)")
    ax_c.plot(thetas, r532_fix, "s:", color="#264653", lw=1.4, ms=4.5, label="$R(533.0\\,\\mathrm{nm})$ fixed")
    ax_c.plot(thetas, sc_a, "^--", color="#1D3557", lw=1.8, ms=6, label="Score_2B")
    ax_c.text(
        0.98, 0.97,
        "$\\theta_{\\mathrm{inc}} = 0.5^\\circ$: $R=0.52/0.91$, Score=0.467\n"
        "$\\theta_{\\mathrm{inc}} = 1.0^\\circ$: 532 splits 1.0 nm; $R_{633}=0.90$\n"
        "$\\theta_{\\mathrm{inc}} \\geq 2.0^\\circ$: 633 splits 1.6–3.6 nm",
        transform=ax_c.transAxes, va="top", ha="right", fontsize=7.4,
        bbox=dict(boxstyle="round,pad=0.25", fc="#FAF9F6", ec="#CCCCCC", alpha=0.92),
    )
    ax_c.set_xlabel("Incident Polar Angle $\\theta_{\\mathrm{inc}}$ (deg, $\\phi_{\\mathrm{inc}}=0^\\circ$)")
    ax_c.set_ylabel("Reflectance / Score_2B")
    ax_c.set_xlim(-0.15, 5.25)
    ax_c.set_ylim(-0.03, 1.05)
    ax_c.grid(True, alpha=0.25)
    ax_c.legend(loc="center right", fontsize=7.2, framealpha=0.92, ncol=1)
    ax_c.set_title("C. Off-Normal Angular Acceptance Cone ($0^\\circ$–$5^\\circ$)", fontweight="bold")

    # --- Panel D: Lithographic Tolerance (Delta t, Delta r = +-2.0 nm) ---
    ax_d = axes2[1, 1]
    lith = analysis["part_c_robustness"]["c4_lithographic_tolerance"]
    corner_order = ["c4_t_minus2", "c4_t_plus2", "c4_r_minus2", "c4_r_plus2"]
    corner_labels = ["$t - 2$ nm\n(122.5 nm)", "$t + 2$ nm\n(126.5 nm)", "$r - 2$ nm\n(82.3 nm)", "$r + 2$ nm\n(86.3 nm)"]
    d532_c = [lith["corners"][k]["dlam_532_nm"] for k in corner_order]
    d633_c = [lith["corners"][k]["dlam_633_nm"] for k in corner_order]
    q532_c = [lith["corners"][k]["Q_532"] for k in corner_order]
    q633_c = [lith["corners"][k]["Q_633"] for k in corner_order]

    x_d = np.arange(len(corner_order))
    wb = 0.34
    ax_d.axhline(0.0, color="#333333", lw=1.0)
    b1 = ax_d.bar(x_d - wb / 2, d532_c, width=wb, color="#2A9D8F", edgecolor="#1D3557", label="$\\Delta\\lambda_{532}$ (nm)")
    b2 = ax_d.bar(x_d + wb / 2, d633_c, width=wb, color="#E76F51", edgecolor="#1D3557", label="$\\Delta\\lambda_{633}$ (nm)")
    for bars, qs in ((b1, q532_c), (b2, q633_c)):
        for bar, qv in zip(bars, qs):
            h = bar.get_height()
            va = "bottom" if h >= 0 else "top"
            off = 0.12 if h >= 0 else -0.12
            q_str = f"Q={qv:.0f}" if np.isfinite(qv) else "Q=NaN"
            ax_d.text(
                bar.get_x() + bar.get_width() / 2, h + off,
                f"{h:+.1f}\n({q_str})", ha="center", va=va, fontsize=7.0, fontweight="bold",
            )

    sens = lith["sensitivities"]
    ax_d.text(
        0.02, 0.97,
        f"$\\partial\\lambda_{{532}}/\\partial t = {sens['dlam532_dt']:+.2f}$, $\\partial\\lambda_{{633}}/\\partial t = {sens['dlam633_dt']:+.2f}$ nm/nm\n"
        f"$\\partial\\lambda_{{532}}/\\partial r = {sens['dlam532_dr']:+.2f}$, $\\partial\\lambda_{{633}}/\\partial r = {sens['dlam633_dr']:+.2f}$ nm/nm",
        transform=ax_d.transAxes, va="top", ha="left", fontsize=7.6,
        bbox=dict(boxstyle="round,pad=0.25", fc="#FAF9F6", ec="#CCCCCC", alpha=0.92),
    )
    max_shift = max(abs(v) for v in d532_c + d633_c)
    ax_d.set_ylim(-max_shift * 1.48 - 0.5, max_shift * 1.55 + 0.8)
    ax_d.set_xticks(x_d)
    ax_d.set_xticklabels(corner_labels, fontsize=8.5)
    ax_d.set_ylabel("Resonance Shift $\\Delta\\lambda$ vs. B #25 (nm)")
    ax_d.set_title("D. Lithographic Corner Tolerance ($\\Delta t, \\Delta r = \\pm 2.0$ nm)", fontweight="bold")
    ax_d.grid(True, axis="y", alpha=0.25)
    ax_d.legend(loc="lower right", fontsize=7.8, framealpha=0.9)

    fig2.suptitle(
        "Stage 4 Parts A & C: Closed-Loop Surrogate Check & Experimental Robustness Stress Suite (Track B #25)",
        fontsize=12.5, fontweight="bold", y=0.99,
    )
    fig2.savefig(PLOT_ROBUST_PATH, bbox_inches="tight")
    plt.close(fig2)
    print(f"Saved plots:\n  - {PLOT_NM3_PATH}\n  - {PLOT_ROBUST_PATH}", flush=True)


# ---------------------------------------------------------------------------
# Full Stage 4 Orchestrator
# ---------------------------------------------------------------------------
def build_analysis_json(
    records: dict[str, dict],
    b25_ref: dict,
    nm3_probe: dict | None,
    wall_times: dict,
) -> dict:
    """Compile all Stage 4 Parts A, B, and C metrics into stage4_metrics.json."""
    with open(STAGE3_METRICS_PATH, "r", encoding="utf-8") as f:
        s3 = json.load(f)

    # --- Part A: Closed-Loop Surrogate Check ---
    s3_s1 = s3["dense_basin_map"]["basin_peak"]
    s3_s2 = s3["dense_basin_map"]["novel_candidate"]
    # Stage 3 out-of-fold CV prediction for B #25 (index 25 in Track B)
    b25_cv_pred = float(s3["cv_benchmark_5fold"]["scratch_nn"]["score_2b_pred"][25])

    part_a_cands = {}
    best_cand_key = None
    best_cand_gain = -1e9
    for cid, key, s3_pred in (("S1", "a_cand_s1", s3_s1), ("S2", "a_cand_s2", s3_s2)):
        if key not in records:
            continue
        rec = records[key]
        m = rec["metrics_2b"]
        gain_vs_b25 = float(m["Score_2B"] - b25_ref["metrics_2b"]["Score_2B"])
        if gain_vs_b25 > best_cand_gain:
            best_cand_gain = gain_vs_b25
            best_cand_key = cid
        part_a_cands[cid] = {
            "theta_deg": float(rec["theta_deg"]),
            "d_nm": float(rec["d_nm"]),
            "status": rec["status"],
            "runtime_s": float(rec["runtime_s"]),
            "peak_ram_mb": float(rec["peak_ram_mb"]),
            "max_res": float(rec["max_res"]),
            "max_res_lcp": float(rec["max_res_lcp"]),
            "stage3_pred": {
                "lam_532": float(s3_pred["lam_532"]),
                "lam_633": float(s3_pred["lam_633"]),
                "R_532": float(s3_pred["R_532"]),
                "R_633": float(s3_pred["R_633"]),
                "Q_532": float(s3_pred["Q_532"]),
                "Q_633": float(s3_pred["Q_633"]),
                "R_bg": float(s3_pred["R_bg"]),
                "Score_2B": float(s3_pred["Score_2B_pred"]),
            },
            "rcwa4d": {
                "lam_532": float(m["lam_532"]),
                "lam_633": float(m["lam_633"]),
                "R_532": float(m["R_532"]),
                "R_633": float(m["R_633"]),
                "Q_532": float(m["Q_532"]),
                "Q_633": float(m["Q_633"]),
                "R_bg": float(m["R_bg"]),
                "G_dual": float(m["G_dual"]),
                "Score_2B": float(m["Score_2B"]),
            },
            "pred_minus_true": {
                "d_lam_532_nm": float(s3_pred["lam_532"] - m["lam_532"]),
                "d_lam_633_nm": float(s3_pred["lam_633"] - m["lam_633"]),
                "d_R_532": float(s3_pred["R_532"] - m["R_532"]),
                "d_R_633": float(s3_pred["R_633"] - m["R_633"]),
                "d_Q_532": float(s3_pred["Q_532"] - m["Q_532"]),
                "d_Q_633": float(s3_pred["Q_633"] - m["Q_633"]),
                "d_R_bg": float(s3_pred["R_bg"] - m["R_bg"]),
                "d_Score_2B": float(s3_pred["Score_2B_pred"] - m["Score_2B"]),
            },
            "delta_Score_2B_vs_B25": gain_vs_b25,
            "beats_B25_by_0p01": bool(gain_vs_b25 > 0.01),
        }

    part_a = {
        "b25_reference": {
            "theta_deg": float(b25_ref["theta_deg"]),
            "d_nm": float(b25_ref["d_nm"]),
            "lam_532": float(b25_ref["metrics_2b"]["lam_532"]),
            "lam_633": float(b25_ref["metrics_2b"]["lam_633"]),
            "R_532": float(b25_ref["metrics_2b"]["R_532"]),
            "R_633": float(b25_ref["metrics_2b"]["R_633"]),
            "Q_532": float(b25_ref["metrics_2b"]["Q_532"]),
            "Q_633": float(b25_ref["metrics_2b"]["Q_633"]),
            "R_bg": float(b25_ref["metrics_2b"]["R_bg"]),
            "Score_2B": float(b25_ref["metrics_2b"]["Score_2B"]),
            "stage3_cv_pred_Score_2B": b25_cv_pred,
        },
        "candidates": part_a_cands,
        "trigger_optional_nm3": bool(best_cand_gain > 0.01),
        "optional_nm3_winner_id": best_cand_key if best_cand_gain > 0.01 else None,
    }

    # --- Part B: Ultra-High-Res 0.05 nm N_m = 3 Verification ---
    part_b_designs = {}
    for key in ("b_nm3_b25", "b_nm3_b25_trim", "b_nm3_new_winner"):
        if key not in records:
            continue
        rec = records[key]
        w_all = rec["wavelengths_nm"]
        c532 = analyze_highres_core(
            w_all[:71], rec["R_total"][:71], rec["T_total"][:71],
            rec["R_RCP"][:71], rec["R_LCP"][:71], rec["T_RCP"][:71], rec["T_LCP"][:71],
            rec["cd"][:71], TARGET_LAM_532,
        )
        if key == "b_nm3_b25_trim" and "b_nm3_b25_trim_left_ext" in records:
            ext = records["b_nm3_b25_trim_left_ext"]
            c633 = analyze_highres_core(
                np.concatenate([ext["wavelengths_nm"], w_all[71:]]),
                np.concatenate([ext["R_total"], rec["R_total"][71:]]),
                np.concatenate([ext["T_total"], rec["T_total"][71:]]),
                np.concatenate([ext["R_RCP"], rec["R_RCP"][71:]]),
                np.concatenate([ext["R_LCP"], rec["R_LCP"][71:]]),
                np.concatenate([ext["T_RCP"], rec["T_RCP"][71:]]),
                np.concatenate([ext["T_LCP"], rec["T_LCP"][71:]]),
                np.concatenate([ext["cd"], rec["cd"][71:]]),
                TARGET_LAM_633,
            )
            c633["left_edge_ext_used"] = True
        else:
            c633 = analyze_highres_core(
                w_all[71:], rec["R_total"][71:], rec["T_total"][71:],
                rec["R_RCP"][71:], rec["R_LCP"][71:], rec["T_RCP"][71:], rec["T_LCP"][71:],
                rec["cd"][71:], TARGET_LAM_633,
            )
        part_b_designs[key] = {
            "label": rec["label"],
            "a_nm": float(rec["a_nm"]),
            "t_nm": float(rec["t_nm"]),
            "r_nm": float(rec["r_nm"]),
            "theta_deg": float(rec["theta_deg"]),
            "d_nm": float(rec["d_nm"]),
            "N_m": int(rec["N_m"]),
            "status": rec["status"],
            "runtime_s": float(rec["runtime_s"]),
            "peak_ram_mb": float(rec["peak_ram_mb"]),
            "max_res": float(rec["max_res"]),
            "max_res_lcp": float(rec["max_res_lcp"]),
            "band_532": c532,
            "band_633": c633,
            "peak_ratio": float(c633["lam_peak"] / c532["lam_peak"]),
        }

    part_b = {
        "probe_1wl": nm3_probe,
        "grid_info": {
            "band_532_nm": [531.0, 534.5],
            "n_532": 71,
            "band_633_nm": [631.5, 635.5],
            "n_633": 81,
            "step_nm": 0.05,
            "n_total": 152,
        },
        "designs": part_b_designs,
    }

    # --- Part C1: Polarization & Chirality Audit (Zero New Runs) ---
    pol_nm2 = extract_polarization_at_peaks(
        b25_ref["wavelengths_nm"], b25_ref["R_total"],
        b25_ref["R_RCP"], b25_ref["R_LCP"],
        b25_ref["T_RCP"], b25_ref["T_LCP"], b25_ref["cd"],
    )
    pol_nm3 = None
    if "b_nm3_b25" in part_b_designs:
        d3 = part_b_designs["b_nm3_b25"]
        pol_nm3 = {
            "532": {k: d3["band_532"][k] for k in (
                "lam_peak", "R_peak", "R_RCP_at_peak", "R_LCP_at_peak",
                "T_RCP_at_peak", "T_LCP_at_peak", "abs_R_RCP_minus_LCP_at_peak",
                "cd_T_at_peak", "cd_R_at_peak", "max_abs_cd_T_in_core", "max_abs_dR_pol_in_core",
            )},
            "633": {k: d3["band_633"][k] for k in (
                "lam_peak", "R_peak", "R_RCP_at_peak", "R_LCP_at_peak",
                "T_RCP_at_peak", "T_LCP_at_peak", "abs_R_RCP_minus_LCP_at_peak",
                "cd_T_at_peak", "cd_R_at_peak", "max_abs_cd_T_in_core", "max_abs_dR_pol_in_core",
            )},
        }

    # --- Part C2: Real Si3N4 Material Dispersion ---
    c2_info = {}
    if "c2_dispersion" in records:
        d_rec = records["c2_dispersion"]
        disp_264 = find_dispersive_shifted_peaks(d_rec["wavelengths_nm"], d_rec["R_total"])
        const_ratio = float(b25_ref["metrics_2b"]["lam_633"] / b25_ref["metrics_2b"]["lam_532"])
        # Use refined zoom if available for 0.20 nm peak precision
        if "c2_dispersion_zoom" in records:
            zr = records["c2_dispersion_zoom"]
            zw = zr["wavelengths_nm"]
            mid = len(zw) // 2
            _, l532_z, r532_z, q532_z = _find_strongest_peak_in_window(zw[:mid], zr["R_total"][:mid], (float(zw[0]), float(zw[mid - 1])))
            _, l633_z, r633_z, q633_z = _find_strongest_peak_in_window(zw[mid:], zr["R_total"][mid:], (float(zw[mid]), float(zw[-1])))
        else:
            l532_z, r532_z, q532_z = disp_264["lam_532_disp"], disp_264["R_532_disp"], disp_264["Q_532_disp"]
            l633_z, r633_z, q633_z = disp_264["lam_633_disp"], disp_264["R_633_disp"], disp_264["Q_633_disp"]

        ref_ratio = float(l633_z / l532_z)
        s532 = float(TARGET_LAM_532 / l532_z)
        s633 = float(TARGET_LAM_633 / l633_z)
        s_geom = float(np.sqrt(s532 * s633))
        c2_info = {
            "status": d_rec["status"],
            "runtime_s": float(d_rec["runtime_s"]),
            "max_res": float(d_rec["max_res"]),
            "max_res_lcp": float(d_rec["max_res_lcp"]),
            "n_532": float(si3n4_luke2015_n(532.0)),
            "n_633": float(si3n4_luke2015_n(633.0)),
            "n_at_shifted_532": float(si3n4_luke2015_n(l532_z)),
            "n_at_shifted_633": float(si3n4_luke2015_n(l633_z)),
            "const_lam_532": float(b25_ref["metrics_2b"]["lam_532"]),
            "const_lam_633": float(b25_ref["metrics_2b"]["lam_633"]),
            "const_ratio": const_ratio,
            "grid264_metrics_2b": d_rec["metrics_2b"],
            "grid264_shifted": disp_264,
            "refined_lam_532": float(l532_z),
            "refined_R_532": float(r532_z),
            "refined_Q_532": float(q532_z),
            "refined_lam_633": float(l633_z),
            "refined_R_633": float(r633_z),
            "refined_Q_633": float(q633_z),
            "shift_532_nm": float(l532_z - b25_ref["metrics_2b"]["lam_532"]),
            "shift_633_nm": float(l633_z - b25_ref["metrics_2b"]["lam_633"]),
            "refined_ratio": ref_ratio,
            "ratio_delta": float(ref_ratio - const_ratio),
            "ratio_delta_pct": float((ref_ratio - const_ratio) / const_ratio * 100.0),
            "ratio_vs_target_pct": float((ref_ratio - TARGET_RATIO) / TARGET_RATIO * 100.0),
            "relock_scale_532": s532,
            "relock_scale_633": s633,
            "relock_scale_geom": s_geom,
            "relock_shift_pct": float((s_geom - 1.0) * 100.0),
            "relock_a_pp_nm": float(B25_A_NM * s_geom),
            "relock_t_pp_nm": float(B25_T_NM * s_geom),
            "relock_r_pp_nm": float(B25_R_NM * s_geom),
            "relock_d_pp_nm": float(B25_D_NM * s_geom),
            "predicted_relock_532_nm": float(l532_z * s_geom),
            "predicted_relock_633_nm": float(l633_z * s_geom),
            "dispersion_note": (
                "Because n(lambda) rises mildly at shorter wavelength (dn/dlambda < 0), "
                "re-scaling a -> a'' slightly increases n at the target wavelength, so a second "
                "self-consistent ~-0.08% dispersion correction may apply; exact iterative a'' reported below."
            ),
        }
        # Self-consistent dispersion correction: n(532)/n(l532_z) and n(633)/n(l633_z)
        sc_532 = s532 * float(si3n4_luke2015_n(l532_z) / si3n4_luke2015_n(532.0))
        sc_633 = s633 * float(si3n4_luke2015_n(l633_z) / si3n4_luke2015_n(633.0))
        sc_geom = float(np.sqrt(sc_532 * sc_633))
        c2_info["relock_a_pp_self_consistent_nm"] = float(B25_A_NM * sc_geom)
        c2_info["relock_t_pp_self_consistent_nm"] = float(B25_T_NM * sc_geom)
        c2_info["relock_r_pp_self_consistent_nm"] = float(B25_R_NM * sc_geom)
        c2_info["relock_d_pp_self_consistent_nm"] = float(B25_D_NM * sc_geom)

    # --- Part C3: Off-Normal Incidence / Acceptance Cone ---
    ang_sweep = [{
        "theta_inc_deg": 0.0,
        "phi_inc_deg": 0.0,
        "status": "CONVERGED",
        "max_res": float(b25_ref["max_res"]),
        "max_res_lcp": float(b25_ref["max_res_lcp"]),
        "lam_532": float(b25_ref["metrics_2b"]["lam_532"]),
        "R_532": float(b25_ref["metrics_2b"]["R_532"]),
        "Q_532": float(b25_ref["metrics_2b"]["Q_532"]),
        "lam_633": float(b25_ref["metrics_2b"]["lam_633"]),
        "R_633": float(b25_ref["metrics_2b"]["R_633"]),
        "Q_633": float(b25_ref["metrics_2b"]["Q_633"]),
        "R_bg": float(b25_ref["metrics_2b"]["R_bg"]),
        "Score_2B": float(b25_ref["metrics_2b"]["Score_2B"]),
        "peaks_532": analyze_angular_splitting(b25_ref["wavelengths_nm"], b25_ref["R_total"], WIN_532),
        "peaks_633": analyze_angular_splitting(b25_ref["wavelengths_nm"], b25_ref["R_total"], WIN_633),
        "split_532_nm": 0.0,
        "split_633_nm": 0.0,
        "R_at_b25_533p0": float(np.interp(533.0, b25_ref["wavelengths_nm"], b25_ref["R_total"])),
        "R_at_b25_633p6": float(np.interp(633.6, b25_ref["wavelengths_nm"], b25_ref["R_total"])),
    }]
    for th_deg, key in (
        (0.5, "c3_inc_0p5"),
        (1.0, "c3_inc_1p0"),
        (2.0, "c3_inc_2p0"),
        (5.0, "c3_inc_5p0"),
    ):
        if key not in records:
            continue
        rec = records[key]
        m = rec["metrics_2b"]
        pks1 = analyze_angular_splitting(rec["wavelengths_nm"], rec["R_total"], WIN_532)
        pks2 = analyze_angular_splitting(rec["wavelengths_nm"], rec["R_total"], WIN_633)
        sp1 = float(abs(pks1[0]["lam_nm"] - pks1[1]["lam_nm"])) if len(pks1) >= 2 else 0.0
        sp2 = float(abs(pks2[0]["lam_nm"] - pks2[1]["lam_nm"])) if len(pks2) >= 2 else 0.0
        ang_sweep.append({
            "theta_inc_deg": float(th_deg),
            "phi_inc_deg": 0.0,
            "status": rec["status"],
            "runtime_s": float(rec["runtime_s"]),
            "max_res": float(rec["max_res"]),
            "max_res_lcp": float(rec["max_res_lcp"]),
            "lam_532": float(m["lam_532"]),
            "R_532": float(m["R_532"]),
            "Q_532": float(m["Q_532"]),
            "lam_633": float(m["lam_633"]),
            "R_633": float(m["R_633"]),
            "Q_633": float(m["Q_633"]),
            "R_bg": float(m["R_bg"]),
            "Score_2B": float(m["Score_2B"]),
            "peaks_532": pks1[:4],
            "peaks_633": pks2[:4],
            "split_532_nm": sp1,
            "split_633_nm": sp2,
            "R_at_b25_533p0": float(np.interp(533.0, rec["wavelengths_nm"], rec["R_total"])),
            "R_at_b25_633p6": float(np.interp(633.6, rec["wavelengths_nm"], rec["R_total"])),
        })

    # --- Part C4: Lithographic Tolerance (t +- 2 nm, r +- 2 nm) ---
    c4_corners = {}
    b_l532 = float(b25_ref["metrics_2b"]["lam_532"])
    b_l633 = float(b25_ref["metrics_2b"]["lam_633"])
    b_q532 = float(b25_ref["metrics_2b"]["Q_532"])
    b_q633 = float(b25_ref["metrics_2b"]["Q_633"])
    for key in ("c4_t_minus2", "c4_t_plus2", "c4_r_minus2", "c4_r_plus2"):
        if key not in records:
            continue
        rec = records[key]
        m = rec["metrics_2b"]
        dl1 = float(m["lam_532"] - b_l532)
        dl2 = float(m["lam_633"] - b_l633)
        c4_corners[key] = {
            "label": rec["label"],
            "t_nm": float(rec["t_nm"]),
            "r_nm": float(rec["r_nm"]),
            "status": rec["status"],
            "runtime_s": float(rec["runtime_s"]),
            "max_res": float(rec["max_res"]),
            "max_res_lcp": float(rec["max_res_lcp"]),
            "lam_532": float(m["lam_532"]),
            "dlam_532_nm": dl1,
            "R_532": float(m["R_532"]),
            "Q_532": float(m["Q_532"]),
            "Q_532_retention_pct": float(m["Q_532"] / b_q532 * 100.0) if np.isfinite(m["Q_532"]) else float("nan"),
            "lam_633": float(m["lam_633"]),
            "dlam_633_nm": dl2,
            "R_633": float(m["R_633"]),
            "Q_633": float(m["Q_633"]),
            "Q_633_retention_pct": float(m["Q_633"] / b_q633 * 100.0) if np.isfinite(m["Q_633"]) else float("nan"),
            "R_bg": float(m["R_bg"]),
            "Score_2B": float(m["Score_2B"]),
            "active_recovery_vs_B25": solve_active_recovery(dl1, dl2),
            "active_recovery_to_exact_532_633": solve_active_recovery(
                float(m["lam_532"] - TARGET_LAM_532),
                float(m["lam_633"] - TARGET_LAM_633),
            ),
        }

    c4_sens = {}
    if all(k in c4_corners for k in ("c4_t_minus2", "c4_t_plus2", "c4_r_minus2", "c4_r_plus2")):
        c4_sens = {
            "dlam532_dt": float((c4_corners["c4_t_plus2"]["lam_532"] - c4_corners["c4_t_minus2"]["lam_532"]) / 4.0),
            "dlam633_dt": float((c4_corners["c4_t_plus2"]["lam_633"] - c4_corners["c4_t_minus2"]["lam_633"]) / 4.0),
            "dlam532_dr": float((c4_corners["c4_r_plus2"]["lam_532"] - c4_corners["c4_r_minus2"]["lam_532"]) / 4.0),
            "dlam633_dr": float((c4_corners["c4_r_plus2"]["lam_633"] - c4_corners["c4_r_minus2"]["lam_633"]) / 4.0),
            "diff_dlam_dt": float(
                ((c4_corners["c4_t_plus2"]["lam_633"] - c4_corners["c4_t_minus2"]["lam_633"])
                 - (c4_corners["c4_t_plus2"]["lam_532"] - c4_corners["c4_t_minus2"]["lam_532"])) / 4.0
            ),
            "diff_dlam_dr": float(
                ((c4_corners["c4_r_plus2"]["lam_633"] - c4_corners["c4_r_minus2"]["lam_633"])
                 - (c4_corners["c4_r_plus2"]["lam_532"] - c4_corners["c4_r_minus2"]["lam_532"])) / 4.0
            ),
        }

    analysis = {
        "stage": "4",
        "unit_cell_track_b": {
            "a_nm": B25_A_NM,
            "t_nm": B25_T_NM,
            "r_nm": B25_R_NM,
            "b25_theta_deg": B25_THETA_DEG,
            "b25_d_nm": B25_D_NM,
        },
        "wall_times_s": wall_times,
        "part_a_surrogate_check": part_a,
        "part_b_nm3_highres": part_b,
        "part_c_robustness": {
            "c1_polarization_chirality": {
                "b25_nm2": pol_nm2,
                "b25_nm3_highres": pol_nm3,
            },
            "c2_dispersion": c2_info,
            "c3_off_normal": {
                "phi_inc_deg": 0.0,
                "sweep": ang_sweep,
                "max_energy_residual_all_angles": float(max(r["max_res"] for r in ang_sweep)),
            },
            "c4_lithographic_tolerance": {
                "sensitivities": c4_sens,
                "corners": c4_corners,
            },
        },
        "artifacts": {
            "npz": str(STAGE4_NPZ_PATH),
            "json": str(STAGE4_JSON_PATH),
            "plot_nm3": str(PLOT_NM3_PATH),
            "plot_robustness": str(PLOT_ROBUST_PATH),
        },
    }
    with open(STAGE4_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(analysis, f, indent=2)
    return analysis


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 4 Validation & Experimental Robustness Stress Tests")
    parser.add_argument("--workers", type=int, default=6, help="Parallel workers for N_m = 2 jobs (default: 6)")
    parser.add_argument("--self-test", action="store_true", help="Run exactness parity self-tests and exit")
    parser.add_argument("--analyze-only", action="store_true", help="Regenerate metrics JSON and plots from checkpoint")
    parser.add_argument("--skip-nm3", action="store_true", help="Skip Part B N_m = 3 runs (debug only)")
    args = parser.parse_args()

    if args.self_test:
        run_self_test()
        return

    t_all = time.perf_counter()
    wvs_264 = build_clustered_wavelength_grid()
    w532_hr, w633_hr, w152_hr = build_nm3_highres_grid()
    b25_ref = load_b25_stage2b_reference()
    records = load_stage4_checkpoint(STAGE4_NPZ_PATH)
    if records:
        print(f"Loaded {len(records)} checkpointed Stage 4 run(s) from {STAGE4_NPZ_PATH}", flush=True)

    wall_times = {"part_a_s": 0.0, "part_c_s": 0.0, "part_b_s": 0.0, "total_s": 0.0}
    nm3_probe = None

    if not args.analyze_only:
        # ==================================================================
        # PART A: Closed-Loop Stage 3 Surrogate Candidate Check (N_m = 2)
        # ==================================================================
        print("\n======================================================================")
        print("PART A: Closed-Loop Stage 3 Surrogate Candidate Check (N_m = 2, 264 pts)")
        print("======================================================================", flush=True)
        t_a = time.perf_counter()
        part_a_jobs = [
            {
                "key": "a_cand_s1",
                "label": "Candidate S1 (Grid Peak)",
                "a_nm": B25_A_NM,
                "t_nm": B25_T_NM,
                "r_nm": B25_R_NM,
                "theta_deg": CAND_S1_THETA_DEG,
                "d_nm": CAND_S1_D_NM,
                "n_m": 2,
                "wavelengths_nm": wvs_264,
            },
            {
                "key": "a_cand_s2",
                "label": "Candidate S2 (Novel Lobe)",
                "a_nm": B25_A_NM,
                "t_nm": B25_T_NM,
                "r_nm": B25_R_NM,
                "theta_deg": CAND_S2_THETA_DEG,
                "d_nm": CAND_S2_D_NM,
                "n_m": 2,
                "wavelengths_nm": wvs_264,
            },
        ]
        pending_a = [j for j in part_a_jobs if j["key"] not in records]
        if pending_a:
            res_a = run_parallel_nm2(pending_a, workers=args.workers)
            records.update(res_a)
            save_stage4_checkpoint(STAGE4_NPZ_PATH, records)
        else:
            print("  Part A already checkpointed; skipping.", flush=True)
        wall_times["part_a_s"] = float(time.perf_counter() - t_a)

        for key in ("a_cand_s1", "a_cand_s2"):
            m = records[key]["metrics_2b"]
            print(
                f"  {records[key]['label']}: lam=({m['lam_532']:.2f}, {m['lam_633']:.2f}) nm | "
                f"R=({m['R_532']:.3f}, {m['R_633']:.3f}) | Q=({m['Q_532']:.1f}, {m['Q_633']:.1f}) | "
                f"R_bg={m['R_bg']:.4f} | Score_2B={m['Score_2B']:.4f} "
                f"(vs B #25: {m['Score_2B'] - b25_ref['metrics_2b']['Score_2B']:+.4f})",
                flush=True,
            )

        # ==================================================================
        # PART C: Practical Physical & Fabrication Robustness Stress Tests
        # ==================================================================
        print("\n======================================================================")
        print("PART C: Robustness Stress Suite (N_m = 2, 264 pts, 6 parallel workers)")
        print("======================================================================", flush=True)
        t_c = time.perf_counter()
        part_c_jobs = [
            # C2: Real LPCVD Si3N4 dispersion
            {
                "key": "c2_dispersion",
                "label": "B #25 Dispersive LPCVD Si3N4 (Luke 2015)",
                "a_nm": B25_A_NM,
                "t_nm": B25_T_NM,
                "r_nm": B25_R_NM,
                "theta_deg": B25_THETA_DEG,
                "d_nm": B25_D_NM,
                "n_m": 2,
                "dispersive_si3n4": True,
                "wavelengths_nm": wvs_264,
            },
            # C3: Off-normal incidence sweep (phi_inc = 0 deg)
            {
                "key": "c3_inc_0p5",
                "label": "B #25 Off-Normal theta_inc = 0.5 deg",
                "a_nm": B25_A_NM,
                "t_nm": B25_T_NM,
                "r_nm": B25_R_NM,
                "theta_deg": B25_THETA_DEG,
                "d_nm": B25_D_NM,
                "n_m": 2,
                "theta_inc_deg": 0.5,
                "phi_inc_deg": 0.0,
                "wavelengths_nm": wvs_264,
            },
            {
                "key": "c3_inc_1p0",
                "label": "B #25 Off-Normal theta_inc = 1.0 deg",
                "a_nm": B25_A_NM,
                "t_nm": B25_T_NM,
                "r_nm": B25_R_NM,
                "theta_deg": B25_THETA_DEG,
                "d_nm": B25_D_NM,
                "n_m": 2,
                "theta_inc_deg": 1.0,
                "phi_inc_deg": 0.0,
                "wavelengths_nm": wvs_264,
            },
            {
                "key": "c3_inc_2p0",
                "label": "B #25 Off-Normal theta_inc = 2.0 deg",
                "a_nm": B25_A_NM,
                "t_nm": B25_T_NM,
                "r_nm": B25_R_NM,
                "theta_deg": B25_THETA_DEG,
                "d_nm": B25_D_NM,
                "n_m": 2,
                "theta_inc_deg": 2.0,
                "phi_inc_deg": 0.0,
                "wavelengths_nm": wvs_264,
            },
            {
                "key": "c3_inc_5p0",
                "label": "B #25 Off-Normal theta_inc = 5.0 deg",
                "a_nm": B25_A_NM,
                "t_nm": B25_T_NM,
                "r_nm": B25_R_NM,
                "theta_deg": B25_THETA_DEG,
                "d_nm": B25_D_NM,
                "n_m": 2,
                "theta_inc_deg": 5.0,
                "phi_inc_deg": 0.0,
                "wavelengths_nm": wvs_264,
            },
            # C4: Lithographic tolerance corners (t +- 2.0 nm, r +- 2.0 nm)
            {
                "key": "c4_t_minus2",
                "label": "B #25 Litho t - 2.0 nm (122.5 nm)",
                "a_nm": B25_A_NM,
                "t_nm": B25_T_NM - 2.0,
                "r_nm": B25_R_NM,
                "theta_deg": B25_THETA_DEG,
                "d_nm": B25_D_NM,
                "n_m": 2,
                "wavelengths_nm": wvs_264,
            },
            {
                "key": "c4_t_plus2",
                "label": "B #25 Litho t + 2.0 nm (126.5 nm)",
                "a_nm": B25_A_NM,
                "t_nm": B25_T_NM + 2.0,
                "r_nm": B25_R_NM,
                "theta_deg": B25_THETA_DEG,
                "d_nm": B25_D_NM,
                "n_m": 2,
                "wavelengths_nm": wvs_264,
            },
            {
                "key": "c4_r_minus2",
                "label": "B #25 Litho r - 2.0 nm (82.3 nm)",
                "a_nm": B25_A_NM,
                "t_nm": B25_T_NM,
                "r_nm": B25_R_NM - 2.0,
                "theta_deg": B25_THETA_DEG,
                "d_nm": B25_D_NM,
                "n_m": 2,
                "wavelengths_nm": wvs_264,
            },
            {
                "key": "c4_r_plus2",
                "label": "B #25 Litho r + 2.0 nm (86.3 nm)",
                "a_nm": B25_A_NM,
                "t_nm": B25_T_NM,
                "r_nm": B25_R_NM + 2.0,
                "theta_deg": B25_THETA_DEG,
                "d_nm": B25_D_NM,
                "n_m": 2,
                "wavelengths_nm": wvs_264,
            },
        ]
        pending_c = [j for j in part_c_jobs if j["key"] not in records]
        if pending_c:
            print(f"  Running {len(pending_c)} Part C jobs across {min(args.workers, len(pending_c))} workers...", flush=True)
            res_c = run_parallel_nm2(pending_c, workers=args.workers)
            records.update(res_c)
            save_stage4_checkpoint(STAGE4_NPZ_PATH, records)
        else:
            print("  Part C primary jobs already checkpointed; skipping.", flush=True)

        # Follow-up 0.20 nm fine zoom around dispersive shifted peaks if they shifted out of fine grid
        if "c2_dispersion" in records and "c2_dispersion_zoom" not in records:
            d_rec = records["c2_dispersion"]
            d_pk = find_dispersive_shifted_peaks(d_rec["wavelengths_nm"], d_rec["R_total"])
            l1_est, l2_est = d_pk["lam_532_disp"], d_pk["lam_633_disp"]
            w_z1 = np.round(np.linspace(l1_est - 4.0, l1_est + 4.0, 41), 4)
            w_z2 = np.round(np.linspace(l2_est - 4.0, l2_est + 4.0, 41), 4)
            print(
                f"  Running 0.20 nm refined zoom around dispersive peaks "
                f"({l1_est:.1f} +- 4 nm, {l2_est:.1f} +- 4 nm, 82 pts)...",
                flush=True,
            )
            z_job = {
                "key": "c2_dispersion_zoom",
                "label": "B #25 Dispersive 0.20 nm Peak Zoom",
                "a_nm": B25_A_NM,
                "t_nm": B25_T_NM,
                "r_nm": B25_R_NM,
                "theta_deg": B25_THETA_DEG,
                "d_nm": B25_D_NM,
                "n_m": 2,
                "dispersive_si3n4": True,
                "compute_2b_metrics": False,
                "wavelengths_nm": np.concatenate([w_z1, w_z2]),
            }
            res_z = run_parallel_nm2([z_job], workers=1)
            records.update(res_z)
            save_stage4_checkpoint(STAGE4_NPZ_PATH, records)

        wall_times["part_c_s"] = float(time.perf_counter() - t_c)

        # ==================================================================
        # PART B: Ultra-High-Res 0.05 nm N_m = 3 Verification (1 Worker Only)
        # ==================================================================
        if not args.skip_nm3:
            print("\n======================================================================")
            print("PART B: Ultra-High-Res 0.05 nm N_m = 3 Verification (1 Isolated Worker)")
            print("======================================================================", flush=True)
            t_b = time.perf_counter()

            # Check if optional 3rd winner is triggered from Part A (> +0.01 over B #25)
            opt_winner_job = None
            b25_sc = b25_ref["metrics_2b"]["Score_2B"]
            best_a_rec = max(
                (records["a_cand_s1"], records["a_cand_s2"]),
                key=lambda r: r["metrics_2b"]["Score_2B"],
            )
            if best_a_rec["metrics_2b"]["Score_2B"] - b25_sc > 0.01:
                print(
                    f"  Part A candidate {best_a_rec['label']} beat B #25 by "
                    f"+{best_a_rec['metrics_2b']['Score_2B'] - b25_sc:.4f} (> +0.01) -> adding to Part B N_m = 3!",
                    flush=True,
                )
                opt_winner_job = {
                    "key": "b_nm3_new_winner",
                    "label": f"{best_a_rec['label']} (N_m=3)",
                    "a_nm": B25_A_NM,
                    "t_nm": B25_T_NM,
                    "r_nm": B25_R_NM,
                    "theta_deg": float(best_a_rec["theta_deg"]),
                    "d_nm": float(best_a_rec["d_nm"]),
                    "n_m": 3,
                    "compute_2b_metrics": False,
                    "wavelengths_nm": w152_hr,
                }
            else:
                print(
                    f"  Neither S1 nor S2 beat B #25 by > +0.01 (best delta = "
                    f"{best_a_rec['metrics_2b']['Score_2B'] - b25_sc:+.4f}) -> skipping optional 3rd N_m = 3 run.",
                    flush=True,
                )

            part_b_jobs = [
                {
                    "key": "b_nm3_b25",
                    "label": "B #25 Baseline Champion (a=448.0 nm)",
                    "a_nm": B25_A_NM,
                    "t_nm": B25_T_NM,
                    "r_nm": B25_R_NM,
                    "theta_deg": B25_THETA_DEG,
                    "d_nm": B25_D_NM,
                    "n_m": 3,
                    "compute_2b_metrics": False,
                    "wavelengths_nm": w152_hr,
                },
                {
                    "key": "b_nm3_b25_trim",
                    "label": "B #25-trim Exact-Lock (-0.11%, a=447.5 nm)",
                    "a_nm": B25_TRIM_A_NM,
                    "t_nm": B25_TRIM_T_NM,
                    "r_nm": B25_TRIM_R_NM,
                    "theta_deg": B25_TRIM_THETA_DEG,
                    "d_nm": B25_TRIM_D_NM,
                    "n_m": 3,
                    "compute_2b_metrics": False,
                    "wavelengths_nm": w152_hr,
                },
            ]
            if opt_winner_job is not None:
                part_b_jobs.append(opt_winner_job)

            pending_b = [j for j in part_b_jobs if j["key"] not in records]
            if pending_b:
                # Mandatory 1-point RAM < 3 GB safety probe first
                probe_job = {
                    "key": "b_nm3_probe_1wl",
                    "label": "N_m=3 1-lambda RAM Safety Probe",
                    "a_nm": B25_A_NM,
                    "t_nm": B25_T_NM,
                    "r_nm": B25_R_NM,
                    "theta_deg": B25_THETA_DEG,
                    "d_nm": B25_D_NM,
                    "n_m": 3,
                    "compute_2b_metrics": False,
                    "wavelengths_nm": np.array([532.8], dtype=float),
                }
                print("  [N_m=3 1-pt RAM Probe] Running 532.8 nm in isolated process...", flush=True)
                pr = run_isolated(probe_job, timeout_s=NM3_PROBE_TIMEOUT_S)
                nm3_probe = {
                    "status": pr["status"],
                    "runtime_s": float(pr["runtime_s"]),
                    "peak_ram_mb": float(pr["peak_ram_mb"]),
                    "max_res": float(pr["max_res"]),
                    "ram_under_3gb": bool(np.isfinite(pr["peak_ram_mb"]) and pr["peak_ram_mb"] < NM3_PROBE_MAX_RAM_MB),
                }
                print(
                    f"    Probe: status={nm3_probe['status']} | {nm3_probe['runtime_s']:.2f}s/wl "
                    f"| peak_RAM={nm3_probe['peak_ram_mb']:.1f} MiB ({nm3_probe['peak_ram_mb']/1024:.2f} GiB) "
                    f"| max_res={nm3_probe['max_res']:.2e}",
                    flush=True,
                )
                if nm3_probe["status"] != "CONVERGED" or not nm3_probe["ram_under_3gb"]:
                    raise RuntimeError(f"N_m=3 1-pt probe failed RAM/convergence safety check: {nm3_probe}")

                est_min = nm3_probe["runtime_s"] * 152.0 / 60.0
                print(
                    f"    Probe SAFE (< 3 GiB). Estimated ~{est_min:.1f} min per 152-pt design "
                    f"({len(pending_b)} design(s) queued sequentially).",
                    flush=True,
                )

                for job in pending_b:
                    print(
                        f"  [N_m=3 Sequential] Running {job['label']} (152 pts, 0.05 nm step)...",
                        flush=True,
                    )
                    res_b = run_isolated(job, timeout_s=NM3_FULL_TIMEOUT_S)
                    records[job["key"]] = res_b
                    save_stage4_checkpoint(STAGE4_NPZ_PATH, records)
                    print(
                        f"    -> {job['key']}: status={res_b['status']} | {res_b['runtime_s']:.1f}s "
                        f"({res_b['runtime_s']/60:.2f} min) | RAM={res_b['peak_ram_mb']:.0f} MiB "
                        f"| max_res={res_b['max_res']:.2e}",
                        flush=True,
                    )
            else:
                print("  Part B N_m = 3 jobs already checkpointed; skipping.", flush=True)

            # 4-pt left-edge extension for B #25-trim 633 nm half-max crossing (631.30..631.45 nm, ~24s)
            if "b_nm3_b25_trim" in records and "b_nm3_b25_trim_left_ext" not in records:
                ext_job = {
                    "key": "b_nm3_b25_trim_left_ext",
                    "label": "B #25-trim 633 nm Left Half-Max Extension (4 pts)",
                    "a_nm": B25_TRIM_A_NM,
                    "t_nm": B25_TRIM_T_NM,
                    "r_nm": B25_TRIM_R_NM,
                    "theta_deg": B25_TRIM_THETA_DEG,
                    "d_nm": B25_TRIM_D_NM,
                    "n_m": 3,
                    "compute_2b_metrics": False,
                    "wavelengths_nm": np.array([631.30, 631.35, 631.40, 631.45], dtype=float),
                }
                print("  [N_m=3 4-pt Left-Edge Ext] Resolving B #25-trim 633 nm half-max (631.30..631.45 nm)...", flush=True)
                res_ext = run_isolated(ext_job, timeout_s=NM3_PROBE_TIMEOUT_S)
                records["b_nm3_b25_trim_left_ext"] = res_ext
                save_stage4_checkpoint(STAGE4_NPZ_PATH, records)
                print(
                    f"    -> b_nm3_b25_trim_left_ext: status={res_ext['status']} | {res_ext['runtime_s']:.1f}s "
                    f"| RAM={res_ext['peak_ram_mb']:.0f} MiB | max_res={res_ext['max_res']:.2e}",
                    flush=True,
                )
            wall_times["part_b_s"] = float(time.perf_counter() - t_b)

    wall_times["total_s"] = float(time.perf_counter() - t_all)

    # Preserve prior probe info & wall times if resuming from checkpoint
    if STAGE4_JSON_PATH.exists():
        try:
            with open(STAGE4_JSON_PATH, "r", encoding="utf-8") as f:
                old_j = json.load(f)
            if nm3_probe is None:
                nm3_probe = old_j.get("part_b_nm3_highres", {}).get("probe_1wl")
            old_wt = old_j.get("wall_times_s", {})
            for wk in ("part_a_s", "part_c_s", "part_b_s", "total_s"):
                if wall_times.get(wk, 0.0) < 5.0 and old_wt.get(wk, 0.0) > 5.0:
                    wall_times[wk] = float(old_wt[wk])
        except Exception:
            pass

    analysis = build_analysis_json(records, b25_ref, nm3_probe, wall_times)
    generate_stage4_plots(records, b25_ref, analysis)
    print(f"\nStage 4 Complete! Total wall time: {wall_times['total_s']/60:.2f} min", flush=True)
    print(f"Saved: {STAGE4_NPZ_PATH}, {STAGE4_JSON_PATH}, {PLOT_NM3_PATH}, {PLOT_ROBUST_PATH}", flush=True)


if __name__ == "__main__":
    main()

