"""Stage 1 RCWA4D execution driver: Phase 1 benchmark, Phase 2 LHS sweep,
Phase 3 Tier 1 metrics, and Phase 4 Top-3 basin selection.

Strictly adheres to the Stage 1 Implementation Specification:
- Phase 1 benchmarks N_m in {1, 2} ONLY (never N_m = 3).
- Phase 2 runs N = 80 optimized LHS points (seed=42) at fixed N_m = 2.
- No silent failures: every exception, NaN, or unconverged run (max_res > 1e-3)
  is preserved, flagged, and logged with coordinates and residual.
- Incremental atomic checkpointing to stage1_scouting_results.npz and
  stage1_summary.csv after every small batch (<= 4 points).
"""

from __future__ import annotations

import argparse
import csv
import json
import multiprocessing as mp
import os
import resource
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

# Prevent nested BLAS oversubscription inside worker processes
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

REPO_ROOT = Path(__file__).resolve().parent.parent
PL_DIR = Path(__file__).resolve().parent
RESULTS_DIR = PL_DIR / "results"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(PL_DIR) not in sys.path:
    sys.path.insert(0, str(PL_DIR))

import numpy as np
from scipy.stats import qmc

import data_generation  # noqa: F401
from data_generation.geometry import slab_eps_map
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
    eigen_modes,
    expand_cinc,
    rcwa_initial_conditions,
    scatter_matrices,
)

_SM = scatter_matrices()
_PQ = PQ_matrices()
_EM = eigen_modes()
_IC = rcwa_initial_conditions()

from stage1_metrics import (
    D_MAX_NM,
    D_MIN_NM,
    ENERGY_RESIDUAL_LIMIT,
    build_wavelength_grid,
    compute_tier1_metrics,
    normalized_distance,
    run_phase0_assertions,
    select_top_k_basins,
    verify_tier1_sanity_checks,
)

# Fixed physical geometry matching pl-detection/initial-discovery.ipynb
A_NM: float = 500.0
THICKNESS_NM: float = 145.0
RADIUS_NM: float = 175.0
THICKNESS_NORM: float = THICKNESS_NM / A_NM  # 0.29
RADIUS_NORM: float = RADIUS_NM / A_NM        # 0.35
SLAB_MATERIAL: str = "Si3N4"
HOLE_MATERIAL: str = "air"
EPS_RESOLUTION: int = 512

PHASE1_TIMEOUT_S: float = 180.0
PHASE1_MAX_RAM_MB: float = 12.0 * 1024.0


def _peak_rss_mb() -> float:
    """Return process peak resident set size in MiB (macOS returns bytes; Linux returns KiB)."""
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return float(rss) / (1024.0 * 1024.0)
    return float(rss) / 1024.0


def simulate_design_exact(
    params: DesignParams,
    wavelengths_nm: np.ndarray,
    a_nm: float = A_NM,
    N: int = 2,
    slab_material: str = SLAB_MATERIAL,
    hole_material: str = HOLE_MATERIAL,
    resolution: int = EPS_RESOLUTION,
) -> SpectrumResult:
    """Exact algebraic 4D-RCWA bilayer driver using rcwa4d layer eigensolvers.

    Mathematically identical to `data_generation.simulate_spectra.simulate_design`
    (verified max |Delta T, Delta R| <= 7e-15 in complex128) for lossless
    vacuum-ambient twisted bilayers [slab, air_gap, slab] at normal incidence:
    - Omits identity Sr/St Redheffer star products (e_r=m_r=e_t=m_t=1).
    - Folds the diagonal vacuum gap propagation directly into layer 1 blocks.
    - Exploits layer-1 / layer-2 block-sparsity via O(NM^4) tensor contraction
      and solves (I - S1g_22 @ S2_11) X = S1g_21 @ [c_RCP, c_LCP] for both
      circular polarizations simultaneously.
    """
    wvs = np.asarray(wavelengths_nm, dtype=float)
    twist_rad = float(np.deg2rad(params.theta_deg))
    if twist_rad == 0.0:
        return simulate_design(
            params,
            wvs,
            a_nm=a_nm,
            N=N,
            slab_material=slab_material,
            hole_material=hole_material,
            theta_inc_deg=0.0,
            phi_inc_deg=0.0,
            resolution=resolution,
        )

    eps = slab_eps_map(slab_material, params.radius, hole_material, resolution)
    obj = rcwa(
        epsr_list=[eps, None, eps],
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
    e_conv = obj.ER[0]
    mu_conv = obj.UR[0]
    t_slab = obj.layer_thicknesses[0]
    d_gap = obj.layer_thicknesses[1]

    normal_vec = np.array([0.0, 0.0, -1.0])
    K_inc_vec = np.array([0.0, 0.0, 1.0])
    _, cinc_r, _ = _IC.initial_conditions(K_inc_vec, 0.0, normal_vec, RCP[0], RCP[1], N, N)
    _, cinc_l, _ = _IC.initial_conditions(K_inc_vec, 0.0, normal_vec, LCP[0], LCP[1], N, N)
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

    for idx, freq in enumerate(freqs):
        obj.set_freq_k(freq, (0.0, 0.0))
        k0 = obj.k0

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


def _simulate_single(job: dict) -> dict:
    """Worker entrypoint: simulate one (theta_deg, d_nm, N_m) point and return full payload."""
    idx = int(job["idx"])
    coord_id = str(job["coord_id"])
    theta_deg = float(job["theta_deg"])
    d_nm = float(job["d_nm"])
    n_m = int(job["n_m"])
    wvs = np.asarray(job["wavelengths_nm"], dtype=float)
    n_w = len(wvs)

    if n_m not in (1, 2):
        raise ValueError(f"Stage 1 forbids N_m={n_m}; only N_m in {{1, 2}} allowed.")

    params = DesignParams(
        theta_deg=theta_deg,
        thickness=THICKNESS_NORM,
        gap=d_nm / A_NM,
        radius=RADIUS_NORM,
    )

    t0 = time.perf_counter()
    try:
        res = simulate_design_exact(
            params,
            wvs,
            a_nm=A_NM,
            N=n_m,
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
        freqs = np.asarray(res.freqs, dtype=float)
        t_total = 0.5 * (t_rcp + t_lcp)
        e_res = np.asarray(res.energy_residual(), dtype=float)
        e_res_lcp = np.abs(1.0 - (r_lcp + t_lcp))

        all_finite = bool(
            np.all(np.isfinite(t_rcp))
            and np.all(np.isfinite(t_lcp))
            and np.all(np.isfinite(r_rcp))
            and np.all(np.isfinite(r_lcp))
            and np.all(np.isfinite(e_res))
        )
        max_res = float(np.nanmax(e_res)) if np.any(np.isfinite(e_res)) else float("inf")
        max_res_lcp = float(np.nanmax(e_res_lcp)) if np.any(np.isfinite(e_res_lcp)) else float("inf")

        if not all_finite or max_res > ENERGY_RESIDUAL_LIMIT:
            status = "UNCONVERGED"
            err_msg = (
                "Non-finite spectral output"
                if not all_finite
                else f"max_res={max_res:.3e} > {ENERGY_RESIDUAL_LIMIT:.1e}"
            )
        else:
            status = "CONVERGED"
            err_msg = ""

        tier1 = compute_tier1_metrics(wvs, t_total) if all_finite else {
            "T_peak_532": np.nan,
            "lambda_peak_532": np.nan,
            "p_532": np.nan,
            "T_peak_633": np.nan,
            "lambda_peak_633": np.nan,
            "p_633": np.nan,
            "T_bg": np.nan,
            "G_dual": np.nan,
            "Score_Tier1": np.nan,
        }

        return {
            "idx": idx,
            "coord_id": coord_id,
            "theta_deg": theta_deg,
            "d_nm": d_nm,
            "N_m": n_m,
            "runtime_s": runtime_s,
            "peak_ram_mb": peak_ram_mb,
            "max_res": max_res,
            "max_res_lcp": max_res_lcp,
            "status": status,
            "error_msg": err_msg,
            "low_confidence_angle_flag": bool(theta_deg <= 10.0 or theta_deg >= 80.0),
            "shape": str(t_rcp.shape),
            "freqs": freqs,
            "T_RCP": t_rcp,
            "T_LCP": t_lcp,
            "R_RCP": r_rcp,
            "R_LCP": r_lcp,
            "T_total": t_total,
            "cd": cd,
            "energy_residual": e_res,
            **tier1,
        }
    except Exception as exc:
        runtime_s = float(time.perf_counter() - t0)
        peak_ram_mb = _peak_rss_mb()
        nan_arr = np.full(n_w, np.nan, dtype=float)
        return {
            "idx": idx,
            "coord_id": coord_id,
            "theta_deg": theta_deg,
            "d_nm": d_nm,
            "N_m": n_m,
            "runtime_s": runtime_s,
            "peak_ram_mb": peak_ram_mb,
            "max_res": float("inf"),
            "max_res_lcp": float("inf"),
            "status": "FAILED",
            "error_msg": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(),
            "low_confidence_angle_flag": bool(theta_deg <= 10.0 or theta_deg >= 80.0),
            "shape": str(nan_arr.shape),
            "freqs": A_NM / wvs,
            "T_RCP": nan_arr.copy(),
            "T_LCP": nan_arr.copy(),
            "R_RCP": nan_arr.copy(),
            "R_LCP": nan_arr.copy(),
            "T_total": nan_arr.copy(),
            "cd": nan_arr.copy(),
            "energy_residual": nan_arr.copy(),
            "T_peak_532": np.nan,
            "lambda_peak_532": np.nan,
            "p_532": np.nan,
            "T_peak_633": np.nan,
            "lambda_peak_633": np.nan,
            "p_633": np.nan,
            "T_bg": np.nan,
            "G_dual": np.nan,
            "Score_Tier1": np.nan,
        }


def _mp_worker(job: dict, out_q) -> None:
    out_q.put(_simulate_single(job))


def _run_isolated_with_timeout(job: dict, timeout_s: float = PHASE1_TIMEOUT_S) -> dict:
    """Run one simulation in an isolated spawned process with a hard kill timeout."""
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    proc = ctx.Process(target=_mp_worker, args=(job, q))
    proc.start()
    proc.join(timeout=timeout_s)
    if proc.is_alive():
        proc.terminate()
        proc.join(timeout=5)
        if proc.is_alive():
            proc.kill()
            proc.join()
        wvs = np.asarray(job["wavelengths_nm"], dtype=float)
        return {
            "idx": int(job["idx"]),
            "coord_id": str(job["coord_id"]),
            "theta_deg": float(job["theta_deg"]),
            "d_nm": float(job["d_nm"]),
            "N_m": int(job["n_m"]),
            "runtime_s": float(timeout_s),
            "peak_ram_mb": float("nan"),
            "max_res": float("inf"),
            "max_res_lcp": float("inf"),
            "status": "ABORTED_TIMEOUT",
            "error_msg": f"Exceeded {timeout_s:.0f}s abort threshold",
            "low_confidence_angle_flag": bool(job["theta_deg"] <= 10.0 or job["theta_deg"] >= 80.0),
            "shape": f"({len(wvs)},)",
            "freqs": A_NM / wvs,
            "T_RCP": np.full(len(wvs), np.nan),
            "T_LCP": np.full(len(wvs), np.nan),
            "R_RCP": np.full(len(wvs), np.nan),
            "R_LCP": np.full(len(wvs), np.nan),
            "T_total": np.full(len(wvs), np.nan),
            "cd": np.full(len(wvs), np.nan),
            "energy_residual": np.full(len(wvs), np.nan),
        }
    out = q.get()
    if out["peak_ram_mb"] > PHASE1_MAX_RAM_MB:
        out["status"] = "ABORTED_RAM"
        out["error_msg"] = f"Peak RAM {out['peak_ram_mb']:.1f} MB > {PHASE1_MAX_RAM_MB:.1f} MB"
    return out


# ---------------------------------------------------------------------------
# Phase 1: Truncation Order Benchmark (N_m in {1, 2})
# ---------------------------------------------------------------------------
def run_phase1_benchmark(workers: int = 1) -> list[dict]:
    """Run strictly N_m in {1, 2} at d = 300.0 nm for theta in {5, 45, 85} deg."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    wvs = build_wavelength_grid()
    cases = [
        ("A-1", 5.0, 300.0, 1),
        ("A-2", 5.0, 300.0, 2),
        ("B-1", 45.0, 300.0, 1),
        ("B-2", 45.0, 300.0, 2),
        ("C-1", 85.0, 300.0, 1),
        ("C-2", 85.0, 300.0, 2),
    ]
    print(f"=== Phase 1 Benchmark: {len(cases)} runs | {len(wvs)} wavelengths ({wvs[0]:.1f}-{wvs[-1]:.1f} nm) ===")
    results: list[dict] = []

    for i, (cid, theta, d_nm, n_m) in enumerate(cases):
        job = {
            "idx": i,
            "coord_id": cid,
            "theta_deg": theta,
            "d_nm": d_nm,
            "n_m": n_m,
            "wavelengths_nm": wvs,
        }
        print(f"  Running {cid}: theta={theta:.1f} deg, d={d_nm:.1f} nm, N_m={n_m} ...", flush=True)
        out = _run_isolated_with_timeout(job, timeout_s=PHASE1_TIMEOUT_S)
        results.append(out)
        print(
            f"    -> {cid}: runtime={out['runtime_s']:.2f}s | peak_RAM={out['peak_ram_mb']:.1f} MB "
            f"| max_res={out['max_res']:.3e} | status={out['status']}",
            flush=True,
        )

    # Check empirical C4 symmetry between A-2 (5 deg) and C-2 (85 deg)
    a2 = next(r for r in results if r["coord_id"] == "A-2")
    c2 = next(r for r in results if r["coord_id"] == "C-2")
    sym_max_diff = float(np.nanmax(np.abs(a2["T_total"] - c2["T_total"])))
    print(f"  Phase 1 C4 symmetry check |T_total(5 deg) - T_total(85 deg)| max = {sym_max_diff:.3e}")

    # Extrapolate 80-point Stage 1 wall-clock runtime at N_m = 2
    n2_times = [r["runtime_s"] for r in results if r["N_m"] == 2 and r["status"] != "ABORTED_TIMEOUT"]
    mean_n2_s = float(np.mean(n2_times)) if n2_times else float("nan")
    print(
        f"  Mean N_m=2 runtime: {mean_n2_s:.2f}s/design -> "
        f"80 pts serial ~ {80 * mean_n2_s / 60.0:.1f} min | "
        f"4 workers ~ {80 * mean_n2_s / (4 * 60.0):.1f} min | "
        f"6 workers ~ {80 * mean_n2_s / (6 * 60.0):.1f} min"
    )

    # Save benchmark artifacts
    summary_rows = [
        {
            k: r[k]
            for k in (
                "coord_id", "theta_deg", "d_nm", "N_m", "runtime_s",
                "peak_ram_mb", "max_res", "max_res_lcp", "status", "error_msg",
            )
        }
        for r in results
    ]
    meta = {
        "n_wavelengths": int(len(wvs)),
        "wavelength_range_nm": [float(wvs[0]), float(wvs[-1])],
        "a_nm": A_NM,
        "thickness_nm": THICKNESS_NM,
        "radius_nm": RADIUS_NM,
        "slab_material": SLAB_MATERIAL,
        "hole_material": HOLE_MATERIAL,
        "eps_resolution": EPS_RESOLUTION,
        "c4_symmetry_max_abs_diff_5_vs_85_nm2": sym_max_diff,
        "mean_nm2_runtime_s": mean_n2_s,
        "rows": summary_rows,
    }
    with open(RESULTS_DIR / "phase1_benchmark.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    np.savez_compressed(
        RESULTS_DIR / "phase1_benchmark.npz",
        wavelengths_nm=wvs,
        coord_id=np.array([r["coord_id"] for r in results]),
        theta_deg=np.array([r["theta_deg"] for r in results], dtype=float),
        d_nm=np.array([r["d_nm"] for r in results], dtype=float),
        N_m=np.array([r["N_m"] for r in results], dtype=int),
        runtime_s=np.array([r["runtime_s"] for r in results], dtype=float),
        peak_ram_mb=np.array([r["peak_ram_mb"] for r in results], dtype=float),
        max_res=np.array([r["max_res"] for r in results], dtype=float),
        status=np.array([r["status"] for r in results]),
        T_RCP=np.vstack([r["T_RCP"] for r in results]),
        T_LCP=np.vstack([r["T_LCP"] for r in results]),
        R_RCP=np.vstack([r["R_RCP"] for r in results]),
        R_LCP=np.vstack([r["R_LCP"] for r in results]),
        T_total=np.vstack([r["T_total"] for r in results]),
        cd=np.vstack([r["cd"] for r in results]),
        energy_residual=np.vstack([r["energy_residual"] for r in results]),
    )
    print(f"Saved Phase 1 results to {RESULTS_DIR / 'phase1_benchmark.json'} and .npz")
    return results


# ---------------------------------------------------------------------------
# Phase 2 Boundary Check (theta = 0.0 and theta = 90.0 deg)
# ---------------------------------------------------------------------------
def run_boundary_check() -> dict:
    """Test untwisted/aligned boundary limits theta = 0.0 deg and theta = 90.0 deg."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    wvs = build_wavelength_grid()
    print("=== Phase 2 Boundary Check: theta = 0.0 deg and 90.0 deg at d = 300.0 nm, N_m = 2 ===")
    boundary_rows = []
    for idx, theta in enumerate((0.0, 90.0)):
        job = {
            "idx": idx,
            "coord_id": f"BND-{int(theta)}",
            "theta_deg": theta,
            "d_nm": 300.0,
            "n_m": 2,
            "wavelengths_nm": wvs,
        }
        with ProcessPoolExecutor(max_workers=1) as pool:
            out = pool.submit(_simulate_single, job).result(timeout=PHASE1_TIMEOUT_S)
        boundary_rows.append(out)
        print(
            f"  Boundary theta={theta:.1f} deg: runtime={out['runtime_s']:.2f}s "
            f"| max_res={out['max_res']:.3e} | status={out['status']} "
            f"| err='{out['error_msg']}'",
            flush=True,
        )

    both_ok = all(r["status"] == "CONVERGED" for r in boundary_rows)
    theta_min, theta_max = (0.0, 90.0) if both_ok else (1.0, 89.0)
    note = (
        "Both theta=0.0 deg and theta=90.0 deg converged cleanly without singularities; "
        "full domain [0.0, 90.0] deg retained."
        if both_ok
        else "Singularity or non-convergence detected at untwisted/aligned limits; "
        "sampling bounds shifted to [1.0, 89.0] deg per specification."
    )
    print(f"  Boundary decision: theta in [{theta_min}, {theta_max}] deg ({note})")

    payload = {
        "both_boundaries_clean": both_ok,
        "theta_min": theta_min,
        "theta_max": theta_max,
        "note": note,
        "rows": [
            {
                k: r[k]
                for k in (
                    "coord_id", "theta_deg", "d_nm", "N_m", "runtime_s",
                    "peak_ram_mb", "max_res", "max_res_lcp", "status", "error_msg",
                )
            }
            for r in boundary_rows
        ],
    }
    with open(RESULTS_DIR / "phase2_boundary_check.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    return payload


# ---------------------------------------------------------------------------
# Phase 2: N = 80 Optimized LHS Global Scouting Sweep at N_m = 2
# ---------------------------------------------------------------------------
CSV_COLUMNS = [
    "sample_idx",
    "theta_deg",
    "d_nm",
    "N_m",
    "status",
    "max_res",
    "max_res_lcp",
    "runtime_s",
    "peak_ram_mb",
    "T_peak_532",
    "lambda_peak_532",
    "p_532",
    "T_peak_633",
    "lambda_peak_633",
    "p_633",
    "T_bg",
    "G_dual",
    "Score_Tier1",
    "low_confidence_angle_flag",
    "broadband_flag",
    "shape",
    "error_msg",
]


def _write_checkpoint(
    npz_path: Path,
    csv_path: Path,
    wvs: np.ndarray,
    coords: np.ndarray,
    completed: dict[int, dict],
    theta_min: float,
    theta_max: float,
) -> None:
    """Atomically write stage1_scouting_results.npz and stage1_summary.csv."""
    n_total = len(coords)
    n_w = len(wvs)

    done_mask = np.zeros(n_total, dtype=bool)
    n_m_arr = np.full(n_total, 2, dtype=int)
    runtime_arr = np.full(n_total, np.nan, dtype=float)
    ram_arr = np.full(n_total, np.nan, dtype=float)
    max_res_arr = np.full(n_total, np.nan, dtype=float)
    max_res_lcp_arr = np.full(n_total, np.nan, dtype=float)
    status_arr = np.full(n_total, "PENDING", dtype=object)
    err_arr = np.full(n_total, "", dtype=object)
    low_conf_arr = np.zeros(n_total, dtype=bool)

    T_RCP = np.full((n_total, n_w), np.nan, dtype=float)
    T_LCP = np.full((n_total, n_w), np.nan, dtype=float)
    R_RCP = np.full((n_total, n_w), np.nan, dtype=float)
    R_LCP = np.full((n_total, n_w), np.nan, dtype=float)
    T_total = np.full((n_total, n_w), np.nan, dtype=float)
    cd = np.full((n_total, n_w), np.nan, dtype=float)
    energy_res = np.full((n_total, n_w), np.nan, dtype=float)

    t_p532 = np.full(n_total, np.nan, dtype=float)
    l_p532 = np.full(n_total, np.nan, dtype=float)
    p532 = np.full(n_total, np.nan, dtype=float)
    t_p633 = np.full(n_total, np.nan, dtype=float)
    l_p633 = np.full(n_total, np.nan, dtype=float)
    p633 = np.full(n_total, np.nan, dtype=float)
    t_bg = np.full(n_total, np.nan, dtype=float)
    g_dual = np.full(n_total, np.nan, dtype=float)
    score_t1 = np.full(n_total, np.nan, dtype=float)

    for i, rec in completed.items():
        done_mask[i] = True
        n_m_arr[i] = int(rec["N_m"])
        runtime_arr[i] = float(rec["runtime_s"])
        ram_arr[i] = float(rec["peak_ram_mb"])
        max_res_arr[i] = float(rec["max_res"])
        max_res_lcp_arr[i] = float(rec.get("max_res_lcp", np.nan))
        status_arr[i] = str(rec["status"])
        err_arr[i] = str(rec.get("error_msg", ""))
        low_conf_arr[i] = bool(rec["low_confidence_angle_flag"])

        T_RCP[i] = rec["T_RCP"]
        T_LCP[i] = rec["T_LCP"]
        R_RCP[i] = rec["R_RCP"]
        R_LCP[i] = rec["R_LCP"]
        T_total[i] = rec["T_total"]
        cd[i] = rec["cd"]
        energy_res[i] = rec["energy_residual"]

        t_p532[i] = float(rec["T_peak_532"])
        l_p532[i] = float(rec["lambda_peak_532"])
        p532[i] = float(rec["p_532"])
        t_p633[i] = float(rec["T_peak_633"])
        l_p633[i] = float(rec["lambda_peak_633"])
        p633[i] = float(rec["p_633"])
        t_bg[i] = float(rec["T_bg"])
        g_dual[i] = float(rec["G_dual"])
        score_t1[i] = float(rec["Score_Tier1"])

    solver_flags_json = json.dumps({
        "a_nm": A_NM,
        "thickness_nm": THICKNESS_NM,
        "thickness_norm": THICKNESS_NORM,
        "radius_nm": RADIUS_NM,
        "radius_norm": RADIUS_NORM,
        "slab_material": SLAB_MATERIAL,
        "hole_material": HOLE_MATERIAL,
        "eps_resolution": EPS_RESOLUTION,
        "theta_inc_deg": 0.0,
        "phi_inc_deg": 0.0,
        "theta_min": theta_min,
        "theta_max": theta_max,
        "d_min_nm": D_MIN_NM,
        "d_max_nm": D_MAX_NM,
        "sampler": "scipy.stats.qmc.LatinHypercube(d=2, optimization='random-cd', seed=42)",
        "n_samples": n_total,
        "N_m": 2,
    })

    # Atomic NPZ write (keep .npz extension on temp path so np.savez_compressed doesn't double-append)
    tmp_npz = npz_path.with_name(npz_path.stem + ".tmp.npz")
    np.savez_compressed(
        tmp_npz,
        wavelengths_nm=wvs,
        freqs=A_NM / wvs,
        theta_deg=coords[:, 0],
        d_nm=coords[:, 1],
        N_m=n_m_arr,
        completed=done_mask,
        runtime_s=runtime_arr,
        peak_ram_mb=ram_arr,
        max_res=max_res_arr,
        max_res_lcp=max_res_lcp_arr,
        status=status_arr.astype(str),
        error_msg=err_arr.astype(str),
        low_confidence_angle_flag=low_conf_arr,
        T_RCP=T_RCP,
        T_LCP=T_LCP,
        R_RCP=R_RCP,
        R_LCP=R_LCP,
        T_total=T_total,
        cd=cd,
        energy_residual=energy_res,
        T_peak_532=t_p532,
        lambda_peak_532=l_p532,
        p_532=p532,
        T_peak_633=t_p633,
        lambda_peak_633=l_p633,
        p_633=p633,
        T_bg=t_bg,
        G_dual=g_dual,
        Score_Tier1=score_t1,
        solver_flags_json=np.array(solver_flags_json),
    )
    os.replace(tmp_npz, npz_path)

    # Atomic CSV write
    tmp_csv = csv_path.with_name(csv_path.stem + ".tmp.csv")
    with open(tmp_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for i in range(n_total):
            if i in completed:
                rec = completed[i]
                writer.writerow({
                    "sample_idx": i,
                    "theta_deg": f"{coords[i, 0]:.6f}",
                    "d_nm": f"{coords[i, 1]:.6f}",
                    "N_m": int(rec["N_m"]),
                    "status": rec["status"],
                    "max_res": f"{rec['max_res']:.6e}",
                    "max_res_lcp": f"{rec.get('max_res_lcp', np.nan):.6e}",
                    "runtime_s": f"{rec['runtime_s']:.3f}",
                    "peak_ram_mb": f"{rec['peak_ram_mb']:.2f}",
                    "T_peak_532": f"{rec['T_peak_532']:.6f}",
                    "lambda_peak_532": f"{rec['lambda_peak_532']:.4f}",
                    "p_532": f"{rec['p_532']:.6f}",
                    "T_peak_633": f"{rec['T_peak_633']:.6f}",
                    "lambda_peak_633": f"{rec['lambda_peak_633']:.4f}",
                    "p_633": f"{rec['p_633']:.6f}",
                    "T_bg": f"{rec['T_bg']:.6f}",
                    "G_dual": f"{rec['G_dual']:.6f}",
                    "Score_Tier1": f"{rec['Score_Tier1']:.6f}",
                    "low_confidence_angle_flag": bool(rec["low_confidence_angle_flag"]),
                    "broadband_flag": bool(np.isfinite(rec["T_bg"]) and rec["T_bg"] > 0.40),
                    "shape": rec.get("shape", f"({n_w},)"),
                    "error_msg": rec.get("error_msg", ""),
                })
    os.replace(tmp_csv, csv_path)


def _load_existing_checkpoint(npz_path: Path) -> dict[int, dict]:
    """Resume completed points from an existing checkpoint if present."""
    if not npz_path.exists():
        return {}
    d = np.load(npz_path, allow_pickle=False)
    done = d["completed"]
    completed: dict[int, dict] = {}
    for i in np.where(done)[0]:
        idx = int(i)
        completed[idx] = {
            "idx": idx,
            "coord_id": f"LHS-{idx:02d}",
            "theta_deg": float(d["theta_deg"][idx]),
            "d_nm": float(d["d_nm"][idx]),
            "N_m": int(d["N_m"][idx]),
            "runtime_s": float(d["runtime_s"][idx]),
            "peak_ram_mb": float(d["peak_ram_mb"][idx]),
            "max_res": float(d["max_res"][idx]),
            "max_res_lcp": float(d["max_res_lcp"][idx]),
            "status": str(d["status"][idx]),
            "error_msg": str(d["error_msg"][idx]),
            "low_confidence_angle_flag": bool(d["low_confidence_angle_flag"][idx]),
            "shape": str(d["T_RCP"][idx].shape),
            "freqs": d["freqs"],
            "T_RCP": d["T_RCP"][idx],
            "T_LCP": d["T_LCP"][idx],
            "R_RCP": d["R_RCP"][idx],
            "R_LCP": d["R_LCP"][idx],
            "T_total": d["T_total"][idx],
            "cd": d["cd"][idx],
            "energy_residual": d["energy_residual"][idx],
            "T_peak_532": float(d["T_peak_532"][idx]),
            "lambda_peak_532": float(d["lambda_peak_532"][idx]),
            "p_532": float(d["p_532"][idx]),
            "T_peak_633": float(d["T_peak_633"][idx]),
            "lambda_peak_633": float(d["lambda_peak_633"][idx]),
            "p_633": float(d["p_633"][idx]),
            "T_bg": float(d["T_bg"][idx]),
            "G_dual": float(d["G_dual"][idx]),
            "Score_Tier1": float(d["Score_Tier1"][idx]),
        }
    return completed


def run_phase2_sweep(
    workers: int = 4,
    batch_checkpoint_size: int = 4,
    n_samples: int = 80,
    seed: int = 42,
    resume: bool = True,
) -> dict:
    """Execute the N=80 optimized LHS Stage 1 scouting sweep at N_m=2."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    wvs = build_wavelength_grid()

    # Load or run boundary check
    bnd_path = RESULTS_DIR / "phase2_boundary_check.json"
    if bnd_path.exists():
        with open(bnd_path, "r", encoding="utf-8") as f:
            bnd = json.load(f)
    else:
        bnd = run_boundary_check()

    theta_min = float(bnd["theta_min"])
    theta_max = float(bnd["theta_max"])

    # Generate all 80 optimized LHS coordinates upfront
    sampler = qmc.LatinHypercube(d=2, optimization="random-cd", seed=seed)
    unit = sampler.random(n=n_samples)
    coords = qmc.scale(unit, [theta_min, D_MIN_NM], [theta_max, D_MAX_NM])

    assert len(np.unique(coords[:, 0])) == n_samples, "Expected 80 unique theta values"
    assert len(np.unique(coords[:, 1])) == n_samples, "Expected 80 unique d values"

    npz_path = RESULTS_DIR / "stage1_scouting_results.npz"
    csv_path = RESULTS_DIR / "stage1_summary.csv"

    completed = _load_existing_checkpoint(npz_path) if resume else {}
    pending_indices = [i for i in range(n_samples) if i not in completed]

    print(
        f"=== Phase 2 Sweep: N={n_samples} LHS (seed={seed}, N_m=2) | "
        f"theta in [{theta_min}, {theta_max}] deg, d in [{D_MIN_NM}, {D_MAX_NM}] nm | "
        f"workers={workers} | already_done={len(completed)} | remaining={len(pending_indices)} ===",
        flush=True,
    )

    t_sweep_start = time.perf_counter()
    since_ckpt = 0

    if pending_indices:
        jobs = [
            {
                "idx": i,
                "coord_id": f"LHS-{i:02d}",
                "theta_deg": float(coords[i, 0]),
                "d_nm": float(coords[i, 1]),
                "n_m": 2,
                "wavelengths_nm": wvs,
            }
            for i in pending_indices
        ]
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futs = {pool.submit(_simulate_single, j): j["idx"] for j in jobs}
            for fut in as_completed(futs):
                rec = fut.result()
                idx = rec["idx"]
                completed[idx] = rec
                since_ckpt += 1
                n_done = len(completed)
                elapsed = time.perf_counter() - t_sweep_start
                flag_str = ""
                if rec["status"] != "CONVERGED":
                    flag_str = f" [FLAG:{rec['status']} {rec['error_msg']}]"
                elif rec["low_confidence_angle_flag"]:
                    flag_str = " [LOW-CONF-ANGLE]"
                print(
                    f"  [{n_done:02d}/{n_samples}] idx={idx:02d} theta={rec['theta_deg']:6.2f} deg "
                    f"d={rec['d_nm']:6.2f} nm | t={rec['runtime_s']:5.1f}s | res={rec['max_res']:.2e} "
                    f"| Score={rec['Score_Tier1']:+.4f} | wall={elapsed/60:.1f}m{flag_str}",
                    flush=True,
                )
                if since_ckpt >= batch_checkpoint_size or n_done == n_samples:
                    _write_checkpoint(npz_path, csv_path, wvs, coords, completed, theta_min, theta_max)
                    since_ckpt = 0
                    print(f"    -> Checkpointed {n_done}/{n_samples} points to {npz_path.name} & {csv_path.name}", flush=True)
    else:
        _write_checkpoint(npz_path, csv_path, wvs, coords, completed, theta_min, theta_max)

    # Also evaluate historical baseline from pl-detection/initial-discovery.ipynb (19 deg, 234 nm)
    baseline_path = RESULTS_DIR / "baseline_19deg_234nm.npz"
    if not baseline_path.exists():
        print("=== Evaluating Historical Baseline (theta=19.0 deg, d=234.0 nm, N_m=2) ===", flush=True)
        b_job = {
            "idx": -1,
            "coord_id": "BASELINE-19-234",
            "theta_deg": 19.0,
            "d_nm": 234.0,
            "n_m": 2,
            "wavelengths_nm": wvs,
        }
        with ProcessPoolExecutor(max_workers=1) as pool:
            b_rec = pool.submit(_simulate_single, b_job).result()
        np.savez_compressed(
            baseline_path,
            wavelengths_nm=wvs,
            freqs=b_rec["freqs"],
            theta_deg=np.array(b_rec["theta_deg"]),
            d_nm=np.array(b_rec["d_nm"]),
            N_m=np.array(b_rec["N_m"]),
            runtime_s=np.array(b_rec["runtime_s"]),
            peak_ram_mb=np.array(b_rec["peak_ram_mb"]),
            max_res=np.array(b_rec["max_res"]),
            status=np.array(b_rec["status"]),
            T_RCP=b_rec["T_RCP"],
            T_LCP=b_rec["T_LCP"],
            R_RCP=b_rec["R_RCP"],
            R_LCP=b_rec["R_LCP"],
            T_total=b_rec["T_total"],
            cd=b_rec["cd"],
            energy_residual=b_rec["energy_residual"],
            T_peak_532=np.array(b_rec["T_peak_532"]),
            lambda_peak_532=np.array(b_rec["lambda_peak_532"]),
            p_532=np.array(b_rec["p_532"]),
            T_peak_633=np.array(b_rec["T_peak_633"]),
            lambda_peak_633=np.array(b_rec["lambda_peak_633"]),
            p_633=np.array(b_rec["p_633"]),
            T_bg=np.array(b_rec["T_bg"]),
            G_dual=np.array(b_rec["G_dual"]),
            Score_Tier1=np.array(b_rec["Score_Tier1"]),
        )
        print(
            f"  Baseline (19.0 deg, 234.0 nm): runtime={b_rec['runtime_s']:.2f}s "
            f"| max_res={b_rec['max_res']:.3e} | Score_Tier1={b_rec['Score_Tier1']:.4f}",
            flush=True,
        )

    # Run a dedicated C4 symmetry pair check on the top-1 design if not already mirrored
    sweep_wall_s = float(time.perf_counter() - t_sweep_start)
    meta_out = {
        "sweep_wall_s": sweep_wall_s,
        "workers": workers,
        "n_samples": n_samples,
        "seed": seed,
        "theta_min": theta_min,
        "theta_max": theta_max,
    }
    with open(RESULTS_DIR / "phase2_run_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta_out, f, indent=2)
    print(f"Phase 2 complete in {sweep_wall_s/60.0:.2f} min.")
    return meta_out


# ---------------------------------------------------------------------------
# Phase 3 & Phase 4 Analysis Summary
# ---------------------------------------------------------------------------
def run_phase3_and_4_analysis() -> dict:
    """Compute Phase 3 checks, Phase 4 Top-3 basins, and export JSON summary for report."""
    wvs = build_wavelength_grid()
    sanity = verify_tier1_sanity_checks(wvs)

    npz_path = RESULTS_DIR / "stage1_scouting_results.npz"
    d = np.load(npz_path, allow_pickle=False)
    flags = json.loads(str(d["solver_flags_json"]))
    theta_min = float(flags["theta_min"])
    theta_max = float(flags["theta_max"])

    records = []
    n_total = len(d["theta_deg"])
    for i in range(n_total):
        t_tot = d["T_total"][i]
        all_fin = bool(np.all(np.isfinite(t_tot)))
        metrics = compute_tier1_metrics(wvs, t_tot) if all_fin else {
            "T_peak_532": float("nan"),
            "lambda_peak_532": float("nan"),
            "p_532": float("nan"),
            "T_peak_633": float("nan"),
            "lambda_peak_633": float("nan"),
            "p_633": float("nan"),
            "T_bg": float("nan"),
            "G_dual": float("nan"),
            "Score_Tier1": float("nan"),
        }
        records.append({
            "sample_idx": i,
            "theta_deg": float(d["theta_deg"][i]),
            "d_nm": float(d["d_nm"][i]),
            "N_m": int(d["N_m"][i]),
            "status": str(d["status"][i]),
            "max_res": float(d["max_res"][i]),
            "max_res_lcp": float(d["max_res_lcp"][i]),
            "runtime_s": float(d["runtime_s"][i]),
            "peak_ram_mb": float(d["peak_ram_mb"][i]),
            "low_confidence_angle_flag": bool(d["theta_deg"][i] <= 10.0 or d["theta_deg"][i] >= 80.0),
            "broadband_flag": bool(np.isfinite(metrics["T_bg"]) and metrics["T_bg"] > 0.40),
            "error_msg": str(d["error_msg"][i]),
            **metrics,
        })

    converged = [r for r in records if r["status"] == "CONVERGED" and r["max_res"] <= ENERGY_RESIDUAL_LIMIT]
    unconverged = [r for r in records if r["status"] != "CONVERGED" or r["max_res"] > ENERGY_RESIDUAL_LIMIT]
    ranked = sorted(converged, key=lambda r: r["Score_Tier1"], reverse=True)
    scores = [r["Score_Tier1"] for r in converged]

    basins = select_top_k_basins(
        records,
        k=3,
        min_sep=0.20,
        theta_min=theta_min,
        theta_max=theta_max,
    )

    # Load baseline if available
    baseline_info = None
    b_path = RESULTS_DIR / "baseline_19deg_234nm.npz"
    if b_path.exists():
        bd = np.load(b_path, allow_pickle=False)
        bm = compute_tier1_metrics(wvs, bd["T_total"])
        dist_b1 = (
            normalized_distance(
                float(bd["theta_deg"]), float(bd["d_nm"]),
                basins[0]["theta_deg"], basins[0]["d_nm"],
                theta_min=theta_min, theta_max=theta_max,
            )
            if basins else float("nan")
        )
        baseline_info = {
            "theta_deg": float(bd["theta_deg"]),
            "d_nm": float(bd["d_nm"]),
            "max_res": float(bd["max_res"]),
            "status": str(bd["status"]),
            "dist_to_basin1": dist_b1,
            **bm,
        }

    # Check empirical C4 symmetry across the 80 LHS points via nearest mirror pairs (theta vs 90-theta at close d)
    mirror_pairs = []
    for i in range(n_total):
        if records[i]["status"] != "CONVERGED":
            continue
        for j in range(i + 1, n_total):
            if records[j]["status"] != "CONVERGED":
                continue
            d_theta_mirror = abs((records[i]["theta_deg"] + records[j]["theta_deg"]) - 90.0)
            d_gap = abs(records[i]["d_nm"] - records[j]["d_nm"])
            if d_theta_mirror <= 3.0 and d_gap <= 15.0:
                max_spec_diff = float(np.max(np.abs(d["T_total"][i] - d["T_total"][j])))
                score_diff = abs(records[i]["Score_Tier1"] - records[j]["Score_Tier1"])
                mirror_pairs.append({
                    "i": i,
                    "j": j,
                    "theta_i": records[i]["theta_deg"],
                    "d_i": records[i]["d_nm"],
                    "theta_j": records[j]["theta_deg"],
                    "d_j": records[j]["d_nm"],
                    "d_theta_mirror": d_theta_mirror,
                    "d_gap_nm": d_gap,
                    "score_i": records[i]["Score_Tier1"],
                    "score_j": records[j]["Score_Tier1"],
                    "score_abs_diff": score_diff,
                    "max_T_total_diff": max_spec_diff,
                })

    summary = {
        "tier1_sanity_checks": sanity,
        "total_runs": n_total,
        "converged_count": len(converged),
        "unconverged_count": len(unconverged),
        "unconverged_records": unconverged,
        "score_distribution": {
            "min": float(np.min(scores)) if scores else float("nan"),
            "median": float(np.median(scores)) if scores else float("nan"),
            "max": float(np.max(scores)) if scores else float("nan"),
            "mean": float(np.mean(scores)) if scores else float("nan"),
            "std": float(np.std(scores)) if scores else float("nan"),
        },
        "top10": ranked[:10],
        "basins": basins,
        "baseline": baseline_info,
        "broadband_candidates": [r for r in ranked if r["T_bg"] > 0.40],
        "low_conf_top10": [r for r in ranked[:10] if r["low_confidence_angle_flag"]],
        "mirror_pairs_near_45": sorted(mirror_pairs, key=lambda x: x["d_theta_mirror"] + x["d_gap_nm"] / 10.0)[:5],
        "runtime_stats_s": {
            "min": float(np.nanmin(d["runtime_s"])),
            "median": float(np.nanmedian(d["runtime_s"])),
            "mean": float(np.nanmean(d["runtime_s"])),
            "max": float(np.nanmax(d["runtime_s"])),
            "sum_cpu_s": float(np.nansum(d["runtime_s"])),
        },
        "peak_ram_stats_mb": {
            "min": float(np.nanmin(d["peak_ram_mb"])),
            "median": float(np.nanmedian(d["peak_ram_mb"])),
            "max": float(np.nanmax(d["peak_ram_mb"])),
        },
    }
    with open(RESULTS_DIR / "stage1_analysis_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved Phase 3/4 analysis summary to {RESULTS_DIR / 'stage1_analysis_summary.json'}")
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description="Stage 1 RCWA4D Global Scouting Driver")
    p.add_argument(
        "--phase",
        choices=["phase0", "phase1", "boundary", "phase2", "analyze"],
        required=True,
    )
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--no-resume", action="store_true")
    args = p.parse_args()

    if args.phase == "phase0":
        print("Phase 0:", run_phase0_assertions())
    elif args.phase == "phase1":
        run_phase1_benchmark(workers=1)
    elif args.phase == "boundary":
        run_boundary_check()
    elif args.phase == "phase2":
        run_phase2_sweep(
            workers=args.workers,
            batch_checkpoint_size=args.batch_size,
            resume=not args.no_resume,
        )
    elif args.phase == "analyze":
        summary = run_phase3_and_4_analysis()
        print(json.dumps({
            "converged": summary["converged_count"],
            "unconverged": summary["unconverged_count"],
            "score_dist": summary["score_distribution"],
            "basins": [
                {
                    "id": b["basin_id"],
                    "theta": round(b["theta_deg"], 2),
                    "d": round(b["d_nm"], 2),
                    "score": round(b["Score_Tier1"], 4),
                    "D_norm": None if np.isnan(b["min_separation_D_norm"]) else round(b["min_separation_D_norm"], 3),
                }
                for b in summary["basins"]
            ],
        }, indent=2))


if __name__ == "__main__":
    main()

