"""Stage 2A: 4D Scale-Invariant Dual-Band Reflection/Notch Scouting Sweep (N = 60, N_m = 2).

Explores 4D dimensionless twisted-bilayer PhC parameter space:
  - theta_deg in [10.0, 45.0]  (C4-folded, avoiding low-confidence <= 10 deg)
  - d_over_a  in [0.05, 0.45]
  - t_over_a  in [0.16, 0.32]
  - r_over_a  in [0.18, 0.38]

using 4D optimized Latin Hypercube Sampling (seed=42) over 250 uniform normalized
frequency points f_tilde = a / lambda in [0.60, 0.90] (delta_f ~ 0.001205) at fixed
N_m = 2 with the exact fast bilayer solver `simulate_design_exact`.

Checkpoints atomically every <= 4 runs to:
  - pl-detection/results/stage2a_4d_scouting.npz
  - pl-detection/results/stage2a_summary.csv

Produces:
  - pl-detection/results/stage2a_analysis.json
  - pl-detection/results/stage2a_top6_spectra.png
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import resource
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

# Prevent nested BLAS oversubscription inside parallel worker processes
for _var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ.setdefault(_var, "1")

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_stage2a")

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
from scipy.stats import qmc

from data_generation.parameter_sampler import DesignParams
from stage1_metrics import ENERGY_RESIDUAL_LIMIT
from stage1_scouting import (
    EPS_RESOLUTION,
    HOLE_MATERIAL,
    SLAB_MATERIAL,
    simulate_design_exact,
)

# ---------------------------------------------------------------------------
# Stage 2A Fixed Configuration
# ---------------------------------------------------------------------------
N_SAMPLES: int = 60
LHS_SEED: int = 42
N_M_FIXED: int = 2

# 4D parameter bounds: [theta_deg, d_over_a, t_over_a, r_over_a]
BOUNDS_LOW = np.array([10.0, 0.05, 0.16, 0.18], dtype=float)
BOUNDS_HIGH = np.array([45.0, 0.45, 0.32, 0.38], dtype=float)

# Uniform normalized frequency grid f_tilde = a / lambda in [0.60, 0.90]
N_FREQS: int = 250
F_TILDE_MIN: float = 0.60
F_TILDE_MAX: float = 0.90
F_TILDE: np.ndarray = np.linspace(F_TILDE_MIN, F_TILDE_MAX, N_FREQS, dtype=float)

# Dual-band scale-invariant scoring constants
TARGET_LAM1_NM: float = 532.0
TARGET_LAM2_NM: float = 633.0
TARGET_RATIO: float = TARGET_LAM2_NM / TARGET_LAM1_NM  # 1.1898496240601504
RATIO_TOL: float = 0.03                                 # +-3% -> [1.15415, 1.22555]
PROX_SIGMA_NM: float = 7.5
BG_PENALTY_BETA: float = 0.6
Q_CAP: float = 200.0
FILTER_WIN_MIN_NM: float = 512.0
FILTER_WIN_MAX_NM: float = 648.0
EXCLUSION_HALF_WIDTH_NM: float = 15.0

# Peak detection thresholds
PEAK_HEIGHT: float = 0.50
PEAK_PROMINENCE: float = 0.25
PEAK_DISTANCE: int = 3

# Fabrication flag thresholds (nm)
FAB_MIN_A_NM: float = 300.0
FAB_MIN_D_NM: float = 20.0
FAB_MIN_R_NM: float = 50.0

NPZ_PATH: Path = RESULTS_DIR / "stage2a_4d_scouting.npz"
CSV_PATH: Path = RESULTS_DIR / "stage2a_summary.csv"
ANALYSIS_JSON_PATH: Path = RESULTS_DIR / "stage2a_analysis.json"
TOP6_PLOT_PATH: Path = RESULTS_DIR / "stage2a_top6_spectra.png"

CSV_COLUMNS = [
    "idx",
    "theta_deg",
    "d_over_a",
    "t_over_a",
    "r_over_a",
    "N_m",
    "status",
    "max_res",
    "max_res_lcp",
    "max_cons",
    "runtime_s",
    "peak_ram_mb",
    "n_peaks",
    "n_qualifying_pairs",
    "best_f1",
    "best_f2",
    "R_1",
    "Q_1",
    "R_2",
    "Q_2",
    "ratio",
    "ratio_err_pct",
    "lam_2_scaled",
    "lam_2_err_nm",
    "R_bg",
    "a_prime_nm",
    "t_prime_nm",
    "r_prime_nm",
    "d_prime_nm",
    "score",
    "flags",
    "closest_any_ratio",
    "error_msg",
]


def _peak_rss_mb() -> float:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return float(rss) / (1024.0 * 1024.0) if sys.platform == "darwin" else float(rss) / 1024.0


def generate_lhs_samples(n: int = N_SAMPLES, seed: int = LHS_SEED) -> np.ndarray:
    """Generate (n, 4) optimized LHS coordinates: [theta_deg, d_over_a, t_over_a, r_over_a]."""
    sampler = qmc.LatinHypercube(d=4, optimization="random-cd", seed=seed)
    unit = sampler.random(n=n)
    coords = qmc.scale(unit, BOUNDS_LOW, BOUNDS_HIGH)
    return np.asarray(coords, dtype=float)


# ---------------------------------------------------------------------------
# Scale-Invariant Dual-Band Scoring
# ---------------------------------------------------------------------------
def compute_fwhm_q(f: np.ndarray, y: np.ndarray, pidx: int) -> tuple[float, float]:
    """Compute Q = f_peak / delta_f_FWHM via linear interpolation at half-maximum."""
    peak_y = float(y[pidx])
    if not np.isfinite(peak_y) or peak_y <= 0.0:
        return float("nan"), float("nan")
    half = 0.5 * peak_y

    l = pidx
    while l > 0 and y[l] > half:
        l -= 1
    if y[l] > half:
        return float("nan"), float("nan")
    denom_l = float(y[l + 1] - y[l])
    f_l = float(f[l]) if denom_l == 0.0 else float(f[l] + (half - y[l]) / denom_l * (f[l + 1] - f[l]))

    r = pidx
    n = len(f)
    while r < n - 1 and y[r] > half:
        r += 1
    if y[r] > half:
        return float("nan"), float("nan")
    denom_r = float(y[r] - y[r - 1])
    f_r = float(f[r]) if denom_r == 0.0 else float(f[r - 1] + (half - y[r - 1]) / denom_r * (f[r] - f[r - 1]))

    df = float(f_r - f_l)
    if df <= 0.0:
        return float("nan"), float("nan")
    return float(f[pidx] / df), df


def score_spectrum_pairs(
    idx: int,
    theta_deg: float,
    d_over_a: float,
    t_over_a: float,
    r_over_a: float,
    f_tilde: np.ndarray,
    R_total: np.ndarray,
) -> dict:
    """Detect reflection peaks and score all scale-invariant dual-band peak pairs."""
    if not np.all(np.isfinite(R_total)):
        return {
            "idx": idx,
            "n_peaks": 0,
            "peaks": [],
            "n_total_pairs": 0,
            "n_qualifying_pairs": 0,
            "qualifying_pairs": [],
            "best_pair": None,
            "closest_any_ratio": float("nan"),
        }

    pks, _ = find_peaks(
        R_total,
        height=PEAK_HEIGHT,
        prominence=PEAK_PROMINENCE,
        distance=PEAK_DISTANCE,
    )
    peaks_info = []
    for p in pks:
        pi = int(p)
        q_val, df_val = compute_fwhm_q(f_tilde, R_total, pi)
        peaks_info.append({
            "pidx": pi,
            "f_tilde": float(f_tilde[pi]),
            "R": float(R_total[pi]),
            "Q": q_val,
            "delta_f_fwhm": df_val,
        })

    qualifying_pairs: list[dict] = []
    all_ratios: list[float] = []

    # f_tilde is strictly ascending -> i2 < i1 implies f_2 < f_1 (so lam_1 < lam_2)
    for pos2 in range(len(peaks_info)):
        for pos1 in range(pos2 + 1, len(peaks_info)):
            pk2 = peaks_info[pos2]
            pk1 = peaks_info[pos1]
            f_1 = pk1["f_tilde"]
            f_2 = pk2["f_tilde"]
            ratio = float(f_1 / f_2)
            all_ratios.append(ratio)

            rel_err = (ratio - TARGET_RATIO) / TARGET_RATIO
            if abs(rel_err) > RATIO_TOL:
                continue

            # Exact physical pitch pinning peak 1 to 532.0 nm
            a_prime_nm = float(TARGET_LAM1_NM * f_1)
            lam_1_scaled = float(a_prime_nm / f_1)  # 532.0 nm
            lam_2_scaled = float(TARGET_LAM1_NM * ratio)
            lam_2_err_nm = float(lam_2_scaled - TARGET_LAM2_NM)

            t_prime_nm = float(t_over_a * a_prime_nm)
            r_prime_nm = float(r_over_a * a_prime_nm)
            d_prime_nm = float(d_over_a * a_prime_nm)

            R_1 = pk1["R"]
            R_2 = pk2["R"]
            Q_1 = pk1["Q"]
            Q_2 = pk2["Q"]

            # Out-of-band R_bg over scaled [512, 648] nm excluding +-15 nm around 532 and 633 nm
            lam_scaled = a_prime_nm / f_tilde
            m_win = (lam_scaled >= FILTER_WIN_MIN_NM) & (lam_scaled <= FILTER_WIN_MAX_NM)
            m_ex1 = np.abs(lam_scaled - TARGET_LAM1_NM) <= EXCLUSION_HALF_WIDTH_NM
            m_ex2 = np.abs(lam_scaled - TARGET_LAM2_NM) <= EXCLUSION_HALF_WIDTH_NM
            m_bg = m_win & (~(m_ex1 | m_ex2))
            if np.any(m_bg):
                R_bg = float(np.mean(R_total[m_bg]))
            else:
                R_bg = float(np.mean(R_total[~(m_ex1 | m_ex2)]))

            # Composite score:
            # - High R_1, R_2 minus 0.6 * R_bg background penalty
            # - Gaussian proximity of lam_2_scaled to 633.0 nm (sigma = 7.5 nm)
            # - Dual-band amplitude balance (0.5 + 0.5 * min/max)
            # - Sharpness of BOTH peaks via log10(min(Q_1, Q_2)) capped at Q = 200
            p_ratio = float(np.exp(-(((lam_2_scaled - TARGET_LAM2_NM) / PROX_SIGMA_NM) ** 2)))
            g_dual = float(min(R_1, R_2) / (max(R_1, R_2) + 1e-6))
            contrast = float(max(0.0, 0.5 * (R_1 + R_2) - BG_PENALTY_BETA * R_bg))
            q_both_valid = bool(np.isfinite(Q_1) and np.isfinite(Q_2) and Q_1 > 0.0 and Q_2 > 0.0)
            q_min = float(min(Q_1, Q_2)) if q_both_valid else 1.0
            q_sharp = float(np.clip(np.log10(max(q_min, 1.0)) / np.log10(Q_CAP), 0.0, 1.0))
            score = float(contrast * p_ratio * (0.5 + 0.5 * g_dual) * q_sharp)

            flags_list: list[str] = []
            if a_prime_nm < FAB_MIN_A_NM:
                flags_list.append("a'<300")
            if d_prime_nm < FAB_MIN_D_NM:
                flags_list.append("d'<20")
            if r_prime_nm < FAB_MIN_R_NM:
                flags_list.append("r'<50")
            if not q_both_valid:
                flags_list.append("Q_EDGE")
            flags_str = ",".join(flags_list) if flags_list else "OK"

            qualifying_pairs.append({
                "idx": int(idx),
                "theta_deg": float(theta_deg),
                "d_over_a": float(d_over_a),
                "t_over_a": float(t_over_a),
                "r_over_a": float(r_over_a),
                "f_1": f_1,
                "f_2": f_2,
                "R_1": R_1,
                "Q_1": Q_1,
                "R_2": R_2,
                "Q_2": Q_2,
                "q_min": q_min if q_both_valid else float("nan"),
                "ratio": ratio,
                "ratio_err_pct": float(100.0 * rel_err),
                "lam_1_scaled": lam_1_scaled,
                "lam_2_scaled": lam_2_scaled,
                "lam_2_err_nm": lam_2_err_nm,
                "R_bg": R_bg,
                "a_prime_nm": a_prime_nm,
                "t_prime_nm": t_prime_nm,
                "r_prime_nm": r_prime_nm,
                "d_prime_nm": d_prime_nm,
                "p_ratio": p_ratio,
                "g_dual": g_dual,
                "q_sharp": q_sharp,
                "score": score,
                "flags": flags_str,
                "fab_ok": bool(
                    a_prime_nm >= FAB_MIN_A_NM
                    and d_prime_nm >= FAB_MIN_D_NM
                    and r_prime_nm >= FAB_MIN_R_NM
                ),
            })

    qualifying_pairs.sort(key=lambda d: d["score"], reverse=True)
    best_pair = qualifying_pairs[0] if qualifying_pairs else None
    closest_any = (
        float(min(all_ratios, key=lambda r: abs(r - TARGET_RATIO)))
        if all_ratios
        else float("nan")
    )

    return {
        "idx": int(idx),
        "n_peaks": len(peaks_info),
        "peaks": peaks_info,
        "n_total_pairs": len(all_ratios),
        "n_qualifying_pairs": len(qualifying_pairs),
        "qualifying_pairs": qualifying_pairs,
        "best_pair": best_pair,
        "closest_any_ratio": closest_any,
    }


# ---------------------------------------------------------------------------
# Parallel Worker
# ---------------------------------------------------------------------------
def _worker_stage2a(job: dict) -> dict:
    idx = int(job["idx"])
    theta_deg = float(job["theta_deg"])
    d_over_a = float(job["d_over_a"])
    t_over_a = float(job["t_over_a"])
    r_over_a = float(job["r_over_a"])
    f_tilde = np.asarray(job["f_tilde"], dtype=float)
    n_f = len(f_tilde)

    assert N_M_FIXED == 2, "Stage 2A must run strictly at fixed N_m = 2."

    params = DesignParams(
        theta_deg=theta_deg,
        thickness=t_over_a,
        gap=d_over_a,
        radius=r_over_a,
    )
    # Dimensionless a = 1.0 -> wavelengths = 1.0 / f_tilde so freqs = a / lam = f_tilde
    wvs_dimless = 1.0 / f_tilde

    t0 = time.perf_counter()
    try:
        res = simulate_design_exact(
            params,
            wvs_dimless,
            a_nm=1.0,
            N=N_M_FIXED,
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
                "Non-finite spectral output"
                if not all_fin
                else f"max_res={max_res:.3e}, max_res_lcp={max_res_lcp:.3e} >= {ENERGY_RESIDUAL_LIMIT:.1e}"
            )
        else:
            status = "CONVERGED"
            err_msg = ""

        return {
            "idx": idx,
            "theta_deg": theta_deg,
            "d_over_a": d_over_a,
            "t_over_a": t_over_a,
            "r_over_a": r_over_a,
            "N_m": N_M_FIXED,
            "runtime_s": runtime_s,
            "peak_ram_mb": peak_ram_mb,
            "max_res": max_res,
            "max_res_lcp": max_res_lcp,
            "max_cons": max_cons,
            "status": status,
            "error_msg": err_msg,
            "T_RCP": t_rcp,
            "T_LCP": t_lcp,
            "R_RCP": r_rcp,
            "R_LCP": r_lcp,
            "T_total": t_tot,
            "R_total": r_tot,
            "cd": cd,
            "energy_residual": e_res,
        }
    except Exception as exc:
        nan_arr = np.full(n_f, np.nan, dtype=float)
        return {
            "idx": idx,
            "theta_deg": theta_deg,
            "d_over_a": d_over_a,
            "t_over_a": t_over_a,
            "r_over_a": r_over_a,
            "N_m": N_M_FIXED,
            "runtime_s": float(time.perf_counter() - t0),
            "peak_ram_mb": _peak_rss_mb(),
            "max_res": float("inf"),
            "max_res_lcp": float("inf"),
            "max_cons": float("inf"),
            "status": "FAILED",
            "error_msg": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(),
            "T_RCP": nan_arr.copy(),
            "T_LCP": nan_arr.copy(),
            "R_RCP": nan_arr.copy(),
            "R_LCP": nan_arr.copy(),
            "T_total": nan_arr.copy(),
            "R_total": nan_arr.copy(),
            "cd": nan_arr.copy(),
            "energy_residual": nan_arr.copy(),
        }


# ---------------------------------------------------------------------------
# Atomic Checkpointing (.npz + .csv)
# ---------------------------------------------------------------------------
def _fmt(val: float, fmt_spec: str) -> str:
    return format(val, fmt_spec) if np.isfinite(val) else ""


def save_checkpoint(
    npz_path: Path,
    csv_path: Path,
    coords: np.ndarray,
    f_tilde: np.ndarray,
    completed: dict[int, dict],
) -> None:
    """Atomically write stage2a_4d_scouting.npz and stage2a_summary.csv."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    n_total = len(coords)
    n_f = len(f_tilde)

    done_mask = np.zeros(n_total, dtype=bool)
    n_m_arr = np.full(n_total, N_M_FIXED, dtype=int)
    runtime_arr = np.full(n_total, np.nan, dtype=float)
    ram_arr = np.full(n_total, np.nan, dtype=float)
    max_res_arr = np.full(n_total, np.nan, dtype=float)
    max_res_lcp_arr = np.full(n_total, np.nan, dtype=float)
    max_cons_arr = np.full(n_total, np.nan, dtype=float)
    status_arr = np.full(n_total, "PENDING", dtype=object)
    err_arr = np.full(n_total, "", dtype=object)

    T_RCP = np.full((n_total, n_f), np.nan, dtype=float)
    T_LCP = np.full((n_total, n_f), np.nan, dtype=float)
    R_RCP = np.full((n_total, n_f), np.nan, dtype=float)
    R_LCP = np.full((n_total, n_f), np.nan, dtype=float)
    T_total = np.full((n_total, n_f), np.nan, dtype=float)
    R_total = np.full((n_total, n_f), np.nan, dtype=float)
    cd = np.full((n_total, n_f), np.nan, dtype=float)
    energy_res = np.full((n_total, n_f), np.nan, dtype=float)

    for i, rec in completed.items():
        done_mask[i] = True
        n_m_arr[i] = int(rec["N_m"])
        runtime_arr[i] = float(rec["runtime_s"])
        ram_arr[i] = float(rec["peak_ram_mb"])
        max_res_arr[i] = float(rec["max_res"])
        max_res_lcp_arr[i] = float(rec["max_res_lcp"])
        max_cons_arr[i] = float(rec["max_cons"])
        status_arr[i] = str(rec["status"])
        err_arr[i] = str(rec.get("error_msg", ""))

        T_RCP[i] = rec["T_RCP"]
        T_LCP[i] = rec["T_LCP"]
        R_RCP[i] = rec["R_RCP"]
        R_LCP[i] = rec["R_LCP"]
        T_total[i] = rec["T_total"]
        R_total[i] = rec["R_total"]
        cd[i] = rec["cd"]
        energy_res[i] = rec["energy_residual"]

    solver_flags_json = json.dumps({
        "stage": "2A",
        "sampler": f"scipy.stats.qmc.LatinHypercube(d=4, optimization='random-cd', seed={LHS_SEED})",
        "n_samples": n_total,
        "bounds": {
            "theta_deg": [float(BOUNDS_LOW[0]), float(BOUNDS_HIGH[0])],
            "d_over_a": [float(BOUNDS_LOW[1]), float(BOUNDS_HIGH[1])],
            "t_over_a": [float(BOUNDS_LOW[2]), float(BOUNDS_HIGH[2])],
            "r_over_a": [float(BOUNDS_LOW[3]), float(BOUNDS_HIGH[3])],
        },
        "a_dimless": 1.0,
        "f_tilde_range": [F_TILDE_MIN, F_TILDE_MAX],
        "n_freqs": N_FREQS,
        "delta_f": float(f_tilde[1] - f_tilde[0]),
        "slab_material": SLAB_MATERIAL,
        "hole_material": HOLE_MATERIAL,
        "eps_resolution": EPS_RESOLUTION,
        "N_m": N_M_FIXED,
        "theta_inc_deg": 0.0,
        "phi_inc_deg": 0.0,
    })

    tmp_npz = npz_path.with_name(npz_path.stem + ".tmp.npz")
    np.savez_compressed(
        tmp_npz,
        f_tilde=f_tilde,
        theta_deg=coords[:, 0],
        d_over_a=coords[:, 1],
        t_over_a=coords[:, 2],
        r_over_a=coords[:, 3],
        N_m=n_m_arr,
        completed=done_mask,
        status=status_arr.astype(str),
        error_msg=err_arr.astype(str),
        runtime_s=runtime_arr,
        peak_ram_mb=ram_arr,
        max_res=max_res_arr,
        max_res_lcp=max_res_lcp_arr,
        max_cons=max_cons_arr,
        T_RCP=T_RCP,
        T_LCP=T_LCP,
        R_RCP=R_RCP,
        R_LCP=R_LCP,
        T_total=T_total,
        R_total=R_total,
        cd=cd,
        energy_residual=energy_res,
        solver_flags_json=np.array(solver_flags_json),
    )
    os.replace(tmp_npz, npz_path)

    # Write per-design summary CSV atomically
    tmp_csv = csv_path.with_name(csv_path.stem + ".tmp.csv")
    with open(tmp_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for i in range(n_total):
            if i not in completed:
                continue
            rec = completed[i]
            scored = score_spectrum_pairs(
                idx=i,
                theta_deg=float(coords[i, 0]),
                d_over_a=float(coords[i, 1]),
                t_over_a=float(coords[i, 2]),
                r_over_a=float(coords[i, 3]),
                f_tilde=f_tilde,
                R_total=rec["R_total"],
            )
            bp = scored["best_pair"]
            row = {
                "idx": i,
                "theta_deg": f"{coords[i, 0]:.6f}",
                "d_over_a": f"{coords[i, 1]:.6f}",
                "t_over_a": f"{coords[i, 2]:.6f}",
                "r_over_a": f"{coords[i, 3]:.6f}",
                "N_m": int(rec["N_m"]),
                "status": rec["status"],
                "max_res": f"{rec['max_res']:.6e}",
                "max_res_lcp": f"{rec['max_res_lcp']:.6e}",
                "max_cons": f"{rec['max_cons']:.6e}",
                "runtime_s": f"{rec['runtime_s']:.3f}",
                "peak_ram_mb": f"{rec['peak_ram_mb']:.2f}",
                "n_peaks": scored["n_peaks"],
                "n_qualifying_pairs": scored["n_qualifying_pairs"],
                "best_f1": _fmt(bp["f_1"], ".6f") if bp else "",
                "best_f2": _fmt(bp["f_2"], ".6f") if bp else "",
                "R_1": _fmt(bp["R_1"], ".4f") if bp else "",
                "Q_1": _fmt(bp["Q_1"], ".2f") if bp else "",
                "R_2": _fmt(bp["R_2"], ".4f") if bp else "",
                "Q_2": _fmt(bp["Q_2"], ".2f") if bp else "",
                "ratio": _fmt(bp["ratio"], ".5f") if bp else "",
                "ratio_err_pct": _fmt(bp["ratio_err_pct"], "+.3f") if bp else "",
                "lam_2_scaled": _fmt(bp["lam_2_scaled"], ".2f") if bp else "",
                "lam_2_err_nm": _fmt(bp["lam_2_err_nm"], "+.2f") if bp else "",
                "R_bg": _fmt(bp["R_bg"], ".4f") if bp else "",
                "a_prime_nm": _fmt(bp["a_prime_nm"], ".2f") if bp else "",
                "t_prime_nm": _fmt(bp["t_prime_nm"], ".2f") if bp else "",
                "r_prime_nm": _fmt(bp["r_prime_nm"], ".2f") if bp else "",
                "d_prime_nm": _fmt(bp["d_prime_nm"], ".2f") if bp else "",
                "score": _fmt(bp["score"], ".5f") if bp else "0.00000",
                "flags": bp["flags"] if bp else "NO_PAIR",
                "closest_any_ratio": _fmt(scored["closest_any_ratio"], ".5f"),
                "error_msg": rec.get("error_msg", ""),
            }
            writer.writerow(row)
    os.replace(tmp_csv, csv_path)


def load_existing_checkpoint(npz_path: Path, coords: np.ndarray) -> dict[int, dict]:
    """Resume completed designs from an existing NPZ checkpoint if coordinates match."""
    if not npz_path.exists():
        return {}
    d = np.load(npz_path, allow_pickle=False)
    existing_coords = np.column_stack([d["theta_deg"], d["d_over_a"], d["t_over_a"], d["r_over_a"]])
    if not np.allclose(existing_coords, coords, atol=1e-10, rtol=0.0):
        raise RuntimeError(
            f"Existing checkpoint {npz_path} has mismatched 4D LHS coordinates; refusing to overwrite."
        )
    if not np.allclose(d["f_tilde"], F_TILDE, atol=1e-12, rtol=0.0):
        raise RuntimeError(
            f"Existing checkpoint {npz_path} has mismatched f_tilde grid."
        )
    completed: dict[int, dict] = {}
    for i in np.where(d["completed"])[0]:
        ii = int(i)
        completed[ii] = {
            "idx": ii,
            "theta_deg": float(d["theta_deg"][ii]),
            "d_over_a": float(d["d_over_a"][ii]),
            "t_over_a": float(d["t_over_a"][ii]),
            "r_over_a": float(d["r_over_a"][ii]),
            "N_m": int(d["N_m"][ii]),
            "runtime_s": float(d["runtime_s"][ii]),
            "peak_ram_mb": float(d["peak_ram_mb"][ii]),
            "max_res": float(d["max_res"][ii]),
            "max_res_lcp": float(d["max_res_lcp"][ii]),
            "max_cons": float(d["max_cons"][ii]),
            "status": str(d["status"][ii]),
            "error_msg": str(d["error_msg"][ii]),
            "T_RCP": np.asarray(d["T_RCP"][ii], dtype=float),
            "T_LCP": np.asarray(d["T_LCP"][ii], dtype=float),
            "R_RCP": np.asarray(d["R_RCP"][ii], dtype=float),
            "R_LCP": np.asarray(d["R_LCP"][ii], dtype=float),
            "T_total": np.asarray(d["T_total"][ii], dtype=float),
            "R_total": np.asarray(d["R_total"][ii], dtype=float),
            "cd": np.asarray(d["cd"][ii], dtype=float),
            "energy_residual": np.asarray(d["energy_residual"][ii], dtype=float),
        }
    return completed


# ---------------------------------------------------------------------------
# Analysis & Diagnostic Plot
# ---------------------------------------------------------------------------
def analyze_and_plot(npz_path: Path, wall_time_s: float | None = None) -> dict:
    """Compute full Stage 2A diagnostics, save analysis JSON, and render Top-6 plot."""
    d = np.load(npz_path, allow_pickle=False)
    f_tilde = np.asarray(d["f_tilde"], dtype=float)
    n_total = len(d["theta_deg"])

    per_design: list[dict] = []
    all_qualifying_pairs: list[dict] = []
    best_per_design: list[dict] = []

    for i in range(n_total):
        if not bool(d["completed"][i]):
            continue
        res = score_spectrum_pairs(
            idx=i,
            theta_deg=float(d["theta_deg"][i]),
            d_over_a=float(d["d_over_a"][i]),
            t_over_a=float(d["t_over_a"][i]),
            r_over_a=float(d["r_over_a"][i]),
            f_tilde=f_tilde,
            R_total=np.asarray(d["R_total"][i], dtype=float),
        )
        res["status"] = str(d["status"][i])
        res["max_res"] = float(d["max_res"][i])
        res["runtime_s"] = float(d["runtime_s"][i])
        per_design.append(res)
        all_qualifying_pairs.extend(res["qualifying_pairs"])
        if res["best_pair"] is not None:
            best_per_design.append(res["best_pair"])

    best_per_design.sort(key=lambda x: x["score"], reverse=True)
    all_qualifying_pairs.sort(key=lambda x: x["score"], reverse=True)

    # Diagnostics counts
    n_completed = int(np.sum(d["completed"]))
    n_converged = int(np.sum(d["status"] == "CONVERGED"))
    n_designs_with_hit = len(best_per_design)
    n_designs_q30_rbg25 = sum(
        1
        for des in per_design
        if any(
            np.isfinite(p["q_min"]) and p["q_min"] >= 30.0 and p["R_bg"] < 0.25
            for p in des["qualifying_pairs"]
        )
    )
    n_pairs_q30_rbg25 = sum(
        1
        for p in all_qualifying_pairs
        if np.isfinite(p["q_min"]) and p["q_min"] >= 30.0 and p["R_bg"] < 0.25
    )
    n_designs_q30_rbg25_fabok = sum(
        1
        for des in per_design
        if any(
            np.isfinite(p["q_min"]) and p["q_min"] >= 30.0 and p["R_bg"] < 0.25 and p["fab_ok"]
            for p in des["qualifying_pairs"]
        )
    )

    runtimes = d["runtime_s"][d["completed"]]
    ram_vals = d["peak_ram_mb"][d["completed"]]
    max_res_all = float(np.nanmax(d["max_res"][d["completed"]])) if n_completed else float("nan")
    max_res_lcp_all = float(np.nanmax(d["max_res_lcp"][d["completed"]])) if n_completed else float("nan")
    max_cons_all = float(np.nanmax(d["max_cons"][d["completed"]])) if n_completed else float("nan")

    q_mins_best = [p["q_min"] for p in best_per_design if np.isfinite(p["q_min"])]
    rbgs_best = [p["R_bg"] for p in best_per_design]

    summary = {
        "n_total": n_total,
        "n_completed": n_completed,
        "n_converged": n_converged,
        "n_unconverged": int(np.sum(d["status"] == "UNCONVERGED")),
        "n_failed": int(np.sum(d["status"] == "FAILED")),
        "max_energy_residual_rcp": max_res_all,
        "max_energy_residual_lcp": max_res_lcp_all,
        "max_conservation_err": max_cons_all,
        "wall_time_s": wall_time_s,
        "per_design_runtime_s": {
            "min": float(np.min(runtimes)) if len(runtimes) else float("nan"),
            "mean": float(np.mean(runtimes)) if len(runtimes) else float("nan"),
            "median": float(np.median(runtimes)) if len(runtimes) else float("nan"),
            "max": float(np.max(runtimes)) if len(runtimes) else float("nan"),
            "sum": float(np.sum(runtimes)) if len(runtimes) else float("nan"),
        },
        "peak_ram_mb_max": float(np.nanmax(ram_vals)) if len(ram_vals) else float("nan"),
        "n_designs_with_3pct_pair": n_designs_with_hit,
        "n_total_qualifying_pairs": len(all_qualifying_pairs),
        "n_designs_qmin_ge_30_rbg_lt_025": n_designs_q30_rbg25,
        "n_pairs_qmin_ge_30_rbg_lt_025": n_pairs_q30_rbg25,
        "n_designs_qmin_ge_30_rbg_lt_025_fab_ok": n_designs_q30_rbg25_fabok,
        "best_pair_q_min_stats": {
            "min": float(np.min(q_mins_best)) if q_mins_best else float("nan"),
            "median": float(np.median(q_mins_best)) if q_mins_best else float("nan"),
            "max": float(np.max(q_mins_best)) if q_mins_best else float("nan"),
        },
        "best_pair_r_bg_stats": {
            "min": float(np.min(rbgs_best)) if rbgs_best else float("nan"),
            "median": float(np.median(rbgs_best)) if rbgs_best else float("nan"),
            "max": float(np.max(rbgs_best)) if rbgs_best else float("nan"),
        },
        "top10_unique_designs": best_per_design[:10],
        "top20_unique_designs": best_per_design[:20],
        "all_best_per_design": best_per_design,
    }

    with open(ANALYSIS_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # Diagnostic Plot: Top 6 unique candidates rescaled to [500, 660] nm
    top6 = best_per_design[:6]
    fig, axes = plt.subplots(2, 3, figsize=(16.5, 8.6), sharex=True, sharey=True)
    for ax_i, ax in enumerate(axes.flat):
        if ax_i >= len(top6):
            ax.axis("off")
            continue
        item = top6[ax_i]
        idx = item["idx"]
        a_p = item["a_prime_nm"]
        R_tot = np.asarray(d["R_total"][idx], dtype=float)
        lam_sc = a_p / f_tilde
        order = np.argsort(lam_sc)
        lam_sorted = lam_sc[order]
        R_sorted = R_tot[order]

        # Highlight filter window & exclusion bands
        ax.axvspan(512.0, 648.0, color="#f3f4f6", alpha=0.65, zorder=0)
        ax.axvspan(532.0 - 15.0, 532.0 + 15.0, color="#dcfce7", alpha=0.55, zorder=1)
        ax.axvspan(633.0 - 15.0, 633.0 + 15.0, color="#fee2e2", alpha=0.55, zorder=1)

        ax.plot(lam_sorted, R_sorted, color="#111827", lw=1.5, zorder=3, label="$R_{total}(\\lambda')$")
        ax.axvline(532.0, color="#15803d", ls="--", lw=1.1, alpha=0.85, zorder=2)
        ax.axvline(633.0, color="#b91c1c", ls="--", lw=1.1, alpha=0.85, zorder=2)

        ax.plot(
            item["lam_1_scaled"], item["R_1"], "o", color="#16a34a", ms=7, zorder=4,
            label=f"532.0 nm: R={item['R_1']:.2f}, Q={item['Q_1']:.0f}",
        )
        ax.plot(
            item["lam_2_scaled"], item["R_2"], "o", color="#dc2626", ms=7, zorder=4,
            label=f"{item['lam_2_scaled']:.1f} nm ({item['lam_2_err_nm']:+.1f}): R={item['R_2']:.2f}, Q={item['Q_2']:.0f}",
        )

        flag_tag = "" if item["flags"] == "OK" else f" [{item['flags']}]"
        ax.set_title(
            f"#{ax_i + 1} idx={idx} | Score={item['score']:.3f} | $R_{{bg}}$={item['R_bg']:.3f}{flag_tag}\n"
            f"$\\theta$={item['theta_deg']:.1f}°, d/a={item['d_over_a']:.3f}, t/a={item['t_over_a']:.3f}, r/a={item['r_over_a']:.3f}\n"
            f"a'={a_p:.1f}, t'={item['t_prime_nm']:.1f}, r'={item['r_prime_nm']:.1f}, d'={item['d_prime_nm']:.1f} nm",
            fontsize=8.8,
        )
        ax.set_xlim(500.0, 660.0)
        ax.set_ylim(0.0, 1.06)
        ax.grid(alpha=0.28)
        ax.legend(fontsize=7.6, loc="upper center", framealpha=0.88)

    for ax in axes[1, :]:
        ax.set_xlabel("Rescaled Wavelength $\\lambda' = a' / \\tilde{f}$ (nm)", fontsize=10)
    for ax in axes[:, 0]:
        ax.set_ylabel("Unpolarized Reflection $R_{total}$", fontsize=10)

    fig.suptitle(
        "Stage 2A (4D LHS, N = 60, N_m = 2): Top-6 Scale-Invariant Dual-Band Reflection/Notch Candidates",
        fontsize=12.5,
        y=1.01,
    )
    plt.tight_layout()
    fig.savefig(TOP6_PLOT_PATH, dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Console summary
    print("\n=== Stage 2A Analysis Summary ===", flush=True)
    print(
        f"Converged: {n_converged}/{n_total} | max_res(RCP)={max_res_all:.3e} | "
        f"max_res(LCP)={max_res_lcp_all:.3e} | max|R+T-1|={max_cons_all:.3e}",
        flush=True,
    )
    print(
        f"Designs hitting +-3% of 1.18985: {n_designs_with_hit}/{n_completed} "
        f"({len(all_qualifying_pairs)} total qualifying pairs)",
        flush=True,
    )
    print(
        f"Designs with min(Q_1,Q_2)>=30 & R_bg<0.25: {n_designs_q30_rbg25} "
        f"(fab-clean: {n_designs_q30_rbg25_fabok})",
        flush=True,
    )
    print("\nTop-10 Unique Designs Leaderboard:", flush=True)
    for rank, p in enumerate(best_per_design[:10], 1):
        print(
            f"#{rank:02d} idx={p['idx']:02d} | th={p['theta_deg']:5.2f} d/a={p['d_over_a']:.3f} "
            f"t/a={p['t_over_a']:.3f} r/a={p['r_over_a']:.3f} | "
            f"R1={p['R_1']:.3f} Q1={p['Q_1']:6.1f} | R2={p['R_2']:.3f} Q2={p['Q_2']:6.1f} | "
            f"ratio={p['ratio']:.4f} lam2'={p['lam_2_scaled']:.1f}({p['lam_2_err_nm']:+.1f}) | "
            f"Rbg={p['R_bg']:.3f} | a'={p['a_prime_nm']:.1f} t'={p['t_prime_nm']:.1f} "
            f"r'={p['r_prime_nm']:.1f} d'={p['d_prime_nm']:.1f} | Score={p['score']:.4f} | {p['flags']}",
            flush=True,
        )
    print(f"\nSaved analysis JSON -> {ANALYSIS_JSON_PATH}", flush=True)
    print(f"Saved Top-6 plot    -> {TOP6_PLOT_PATH}", flush=True)
    return summary


# ---------------------------------------------------------------------------
# Main Driver
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 2A 4D Scale-Invariant RCWA4D Scouting Sweep")
    parser.add_argument("--workers", type=int, default=6, help="Number of parallel worker processes (default: 6)")
    parser.add_argument("--checkpoint-every", type=int, default=4, help="Checkpoint cadence (<= 4 runs)")
    parser.add_argument("--dry-run", action="store_true", help="Validate sampler, bounds, grid, and scoring without running RCWA4D")
    parser.add_argument("--analyze-only", action="store_true", help="Re-run analysis and plotting from existing NPZ")
    args = parser.parse_args()

    if args.checkpoint_every > 4 or args.checkpoint_every < 1:
        raise ValueError("--checkpoint-every must be in [1, 4]")

    coords = generate_lhs_samples(n=N_SAMPLES, seed=LHS_SEED)
    assert coords.shape == (N_SAMPLES, 4)
    assert np.all(coords >= BOUNDS_LOW - 1e-12) and np.all(coords <= BOUNDS_HIGH + 1e-12)
    assert len(F_TILDE) == N_FREQS and np.isclose(F_TILDE[0], 0.60) and np.isclose(F_TILDE[-1], 0.90)

    if args.dry_run:
        print("=== Stage 2A Dry-Run Validation ===")
        print(f"LHS shape: {coords.shape} | seed={LHS_SEED} | N_m={N_M_FIXED} | workers={args.workers}")
        names = ["theta_deg", "d_over_a", "t_over_a", "r_over_a"]
        for c_i, name in enumerate(names):
            print(
                f"  {name:<10}: min={coords[:, c_i].min():.4f}, max={coords[:, c_i].max():.4f} "
                f"(bounds [{BOUNDS_LOW[c_i]}, {BOUNDS_HIGH[c_i]}])"
            )
        print(f"f_tilde: {len(F_TILDE)} pts in [{F_TILDE[0]:.4f}, {F_TILDE[-1]:.4f}], delta_f={F_TILDE[1]-F_TILDE[0]:.6f}")
        # Synthetic dual-Lorentzian scoring sanity test
        f1_syn, f2_syn = 0.80, 0.80 / TARGET_RATIO
        R_syn = 0.05 + 0.92 / (1.0 + ((F_TILDE - f1_syn) / 0.004) ** 2) + 0.90 / (1.0 + ((F_TILDE - f2_syn) / 0.0035) ** 2)
        R_syn = np.clip(R_syn, 0.0, 1.0)
        syn = score_spectrum_pairs(0, 25.0, 0.25, 0.24, 0.28, F_TILDE, R_syn)
        bp = syn["best_pair"]
        assert bp is not None and abs(bp["lam_2_err_nm"]) < 2.0 and bp["score"] > 0.65, f"Synthetic check failed: {bp}"
        print(
            f"Synthetic dual-Lorentzian sanity check PASS: "
            f"R1={bp['R_1']:.3f} Q1={bp['Q_1']:.1f} R2={bp['R_2']:.3f} Q2={bp['Q_2']:.1f} "
            f"lam2'={bp['lam_2_scaled']:.2f} Rbg={bp['R_bg']:.3f} a'={bp['a_prime_nm']:.1f} Score={bp['score']:.4f}"
        )
        return

    if args.analyze_only:
        if not NPZ_PATH.exists():
            raise FileNotFoundError(f"Missing {NPZ_PATH}")
        completed = load_existing_checkpoint(NPZ_PATH, coords)
        save_checkpoint(NPZ_PATH, CSV_PATH, coords, F_TILDE, completed)
        analyze_and_plot(NPZ_PATH, wall_time_s=None)
        return

    completed = load_existing_checkpoint(NPZ_PATH, coords)
    pending_indices = [i for i in range(N_SAMPLES) if i not in completed]

    print(
        f"=== Stage 2A 4D RCWA4D Sweep | N={N_SAMPLES} | N_m={N_M_FIXED} | "
        f"f_tilde=[{F_TILDE_MIN:.2f},{F_TILDE_MAX:.2f}] ({N_FREQS} pts) | "
        f"workers={args.workers} | remaining={len(pending_indices)}/{N_SAMPLES} ===",
        flush=True,
    )

    t0_all = time.perf_counter()
    since_ckpt = 0

    if pending_indices:
        jobs = [
            {
                "idx": i,
                "theta_deg": float(coords[i, 0]),
                "d_over_a": float(coords[i, 1]),
                "t_over_a": float(coords[i, 2]),
                "r_over_a": float(coords[i, 3]),
                "f_tilde": F_TILDE,
            }
            for i in pending_indices
        ]
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futs = {pool.submit(_worker_stage2a, j): j["idx"] for j in jobs}
            for fut in as_completed(futs):
                rec = fut.result()
                completed[rec["idx"]] = rec
                since_ckpt += 1
                n_done = len(completed)
                elapsed = time.perf_counter() - t0_all
                scored_now = score_spectrum_pairs(
                    rec["idx"],
                    rec["theta_deg"],
                    rec["d_over_a"],
                    rec["t_over_a"],
                    rec["r_over_a"],
                    F_TILDE,
                    rec["R_total"],
                )
                bp = scored_now["best_pair"]
                hit_str = (
                    f"HIT Score={bp['score']:.3f} Q=({bp['Q_1']:.0f},{bp['Q_2']:.0f}) Rbg={bp['R_bg']:.2f}"
                    if bp
                    else f"no-hit (pks={scored_now['n_peaks']})"
                )
                print(
                    f"  [{n_done:02d}/{N_SAMPLES}] idx={rec['idx']:02d} th={rec['theta_deg']:5.2f} "
                    f"d/a={rec['d_over_a']:.3f} t/a={rec['t_over_a']:.3f} r/a={rec['r_over_a']:.3f} "
                    f"| t={rec['runtime_s']:5.1f}s | res={rec['max_res']:.2e} | {rec['status']} "
                    f"| {hit_str} | wall={elapsed / 60.0:.1f}m",
                    flush=True,
                )
                if since_ckpt >= args.checkpoint_every or n_done == N_SAMPLES:
                    save_checkpoint(NPZ_PATH, CSV_PATH, coords, F_TILDE, completed)
                    since_ckpt = 0
                    print(f"    -> Checkpointed {n_done}/{N_SAMPLES} to {NPZ_PATH.name} & {CSV_PATH.name}", flush=True)
    else:
        save_checkpoint(NPZ_PATH, CSV_PATH, coords, F_TILDE, completed)

    wall_s = float(time.perf_counter() - t0_all)
    print(f"\nStage 2A simulation finished in {wall_s / 60.0:.2f} min ({wall_s:.1f} s).", flush=True)
    analyze_and_plot(NPZ_PATH, wall_time_s=wall_s)


if __name__ == "__main__":
    main()

