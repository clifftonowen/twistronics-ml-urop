"""Stage 2B: Pure 2D Twistronics Bayesian Refinement over (theta, d) at N_m = 2,
followed by sequential N_m = 3 high-fidelity verification on the top 2-3 winners.

Frozen unit-cell tracks from Stage 2A:
  - Track A (idx=20 — Ultra-High-Q / Ultra-Low-Bg):
      a = 428.8 nm, t = 135.9 nm, r = 90.5 nm
      2D box: theta in [12.0, 45.0] deg, d in [40.0, 200.0] nm
      Seed #0: theta = 38.507546 deg, d = 159.859 nm
  - Track B (idx=24 — On-Target Thick-Slab):
      a = 448.0 nm, t = 124.5 nm, r = 84.3 nm
      2D box: theta in [10.0, 35.0] deg, d in [60.0, 220.0] nm
      Seed #0: theta = 15.739258 deg, d = 161.560 nm

Reuses `simulate_design_exact` from `stage1_scouting.py` with 6 parallel workers
for N_m = 2 BO batches, and 1 isolated worker for N_m = 3 verification.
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
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

# Prevent nested BLAS oversubscription inside worker processes
for _var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ.setdefault(_var, "1")

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_stage2b")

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
from scipy.optimize import minimize
from scipy.signal import find_peaks
from scipy.stats import norm, qmc
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel

from data_generation.parameter_sampler import DesignParams
from stage1_metrics import ENERGY_RESIDUAL_LIMIT
from stage1_scouting import (
    EPS_RESOLUTION,
    HOLE_MATERIAL,
    SLAB_MATERIAL,
    simulate_design_exact,
)

# ---------------------------------------------------------------------------
# Stage 2B Configuration
# ---------------------------------------------------------------------------
N_M_BO: int = 2
N_M_VERIFY: int = 3
N_INIT_PER_TRACK: int = 12   # 1 Stage 2A seed + 11 optimized 2D LHS
N_BO_ITERS: int = 4          # 4 batches of 6 = 24 BO points
BATCH_SIZE: int = 6
N_TOTAL_PER_TRACK: int = N_INIT_PER_TRACK + N_BO_ITERS * BATCH_SIZE  # 36

TARGET_LAM_532: float = 532.0
TARGET_LAM_633: float = 633.0
TARGET_RATIO: float = TARGET_LAM_633 / TARGET_LAM_532  # 1.1898496240601504
PROX_SIGMA_NM: float = 5.0
WIN_532: tuple[float, float] = (517.0, 547.0)
WIN_633: tuple[float, float] = (618.0, 648.0)
BG_EXCLUSION_NM: float = 10.0
BG_BETA: float = 0.7
Q_CAP: float = 200.0
MICRO_RATIO_TOL: float = 0.005  # +-0.5%

NM3_MAX_RAM_MB: float = 12.0 * 1024.0
NM3_PROBE_TIMEOUT_S: float = 120.0
NM3_FULL_TIMEOUT_S: float = 1800.0

TRACKS: dict[str, dict] = {
    "A": {
        "track": "A",
        "label": "Track A (idx=20: Ultra-High-Q / Ultra-Low-Bg)",
        "short_label": "Track A (idx=20)",
        "stage2a_idx": 20,
        "a_nm": 428.8,
        "t_nm": 135.9,
        "r_nm": 90.5,
        "theta_bounds": (12.0, 45.0),
        "d_bounds": (40.0, 200.0),
        "seed_theta_deg": 38.507546,
        "seed_d_nm": 159.859,
        "lhs_seed": 101,
    },
    "B": {
        "track": "B",
        "label": "Track B (idx=24: On-Target Thick-Slab)",
        "short_label": "Track B (idx=24)",
        "stage2a_idx": 24,
        "a_nm": 448.0,
        "t_nm": 124.5,
        "r_nm": 84.3,
        "theta_bounds": (10.0, 35.0),
        "d_bounds": (60.0, 220.0),
        "seed_theta_deg": 15.739258,
        "seed_d_nm": 161.560,
        "lhs_seed": 202,
    },
}

NPZ_PATH: Path = RESULTS_DIR / "stage2b_bo_results.npz"
CSV_PATH: Path = RESULTS_DIR / "stage2b_summary.csv"
NM3_NPZ_PATH: Path = RESULTS_DIR / "stage2b_nm3_verification.npz"
ANALYSIS_JSON_PATH: Path = RESULTS_DIR / "stage2b_analysis.json"
PLOT_LANDSCAPE_PATH: Path = RESULTS_DIR / "stage2b_convergence_and_landscape.png"
PLOT_WINNERS_PATH: Path = RESULTS_DIR / "stage2b_final_winners.png"

CSV_COLUMNS = [
    "global_idx",
    "track",
    "track_eval_idx",
    "batch_idx",
    "source",
    "a_nm",
    "t_nm",
    "r_nm",
    "theta_deg",
    "d_nm",
    "N_m",
    "status",
    "max_res",
    "max_res_lcp",
    "max_cons",
    "runtime_s",
    "peak_ram_mb",
    "lam_532",
    "err_532_nm",
    "R_532",
    "Q_532",
    "p_532",
    "lam_633",
    "err_633_nm",
    "R_633",
    "Q_633",
    "p_633",
    "R_bg",
    "R_bg_unweighted",
    "R_max_bg",
    "lam_max_bg",
    "G_dual",
    "Q_min",
    "Score_2B",
    "gp_pred_mean",
    "gp_pred_std",
    "acq_val",
    "micro_hit",
    "micro_lam1",
    "micro_lam2",
    "micro_ratio",
    "micro_R1",
    "micro_R2",
    "micro_Q1",
    "micro_Q2",
    "micro_shift_pct",
    "micro_a_pp_nm",
    "micro_t_pp_nm",
    "micro_r_pp_nm",
    "micro_d_pp_nm",
    "error_msg",
]


def _peak_rss_mb() -> float:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return float(rss) / (1024.0 * 1024.0) if sys.platform == "darwin" else float(rss) / 1024.0


# ---------------------------------------------------------------------------
# Clustered Wavelength Grid ([500.0, 660.0] nm)
# ---------------------------------------------------------------------------
def build_clustered_wavelength_grid() -> np.ndarray:
    """Build non-uniform clustered grid on [500.0, 660.0] nm:
    - Fine 0.20 nm steps in [524.0, 540.0] nm (81 pts) and [625.0, 641.0] nm (81 pts)
    - Coarse 1.25 nm steps across [500.0, 524.0), (540.0, 625.0), and (641.0, 660.0]
    Deduplicated, sorted, and asserted to satisfy delta_lambda <= 0.20 nm in both fine windows.
    """
    fine_532 = np.round(np.linspace(524.0, 540.0, 81), 6)
    fine_633 = np.round(np.linspace(625.0, 641.0, 81), 6)
    coarse_low = np.round(np.arange(500.0, 524.0 - 1e-6, 1.25), 6)
    coarse_mid = np.round(np.arange(541.25, 625.0 - 1e-6, 1.25), 6)
    coarse_hi_inner = np.arange(642.25, 660.0 - 1e-6, 1.25)
    # Keep endpoint 660.0 without creating a redundant sliver if 659.75 is already present
    if len(coarse_hi_inner) > 0 and (660.0 - coarse_hi_inner[-1]) < 0.5:
        coarse_hi_inner = coarse_hi_inner[:-1]
    coarse_high = np.round(np.concatenate([coarse_hi_inner, [660.0]]), 6)

    wvs = np.unique(np.concatenate([coarse_low, fine_532, coarse_mid, fine_633, coarse_high]))

    # Verification assertions
    assert wvs[0] == 500.0 and wvs[-1] == 660.0, f"Grid endpoints invalid: {wvs[0]}, {wvs[-1]}"
    w532 = wvs[(wvs >= 524.0) & (wvs <= 540.0)]
    w633 = wvs[(wvs >= 625.0) & (wvs <= 641.0)]
    assert len(w532) == 81, f"Expected 81 pts in [524, 540], got {len(w532)}"
    assert len(w633) == 81, f"Expected 81 pts in [625, 641], got {len(w633)}"
    d532 = float(np.max(np.diff(w532)))
    d633 = float(np.max(np.diff(w633)))
    assert d532 <= 0.20 + 1e-9, f"delta_lambda in [524, 540] exceeds 0.20 nm: {d532}"
    assert d633 <= 0.20 + 1e-9, f"delta_lambda in [625, 641] exceeds 0.20 nm: {d633}"
    return wvs


def wavelength_bin_weights(wvs: np.ndarray) -> np.ndarray:
    """Trapezoidal integration bin weights for non-uniform sorted wavelength grids."""
    if len(wvs) <= 1:
        return np.ones_like(wvs, dtype=float)
    dw = np.empty_like(wvs, dtype=float)
    dw[0] = 0.5 * (wvs[1] - wvs[0])
    dw[-1] = 0.5 * (wvs[-1] - wvs[-2])
    dw[1:-1] = 0.5 * (wvs[2:] - wvs[:-2])
    return dw


# ---------------------------------------------------------------------------
# Stage 2B Metrics & Bonus Micro-Rescale Diagnostic
# ---------------------------------------------------------------------------
def compute_fwhm_q_lambda(wvs: np.ndarray, y: np.ndarray, pidx: int) -> tuple[float, float]:
    """Compute Q = lambda_peak / FWHM_nm via linear interpolation at half-maximum."""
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
    lam_l = float(wvs[l]) if denom_l == 0.0 else float(wvs[l] + (half - y[l]) / denom_l * (wvs[l + 1] - wvs[l]))

    r = pidx
    n = len(wvs)
    while r < n - 1 and y[r] > half:
        r += 1
    if y[r] > half:
        return float("nan"), float("nan")
    denom_r = float(y[r] - y[r - 1])
    lam_r = float(wvs[r]) if denom_r == 0.0 else float(wvs[r - 1] + (half - y[r - 1]) / denom_r * (wvs[r] - wvs[r - 1]))

    fwhm = float(lam_r - lam_l)
    if fwhm <= 0.0:
        return float("nan"), float("nan")
    return float(wvs[pidx] / fwhm), fwhm


def _find_strongest_peak_in_window(
    wvs: np.ndarray,
    r_tot: np.ndarray,
    win: tuple[float, float],
) -> tuple[int, float, float, float]:
    """Return (pidx, lam_pk, R_pk, Q_pk) for the strongest reflection peak in `win`."""
    in_win = (wvs >= win[0]) & (wvs <= win[1])
    win_indices = np.where(in_win)[0]
    if len(win_indices) == 0:
        return -1, float("nan"), float("nan"), float("nan")

    # Prefer genuine local maxima on the full spectrum (avoiding monotonic window-edge shoulders)
    pks_prom, _ = find_peaks(r_tot, prominence=0.02)
    cand = [int(p) for p in pks_prom if win[0] <= wvs[p] <= win[1]]
    if not cand:
        pks_any, _ = find_peaks(r_tot)
        cand = [int(p) for p in pks_any if win[0] <= wvs[p] <= win[1]]

    if cand:
        pidx = int(max(cand, key=lambda i: float(r_tot[i])))
    else:
        pidx = int(win_indices[int(np.argmax(r_tot[win_indices]))])

    lam_pk = float(wvs[pidx])
    r_pk = float(r_tot[pidx])
    q_pk, _ = compute_fwhm_q_lambda(wvs, r_tot, pidx)
    return pidx, lam_pk, r_pk, q_pk


def find_micro_rescale_hit(
    wvs: np.ndarray,
    r_tot: np.ndarray,
    a_nm: float,
    t_nm: float,
    r_nm: float,
    d_nm: float,
) -> dict:
    """Zero-cost diagnostic: detect any strong peak pair with ratio 1.18985 +- 0.5%
    and report the small micro-rescale a'' that snaps it dead-on 532.0 / 633.0 nm.
    """
    empty = {
        "micro_hit": False,
        "micro_lam1": float("nan"),
        "micro_lam2": float("nan"),
        "micro_ratio": float("nan"),
        "micro_R1": float("nan"),
        "micro_R2": float("nan"),
        "micro_Q1": float("nan"),
        "micro_Q2": float("nan"),
        "micro_shift_pct": float("nan"),
        "micro_a_pp_nm": float("nan"),
        "micro_t_pp_nm": float("nan"),
        "micro_r_pp_nm": float("nan"),
        "micro_d_pp_nm": float("nan"),
    }
    if not np.all(np.isfinite(r_tot)):
        return empty

    pks, _ = find_peaks(r_tot, height=0.40, prominence=0.15)
    if len(pks) < 2:
        return empty

    hits: list[dict] = []
    for i in range(len(pks)):
        for j in range(i + 1, len(pks)):
            p1, p2 = int(pks[i]), int(pks[j])
            lam1, lam2 = float(wvs[p1]), float(wvs[p2])
            ratio = lam2 / lam1
            rel_err = abs(ratio - TARGET_RATIO) / TARGET_RATIO
            if rel_err > MICRO_RATIO_TOL:
                continue
            scale = TARGET_LAM_532 / lam1
            shift_pct = (scale - 1.0) * 100.0
            if abs(shift_pct) > 6.0:
                continue
            q1, _ = compute_fwhm_q_lambda(wvs, r_tot, p1)
            q2, _ = compute_fwhm_q_lambda(wvs, r_tot, p2)
            r1, r2 = float(r_tot[p1]), float(r_tot[p2])
            q_min = min(q1, q2) if (np.isfinite(q1) and np.isfinite(q2)) else 0.0
            rank_metric = 0.5 * (r1 + r2) * np.clip(np.log10(max(q_min, 1.0)) / np.log10(200.0), 0.1, 1.0)
            hits.append({
                "rank_metric": rank_metric,
                "micro_hit": True,
                "micro_lam1": lam1,
                "micro_lam2": lam2,
                "micro_ratio": ratio,
                "micro_R1": r1,
                "micro_R2": r2,
                "micro_Q1": q1,
                "micro_Q2": q2,
                "micro_shift_pct": shift_pct,
                "micro_a_pp_nm": a_nm * scale,
                "micro_t_pp_nm": t_nm * scale,
                "micro_r_pp_nm": r_nm * scale,
                "micro_d_pp_nm": d_nm * scale,
            })

    if not hits:
        return empty
    hits.sort(key=lambda h: h["rank_metric"], reverse=True)
    best = hits[0]
    best.pop("rank_metric", None)
    return best


def compute_stage2b_metrics(
    wvs: np.ndarray,
    r_tot: np.ndarray,
    a_nm: float,
    t_nm: float,
    r_nm: float,
    d_nm: float,
) -> dict:
    """Compute direct 532/633 nm reflection/notch metrics, Score_2B, and micro-rescale diagnostic."""
    if len(wvs) < 3 or not np.all(np.isfinite(r_tot)):
        out = {
            "lam_532": float("nan"),
            "err_532_nm": float("nan"),
            "R_532": float("nan"),
            "Q_532": float("nan"),
            "p_532": float("nan"),
            "lam_633": float("nan"),
            "err_633_nm": float("nan"),
            "R_633": float("nan"),
            "Q_633": float("nan"),
            "p_633": float("nan"),
            "R_bg": float("nan"),
            "R_bg_unweighted": float("nan"),
            "R_max_bg": float("nan"),
            "lam_max_bg": float("nan"),
            "G_dual": float("nan"),
            "Q_min": float("nan"),
            "Score_2B": float("nan"),
        }
        out.update(find_micro_rescale_hit(wvs, r_tot, a_nm, t_nm, r_nm, d_nm))
        return out

    _, lam_532, r_532, q_532 = _find_strongest_peak_in_window(wvs, r_tot, WIN_532)
    _, lam_633, r_633, q_633 = _find_strongest_peak_in_window(wvs, r_tot, WIN_633)

    # Out-of-band background excluding +-10 nm around lam_532 and lam_633
    bg_mask = (np.abs(wvs - lam_532) > BG_EXCLUSION_NM) & (np.abs(wvs - lam_633) > BG_EXCLUSION_NM)
    dw = wavelength_bin_weights(wvs)
    if np.any(bg_mask):
        r_bg = float(np.sum(r_tot[bg_mask] * dw[bg_mask]) / np.sum(dw[bg_mask]))
        r_bg_unw = float(np.mean(r_tot[bg_mask]))
        bg_indices = np.where(bg_mask)[0]
        max_bg_i = int(bg_indices[int(np.argmax(r_tot[bg_indices]))])
        r_max_bg = float(r_tot[max_bg_i])
        lam_max_bg = float(wvs[max_bg_i])
    else:
        r_bg = float(np.sum(r_tot * dw) / np.sum(dw))
        r_bg_unw = float(np.mean(r_tot))
        max_bg_i = int(np.argmax(r_tot))
        r_max_bg = float(r_tot[max_bg_i])
        lam_max_bg = float(wvs[max_bg_i])

    p_532 = float(np.exp(-(((lam_532 - TARGET_LAM_532) / PROX_SIGMA_NM) ** 2)))
    p_633 = float(np.exp(-(((lam_633 - TARGET_LAM_633) / PROX_SIGMA_NM) ** 2)))
    g_dual = float(min(r_532, r_633) / (max(r_532, r_633) + 1e-6))

    q_valid = bool(np.isfinite(q_532) and np.isfinite(q_633) and q_532 > 0.0 and q_633 > 0.0)
    q_min = float(min(q_532, q_633)) if q_valid else 1.0
    q_term = float(np.clip(np.log10(max(q_min, 1.0)) / np.log10(Q_CAP), 0.0, 1.0))

    contrast = float(max(0.0, 0.5 * (r_532 * p_532 + r_633 * p_633) - BG_BETA * r_bg))
    score_2b = float(contrast * (0.5 + 0.5 * g_dual) * q_term)

    out = {
        "lam_532": lam_532,
        "err_532_nm": float(lam_532 - TARGET_LAM_532),
        "R_532": r_532,
        "Q_532": q_532,
        "p_532": p_532,
        "lam_633": lam_633,
        "err_633_nm": float(lam_633 - TARGET_LAM_633),
        "R_633": r_633,
        "Q_633": q_633,
        "p_633": p_633,
        "R_bg": r_bg,
        "R_bg_unweighted": r_bg_unw,
        "R_max_bg": r_max_bg,
        "lam_max_bg": lam_max_bg,
        "G_dual": g_dual,
        "Q_min": q_min if q_valid else float("nan"),
        "Score_2B": score_2b,
    }
    out.update(find_micro_rescale_hit(wvs, r_tot, a_nm, t_nm, r_nm, d_nm))
    return out


# ---------------------------------------------------------------------------
# Initial 2D LHS Design Generation
# ---------------------------------------------------------------------------
def generate_initial_track_points(track_cfg: dict) -> np.ndarray:
    """Return (12, 2) array of [theta_deg, d_nm]: point #0 is Stage 2A seed,
    points #1..#11 are optimized 2D LHS well-separated from seed #0.
    """
    th_lo, th_hi = track_cfg["theta_bounds"]
    d_lo, d_hi = track_cfg["d_bounds"]
    seed_pt = np.array([track_cfg["seed_theta_deg"], track_cfg["seed_d_nm"]], dtype=float)
    assert th_lo <= seed_pt[0] <= th_hi, f"Seed theta {seed_pt[0]} outside {track_cfg['theta_bounds']}"
    assert d_lo <= seed_pt[1] <= d_hi, f"Seed d {seed_pt[1]} outside {track_cfg['d_bounds']}"

    low = np.array([th_lo, d_lo], dtype=float)
    high = np.array([th_hi, d_hi], dtype=float)
    seed_norm = (seed_pt - low) / (high - low)

    # Try up to 10 seeds to ensure no LHS point falls too close to seed #0
    best_lhs = None
    best_min_d = -1.0
    for offset in range(10):
        sampler = qmc.LatinHypercube(d=2, optimization="random-cd", seed=int(track_cfg["lhs_seed"]) + offset)
        unit = sampler.random(n=N_INIT_PER_TRACK - 1)
        dists = np.linalg.norm(unit - seed_norm[None, :], axis=1)
        min_d = float(np.min(dists))
        if min_d > best_min_d:
            best_min_d = min_d
            best_lhs = qmc.scale(unit, low, high)
        if min_d >= 0.08:
            break

    coords = np.vstack([seed_pt[None, :], best_lhs])
    assert coords.shape == (N_INIT_PER_TRACK, 2)
    return coords


# ---------------------------------------------------------------------------
# GP Surrogate + Kriging Believer q-EI Batch Proposer
# ---------------------------------------------------------------------------
def _normalize_xy(X: np.ndarray, track_cfg: dict) -> np.ndarray:
    low = np.array([track_cfg["theta_bounds"][0], track_cfg["d_bounds"][0]], dtype=float)
    high = np.array([track_cfg["theta_bounds"][1], track_cfg["d_bounds"][1]], dtype=float)
    return (np.asarray(X, dtype=float) - low) / (high - low)


def _denormalize_xy(U: np.ndarray, track_cfg: dict) -> np.ndarray:
    low = np.array([track_cfg["theta_bounds"][0], track_cfg["d_bounds"][0]], dtype=float)
    high = np.array([track_cfg["theta_bounds"][1], track_cfg["d_bounds"][1]], dtype=float)
    return low + np.asarray(U, dtype=float) * (high - low)


def fit_track_gp(
    X_phys: np.ndarray,
    y: np.ndarray,
    track_cfg: dict,
    random_state: int = 42,
) -> GaussianProcessRegressor:
    """Fit scikit-learn GaussianProcessRegressor with Matérn 5/2 ARD + WhiteKernel."""
    U = _normalize_xy(X_phys, track_cfg)
    kernel = (
        ConstantKernel(1.0, (1e-3, 1e3))
        * Matern(length_scale=[0.25, 0.25], length_scale_bounds=(0.04, 2.5), nu=2.5)
        + WhiteKernel(noise_level=1e-4, noise_level_bounds=(1e-6, 1e-1))
    )
    gp = GaussianProcessRegressor(
        kernel=kernel,
        normalize_y=True,
        n_restarts_optimizer=10,
        random_state=random_state,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        gp.fit(U, y)
    return gp


def _expected_improvement(mu: np.ndarray, sigma: np.ndarray, y_best: float, xi: float) -> np.ndarray:
    ei = np.zeros_like(mu, dtype=float)
    valid = sigma > 1e-12
    if np.any(valid):
        imp = mu[valid] - y_best - xi
        z = imp / sigma[valid]
        ei[valid] = np.maximum(0.0, imp * norm.cdf(z) + sigma[valid] * norm.pdf(z))
    return ei


def propose_bo_batch(
    X_obs: np.ndarray,
    y_obs: np.ndarray,
    track_cfg: dict,
    batch_size: int = BATCH_SIZE,
    iter_idx: int = 1,
) -> tuple[np.ndarray, list[dict], str]:
    """Propose `batch_size` points in physical (theta_deg, d_nm) space using
    Matérn 5/2 ARD GP + Kriging Believer Expected Improvement (q-EI / KB).
    """
    gp_base = fit_track_gp(X_obs, y_obs, track_cfg, random_state=42 + 17 * iter_idx)
    kernel_str = str(gp_base.kernel_)

    U_obs = _normalize_xy(X_obs, track_cfg)
    y_best = float(np.max(y_obs))
    y_std = float(np.std(y_obs))
    # Scale-invariant exploration jitter xi tapering across BO iterations 1..4
    xi_frac = 0.015 if iter_idx <= 2 else 0.003
    xi = xi_frac * max(y_std, 1e-4)

    # Dense 2D candidate grid in [0, 1]^2
    g = np.linspace(0.0, 1.0, 121)
    gx, gy = np.meshgrid(g, g, indexing="ij")
    U_grid = np.column_stack([gx.ravel(), gy.ravel()])

    U_fantasy = U_obs.copy()
    y_fantasy = y_obs.copy()
    gp_curr = gp_base

    selected_U: list[np.ndarray] = []
    meta_list: list[dict] = []
    min_sep = 0.025

    for k in range(batch_size):
        mu, sigma = gp_curr.predict(U_grid, return_std=True)
        # Distance mask against all observed + already chosen batch points
        dists = np.min(
            np.linalg.norm(U_grid[:, None, :] - U_fantasy[None, :, :], axis=2),
            axis=1,
        )
        feasible = dists >= min_sep

        if y_std < 1e-9:
            acq = sigma.copy()
            acq_name = "MAX_STD"
        else:
            acq = _expected_improvement(mu, sigma, y_best=y_best, xi=xi)
            acq_name = "KB_EI"
            if float(np.max(acq[feasible])) <= 1e-12:
                kappa = max(0.5, 2.0 - 0.25 * k)
                acq = mu + kappa * sigma
                acq_name = f"KB_UCB_{kappa:.2f}"

        acq_masked = np.where(feasible, acq, -np.inf)
        best_i = int(np.argmax(acq_masked))
        u_best = U_grid[best_i].copy()
        best_acq = float(acq_masked[best_i])

        # Local L-BFGS-B polish around u_best within a small box
        lo_loc = np.maximum(0.0, u_best - 0.015)
        hi_loc = np.minimum(1.0, u_best + 0.015)

        def _neg_acq(u_vec: np.ndarray) -> float:
            u2 = np.atleast_2d(u_vec)
            if float(np.min(np.linalg.norm(U_fantasy - u2, axis=1))) < min_sep:
                return 1e6
            m_v, s_v = gp_curr.predict(u2, return_std=True)
            if acq_name == "KB_EI":
                return -float(_expected_improvement(m_v, s_v, y_best=y_best, xi=xi)[0])
            if acq_name == "MAX_STD":
                return -float(s_v[0])
            kappa_loc = max(0.5, 2.0 - 0.25 * k)
            return -float(m_v[0] + kappa_loc * s_v[0])

        res_opt = minimize(
            _neg_acq,
            x0=u_best,
            method="L-BFGS-B",
            bounds=[(float(lo_loc[0]), float(hi_loc[0])), (float(lo_loc[1]), float(hi_loc[1]))],
            options={"maxiter": 25},
        )
        if res_opt.success and (-float(res_opt.fun)) > best_acq:
            u_cand = np.clip(res_opt.x, 0.0, 1.0)
            if float(np.min(np.linalg.norm(U_fantasy - u_cand[None, :], axis=1))) >= min_sep:
                u_best = u_cand
                best_acq = -float(res_opt.fun)

        # Evaluate true base GP prediction for logging, and current GP mean for KB fantasy
        base_mu, base_std = gp_base.predict(u_best[None, :], return_std=True)
        fant_mu, _ = gp_curr.predict(u_best[None, :], return_std=True)

        selected_U.append(u_best)
        meta_list.append({
            "gp_pred_mean": float(base_mu[0]),
            "gp_pred_std": float(base_std[0]),
            "acq_val": float(best_acq),
            "acq_mode": acq_name,
        })

        # Kriging Believer update: append hallucinated mean and refit with fixed kernel
        U_fantasy = np.vstack([U_fantasy, u_best[None, :]])
        y_fantasy = np.append(y_fantasy, float(fant_mu[0]))
        gp_curr = GaussianProcessRegressor(
            kernel=gp_base.kernel_,
            optimizer=None,
            normalize_y=True,
        )
        gp_curr.fit(U_fantasy, y_fantasy)

    X_batch = _denormalize_xy(np.vstack(selected_U), track_cfg)
    return X_batch, meta_list, kernel_str


# ---------------------------------------------------------------------------
# Parallel RCWA4D Worker (N_m = 2)
# ---------------------------------------------------------------------------
def _worker_stage2b(job: dict) -> dict:
    track = str(job["track"])
    a_nm = float(job["a_nm"])
    t_nm = float(job["t_nm"])
    r_nm = float(job["r_nm"])
    theta_deg = float(job["theta_deg"])
    d_nm = float(job["d_nm"])
    n_m = int(job["n_m"])
    wvs = np.asarray(job["wavelengths_nm"], dtype=float)
    n_w = len(wvs)

    params = DesignParams(
        theta_deg=theta_deg,
        thickness=t_nm / a_nm,
        gap=d_nm / a_nm,
        radius=r_nm / a_nm,
    )

    t0 = time.perf_counter()
    try:
        res = simulate_design_exact(
            params,
            wvs,
            a_nm=a_nm,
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

        metrics = compute_stage2b_metrics(wvs, r_tot, a_nm, t_nm, r_nm, d_nm)
        return {
            "global_idx": int(job["global_idx"]),
            "track": track,
            "track_eval_idx": int(job["track_eval_idx"]),
            "batch_idx": int(job["batch_idx"]),
            "source": str(job["source"]),
            "a_nm": a_nm,
            "t_nm": t_nm,
            "r_nm": r_nm,
            "theta_deg": theta_deg,
            "d_nm": d_nm,
            "N_m": n_m,
            "runtime_s": runtime_s,
            "peak_ram_mb": peak_ram_mb,
            "max_res": max_res,
            "max_res_lcp": max_res_lcp,
            "max_cons": max_cons,
            "status": status,
            "error_msg": err_msg,
            "gp_pred_mean": float(job.get("gp_pred_mean", np.nan)),
            "gp_pred_std": float(job.get("gp_pred_std", np.nan)),
            "acq_val": float(job.get("acq_val", np.nan)),
            "T_RCP": t_rcp,
            "T_LCP": t_lcp,
            "R_RCP": r_rcp,
            "R_LCP": r_lcp,
            "T_total": t_tot,
            "R_total": r_tot,
            "cd": cd,
            "energy_residual": e_res,
            **metrics,
        }
    except Exception as exc:
        nan_arr = np.full(n_w, np.nan, dtype=float)
        metrics = compute_stage2b_metrics(wvs, nan_arr, a_nm, t_nm, r_nm, d_nm)
        return {
            "global_idx": int(job["global_idx"]),
            "track": track,
            "track_eval_idx": int(job["track_eval_idx"]),
            "batch_idx": int(job["batch_idx"]),
            "source": str(job["source"]),
            "a_nm": a_nm,
            "t_nm": t_nm,
            "r_nm": r_nm,
            "theta_deg": theta_deg,
            "d_nm": d_nm,
            "N_m": n_m,
            "runtime_s": float(time.perf_counter() - t0),
            "peak_ram_mb": _peak_rss_mb(),
            "max_res": float("inf"),
            "max_res_lcp": float("inf"),
            "max_cons": float("inf"),
            "status": "FAILED",
            "error_msg": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(),
            "gp_pred_mean": float(job.get("gp_pred_mean", np.nan)),
            "gp_pred_std": float(job.get("gp_pred_std", np.nan)),
            "acq_val": float(job.get("acq_val", np.nan)),
            "T_RCP": nan_arr.copy(),
            "T_LCP": nan_arr.copy(),
            "R_RCP": nan_arr.copy(),
            "R_LCP": nan_arr.copy(),
            "T_total": nan_arr.copy(),
            "R_total": nan_arr.copy(),
            "cd": nan_arr.copy(),
            "energy_residual": nan_arr.copy(),
            **metrics,
        }


# ---------------------------------------------------------------------------
# Atomic Checkpointing (.npz + .csv)
# ---------------------------------------------------------------------------
def _fmt(val: float, spec: str) -> str:
    return format(val, spec) if np.isfinite(val) else ""


def save_bo_checkpoint(
    npz_path: Path,
    csv_path: Path,
    wvs: np.ndarray,
    records: list[dict],
) -> None:
    """Atomically save all completed BO records across Track A and Track B."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    recs = sorted(records, key=lambda r: (r["track"], r["track_eval_idx"]))
    n = len(recs)
    n_w = len(wvs)

    # Assign contiguous global_idx
    for gi, r in enumerate(recs):
        r["global_idx"] = gi

    scalar_float_keys = [
        "a_nm", "t_nm", "r_nm", "theta_deg", "d_nm",
        "runtime_s", "peak_ram_mb", "max_res", "max_res_lcp", "max_cons",
        "lam_532", "err_532_nm", "R_532", "Q_532", "p_532",
        "lam_633", "err_633_nm", "R_633", "Q_633", "p_633",
        "R_bg", "R_bg_unweighted", "R_max_bg", "lam_max_bg",
        "G_dual", "Q_min", "Score_2B",
        "gp_pred_mean", "gp_pred_std", "acq_val",
        "micro_lam1", "micro_lam2", "micro_ratio",
        "micro_R1", "micro_R2", "micro_Q1", "micro_Q2",
        "micro_shift_pct", "micro_a_pp_nm", "micro_t_pp_nm", "micro_r_pp_nm", "micro_d_pp_nm",
    ]
    arrays: dict[str, np.ndarray] = {
        "wavelengths_nm": wvs,
        "global_idx": np.array([r["global_idx"] for r in recs], dtype=int),
        "track": np.array([r["track"] for r in recs], dtype=str),
        "track_eval_idx": np.array([r["track_eval_idx"] for r in recs], dtype=int),
        "batch_idx": np.array([r["batch_idx"] for r in recs], dtype=int),
        "source": np.array([r["source"] for r in recs], dtype=str),
        "N_m": np.array([r["N_m"] for r in recs], dtype=int),
        "status": np.array([r["status"] for r in recs], dtype=str),
        "error_msg": np.array([r.get("error_msg", "") for r in recs], dtype=str),
        "micro_hit": np.array([bool(r["micro_hit"]) for r in recs], dtype=bool),
    }
    for k in scalar_float_keys:
        arrays[k] = np.array([float(r[k]) for r in recs], dtype=float)

    for arr_k in ("T_RCP", "T_LCP", "R_RCP", "R_LCP", "T_total", "R_total", "cd", "energy_residual"):
        arrays[arr_k] = (
            np.vstack([r[arr_k] for r in recs]) if n > 0 else np.empty((0, n_w), dtype=float)
        )

    meta_json = json.dumps({
        "stage": "2B",
        "tracks": TRACKS,
        "n_wavelengths": int(n_w),
        "n_init_per_track": N_INIT_PER_TRACK,
        "n_bo_iters": N_BO_ITERS,
        "batch_size": BATCH_SIZE,
        "n_total_per_track": N_TOTAL_PER_TRACK,
        "N_m_bo": N_M_BO,
        "slab_material": SLAB_MATERIAL,
        "hole_material": HOLE_MATERIAL,
        "eps_resolution": EPS_RESOLUTION,
        "surrogate": "sklearn GaussianProcessRegressor(Constant * Matern(nu=2.5, ARD) + WhiteKernel)",
        "acquisition": "Kriging Believer q-EI (with scale-invariant xi and UCB fallback)",
    })
    arrays["solver_flags_json"] = np.array(meta_json)

    tmp_npz = npz_path.with_name(npz_path.stem + ".tmp.npz")
    np.savez_compressed(tmp_npz, **arrays)
    os.replace(tmp_npz, npz_path)

    tmp_csv = csv_path.with_name(csv_path.stem + ".tmp.csv")
    with open(tmp_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for r in recs:
            writer.writerow({
                "global_idx": r["global_idx"],
                "track": r["track"],
                "track_eval_idx": r["track_eval_idx"],
                "batch_idx": r["batch_idx"],
                "source": r["source"],
                "a_nm": f"{r['a_nm']:.2f}",
                "t_nm": f"{r['t_nm']:.2f}",
                "r_nm": f"{r['r_nm']:.2f}",
                "theta_deg": f"{r['theta_deg']:.6f}",
                "d_nm": f"{r['d_nm']:.4f}",
                "N_m": int(r["N_m"]),
                "status": r["status"],
                "max_res": f"{r['max_res']:.6e}",
                "max_res_lcp": f"{r['max_res_lcp']:.6e}",
                "max_cons": f"{r['max_cons']:.6e}",
                "runtime_s": f"{r['runtime_s']:.3f}",
                "peak_ram_mb": f"{r['peak_ram_mb']:.2f}",
                "lam_532": _fmt(r["lam_532"], ".3f"),
                "err_532_nm": _fmt(r["err_532_nm"], "+.3f"),
                "R_532": _fmt(r["R_532"], ".4f"),
                "Q_532": _fmt(r["Q_532"], ".2f"),
                "p_532": _fmt(r["p_532"], ".5f"),
                "lam_633": _fmt(r["lam_633"], ".3f"),
                "err_633_nm": _fmt(r["err_633_nm"], "+.3f"),
                "R_633": _fmt(r["R_633"], ".4f"),
                "Q_633": _fmt(r["Q_633"], ".2f"),
                "p_633": _fmt(r["p_633"], ".5f"),
                "R_bg": _fmt(r["R_bg"], ".4f"),
                "R_bg_unweighted": _fmt(r["R_bg_unweighted"], ".4f"),
                "R_max_bg": _fmt(r["R_max_bg"], ".4f"),
                "lam_max_bg": _fmt(r["lam_max_bg"], ".2f"),
                "G_dual": _fmt(r["G_dual"], ".4f"),
                "Q_min": _fmt(r["Q_min"], ".2f"),
                "Score_2B": _fmt(r["Score_2B"], ".6f"),
                "gp_pred_mean": _fmt(r["gp_pred_mean"], ".5f"),
                "gp_pred_std": _fmt(r["gp_pred_std"], ".5f"),
                "acq_val": _fmt(r["acq_val"], ".6e"),
                "micro_hit": bool(r["micro_hit"]),
                "micro_lam1": _fmt(r["micro_lam1"], ".2f"),
                "micro_lam2": _fmt(r["micro_lam2"], ".2f"),
                "micro_ratio": _fmt(r["micro_ratio"], ".5f"),
                "micro_R1": _fmt(r["micro_R1"], ".4f"),
                "micro_R2": _fmt(r["micro_R2"], ".4f"),
                "micro_Q1": _fmt(r["micro_Q1"], ".2f"),
                "micro_Q2": _fmt(r["micro_Q2"], ".2f"),
                "micro_shift_pct": _fmt(r["micro_shift_pct"], "+.3f"),
                "micro_a_pp_nm": _fmt(r["micro_a_pp_nm"], ".2f"),
                "micro_t_pp_nm": _fmt(r["micro_t_pp_nm"], ".2f"),
                "micro_r_pp_nm": _fmt(r["micro_r_pp_nm"], ".2f"),
                "micro_d_pp_nm": _fmt(r["micro_d_pp_nm"], ".2f"),
                "error_msg": r.get("error_msg", ""),
            })
    os.replace(tmp_csv, csv_path)


def load_bo_checkpoint(npz_path: Path, wvs: np.ndarray) -> list[dict]:
    """Resume completed records from stage2b_bo_results.npz if present."""
    if not npz_path.exists():
        return []
    d = np.load(npz_path, allow_pickle=False)
    if not np.allclose(d["wavelengths_nm"], wvs, atol=1e-9, rtol=0.0):
        raise RuntimeError(f"Checkpoint {npz_path} has mismatched wavelength grid.")
    n = len(d["global_idx"])
    records: list[dict] = []
    for i in range(n):
        rec = {
            "global_idx": int(d["global_idx"][i]),
            "track": str(d["track"][i]),
            "track_eval_idx": int(d["track_eval_idx"][i]),
            "batch_idx": int(d["batch_idx"][i]),
            "source": str(d["source"][i]),
            "N_m": int(d["N_m"][i]),
            "status": str(d["status"][i]),
            "error_msg": str(d["error_msg"][i]),
            "micro_hit": bool(d["micro_hit"][i]),
        }
        for k in (
            "a_nm", "t_nm", "r_nm", "theta_deg", "d_nm",
            "runtime_s", "peak_ram_mb", "max_res", "max_res_lcp", "max_cons",
            "lam_532", "err_532_nm", "R_532", "Q_532", "p_532",
            "lam_633", "err_633_nm", "R_633", "Q_633", "p_633",
            "R_bg", "R_bg_unweighted", "R_max_bg", "lam_max_bg",
            "G_dual", "Q_min", "Score_2B",
            "gp_pred_mean", "gp_pred_std", "acq_val",
            "micro_lam1", "micro_lam2", "micro_ratio",
            "micro_R1", "micro_R2", "micro_Q1", "micro_Q2",
            "micro_shift_pct", "micro_a_pp_nm", "micro_t_pp_nm", "micro_r_pp_nm", "micro_d_pp_nm",
        ):
            rec[k] = float(d[k][i])
        for arr_k in ("T_RCP", "T_LCP", "R_RCP", "R_LCP", "T_total", "R_total", "cd", "energy_residual"):
            rec[arr_k] = np.asarray(d[arr_k][i], dtype=float)
        records.append(rec)
    return records


# ---------------------------------------------------------------------------
# Track BO Runner
# ---------------------------------------------------------------------------
def _eval_batch_parallel(jobs: list[dict], workers: int) -> list[dict]:
    results: list[dict] = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futs = {pool.submit(_worker_stage2b, job): job for job in jobs}
        for fut in as_completed(futs):
            results.append(fut.result())
    results.sort(key=lambda r: r["track_eval_idx"])
    return results


def run_track_bo(
    track_key: str,
    wvs: np.ndarray,
    all_records: list[dict],
    workers: int = 6,
) -> tuple[list[dict], list[dict]]:
    """Run 12-pt LHS + 4x6 Kriging-Believer BO for one track, checkpointing every 6 points."""
    cfg = TRACKS[track_key]
    track_recs = [r for r in all_records if r["track"] == track_key]
    done_by_idx = {r["track_eval_idx"]: r for r in track_recs}
    batch_logs: list[dict] = []

    print(f"\n======================================================================")
    print(f"Starting {cfg['label']}")
    print(
        f"  Frozen cell: a={cfg['a_nm']} nm, t={cfg['t_nm']} nm, r={cfg['r_nm']} nm | "
        f"Box: theta in {cfg['theta_bounds']} deg, d in {cfg['d_bounds']} nm"
    )
    print(f"======================================================================", flush=True)

    # Batch 0: 12 initial points (seed #0 + 11 LHS), evaluated in two 6-pt checkpointed waves
    init_coords = generate_initial_track_points(cfg)
    for wave_idx, start_i in enumerate((0, 6)):
        end_i = start_i + 6
        pending_jobs = []
        for idx in range(start_i, end_i):
            if idx in done_by_idx:
                continue
            pending_jobs.append({
                "global_idx": -1,
                "track": track_key,
                "track_eval_idx": idx,
                "batch_idx": 0,
                "source": "SEED_2A" if idx == 0 else "LHS_INIT",
                "a_nm": cfg["a_nm"],
                "t_nm": cfg["t_nm"],
                "r_nm": cfg["r_nm"],
                "theta_deg": float(init_coords[idx, 0]),
                "d_nm": float(init_coords[idx, 1]),
                "n_m": N_M_BO,
                "wavelengths_nm": wvs,
                "gp_pred_mean": float("nan"),
                "gp_pred_std": float("nan"),
                "acq_val": float("nan"),
            })
        if pending_jobs:
            t_b = time.perf_counter()
            print(
                f"  [Track {track_key} | Init wave {wave_idx + 1}/2] Evaluating {len(pending_jobs)} pts "
                f"(idx {start_i}..{end_i - 1}) across {workers} workers...",
                flush=True,
            )
            res_batch = _eval_batch_parallel(pending_jobs, workers=workers)
            wall_b = time.perf_counter() - t_b
            for r in res_batch:
                done_by_idx[r["track_eval_idx"]] = r
                all_records.append(r)
            save_bo_checkpoint(NPZ_PATH, CSV_PATH, wvs, all_records)
            best_now = max(
                (r for r in done_by_idx.values() if r["status"] == "CONVERGED" and np.isfinite(r["Score_2B"])),
                key=lambda r: r["Score_2B"],
            )
            print(
                f"    Done in {wall_b:.1f}s | converged={sum(r['status']=='CONVERGED' for r in res_batch)}/{len(res_batch)} "
                f"| best Score_2B={best_now['Score_2B']:.4f} "
                f"(idx={best_now['track_eval_idx']}, th={best_now['theta_deg']:.2f}°, d={best_now['d_nm']:.1f}nm, "
                f"lams={best_now['lam_532']:.2f}/{best_now['lam_633']:.2f}nm, "
                f"R={best_now['R_532']:.2f}/{best_now['R_633']:.2f}, "
                f"Q={best_now['Q_532']:.0f}/{best_now['Q_633']:.0f}, R_bg={best_now['R_bg']:.3f})",
                flush=True,
            )

    # Batches 1..4: 4 BO iterations of 6 points each
    for bo_iter in range(1, N_BO_ITERS + 1):
        start_i = N_INIT_PER_TRACK + (bo_iter - 1) * BATCH_SIZE
        end_i = start_i + BATCH_SIZE
        if all(i in done_by_idx for i in range(start_i, end_i)):
            print(f"  [Track {track_key} | BO iter {bo_iter}/{N_BO_ITERS}] Already checkpointed; skipping.", flush=True)
            continue

        obs_recs = [
            done_by_idx[i]
            for i in sorted(done_by_idx.keys())
            if i < start_i and done_by_idx[i]["status"] == "CONVERGED" and np.isfinite(done_by_idx[i]["Score_2B"])
        ]
        X_obs = np.array([[r["theta_deg"], r["d_nm"]] for r in obs_recs], dtype=float)
        y_obs = np.array([r["Score_2B"] for r in obs_recs], dtype=float)

        X_next, metas, kernel_str = propose_bo_batch(
            X_obs, y_obs, cfg, batch_size=BATCH_SIZE, iter_idx=bo_iter
        )
        print(
            f"  [Track {track_key} | BO iter {bo_iter}/{N_BO_ITERS}] Proposed 6 pts | GP kernel: {kernel_str}",
            flush=True,
        )
        for j in range(BATCH_SIZE):
            print(
                f"    pt {start_i + j}: theta={X_next[j, 0]:.3f}°, d={X_next[j, 1]:.2f} nm | "
                f"GP={metas[j]['gp_pred_mean']:.4f}+/-{metas[j]['gp_pred_std']:.4f} "
                f"({metas[j]['acq_mode']}={metas[j]['acq_val']:.3e})",
                flush=True,
            )

        jobs = []
        for j in range(BATCH_SIZE):
            idx = start_i + j
            if idx in done_by_idx:
                continue
            jobs.append({
                "global_idx": -1,
                "track": track_key,
                "track_eval_idx": idx,
                "batch_idx": bo_iter,
                "source": f"BO_ITER{bo_iter}",
                "a_nm": cfg["a_nm"],
                "t_nm": cfg["t_nm"],
                "r_nm": cfg["r_nm"],
                "theta_deg": float(X_next[j, 0]),
                "d_nm": float(X_next[j, 1]),
                "n_m": N_M_BO,
                "wavelengths_nm": wvs,
                "gp_pred_mean": metas[j]["gp_pred_mean"],
                "gp_pred_std": metas[j]["gp_pred_std"],
                "acq_val": metas[j]["acq_val"],
            })

        t_b = time.perf_counter()
        res_batch = _eval_batch_parallel(jobs, workers=workers)
        wall_b = time.perf_counter() - t_b
        for r in res_batch:
            done_by_idx[r["track_eval_idx"]] = r
            all_records.append(r)
        save_bo_checkpoint(NPZ_PATH, CSV_PATH, wvs, all_records)

        best_batch = max(res_batch, key=lambda r: r["Score_2B"] if np.isfinite(r["Score_2B"]) else -1.0)
        best_now = max(
            (r for r in done_by_idx.values() if r["status"] == "CONVERGED" and np.isfinite(r["Score_2B"])),
            key=lambda r: r["Score_2B"],
        )
        batch_logs.append({
            "track": track_key,
            "bo_iter": bo_iter,
            "wall_s": wall_b,
            "kernel": kernel_str,
            "batch_best_score": float(best_batch["Score_2B"]),
            "cum_best_score": float(best_now["Score_2B"]),
            "cum_best_idx": int(best_now["track_eval_idx"]),
        })
        print(
            f"    Iter {bo_iter} done in {wall_b:.1f}s | batch best={best_batch['Score_2B']:.4f} "
            f"| cum best={best_now['Score_2B']:.4f} (idx={best_now['track_eval_idx']}, "
            f"th={best_now['theta_deg']:.2f}°, d={best_now['d_nm']:.1f}nm, "
            f"lams={best_now['lam_532']:.2f}/{best_now['lam_633']:.2f}nm, "
            f"R={best_now['R_532']:.2f}/{best_now['R_633']:.2f}, "
            f"Q={best_now['Q_532']:.0f}/{best_now['Q_633']:.0f}, R_bg={best_now['R_bg']:.3f})",
            flush=True,
        )

    final_track_recs = [done_by_idx[i] for i in sorted(done_by_idx.keys())]
    return final_track_recs, batch_logs


# ---------------------------------------------------------------------------
# Final High-Fidelity Verification (N_m = 3, Top 2-3 Winners, 1 Worker Only)
# ---------------------------------------------------------------------------
def select_top_winners_for_nm3(records: list[dict], max_winners: int = 3) -> list[dict]:
    """Select Top 2-3 overall winning designs across Track A and Track B,
    preferring |lam_532 - 532| <= 2 nm, |lam_633 - 633| <= 2 nm, R_bg < 0.20,
    and high min(Q_532, Q_633), while avoiding near-duplicate (theta, d) points.
    """
    conv = [r for r in records if r["status"] == "CONVERGED" and np.isfinite(r["Score_2B"])]

    def _pref_key(r: dict) -> tuple:
        on_target = (abs(r["err_532_nm"]) <= 2.0) and (abs(r["err_633_nm"]) <= 2.0) and (r["R_bg"] < 0.20)
        return (1 if on_target else 0, float(r["Score_2B"]))

    ranked = sorted(conv, key=_pref_key, reverse=True)
    selected: list[dict] = []

    def _is_distinct(cand: dict, chosen: list[dict]) -> bool:
        for c in chosen:
            if c["track"] != cand["track"]:
                continue
            cfg = TRACKS[cand["track"]]
            d_th = (cand["theta_deg"] - c["theta_deg"]) / (cfg["theta_bounds"][1] - cfg["theta_bounds"][0])
            d_g = (cand["d_nm"] - c["d_nm"]) / (cfg["d_bounds"][1] - cfg["d_bounds"][0])
            if np.hypot(d_th, d_g) < 0.024:
                return False
        return True

    # First pick overall #1
    if ranked:
        selected.append(ranked[0])

    # Ensure representation from the other track if it has a competitive winner (Score_2B >= 0.05)
    other_tracks = [r for r in ranked if r["track"] != selected[0]["track"]] if selected else []
    if other_tracks and other_tracks[0]["Score_2B"] >= 0.05 and len(selected) < max_winners:
        selected.append(other_tracks[0])

    # Fill remaining slot(s) up to max_winners with highest-ranked distinct designs
    for cand in ranked:
        if len(selected) >= max_winners:
            break
        if any(cand["track"] == c["track"] and cand["track_eval_idx"] == c["track_eval_idx"] for c in selected):
            continue
        if _is_distinct(cand, selected):
            selected.append(cand)

    # Sort final winners by Score_2B descending
    selected.sort(key=lambda r: r["Score_2B"], reverse=True)
    return selected


def _nm3_subprocess_entry(job: dict, out_q) -> None:
    out_q.put(_worker_stage2b(job))


def _run_nm3_isolated(job: dict, timeout_s: float) -> dict:
    """Run N_m = 3 in a single spawned process so unified memory is released cleanly after each run."""
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    proc = ctx.Process(target=_nm3_subprocess_entry, args=(job, q))
    proc.start()
    proc.join(timeout=timeout_s)
    if proc.is_alive():
        proc.terminate()
        proc.join(timeout=5)
        if proc.is_alive():
            proc.kill()
            proc.join()
        return {
            "status": "ABORTED_TIMEOUT",
            "runtime_s": float(timeout_s),
            "peak_ram_mb": float("nan"),
            "max_res": float("inf"),
            "error_msg": f"Exceeded {timeout_s:.0f}s timeout",
        }
    return q.get()


def build_nm3_focused_grid(rec: dict) -> np.ndarray:
    """Build focused 62-pt grid covering [526, 538] nm and [627, 639] nm at 0.40 nm steps.
    If a winner's N_m=2 peak sits closer than 2 nm to a window edge, expand/center the 12 nm window.
    """
    l1, l2 = float(rec["lam_532"]), float(rec["lam_633"])
    if 528.0 <= l1 <= 536.0:
        w1 = np.round(np.linspace(526.0, 538.0, 31), 4)
    else:
        c1 = round(l1 * 5.0) / 5.0
        w1 = np.round(np.linspace(c1 - 6.0, c1 + 6.0, 31), 4)

    if 629.0 <= l2 <= 637.0:
        w2 = np.round(np.linspace(627.0, 639.0, 31), 4)
    else:
        c2 = round(l2 * 5.0) / 5.0
        w2 = np.round(np.linspace(c2 - 6.0, c2 + 6.0, 31), 4)

    return np.concatenate([w1, w2])


def run_nm3_verification(winners: list[dict]) -> dict:
    """Probe N_m = 3 on 1 wavelength first (RAM safety <= 12 GB), then verify Top 2-3 winners sequentially."""
    print("\n======================================================================")
    print(f"Starting N_m = 3 Verification (1 worker sequential) on {len(winners)} winner(s)")
    print("======================================================================", flush=True)

    # Step 1: 1-wavelength RAM & timing probe on winner #0
    w0 = winners[0]
    probe_job = {
        "global_idx": w0["global_idx"],
        "track": w0["track"],
        "track_eval_idx": w0["track_eval_idx"],
        "batch_idx": 99,
        "source": "NM3_PROBE",
        "a_nm": w0["a_nm"],
        "t_nm": w0["t_nm"],
        "r_nm": w0["r_nm"],
        "theta_deg": w0["theta_deg"],
        "d_nm": w0["d_nm"],
        "n_m": N_M_VERIFY,
        "wavelengths_nm": np.array([532.0], dtype=float),
    }
    print(
        f"  [N_m=3 1-lambda Probe] Track {w0['track']} idx={w0['track_eval_idx']} "
        f"(th={w0['theta_deg']:.3f}°, d={w0['d_nm']:.2f} nm) at 532.0 nm...",
        flush=True,
    )
    probe_res = _run_nm3_isolated(probe_job, timeout_s=NM3_PROBE_TIMEOUT_S)
    probe_summary = {
        "status": str(probe_res["status"]),
        "runtime_s": float(probe_res["runtime_s"]),
        "peak_ram_mb": float(probe_res["peak_ram_mb"]),
        "max_res": float(probe_res["max_res"]),
        "error_msg": str(probe_res.get("error_msg", "")),
        "ram_safe": bool(np.isfinite(probe_res["peak_ram_mb"]) and probe_res["peak_ram_mb"] <= NM3_MAX_RAM_MB),
    }
    print(
        f"    Probe result: status={probe_summary['status']} | runtime={probe_summary['runtime_s']:.2f}s/wl "
        f"| peak_RAM={probe_summary['peak_ram_mb']:.1f} MiB | max_res={probe_summary['max_res']:.3e}",
        flush=True,
    )

    if probe_summary["status"] != "CONVERGED" or not probe_summary["ram_safe"]:
        print("  ABORTING N_m=3 verification due to probe failure or RAM > 12 GB!", flush=True)
        return {"probe": probe_summary, "aborted": True, "winners": []}

    # Estimate time for 62 wavelengths per winner
    est_s_per_winner = probe_summary["runtime_s"] * 62.0
    print(
        f"    Probe SAFE ({probe_summary['peak_ram_mb']:.0f} MiB << 12288 MiB). "
        f"Estimated ~{est_s_per_winner / 60.0:.1f} min per 62-pt winner.",
        flush=True,
    )

    verified_list: list[dict] = []
    npz_payload: dict[str, np.ndarray] = {}

    for rank_i, rec in enumerate(winners):
        wvs_nm3 = build_nm3_focused_grid(rec)
        job = {
            "global_idx": rec["global_idx"],
            "track": rec["track"],
            "track_eval_idx": rec["track_eval_idx"],
            "batch_idx": 99,
            "source": f"NM3_WINNER_{rank_i + 1}",
            "a_nm": rec["a_nm"],
            "t_nm": rec["t_nm"],
            "r_nm": rec["r_nm"],
            "theta_deg": rec["theta_deg"],
            "d_nm": rec["d_nm"],
            "n_m": N_M_VERIFY,
            "wavelengths_nm": wvs_nm3,
        }
        print(
            f"  [N_m=3 Winner #{rank_i + 1}/{len(winners)}] Track {rec['track']} idx={rec['track_eval_idx']} "
            f"(th={rec['theta_deg']:.3f}°, d={rec['d_nm']:.2f} nm, {len(wvs_nm3)} pts)...",
            flush=True,
        )
        out = _run_nm3_isolated(job, timeout_s=NM3_FULL_TIMEOUT_S)
        if out["status"] != "CONVERGED":
            print(f"    WARNING: Winner #{rank_i + 1} status={out['status']} err={out.get('error_msg')}", flush=True)

        # Compute exact peaks inside the two focused sub-windows on the 62-pt N_m=3 grid
        w1_lo, w1_hi = float(wvs_nm3[0]), float(wvs_nm3[30])
        w2_lo, w2_hi = float(wvs_nm3[31]), float(wvs_nm3[-1])
        r_tot_3 = np.asarray(out.get("R_total", np.full(len(wvs_nm3), np.nan)), dtype=float)
        t_tot_3 = np.asarray(out.get("T_total", np.full(len(wvs_nm3), np.nan)), dtype=float)

        _, lam532_3, r532_3, q532_3 = _find_strongest_peak_in_window(wvs_nm3[:31], r_tot_3[:31], (w1_lo, w1_hi))
        _, lam633_3, r633_3, q633_3 = _find_strongest_peak_in_window(wvs_nm3[31:], r_tot_3[31:], (w2_lo, w2_hi))

        dlam_532 = abs(lam532_3 - rec["lam_532"])
        dlam_633 = abs(lam633_3 - rec["lam_633"])
        dr_532 = abs(r532_3 - rec["R_532"])
        dr_633 = abs(r633_3 - rec["R_633"])

        entry = {
            "rank": rank_i + 1,
            "track": rec["track"],
            "track_eval_idx": int(rec["track_eval_idx"]),
            "global_idx": int(rec["global_idx"]),
            "a_nm": float(rec["a_nm"]),
            "t_nm": float(rec["t_nm"]),
            "r_nm": float(rec["r_nm"]),
            "theta_deg": float(rec["theta_deg"]),
            "d_nm": float(rec["d_nm"]),
            "nm2_Score_2B": float(rec["Score_2B"]),
            "nm2_lam_532": float(rec["lam_532"]),
            "nm2_R_532": float(rec["R_532"]),
            "nm2_Q_532": float(rec["Q_532"]),
            "nm2_lam_633": float(rec["lam_633"]),
            "nm2_R_633": float(rec["R_633"]),
            "nm2_Q_633": float(rec["Q_633"]),
            "nm2_R_bg": float(rec["R_bg"]),
            "nm3_status": str(out["status"]),
            "nm3_runtime_s": float(out["runtime_s"]),
            "nm3_peak_ram_mb": float(out["peak_ram_mb"]),
            "nm3_max_res": float(out["max_res"]),
            "nm3_max_res_lcp": float(out.get("max_res_lcp", np.nan)),
            "nm3_lam_532": lam532_3,
            "nm3_R_532": r532_3,
            "nm3_Q_532": q532_3,
            "nm3_lam_633": lam633_3,
            "nm3_R_633": r633_3,
            "nm3_Q_633": q633_3,
            "abs_dlam_532_nm": float(dlam_532),
            "abs_dlam_633_nm": float(dlam_633),
            "abs_dR_532": float(dr_532),
            "abs_dR_633": float(dr_633),
            "signed_dlam_532_nm": float(lam532_3 - rec["lam_532"]),
            "signed_dlam_633_nm": float(lam633_3 - rec["lam_633"]),
            "signed_dR_532": float(r532_3 - rec["R_532"]),
            "signed_dR_633": float(r633_3 - rec["R_633"]),
        }
        verified_list.append(entry)

        npz_payload[f"w{rank_i}_wavelengths_nm"] = wvs_nm3
        npz_payload[f"w{rank_i}_R_total"] = r_tot_3
        npz_payload[f"w{rank_i}_T_total"] = t_tot_3
        npz_payload[f"w{rank_i}_R_RCP"] = np.asarray(out.get("R_RCP", np.full(len(wvs_nm3), np.nan)), dtype=float)
        npz_payload[f"w{rank_i}_R_LCP"] = np.asarray(out.get("R_LCP", np.full(len(wvs_nm3), np.nan)), dtype=float)
        npz_payload[f"w{rank_i}_T_RCP"] = np.asarray(out.get("T_RCP", np.full(len(wvs_nm3), np.nan)), dtype=float)
        npz_payload[f"w{rank_i}_T_LCP"] = np.asarray(out.get("T_LCP", np.full(len(wvs_nm3), np.nan)), dtype=float)
        npz_payload[f"w{rank_i}_energy_residual"] = np.asarray(
            out.get("energy_residual", np.full(len(wvs_nm3), np.nan)), dtype=float
        )

        print(
            f"    Done in {out['runtime_s']:.1f}s | RAM={out['peak_ram_mb']:.0f} MiB | res={out['max_res']:.2e} | "
            f"|dlam|=({dlam_532:.2f}, {dlam_633:.2f}) nm | |dR|=({dr_532:.3f}, {dr_633:.3f})",
            flush=True,
        )

    npz_payload["meta_json"] = np.array(json.dumps({"probe": probe_summary, "winners": verified_list}, indent=2))
    tmp = NM3_NPZ_PATH.with_name(NM3_NPZ_PATH.stem + ".tmp.npz")
    np.savez_compressed(tmp, **npz_payload)
    os.replace(tmp, NM3_NPZ_PATH)
    return {"probe": probe_summary, "aborted": False, "winners": verified_list}


# ---------------------------------------------------------------------------
# Sensitivity Analysis & Diagnostic Plotting
# ---------------------------------------------------------------------------
def compute_local_sensitivity(winner: dict, track_recs: list[dict]) -> dict:
    """Estimate local twist (theta) and gap (d) tunability sensitivity around the optimum
    using a local weighted linear fit on nearby evaluated BO points + GP finite differences.
    """
    cfg = TRACKS[winner["track"]]
    conv = [r for r in track_recs if r["status"] == "CONVERGED" and np.isfinite(r["Score_2B"])]
    X = np.array([[r["theta_deg"], r["d_nm"]] for r in conv], dtype=float)
    y_score = np.array([r["Score_2B"] for r in conv], dtype=float)
    y_l532 = np.array([r["lam_532"] for r in conv], dtype=float)
    y_l633 = np.array([r["lam_633"] for r in conv], dtype=float)

    x0 = np.array([winner["theta_deg"], winner["d_nm"]], dtype=float)

    # Fit smooth GPs for Score_2B, lam_532, lam_633 to compute clean local derivatives at x0
    gp_score = fit_track_gp(X, y_score, cfg, random_state=77)
    gp_l532 = fit_track_gp(X, y_l532, cfg, random_state=78)
    gp_l633 = fit_track_gp(X, y_l633, cfg, random_state=79)

    d_th = 0.25  # deg
    d_nm = 1.0   # nm
    th_lo, th_hi = cfg["theta_bounds"]
    g_lo, g_hi = cfg["d_bounds"]

    def _central_grad(gp: GaussianProcessRegressor) -> tuple[float, float]:
        xp_t = np.array([[min(th_hi, x0[0] + d_th), x0[1]]])
        xm_t = np.array([[max(th_lo, x0[0] - d_th), x0[1]]])
        dt = float(xp_t[0, 0] - xm_t[0, 0])
        gt = float((gp.predict(_normalize_xy(xp_t, cfg))[0] - gp.predict(_normalize_xy(xm_t, cfg))[0]) / dt)

        xp_d = np.array([[x0[0], min(g_hi, x0[1] + d_nm)]])
        xm_d = np.array([[x0[0], max(g_lo, x0[1] - d_nm)]])
        dd = float(xp_d[0, 1] - xm_d[0, 1])
        gd = float((gp.predict(_normalize_xy(xp_d, cfg))[0] - gp.predict(_normalize_xy(xm_d, cfg))[0]) / dd)
        return gt, gd

    dscore_dth, dscore_dd = _central_grad(gp_score)
    dl532_dth, dl532_dd = _central_grad(gp_l532)
    dl633_dth, dl633_dd = _central_grad(gp_l633)

    # Also find the 5 closest evaluated neighbors for empirical tolerance check
    u_all = _normalize_xy(X, cfg)
    u0 = _normalize_xy(x0[None, :], cfg)[0]
    dists = np.linalg.norm(u_all - u0[None, :], axis=1)
    order = np.argsort(dists)
    neighbors = []
    for idx in order[1:6]:
        r = conv[int(idx)]
        neighbors.append({
            "track_eval_idx": int(r["track_eval_idx"]),
            "d_theta_deg": float(r["theta_deg"] - x0[0]),
            "d_gap_nm": float(r["d_nm"] - x0[1]),
            "lam_532": float(r["lam_532"]),
            "lam_633": float(r["lam_633"]),
            "R_532": float(r["R_532"]),
            "R_633": float(r["R_633"]),
            "Score_2B": float(r["Score_2B"]),
        })

    return {
        "track": winner["track"],
        "track_eval_idx": int(winner["track_eval_idx"]),
        "theta_opt_deg": float(x0[0]),
        "d_opt_nm": float(x0[1]),
        "dlam532_dtheta_nm_per_deg": dl532_dth,
        "dlam532_dd_nm_per_nm": dl532_dd,
        "dlam633_dtheta_nm_per_deg": dl633_dth,
        "dlam633_dd_nm_per_nm": dl633_dd,
        "dScore_dtheta_per_deg": dscore_dth,
        "dScore_dd_per_nm": dscore_dd,
        "nearest_5_neighbors": neighbors,
    }


def generate_plots(
    wvs: np.ndarray,
    all_records: list[dict],
    winners: list[dict],
    nm3_info: dict,
) -> None:
    """Render stage2b_convergence_and_landscape.png and stage2b_final_winners.png."""
    # ------------------------------------------------------------------
    # Plot 1: BO Convergence + 2D GP Landscape (Track A & Track B)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 10.2), dpi=180)
    plt.subplots_adjust(hspace=0.32, wspace=0.25)

    for col, tk in enumerate(("A", "B")):
        cfg = TRACKS[tk]
        recs = sorted([r for r in all_records if r["track"] == tk], key=lambda r: r["track_eval_idx"])
        eval_i = np.array([r["track_eval_idx"] for r in recs], dtype=int)
        scores = np.array([r["Score_2B"] if np.isfinite(r["Score_2B"]) else 0.0 for r in recs], dtype=float)
        cum_best = np.maximum.accumulate(scores)

        # Top row: Convergence curve
        ax_top = axes[0, col]
        lhs_mask = eval_i < N_INIT_PER_TRACK
        bo_mask = eval_i >= N_INIT_PER_TRACK
        ax_top.scatter(eval_i[lhs_mask], scores[lhs_mask], color="#5B8FF9", s=38, alpha=0.85, label="Seed + LHS (0–11)", zorder=3)
        ax_top.scatter(eval_i[bo_mask], scores[bo_mask], color="#E8684A", s=42, alpha=0.9, label="q-EI BO (12–35)", zorder=4)
        ax_top.plot(eval_i, cum_best, color="#1D3557", lw=2.3, label="Best-so-far Score_2B", zorder=5)
        ax_top.axvline(N_INIT_PER_TRACK - 0.5, color="#666666", ls="--", lw=1.1)
        for bi in range(1, N_BO_ITERS):
            ax_top.axvline(N_INIT_PER_TRACK + bi * BATCH_SIZE - 0.5, color="#BBBBBB", ls=":", lw=0.9)
        ax_top.set_title(f"{cfg['label']}\nBO Convergence (Best = {cum_best[-1]:.4f})", fontsize=10.5, fontweight="bold")
        ax_top.set_xlabel("Evaluation Index")
        ax_top.set_ylabel("Score_Stage2B")
        ax_top.set_xlim(-1, N_TOTAL_PER_TRACK)
        ax_top.set_ylim(-0.02, max(0.15, float(np.max(cum_best)) * 1.18))
        ax_top.grid(True, alpha=0.25)
        ax_top.legend(loc="upper left", fontsize=8.5, framealpha=0.9)

        # Bottom row: 2D GP Posterior Mean Landscape over (theta, d)
        ax_bot = axes[1, col]
        conv = [r for r in recs if r["status"] == "CONVERGED" and np.isfinite(r["Score_2B"])]
        X_obs = np.array([[r["theta_deg"], r["d_nm"]] for r in conv], dtype=float)
        y_obs = np.array([r["Score_2B"] for r in conv], dtype=float)
        gp = fit_track_gp(X_obs, y_obs, cfg, random_state=99)

        th_grid = np.linspace(cfg["theta_bounds"][0], cfg["theta_bounds"][1], 100)
        d_grid = np.linspace(cfg["d_bounds"][0], cfg["d_bounds"][1], 100)
        TH, DD = np.meshgrid(th_grid, d_grid, indexing="xy")
        X_plot = np.column_stack([TH.ravel(), DD.ravel()])
        mu_plot = gp.predict(_normalize_xy(X_plot, cfg)).reshape(TH.shape)

        cf = ax_bot.contourf(TH, DD, np.maximum(mu_plot, 0.0), levels=22, cmap="viridis")
        cbar = fig.colorbar(cf, ax=ax_bot, pad=0.02)
        cbar.set_label("GP Posterior Mean (Score_2B)", fontsize=8.5)

        # Overlay points
        seed_r = recs[0]
        lhs_pts = np.array([[r["theta_deg"], r["d_nm"]] for r in recs[1:N_INIT_PER_TRACK]])
        bo_pts = np.array([[r["theta_deg"], r["d_nm"]] for r in recs[N_INIT_PER_TRACK:]])
        best_r = max(conv, key=lambda r: r["Score_2B"])

        ax_bot.scatter(lhs_pts[:, 0], lhs_pts[:, 1], c="white", edgecolors="black", s=34, lw=0.8, label="LHS init", zorder=4)
        ax_bot.scatter(bo_pts[:, 0], bo_pts[:, 1], c="#FF6B6B", edgecolors="black", s=44, lw=0.8, label="BO points", zorder=5)
        ax_bot.scatter([seed_r["theta_deg"]], [seed_r["d_nm"]], marker="s", c="#FFD166", edgecolors="black", s=70, lw=1.0, label="Stage 2A seed", zorder=6)
        ax_bot.scatter([best_r["theta_deg"]], [best_r["d_nm"]], marker="*", c="#00F5D4", edgecolors="black", s=210, lw=1.0, label=f"Best (#{best_r['track_eval_idx']})", zorder=7)

        ax_bot.set_title(
            f"{cfg['short_label']} GP Landscape\n"
            f"Best: θ={best_r['theta_deg']:.2f}°, d={best_r['d_nm']:.1f} nm | "
            f"λ=({best_r['lam_532']:.1f}, {best_r['lam_633']:.1f}) nm",
            fontsize=10.0,
            fontweight="bold",
        )
        ax_bot.set_xlabel("Twist angle θ (deg)")
        ax_bot.set_ylabel("Air gap d (nm)")
        ax_bot.legend(loc="best", fontsize=8.0, framealpha=0.88)

    fig.suptitle("Stage 2B Pure 2D Twistronics Bayesian Refinement — Convergence & GP Landscapes", fontsize=13, fontweight="bold", y=0.98)
    fig.savefig(PLOT_LANDSCAPE_PATH, bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Plot 2: Final Winners Spectra (N_m = 2 high-res + N_m = 3 overlay)
    # ------------------------------------------------------------------
    n_win = len(winners)
    nm3_npz = np.load(NM3_NPZ_PATH, allow_pickle=False) if NM3_NPZ_PATH.exists() else None
    fig2, axes2 = plt.subplots(n_win, 3, figsize=(15.5, 4.3 * n_win), dpi=180, gridspec_kw={"width_ratios": [2.4, 1.0, 1.0]})
    if n_win == 1:
        axes2 = np.array([axes2])
    plt.subplots_adjust(hspace=0.38, wspace=0.22)

    for row_i, rec in enumerate(winners):
        r_tot = rec["R_total"]
        t_tot = rec["T_total"]
        ax_full, ax_z1, ax_z2 = axes2[row_i]

        has_nm3 = nm3_npz is not None and f"w{row_i}_wavelengths_nm" in nm3_npz
        if has_nm3:
            w3 = nm3_npz[f"w{row_i}_wavelengths_nm"]
            r3 = nm3_npz[f"w{row_i}_R_total"]
            t3 = nm3_npz[f"w{row_i}_T_total"]

        # Full [500, 660] nm spectrum
        ax_full.axvspan(rec["lam_532"] - 10, rec["lam_532"] + 10, color="#2A9D8F", alpha=0.08)
        ax_full.axvspan(rec["lam_633"] - 10, rec["lam_633"] + 10, color="#E76F51", alpha=0.08)
        ax_full.axvline(532.0, color="#2A9D8F", ls="--", lw=1.2, alpha=0.85, label="532 / 633 nm target")
        ax_full.axvline(633.0, color="#E76F51", ls="--", lw=1.2, alpha=0.85)
        ax_full.plot(wvs, r_tot, color="#1D3557", lw=1.6, label="R_total (N_m=2)")
        ax_full.plot(wvs, t_tot, color="#457B9D", lw=1.2, ls=":", alpha=0.85, label="T_total notch (N_m=2)")
        if has_nm3:
            ax_full.scatter(w3, r3, color="#E63946", s=16, alpha=0.85, zorder=5, label="R_total (N_m=3)")

        nm3_entry = nm3_info["winners"][row_i] if (not nm3_info.get("aborted") and row_i < len(nm3_info.get("winners", []))) else None
        shift_txt = (
            f" | N_m=3 |Δλ|=({nm3_entry['abs_dlam_532_nm']:.2f}, {nm3_entry['abs_dlam_633_nm']:.2f}) nm"
            if nm3_entry
            else ""
        )
        ax_full.set_title(
            f"Winner #{row_i + 1}: Track {rec['track']} #{rec['track_eval_idx']} "
            f"(a={rec['a_nm']}, t={rec['t_nm']}, r={rec['r_nm']} nm | θ={rec['theta_deg']:.2f}°, d={rec['d_nm']:.1f} nm)\n"
            f"Score={rec['Score_2B']:.4f} | R=({rec['R_532']:.3f}, {rec['R_633']:.3f}) | "
            f"Q=({rec['Q_532']:.0f}, {rec['Q_633']:.0f}) | R_bg={rec['R_bg']:.3f}{shift_txt}",
            fontsize=9.3,
            fontweight="bold",
        )
        ax_full.set_xlim(500.0, 660.0)
        ax_full.set_ylim(-0.03, 1.05)
        ax_full.set_xlabel("Wavelength λ (nm)")
        ax_full.set_ylabel("Reflectance / Transmittance")
        ax_full.grid(True, alpha=0.25)
        ax_full.legend(loc="center left", fontsize=7.8, framealpha=0.88)

        # Zoomed 532 nm window
        m1 = (wvs >= 524.0) & (wvs <= 540.0)
        ax_z1.axvline(532.0, color="#2A9D8F", ls="--", lw=1.2)
        ax_z1.plot(wvs[m1], r_tot[m1], color="#1D3557", lw=1.8, label="R (N_m=2)")
        ax_z1.plot(wvs[m1], t_tot[m1], color="#457B9D", lw=1.2, ls=":", label="T (N_m=2)")
        if has_nm3:
            ax_z1.plot(w3[:31], r3[:31], "o-", color="#E63946", ms=3.5, lw=1.1, label="R (N_m=3)")
        ax_z1.set_title(f"532 nm Band (λ={rec['lam_532']:.2f} nm, Q={rec['Q_532']:.0f})", fontsize=9.2)
        ax_z1.set_xlim(524.0, 540.0)
        ax_z1.set_ylim(-0.03, 1.05)
        ax_z1.set_xlabel("λ (nm)")
        ax_z1.grid(True, alpha=0.25)
        ax_z1.legend(loc="lower right", fontsize=7.5)

        # Zoomed 633 nm window
        m2 = (wvs >= 625.0) & (wvs <= 641.0)
        ax_z2.axvline(633.0, color="#E76F51", ls="--", lw=1.2)
        ax_z2.plot(wvs[m2], r_tot[m2], color="#1D3557", lw=1.8, label="R (N_m=2)")
        ax_z2.plot(wvs[m2], t_tot[m2], color="#457B9D", lw=1.2, ls=":", label="T (N_m=2)")
        if has_nm3:
            ax_z2.plot(w3[31:], r3[31:], "o-", color="#E63946", ms=3.5, lw=1.1, label="R (N_m=3)")
        ax_z2.set_title(f"633 nm Band (λ={rec['lam_633']:.2f} nm, Q={rec['Q_633']:.0f})", fontsize=9.2)
        ax_z2.set_xlim(625.0, 641.0)
        ax_z2.set_ylim(-0.03, 1.05)
        ax_z2.set_xlabel("λ (nm)")
        ax_z2.grid(True, alpha=0.25)
        ax_z2.legend(loc="lower right", fontsize=7.5)

    fig2.suptitle("Stage 2B Final Winning Dual-Band Reflection/Notch Spectra (N_m = 2 vs N_m = 3 Verification)", fontsize=12.5, fontweight="bold", y=0.99)
    fig2.savefig(PLOT_WINNERS_PATH, bbox_inches="tight")
    plt.close(fig2)


# ---------------------------------------------------------------------------
# Full Analysis JSON Export
# ---------------------------------------------------------------------------
def build_and_save_analysis(
    wvs: np.ndarray,
    all_records: list[dict],
    winners: list[dict],
    nm3_info: dict,
    wall_bo_s: float,
    wall_nm3_s: float,
    batch_logs: list[dict],
) -> dict:
    conv = [r for r in all_records if r["status"] == "CONVERGED"]
    ranked_all = sorted(conv, key=lambda r: r["Score_2B"], reverse=True)

    def _strip_spec(r: dict) -> dict:
        return {
            k: v
            for k, v in r.items()
            if k not in ("T_RCP", "T_LCP", "R_RCP", "R_LCP", "T_total", "R_total", "cd", "energy_residual", "traceback")
        }

    track_stats = {}
    for tk in ("A", "B"):
        tr = [r for r in all_records if r["track"] == tk]
        tr_conv = [r for r in tr if r["status"] == "CONVERGED"]
        tr_sorted = sorted(tr_conv, key=lambda r: r["Score_2B"], reverse=True)
        tr_micro = [r for r in tr_conv if r["micro_hit"]]
        tr_micro.sort(key=lambda r: abs(r["micro_shift_pct"]))
        best_by_batch = {}
        for b in range(0, N_BO_ITERS + 1):
            sub = [r["Score_2B"] for r in tr_conv if r["batch_idx"] <= b and np.isfinite(r["Score_2B"])]
            best_by_batch[f"batch_{b}"] = float(max(sub)) if sub else float("nan")
        track_stats[tk] = {
            "n_total": len(tr),
            "n_converged": len(tr_conv),
            "seed_score": float(tr[0]["Score_2B"]) if tr else float("nan"),
            "best_score": float(tr_sorted[0]["Score_2B"]) if tr_sorted else float("nan"),
            "best_design": _strip_spec(tr_sorted[0]) if tr_sorted else None,
            "cum_best_by_batch": best_by_batch,
            "n_on_target_2nm_rbg20": sum(
                1 for r in tr_conv
                if abs(r["err_532_nm"]) <= 2.0 and abs(r["err_633_nm"]) <= 2.0 and r["R_bg"] < 0.20
            ),
            "n_micro_rescale_hits": len(tr_micro),
            "micro_rescale_hits": [_strip_spec(r) for r in tr_micro[:10]],
            "top5": [_strip_spec(r) for r in tr_sorted[:5]],
        }

    runtimes = [r["runtime_s"] for r in all_records]
    rams = [r["peak_ram_mb"] for r in all_records]
    overall_winner = winners[0]
    sens = compute_local_sensitivity(
        overall_winner,
        [r for r in all_records if r["track"] == overall_winner["track"]],
    )

    summary = {
        "n_wavelengths": int(len(wvs)),
        "wavelength_min_nm": float(wvs[0]),
        "wavelength_max_nm": float(wvs[-1]),
        "n_total_bo_evals": len(all_records),
        "n_converged": len(conv),
        "n_unconverged": sum(1 for r in all_records if r["status"] == "UNCONVERGED"),
        "n_failed": sum(1 for r in all_records if r["status"] == "FAILED"),
        "max_energy_residual_rcp": float(max(r["max_res"] for r in all_records)),
        "max_energy_residual_lcp": float(max(r["max_res_lcp"] for r in all_records)),
        "max_conservation_err": float(max(r["max_cons"] for r in all_records)),
        "wall_bo_s": float(wall_bo_s),
        "wall_nm3_s": float(wall_nm3_s),
        "per_design_runtime_s": {
            "min": float(np.min(runtimes)),
            "mean": float(np.mean(runtimes)),
            "median": float(np.median(runtimes)),
            "max": float(np.max(runtimes)),
        },
        "peak_ram_mb_max_bo": float(np.max(rams)),
        "batch_logs": batch_logs,
        "tracks": track_stats,
        "top10_overall": [_strip_spec(r) for r in ranked_all[:10]],
        "selected_nm3_winners": [_strip_spec(r) for r in winners],
        "nm3_verification": nm3_info,
        "optimum_sensitivity": sens,
    }
    with open(ANALYSIS_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


# ---------------------------------------------------------------------------
# Self-Test (Non-RCWA Assertions)
# ---------------------------------------------------------------------------
def run_self_test() -> None:
    wvs = build_clustered_wavelength_grid()
    print(f"[Self-Test] Clustered grid OK: N={len(wvs)} pts | range=[{wvs[0]}, {wvs[-1]}] nm")
    w532 = wvs[(wvs >= 524.0) & (wvs <= 540.0)]
    w633 = wvs[(wvs >= 625.0) & (wvs <= 641.0)]
    print(f"  [524, 540]: {len(w532)} pts, max_step={np.max(np.diff(w532)):.4f} nm")
    print(f"  [625, 641]: {len(w633)} pts, max_step={np.max(np.diff(w633)):.4f} nm")

    # Synthetic Lorentzian dual-band test
    r_synth = (
        0.05
        + 0.90 / (1.0 + ((wvs - 532.0) / 1.33) ** 2)   # FWHM=2.66 -> Q~200
        + 0.85 / (1.0 + ((wvs - 633.0) / 1.58) ** 2)   # FWHM=3.16 -> Q~200
    )
    r_synth = np.clip(r_synth, 0.0, 1.0)
    m = compute_stage2b_metrics(wvs, r_synth, 448.0, 124.5, 84.3, 160.0)
    assert abs(m["lam_532"] - 532.0) <= 0.21
    assert abs(m["lam_633"] - 633.0) <= 0.21
    assert m["Q_532"] > 150.0 and m["Q_633"] > 150.0
    assert m["Score_2B"] > 0.70
    assert m["micro_hit"] is True
    print(
        f"[Self-Test] Synthetic metrics OK: lams=({m['lam_532']:.2f}, {m['lam_633']:.2f}), "
        f"Q=({m['Q_532']:.1f}, {m['Q_633']:.1f}), R_bg={m['R_bg']:.4f}, Score_2B={m['Score_2B']:.4f}"
    )

    # Test LHS + GP + Kriging Believer batch proposal
    for tk in ("A", "B"):
        pts = generate_initial_track_points(TRACKS[tk])
        rng = np.random.default_rng(42)
        y_fake = rng.uniform(0.0, 0.5, size=len(pts))
        X_next, metas, kstr = propose_bo_batch(pts, y_fake, TRACKS[tk], batch_size=6, iter_idx=1)
        assert X_next.shape == (6, 2)
        th_lo, th_hi = TRACKS[tk]["theta_bounds"]
        d_lo, d_hi = TRACKS[tk]["d_bounds"]
        assert np.all((X_next[:, 0] >= th_lo) & (X_next[:, 0] <= th_hi))
        assert np.all((X_next[:, 1] >= d_lo) & (X_next[:, 1] <= d_hi))
        print(f"[Self-Test] Track {tk} LHS (12 pts) + GP/KB batch (6 pts) OK | kernel={kstr}")


# ---------------------------------------------------------------------------
# Main Entrypoint
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 2B Pure 2D Twistronics Bayesian Refinement")
    parser.add_argument("--workers", type=int, default=6, help="Parallel workers for N_m=2 BO (default: 6)")
    parser.add_argument("--self-test", action="store_true", help="Run non-RCWA unit tests and exit")
    parser.add_argument("--skip-nm3", action="store_true", help="Skip N_m=3 verification")
    parser.add_argument("--analyze-only", action="store_true", help="Re-run plots and analysis from checkpoints")
    args = parser.parse_args()

    if args.self_test:
        run_self_test()
        return

    wvs = build_clustered_wavelength_grid()
    print(f"Stage 2B Clustered Wavelength Grid: N={len(wvs)} pts | [{wvs[0]:.1f}, {wvs[-1]:.1f}] nm", flush=True)

    all_records = load_bo_checkpoint(NPZ_PATH, wvs)
    if all_records:
        print(f"Loaded {len(all_records)} checkpointed evaluation(s) from {NPZ_PATH}", flush=True)

    prev_analysis = {}
    if ANALYSIS_JSON_PATH.exists():
        with open(ANALYSIS_JSON_PATH, "r", encoding="utf-8") as f:
            prev_analysis = json.load(f)

    batch_logs: list[dict] = []
    t_bo_start = time.perf_counter()
    if not args.analyze_only:
        for tk in ("A", "B"):
            _, logs = run_track_bo(tk, wvs, all_records, workers=args.workers)
            batch_logs.extend(logs)
    wall_bo_s = time.perf_counter() - t_bo_start
    if not batch_logs and prev_analysis.get("batch_logs"):
        batch_logs = prev_analysis["batch_logs"]
    if wall_bo_s < 5.0 and prev_analysis.get("wall_bo_s", 0.0) > 10.0:
        wall_bo_s = float(prev_analysis["wall_bo_s"])

    winners = select_top_winners_for_nm3(all_records, max_winners=3)
    print("\nSelected Top Winners for N_m = 3 Verification:", flush=True)
    for idx_w, w in enumerate(winners):
        print(
            f"  #{idx_w + 1}: Track {w['track']} idx={w['track_eval_idx']} | "
            f"theta={w['theta_deg']:.3f}°, d={w['d_nm']:.2f} nm | "
            f"lams=({w['lam_532']:.2f}, {w['lam_633']:.2f}) nm | "
            f"R=({w['R_532']:.3f}, {w['R_633']:.3f}) | "
            f"Q=({w['Q_532']:.1f}, {w['Q_633']:.1f}) | R_bg={w['R_bg']:.3f} | Score_2B={w['Score_2B']:.4f}",
            flush=True,
        )

    t_nm3_start = time.perf_counter()
    if args.skip_nm3:
        nm3_info = {"probe": None, "aborted": True, "winners": []}
    elif args.analyze_only and NM3_NPZ_PATH.exists():
        d3 = np.load(NM3_NPZ_PATH, allow_pickle=False)
        nm3_info = json.loads(str(d3["meta_json"]))
    else:
        nm3_info = run_nm3_verification(winners)
    wall_nm3_s = time.perf_counter() - t_nm3_start

    generate_plots(wvs, all_records, winners, nm3_info)
    summary = build_and_save_analysis(
        wvs, all_records, winners, nm3_info, wall_bo_s, wall_nm3_s, batch_logs
    )
    print(f"\nStage 2B Complete! Converged={summary['n_converged']}/{summary['n_total_bo_evals']} | "
          f"max_res={summary['max_energy_residual_rcp']:.3e}", flush=True)
    print(f"Saved: {NPZ_PATH}, {CSV_PATH}, {ANALYSIS_JSON_PATH}, {PLOT_LANDSCAPE_PATH}, {PLOT_WINNERS_PATH}", flush=True)


if __name__ == "__main__":
    main()

