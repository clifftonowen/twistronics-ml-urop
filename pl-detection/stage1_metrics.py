"""Stage 1 metrics, wavelength grid, and basin-selection utilities.

Implements Phase 0 fixes (spectral resolution, vectorized target_spectrum,
quadratic wmse), Phase 3 Tier 1 Relaxed Basin Metric, and Phase 4 Greedy
Dispersion Top-K Basin Selection + Stage 2 bounding boxes.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np


WAVELENGTH_MIN_NM: float = 512.0
WAVELENGTH_MAX_NM: float = 643.0
N_WAVELENGTHS: int = 301  # Uniform spacing: 131.0 / 300 = 0.436667 nm (>= 300 pts)

TARGET_CENTERS_NM: tuple[float, float] = (532.0, 633.0)
RELAXED_HALF_WIDTH_NM: float = 15.0
PROXIMITY_SIGMA_NM: float = 7.5
BG_PENALTY_BETA: float = 0.6

D_MIN_NM: float = 200.0
D_MAX_NM: float = 400.0
ENERGY_RESIDUAL_LIMIT: float = 1e-3


# ---------------------------------------------------------------------------
# Phase 0 — Fix 1: Wavelength Grid Resolution
# ---------------------------------------------------------------------------
def build_wavelength_grid(
    lam_min: float = WAVELENGTH_MIN_NM,
    lam_max: float = WAVELENGTH_MAX_NM,
    n_points: int = N_WAVELENGTHS,
) -> np.ndarray:
    """Return a uniform wavelength grid spanning [512.0, 643.0] nm (>= 300 pts)."""
    if n_points < 300:
        raise ValueError(f"n_points must be >= 300 to avoid aliasing; got {n_points}")
    return np.linspace(lam_min, lam_max, n_points, dtype=float)


# ---------------------------------------------------------------------------
# Phase 0 — Fix 2: target_spectrum() Vectorization
# ---------------------------------------------------------------------------
def target_spectrum(
    wvs: Sequence[float] | np.ndarray,
    centers: Sequence[float],
    tolerance: float,
) -> np.ndarray:
    """Return a 1D binary float array of shape (len(wvs),) for target passbands."""
    wvs_arr = np.asarray(wvs, dtype=float)
    if len(centers) == 0:
        return np.zeros_like(wvs_arr, dtype=float)
    return np.any(
        [np.abs(wvs_arr - float(c)) <= float(tolerance) for c in centers],
        axis=0,
    ).astype(float)


# ---------------------------------------------------------------------------
# Phase 0 — Fix 3: wmse() Quadratic Error Formulation
# ---------------------------------------------------------------------------
def wmse(
    T_total: Sequence[float] | np.ndarray,
    T_ideal: Sequence[float] | np.ndarray,
    weights: Sequence[float] | np.ndarray | None = None,
) -> float:
    """Compute weighted mean squared error with squared residuals."""
    t_arr = np.asarray(T_total, dtype=float)
    ideal_arr = np.asarray(T_ideal, dtype=float)
    if t_arr.shape != ideal_arr.shape:
        raise ValueError(f"Shape mismatch: T_total {t_arr.shape} vs T_ideal {ideal_arr.shape}")
    if weights is None:
        w_arr = np.ones_like(t_arr, dtype=float)
    else:
        w_arr = np.asarray(weights, dtype=float)
        if w_arr.shape != t_arr.shape:
            raise ValueError(f"Shape mismatch: weights {w_arr.shape} vs T_total {t_arr.shape}")
    return float(np.sum(w_arr * ((t_arr - ideal_arr) ** 2)) / np.sum(w_arr))


def wmse_for_spectra(
    res_list: Sequence,
    centers: Sequence[float],
    tolerance: float,
    passband_weight: float = 10.0,
) -> list[float]:
    """Compute fixed quadratic WMSE over a list of SpectrumResult objects."""
    if not res_list:
        return []
    wvs = np.asarray(res_list[0].wavelengths_nm, dtype=float)
    ideal = target_spectrum(wvs, centers, tolerance)
    weights = np.where(ideal > 0.5, float(passband_weight), 1.0)
    losses = []
    for res in res_list:
        t_total = 0.5 * (np.asarray(res.T_RCP, dtype=float) + np.asarray(res.T_LCP, dtype=float))
        losses.append(wmse(t_total, ideal, weights=weights))
    return losses


# ---------------------------------------------------------------------------
# Phase 3 — Tier 1 Relaxed Basin Metric
# ---------------------------------------------------------------------------
def _window_peak(
    wvs: np.ndarray,
    T_total: np.ndarray,
    mask: np.ndarray,
    center_nm: float,
) -> tuple[float, float]:
    """Return (T_peak, lambda_peak) inside mask, breaking exact ties by proximity."""
    sub_w = wvs[mask]
    sub_t = T_total[mask]
    t_max = float(np.max(sub_t))
    tie_indices = np.where(np.isclose(sub_t, t_max, rtol=0.0, atol=1e-12))[0]
    best_local = tie_indices[int(np.argmin(np.abs(sub_w[tie_indices] - center_nm)))]
    return t_max, float(sub_w[best_local])


def compute_tier1_metrics(
    wavelengths_nm: np.ndarray,
    T_total: np.ndarray,
    delta_lambda: float = RELAXED_HALF_WIDTH_NM,
    sigma: float = PROXIMITY_SIGMA_NM,
    beta: float = BG_PENALTY_BETA,
) -> dict[str, float]:
    """Evaluate Tier 1 Relaxed Basin Metric for a single unpolarized transmission spectrum."""
    wvs = np.asarray(wavelengths_nm, dtype=float)
    t = np.asarray(T_total, dtype=float)

    w_532 = (wvs >= 532.0 - delta_lambda) & (wvs <= 532.0 + delta_lambda)
    w_633 = (wvs >= 633.0 - delta_lambda) & (wvs <= 633.0 + delta_lambda)
    w_bg = (wvs >= 512.0) & (wvs <= 643.0) & (~(w_532 | w_633))

    if not np.any(w_532) or not np.any(w_633) or not np.any(w_bg):
        raise ValueError("Spectral grid does not cover W_532, W_633, and W_bg.")

    t_peak_532, lam_peak_532 = _window_peak(wvs, t, w_532, 532.0)
    t_peak_633, lam_peak_633 = _window_peak(wvs, t, w_633, 633.0)

    p_532 = float(np.exp(-(((lam_peak_532 - 532.0) / sigma) ** 2)))
    p_633 = float(np.exp(-(((lam_peak_633 - 633.0) / sigma) ** 2)))
    t_bg = float(np.mean(t[w_bg]))

    g_dual = float(min(t_peak_532, t_peak_633) / (max(t_peak_532, t_peak_633) + 1e-6))
    score_tier1 = float(
        (0.5 * (t_peak_532 * p_532 + t_peak_633 * p_633) - beta * t_bg)
        * (0.5 + 0.5 * g_dual)
    )

    return {
        "T_peak_532": t_peak_532,
        "lambda_peak_532": lam_peak_532,
        "p_532": p_532,
        "T_peak_633": t_peak_633,
        "lambda_peak_633": lam_peak_633,
        "p_633": p_633,
        "T_bg": t_bg,
        "G_dual": g_dual,
        "Score_Tier1": score_tier1,
    }


def verify_tier1_sanity_checks(wvs: np.ndarray | None = None) -> dict[str, float]:
    """Verify the spec's Ideal Dual-Band Filter (0.970) and Flat Broadband Plate (0.400)."""
    if wvs is None:
        # Use exact integer-aligned grid for analytical check + also check actual sweep grid
        wvs = np.linspace(512.0, 643.0, 131 * 3 + 1)

    # 1. Ideal Dual-Band Filter: T=1.0 at 532 & 633 nm, T=0.05 elsewhere
    t_ideal = np.full_like(wvs, 0.05, dtype=float)
    idx_532 = int(np.argmin(np.abs(wvs - 532.0)))
    idx_633 = int(np.argmin(np.abs(wvs - 633.0)))
    t_ideal[idx_532] = 1.0
    t_ideal[idx_633] = 1.0
    m_ideal = compute_tier1_metrics(wvs, t_ideal)

    # 2. Flat Broadband Transmissive Plate: T=1.0 across all lambda
    t_flat = np.ones_like(wvs, dtype=float)
    m_flat = compute_tier1_metrics(wvs, t_flat)

    assert np.isclose(m_ideal["Score_Tier1"], 0.970, atol=2e-3), (
        f"Ideal filter score expected ~0.970, got {m_ideal['Score_Tier1']:.6f}"
    )
    assert np.isclose(m_flat["Score_Tier1"], 0.400, atol=2e-3), (
        f"Flat broadband score expected ~0.400, got {m_flat['Score_Tier1']:.6f}"
    )
    assert m_ideal["Score_Tier1"] > m_flat["Score_Tier1"]
    return {
        "ideal_score": m_ideal["Score_Tier1"],
        "flat_broadband_score": m_flat["Score_Tier1"],
    }


# ---------------------------------------------------------------------------
# Phase 4 — Greedy Dispersion Basin Selection & Stage 2 Bounding Boxes
# ---------------------------------------------------------------------------
def normalized_distance(
    theta1: float,
    d1: float,
    theta2: float,
    d2: float,
    theta_min: float = 0.0,
    theta_max: float = 90.0,
    d_min: float = D_MIN_NM,
    d_max: float = D_MAX_NM,
) -> float:
    """Normalized Euclidean distance D_norm in unit [0, 1]^2 parameter space."""
    u1 = (theta1 - theta_min) / (theta_max - theta_min)
    u2 = (theta2 - theta_min) / (theta_max - theta_min)
    v1 = (d1 - d_min) / (d_max - d_min)
    v2 = (d2 - d_min) / (d_max - d_min)
    return float(np.hypot(u1 - u2, v1 - v2))


def select_top_k_basins(
    records: list[dict],
    k: int = 3,
    min_sep: float = 0.20,
    theta_min: float = 0.0,
    theta_max: float = 90.0,
    d_min: float = D_MIN_NM,
    d_max: float = D_MAX_NM,
    box_half_theta: float = 7.55,
    box_half_d: float = 16.77,
) -> list[dict]:
    """Greedy Dispersion Selection for K spatially separated basin centers."""
    converged = [
        r for r in records
        if r.get("status") == "CONVERGED"
        and np.isfinite(r.get("Score_Tier1", np.nan))
        and r.get("max_res", np.inf) <= ENERGY_RESIDUAL_LIMIT
    ]
    ranked = sorted(converged, key=lambda r: float(r["Score_Tier1"]), reverse=True)

    selected: list[dict] = []
    for cand in ranked:
        if len(selected) >= k:
            break
        if not selected:
            min_d = np.nan
            ok = True
        else:
            dists = [
                normalized_distance(
                    cand["theta_deg"], cand["d_nm"],
                    prev["theta_deg"], prev["d_nm"],
                    theta_min=theta_min, theta_max=theta_max,
                    d_min=d_min, d_max=d_max,
                )
                for prev in selected
            ]
            min_d = float(min(dists))
            ok = min_d >= min_sep

        if ok:
            tc = float(cand["theta_deg"])
            dc = float(cand["d_nm"])
            entry = dict(cand)
            entry["basin_id"] = f"Basin-{len(selected) + 1}"
            entry["min_separation_D_norm"] = min_d
            entry["proposed_theta_min"] = max(theta_min, tc - box_half_theta)
            entry["proposed_theta_max"] = min(theta_max, tc + box_half_theta)
            entry["proposed_d_min"] = max(d_min, dc - box_half_d)
            entry["proposed_d_max"] = min(d_max, dc + box_half_d)
            entry["low_confidence_angle_flag"] = bool(tc <= 10.0 or tc >= 80.0)
            selected.append(entry)

    return selected


# ---------------------------------------------------------------------------
# Phase 0 Unit Verification Suite
# ---------------------------------------------------------------------------
def run_phase0_assertions() -> dict[str, object]:
    """Run all three mandatory Phase 0 pre-flight verification assertions."""
    # Fix 1: Wavelength grid resolution
    wvs = build_wavelength_grid()
    n_532 = int(np.sum((wvs >= 530.0) & (wvs <= 534.0)))
    n_633 = int(np.sum((wvs >= 631.0) & (wvs <= 635.0)))
    assert len(wvs) >= 300
    assert np.isclose(wvs[0], 512.0) and np.isclose(wvs[-1], 643.0)
    assert n_532 >= 5, f"Expected >=5 points in [530, 534], got {n_532}"
    assert n_633 >= 5, f"Expected >=5 points in [631, 635], got {n_633}"

    # Fix 2: target_spectrum() vectorization
    res = target_spectrum(np.linspace(500, 700, 350), [532.0, 633.0], 2.0)
    assert res.shape == (350,), f"Expected shape (350,), got {res.shape}"
    assert set(np.unique(res)).issubset({0.0, 1.0})

    # Fix 3: wmse() quadratic error formulation
    val = wmse(np.array([0.5, 1.5]), np.array([1.0, 1.0]))
    assert np.isclose(val, 0.25, atol=1e-12), f"Expected 0.25, got {val}"
    assert val != 0.0

    return {
        "fix1_n_points": int(len(wvs)),
        "fix1_spacing_nm": float(wvs[1] - wvs[0]),
        "fix1_pts_530_534": n_532,
        "fix1_pts_631_635": n_633,
        "fix2_shape": res.shape,
        "fix3_wmse_val": val,
    }


if __name__ == "__main__":
    summary = run_phase0_assertions()
    print("Phase 0 assertions PASSED:", summary)
    tier1_sanity = verify_tier1_sanity_checks(build_wavelength_grid())
    print("Phase 3 Tier 1 sanity checks PASSED:", tier1_sanity)

