"""Targeted long-wavelength extension scan ([643.5, 820.0] nm) on 20 high-confidence
Stage 1 designs (theta_eq in [10, 45] deg) at fixed N_m = 2.

Stitches [512.0, 643.0] nm (301 pts) + [643.5, 820.0] nm (250 pts) = 551 pts
and runs a scale-invariance dual-peak scan for target ratio 633 / 532 = 1.18985.
"""

from __future__ import annotations

import json
import os
import resource
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_lw_ext")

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

from data_generation.parameter_sampler import DesignParams
from stage1_scouting import (
    A_NM,
    EPS_RESOLUTION,
    HOLE_MATERIAL,
    RADIUS_NM,
    RADIUS_NORM,
    SLAB_MATERIAL,
    THICKNESS_NM,
    THICKNESS_NORM,
    simulate_design_exact,
)
from stage1_metrics import ENERGY_RESIDUAL_LIMIT

EXT_WVS = np.linspace(643.5, 820.0, 250, dtype=float)
TARGET_RATIO = 633.0 / 532.0  # 1.189849624...
RATIO_TOL = 0.04              # +-4% -> [1.14226, 1.23744]


def _peak_rss_mb() -> float:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return float(rss) / (1024.0 * 1024.0) if sys.platform == "darwin" else float(rss) / 1024.0


def select_20_designs(stage1_npz: Path) -> tuple[list[int], dict[int, str]]:
    """Select 20 deduplicated designs with theta_eq in [10, 45] deg:
    top 10 strongest ~590 nm peaks + top 10 strongest 638-643 nm rising-edge designs.
    """
    d = np.load(stage1_npz)
    wvs = d["wavelengths_nm"]
    R_tot = 0.5 * (d["R_RCP"] + d["R_LCP"])
    theta = d["theta_deg"]
    theta_eq = np.minimum(theta, 90.0 - theta)

    eligible = [i for i in range(len(theta)) if 10.0 <= theta_eq[i] <= 45.0]
    m_590 = (wvs >= 560.0) & (wvs <= 620.0)
    m_edge = (wvs >= 638.0) & (wvs <= 643.0)

    # Top 10 strongest ~590 nm peak designs
    by_590 = sorted(eligible, key=lambda i: float(np.max(R_tot[i, m_590])), reverse=True)
    top10_590 = by_590[:10]

    # Top 10 deduplicated strongest rising edge at 638-643 nm
    by_edge = sorted(
        [i for i in eligible if i not in top10_590],
        key=lambda i: float(np.max(R_tot[i, m_edge])),
        reverse=True,
    )
    top10_edge = by_edge[:10]

    selected = top10_590 + top10_edge
    tags = {i: "top590" for i in top10_590}
    tags.update({i: "top643edge" for i in top10_edge})
    return selected, tags


def _worker_ext(job: dict) -> dict:
    idx = int(job["stage1_idx"])
    theta_deg = float(job["theta_deg"])
    d_nm = float(job["d_nm"])
    wvs = np.asarray(job["wavelengths_nm"], dtype=float)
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
            N=2,
            slab_material=SLAB_MATERIAL,
            hole_material=HOLE_MATERIAL,
            resolution=EPS_RESOLUTION,
        )
        rt = float(time.perf_counter() - t0)
        ram = _peak_rss_mb()
        t_rcp = np.asarray(res.T_RCP, dtype=float)
        t_lcp = np.asarray(res.T_LCP, dtype=float)
        r_rcp = np.asarray(res.R_RCP, dtype=float)
        r_lcp = np.asarray(res.R_LCP, dtype=float)
        t_tot = 0.5 * (t_rcp + t_lcp)
        r_tot = 0.5 * (r_rcp + r_lcp)
        e_res = np.asarray(res.energy_residual(), dtype=float)
        all_fin = bool(np.all(np.isfinite(t_rcp)) and np.all(np.isfinite(r_rcp)) and np.all(np.isfinite(t_lcp)) and np.all(np.isfinite(r_lcp)))
        max_res = float(np.nanmax(e_res)) if np.any(np.isfinite(e_res)) else float("inf")
        max_cons = float(np.nanmax(np.abs(r_tot + t_tot - 1.0))) if all_fin else float("inf")
        status = "CONVERGED" if (all_fin and max_res < ENERGY_RESIDUAL_LIMIT) else "UNCONVERGED"
        return {
            "stage1_idx": idx,
            "theta_deg": theta_deg,
            "d_nm": d_nm,
            "runtime_s": rt,
            "peak_ram_mb": ram,
            "max_res": max_res,
            "max_cons": max_cons,
            "status": status,
            "error_msg": "" if status == "CONVERGED" else f"max_res={max_res:.3e}",
            "T_RCP": t_rcp,
            "T_LCP": t_lcp,
            "R_RCP": r_rcp,
            "R_LCP": r_lcp,
            "T_total": t_tot,
            "R_total": r_tot,
            "energy_residual": e_res,
        }
    except Exception as exc:
        nan_a = np.full(len(wvs), np.nan, dtype=float)
        return {
            "stage1_idx": idx,
            "theta_deg": theta_deg,
            "d_nm": d_nm,
            "runtime_s": float(time.perf_counter() - t0),
            "peak_ram_mb": _peak_rss_mb(),
            "max_res": float("inf"),
            "max_cons": float("inf"),
            "status": "FAILED",
            "error_msg": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(),
            "T_RCP": nan_a.copy(),
            "T_LCP": nan_a.copy(),
            "R_RCP": nan_a.copy(),
            "R_LCP": nan_a.copy(),
            "T_total": nan_a.copy(),
            "R_total": nan_a.copy(),
            "energy_residual": nan_a.copy(),
        }


def _save_ext_checkpoint(out_npz: Path, selected: list[int], tags: dict[int, str], s1_data, completed: dict[int, dict]) -> None:
    n = len(selected)
    nw = len(EXT_WVS)
    done = np.zeros(n, dtype=bool)
    th = np.array([float(s1_data["theta_deg"][i]) for i in selected], dtype=float)
    th_eq = np.minimum(th, 90.0 - th)
    d_arr = np.array([float(s1_data["d_nm"][i]) for i in selected], dtype=float)
    tag_arr = np.array([tags[i] for i in selected], dtype=str)

    rt = np.full(n, np.nan)
    ram = np.full(n, np.nan)
    mres = np.full(n, np.nan)
    mcons = np.full(n, np.nan)
    st = np.full(n, "PENDING", dtype=object)
    err = np.full(n, "", dtype=object)

    T_RCP = np.full((n, nw), np.nan)
    T_LCP = np.full((n, nw), np.nan)
    R_RCP = np.full((n, nw), np.nan)
    R_LCP = np.full((n, nw), np.nan)
    T_tot = np.full((n, nw), np.nan)
    R_tot = np.full((n, nw), np.nan)
    eres = np.full((n, nw), np.nan)

    for k, s1_idx in enumerate(selected):
        if s1_idx in completed:
            c = completed[s1_idx]
            done[k] = True
            rt[k] = c["runtime_s"]
            ram[k] = c["peak_ram_mb"]
            mres[k] = c["max_res"]
            mcons[k] = c["max_cons"]
            st[k] = c["status"]
            err[k] = c["error_msg"]
            T_RCP[k] = c["T_RCP"]
            T_LCP[k] = c["T_LCP"]
            R_RCP[k] = c["R_RCP"]
            R_LCP[k] = c["R_LCP"]
            T_tot[k] = c["T_total"]
            R_tot[k] = c["R_total"]
            eres[k] = c["energy_residual"]

    tmp = out_npz.with_name(out_npz.stem + ".tmp.npz")
    np.savez_compressed(
        tmp,
        stage1_idx=np.array(selected, dtype=int),
        selection_group=tag_arr,
        theta_deg=th,
        theta_eq_deg=th_eq,
        d_nm=d_arr,
        N_m=np.full(n, 2, dtype=int),
        wavelengths_nm=EXT_WVS,
        completed=done,
        runtime_s=rt,
        peak_ram_mb=ram,
        max_res=mres,
        max_cons=mcons,
        status=st.astype(str),
        error_msg=err.astype(str),
        T_RCP=T_RCP,
        T_LCP=T_LCP,
        R_RCP=R_RCP,
        R_LCP=R_LCP,
        T_total=T_tot,
        R_total=R_tot,
        energy_residual=eres,
    )
    os.replace(tmp, out_npz)


def approx_q(w: np.ndarray, y: np.ndarray, pidx: int) -> tuple[float, float]:
    peak_y = float(y[pidx])
    half = 0.5 * peak_y
    l = pidx
    while l > 0 and y[l] > half:
        l -= 1
    if y[l] > half:
        return float("nan"), float("nan")
    lam_l = w[l] + (half - y[l]) / (y[l + 1] - y[l]) * (w[l + 1] - w[l])
    r = pidx
    while r < len(w) - 1 and y[r] > half:
        r += 1
    if y[r] > half:
        return float("nan"), float("nan")
    lam_r = w[r - 1] + (half - y[r - 1]) / (y[r] - y[r - 1]) * (w[r] - w[r - 1])
    fwhm = float(lam_r - lam_l)
    return (float(w[pidx] / fwhm) if fwhm > 0 else float("nan")), fwhm


def run_all(workers: int = 6) -> None:
    s1_path = RESULTS_DIR / "stage1_scouting_results.npz"
    out_npz = RESULTS_DIR / "stage1_longwave_ext.npz"
    s1 = np.load(s1_path)

    selected, tags = select_20_designs(s1_path)
    print("=== Selected 20 High-Confidence Designs (theta_eq in [10, 45] deg) ===", flush=True)
    for k, i in enumerate(selected, 1):
        th = float(s1["theta_deg"][i])
        th_eq = min(th, 90.0 - th)
        d_val = float(s1["d_nm"][i])
        R = 0.5 * (s1["R_RCP"][i] + s1["R_LCP"][i])
        w = s1["wavelengths_nm"]
        r590 = float(np.max(R[(w >= 560) & (w <= 620)]))
        r643 = float(np.max(R[(w >= 638) & (w <= 643)]))
        print(f"  {k:02d}. idx={i:02d} [{tags[i]:<10}] theta={th:6.2f}° (theta_eq={th_eq:5.2f}°) d={d_val:6.2f} nm | maxR_590={r590:.3f}, maxR_643={r643:.3f}", flush=True)

    # Load existing checkpoint if any
    completed: dict[int, dict] = {}
    if out_npz.exists():
        old = np.load(out_npz)
        if np.array_equal(old["stage1_idx"], np.array(selected, dtype=int)):
            for k in np.where(old["completed"])[0]:
                idx = int(old["stage1_idx"][k])
                completed[idx] = {
                    "stage1_idx": idx,
                    "theta_deg": float(old["theta_deg"][k]),
                    "d_nm": float(old["d_nm"][k]),
                    "runtime_s": float(old["runtime_s"][k]),
                    "peak_ram_mb": float(old["peak_ram_mb"][k]),
                    "max_res": float(old["max_res"][k]),
                    "max_cons": float(old["max_cons"][k]),
                    "status": str(old["status"][k]),
                    "error_msg": str(old["error_msg"][k]),
                    "T_RCP": old["T_RCP"][k],
                    "T_LCP": old["T_LCP"][k],
                    "R_RCP": old["R_RCP"][k],
                    "R_LCP": old["R_LCP"][k],
                    "T_total": old["T_total"][k],
                    "R_total": old["R_total"][k],
                    "energy_residual": old["energy_residual"][k],
                }

    pending = [i for i in selected if i not in completed]
    print(f"\n=== Running Long-Wave Extension ([643.5, 820.0] nm, 250 pts, N_m=2) | workers={workers} | remaining={len(pending)}/20 ===", flush=True)
    t0_all = time.perf_counter()
    since_ckpt = 0

    if pending:
        jobs = [
            {
                "stage1_idx": i,
                "theta_deg": float(s1["theta_deg"][i]),
                "d_nm": float(s1["d_nm"][i]),
                "wavelengths_nm": EXT_WVS,
            }
            for i in pending
        ]
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futs = {pool.submit(_worker_ext, j): j["stage1_idx"] for j in jobs}
            for fut in as_completed(futs):
                rec = fut.result()
                completed[rec["stage1_idx"]] = rec
                since_ckpt += 1
                n_done = len(completed)
                elapsed = time.perf_counter() - t0_all
                print(
                    f"  [{n_done:02d}/20] idx={rec['stage1_idx']:02d} theta={rec['theta_deg']:6.2f}° d={rec['d_nm']:6.2f} nm "
                    f"| t={rec['runtime_s']:5.1f}s | max_res={rec['max_res']:.2e} | status={rec['status']} | wall={elapsed/60:.1f}m",
                    flush=True,
                )
                if since_ckpt >= 4 or n_done == len(selected):
                    _save_ext_checkpoint(out_npz, selected, tags, s1, completed)
                    since_ckpt = 0
                    print(f"    -> Checkpointed {n_done}/20 to {out_npz.name}", flush=True)
    else:
        _save_ext_checkpoint(out_npz, selected, tags, s1, completed)

    wall_s = float(time.perf_counter() - t0_all)
    print(f"Long-wave simulation complete in {wall_s/60.0:.2f} min.\n", flush=True)

    # --- Step 3: Stitch & Scale-Invariance Dual-Peak Scan ---
    ext = np.load(out_npz)
    w_s1 = s1["wavelengths_nm"]
    w_ext = ext["wavelengths_nm"]
    w_full = np.concatenate([w_s1, w_ext])  # 551 pts: [512.0, 820.0] nm
    assert len(w_full) == 551 and np.all(np.diff(w_full) > 0)

    all_pairs = []
    matching_pairs = []
    per_design_peaks = []
    stitched_R = {}

    for k, s1_idx in enumerate(selected):
        r_s1 = 0.5 * (s1["R_RCP"][s1_idx] + s1["R_LCP"][s1_idx])
        r_ext = ext["R_total"][k]
        r_full = np.concatenate([r_s1, r_ext])
        stitched_R[s1_idx] = r_full

        th = float(ext["theta_deg"][k])
        th_eq = float(ext["theta_eq_deg"][k])
        d_val = float(ext["d_nm"][k])

        pks, _ = find_peaks(r_full, height=0.45, prominence=0.20, distance=4)
        pk_info = []
        for p in pks:
            q, fwhm = approx_q(w_full, r_full, int(p))
            pk_info.append({
                "lam": float(w_full[p]),
                "R": float(r_full[p]),
                "Q": q,
                "fwhm": fwhm,
            })
        per_design_peaks.append({
            "stage1_idx": s1_idx,
            "group": tags[s1_idx],
            "theta": th,
            "theta_eq": th_eq,
            "d_nm": d_val,
            "max_res_ext": float(ext["max_res"][k]),
            "status_ext": str(ext["status"][k]),
            "n_peaks": len(pks),
            "peaks": pk_info,
        })

        for a_i in range(len(pks)):
            for b_i in range(a_i + 1, len(pks)):
                p1, p2 = int(pks[a_i]), int(pks[b_i])
                lam1, lam2 = float(w_full[p1]), float(w_full[p2])
                r1, r2 = float(r_full[p1]), float(r_full[p2])
                q1, fwhm1 = approx_q(w_full, r_full, p1)
                q2, fwhm2 = approx_q(w_full, r_full, p2)
                ratio = lam2 / lam1
                ratio_err_pct = 100.0 * (ratio - TARGET_RATIO) / TARGET_RATIO
                s = 532.0 / lam1
                lam2_sc = s * lam2
                lam2_err = lam2_sc - 633.0
                # Out-of-band R_bg evaluated over the scaled filter window [512/s, 643/s] excluding +-15/s nm around lam1 and lam2
                w_band = (w_full >= 512.0 / s) & (w_full <= 643.0 / s)
                w_p1 = (w_full >= lam1 - 15.0 / s) & (w_full <= lam1 + 15.0 / s)
                w_p2 = (w_full >= lam2 - 15.0 / s) & (w_full <= lam2 + 15.0 / s)
                w_bg = w_band & (~(w_p1 | w_p2))
                r_bg = float(np.mean(r_full[w_bg])) if np.any(w_bg) else float(np.mean(r_full[~(w_p1 | w_p2)]))

                entry = {
                    "stage1_idx": s1_idx,
                    "group": tags[s1_idx],
                    "theta": th,
                    "theta_eq": th_eq,
                    "d_nm": d_val,
                    "lam1": lam1,
                    "R1": r1,
                    "Q1": q1,
                    "fwhm1": fwhm1,
                    "lam2": lam2,
                    "R2": r2,
                    "Q2": q2,
                    "fwhm2": fwhm2,
                    "ratio": ratio,
                    "ratio_err_pct": ratio_err_pct,
                    "abs_ratio_err_pct": abs(ratio_err_pct),
                    "R_bg": r_bg,
                    "s": s,
                    "lam2_scaled": lam2_sc,
                    "lam2_err_nm": lam2_err,
                    "a_scaled": s * A_NM,
                    "t_scaled": s * THICKNESS_NM,
                    "r_scaled": s * RADIUS_NM,
                    "d_scaled": s * d_val,
                    "in_4pct_window": bool(abs(ratio - TARGET_RATIO) / TARGET_RATIO <= RATIO_TOL),
                }
                all_pairs.append(entry)
                if entry["in_4pct_window"]:
                    matching_pairs.append(entry)

    # Sort all_pairs by closeness to target ratio (and matching_pairs similarly)
    all_pairs_closest = sorted(all_pairs, key=lambda x: (x["abs_ratio_err_pct"], -(x["R1"] + x["R2"]) + x["R_bg"]))
    matching_sorted = sorted(matching_pairs, key=lambda x: (x["abs_ratio_err_pct"], -(0.5 * (x["R1"] + x["R2"]) - 0.6 * x["R_bg"])))

    # Pick top 10 closest pairs (use matching_sorted first; if < 10, pad with all_pairs_closest)
    top10_pairs = matching_sorted[:10] if len(matching_sorted) >= 10 else all_pairs_closest[:10]

    ratios_all = [p["ratio"] for p in all_pairs]
    summary = {
        "wall_time_s": wall_s,
        "n_designs": len(selected),
        "converged_count": int(np.sum(ext["status"] == "CONVERGED")),
        "max_energy_residual": float(np.max(ext["max_res"])),
        "max_conservation_err": float(np.max(ext["max_cons"])),
        "total_pairs_detected": len(all_pairs),
        "matching_pairs_within_4pct": len(matching_pairs),
        "ratio_distribution": {
            "min": float(np.min(ratios_all)) if ratios_all else float("nan"),
            "p25": float(np.percentile(ratios_all, 25)) if ratios_all else float("nan"),
            "median": float(np.median(ratios_all)) if ratios_all else float("nan"),
            "p75": float(np.percentile(ratios_all, 75)) if ratios_all else float("nan"),
            "max": float(np.max(ratios_all)) if ratios_all else float("nan"),
        },
        "per_design_peaks": per_design_peaks,
        "top10_closest_pairs": top10_pairs,
        "all_matching_pairs": matching_sorted,
    }
    with open(RESULTS_DIR / "longwave_ext_analysis.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # Print summary to stdout
    print("=== Long-Wave Extension Summary ===")
    print(f"Converged: {summary['converged_count']}/20 | max_res={summary['max_energy_residual']:.3e} | max|R+T-1|={summary['max_conservation_err']:.3e}")
    print(f"Total peak pairs: {len(all_pairs)} | Matching +-4% of 1.18985: {len(matching_pairs)}")
    print("All-pair ratio dist:", json.dumps(summary["ratio_distribution"], indent=2))
    print("\nTop-10 Closest Pairs:")
    for rank, p in enumerate(top10_pairs, 1):
        print(
            f"#{rank:02d} idx={p['stage1_idx']:02d} th_eq={p['theta_eq']:5.2f}° d={p['d_nm']:6.2f} | "
            f"({p['lam1']:6.2f}, R={p['R1']:.3f}, Q={p['Q1']:5.1f}) & ({p['lam2']:6.2f}, R={p['R2']:.3f}, Q={p['Q2']:5.1f}) | "
            f"ratio={p['ratio']:.4f} ({p['ratio_err_pct']:+.2f}%) | Rbg={p['R_bg']:.3f} | "
            f"s={p['s']:.4f} -> lam2'={p['lam2_scaled']:.2f} ({p['lam2_err_nm']:+.2f}nm) | a'={p['a_scaled']:.1f}, d'={p['d_scaled']:.1f}"
        )

    # --- Diagnostic Plot: Top 6 unique designs stitched [512, 820] nm spectra ---
    seen = set()
    plot_items = []
    for p in top10_pairs:
        if p["stage1_idx"] not in seen:
            seen.add(p["stage1_idx"])
            plot_items.append(p)
        if len(plot_items) >= 6:
            break
    # Fallback if fewer than 6 designs had pairs
    if len(plot_items) < 6:
        for d_info in per_design_peaks:
            if d_info["stage1_idx"] not in seen:
                seen.add(d_info["stage1_idx"])
                plot_items.append({"stage1_idx": d_info["stage1_idx"], "theta_eq": d_info["theta_eq"], "d_nm": d_info["d_nm"], "no_pair": True})
            if len(plot_items) >= 6:
                break

    fig, axes = plt.subplots(2, 3, figsize=(16, 8), sharex=True, sharey=True)
    for ax, item in zip(axes.flat, plot_items):
        s1_i = item["stage1_idx"]
        r_full = stitched_R[s1_i]
        ax.plot(w_full, r_full, "k-", lw=1.35, label="Stitched $R_{total}(\\lambda)$")
        ax.axvline(643.0, color="gray", ls=":", lw=1.1, label="Stitch (643 nm)")
        if not item.get("no_pair"):
            ax.plot(item["lam1"], item["R1"], "go", ms=7, label=f"λ₁={item['lam1']:.1f} (R={item['R1']:.2f}, Q={item['Q1']:.0f})")
            ax.plot(item["lam2"], item["R2"], "ro", ms=7, label=f"λ₂={item['lam2']:.1f} (R={item['R2']:.2f}, Q={item['Q2']:.0f})")
            ax.axvline(item["lam1"] * TARGET_RATIO, color="red", ls="--", alpha=0.55, lw=1.0, label=f"1.19×λ₁ ({item['lam1']*TARGET_RATIO:.1f})")
            ax.set_title(
                f"idx={s1_i} | θ_eq={item['theta_eq']:.1f}°, d={item['d_nm']:.1f} nm\n"
                f"ratio={item['ratio']:.4f} (err {item['lam2_err_nm']:+.1f} nm) | a'={item['a_scaled']:.1f} nm",
                fontsize=9.5,
            )
        else:
            ax.set_title(f"idx={s1_i} | θ_eq={item['theta_eq']:.1f}°, d={item['d_nm']:.1f} nm", fontsize=9.5)
        ax.set_ylim(0, 1.05)
        ax.set_xlim(512, 820)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=7.2, loc="upper right")

    for ax in axes[1, :]:
        ax.set_xlabel("Unscaled Wavelength λ (nm) [at a = 500 nm]")
    for ax in axes[:, 0]:
        ax.set_ylabel("Unpolarized Reflection $R_{total}$")
    fig.suptitle("Long-Wavelength Extension ([512, 820] nm, N_m = 2): Top-6 Dual-Peak Candidates", fontsize=12.5, y=1.01)
    plt.tight_layout()
    fig.savefig(RESULTS_DIR / "longwave_ext_spectra.png", dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved plot to {RESULTS_DIR / 'longwave_ext_spectra.png'}")


if __name__ == "__main__":
    run_all(workers=6)

