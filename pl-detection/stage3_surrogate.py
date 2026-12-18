"""Stage 3: Full-Spectrum Surrogate Modeling & 4D Transfer-Learning Benchmark.

Zero new RCWA4D simulations. Operates strictly on saved datasets in
`pl-detection/results/`:
  - stage1_scouting_results.npz   (80 designs, a=500, t=145, r=175 nm, [512, 643] nm)
  - stage1_longwave_ext.npz       (20 designs extended to [643.5, 820.0] nm)
  - stage2a_4d_scouting.npz       (60 designs, 4D LHS at a=1.0, f_tilde in [0.60, 0.90])
  - stage2b_bo_results.npz        (72 designs: 36 Track A + 36 Track B on 264-pt grid)

Reuses `compute_stage2b_metrics`, `compute_fwhm_q_lambda`,
`_find_strongest_peak_in_window`, `wavelength_bin_weights`, and `fit_track_gp`
verbatim from `pl-detection/stage2b_bo.py`.
"""

from __future__ import annotations

import copy
import json
import math
import os
import sys
import time
import warnings
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_stage3")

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
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.metrics import r2_score

from stage2b_bo import (
    TARGET_LAM_532,
    TARGET_LAM_633,
    TRACKS,
    _normalize_xy,
    compute_stage2b_metrics,
    fit_track_gp,
)

# ---------------------------------------------------------------------------
# Paths & Constants
# ---------------------------------------------------------------------------
S1_PATH = RESULTS_DIR / "stage1_scouting_results.npz"
S1_EXT_PATH = RESULTS_DIR / "stage1_longwave_ext.npz"
S2A_PATH = RESULTS_DIR / "stage2a_4d_scouting.npz"
S2B_PATH = RESULTS_DIR / "stage2b_bo_results.npz"

PRETRAIN_CKPT_PATH = RESULTS_DIR / "stage3_pretrained_4d.pt"
METRICS_JSON_PATH = RESULTS_DIR / "stage3_metrics.json"
PLOT_SPECTRA_PATH = RESULTS_DIR / "stage3_cv_spectra_comparison.png"
PLOT_LC_PARITY_PATH = RESULTS_DIR / "stage3_learning_curve_and_parity.png"
PLOT_DENSE_MAP_PATH = RESULTS_DIR / "stage3_dense_tunability_map.png"

RCWA_S_PER_DESIGN = 113.8  # Mean Stage 2B N_m=2 runtime per 264-pt design
TARGET_WIN_532_FINE = (524.0, 540.0)
TARGET_WIN_633_FINE = (625.0, 641.0)
TARGET_WIN_WEIGHT = 3.0

SEED = 42
F_CENTER = 0.78
F_SCALE = 0.12
N_FOURIER_FREQS = 32
FOURIER_F_MIN = 0.5
FOURIER_F_MAX = 160.0
HIDDEN_DIM = 128
N_FILM_BLOCKS = 3


def seed_everything(seed: int = SEED) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


# ---------------------------------------------------------------------------
# 1. Unified Dimensionless Dataset Builder
# ---------------------------------------------------------------------------
@dataclass
class DesignRecord:
    source: str
    design_id: str
    geom_4d: np.ndarray        # [theta_eq_deg, d_over_a, t_over_a, r_over_a]
    theta_raw_deg: float
    a_nm: float
    d_nm: float
    t_nm: float
    r_nm: float
    f_tilde: np.ndarray        # (L,) native dimensionless frequencies a / lambda
    r_total: np.ndarray        # (L,) 0.5 * (R_RCP + R_LCP) in [0, 1]
    wavelengths_nm: np.ndarray | None = None
    track_eval_idx: int = -1
    score_2b: float = float("nan")
    metrics: dict | None = None


def fold_theta_c4(theta_deg: np.ndarray | float) -> np.ndarray | float:
    return np.minimum(theta_deg, 90.0 - theta_deg)


def build_unified_datasets() -> dict:
    """Load Stage 1 (+ longwave ext), Stage 2A, and Stage 2B into unified
    dimensionless 5D representation [theta_eq, d/a, t/a, r/a] + f_tilde -> R_total.
    Zero spectral interpolation.
    """
    s1 = np.load(S1_PATH, allow_pickle=True)
    s1e = np.load(S1_EXT_PATH, allow_pickle=True)
    s2a = np.load(S2A_PATH, allow_pickle=True)
    s2b = np.load(S2B_PATH, allow_pickle=True)

    # Map Stage 1 longwave extensions by stage1_idx
    ext_map: dict[int, int] = {int(s1_idx): j for j, s1_idx in enumerate(s1e["stage1_idx"])}
    s1_wvs = np.asarray(s1["wavelengths_nm"], dtype=np.float64)
    s1e_wvs = np.asarray(s1e["wavelengths_nm"], dtype=np.float64)

    pretrain_records: list[DesignRecord] = []
    n_s1_stitched = 0
    n_s1_low_twist = 0

    # --- Stage 1 (80 unique designs, a=500, t=145, r=175 nm) ---
    a1, t1, r1 = 500.0, 145.0, 175.0
    for i in range(len(s1["theta_deg"])):
        th_raw = float(s1["theta_deg"][i])
        th_eq = float(fold_theta_c4(th_raw))
        d_nm = float(s1["d_nm"][i])
        if th_eq < 10.0:
            n_s1_low_twist += 1

        r_tot_1 = np.clip(0.5 * (s1["R_RCP"][i] + s1["R_LCP"][i]), 0.0, 1.0)
        f_1 = a1 / s1_wvs
        wvs_comb = s1_wvs.copy()

        if i in ext_map:
            j = ext_map[i]
            assert abs(float(s1e["theta_deg"][j]) - th_raw) < 1e-8
            assert abs(float(s1e["d_nm"][j]) - d_nm) < 1e-8
            r_tot_e = np.clip(0.5 * (s1e["R_RCP"][j] + s1e["R_LCP"][j]), 0.0, 1.0)
            f_e = a1 / s1e_wvs
            f_comb = np.concatenate([f_1, f_e])
            r_comb = np.concatenate([r_tot_1, r_tot_e])
            wvs_comb = np.concatenate([s1_wvs, s1e_wvs])
            order = np.argsort(f_comb)
            f_comb = f_comb[order]
            r_comb = r_comb[order]
            wvs_comb = wvs_comb[order]
            n_s1_stitched += 1
        else:
            order = np.argsort(f_1)
            f_comb = f_1[order]
            r_comb = r_tot_1[order]
            wvs_comb = wvs_comb[order]

        geom = np.array([th_eq, d_nm / a1, t1 / a1, r1 / a1], dtype=np.float64)
        pretrain_records.append(
            DesignRecord(
                source="stage1",
                design_id=f"S1_{i:02d}",
                geom_4d=geom,
                theta_raw_deg=th_raw,
                a_nm=a1,
                d_nm=d_nm,
                t_nm=t1,
                r_nm=r1,
                f_tilde=f_comb,
                r_total=r_comb,
                wavelengths_nm=wvs_comb,
            )
        )

    # --- Stage 2A (60 unique designs, a=1.0, native f_tilde in [0.60, 0.90]) ---
    s2a_f = np.asarray(s2a["f_tilde"], dtype=np.float64)
    for i in range(len(s2a["theta_deg"])):
        th_raw = float(s2a["theta_deg"][i])
        th_eq = float(fold_theta_c4(th_raw))
        geom = np.array(
            [
                th_eq,
                float(s2a["d_over_a"][i]),
                float(s2a["t_over_a"][i]),
                float(s2a["r_over_a"][i]),
            ],
            dtype=np.float64,
        )
        r_tot = np.clip(0.5 * (s2a["R_RCP"][i] + s2a["R_LCP"][i]), 0.0, 1.0)
        order = np.argsort(s2a_f)
        pretrain_records.append(
            DesignRecord(
                source="stage2a",
                design_id=f"S2A_{i:02d}",
                geom_4d=geom,
                theta_raw_deg=th_raw,
                a_nm=1.0,
                d_nm=float(s2a["d_over_a"][i]),
                t_nm=float(s2a["t_over_a"][i]),
                r_nm=float(s2a["r_over_a"][i]),
                f_tilde=s2a_f[order],
                r_total=r_tot[order],
                wavelengths_nm=None,
            )
        )

    assert len(pretrain_records) == 140
    assert n_s1_stitched == 20

    # --- Stage 2B (36 Track A + 36 Track B on native 264-pt grid) ---
    s2b_wvs = np.asarray(s2b["wavelengths_nm"], dtype=np.float64)
    tracks_records: dict[str, list[DesignRecord]] = {"A": [], "B": []}
    for i in range(len(s2b["track"])):
        tr = str(s2b["track"][i])
        a_nm = float(s2b["a_nm"][i])
        t_nm = float(s2b["t_nm"][i])
        r_nm = float(s2b["r_nm"][i])
        d_nm = float(s2b["d_nm"][i])
        th_raw = float(s2b["theta_deg"][i])
        th_eq = float(fold_theta_c4(th_raw))
        r_tot = np.clip(0.5 * (s2b["R_RCP"][i] + s2b["R_LCP"][i]), 0.0, 1.0)
        f_tilde = a_nm / s2b_wvs  # Keep exact native wavelength order for Track A/B!
        met = compute_stage2b_metrics(s2b_wvs, r_tot, a_nm, t_nm, r_nm, d_nm)
        saved_score = float(s2b["Score_2B"][i])
        assert abs(met["Score_2B"] - saved_score) < 1e-12, (
            f"Score_2B mismatch on {tr} #{s2b['track_eval_idx'][i]}: {met['Score_2B']} vs {saved_score}"
        )
        geom = np.array([th_eq, d_nm / a_nm, t_nm / a_nm, r_nm / a_nm], dtype=np.float64)
        tracks_records[tr].append(
            DesignRecord(
                source=f"stage2b_{tr}",
                design_id=f"{tr} #{int(s2b['track_eval_idx'][i])}",
                geom_4d=geom,
                theta_raw_deg=th_raw,
                a_nm=a_nm,
                d_nm=d_nm,
                t_nm=t_nm,
                r_nm=r_nm,
                f_tilde=f_tilde,
                r_total=r_tot,
                wavelengths_nm=s2b_wvs.copy(),
                track_eval_idx=int(s2b["track_eval_idx"][i]),
                score_2b=float(met["Score_2B"]),
                metrics=met,
            )
        )

    # Sort each track by track_eval_idx (0..35)
    for tr in ("A", "B"):
        tracks_records[tr].sort(key=lambda rec: rec.track_eval_idx)
        assert len(tracks_records[tr]) == 36

    # Build pretraining 10% geometry holdout split (stratified: 8 from S1, 6 from S2A)
    # Note: choose 8 S1 validation designs with theta_eq >= 10° so the exact same 14 val
    # geometries can also be used as the common validation set for the theta_eq >= 10° ablation!
    rng = np.random.default_rng(SEED)
    s1_ge10 = [idx for idx, r in enumerate(pretrain_records) if r.source == "stage1" and r.geom_4d[0] >= 10.0]
    s2a_all = [idx for idx, r in enumerate(pretrain_records) if r.source == "stage2a"]
    val_s1 = sorted(rng.choice(s1_ge10, size=8, replace=False).tolist())
    val_s2a = sorted(rng.choice(s2a_all, size=6, replace=False).tolist())
    pretrain_val_idx = sorted(val_s1 + val_s2a)
    val_set = set(pretrain_val_idx)
    pretrain_train_all_idx = [i for i in range(140) if i not in val_set]
    pretrain_train_ge10_idx = [
        i for i in range(140) if i not in val_set and pretrain_records[i].geom_4d[0] >= 10.0
    ]

    # Target-window loss weights for Track B (264 pts)
    in_532 = (s2b_wvs >= TARGET_WIN_532_FINE[0]) & (s2b_wvs <= TARGET_WIN_532_FINE[1])
    in_633 = (s2b_wvs >= TARGET_WIN_633_FINE[0]) & (s2b_wvs <= TARGET_WIN_633_FINE[1])
    target_win_mask = in_532 | in_633
    loss_weights_264 = np.where(target_win_mask, TARGET_WIN_WEIGHT, 1.0).astype(np.float32)
    loss_weights_264 /= float(np.mean(loss_weights_264))

    total_pretrain_pts = sum(len(r.f_tilde) for r in pretrain_records)
    ge10_pretrain_pts = sum(len(r.f_tilde) for r in pretrain_records if r.geom_4d[0] >= 10.0)

    return {
        "pretrain_records": pretrain_records,
        "pretrain_train_all_idx": pretrain_train_all_idx,
        "pretrain_train_ge10_idx": pretrain_train_ge10_idx,
        "pretrain_val_idx": pretrain_val_idx,
        "track_A": tracks_records["A"],
        "track_B": tracks_records["B"],
        "wvs_264": s2b_wvs,
        "target_win_mask": target_win_mask,
        "loss_weights_264": loss_weights_264,
        "summary": {
            "n_pretrain_geoms_all": len(pretrain_records),
            "n_pretrain_pts_all": int(total_pretrain_pts),
            "n_stage1_geoms": 80,
            "n_stage1_stitched_longwave": int(n_s1_stitched),
            "n_stage1_theta_lt10": int(n_s1_low_twist),
            "n_stage2a_geoms": 60,
            "n_pretrain_geoms_ge10": len(pretrain_train_ge10_idx) + len(pretrain_val_idx),
            "n_pretrain_pts_ge10": int(ge10_pretrain_pts),
            "n_pretrain_train_all": len(pretrain_train_all_idx),
            "n_pretrain_train_ge10": len(pretrain_train_ge10_idx),
            "n_pretrain_val_common": len(pretrain_val_idx),
            "n_track_b_geoms": 36,
            "n_track_b_pts": 36 * len(s2b_wvs),
            "n_track_a_geoms": 36,
            "n_target_win_pts": int(np.sum(target_win_mask)),
        },
    }


def make_stratified_5fold_splits(records: list[DesignRecord], n_folds: int = 5, seed: int = SEED) -> list[tuple[np.ndarray, np.ndarray]]:
    """Strict 5-fold CV grouped by design, stratified on Score_2B rank blocks of 5."""
    n = len(records)
    scores = np.array([r.score_2b for r in records], dtype=np.float64)
    order = np.argsort(scores)[::-1]  # Descending Score_2B
    rng = np.random.default_rng(seed)

    fold_assign = np.empty(n, dtype=int)
    for start in range(0, n, n_folds):
        block = order[start : start + n_folds]
        perm = rng.permutation(n_folds)[: len(block)]
        fold_assign[block] = perm

    splits: list[tuple[np.ndarray, np.ndarray]] = []
    for f in range(n_folds):
        val_idx = np.where(fold_assign == f)[0]
        train_idx = np.where(fold_assign != f)[0]
        assert len(np.intersect1d(train_idx, val_idx)) == 0
        splits.append((train_idx, val_idx))
    return splits


def make_nested_stratified_subsets(
    train_idx: np.ndarray,
    scores_all: np.ndarray,
    sizes: list[int],
    seed: int,
) -> dict[int, np.ndarray]:
    """Build nested subsets S_6 subset S_12 subset ... subset S_29 stratified across Score_2B."""
    n_avail = len(train_idx)
    order_local = np.argsort(scores_all[train_idx])  # Ascending Score_2B
    sorted_idx = train_idx[order_local]
    rng = np.random.default_rng(seed)

    # Greedily add points via farthest-quantile fill so every nested prefix is stratified
    chosen_positions: list[int] = []
    subsets: dict[int, np.ndarray] = {}
    for target_n in sorted(sizes):
        k = min(target_n, n_avail)
        if not chosen_positions:
            # Stratified across k bins of sorted_idx
            bins = np.array_split(np.arange(n_avail), k)
            for b in bins:
                chosen_positions.append(int(rng.choice(b)))
        else:
            remaining = [p for p in range(n_avail) if p not in set(chosen_positions)]
            need = k - len(chosen_positions)
            if need > 0:
                if need >= len(remaining):
                    chosen_positions.extend(remaining)
                else:
                    # Pick evenly spaced quantiles among remaining indices
                    bins = np.array_split(remaining, need)
                    for b in bins:
                        chosen_positions.append(int(rng.choice(b)))
        subsets[target_n] = np.sort(sorted_idx[np.array(chosen_positions, dtype=int)])
    return subsets


# ---------------------------------------------------------------------------
# 2. Continuous Spectral FiLM Network (Models 3 & 4)
# ---------------------------------------------------------------------------
class FiLMResBlock(nn.Module):
    def __init__(self, hidden_dim: int):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.fc1 = nn.Linear(hidden_dim, hidden_dim)
        self.film_gen = nn.Linear(hidden_dim, 2 * hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        # Initialize FiLM near identity (gamma=1, beta=0)
        nn.init.zeros_(self.film_gen.weight)
        nn.init.zeros_(self.film_gen.bias)

    def forward_pairs(self, h: torch.Tensor, z_g: torch.Tensor) -> torch.Tensor:
        gb = self.film_gen(z_g)
        d_gamma, beta = gb.chunk(2, dim=-1)
        x = self.fc1(self.norm1(h))
        x = (1.0 + d_gamma) * x + beta
        x = self.fc2(F.silu(x))
        return h + x

    def forward_grid(self, h: torch.Tensor, z_g: torch.Tensor) -> torch.Tensor:
        # h: (N_g, N_f, D), z_g: (N_g, D)
        gb = self.film_gen(z_g).unsqueeze(1)  # (N_g, 1, 2D)
        d_gamma, beta = gb.chunk(2, dim=-1)
        x = self.fc1(self.norm1(h))
        x = (1.0 + d_gamma) * x + beta
        x = self.fc2(F.silu(x))
        return h + x


class SpectralFiLMNet(nn.Module):
    """Coordinate-conditioned FiLM residual network mapping
    4D standardized geometry + multi-scale Fourier features of f_tilde -> R_hat in (0, 1).
    """

    def __init__(
        self,
        geom_dim: int = 4,
        hidden_dim: int = HIDDEN_DIM,
        n_blocks: int = N_FILM_BLOCKS,
        n_fourier: int = N_FOURIER_FREQS,
        f_min: float = FOURIER_F_MIN,
        f_max: float = FOURIER_F_MAX,
        f_center: float = F_CENTER,
        f_scale: float = F_SCALE,
    ):
        super().__init__()
        self.geom_dim = geom_dim
        self.hidden_dim = hidden_dim
        self.n_blocks = n_blocks
        self.n_fourier = n_fourier
        self.f_center = f_center
        self.f_scale = f_scale

        freqs = np.geomspace(f_min, f_max, n_fourier).astype(np.float32)
        self.register_buffer("fourier_freqs", torch.from_numpy(freqs))

        spec_in_dim = 1 + 2 * n_fourier
        self.geom_encoder = nn.Sequential(
            nn.Linear(geom_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.freq_in = nn.Sequential(
            nn.Linear(spec_in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.blocks = nn.ModuleList([FiLMResBlock(hidden_dim) for _ in range(n_blocks)])
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def _encode_freq(self, f_tilde: torch.Tensor) -> torch.Tensor:
        # f_tilde: (...,) -> (..., 1 + 2*B)
        f_norm = ((f_tilde - self.f_center) / self.f_scale).unsqueeze(-1)
        angles = (2.0 * math.pi) * f_tilde.unsqueeze(-1) * self.fourier_freqs
        return torch.cat([f_norm, torch.sin(angles), torch.cos(angles)], dim=-1)

    def forward_pairs(self, g_norm: torch.Tensor, f_tilde: torch.Tensor) -> torch.Tensor:
        z_g = self.geom_encoder(g_norm)
        h = self.freq_in(self._encode_freq(f_tilde))
        for blk in self.blocks:
            h = blk.forward_pairs(h, z_g)
        return torch.sigmoid(self.head(h).squeeze(-1))

    def forward_grid(self, g_norm: torch.Tensor, f_tilde_grid: torch.Tensor) -> torch.Tensor:
        # g_norm: (N_g, 4), f_tilde_grid: (N_f,) -> (N_g, N_f)
        z_g = self.geom_encoder(g_norm)
        h_f = self.freq_in(self._encode_freq(f_tilde_grid))  # (N_f, D)
        h = h_f.unsqueeze(0).expand(g_norm.shape[0], -1, -1)
        for blk in self.blocks:
            h = blk.forward_grid(h, z_g)
        return torch.sigmoid(self.head(h).squeeze(-1))

    def encoder_and_head_params(self) -> tuple[list[nn.Parameter], list[nn.Parameter]]:
        """Split into pretrained representation encoder (geom_encoder + freq_in + first n-1 blocks)
        and adaptable top head (final FiLM block + output MLP head).
        """
        enc_modules = [self.geom_encoder, self.freq_in, *list(self.blocks[:-1])]
        head_modules = [self.blocks[-1], self.head]
        enc_params = [p for m in enc_modules for p in m.parameters()]
        head_params = [p for m in head_modules for p in m.parameters()]
        return enc_params, head_params


def flatten_records(records: list[DesignRecord], indices: list[int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    g_list, f_list, r_list = [], [], []
    for i in indices:
        rec = records[i]
        L = len(rec.f_tilde)
        g_list.append(np.repeat(rec.geom_4d[None, :], L, axis=0))
        f_list.append(rec.f_tilde)
        r_list.append(rec.r_total)
    return (
        np.vstack(g_list).astype(np.float32),
        np.concatenate(f_list).astype(np.float32),
        np.concatenate(r_list).astype(np.float32),
    )


def pretrain_4d_model(
    records: list[DesignRecord],
    train_idx: list[int],
    val_idx: list[int],
    max_epochs: int = 220,
    patience: int = 35,
    batch_size: int = 1024,
    lr: float = 2e-3,
    weight_decay: float = 1e-4,
    seed: int = SEED,
) -> tuple[SpectralFiLMNet, dict]:
    seed_everything(seed)
    t0 = time.perf_counter()

    g_train_raw, f_train, r_train = flatten_records(records, train_idx)
    g_val_raw, f_val, r_val = flatten_records(records, val_idx)

    # Geometry standardization computed strictly on training designs (design-level mean/std)
    g_designs = np.vstack([records[i].geom_4d for i in train_idx]).astype(np.float32)
    geom_mean = g_designs.mean(axis=0)
    geom_std = np.maximum(g_designs.std(axis=0), 1e-6)

    g_train = torch.from_numpy((g_train_raw - geom_mean) / geom_std)
    f_train_t = torch.from_numpy(f_train)
    r_train_t = torch.from_numpy(r_train)

    g_val = torch.from_numpy((g_val_raw - geom_mean) / geom_std)
    f_val_t = torch.from_numpy(f_val)
    r_val_t = torch.from_numpy(r_val)

    model = SpectralFiLMNet()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs, eta_min=lr * 0.01)

    n_train = len(r_train_t)
    best_val_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    best_epoch = 0
    wait = 0
    train_losses: list[float] = []
    val_losses: list[float] = []
    val_maes: list[float] = []

    gen = torch.Generator()
    gen.manual_seed(seed)

    for epoch in range(1, max_epochs + 1):
        model.train()
        perm = torch.randperm(n_train, generator=gen)
        ep_loss_sum = 0.0
        for start in range(0, n_train, batch_size):
            b = perm[start : start + batch_size]
            optimizer.zero_grad(set_to_none=True)
            pred = model.forward_pairs(g_train[b], f_train_t[b])
            loss = F.smooth_l1_loss(pred, r_train_t[b], beta=0.05)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            ep_loss_sum += float(loss.item()) * len(b)
        scheduler.step()
        tr_loss = ep_loss_sum / n_train

        model.eval()
        with torch.no_grad():
            v_pred = model.forward_pairs(g_val, f_val_t)
            v_loss = float(F.smooth_l1_loss(v_pred, r_val_t, beta=0.05).item())
            v_mae = float(torch.mean(torch.abs(v_pred - r_val_t)).item())

        train_losses.append(tr_loss)
        val_losses.append(v_loss)
        val_maes.append(v_mae)

        if v_loss < best_val_loss - 1e-6:
            best_val_loss = v_loss
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                break

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        v_pred = model.forward_pairs(g_val, f_val_t).numpy()
    val_rmse = float(np.sqrt(np.mean((v_pred - r_val) ** 2)))
    val_mae = float(np.mean(np.abs(v_pred - r_val)))

    info = {
        "geom_mean": geom_mean.tolist(),
        "geom_std": geom_std.tolist(),
        "best_epoch": int(best_epoch),
        "epochs_ran": int(len(train_losses)),
        "best_train_loss": float(train_losses[best_epoch - 1]),
        "best_val_loss": float(best_val_loss),
        "val_mae": val_mae,
        "val_rmse": val_rmse,
        "runtime_s": float(time.perf_counter() - t0),
        "train_loss_curve": [round(x, 6) for x in train_losses],
        "val_loss_curve": [round(x, 6) for x in val_losses],
    }
    return model, info


@torch.no_grad()
def predict_track_nn(
    model: SpectralFiLMNet,
    records: list[DesignRecord],
    geom_mean: np.ndarray,
    geom_std: np.ndarray,
    zero_const_dims: bool = False,
) -> np.ndarray:
    model.eval()
    g_raw = np.vstack([r.geom_4d for r in records]).astype(np.float32)
    g_norm = (g_raw - geom_mean) / geom_std
    if zero_const_dims:
        g_norm[:, 2:] = 0.0
    f_grid = records[0].f_tilde.astype(np.float32)
    pred = model.forward_grid(torch.from_numpy(g_norm), torch.from_numpy(f_grid))
    return np.clip(pred.numpy().astype(np.float64), 0.0, 1.0)


def _train_track_nn_once(
    g_tr: torch.Tensor,
    r_tr: torch.Tensor,
    f_grid: torch.Tensor,
    w_loss: torch.Tensor,
    g_es: torch.Tensor | None,
    r_es: torch.Tensor | None,
    init_state: dict | None,
    mode: str,
    max_epochs: int,
    patience: int,
    lr_head: float,
    weight_decay: float,
    seed: int,
) -> tuple[SpectralFiLMNet, int, float]:
    """Train a SpectralFiLMNet on Track B grid tensors.
    mode in {'scratch', 'disc_lr', 'frozen_encoder'}.
    """
    seed_everything(seed)
    model = SpectralFiLMNet()
    if init_state is not None:
        model.load_state_dict(copy.deepcopy(init_state))

    enc_params, head_params = model.encoder_and_head_params()
    if mode == "scratch":
        param_groups = [{"params": model.parameters(), "lr": lr_head, "weight_decay": weight_decay}]
    elif mode == "disc_lr":
        param_groups = [
            {"params": enc_params, "lr": lr_head * 0.1, "weight_decay": weight_decay},
            {"params": head_params, "lr": lr_head, "weight_decay": weight_decay},
        ]
    elif mode == "frozen_encoder":
        for p in enc_params:
            p.requires_grad_(False)
        param_groups = [{"params": head_params, "lr": lr_head, "weight_decay": weight_decay}]
    else:
        raise ValueError(f"Unknown mode: {mode}")

    optimizer = torch.optim.AdamW(param_groups)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs, eta_min=lr_head * 0.02)

    n_g = g_tr.shape[0]
    batch_g = min(8, n_g)
    gen = torch.Generator()
    gen.manual_seed(seed)

    best_es = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    best_epoch = max_epochs
    wait = 0

    for epoch in range(1, max_epochs + 1):
        model.train()
        perm = torch.randperm(n_g, generator=gen)
        for start in range(0, n_g, batch_g):
            b = perm[start : start + batch_g]
            optimizer.zero_grad(set_to_none=True)
            pred = model.forward_grid(g_tr[b], f_grid)
            elem = F.smooth_l1_loss(pred, r_tr[b], beta=0.05, reduction="none")
            loss = torch.mean(elem * w_loss.unsqueeze(0))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        scheduler.step()

        if g_es is not None and r_es is not None:
            model.eval()
            with torch.no_grad():
                p_es = model.forward_grid(g_es, f_grid)
                es_loss = float(
                    torch.mean(F.smooth_l1_loss(p_es, r_es, beta=0.05, reduction="none") * w_loss.unsqueeze(0)).item()
                )
            if es_loss < best_es - 1e-6:
                best_es = es_loss
                best_state = copy.deepcopy(model.state_dict())
                best_epoch = epoch
                wait = 0
            else:
                wait += 1
                if wait >= patience:
                    break

    if g_es is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model, int(best_epoch), float(best_es)


def fit_predict_track_nn_fold(
    records: list[DesignRecord],
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    loss_weights_264: np.ndarray,
    mode: str,
    pretrained_state: dict | None = None,
    pretrained_geom_mean: np.ndarray | None = None,
    pretrained_geom_std: np.ndarray | None = None,
    n_ensemble: int = 2,
    seed: int = SEED,
) -> tuple[np.ndarray, dict]:
    """Leak-free fold training:
    1) Select `best_epoch` using an internal stratified ~15% split inside `train_idx`.
    2) Refit `n_ensemble` models on 100% of `train_idx` for `best_epoch` (zero leakage).
    """
    n_tr = len(train_idx)
    g_all = np.vstack([r.geom_4d for r in records]).astype(np.float32)
    r_all = np.vstack([r.r_total for r in records]).astype(np.float32)
    f_grid = torch.from_numpy(records[0].f_tilde.astype(np.float32))
    w_loss = torch.from_numpy(loss_weights_264.astype(np.float32))

    if mode == "scratch":
        g_tr_raw = g_all[train_idx]
        geom_mean = g_tr_raw.mean(axis=0)
        geom_std = np.maximum(g_tr_raw.std(axis=0), 1e-6)
        zero_const = True
        max_epochs = 450
        patience = 65
        lr_head = 2.5e-3
        wd = 3e-4
    else:
        assert pretrained_state is not None
        assert pretrained_geom_mean is not None and pretrained_geom_std is not None
        geom_mean = pretrained_geom_mean.astype(np.float32)
        geom_std = pretrained_geom_std.astype(np.float32)
        zero_const = False
        max_epochs = 360
        patience = 55
        lr_head = 2.0e-3 if mode == "disc_lr" else 2.5e-3
        wd = 2e-4

    g_norm_all = (g_all - geom_mean) / geom_std
    if zero_const:
        g_norm_all[:, 2:] = 0.0

    # Internal stratified early-stopping split inside train_idx
    scores_tr = np.array([records[i].score_2b for i in train_idx], dtype=np.float64)
    n_es = max(1, min(5, int(round(0.15 * n_tr))))
    order_tr = np.argsort(scores_tr)
    es_pos = np.linspace(0, n_tr - 1, n_es + 2)[1:-1].round().astype(int)
    es_pos = np.unique(es_pos)
    es_mask = np.zeros(n_tr, dtype=bool)
    es_mask[order_tr[es_pos]] = True
    inner_tr_idx = train_idx[~es_mask]
    inner_es_idx = train_idx[es_mask]

    _, best_ep, best_es_loss = _train_track_nn_once(
        g_tr=torch.from_numpy(g_norm_all[inner_tr_idx]),
        r_tr=torch.from_numpy(r_all[inner_tr_idx]),
        f_grid=f_grid,
        w_loss=w_loss,
        g_es=torch.from_numpy(g_norm_all[inner_es_idx]),
        r_es=torch.from_numpy(r_all[inner_es_idx]),
        init_state=pretrained_state,
        mode=mode,
        max_epochs=max_epochs,
        patience=patience,
        lr_head=lr_head,
        weight_decay=wd,
        seed=seed,
    )
    refit_epochs = max(25, min(max_epochs, int(round(best_ep * 1.05))))

    # Refit on 100% of train_idx (ensemble of n_ensemble seeds)
    g_tr_full = torch.from_numpy(g_norm_all[train_idx])
    r_tr_full = torch.from_numpy(r_all[train_idx])
    g_val_t = torch.from_numpy(g_norm_all[val_idx])

    preds = []
    models_out = []
    for s_i in range(n_ensemble):
        m, _, _ = _train_track_nn_once(
            g_tr=g_tr_full,
            r_tr=r_tr_full,
            f_grid=f_grid,
            w_loss=w_loss,
            g_es=None,
            r_es=None,
            init_state=pretrained_state,
            mode=mode,
            max_epochs=refit_epochs,
            patience=refit_epochs,
            lr_head=lr_head,
            weight_decay=wd,
            seed=seed + 101 * s_i,
        )
        with torch.no_grad():
            p = m.forward_grid(g_val_t, f_grid).numpy().astype(np.float64)
        preds.append(p)
        models_out.append(m)

    r_hat_val = np.clip(np.mean(preds, axis=0), 0.0, 1.0)
    meta = {
        "best_epoch_es": int(best_ep),
        "refit_epochs": int(refit_epochs),
        "internal_es_loss": float(best_es_loss),
        "geom_mean": geom_mean,
        "geom_std": geom_std,
        "zero_const": zero_const,
        "models": models_out,
    }
    return r_hat_val, meta


# ---------------------------------------------------------------------------
# 3. Model 1 (Scalar GP) & Model 2 (PCA + Multi-Output GP)
# ---------------------------------------------------------------------------
def fit_predict_scalar_gp_fold(
    records: list[DesignRecord],
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    seed: int = SEED,
) -> np.ndarray:
    track_cfg = TRACKS["B"]
    X_tr = np.array([[records[i].theta_raw_deg, records[i].d_nm] for i in train_idx], dtype=np.float64)
    y_tr = np.array([records[i].score_2b for i in train_idx], dtype=np.float64)
    X_val = np.array([[records[i].theta_raw_deg, records[i].d_nm] for i in val_idx], dtype=np.float64)
    gp = fit_track_gp(X_tr, y_tr, track_cfg, random_state=seed)
    pred = gp.predict(_normalize_xy(X_val, track_cfg))
    return np.clip(pred, 0.0, 1.0)


class PCAMultiOutputGP:
    """PCA (>= 99.5% explained variance) + independent Matérn 5/2 ARD GP per component."""

    def __init__(self, variance_threshold: float = 0.995, n_restarts: int = 8, seed: int = SEED):
        self.variance_threshold = variance_threshold
        self.n_restarts = n_restarts
        self.seed = seed
        self.pca: PCA | None = None
        self.gps: list[GaussianProcessRegressor] = []
        self.n_components_: int = 0
        self.explained_variance_sum_: float = 0.0

    def fit(self, X_phys: np.ndarray, R_spectra: np.ndarray, track_cfg: dict) -> "PCAMultiOutputGP":
        U = _normalize_xy(X_phys, track_cfg)
        n_samples = R_spectra.shape[0]
        pca_full = PCA(svd_solver="full")
        Z_full = pca_full.fit_transform(R_spectra)
        cum = np.cumsum(pca_full.explained_variance_ratio_)
        k = int(np.searchsorted(cum, self.variance_threshold) + 1)
        k = max(1, min(k, n_samples - 1, R_spectra.shape[1]))

        self.pca = PCA(n_components=k, svd_solver="full")
        Z = self.pca.fit_transform(R_spectra)
        self.n_components_ = k
        self.explained_variance_sum_ = float(np.sum(self.pca.explained_variance_ratio_))
        self.gps = []

        for j in range(k):
            kernel = (
                ConstantKernel(1.0, (1e-3, 1e3))
                * Matern(length_scale=[0.25, 0.25], length_scale_bounds=(0.04, 2.5), nu=2.5)
                + WhiteKernel(noise_level=1e-4, noise_level_bounds=(1e-6, 1e-1))
            )
            gp = GaussianProcessRegressor(
                kernel=kernel,
                normalize_y=True,
                n_restarts_optimizer=self.n_restarts,
                random_state=self.seed + 13 * j,
            )
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ConvergenceWarning)
                gp.fit(U, Z[:, j])
            self.gps.append(gp)
        return self

    def predict(self, X_phys: np.ndarray, track_cfg: dict) -> np.ndarray:
        assert self.pca is not None
        U = _normalize_xy(X_phys, track_cfg)
        Z_hat = np.column_stack([gp.predict(U) for gp in self.gps])
        R_hat = self.pca.inverse_transform(Z_hat)
        return np.clip(R_hat, 0.0, 1.0)


def fit_predict_pca_gp_fold(
    records: list[DesignRecord],
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    seed: int = SEED,
) -> tuple[np.ndarray, dict]:
    track_cfg = TRACKS["B"]
    X_tr = np.array([[records[i].theta_raw_deg, records[i].d_nm] for i in train_idx], dtype=np.float64)
    R_tr = np.vstack([records[i].r_total for i in train_idx]).astype(np.float64)
    X_val = np.array([[records[i].theta_raw_deg, records[i].d_nm] for i in val_idx], dtype=np.float64)
    model = PCAMultiOutputGP(variance_threshold=0.995, n_restarts=8, seed=seed)
    model.fit(X_tr, R_tr, track_cfg)
    R_hat = model.predict(X_val, track_cfg)
    return R_hat, {
        "n_components": model.n_components_,
        "explained_variance": model.explained_variance_sum_,
    }


# ---------------------------------------------------------------------------
# 4. Evaluation Metrics (Verbatim Physics + Score_2B)
# ---------------------------------------------------------------------------
def evaluate_spectral_predictions(
    records: list[DesignRecord],
    R_pred: np.ndarray,
    wvs_264: np.ndarray,
    target_win_mask: np.ndarray,
) -> tuple[dict, list[dict]]:
    R_true = np.vstack([r.r_total for r in records]).astype(np.float64)
    diff = R_pred - R_true
    full_rmse = float(np.sqrt(np.mean(diff ** 2)))
    full_mae = float(np.mean(np.abs(diff)))
    win_mae = float(np.mean(np.abs(diff[:, target_win_mask])))
    win_rmse = float(np.sqrt(np.mean(diff[:, target_win_mask] ** 2)))

    pred_metrics: list[dict] = []
    d_lam532, d_lam633 = [], []
    d_r532, d_r633, d_rbg = [], [], []
    s_true, s_pred = [], []

    for i, rec in enumerate(records):
        pm = compute_stage2b_metrics(wvs_264, R_pred[i], rec.a_nm, rec.t_nm, rec.r_nm, rec.d_nm)
        tm = rec.metrics
        assert tm is not None
        pred_metrics.append(pm)
        d_lam532.append(abs(pm["lam_532"] - tm["lam_532"]))
        d_lam633.append(abs(pm["lam_633"] - tm["lam_633"]))
        d_r532.append(abs(pm["R_532"] - tm["R_532"]))
        d_r633.append(abs(pm["R_633"] - tm["R_633"]))
        d_rbg.append(abs(pm["R_bg"] - tm["R_bg"]))
        s_true.append(float(tm["Score_2B"]))
        s_pred.append(float(pm["Score_2B"]))

    s_true_arr = np.asarray(s_true, dtype=np.float64)
    s_pred_arr = np.asarray(s_pred, dtype=np.float64)
    rho, rho_p = spearmanr(s_true_arr, s_pred_arr)
    metrics = {
        "full_rmse": full_rmse,
        "full_mae": full_mae,
        "target_win_mae": win_mae,
        "target_win_rmse": win_rmse,
        "d_lam_532_mae_nm": float(np.nanmean(d_lam532)),
        "d_lam_633_mae_nm": float(np.nanmean(d_lam633)),
        "d_R_532_mae": float(np.nanmean(d_r532)),
        "d_R_633_mae": float(np.nanmean(d_r633)),
        "d_R_bg_mae": float(np.nanmean(d_rbg)),
        "score_2b_mae": float(np.mean(np.abs(s_pred_arr - s_true_arr))),
        "score_2b_rmse": float(np.sqrt(np.mean((s_pred_arr - s_true_arr) ** 2))),
        "score_2b_r2": float(r2_score(s_true_arr, s_pred_arr)),
        "score_2b_spearman": float(rho) if np.isfinite(rho) else float("nan"),
        "score_2b_spearman_p": float(rho_p) if np.isfinite(rho_p) else float("nan"),
        "score_2b_pred": s_pred_arr.tolist(),
    }
    return metrics, pred_metrics


def evaluate_scalar_score_predictions(records: list[DesignRecord], s_pred: np.ndarray) -> dict:
    s_true = np.array([r.score_2b for r in records], dtype=np.float64)
    rho, rho_p = spearmanr(s_true, s_pred)
    return {
        "full_rmse": None,
        "full_mae": None,
        "target_win_mae": None,
        "target_win_rmse": None,
        "d_lam_532_mae_nm": None,
        "d_lam_633_mae_nm": None,
        "d_R_532_mae": None,
        "d_R_633_mae": None,
        "d_R_bg_mae": None,
        "score_2b_mae": float(np.mean(np.abs(s_pred - s_true))),
        "score_2b_rmse": float(np.sqrt(np.mean((s_pred - s_true) ** 2))),
        "score_2b_r2": float(r2_score(s_true, s_pred)),
        "score_2b_spearman": float(rho) if np.isfinite(rho) else float("nan"),
        "score_2b_spearman_p": float(rho_p) if np.isfinite(rho_p) else float("nan"),
        "score_2b_pred": s_pred.tolist(),
    }


# ---------------------------------------------------------------------------
# 5. Fast Analytical Basin Metrics & Dense 100x100 Map
# ---------------------------------------------------------------------------
def evaluate_dense_basin_map(
    best_model_name: str,
    track_b: list[DesignRecord],
    wvs_264: np.ndarray,
    loss_weights_264: np.ndarray,
    pretrained_state: dict,
    pretrained_geom_mean: np.ndarray,
    pretrained_geom_std: np.ndarray,
    transfer_best_mode: str,
    best_refit_epochs: int,
    n_grid: int = 100,
) -> dict:
    """Retrain the winning full-spectrum surrogate on all 36 Track B designs and
    evaluate on a 100x100 grid over theta in [10, 15] deg, d in [155, 185] nm.
    """
    track_cfg = TRACKS["B"]
    a_nm = float(track_cfg["a_nm"])
    t_nm = float(track_cfg["t_nm"])
    r_nm = float(track_cfg["r_nm"])

    thetas = np.linspace(10.0, 15.0, n_grid)
    ds = np.linspace(155.0, 185.0, n_grid)
    TH, DD = np.meshgrid(thetas, ds, indexing="ij")
    X_grid = np.column_stack([TH.ravel(), DD.ravel()])  # (10000, 2)
    n_eval = X_grid.shape[0]

    t_fit0 = time.perf_counter()
    if best_model_name == "pca_gp":
        X_tr = np.array([[r.theta_raw_deg, r.d_nm] for r in track_b], dtype=np.float64)
        R_tr = np.vstack([r.r_total for r in track_b]).astype(np.float64)
        surrogate = PCAMultiOutputGP(variance_threshold=0.995, n_restarts=10, seed=SEED + 777)
        surrogate.fit(X_tr, R_tr, track_cfg)
        fit_time_s = float(time.perf_counter() - t_fit0)

        t_inf0 = time.perf_counter()
        R_grid = surrogate.predict(X_grid, track_cfg)
        spectral_inf_s = float(time.perf_counter() - t_inf0)
    else:
        mode = "scratch" if best_model_name == "scratch_nn" else transfer_best_mode
        g_all = np.vstack([r.geom_4d for r in track_b]).astype(np.float32)
        r_all = np.vstack([r.r_total for r in track_b]).astype(np.float32)
        f_grid = torch.from_numpy(track_b[0].f_tilde.astype(np.float32))
        w_loss = torch.from_numpy(loss_weights_264.astype(np.float32))

        if mode == "scratch":
            geom_mean = g_all.mean(axis=0)
            geom_std = np.maximum(g_all.std(axis=0), 1e-6)
            zero_const = True
            init_st = None
            lr_head = 2.5e-3
            wd = 3e-4
        else:
            geom_mean = pretrained_geom_mean.astype(np.float32)
            geom_std = pretrained_geom_std.astype(np.float32)
            zero_const = False
            init_st = pretrained_state
            lr_head = 2.0e-3 if mode == "disc_lr" else 2.5e-3
            wd = 2e-4

        g_tr_norm = (g_all - geom_mean) / geom_std
        if zero_const:
            g_tr_norm[:, 2:] = 0.0

        models = []
        for s_i in range(3):
            m, _, _ = _train_track_nn_once(
                g_tr=torch.from_numpy(g_tr_norm),
                r_tr=torch.from_numpy(r_all),
                f_grid=f_grid,
                w_loss=w_loss,
                g_es=None,
                r_es=None,
                init_state=init_st,
                mode=mode,
                max_epochs=best_refit_epochs,
                patience=best_refit_epochs,
                lr_head=lr_head,
                weight_decay=wd,
                seed=SEED + 777 + 101 * s_i,
            )
            models.append(m)
        fit_time_s = float(time.perf_counter() - t_fit0)

        # Build 4D grid geometries
        G_grid = np.column_stack(
            [
                fold_theta_c4(X_grid[:, 0]),
                X_grid[:, 1] / a_nm,
                np.full(n_eval, t_nm / a_nm),
                np.full(n_eval, r_nm / a_nm),
            ]
        ).astype(np.float32)
        G_grid_norm = (G_grid - geom_mean) / geom_std
        if zero_const:
            G_grid_norm[:, 2:] = 0.0

        t_inf0 = time.perf_counter()
        R_accum = np.zeros((n_eval, len(wvs_264)), dtype=np.float64)
        chunk = 1000
        with torch.no_grad():
            for m in models:
                for start in range(0, n_eval, chunk):
                    end = min(start + chunk, n_eval)
                    p = m.forward_grid(torch.from_numpy(G_grid_norm[start:end]), f_grid)
                    R_accum[start:end] += p.numpy()
        R_grid = np.clip(R_accum / len(models), 0.0, 1.0)
        spectral_inf_s = float(time.perf_counter() - t_inf0)

    # Compute verbatim Stage 2B physics metrics across all 10,000 predicted spectra
    t_met0 = time.perf_counter()
    lam_532 = np.empty(n_eval, dtype=np.float64)
    lam_633 = np.empty(n_eval, dtype=np.float64)
    R_532 = np.empty(n_eval, dtype=np.float64)
    R_633 = np.empty(n_eval, dtype=np.float64)
    Q_532 = np.empty(n_eval, dtype=np.float64)
    Q_633 = np.empty(n_eval, dtype=np.float64)
    R_bg = np.empty(n_eval, dtype=np.float64)
    Score_2B = np.empty(n_eval, dtype=np.float64)

    for k in range(n_eval):
        met = compute_stage2b_metrics(wvs_264, R_grid[k], a_nm, t_nm, r_nm, float(X_grid[k, 1]))
        lam_532[k] = met["lam_532"]
        lam_633[k] = met["lam_633"]
        R_532[k] = met["R_532"]
        R_633[k] = met["R_633"]
        Q_532[k] = met["Q_532"]
        Q_633[k] = met["Q_633"]
        R_bg[k] = met["R_bg"]
        Score_2B[k] = met["Score_2B"]
    metrics_post_s = float(time.perf_counter() - t_met0)

    total_inf_s = spectral_inf_s + metrics_post_s
    rcwa_equiv_s = n_eval * RCWA_S_PER_DESIGN
    speedup_spectral = rcwa_equiv_s / max(spectral_inf_s, 1e-9)
    speedup_end_to_end = rcwa_equiv_s / max(total_inf_s, 1e-9)

    # Identify global surrogate peak AND a novel candidate well-separated from all Stage 2B points
    best_i = int(np.argmax(Score_2B))
    obs_xy = np.array([[r.theta_raw_deg, r.d_nm] for r in track_b], dtype=np.float64)
    # Normalized distance in basin box ([10,15] x [155,185])
    scale_vec = np.array([5.0, 30.0])
    dists_norm = np.min(np.linalg.norm((X_grid[:, None, :] - obs_xy[None, :, :]) / scale_vec, axis=2), axis=1)
    novel_mask = dists_norm >= 0.08  # At least ~0.4 deg or ~2.4 nm away from any evaluated Track B point
    novel_i = int(np.where(novel_mask)[0][np.argmax(Score_2B[novel_mask])])

    # Also find the best exact-lock candidate (|lam_532 - 532| <= 0.6 and |lam_633 - 633| <= 0.6)
    lock_mask = (np.abs(lam_532 - 532.0) <= 0.6) & (np.abs(lam_633 - 633.0) <= 0.6)
    lock_i = int(np.where(lock_mask)[0][np.argmax(Score_2B[lock_mask])]) if np.any(lock_mask) else best_i

    def _pack_pt(idx: int) -> dict:
        return {
            "theta_deg": float(X_grid[idx, 0]),
            "d_nm": float(X_grid[idx, 1]),
            "lam_532": float(lam_532[idx]),
            "lam_633": float(lam_633[idx]),
            "R_532": float(R_532[idx]),
            "R_633": float(R_633[idx]),
            "Q_532": float(Q_532[idx]) if np.isfinite(Q_532[idx]) else None,
            "Q_633": float(Q_633[idx]) if np.isfinite(Q_633[idx]) else None,
            "R_bg": float(R_bg[idx]),
            "Score_2B_pred": float(Score_2B[idx]),
            "min_dist_theta_deg": float(np.min(np.abs(obs_xy[:, 0] - X_grid[idx, 0]))),
            "min_dist_norm": float(dists_norm[idx]),
        }

    # Estimate tunability sensitivities around B #25 (12.292 deg, 166.67 nm) on the dense grid
    i_th = int(np.argmin(np.abs(thetas - 12.292)))
    i_d = int(np.argmin(np.abs(ds - 166.67)))
    L532_2d = lam_532.reshape(n_grid, n_grid)
    L633_2d = lam_633.reshape(n_grid, n_grid)
    R633_2d = R_633.reshape(n_grid, n_grid)
    S_2d = Score_2B.reshape(n_grid, n_grid)

    dth = float(thetas[1] - thetas[0])
    dd = float(ds[1] - ds[0])
    dlam532_dd = float((L532_2d[i_th, i_d + 2] - L532_2d[i_th, i_d - 2]) / (4 * dd))
    dlam633_dd = float((L633_2d[i_th, i_d + 2] - L633_2d[i_th, i_d - 2]) / (4 * dd))
    dlam532_dth = float((L532_2d[i_th + 2, i_d] - L532_2d[i_th - 2, i_d]) / (4 * dth))
    dlam633_dth = float((L633_2d[i_th + 2, i_d] - L633_2d[i_th - 2, i_d]) / (4 * dth))

    return {
        "best_surrogate_model": best_model_name,
        "grid_shape": [n_grid, n_grid],
        "n_geometries": int(n_eval),
        "n_wavelengths": int(len(wvs_264)),
        "total_spectral_evals": int(n_eval * len(wvs_264)),
        "retrain_all36_time_s": fit_time_s,
        "spectral_inference_time_s": spectral_inf_s,
        "metrics_postprocess_time_s": metrics_post_s,
        "total_end_to_end_time_s": total_inf_s,
        "ms_per_design_spectral": float(spectral_inf_s / n_eval * 1000.0),
        "ms_per_design_total": float(total_inf_s / n_eval * 1000.0),
        "rcwa4d_equiv_time_s": float(rcwa_equiv_s),
        "rcwa4d_equiv_days": float(rcwa_equiv_s / 86400.0),
        "speedup_spectral_only": float(speedup_spectral),
        "speedup_end_to_end": float(speedup_end_to_end),
        "basin_peak": _pack_pt(best_i),
        "novel_candidate": _pack_pt(novel_i),
        "exact_lock_candidate": _pack_pt(lock_i),
        "high_score_area_frac_gt050": float(np.mean(Score_2B >= 0.50)),
        "high_score_area_frac_gt045": float(np.mean(Score_2B >= 0.45)),
        "local_sensitivities_at_B25": {
            "dlam532_dd_nm_per_nm": dlam532_dd,
            "dlam633_dd_nm_per_nm": dlam633_dd,
            "dlam532_dtheta_nm_per_deg": dlam532_dth,
            "dlam633_dtheta_nm_per_deg": dlam633_dth,
        },
        # Arrays kept for plotting (stripped before JSON dump)
        "_arrays": {
            "thetas": thetas,
            "ds": ds,
            "lam_532": L532_2d,
            "lam_633": L633_2d,
            "R_633": R633_2d,
            "Score_2B": S_2d,
        },
    }


# ---------------------------------------------------------------------------
# 6. Publication-Quality Diagnostic Plots
# ---------------------------------------------------------------------------
def plot_cv_spectra_comparison(
    track_b: list[DesignRecord],
    wvs_264: np.ndarray,
    oof_preds: dict[str, np.ndarray],
    oof_metrics: dict[str, list[dict]],
    out_path: Path,
) -> list[str]:
    """2x2 panel comparing true RCWA4D vs PCA-GP, Scratch NN, and Transfer NN on
    4 representative held-out Track B designs spanning the Score_2B spectrum.
    """
    scores = np.array([r.score_2b for r in track_b])
    # Representative picks:
    # 1) B #25 (top Fano basin winner, Score=0.5406)
    # 2) B #32 (sharp basin edge / exact wavelength lock, Score=0.3905) or B #34
    # 3) A mid-score design (~0.20-0.30)
    # 4) A low-score / off-basin design (~0.01-0.06)
    idx_b25 = next(i for i, r in enumerate(track_b) if r.track_eval_idx == 25)
    idx_edge = next(i for i, r in enumerate(track_b) if r.track_eval_idx == 32)
    mid_cands = [i for i in range(len(track_b)) if 0.15 <= scores[i] <= 0.35 and i not in (idx_b25, idx_edge)]
    idx_mid = mid_cands[len(mid_cands) // 2] if mid_cands else int(np.argsort(scores)[20])
    low_cands = [i for i in range(len(track_b)) if 0.005 <= scores[i] <= 0.08]
    idx_low = low_cands[len(low_cands) // 2] if low_cands else int(np.argsort(scores)[8])

    chosen = [
        (idx_b25, "Top Fano-Basin Winner"),
        (idx_edge, "Fano Basin Edge (Near-Lock)"),
        (idx_mid, "Moderate-Score Regime"),
        (idx_low, "Off-Basin Low-Score Regime"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.8), sharex=True, sharey=True)
    styles = [
        ("pca_gp", "PCA-GP", "#1f77b4", "--", 1.5),
        ("scratch_nn", "Scratch FiLM NN", "#ff7f0e", "-.", 1.5),
        ("transfer_nn", "4D-Transfer FiLM NN", "#d62728", "-", 1.7),
    ]

    chosen_ids = []
    for ax, (idx, tag) in zip(axes.flat, chosen):
        rec = track_b[idx]
        chosen_ids.append(rec.design_id)
        ax.axvspan(524.0, 540.0, color="#2ca02c", alpha=0.09, label="_nolegend_")
        ax.axvspan(625.0, 641.0, color="#d62728", alpha=0.07, label="_nolegend_")
        ax.axvline(532.0, color="#2ca02c", ls=":", lw=1.0, alpha=0.7)
        ax.axvline(633.0, color="#b22222", ls=":", lw=1.0, alpha=0.7)

        ax.plot(wvs_264, rec.r_total, color="#111111", lw=2.0, label=f"RCWA4D True (S={rec.score_2b:.3f})", zorder=5)
        for key, label, col, ls, lw in styles:
            pred = oof_preds[key][idx]
            rmse = float(np.sqrt(np.mean((pred - rec.r_total) ** 2)))
            s_hat = float(oof_metrics[key][idx]["Score_2B"])
            ax.plot(wvs_264, pred, color=col, ls=ls, lw=lw, alpha=0.92, label=f"{label} (RMSE={rmse:.3f}, S={s_hat:.3f})")

        ax.set_title(
            f"{rec.design_id} — {tag}\n"
            rf"$\theta={rec.theta_raw_deg:.2f}^\circ,\; d={rec.d_nm:.1f}\,$nm",
            fontsize=10.5,
            fontweight="bold",
        )
        ax.set_ylim(-0.03, 1.04)
        ax.set_xlim(500.0, 660.0)
        ax.grid(True, alpha=0.25)
        ax.legend(loc="upper right", fontsize=8.0, framealpha=0.9)

    for ax in axes[1, :]:
        ax.set_xlabel("Wavelength $\\lambda$ (nm)", fontsize=10.5)
    for ax in axes[:, 0]:
        ax.set_ylabel("Total Reflectance $R_{\\mathrm{total}}(\\lambda)$", fontsize=10.5)

    fig.suptitle(
        "Stage 3 Held-Out 5-Fold CV Spectral Predictions on Track B (Shaded: 3× Target Windows)",
        fontsize=12.5,
        fontweight="bold",
        y=0.985,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    return chosen_ids


def plot_learning_curve_and_parity(
    lc_results: dict,
    track_b: list[DesignRecord],
    cv_summary: dict,
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 5.1))
    sizes = lc_results["sizes"]

    model_specs = [
        ("pca_gp", "PCA-GP", "#1f77b4", "o-"),
        ("scratch_nn", "Scratch FiLM NN", "#ff7f0e", "s--"),
        ("transfer_nn", "4D-Transfer FiLM NN", "#d62728", "^-"),
    ]

    # Panel A: Full-Spectrum RMSE vs N_train
    ax = axes[0]
    for key, label, col, fmt in model_specs:
        means = [lc_results["models"][key][str(n)]["full_rmse_mean"] for n in sizes]
        stds = [lc_results["models"][key][str(n)]["full_rmse_se"] for n in sizes]
        ax.errorbar(sizes, means, yerr=stds, fmt=fmt, color=col, lw=2.0, capsize=3.5, markersize=6, label=label)
    ax.set_title("A. Spectral Sample Efficiency (5-Fold Mean ± SE)", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("Track B Training Designs ($N_{\\mathrm{train}}$)", fontsize=10)
    ax.set_ylabel("Held-Out Full-Spectrum RMSE", fontsize=10)
    ax.set_xticks(sizes)
    ax.grid(True, alpha=0.28)
    ax.legend(fontsize=8.8)

    # Panel B: Score_2B MAE vs N_train
    ax = axes[1]
    for key, label, col, fmt in model_specs:
        means = [lc_results["models"][key][str(n)]["score_2b_mae_mean"] for n in sizes]
        stds = [lc_results["models"][key][str(n)]["score_2b_mae_se"] for n in sizes]
        ax.errorbar(sizes, means, yerr=stds, fmt=fmt, color=col, lw=2.0, capsize=3.5, markersize=6, label=label)
    ax.set_title("B. Physics Objective Sample Efficiency", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("Track B Training Designs ($N_{\\mathrm{train}}$)", fontsize=10)
    ax.set_ylabel("Held-Out $\\mathrm{Score}_{2\\mathrm{B}}$ MAE", fontsize=10)
    ax.set_xticks(sizes)
    ax.grid(True, alpha=0.28)
    ax.legend(fontsize=8.8)

    # Panel C: Score_2B Parity Plot across all 4 models
    ax = axes[2]
    s_true = np.array([r.score_2b for r in track_b], dtype=np.float64)
    parity_specs = [
        ("scalar_gp", "M1: Scalar GP", "#7f7f7f", "D", 38, 0.75),
        ("pca_gp", "M2: PCA-GP", "#1f77b4", "o", 42, 0.80),
        ("scratch_nn", "M3: Scratch NN", "#ff7f0e", "s", 40, 0.78),
        ("transfer_nn", "M4: 4D-Transfer NN", "#d62728", "^", 52, 0.90),
    ]
    ax.plot([-0.02, 0.60], [-0.02, 0.60], "k--", lw=1.2, alpha=0.6, label="Ideal $y = x$")
    for key, label, col, mk, sz, alp in parity_specs:
        m = cv_summary[key]
        s_pred = np.asarray(m["score_2b_pred"], dtype=np.float64)
        ax.scatter(
            s_true,
            s_pred,
            c=col,
            marker=mk,
            s=sz,
            alpha=alp,
            edgecolors="white",
            linewidths=0.4,
            label=f"{label} ($R^2={m['score_2b_r2']:.2f}$, $\\rho={m['score_2b_spearman']:.2f}$)",
        )
    ax.set_title("C. 5-Fold Out-of-Fold $\\mathrm{Score}_{2\\mathrm{B}}$ Parity", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("True RCWA4D $\\mathrm{Score}_{2\\mathrm{B}}$", fontsize=10)
    ax.set_ylabel("Predicted $\\mathrm{Score}_{2\\mathrm{B}}$", fontsize=10)
    ax.set_xlim(-0.02, 0.60)
    ax.set_ylim(-0.02, 0.60)
    ax.grid(True, alpha=0.28)
    ax.legend(loc="upper left", fontsize=7.6, framealpha=0.92)

    fig.suptitle(
        "Stage 3 Data-Efficiency Learning Curve & 4-Model Out-of-Fold Parity (Track B, 5-Fold CV)",
        fontsize=12.2,
        fontweight="bold",
        y=0.985,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def plot_dense_tunability_map(
    dense_res: dict,
    track_b: list[DesignRecord],
    out_path: Path,
) -> None:
    arr = dense_res["_arrays"]
    thetas = arr["thetas"]
    ds = arr["ds"]
    TH, DD = np.meshgrid(thetas, ds, indexing="ij")

    in_basin = [r for r in track_b if 10.0 <= r.theta_raw_deg <= 15.0 and 155.0 <= r.d_nm <= 185.0]
    b25 = next(r for r in track_b if r.track_eval_idx == 25)
    novel = dense_res["novel_candidate"]
    peak = dense_res["basin_peak"]

    fig, axes = plt.subplots(2, 2, figsize=(12.8, 9.6), sharex=True, sharey=True)
    panels = [
        (axes[0, 0], arr["lam_532"], "viridis", r"Predicted $\lambda_{532}$ (nm)", 532.0, "532.0 nm target"),
        (axes[0, 1], arr["lam_633"], "plasma", r"Predicted $\lambda_{633}$ (nm)", 633.0, "633.0 nm target"),
        (axes[1, 0], arr["R_633"], "magma", r"Predicted Peak $R_{633}$", 0.90, "R=0.90 contour"),
        (axes[1, 1], arr["Score_2B"], "inferno", r"Predicted $\mathrm{Score}_{2\mathrm{B}}$", 0.50, "Score=0.50 contour"),
    ]

    for ax, Z, cmap, title, clevel, clabel in panels:
        im = ax.pcolormesh(TH, DD, Z, shading="auto", cmap=cmap)
        cbar = fig.colorbar(im, ax=ax, pad=0.02)
        cbar.ax.tick_params(labelsize=8.5)

        if np.nanmin(Z) < clevel < np.nanmax(Z):
            cs = ax.contour(TH, DD, Z, levels=[clevel], colors="cyan", linewidths=1.8, linestyles="--")
            ax.clabel(cs, fmt=lambda _: clabel, fontsize=8.0, inline=True)

        # Overlay Stage 2B evaluated points inside basin
        ax.scatter(
            [r.theta_raw_deg for r in in_basin],
            [r.d_nm for r in in_basin],
            c="white",
            edgecolors="black",
            s=36,
            linewidths=0.9,
            zorder=5,
            label="Stage 2B RCWA4D pts",
        )
        ax.scatter(
            [b25.theta_raw_deg],
            [b25.d_nm],
            c="#00ff88",
            edgecolors="black",
            marker="*",
            s=190,
            linewidths=1.0,
            zorder=7,
            label=f"B #25 (S={b25.score_2b:.3f})",
        )
        ax.scatter(
            [novel["theta_deg"]],
            [novel["d_nm"]],
            c="#00d4ff",
            edgecolors="black",
            marker="P",
            s=120,
            linewidths=1.0,
            zorder=7,
            label=f"New Candidate (Ŝ={novel['Score_2B_pred']:.3f})",
        )
        ax.scatter(
            [peak["theta_deg"]],
            [peak["d_nm"]],
            c="#ffeb3b",
            edgecolors="black",
            marker="^",
            s=85,
            linewidths=0.9,
            zorder=6,
            label=f"Grid Peak (Ŝ={peak['Score_2B_pred']:.3f})",
        )
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.grid(True, alpha=0.22, color="white")

    axes[1, 1].legend(loc="lower right", fontsize=8.0, framealpha=0.92)
    for ax in axes[1, :]:
        ax.set_xlabel(r"Twist Angle $\theta$ ($^\circ$)", fontsize=10.5)
    for ax in axes[:, 0]:
        ax.set_ylabel(r"Air Gap $d$ (nm)", fontsize=10.5)

    name_map = {
        "pca_gp": "PCA + Multi-Output GP",
        "scratch_nn": "Scratch Spectral FiLM NN",
        "transfer_nn": "4D-Pretrained → Fine-Tuned Spectral FiLM NN",
    }
    fig.suptitle(
        f"Stage 3 Dense 100×100 Tunability & Inverse-Design Map — {name_map[dense_res['best_surrogate_model']]}\n"
        f"(10,000 Geometries × 264 Wavelengths in {dense_res['total_end_to_end_time_s']:.2f} s; "
        f"{dense_res['speedup_end_to_end']:,.0f}× Faster than RCWA4D)",
        fontsize=12.0,
        fontweight="bold",
        y=0.985,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.945])
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 7. Main End-to-End Stage 3 Execution
# ---------------------------------------------------------------------------
def main() -> None:
    t_total0 = time.perf_counter()
    torch.set_num_threads(min(6, os.cpu_count() or 4))
    seed_everything(SEED)

    print("=== Stage 3: Full-Spectrum Surrogate Modeling & 4D Transfer-Learning Benchmark ===")
    ds = build_unified_datasets()
    pretrain_records = ds["pretrain_records"]
    track_b = ds["track_B"]
    track_a = ds["track_A"]
    wvs_264 = ds["wvs_264"]
    target_win_mask = ds["target_win_mask"]
    loss_weights_264 = ds["loss_weights_264"]

    print("Dataset Summary:", json.dumps(ds["summary"], indent=2))

    # -----------------------------------------------------------------------
    # Step A: 4D Pretraining (140 geometries) + theta_eq >= 10° Ablation + Zero-Shot
    # -----------------------------------------------------------------------
    print("\n--- Phase A: 4D Pretraining (140 geometries, 44,080 pts) ---")
    model_pre_all, info_pre_all = pretrain_4d_model(
        pretrain_records,
        ds["pretrain_train_all_idx"],
        ds["pretrain_val_idx"],
        seed=SEED,
    )
    print(
        f"Pretrain ALL (140 geoms): best_ep={info_pre_all['best_epoch']}/{info_pre_all['epochs_ran']}, "
        f"val_loss={info_pre_all['best_val_loss']:.5f}, val_MAE={info_pre_all['val_mae']:.4f}, "
        f"val_RMSE={info_pre_all['val_rmse']:.4f}, time={info_pre_all['runtime_s']:.1f}s"
    )

    print("\n--- Phase A Ablation: 4D Pretraining filtered to theta_eq >= 10° (122 geometries) ---")
    model_pre_ge10, info_pre_ge10 = pretrain_4d_model(
        pretrain_records,
        ds["pretrain_train_ge10_idx"],
        ds["pretrain_val_idx"],
        seed=SEED,
    )
    print(
        f"Pretrain GE10 (122 geoms): best_ep={info_pre_ge10['best_epoch']}/{info_pre_ge10['epochs_ran']}, "
        f"val_loss={info_pre_ge10['best_val_loss']:.5f}, val_MAE={info_pre_ge10['val_mae']:.4f}, "
        f"val_RMSE={info_pre_ge10['val_rmse']:.4f}, time={info_pre_ge10['runtime_s']:.1f}s"
    )

    # Zero-shot evaluation on Track B and Track A (with & without seed #0)
    def _zero_shot_eval(model: SpectralFiLMNet, info: dict) -> dict:
        gm = np.asarray(info["geom_mean"], dtype=np.float32)
        gs = np.asarray(info["geom_std"], dtype=np.float32)
        res = {}
        for name, recs in [("track_B", track_b), ("track_A", track_a)]:
            R_pred = predict_track_nn(model, recs, gm, gs, zero_const_dims=False)
            met_all, _ = evaluate_spectral_predictions(recs, R_pred, wvs_264, target_win_mask)
            met_no0, _ = evaluate_spectral_predictions(recs[1:], R_pred[1:], wvs_264, target_win_mask)
            res[name] = {
                "all_36": {k: v for k, v in met_all.items() if k != "score_2b_pred"},
                "excl_seed0_35": {k: v for k, v in met_no0.items() if k != "score_2b_pred"},
            }
        return res

    zs_all = _zero_shot_eval(model_pre_all, info_pre_all)
    zs_ge10 = _zero_shot_eval(model_pre_ge10, info_pre_ge10)
    print(
        f"Zero-Shot (ALL 140) -> Track B MAE={zs_all['track_B']['all_36']['full_mae']:.4f} "
        f"(excl #0: {zs_all['track_B']['excl_seed0_35']['full_mae']:.4f}), "
        f"Track A MAE={zs_all['track_A']['all_36']['full_mae']:.4f}"
    )
    print(
        f"Zero-Shot (GE10 122) -> Track B MAE={zs_ge10['track_B']['all_36']['full_mae']:.4f} "
        f"(excl #0: {zs_ge10['track_B']['excl_seed0_35']['full_mae']:.4f}), "
        f"Track A MAE={zs_ge10['track_A']['all_36']['full_mae']:.4f}"
    )

    # Save 140-geometry pretrained checkpoint to pl-detection/results/stage3_pretrained_4d.pt
    pre_state_all = copy.deepcopy(model_pre_all.state_dict())
    pre_geom_mean = np.asarray(info_pre_all["geom_mean"], dtype=np.float32)
    pre_geom_std = np.asarray(info_pre_all["geom_std"], dtype=np.float32)
    torch.save(
        {
            "state_dict": pre_state_all,
            "geom_mean": pre_geom_mean,
            "geom_std": pre_geom_std,
            "arch": {
                "geom_dim": 4,
                "hidden_dim": HIDDEN_DIM,
                "n_blocks": N_FILM_BLOCKS,
                "n_fourier": N_FOURIER_FREQS,
                "f_min": FOURIER_F_MIN,
                "f_max": FOURIER_F_MAX,
                "f_center": F_CENTER,
                "f_scale": F_SCALE,
            },
            "pretrain_info": info_pre_all,
            "zero_shot": zs_all,
        },
        PRETRAIN_CKPT_PATH,
    )
    print(f"Saved 4D pretrained weights to {PRETRAIN_CKPT_PATH}")

    # -----------------------------------------------------------------------
    # Step B: 5-Fold Stratified Group-by-Design CV across all 4 Models
    # -----------------------------------------------------------------------
    print("\n--- Step B: 5-Fold Stratified Group-by-Design CV on Track B (36 designs) ---")
    splits = make_stratified_5fold_splits(track_b, n_folds=5, seed=SEED)
    fold_audit = []
    for f, (tr_i, va_i) in enumerate(splits):
        va_scores = [track_b[i].score_2b for i in va_i]
        fold_audit.append(
            {
                "fold": f,
                "n_train": int(len(tr_i)),
                "n_val": int(len(va_i)),
                "val_ids": [track_b[i].design_id for i in va_i],
                "val_score_max": float(max(va_scores)),
                "val_score_mean": float(np.mean(va_scores)),
            }
        )
        print(
            f"  Fold {f}: n_tr={len(tr_i)}, n_val={len(va_i)}, "
            f"val_max={max(va_scores):.4f}, val_ids={[track_b[i].design_id for i in va_i]}"
        )

    n_b = len(track_b)
    n_w = len(wvs_264)
    oof_scalar_gp = np.zeros(n_b, dtype=np.float64)
    oof_pca_gp = np.zeros((n_b, n_w), dtype=np.float64)
    oof_scratch_nn = np.zeros((n_b, n_w), dtype=np.float64)
    oof_transfer_disc = np.zeros((n_b, n_w), dtype=np.float64)
    oof_transfer_frozen = np.zeros((n_b, n_w), dtype=np.float64)

    pca_k_list = []
    pca_var_list = []
    scratch_epochs = []
    disc_epochs = []
    frozen_epochs = []
    per_fold_metrics = {k: [] for k in ("scalar_gp", "pca_gp", "scratch_nn", "transfer_disc", "transfer_frozen")}

    for f, (tr_i, va_i) in enumerate(splits):
        t_f0 = time.perf_counter()
        # Model 1: Scalar GP
        s_hat = fit_predict_scalar_gp_fold(track_b, tr_i, va_i, seed=SEED + 19 * f)
        oof_scalar_gp[va_i] = s_hat
        per_fold_metrics["scalar_gp"].append(evaluate_scalar_score_predictions([track_b[i] for i in va_i], s_hat))

        # Model 2: PCA + Multi-Output GP
        r_pca, pca_meta = fit_predict_pca_gp_fold(track_b, tr_i, va_i, seed=SEED + 23 * f)
        oof_pca_gp[va_i] = r_pca
        pca_k_list.append(pca_meta["n_components"])
        pca_var_list.append(pca_meta["explained_variance"])
        m_pca, _ = evaluate_spectral_predictions([track_b[i] for i in va_i], r_pca, wvs_264, target_win_mask)
        per_fold_metrics["pca_gp"].append(m_pca)

        # Model 3: Scratch Spectral FiLM NN
        r_scr, scr_meta = fit_predict_track_nn_fold(
            track_b, tr_i, va_i, loss_weights_264, mode="scratch", n_ensemble=2, seed=SEED + 31 * f
        )
        oof_scratch_nn[va_i] = r_scr
        scratch_epochs.append(scr_meta["refit_epochs"])
        m_scr, _ = evaluate_spectral_predictions([track_b[i] for i in va_i], r_scr, wvs_264, target_win_mask)
        per_fold_metrics["scratch_nn"].append(m_scr)

        # Model 4a: 4D-Transfer Full Discriminative LR
        r_disc, disc_meta = fit_predict_track_nn_fold(
            track_b,
            tr_i,
            va_i,
            loss_weights_264,
            mode="disc_lr",
            pretrained_state=pre_state_all,
            pretrained_geom_mean=pre_geom_mean,
            pretrained_geom_std=pre_geom_std,
            n_ensemble=2,
            seed=SEED + 37 * f,
        )
        oof_transfer_disc[va_i] = r_disc
        disc_epochs.append(disc_meta["refit_epochs"])
        m_disc, _ = evaluate_spectral_predictions([track_b[i] for i in va_i], r_disc, wvs_264, target_win_mask)
        per_fold_metrics["transfer_disc"].append(m_disc)

        # Model 4b: 4D-Transfer Frozen-Encoder Head Tuning
        r_frz, frz_meta = fit_predict_track_nn_fold(
            track_b,
            tr_i,
            va_i,
            loss_weights_264,
            mode="frozen_encoder",
            pretrained_state=pre_state_all,
            pretrained_geom_mean=pre_geom_mean,
            pretrained_geom_std=pre_geom_std,
            n_ensemble=2,
            seed=SEED + 41 * f,
        )
        oof_transfer_frozen[va_i] = r_frz
        frozen_epochs.append(frz_meta["refit_epochs"])
        m_frz, _ = evaluate_spectral_predictions([track_b[i] for i in va_i], r_frz, wvs_264, target_win_mask)
        per_fold_metrics["transfer_frozen"].append(m_frz)

        print(
            f"  Fold {f} ({time.perf_counter() - t_f0:.1f}s) | "
            f"PCA-GP RMSE={m_pca['full_rmse']:.4f} (k={pca_meta['n_components']}) | "
            f"Scratch RMSE={m_scr['full_rmse']:.4f} | "
            f"Transfer(disc) RMSE={m_disc['full_rmse']:.4f} | "
            f"Transfer(frz) RMSE={m_frz['full_rmse']:.4f}"
        )

    # Aggregate full out-of-fold metrics
    cv_scalar = evaluate_scalar_score_predictions(track_b, oof_scalar_gp)
    cv_pca, pm_pca = evaluate_spectral_predictions(track_b, oof_pca_gp, wvs_264, target_win_mask)
    cv_scratch, pm_scratch = evaluate_spectral_predictions(track_b, oof_scratch_nn, wvs_264, target_win_mask)
    cv_disc, pm_disc = evaluate_spectral_predictions(track_b, oof_transfer_disc, wvs_264, target_win_mask)
    cv_frozen, pm_frozen = evaluate_spectral_predictions(track_b, oof_transfer_frozen, wvs_264, target_win_mask)

    # Select winning fine-tuning strategy for Model 4 (by target_win_mae + full_rmse)
    if (cv_disc["target_win_mae"] + cv_disc["full_rmse"]) <= (cv_frozen["target_win_mae"] + cv_frozen["full_rmse"]):
        transfer_best_mode = "disc_lr"
        cv_transfer, pm_transfer, oof_transfer = cv_disc, pm_disc, oof_transfer_disc
        transfer_refit_epochs = int(round(float(np.mean(disc_epochs))))
    else:
        transfer_best_mode = "frozen_encoder"
        cv_transfer, pm_transfer, oof_transfer = cv_frozen, pm_frozen, oof_transfer_frozen
        transfer_refit_epochs = int(round(float(np.mean(frozen_epochs))))

    cv_summary = {
        "scalar_gp": cv_scalar,
        "pca_gp": cv_pca,
        "scratch_nn": cv_scratch,
        "transfer_nn": cv_transfer,
        "transfer_disc_lr": cv_disc,
        "transfer_frozen_encoder": cv_frozen,
        "transfer_best_strategy": transfer_best_mode,
        "pca_components_per_fold": pca_k_list,
        "pca_explained_var_per_fold": [round(x, 5) for x in pca_var_list],
        "nn_refit_epochs_mean": {
            "scratch_nn": float(np.mean(scratch_epochs)),
            "transfer_disc_lr": float(np.mean(disc_epochs)),
            "transfer_frozen_encoder": float(np.mean(frozen_epochs)),
        },
    }

    print("\n=== 5-Fold Out-of-Fold CV Summary (Track B, N=36) ===")
    for name in ("scalar_gp", "pca_gp", "scratch_nn", "transfer_disc_lr", "transfer_frozen_encoder"):
        m = cv_summary[name]
        print(
            f"  {name:24s} | RMSE={str(round(m['full_rmse'],4)) if m['full_rmse'] is not None else '  N/A ':>6s} | "
            f"WinMAE={str(round(m['target_win_mae'],4)) if m['target_win_mae'] is not None else '  N/A ':>6s} | "
            f"ScoreMAE={m['score_2b_mae']:.4f} | R2={m['score_2b_r2']:.3f} | rho={m['score_2b_spearman']:.3f}"
        )
    print(f"  -> Winning Transfer Strategy: {transfer_best_mode}")

    # -----------------------------------------------------------------------
    # Step C: Data-Efficiency & Negative-Transfer Learning Curve
    # -----------------------------------------------------------------------
    print("\n--- Step C: Learning Curve (N_train in {6, 12, 18, 24, 29}, 5-fold averaged) ---")
    lc_sizes = [6, 12, 18, 24, 29]
    scores_b = np.array([r.score_2b for r in track_b], dtype=np.float64)
    lc_raw: dict[str, dict[int, list[dict]]] = {
        "pca_gp": {n: [] for n in lc_sizes},
        "scratch_nn": {n: [] for n in lc_sizes},
        "transfer_nn": {n: [] for n in lc_sizes},
    }

    for f, (tr_i, va_i) in enumerate(splits):
        subsets = make_nested_stratified_subsets(tr_i, scores_b, lc_sizes, seed=SEED + 100 * f)
        va_recs = [track_b[i] for i in va_i]
        for n_sub in lc_sizes:
            if n_sub == 29:
                # Directly reuse full 5-fold CV fold metrics (exact same split!)
                lc_raw["pca_gp"][n_sub].append(per_fold_metrics["pca_gp"][f])
                lc_raw["scratch_nn"][n_sub].append(per_fold_metrics["scratch_nn"][f])
                t_key = "transfer_disc" if transfer_best_mode == "disc_lr" else "transfer_frozen"
                lc_raw["transfer_nn"][n_sub].append(per_fold_metrics[t_key][f])
                continue

            sub_idx = subsets[n_sub]
            r_p, _ = fit_predict_pca_gp_fold(track_b, sub_idx, va_i, seed=SEED + 50 * f + n_sub)
            m_p, _ = evaluate_spectral_predictions(va_recs, r_p, wvs_264, target_win_mask)
            lc_raw["pca_gp"][n_sub].append(m_p)

            r_s, _ = fit_predict_track_nn_fold(
                track_b, sub_idx, va_i, loss_weights_264, mode="scratch", n_ensemble=1, seed=SEED + 60 * f + n_sub
            )
            m_s, _ = evaluate_spectral_predictions(va_recs, r_s, wvs_264, target_win_mask)
            lc_raw["scratch_nn"][n_sub].append(m_s)

            r_t, _ = fit_predict_track_nn_fold(
                track_b,
                sub_idx,
                va_i,
                loss_weights_264,
                mode=transfer_best_mode,
                pretrained_state=pre_state_all,
                pretrained_geom_mean=pre_geom_mean,
                pretrained_geom_std=pre_geom_std,
                n_ensemble=1,
                seed=SEED + 70 * f + n_sub,
            )
            m_t, _ = evaluate_spectral_predictions(va_recs, r_t, wvs_264, target_win_mask)
            lc_raw["transfer_nn"][n_sub].append(m_t)

    lc_summary: dict = {"sizes": lc_sizes, "models": {}, "transfer_delta_vs_scratch": {}}
    for m_key in ("pca_gp", "scratch_nn", "transfer_nn"):
        lc_summary["models"][m_key] = {}
        for n_sub in lc_sizes:
            vals_rmse = [x["full_rmse"] for x in lc_raw[m_key][n_sub]]
            vals_wmae = [x["target_win_mae"] for x in lc_raw[m_key][n_sub]]
            vals_smae = [x["score_2b_mae"] for x in lc_raw[m_key][n_sub]]
            lc_summary["models"][m_key][str(n_sub)] = {
                "full_rmse_mean": float(np.mean(vals_rmse)),
                "full_rmse_std": float(np.std(vals_rmse, ddof=1)),
                "full_rmse_se": float(np.std(vals_rmse, ddof=1) / np.sqrt(len(vals_rmse))),
                "target_win_mae_mean": float(np.mean(vals_wmae)),
                "score_2b_mae_mean": float(np.mean(vals_smae)),
                "score_2b_mae_std": float(np.std(vals_smae, ddof=1)),
                "score_2b_mae_se": float(np.std(vals_smae, ddof=1) / np.sqrt(len(vals_smae))),
            }

    for n_sub in lc_sizes:
        s_m = lc_summary["models"]["scratch_nn"][str(n_sub)]
        t_m = lc_summary["models"]["transfer_nn"][str(n_sub)]
        lc_summary["transfer_delta_vs_scratch"][str(n_sub)] = {
            "rmse_gain_pos_is_better": float(s_m["full_rmse_mean"] - t_m["full_rmse_mean"]),
            "rmse_rel_pct": float((s_m["full_rmse_mean"] - t_m["full_rmse_mean"]) / s_m["full_rmse_mean"] * 100.0),
            "score_mae_gain_pos_is_better": float(s_m["score_2b_mae_mean"] - t_m["score_2b_mae_mean"]),
        }
        print(
            f"  N={n_sub:2d} | PCA-GP RMSE={lc_summary['models']['pca_gp'][str(n_sub)]['full_rmse_mean']:.4f} | "
            f"Scratch RMSE={s_m['full_rmse_mean']:.4f} | Transfer RMSE={t_m['full_rmse_mean']:.4f} "
            f"(Δ={s_m['full_rmse_mean'] - t_m['full_rmse_mean']:+.4f})"
        )

    # -----------------------------------------------------------------------
    # Step D: Dense 100x100 Basin Map + Speedup Benchmark (Best Full-Spectrum Model)
    # -----------------------------------------------------------------------
    # Pick best full-spectrum surrogate objectively by composite rank on full_rmse, target_win_mae, score_2b_mae
    spec_candidates = ["pca_gp", "scratch_nn", "transfer_nn"]
    best_full_spec = min(
        spec_candidates,
        key=lambda k: (
            cv_summary[k]["target_win_mae"] + cv_summary[k]["full_rmse"] + 0.5 * cv_summary[k]["score_2b_mae"]
        ),
    )
    print(f"\n--- Step D: Dense 100x100 Basin Map using winning full-spectrum surrogate: {best_full_spec} ---")
    best_refit_ep = (
        int(round(float(np.mean(scratch_epochs))))
        if best_full_spec == "scratch_nn"
        else transfer_refit_epochs
    )
    dense_res = evaluate_dense_basin_map(
        best_model_name=best_full_spec,
        track_b=track_b,
        wvs_264=wvs_264,
        loss_weights_264=loss_weights_264,
        pretrained_state=pre_state_all,
        pretrained_geom_mean=pre_geom_mean,
        pretrained_geom_std=pre_geom_std,
        transfer_best_mode=transfer_best_mode,
        best_refit_epochs=best_refit_ep,
        n_grid=100,
    )
    print(
        f"  Dense 100x100 ({dense_res['n_geometries']} geoms): "
        f"spectral_inf={dense_res['spectral_inference_time_s']:.3f}s ({dense_res['speedup_spectral_only']:,.0f}x), "
        f"end_to_end={dense_res['total_end_to_end_time_s']:.3f}s ({dense_res['speedup_end_to_end']:,.0f}x)"
    )
    print("  Basin Peak:", json.dumps(dense_res["basin_peak"], indent=2))
    print("  Novel Candidate:", json.dumps(dense_res["novel_candidate"], indent=2))

    # -----------------------------------------------------------------------
    # Step E: Generate Diagnostic Plots & Save Machine-Readable JSON
    # -----------------------------------------------------------------------
    print("\n--- Step E: Saving Diagnostic Plots & stage3_metrics.json ---")
    chosen_ids = plot_cv_spectra_comparison(
        track_b,
        wvs_264,
        {"pca_gp": oof_pca_gp, "scratch_nn": oof_scratch_nn, "transfer_nn": oof_transfer},
        {"pca_gp": pm_pca, "scratch_nn": pm_scratch, "transfer_nn": pm_transfer},
        PLOT_SPECTRA_PATH,
    )
    plot_learning_curve_and_parity(lc_summary, track_b, cv_summary, PLOT_LC_PARITY_PATH)
    plot_dense_tunability_map(dense_res, track_b, PLOT_DENSE_MAP_PATH)

    dense_json = {k: v for k, v in dense_res.items() if k != "_arrays"}
    payload = {
        "stage": "3",
        "seed": SEED,
        "total_runtime_s": float(time.perf_counter() - t_total0),
        "dataset_summary": ds["summary"],
        "cv_folds": fold_audit,
        "pretraining": {
            "all_140_geoms": info_pre_all,
            "filtered_theta_ge10_122_geoms": info_pre_ge10,
            "zero_shot_all_140": zs_all,
            "zero_shot_theta_ge10_122": zs_ge10,
            "theta_filter_delta": {
                "val_loss_diff_ge10_minus_all": float(info_pre_ge10["best_val_loss"] - info_pre_all["best_val_loss"]),
                "val_mae_diff_ge10_minus_all": float(info_pre_ge10["val_mae"] - info_pre_all["val_mae"]),
                "track_B_zs_mae_diff_ge10_minus_all": float(
                    zs_ge10["track_B"]["all_36"]["full_mae"] - zs_all["track_B"]["all_36"]["full_mae"]
                ),
                "track_A_zs_mae_diff_ge10_minus_all": float(
                    zs_ge10["track_A"]["all_36"]["full_mae"] - zs_all["track_A"]["all_36"]["full_mae"]
                ),
            },
        },
        "cv_benchmark_5fold": cv_summary,
        "learning_curve": lc_summary,
        "dense_basin_map": dense_json,
        "spectra_comparison_designs": chosen_ids,
        "artifacts": {
            "pretrained_checkpoint": str(PRETRAIN_CKPT_PATH),
            "metrics_json": str(METRICS_JSON_PATH),
            "plot_spectra": str(PLOT_SPECTRA_PATH),
            "plot_lc_parity": str(PLOT_LC_PARITY_PATH),
            "plot_dense_map": str(PLOT_DENSE_MAP_PATH),
        },
    }
    METRICS_JSON_PATH.write_text(json.dumps(payload, indent=2))
    print(f"Done in {payload['total_runtime_s']:.1f} s. Wrote {METRICS_JSON_PATH}")


if __name__ == "__main__":
    main()

