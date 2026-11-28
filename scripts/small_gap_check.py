"""N=2 vs N=3 (and N=4 on the smallest gap) for pilot designs with gaps under 50 nm.

Usage: python -m scripts.small_gap_check
"""
import json
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np

from scripts.pillar_dataset import run
from scripts.pilot_report import dT, win
from scripts.pillar_ga import ROOT

OUT = os.path.join(ROOT, "datasets", "raw", "pillar_pilot40")

if __name__ == "__main__":
    D = json.load(open(os.path.join(OUT, "designs.json")))
    geo = np.array(D["geo"])
    small = [int(k) for k in np.argsort(geo[:, 4]) if geo[k, 4] < 50]
    lam3 = np.arange(550, 850.01, 1.0)
    for k in small:
        run(os.path.join(OUT, f"d{k:03d}_N3_normal.npz"), geo[k], lam3, 3, 0.0, 0.0, D["meta"])
    k = small[0]
    d2 = np.load(os.path.join(OUT, f"d{k:03d}_N2_normal.npz"))
    c = float(np.round(d2["lam"][np.argmax(np.abs(dT(d2)))]))
    lam4 = np.arange(c - 15, c + 15.01, 1.0)
    run(os.path.join(OUT, f"d{k:03d}_N4_normal_window.npz"), geo[k], lam4, 4, 0.0, 0.0, D["meta"])
    for k in small:
        d2, d3 = (np.load(os.path.join(OUT, f"d{k:03d}_N{n}_normal.npz")) for n in (2, 3))
        m = np.isin(np.round(d2["lam"], 3), np.round(d3["lam"], 3))
        a, b = dT(d2)[m], dT(d3)
        cc = [np.corrcoef(np.roll(d2["T0"][m].sum(1), s)[10:-10], d3["T0"].sum(1)[10:-10])[0, 1] for s in range(-8, 9)]
        print(f"d{k:03d} gap {geo[k, 4]:.1f}: max|dT| N2 {np.abs(a).max():.3f} N3 {np.abs(b).max():.3f}, "
              f"max|diff| {np.abs(a - b).max():.3f}, 5nm N2 {win(d3['lam'], a):.3f} N3 {win(d3['lam'], b):.3f}, "
              f"shift {np.argmax(cc) - 8:+d} nm corr {max(cc):.3f}", flush=True)
    k = small[0]
    d4 = np.load(os.path.join(OUT, f"d{k:03d}_N4_normal_window.npz"))
    for n in (2, 3):
        d = np.load(os.path.join(OUT, f"d{k:03d}_N{n}_normal.npz"))
        m = np.isin(np.round(d["lam"], 3), np.round(d4["lam"], 3))
        print(f"d{k:03d} window {d4['lam'][0]:.0f}-{d4['lam'][-1]:.0f}: N{n} vs N4 max|dT diff| "
              f"{np.abs(dT(d)[m] - dT(d4)).max():.3f}, peak N{n} {np.abs(dT(d)[m]).max():.3f} N4 {np.abs(dT(d4)).max():.3f}")
    print("DONE")
