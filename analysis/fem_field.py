#!/usr/bin/env python3
"""Reduced-order field model of the two-channel U-bend bioreactor, visualized like a
lumen-only CFD's Fig 3 (pressure / velocity / Reynolds), but anchored to our own data.

Geometry: two 1.8 mm lumens (arterial + venous, from the measured gel-channel bore) run
through a 5% GelMA chamber, joined by a U-bend at the top (ports at the bottom). The gel
fills the chamber to a partial fill line (from the video); the cap near the U-bend is
unfilled media. Organoid wells sit along the gel between the lumens.

Field solve (NOT full Navier-Stokes -- a reduced-order Laplace/Darcy solve):
  * Pressure: the two lumens are Dirichlet boundaries whose per-leg pressure comes from the
    three in-line sensor taps (arterial/port 9.26, U-bend 1.90, venous/port 1.33 mmHg p2p).
    Laplace is solved for the trans-gel pressure field; the trans-gel flow (Darcy, -grad P)
    is shown as streamlines (artery -> gel -> vein), densest at the inlet, ~0 at the U-bend.
  * Velocity / Reynolds: the 1.8 mm lumens carry v = Q/A (mean 2.4 cm/s, Re 42; peak systole
    ~5x -> 11.8 cm/s, Re ~212). Gel flow is ~1e-4 of the channel flow and reads ~0.

Why the gel barely flows (and why leakage can't drive the gradient): 5% GelMA Darcy
permeability k ~ 1e-16..1e-15 m^2 (Miri et al. 2018 Acta Biomater 77:38, doi
10.1016/j.actbio.2018.07.006; Rahman et al. 2024 Lab Chip 24:422, doi 10.1039/D3LC00886J).
Elastic/compressive modulus E ~ a few kPa at 5% (Nichol et al. 2010 Biomaterials 31:5536,
doi 10.1016/j.biomaterials.2010.03.064; Vigata et al. 2020 Polymers 12:501, doi
10.3390/polym12020501; Yue et al. 2015 Biomaterials 73:254, doi
10.1016/j.biomaterials.2015.08.045) -- the compliance that actually sets the pulse.

NOTE: arterial (inlet) side = the SMALLER-bore port (measured ~2 mm left vs ~3.5 mm right
STL barb), so artery is on the LEFT here. Gradient SHAPE for the
organoid-level trans-gel dP is better taken from imaging (gel_pressure_sim.compartments);
this figure is the absolute lumen field.

    python analysis/fem_field.py --out sim                 # peak systole (default)
    python analysis/fem_field.py --out sim --mean          # mean flow
    python analysis/fem_field.py --out sim --fill 0.7      # gel fill fraction
"""
from __future__ import annotations
import argparse, os
import numpy as np

TAP_IN, TAP_MID, TAP_OUT = 9.26, 1.90, 1.33   # sensor taps, mmHg p2p
Q_MEAN, D_LUMEN, PEAK = 0.06e-6, 1.8e-3, 5.0   # m^3/s, m, peak/mean flow ratio


def solve(out, peak=True, fill_frac=0.72):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt, matplotlib.cm as cm
    import scipy.sparse as sp, scipy.sparse.linalg as spla
    os.makedirs(out, exist_ok=True)
    Nx, Ny = 221, 341
    x = np.linspace(-20, 20, Nx); y = np.linspace(0, 68, Ny); dx = x[1]-x[0]
    X, Y = np.meshgrid(x, y)
    AX, VX, RL = -5.0, 5.0, D_LUMEN*1e3/2       # artery LEFT (smaller-bore inlet), vein RIGHT
    ytop, ybot = 60.0, 5.0
    chA = (np.abs(X-AX) < RL) & (Y > ybot) & (Y < ytop)
    chV = (np.abs(X-VX) < RL) & (Y > ybot) & (Y < ytop)
    ub = (np.abs(np.hypot(X, Y-ytop) - 5.0) < RL) & (Y >= ytop-0.5)
    chan = chA | chV | ub
    cham = ((X/16.0)**2 + ((Y-34)/20.0)**2) < 1.0
    yfill = 14 + fill_frac*40
    gel = cham & (Y < yfill) & ~chan
    media = cham & (Y >= yfill)
    Part = np.interp(Y, [ybot, ytop], [TAP_IN, TAP_MID])
    Pven = np.interp(Y, [ybot, ytop], [TAP_OUT, TAP_MID])
    def bc(j, i):
        if chA[j, i]: return Part[j, i]
        if chV[j, i]: return Pven[j, i]
        if ub[j, i]:  return TAP_MID
        return None
    idx = -np.ones((Ny, Nx), int); k = 0
    for j in range(Ny):
        for i in range(Nx):
            if gel[j, i]: idx[j, i] = k; k += 1
    A = sp.lil_matrix((k, k)); b = np.zeros(k)
    for j in range(Ny):
        for i in range(Nx):
            if idx[j, i] < 0: continue
            m = idx[j, i]; diag = 0
            for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                ii, jj = i+di, j+dj
                if 0 <= ii < Nx and 0 <= jj < Ny:
                    v = bc(jj, ii)
                    if gel[jj, ii]: diag += 1; A[m, idx[jj, ii]] = 1
                    elif v is not None: diag += 1; b[m] -= v
            A[m, m] = -max(diag, 1)
    Psol = spla.spsolve(A.tocsr(), b)
    Pf = np.full((Ny, Nx), np.nan)
    for j in range(Ny):
        for i in range(Nx):
            if idx[j, i] >= 0: Pf[j, i] = Psol[idx[j, i]]
            elif chA[j, i]: Pf[j, i] = Part[j, i]
            elif chV[j, i]: Pf[j, i] = Pven[j, i]
            elif ub[j, i]:  Pf[j, i] = TAP_MID
    Ach = np.pi*D_LUMEN**2/4; v_ch = Q_MEAN/Ach*100; Re_ch = 1000*(v_ch/100)*D_LUMEN/1e-3
    fac = PEAK if peak else 1.0; v_d, Re_d = v_ch*fac, Re_ch*fac
    gy, gx = np.gradient(-np.nan_to_num(Pf), dx); gx[~gel] = np.nan; gy[~gel] = np.nan
    Vf = np.full((Ny, Nx), np.nan); Vf[gel] = np.hypot(np.nan_to_num(gx), np.nan_to_num(gy))[gel]
    Vf[gel] = Vf[gel]/np.nanmax(Vf[gel])*(v_d*1e-3); Vf[chan] = v_d
    Rf = np.full((Ny, Nx), np.nan); Rf[gel] = 0.0; Rf[chan] = Re_d
    orgs = [(0, 21), (0, 29), (0, 37), (0, 44)]
    ext = [x.min(), x.max(), y.min(), y.max()]
    def dec(ax):
        ax.contour(X, Y, cham.astype(float), [0.5], colors="k", linewidths=1.0)
        ax.imshow(np.where(media, 1.0, np.nan), extent=ext, origin="lower", cmap=cm.Greys, vmin=0, vmax=3, alpha=0.35)
        ax.axhline(yfill, color="0.3", lw=0.8, ls=":")
        ax.text(AX, 1.5, "Artery\n(inlet, small bore)", color="w", ha="center", va="bottom", fontsize=6.8, fontweight="bold")
        ax.text(VX, 1.5, "Vein\n(outlet, large bore)", color="w", ha="center", va="bottom", fontsize=6.8, fontweight="bold")
        ax.text(0, ytop+5, "U-bend", ha="center", fontsize=8)
        for ox, oy in orgs: ax.plot(ox, oy, "o", mfc="none", mec="k", ms=8, mew=1.2)
        ax.set_xticks([]); ax.set_yticks([]); ax.set_xlim(-20, 20); ax.set_ylim(0, 68); ax.set_aspect("equal")
    fig, ax = plt.subplots(1, 3, figsize=(15, 7.5))
    tag = "PEAK systole" if peak else "mean flow"
    im0 = ax[0].imshow(Pf, extent=ext, origin="lower", cmap="RdBu_r", vmin=TAP_OUT, vmax=TAP_IN, aspect="equal")
    ax[0].streamplot(x, y, np.nan_to_num(gx), np.nan_to_num(gy), color="k", density=1.1, linewidth=0.6, arrowsize=0.7)
    dec(ax[0]); plt.colorbar(im0, ax=ax[0], fraction=0.046, pad=0.02, label="ΔP amplitude (mmHg)")
    ax[0].set_title("a  Pressure field + trans-gel flow streamlines", fontsize=10)
    im1 = ax[1].imshow(Vf, extent=ext, origin="lower", cmap="viridis", vmin=0, vmax=v_d*1.05, aspect="equal")
    dec(ax[1]); plt.colorbar(im1, ax=ax[1], fraction=0.046, pad=0.02, label="velocity (cm/s)")
    ax[1].set_title("b  Velocity — %s (lumen %.1f cm/s; gel ~0)" % (tag, v_d), fontsize=10)
    im2 = ax[2].imshow(Rf, extent=ext, origin="lower", cmap="inferno", vmin=0, vmax=Re_d*1.05, aspect="equal")
    dec(ax[2]); plt.colorbar(im2, ax=ax[2], fraction=0.046, pad=0.02, label="Reynolds")
    ax[2].set_title("c  Reynolds — %s ~%.0f" % (tag, Re_d), fontsize=10)
    fig.suptitle("Reduced-order FEM field (%s) — 1.8 mm lumens through 5%% GelMA, gel partial-fill, U-bend up\n"
                 "Laplace/Darcy, sensor-anchored lumen BCs; trans-gel ΔP largest at inlet, ~0 at U-bend; arterial = smaller-bore port (left)" % tag,
                 y=1.0, fontsize=10)
    fig.tight_layout(); fig.savefig(f"{out}/fem_field.png", dpi=150, bbox_inches="tight")
    print("wrote %s/fem_field.png (%s): lumen v=%.1f cm/s Re=%.0f, gel cells=%d, fill=%.0f%%"
          % (out, tag, v_d, Re_d, int(gel.sum()), fill_frac*100))


def main(argv=None):
    ap = argparse.ArgumentParser(description="Reduced-order bioreactor field visualization.")
    ap.add_argument("--out", default="sim")
    ap.add_argument("--mean", action="store_true", help="mean flow instead of peak systole")
    ap.add_argument("--fill", type=float, default=0.72, help="gel fill fraction of chamber height")
    a = ap.parse_args(argv)
    solve(a.out, peak=not a.mean, fill_frac=a.fill)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
