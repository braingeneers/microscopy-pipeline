#!/usr/bin/env python3
"""Gel-scaled pressure and seepage figures: colour limits chosen for the GEL interior, so the
perfusate channels (and any gel above the limit) are drawn as a flat 'off-scale' colour.

    python analysis/gel_cavity_gelscale.py --out OUTDIR [pressure flow]
"""
from __future__ import annotations
import argparse, os, sys
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, matplotlib.cm as cm
from matplotlib.colors import Normalize, LogNorm
from matplotlib.patches import Patch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gel_cavity_core as C
import gel_cavity_scene as S
from gel_cavity_core import M, log, PH_PEAK

OFF = np.array([0.55, 0.13, 0.36])          # flat "off-scale" colour (plum): perfusate, and gel above the limit
OFFH = "#8c215c"
PKP = 0.0                                              # set in main(): peak lumen pressure at the inlet (mmHg above outlet diastolic)

def plane_grid(axis, val, step=0.1):
    """gel points of a cut plane: P [nu,nv,3], gel mask."""
    u0, v0, res, cls = C.cap_texture(axis, val); o = [k for k in range(3) if k != axis]
    gu = np.arange(C.BB_LO[o[0]], C.BB_HI[o[0]], step); gv = np.arange(C.BB_LO[o[1]], C.BB_HI[o[1]], step)
    U, V = np.meshgrid(gu, gv, indexing="ij"); P = np.zeros(U.shape + (3,)); P[..., axis] = val; P[..., o[0]] = U; P[..., o[1]] = V
    iu = np.clip(np.round((U - u0) / res).astype(int), 0, cls.shape[0] - 1); iv = np.clip(np.round((V - v0) / res).astype(int), 0, cls.shape[1] - 1)
    return P, cls[iu, iv] == 2

def contours(ax, vis, axis, val, ph, levels, fmt="%g", label_every=2, color="k"):
    P, gm = plane_grid(axis, val); p = C.gel_pressure_at(P.reshape(-1, 3), ph).reshape(gm.shape)
    xy = C.project(vis, P.reshape(-1, 3)).reshape(gm.shape + (2,)); Z = np.ma.masked_where(~gm | (p > levels[-1] * 1.0001), p)
    xl, yl = ax.get_xlim(), ax.get_ylim()
    cs = ax.contour(xy[..., 0], xy[..., 1], Z, levels=levels, colors=color, linewidths=0.8, alpha=0.85)
    try: ax.clabel(cs, cs.levels[::label_every], fmt=fmt, fontsize=7.5, inline=True, inline_spacing=2)
    except Exception as e: log("clabel failed", e)
    ax.set_xlim(xl); ax.set_ylim(yl)

def gel_cmap(base):
    c = base.copy(); c.set_bad(OFF); return c            # gel above the limit saturates at the darkest colour of the map

def txt2(ax, vis, P, s, dy=0, **kw):
    import matplotlib.patheffects as pe
    p = C.project(vis, np.asarray(P, float)); t = ax.text(p[0], p[1] + dy, s, ha="center", va="center", color="white", weight="bold", fontsize=9, **kw)
    t.set_path_effects([pe.Stroke(linewidth=2.2, foreground="0.1"), pe.Normal()])

# ───────────────────────── pressure ─────────────────────────
def fig_pressure():
    V = S.views(); ph = PH_PEAK; PW, PH_ = 1000, 720
    cuts = [("z = %.1f mm (lumen-axis height)" % M.ZL, "gA", V["zcut_obl"], 2, M.ZL),
            ("y = 3 mm cross-section", "gB", V["ycut"], 1, 3.0),
            ("x = %.1f mm, lengthwise along the arterial lumen" % M.LUM["art"]["x"], "gC", V["xcut"], 0, M.LUM["art"]["x"])]
    RE = C.ANCHOR == "reanchor"
    rows = [(0.0, 1.5), (0.2, 0.8)] if RE else [(0.0, 2.0), (0.0, 0.5)]                  # (low, high) colour limits, mmHg
    rows = [(lo, hi, None, "%.2g") for lo, hi in rows]
    fig = plt.figure(figsize=(21, 11.6), facecolor="white")
    gs = fig.add_gridspec(2, 3, left=0.01, right=0.915, top=0.80, bottom=0.04, wspace=0.03, hspace=0.12)
    for r, (lo, hi, lev, fmt) in enumerate(rows):
        norm = Normalize(lo, hi); cmap = gel_cmap(S.CM_P)
        gel = lambda P, norm=norm, cmap=cmap: cmap(norm(C.gel_pressure_at(P, ph)))[:, :3]
        flu = lambda P: np.broadcast_to(OFF, P.shape)
        for c, (name, key, kw, ax_, val) in enumerate(cuts):
            v = S.get_vis(key + "p", W=PW, Hh=PH_, ss=3, **kw); img = C.shade(v, gel, flu, mfp=5.0)
            ax = fig.add_subplot(gs[r, c]); S.panel(ax, img, "%s   [colour scale %g–%g mmHg]" % ("ABCDEF"[3 * r + c] + "  " + name, lo, hi))
            if c == 1:
                txt2(ax, v, [M.LUM["art"]["x"], 3, M.ZL], "arterial\nlumen", dy=-62)
                txt2(ax, v, [M.LUM["ven"]["x"], 3, M.ZL], "venous\nlumen", dy=-62)
            log("pressure gelscale", r, c)
        cax = fig.add_axes([0.93, 0.56 - 0.45 * r, 0.011, 0.28])
        cb = fig.colorbar(cm.ScalarMappable(cmap=cmap, norm=norm), cax=cax, extend="max"); cb.set_label("gel pressure (mmHg gauge; media head +%.2f)" % C.P_TOP if RE else "gel pressure above outlet diastolic (mmHg)", fontsize=9.5)
        cb.ax.text(0.5, 1.0 + 0.06, "above %g:\nsaturated" % hi, transform=cb.ax.transAxes, fontsize=8.5, ha="center")
    fig.legend(handles=[Patch(color=OFF, label="OFF SCALE: perfusate in the channels (up to %.2f mmHg), flat colour; gel above the limit saturates dark blue" % PKP)],
               loc="lower right", bbox_to_anchor=(0.915, 0.0), fontsize=9.5, ncol=1, frameon=False)
    fig.text(0.01, 0.99, "Gel-scaled pressure at peak systole — colour limits set for the gel interior (top %g–%g mmHg, bottom %g–%g mmHg)" % (rows[0][0], rows[0][1], rows[1][0], rows[1][1]), fontsize=16, va="top", weight="bold")
    if RE: fig.text(0.01, 0.958, S.wrapp(S.subtitle_re() + "\nGel-scaled view of the same field as final_pressure.png (Laplace in the gel; lumen walls = model pressure, free top = media head).  Peak lumen pressure %.2f mmHg is off scale (plum) in the channels; the bottom row zooms the far field toward the media-head level." % PKP), fontsize=9.2, va="top", color="0.25", linespacing=1.35)
    else: fig.text(0.01, 0.958, "Same field as final_pressure.png (anchored model: sensor amplitudes + imaging per-organoid gradient; Laplace in the gel, free top surface p = 0), only re-scaled.  "
             "The channels are far above the gel limits and are deliberately blown out.\nGel at the lumen walls is 0–%.1f mmHg, so the dark-blue saturated gel hugs the arterial lumen (top row) and "
             "fills most of the arterial half (bottom row); the bottom row resolves the far-field gel and the free-surface zero." % PKP, fontsize=9.8, va="top", color="0.25", linespacing=1.35)
    fig.savefig(f"{OUT}/final_pressure_gelscale.png", dpi=100); plt.close(fig); log("wrote final_pressure_gelscale.png")

# ───────────────────────── flow ─────────────────────────
N_G = LogNorm(1e-7, 1e-4)
def sized_arrows(ax, vis, axis, val, ph, spacing, lmax, min_inplane=0.35):
    u0, v0, res, cls = C.cap_texture(axis, val); o = [k for k in range(3) if k != axis]
    gu = np.arange(C.BB_LO[o[0]], C.BB_HI[o[0]], spacing) + spacing * 0.37; gv = np.arange(C.BB_LO[o[1]], C.BB_HI[o[1]], spacing) + spacing * 0.41
    U, V = np.meshgrid(gu, gv, indexing="ij"); P = np.zeros(U.shape + (3,)); P[..., axis] = val; P[..., o[0]] = U; P[..., o[1]] = V; P = P.reshape(-1, 3)
    iu = np.clip(np.round((P[:, o[0]] - u0) / res).astype(int), 0, cls.shape[0] - 1); iv = np.clip(np.round((P[:, o[1]] - v0) / res).astype(int), 0, cls.shape[1] - 1)
    P = P[S.ndi_erode(cls == 2, int(0.5 / res))[iu, iv]]
    q = C.gel_seepage_at(P, ph, vector=True); qn = np.linalg.norm(q, axis=1) + 1e-30
    qi = q.copy(); qi[:, axis] = 0; fr = np.linalg.norm(qi, axis=1) / qn; ok = (fr > min_inplane) & (qn > 1e-7); P = P[ok]; qi = qi[ok]; qn = qn[ok]
    d = qi / np.linalg.norm(qi, axis=1)[:, None]
    L = lmax * (0.18 + 0.82 * np.clip(np.log10(qn / 1e-7) / 3.0, 0, 1))[:, None]       # length ~ log10 |q| over the 1e-7..1e-4 scale
    p0 = C.project(vis, P - d * L / 2); p1 = C.project(vis, P + d * L / 2); xl, yl = ax.get_xlim(), ax.get_ylim()
    ax.quiver(p0[:, 0], p0[:, 1], p1[:, 0] - p0[:, 0], p1[:, 1] - p0[:, 1], angles="xy", scale_units="xy", scale=1, color="k", width=0.0024,
              headwidth=4.0, headlength=4.4, headaxislength=3.8, alpha=0.9, zorder=5)
    ax.set_xlim(xl); ax.set_ylim(yl)

def wall_flux_phase(ph):
    c = C.gel_coeffs(ph); pg = np.tensordot(c, M.PHI, 1); wf = C.wall_flux(pg)
    return wf

def fig_flow():
    V = S.views(); ph = PH_PEAK; cmap = gel_cmap(S.CM_F)
    gel = lambda P: cmap(N_G(np.clip(C.gel_seepage_at(P, ph), 1e-7, None)))[:, :3]; flu = lambda P: np.broadcast_to(OFF, P.shape)
    fig = plt.figure(figsize=(21, 12.6), facecolor="white")
    gs = fig.add_gridspec(2, 2, left=0.01, right=0.90, top=0.80, bottom=0.05, wspace=0.05, hspace=0.12, width_ratios=[1.45, 1], height_ratios=[1.12, 1])
    v = S.get_vis("hA", W=1500, Hh=800, ss=3, **V["zcut_top"]); ax = fig.add_subplot(gs[0, 0])
    S.panel(ax, C.shade(v, gel, flu, mfp=5.0), "A  Cut at lumen-axis height (z = %.1f mm), top-down" % M.ZL); sized_arrows(ax, v, 2, M.ZL, ph, 2.2, 1.9)
    S.txt(ax, v, [M.LUM["art"]["x"], 31, M.ZL], "IN", dx=62, color="k", weight="bold", fontsize=11); S.txt(ax, v, [M.LUM["ven"]["x"], 25.5, M.ZL], "OUT", dx=70, color="k", weight="bold", fontsize=11)
    v = S.get_vis("hB", W=1035, Hh=800, ss=3, **V["ycut"]); ax = fig.add_subplot(gs[0, 1])
    S.panel(ax, C.shade(v, gel, flu, mfp=5.0), "B  Cross-section at y = 3 mm"); sized_arrows(ax, v, 1, 3.0, ph, 1.6, 1.3)
    txt2(ax, v, [M.LUM["art"]["x"], 3, M.ZL], "arterial\nlumen", dy=-62); txt2(ax, v, [M.LUM["ven"]["x"], 3, M.ZL], "venous\nlumen", dy=-62)
    v = S.get_vis("hC", W=1500, Hh=715, ss=3, **V["xcut_side"]); ax = fig.add_subplot(gs[1, 0])
    S.panel(ax, C.shade(v, gel, flu, mfp=5.0), "C  Lengthwise section through the arterial lumen (x = %.1f mm), inlet at left" % M.LUM["art"]["x"]); sized_arrows(ax, v, 0, M.LUM["art"]["x"], ph, 2.2, 1.9)
    # D: wall flux line plot
    axd = fig.add_subplot(gs[1, 1]); pos = axd.get_position(); axd.set_position([pos.x0 + 0.03, pos.y0 + 0.02, pos.width - 0.03, pos.height - 0.04])
    yy = M.yg; span = np.abs(yy) < M.YT - 0.1; Hmm = C.H
    cases = [(PH_PEAK, "peak systole", 2.2, "-"), (0.75, "diastole (phase 0.75)", 1.2, "--")]
    D = np.pi * C.D_GEL_LUMEN
    for (p_, lab, lw, ls) in cases:
        wf = wall_flux_phase(p_)
        for nm, col in (("art", "#00441b"), ("ven", "#74c476")):
            f = wf[nm][span] / Hmm * 1e12          # nL/s per mm of lumen (positive = out of the lumen into the gel)
            axd.plot(yy[span], f, color=col, lw=lw, ls=ls, label="%s lumen, %s" % ("arterial" if nm == "art" else "venous", lab))
    axd.axhline(0, color="k", lw=0.6); axd.set_xlabel("position along the gel span, y (mm)  [arterial: inlet end = +y;  U-bend end = −y]"); axd.set_ylabel("seepage through lumen wall (nL/s per mm of lumen)\n(+ out of lumen into gel, − into lumen)", fontsize=9.5)
    axd.set_title("D  Wall seepage along each lumen", loc="left", fontsize=11.5); axd.grid(alpha=0.3); axd.legend(fontsize=8.5, loc="lower right", ncol=1)
    wf = wall_flux_phase(PH_PEAK); tot_a = wf["art"].sum() * 1e12; tot_v = wf["ven"].sum() * 1e12
    fl = np.abs(wf["art"][span] / Hmm * 1e3)                       # m^3/s per m of lumen
    vmax = fl.max() / (np.pi * C.D_GEL_LUMEN * 1e-3) * 1e3         # mm/s, mean wall-normal speed over the perimeter
    WTXT = "Wall seepage at peak systole: arterial lumen %+.2f nL/s into the gel, venous %+.2f nL/s (the rest leaves through the free surface); max mean wall-normal seepage speed %.1e mm/s." % (tot_a, tot_v, vmax)
    cax = fig.add_axes([0.945, 0.10, 0.011, 0.66])
    cb = fig.colorbar(cm.ScalarMappable(cmap=cmap, norm=N_G), cax=cax, extend="max"); cb.set_label("gel Darcy seepage speed (mm/s, log)", fontsize=10)
    cb.ax.text(0.5, 1.0 + 0.06, "plum = off scale:\nperfusate in channels", transform=cb.ax.transAxes, fontsize=8.5, color=OFFH, weight="bold", ha="center")
    fig.legend(handles=[Patch(color=OFF, label="OFF SCALE: perfusate in the channels (flat colour)"),
                        plt.Line2D([0], [0], color="k", marker=r"$\rightarrow$", ls="", ms=11, label="arrow = seepage direction in plane; length grows with log10 speed (short = 1e-7, long = 1e-4 mm/s)")],
               loc="lower left", bbox_to_anchor=(0.01, 0.0), fontsize=9.5, ncol=2, frameon=False)
    a = C.anchors()
    fig.text(0.01, 0.99, "Gel-scaled Darcy seepage at peak systole — colour 1e-7 … 1e-4 mm/s, perfusate marked off scale (no contour lines)", fontsize=16, va="top", weight="bold")
    pre = (S.subtitle_re() + "\n") if C.ANCHOR == "reanchor" else ""
    fig.text(0.01, 0.958, S.wrapp(pre + "Same pressure field as final_flow.png, Darcy q = −(k/µ)∇p with k = 1e-16 m², µ = 1 mPa·s (k is a literature value for 5 %% GelMA, not measured).  Gel seepage: median %.1e, 99th pct %.1e, max %.1e mm/s.\n"
             "Seepage is 3–6 decades below the imaged gel (solid) motion of 0.10–0.15 mm/s: the imaged motion is poroelastic deformation, not fluid flux." % (a["seep_med"], a["seep_p99"], a["seep_max"]) + "\n" + WTXT + S.seep_note(a)), fontsize=9.0 if C.ANCHOR == "reanchor" else 9.8, va="top", color="0.25", linespacing=1.3)
    fig.savefig(f"{OUT}/final_flow_gelscale.png", dpi=100); plt.close(fig); log("wrote final_flow_gelscale.png")

OUT = "."
def main():
    global OUT
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="."); ap.add_argument("--grid", type=float, default=None, help="Laplace/pressure voxel size in mm (default 0.25); sets GEL_H, own cache file")
    ap.add_argument("what", nargs="*", default=["pressure", "flow"]); a = ap.parse_args()
    if a.grid and abs(a.grid - C.H) > 1e-9:            # C.H is read at import: re-exec with GEL_H set
        os.environ["GEL_H"] = str(a.grid); os.execv(sys.executable, [sys.executable] + sys.argv)
    global PKP
    OUT = a.out; C.build(OUT); PKP = float(C.lumen_state(PH_PEAK)["p"].max()); S.set_scales()
    for w in a.what: dict(pressure=fig_pressure, flow=fig_flow)[w]()
if __name__ == "__main__": main()
