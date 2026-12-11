#!/usr/bin/env python3
"""Figure driver for the brain-parenchyma artery/vein model (in-vivo counterpart of the bioreactor).

Run:  /usr/bin/python3 brain_parenchyma_sim.py [outdir]
Physics lives in brain_parenchyma_core.py; every parameter is documented (value, range, species,
citation, measured / modelled / assumed) in brain_parameters.md.  Nothing here touches gel_cavity_*.
"""
from __future__ import annotations
import sys, os, json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
from matplotlib.colors import ListedColormap, LogNorm, Normalize
from matplotlib.patches import Circle, Rectangle, FancyArrowPatch
from PIL import Image
sys.path.insert(0, str(Path(__file__).parent))
import brain_parenchyma_core as C

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else
           "/tmp/claude-0/-home-user-microscopy-pipeline/5a2c4c1a-7895-52df-afe5-098ca27a261b/scratchpad/brain")
OUT.mkdir(parents=True, exist_ok=True)
MMHG = C.MMHG
INK, GREY = "#1a1a1a", "#666666"
plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.edgecolor": "#999", "savefig.facecolor": "white"})

def cmap(name, lo=0.12, bad="#eeeeee"):
    """Single-hue sequential map with the palest end cut off, so low values still read against white."""
    cm = ListedColormap(plt.get_cmap(name)(np.linspace(lo, 1, 256))); cm.set_bad(bad); return cm
BLUES, GREENS, PURPLES, ORANGES = cmap("Blues"), cmap("Greens"), cmap("Purples", bad="#f4efe0"), cmap("Oranges")
GREENS.set_bad("#f4f4f4")

def title(fig, t, sub, y=0.985):
    fig.text(0.012, y, t, fontsize=14, fontweight="bold", va="top", color=INK)
    fig.text(0.012, y - 0.045, sub, fontsize=8.5, va="top", color=GREY)

# ───────────────────────── model ─────────────────────────
P = C.scale_cortex()
_cache = OUT / ".section_cache.pkl"          # cache only to speed up figure iteration; delete to rebuild
try:
    import pickle; S = pickle.load(open(_cache, "rb")) if os.environ.get("BRAIN_CACHE") else None
except Exception: S = None
if S is None:
    S = C.build(P)
    if os.environ.get("BRAIN_CACHE"): pickle.dump(S, open(_cache, "wb"))
PHS = np.linspace(0, 1, 48, endpoint=False)
EXT = [S.xn[0] * 1e6, S.xn[-1] * 1e6, S.yn[0] * 1e6, S.yn[-1] * 1e6]
a_um, b_um, rv_um = P["a"] * 1e6, S.b * 1e6, P["rv"] * 1e6
CA, CV = S.ca * 1e6, S.cv * 1e6
PEAK = S.ph_peak
SIX = [0.0, 0.07, PEAK, (PEAK + 0.17) % 1, 0.50, 0.78]

def rr(ph):  # normalised waveform 0..1
    return (C.waveform(ph) - C.W_MIN) / (C.W_MAX - C.W_MIN)

# --- field builders (SI -> display units) ---
def f_pressure(ph):
    p = S.p_local(ph).copy()
    p[S.hole_a] = np.where(S.pvs[S.hole_a], S.p_pvs(ph), np.nan)
    p[S.hole_v] = np.nan
    p[S.lumen_a] = np.nan
    return p                                   # Pa above instantaneous ICP / venous end

def blood_profile(ph, which):
    U = S.blood(ph, which)
    rel = (S.ra / P["a"]) if which == "art" else (S.rvn / P["rv"])
    prof = 2 * U * np.clip(1 - rel ** 2, 0, None)       # alpha<<1: Womersley -> Poiseuille
    mask = S.lumen_a if which == "art" else S.hole_v
    return np.where(mask, prof, np.nan)

def f_speed(ph):                                # mm/s, three compartments
    s = np.full(S.ra.shape, np.nan)
    qx, qy = S.darcy(ph); s[S.tissue] = np.hypot(qx, qy)[S.tissue] * 1e3
    s[S.pvs] = abs(S.v_pvs(ph)) * 1e3
    ba, bv = blood_profile(ph, "art"), blood_profile(ph, "ven")
    s[S.lumen_a] = ba[S.lumen_a] * 1e3; s[S.hole_v] = bv[S.hole_v] * 1e3
    return np.maximum(s, 1e-9), qx, qy

def Re_art(ph): return C.reynolds(S.blood(ph, "art"), 2 * P["a"], P["mu_b"], P["rho_b"])
def Re_ven(ph): return C.reynolds(S.blood(ph, "ven"), 2 * P["rv"], P["mu_b"], P["rho_b"])
def f_Re(ph):
    r = np.full(S.ra.shape, np.nan)
    ra, rvn = Re_art(ph), Re_ven(ph)
    r[S.lumen_a] = ra * 2 * np.clip(1 - (S.ra[S.lumen_a] / P["a"]) ** 2, 0, None) / 1.0 * 0.5 + ra * 0.5   # local Re: centreline shading
    r[S.hole_v] = rvn * 2 * np.clip(1 - (S.rvn[S.hole_v] / P["rv"]) ** 2, 0, None) * 0.5 + rvn * 0.5
    return r

def f_disp(ph):
    ux, uy = S.displacement(ph); return np.hypot(ux, uy) * 1e6, ux, uy      # um
def f_strain(ph): return S.strain(ph) * 1e4                                 # x1e-4
def f_vel(ph):
    vx, vy = S.velocity(ph); return np.hypot(vx, vy) * 1e6                  # um/s

# --- fixed scales over the whole cycle ---
pmax = max(np.nanmax(f_pressure(p)) for p in PHS)
smax_dar = max(np.nanmax(np.hypot(*S.darcy(p))) for p in PHS)
dmax = max(np.nanmax(f_disp(p)[0]) for p in PHS)
emax = max(np.nanmax(f_strain(p)) for p in PHS)
vmax = max(np.nanmax(f_vel(p)) for p in PHS)
rea = np.array([Re_art(p) for p in PHS]); rev = np.array([Re_ven(p) for p in PHS])
remax = max(rea.max(), rev.max())
vpvs = np.array([S.v_pvs(p) for p in PHS])
sp_all = np.array([np.nanmax(f_speed(p)[0][S.tissue]) for p in PHS])
NOR_P = Normalize(0, np.ceil(pmax)); NOR_F = LogNorm(1e-7, 1e1); NOR_R = Normalize(0, 0.12 if remax < 0.12 else remax * 1.05)
NOR_D = Normalize(0, dmax * 1.02); NOR_E = Normalize(0, emax * 1.02); NOR_V = Normalize(0, vmax * 1.02)

# ───────────────────────── drawing helpers ─────────────────────────
def setup(ax, label=True, sb=True):
    ax.set_xlim(EXT[0], EXT[1]); ax.set_ylim(EXT[2], EXT[3]); ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values(): s.set_color("#aaa")
    if sb:
        x0, y0 = EXT[0] + 18, EXT[2] + 20
        ax.plot([x0, x0 + 100], [y0, y0], color=INK, lw=2.2, solid_capstyle="butt")
        ax.text(x0 + 50, y0 + 8, "100 µm", ha="center", va="bottom", fontsize=7, color=INK)

def outlines(ax, dark="#333", lw=0.8, labels=False):
    for c, (r1, r2) in ((CA, (a_um, b_um)),):
        ax.add_patch(Circle(c, r1, fill=False, ec=dark, lw=lw))
        ax.add_patch(Circle(c, r2, fill=False, ec=dark, lw=lw, ls=(0, (3, 2))))
    ax.add_patch(Circle(CV, rv_um, fill=False, ec=dark, lw=lw))
    if labels:
        ax.text(CA[0], CA[1] + b_um + 6, "arteriole + PVS", ha="center", va="bottom", fontsize=7, color=INK)
        ax.text(CV[0], CV[1] + rv_um + 6, "venule", ha="center", va="bottom", fontsize=7, color=INK)

def flowsym(ax, x, y, into, r=5.0, col="#111", lw=0.9):
    ax.add_patch(Circle((x, y), r, fill=True, fc="white", ec=col, lw=lw, zorder=5))
    if into:   # x : flow into the page (towards depth)
        d = r * 0.62; ax.plot([x - d, x + d], [y - d, y + d], color=col, lw=lw, zorder=6); ax.plot([x - d, x + d], [y + d, y - d], color=col, lw=lw, zorder=6)
    else:      # dot: flow out of the page (towards the pial surface)
        ax.add_patch(Circle((x, y), r * 0.28, fc=col, ec=col, zorder=6))

def show(ax, field, cm, norm):
    return ax.imshow(field.T, origin="lower", extent=EXT, cmap=cm, norm=norm, interpolation="nearest", zorder=1)

def hbar(fig, im, rect, label, ticks=None):
    cax = fig.add_axes(rect); cb = fig.colorbar(im, cax=cax, orientation="horizontal")
    cb.set_label(label, fontsize=8); cb.ax.tick_params(labelsize=7)
    if ticks is not None: cb.set_ticks(ticks)
    cb.outline.set_edgecolor("#999"); return cb

def axial_symbols(ax, ph):
    flowsym(ax, CA[0], CA[1], True, r=7); flowsym(ax, CV[0], CV[1], False, r=8)
    into = S.v_pvs(ph) > 0
    rm = 0.5 * (a_um + b_um)
    for ang in (0, 90, 180, 270):
        flowsym(ax, CA[0] + rm * np.cos(np.radians(ang)), CA[1] + rm * np.sin(np.radians(ang)), into, r=3.2, lw=0.7)

def darcy_arrows(ax, qx, qy, step=32):
    xs = (S.xc * 1e6)[::step]; ys = (S.yc * 1e6)[::step]
    ii, jj = np.meshgrid(np.arange(0, S.nx, step), np.arange(0, S.ny, step), indexing="ij")
    u, v = qx[ii, jj], qy[ii, jj]; ok = np.isfinite(u) & (np.hypot(u, v) > 0)
    n = np.hypot(u, v) + 1e-30
    ax.quiver((S.xc * 1e6)[ii][ok], (S.yc * 1e6)[jj][ok], (u / n)[ok], (v / n)[ok], color="#08306b" if False else "#00441b",
              pivot="mid", scale=22, width=0.0022, headwidth=4.5, headlength=5, zorder=4)

def disp_arrows(ax, ux, uy, step=36):
    ii, jj = np.meshgrid(np.arange(0, S.nx, step), np.arange(0, S.ny, step), indexing="ij")
    u, v = ux[ii, jj], uy[ii, jj]; ok = np.isfinite(u)
    n = np.hypot(u, v) + 1e-30
    ax.quiver((S.xc * 1e6)[ii][ok], (S.yc * 1e6)[jj][ok], (u / n)[ok], (v / n)[ok], color="#3a1a00", pivot="mid", scale=22,
              width=0.0022, headwidth=4.5, headlength=5, zorder=4)

# summary numbers reused in the figures and the report
_, wall_vel = None, None
wall_p2p_um = S.c0 * S.s_pp / P["a"] * 1e6
wall_vmax_um_s = S.c0 * S.sdot_max / P["a"] * 1e6
p_pvs_pp = np.ptp([S.p_pvs(p) for p in PHS])
vol_strain_block = 2 * np.pi * S.c0 * S.s_pp / (S.nx * S.ny * S.h ** 2)
KEY = dict(
    wall_dilation_pp_um=wall_p2p_um, wall_speed_peak_um_s=wall_vmax_um_s,
    disp_peak_um=dmax, strain_peak=emax * 1e-4, tissue_speed_peak_um_s=vmax,
    darcy_peak_nm_s=smax_dar * 1e9, darcy_static_nm_s=P["k"] / P["mu_f"] * P["grad_static"] * 1e9,
    pvs_speed_peak_um_s=float(np.abs(vpvs).max() * 1e6), pvs_pressure_pp_Pa=float(p_pvs_pp),
    tissue_pressure_max_Pa=float(pmax), eta_h1=float(abs(S.eta0[0])),
    Re_art_mean=C.reynolds(P["v_art"], 2 * P["a"], P["mu_b"]), Re_art_peak=float(rea.max()),
    Re_ven_peak=float(rev.max()), Wo_art=C.womersley(2 * P["a"], P["f"], P["mu_b"]),
    Wo_ven=C.womersley(2 * P["rv"], P["f"], P["mu_b"]),
    consolidation_c_m2_s=S.c_cons, skin_depth_um=float(1e6 * np.sqrt(2 * S.c_cons / (2 * np.pi * P["f"]))),
    block_volumetric_strain=float(vol_strain_block), venule_area_change_ratio=float(S.dA_ven / S.dA_art),
    pvs_diameter_um=2 * b_um)
deep = C.scale_deep()
KEY.update(Re_deep_mean=C.reynolds(deep["v_art"], 2 * deep["a"], deep["mu_b"]), Wo_deep=C.womersley(2 * deep["a"], deep["f"], deep["mu_b"]))
json.dump(KEY, open(OUT / "brain_key_numbers.json", "w"), indent=1)
print(json.dumps(KEY, indent=1))

# ───────────────────────── 1. geometry ─────────────────────────
def fig_geometry():
    fig = plt.figure(figsize=(15, 8.2))
    title(fig, "Geometry — one penetrating arteriole and one ascending venule in grey matter",
          "A: modelled plane-strain cross-section (to scale).  B: side view of the same cortex block (to scale).  Sizes, spacing, PVS and their sources: brain_parameters.md.")
    ax = fig.add_axes([0.03, 0.30, 0.54, 0.54]); setup(ax); ax.set_facecolor("#e9d9d9")
    ax.text(EXT[0] + 10, EXT[3] - 12, "A  Cross-section at mid-depth (z = %.2f mm)" % (P["z0"] * 1e3), fontsize=9.5, va="top", color=INK, fontweight="bold")
    ax.add_patch(Circle(CA, b_um, fc="#bcd7ec", ec="#333", lw=0.9, ls=(0, (3, 2)))); ax.add_patch(Circle(CA, a_um, fc="#c0392b", ec="#333", lw=0.9, alpha=0.85))
    ax.add_patch(Circle(CV, rv_um, fc="#3d5a9e", ec="#333", lw=0.9, alpha=0.85))
    ax.text(CA[0], CA[1], "A", color="white", ha="center", va="center", fontsize=11, fontweight="bold")
    ax.text(CV[0], CV[1], "V", color="white", ha="center", va="center", fontsize=11, fontweight="bold")
    ax.annotate("", xy=(CA[0], -75), xytext=(CV[0], -75), arrowprops=dict(arrowstyle="<->", color=INK, lw=1))
    ax.text(0, -70, "centre-to-centre %d µm" % round(P["d"] * 1e6), ha="center", va="bottom", fontsize=8)
    ax.annotate("perivascular space (PVS)\nouter radius %.0f µm" % b_um, xy=(CA[0] + b_um * 0.7, CA[1] + b_um * 0.7), xytext=(-270, 110),
                fontsize=8, arrowprops=dict(arrowstyle="-", color=GREY), ha="center")
    ax.annotate("arteriole lumen\nradius %.0f µm" % a_um, xy=(CA[0] - a_um * 0.7, CA[1] - a_um * 0.7), xytext=(-270, -105), fontsize=8,
                arrowprops=dict(arrowstyle="-", color=GREY), ha="center")
    ax.annotate("venule lumen\nradius %.0f µm" % rv_um, xy=(CV[0] + rv_um * 0.7, CV[1] + rv_um * 0.7), xytext=(CV[0] + 130, 110), fontsize=8,
                arrowprops=dict(arrowstyle="-", color=GREY), ha="center")
    ax.text(EXT[1] - 12, EXT[2] + 14, "grey-matter parenchyma  (G = %.1f kPa, ν_u = %.3f, k = %.1e m²)" % (P["G"] / 1e3, P["nu_u"], P["k"]),
            ha="right", fontsize=7.5, color=INK)
    # side view (depth downwards, to scale)
    bx = fig.add_axes([0.60, 0.04, 0.12, 0.80]); Lum = P["L"] * 1e6
    xa, xv = CA[0], CV[0]
    bx.set_xlim(-400, 400); bx.set_ylim(-Lum - 150, 150); bx.set_aspect("equal"); bx.set_xticks([]); bx.set_yticks([])
    for s_ in bx.spines.values(): s_.set_color("#aaa")
    bx.add_patch(Rectangle((-400, -Lum), 800, Lum, fc="#e9d9d9", ec="none", zorder=0))
    bx.add_patch(Rectangle((-400, 0), 800, 150, fc="#cfe3f4", ec="none"))
    bx.text(0, 75, "subarachnoid CSF / pia", ha="center", va="center", fontsize=7.5)
    bx.add_patch(Rectangle((xa - b_um, -Lum), 2 * b_um, Lum, fc="#bcd7ec", ec="none", zorder=2))
    bx.add_patch(Rectangle((xa - a_um, -Lum), 2 * a_um, Lum, fc="#c0392b", ec="none", zorder=3))
    bx.add_patch(Rectangle((xv - rv_um, -Lum), 2 * rv_um, Lum, fc="#3d5a9e", ec="none", zorder=3))
    z0 = -P["z0"] * 1e6; bx.axhline(z0, color=INK, lw=1, ls=":"); bx.text(390, z0 + 25, "section A", ha="right", fontsize=8)
    bx.plot([-380, -380], [-Lum + 20, -Lum + 520], color=INK, lw=2.2, solid_capstyle="butt"); bx.text(-350, -Lum + 270, "500 \u00b5m", fontsize=7, va="center")
    bx.set_title("B  side view (to scale)", loc="left", fontsize=9.5, fontweight="bold")
    fig.text(0.73, 0.70, "arteriole (red): blood flows DOWN into\nthe cortex, wall dilates ~%d%% per beat\n(%.2f \u00b5m radial p-p)" % (round(P["dil"] * 100), wall_p2p_um), color="#c0392b", fontsize=9, va="top")
    fig.text(0.73, 0.52, "venule (blue): blood flows UP, towards\nthe pial surface; passive, thin wall", color="#3d5a9e", fontsize=9, va="top")
    fig.text(0.73, 0.38, "PVS (light blue): open to the subarachnoid\nspace at the pia, closed at depth; width\n~%.0f \u00b5m outer (assumed gamma = %.1f)" % (2 * b_um, P["gamma"]), color="#1f5e8a", fontsize=9, va="top")
    fig.text(0.73, 0.22, "vessel depth %.1f mm = ~%d arteriole diameters;\ncardiac wavelength (metres) >> length, so all\ndepths move in phase (2D section is enough)" % (Lum / 1e3, round(Lum / (2 * a_um))), fontsize=9, va="top", color=INK)
    fig.savefig(OUT / "brain_geometry.png", dpi=150); plt.close(fig)

# ───────────────────────── 2. pressure ─────────────────────────
def fig_pressure():
    fig = plt.figure(figsize=(18, 5.8))
    title(fig, "Pressure at peak systole — interstitial / perivascular pressure above ICP and venous end",
          "Pressures in tissue are tiny against blood pulse pressure (right): the tissue is DISPLACEMENT-driven (arteriole wall moves ~%.1f µm), not pressure-loaded. "
          "Interstitial = steady arteriole→venule Darcy gradient + undrained pulse relaxed by pore diffusion (skin depth %.0f µm)." % (wall_p2p_um, KEY["skin_depth_um"]))
    ax = fig.add_axes([0.02, 0.22, 0.40, 0.58]); setup(ax)
    im = show(ax, f_pressure(PEAK), BLUES, NOR_P); outlines(ax, labels=True)
    ax.set_title("A  cross-section, phase %.2f (peak wall dilation)" % PEAK, loc="left", fontsize=9.5)
    ax.text(CA[0], CA[1], "blood\n%.0f/%.0f\nmmHg" % (P["p_sys"] / MMHG, P["p_dia"] / MMHG), ha="center", va="center", fontsize=6, color=INK)
    hbar(fig, im, [0.06, 0.10, 0.30, 0.025], "pressure above ICP / venous end (Pa)  [1 mmHg = 133 Pa]")
    bx = fig.add_axes([0.45, 0.22, 0.25, 0.58])
    zz = S.pv["z"] * 1e3; pz = np.array([C.synth(S.pv["p"][:, i], PHS, 0.0) + P["grad_static"] * (P["d"] - S.b - P["rv"]) for i in range(len(zz))]).T
    im2 = bx.imshow(pz, origin="lower", aspect="auto", extent=[zz[0], zz[-1], 0, 1], cmap=BLUES, norm=NOR_P)
    bx.set_xlabel("depth below pia (mm)"); bx.set_ylabel("cardiac phase"); bx.axvline(P["z0"] * 1e3, color=INK, ls=":", lw=1)
    bx.set_title("B  PVS pressure vs depth and phase", loc="left", fontsize=9.5)
    hbar(fig, im2, [0.47, 0.10, 0.20, 0.025], "PVS pressure above ICP (Pa)")
    cx = fig.add_axes([0.76, 0.22, 0.22, 0.58])
    near = int(round((CA[0] * 1e-6 + S.b + 10e-6 - S.xn[0]) / S.h))
    j = S.ny // 2
    vals = [("arteriole blood\npulse (p−p)", (P["p_sys"] - P["p_dia"])), ("ICP pulse", P["icp_pulse"]),
            ("PVS (z0)", p_pvs_pp), ("tissue, 10 µm\nfrom PVS", np.ptp([S.p_local(p)[near, j] for p in PHS])),
            ("tissue, mid-gap", np.ptp([S.p_local(p)[S.nx // 2, j] for p in PHS]))]
    yy = np.arange(len(vals))[::-1]
    cx.barh(yy, [v[1] for v in vals], color=BLUES(np.linspace(0.95, 0.35, len(vals))), height=0.62)
    cx.set_xscale("log"); cx.set_yticks(yy); cx.set_yticklabels([v[0] for v in vals], fontsize=8)
    for y, v in zip(yy, vals): cx.text(v[1] * 1.15, y, "%.2g Pa" % v[1], va="center", fontsize=8)
    cx.set_xlim(1e-1, 1e5); cx.set_xlabel("pulse amplitude peak-to-peak (Pa)"); cx.set_title("C  pressure pulse by compartment", loc="left", fontsize=9.5)
    cx.spines[["top", "right"]].set_visible(False)
    fig.savefig(OUT / "brain_pressure.png", dpi=140); plt.close(fig)

# ───────────────────────── 3. flow ─────────────────────────
def fig_flow():
    fig = plt.figure(figsize=(18, 5.8))
    title(fig, "Flow speed at peak systole — blood, perivascular and interstitial (log colour scale)",
          "Symbols: ⊗ flow into the page (towards depth), ⊙ out of the page. Arrows in tissue: Darcy seepage direction (length not to scale). "
          "Blood: Poiseuille profile (Womersley α << 1). PVS: oscillatory, zero mean in this linear model. Interstitial speed is Darcy flux relative to the solid.")
    ax = fig.add_axes([0.02, 0.22, 0.40, 0.58]); setup(ax)
    sp, qx, qy = f_speed(PEAK); im = show(ax, sp, GREENS, NOR_F); outlines(ax, labels=True); axial_symbols(ax, PEAK); darcy_arrows(ax, qx, qy)
    ax.set_title("A  cross-section, phase %.2f" % PEAK, loc="left", fontsize=9.5)
    hbar(fig, im, [0.06, 0.10, 0.30, 0.025], "speed (mm/s, log): blood centreline / PVS axial / Darcy seepage", ticks=[1e-7, 1e-5, 1e-3, 1e-1, 1e1])
    bx = fig.add_axes([0.47, 0.22, 0.25, 0.58])
    ph = np.linspace(0, 1, 200, endpoint=False)
    bx.semilogy(ph, [S.blood(p, "art") * 2e3 for p in ph], color="#00441b", lw=2, label="arteriole blood, centreline")
    bx.semilogy(ph, [S.blood(p, "ven") * 2e3 for p in ph], color="#2a924a", lw=2, label="venule blood, centreline")
    bx.semilogy(ph, np.maximum([abs(S.v_pvs(p)) * 1e3 for p in ph], 1e-9), color="#74c476", lw=2, label="PVS axial (mean)")
    bx.semilogy(ph, [np.nanmax(np.hypot(*S.darcy(p))) * 1e3 for p in ph[::4]] and np.interp(ph, ph[::4], [np.nanmax(np.hypot(*S.darcy(p))) * 1e3 for p in ph[::4]]),
                color="#a1d99b", lw=2, label="interstitial Darcy, max")
    bx.set_ylim(1e-7, 1e2); bx.set_xlabel("cardiac phase"); bx.set_ylabel("speed (mm/s)")
    bx.legend(fontsize=7.5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2); bx.set_title("B  speeds over one beat", loc="left", fontsize=9.5)
    bx.spines[["top", "right"]].set_visible(False)
    cx = fig.add_axes([0.77, 0.22, 0.21, 0.58]); cx.axis("off")
    txt = ("Reference measurements (verify in\nbrain_parameters.md)\n\n"
           "mouse pial PVS CSF 18.7 µm/s mean\n   (Mestre 2018)  vs model PVS peak %.2f µm/s\n\n"
           "human penetrating-size arteries\n   0.6–5 cm/s (Bouvy 2015, 7 T)\n\n"
           "interstitium: diffusion-dominated;\n   Holter 2017: <10 nm/s at 1 mmHg/mm\n   model peak Darcy %.0f nm/s, steady %.1f nm/s\n\n"
           "PVS pressure drives only a tiny\nnet flow: model has no net pumping") % (KEY["pvs_speed_peak_um_s"], KEY["darcy_peak_nm_s"], KEY["darcy_static_nm_s"])
    cx.text(0, 0.98, txt, va="top", fontsize=8.2, color=INK, linespacing=1.4)
    fig.savefig(OUT / "brain_flow.png", dpi=140); plt.close(fig)

# ───────────────────────── 4. reynolds ─────────────────────────
def fig_reynolds():
    from scipy.special import jv
    fig = plt.figure(figsize=(18, 5.8))
    title(fig, "Reynolds and Womersley numbers in the vessels",
          "Re = ρ U D / μ with mean blood speed U and lumen diameter D; α = (D/2)√(2π f ρ/μ). Tissue is cream: no inertial flow (pore-scale Re ~ 1e-12).")
    ax = fig.add_axes([0.02, 0.22, 0.40, 0.58]); setup(ax)
    im = show(ax, f_Re(PEAK), PURPLES, NOR_R); outlines(ax, labels=True); axial_symbols(ax, PEAK)
    ax.set_title("A  cross-section, phase %.2f: arteriole Re %.3f, venule Re %.3f" % (PEAK, Re_art(PEAK), Re_ven(PEAK)), loc="left", fontsize=9.5)
    hbar(fig, im, [0.06, 0.10, 0.30, 0.025], "local Reynolds number (centre of lumen = 2 x mean-flow shading)")
    bx = fig.add_axes([0.47, 0.22, 0.25, 0.58]); ph = np.linspace(0, 1, 200, endpoint=False)
    bx.plot(ph, [Re_art(p) for p in ph], color="#54278f", lw=2, label="arteriole (D = %d µm)" % round(2 * a_um))
    bx.plot(ph, [Re_ven(p) for p in ph], color="#9e9ac8", lw=2, label="venule (D = %d µm)" % round(2 * rv_um))
    bx.set_ylim(0, NOR_R.vmax); bx.set_xlabel("cardiac phase"); bx.set_ylabel("Reynolds number"); bx.legend(frameon=False, fontsize=8)
    bx.set_title("B  Re over one beat", loc="left", fontsize=9.5); bx.spines[["top", "right"]].set_visible(False)
    cx = fig.add_axes([0.77, 0.22, 0.21, 0.58]); r = np.linspace(-1, 1, 101)
    al = KEY["Wo_art"]
    for p, col in zip([0.0, 0.5, PEAK], ["#cbc9e2", "#9e9ac8", "#3f007d"]):
        u = C.womersley_profile(al, np.abs(r), p, P["pi_art"])
        cx.plot(u, r, color=col, lw=1.8, label="phase %.2f" % p)
    cx.set_xlabel("u / mean(u)"); cx.set_ylabel("r / a"); cx.legend(frameon=False, fontsize=7.5)
    cx.set_title("C  Womersley profile, arteriole\nα = %.3f (venule %.3f)" % (al, KEY["Wo_ven"]), loc="left", fontsize=9.5); cx.spines[["top", "right"]].set_visible(False)
    fig.savefig(OUT / "brain_reynolds.png", dpi=140); plt.close(fig)

# ───────────────────────── 5. deformation ─────────────────────────
def fig_deformation():
    fig = plt.figure(figsize=(18, 5.4))
    title(fig, "Tissue deformation at peak wall dilation — displacement, strain and tissue velocity (relative to end-diastole)",
          "Quasi-static plane-strain elasticity driven by the arteriole wall moving ~%.2f µm (u ~ 1/r, Lamé). Only the LOCAL, vessel-driven part of brain pulsation; "
          "the whole-brain bulk motion measured by MRI (tens of µm, mm/s) is not in this model." % wall_p2p_um)
    ux = uy = None
    for k, (nm, f, norm, lab) in enumerate((("A  displacement", None, NOR_D, "displacement magnitude (µm)"),
                                            ("B  max principal strain", None, NOR_E, "tensile principal strain (×10⁻⁴)"),
                                            ("C  tissue velocity", None, NOR_V, "tissue speed (µm/s)"))):
        ax = fig.add_axes([0.02 + k * 0.33, 0.22, 0.31, 0.60]); setup(ax)
        d, ux, uy = f_disp(PEAK)
        fld = (d, f_strain(PEAK), f_vel(PEAK))[k]
        fld = np.where(S.tissue, fld, np.nan)
        im = show(ax, fld, ORANGES, norm); outlines(ax)
        if k == 0: disp_arrows(ax, ux, uy)
        ax.set_title(nm + ", phase %.2f" % PEAK, loc="left", fontsize=9.5)
        hbar(fig, im, [0.05 + k * 0.33, 0.10, 0.23, 0.025], lab)
    fig.savefig(OUT / "brain_deformation.png", dpi=140); plt.close(fig)

# ───────────────────────── 6. time series ─────────────────────────
def fig_timeseries():
    fig = plt.figure(figsize=(22, 14.2))
    title(fig, "One cardiac cycle (%.1f Hz, period %.2f s) — pressure, flow speed, Reynolds number and deformation at six phases (fixed colour scales)" % (P["f"], 1 / P["f"]),
          "Cross-sections as in the single-phase figures. Arteriole wall excursion %.2f µm p-p; blood pulse pressure %.0f mmHg; interstitial pressure in Pa. "
          "Model is quasi-static: tissue follows the wall instantly." % (wall_p2p_um, (P["p_sys"] - P["p_dia"]) / MMHG), y=0.99)
    top = fig.add_axes([0.14, 0.875, 0.42, 0.055]); ph = np.linspace(0, 1, 300, endpoint=False)
    top.plot(ph, rr(ph), color="#08519c", lw=2, label="arteriole pressure / diameter waveform (normalised; shape ASSUMED, amplitude from literature)")
    top.plot(ph, [(S.load(p) / S.load(PEAK)) for p in ph], color="#d94801", lw=1.6, ls="--", label="tissue load / wall displacement (normalised, model)")
    for i, p in enumerate(SIX):
        top.axvline(p, color="#444", ls=":", lw=0.9); top.text(p + 0.004, 1.05, str(i + 1), fontsize=9, fontweight="bold")
    top.set_xlim(0, 1); top.set_ylim(-0.05, 1.25); top.legend(frameon=False, fontsize=8, loc="center left", bbox_to_anchor=(1.02, 0.5), ncol=1)
    top.spines[["top", "right"]].set_visible(False)
    rows = [("PRESSURE", lambda p: f_pressure(p), BLUES, NOR_P, lambda p: "PVS %.1f Pa" % S.p_pvs(p)),
            ("FLOW SPEED (log)", lambda p: f_speed(p)[0], GREENS, NOR_F, lambda p: "arteriole %.1f mm/s" % (S.blood(p, "art") * 1e3)),
            ("REYNOLDS", lambda p: f_Re(p), PURPLES, NOR_R, lambda p: "art. Re %.3f" % Re_art(p)),
            ("DISPLACEMENT", lambda p: np.where(S.tissue, f_disp(p)[0], np.nan), ORANGES, NOR_D, lambda p: "wall %.2f µm" % (S.load(p) / P["a"] * 1e6))]
    y0, hh, gap = 0.695, 0.145, 0.055
    ims = []
    for r, (nm, fn, cm, nr, lab) in enumerate(rows):
        yb = y0 - r * (hh + gap) - 0.03 * (r > 0) * 0
        fig.text(0.012, yb + hh / 2, nm, rotation=90, va="center", fontweight="bold", fontsize=10)
        for c, p in enumerate(SIX):
            ax = fig.add_axes([0.04 + c * 0.1585, yb, 0.152, hh]); setup(ax, sb=(r == 0 and c == 0))
            im = show(ax, fn(p), cm, nr); outlines(ax, lw=0.6)
            if r == 1:
                axial_symbols(ax, p); qx, qy = S.darcy(p); darcy_arrows(ax, qx, qy, step=56)
            if r == 2: axial_symbols(ax, p)
            ax.set_title("%d  phase %.2f   %s" % (c + 1, p, lab(p)), loc="left", fontsize=8)
        ims.append(im)
    labs = ["pressure above ICP / venous end (Pa)", "speed (mm/s, log)", "Reynolds number (vessel lumens)", "tissue displacement (µm)"]
    for k, (im, l) in enumerate(zip(ims, labs)):
        cax = fig.add_axes([0.06 + k * 0.24, 0.035, 0.17, 0.011]); cb = fig.colorbar(im, cax=cax, orientation="horizontal")
        cb.set_label(l, fontsize=8); cb.ax.tick_params(labelsize=7)
    fig.savefig(OUT / "brain_timeseries.png", dpi=100); plt.close(fig)

# ───────────────────────── 7. gif ─────────────────────────
def gif():
    frames = []
    nph = 24
    for k in range(nph):
        p = k / nph
        fig = plt.figure(figsize=(7.4, 8.4), dpi=64)
        fig.text(0.02, 0.985, "Brain parenchyma, one cardiac cycle", fontsize=11, fontweight="bold", va="top")
        fig.text(0.02, 0.955, "phase %.2f   t = %3d ms   wall dilation %.2f µm" % (p, 1000 * p / P["f"], S.load(p) / P["a"] * 1e6), fontsize=8.5, va="top", color=GREY)
        specs = [("pressure (Pa)", f_pressure(p), BLUES, NOR_P), ("flow speed (mm/s, log)", f_speed(p)[0], GREENS, NOR_F),
                 ("displacement (µm)", np.where(S.tissue, f_disp(p)[0], np.nan), ORANGES, NOR_D)]
        for r, (nm, fld, cm, nr) in enumerate(specs):
            ax = fig.add_axes([0.03, 0.64 - r * 0.31, 0.80, 0.25]); setup(ax, sb=(r == 0)); im = show(ax, fld, cm, nr); outlines(ax, lw=0.6)
            if r == 1: axial_symbols(ax, p)
            ax.set_title(nm, loc="left", fontsize=8)
            cax = fig.add_axes([0.88, 0.64 - r * 0.31 + 0.02, 0.03, 0.21]); cb = fig.colorbar(im, cax=cax); cb.ax.tick_params(labelsize=6.5)
        fig.canvas.draw(); arr = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy(); plt.close(fig)
        frames.append(Image.fromarray(arr).quantize(colors=256, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE))
    f = OUT / "brain_cycle.gif"
    frames[0].save(f, save_all=True, append_images=frames[1:], duration=int(1000 / P["f"] / nph), loop=0, optimize=True)
    print("gif MB", f.stat().st_size / 1e6)

# ───────────────────────── 8. comparison ─────────────────────────
def fig_compare():
    # (label, unit, bioreactor (lo, nom, hi), brain cortex (lo, nom, hi), deep perforator nominal, measured in-vivo range or None, note)
    kd = KEY
    rows = [
        ("vessel (lumen) diameter", "µm", (1800, 1800, 1800), (10, 2 * a_um, 300), 2 * deep["a"] * 1e6, None),
        ("vessel centre spacing", "µm", (6500, 6500, 6500), (100, P["d"] * 1e6, 670), deep["d"] * 1e6, None),
        ("pulse pressure (p-p)", "mmHg", (1.3, 9.26, 9.26), (10, (P["p_sys"] - P["p_dia"]) / MMHG, 30), (deep["p_sys"] - deep["p_dia"]) / MMHG, None),
        ("peak blood velocity", "mm/s", (107, 107, 107), (2, 1e3 * P["v_art"] * (1 + P["pi_art"] * 0.5), 30), 1e3 * deep["v_art"] * (1 + deep["pi_art"] * 0.5), None),
        ("Reynolds number (mean)", "-", (42, 42, 202), (0.01, kd["Re_art_mean"], 0.5), kd["Re_deep_mean"], None),
        ("Womersley number", "-", (2.9, 2.9, 2.9), (0.02, kd["Wo_art"], 0.15), kd["Wo_deep"], None),
        ("wall dilation (diameter)", "%", (1.3, 2.5, 5), (1, P["dil"] * 100, 10), deep["dil"] * 100, None),
        ("tissue displacement (peak)", "µm", (7, 12, 20), (0.05, kd["disp_peak_um"], 0.5), None, (1.5, 200)),
        ("tissue velocity (peak)", "µm/s", (100, 125, 150), (0.01, kd["tissue_speed_peak_um_s"], 0.5), None, (1500, 2000)),
        ("tissue strain (peak)", "-", (0.013, 0.025, 0.05), (1e-4, kd["strain_peak"], 1e-2), None, (3e-4, 1e-3)),
        ("stiffness E (grey matter)", "kPa", (1, 3, 10), (0.6, 3 * P["G"] / 1e3, 8.5), None, None),
        ("hydraulic permeability", "m²", (1e-16, 1e-16, 1e-16), (1e-17, P["k"], 4e-15), None, None),
        ("Darcy seepage velocity (peak)", "nm/s", (6, 60, 60), (2, kd["darcy_peak_nm_s"], 60), None, None),
        ("frequency", "Hz", (1.68, 1.68, 1.68), (0.8, P["f"], 1.7), None, None)]
    fig = plt.figure(figsize=(13, 15.5))
    title(fig, "Bioreactor vs in-vivo brain parenchyma — the same quantities on log axes",
          "Orange = bioreactor (provisional; displacement and strain are derived from v/\u03c9 and dilation). Blue = cortical penetrating arteriole: dot = model value, bar = literature range.\n"
          "Teal diamond = deep perforator model. Grey bar = in-vivo MEASURED bulk brain motion (MRI / two-photon), not produced by this model. Sources: brain_parameters.md.", y=0.99)
    n = len(rows)
    for i, (lab, unit, bio, br, dp, meas) in enumerate(rows):
        ax = fig.add_axes([0.27, 0.935 - (i + 1) * 0.0645 + 0.012, 0.50, 0.040]); ax.set_xscale("log")
        y = 0.0
        if meas is not None: ax.plot(meas, [-0.35, -0.35], color="#7f7f7f", lw=6, solid_capstyle="butt", alpha=0.7, zorder=1)
        ax.plot([bio[0], bio[2]], [0.35, 0.35], color="#e6550d", lw=6 if bio[0] != bio[2] else 0, alpha=0.5, solid_capstyle="butt")
        ax.plot([bio[1]], [0.35], "o", color="#e6550d", ms=8, zorder=3)
        ax.plot([br[0], br[2]], [0, 0], color="#3182bd", lw=6, alpha=0.5, solid_capstyle="butt")
        ax.plot([br[1]], [0], "o", color="#08519c", ms=8, zorder=3)
        if dp is not None: ax.plot([dp], [0], "D", color="#1b9e77", ms=7, zorder=3)
        allv = [bio[0], bio[2], br[0], br[2]] + ([dp] if dp else []) + (list(meas) if meas else [])
        lo, hi = min(allv), max(allv); ax.set_xlim(lo / 4, hi * 4); ax.set_ylim(-0.7, 0.7); ax.set_yticks([])
        ax.grid(axis="x", color="#ddd", lw=0.6); ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(labelsize=7.5); ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        fig.text(0.015, 0.935 - (i + 1) * 0.0645 + 0.032, lab, fontsize=9.5, fontweight="bold", va="center")
        fig.text(0.015, 0.935 - (i + 1) * 0.0645 + 0.016, unit, fontsize=8, color=GREY, va="center")
        ratio = bio[1] / br[1]
        fig.text(0.80, 0.935 - (i + 1) * 0.0645 + 0.030, "bioreactor / brain = %s" % (("%.2g×" % ratio) if 0.01 < ratio < 1e5 else "%.1e×" % ratio),
                 fontsize=8.5, color=INK, va="center")
        if meas is not None: fig.text(0.80, 0.935 - (i + 1) * 0.0645 + 0.012, "grey: measured in vivo", fontsize=8, color="#555", va="center")
    from matplotlib.lines import Line2D
    h = [Line2D([], [], marker="o", color="#e6550d", ls="", ms=8, label="bioreactor"), Line2D([], [], marker="o", color="#08519c", ls="", ms=8, label="brain cortex (model value / range)"),
         Line2D([], [], marker="D", color="#1b9e77", ls="", ms=7, label="deep perforator (model)"), Line2D([], [], color="#7f7f7f", lw=6, alpha=0.7, label="in-vivo measured bulk motion")]
    fig.legend(handles=h, loc="lower center", ncol=4, frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, 0.005))
    fig.savefig(OUT / "comparison_bioreactor_vs_brain.png", dpi=130); plt.close(fig)

if __name__ == "__main__":
    fig_geometry(); fig_pressure(); fig_flow(); fig_reynolds(); fig_deformation(); fig_timeseries(); gif(); fig_compare()
    print("done ->", OUT)
