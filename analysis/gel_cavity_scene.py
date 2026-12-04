#!/usr/bin/env python3
"""Figures: bioreactor STL + GelMA gel + perfusate, co-rendered in ONE scene per panel
(one camera, one z-buffer, STL mm frame), coloured by pressure / flow speed / Reynolds.

    python analysis/gel_cavity_scene.py --out OUTDIR [verify pressure flow reynolds timeseries gifs]

Geometry, physics and the rasteriser live in gel_cavity_core.py (see its docstring for
what every number is anchored to). Colour scales are single-hue sequential and FIXED
across time: pressure = Blues (0 = gauge zero), flow speed = Greens (log), Re = Purples.
"""
from __future__ import annotations
import argparse, os, subprocess, sys
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, matplotlib.cm as cm
from matplotlib.colors import ListedColormap, Normalize, LogNorm
from matplotlib.collections import LineCollection

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gel_cavity_core as C
from gel_cavity_core import M, log, TAP_IN, TAP_MID, TAP_OUT, PH_PEAK, W_MEAN

def trunc(name, lo=0.14, hi=1.0):
    return ListedColormap(matplotlib.colormaps[name](np.linspace(lo, hi, 256)), name + "_t")
CM_P, CM_F, CM_R = trunc("Blues"), trunc("Greens"), trunc("Purples")
N_P = Normalize(0.0, 12.0)                 # mmHg
N_F = LogNorm(1e-7, 1e3)                   # mm/s
N_R = Normalize(0.0, 240.0)
GEL_NEUTRAL = np.array([0.96, 0.93, 0.84])
C.DEV_RGB[:] = (0.86, 0.86, 0.85); C.CAP_RGB[:] = (0.50, 0.50, 0.50)
LABEL = {"p": "pressure above outlet diastolic (mmHg)" if C.ANCHOR != "reanchor" else "gauge pressure (mmHg; sensor reference = outlet-tap zero, same as the media head)", "f": "speed (mm/s, log): perfusate mean velocity / gel Darcy seepage", "r": "Reynolds number (local bore, local mean velocity)"}
CMN = {"p": (CM_P, N_P), "f": (CM_F, N_F), "r": (CM_R, N_R)}
OUT = "."
SUF = ""                    # filename suffix (e.g. "_coupled" when gel_cavity_extra installs the coupled model)
SUBTITLE = None             # override of the anchoring subtitle
TAG = ""                    # appended to figure titles

def set_scales():
    """re-anchored mode: colour limits for the lower pressures (fixed across time): pressure 0 .. next 0.5 above the cycle maximum; Re 0 .. next 20 above the maximum."""
    if C.ANCHOR != "reanchor": return
    phs = np.arange(0, 1, 1 / 60); sts = [C.lumen_state(p) for p in phs]
    pmax = max(s_["p"].max() for s_ in sts); rmax = max(s_["Re"].max() for s_ in sts)
    N_P.vmin, N_P.vmax = 0.0, float(np.ceil(pmax * 2) / 2); N_R.vmin, N_R.vmax = 0.0, float(np.ceil(rmax / 20) * 20); S_INFO.update(pmax=pmax, rmax=rmax)
    log("colour scales: pressure 0..%.1f mmHg (cycle max %.2f), Re 0..%.0f (max %.0f)" % (N_P.vmax, pmax, N_R.vmax, rmax))
S_INFO = {}

def color_fns(q, ph):
    """-> gel_rgb(P), fluid_rgb(P) for quantity q in {'p','f','r'} at phase ph."""
    st = C.lumen_state(ph)
    if q == "p":
        gel = lambda P: CM_P(N_P(C.gel_pressure_at(P, ph)))[:, :3]
        flu = lambda P: CM_P(N_P(np.interp(C.path_s(P), M.s, st["p"])))[:, :3]
    elif q == "f":
        gel = lambda P: CM_F(N_F(np.clip(C.gel_seepage_at(P, ph), 1e-7, None)))[:, :3]
        flu = lambda P: CM_F(N_F(np.clip(np.interp(C.path_s(P), M.s, np.abs(st["U"])) * 1e3, 1e-7, None)))[:, :3]
    else:
        gel = lambda P: np.broadcast_to(GEL_NEUTRAL, P.shape)
        flu = lambda P: CM_R(N_R(np.interp(C.path_s(P), M.s, st["Re"])))[:, :3]
    return gel, flu

_vis = {}
def get_vis(key, **kw):
    if key not in _vis: _vis[key] = C.visibility(**kw); log("visibility", key)
    return _vis[key]
def render(q, ph, key, **kw):
    v = get_vis(key, **kw); g, f = color_fns(q, ph); return C.shade(v, g, f, mfp=5.0), v

def path_xyz(s):
    LA, LB = M.seg_bounds["LA"], M.seg_bounds["LB"]; s = np.asarray(s, float)
    th = np.clip((s - LA) / M.RB, 0, np.pi)
    x = np.where(s < LA, M.LUM["art"]["x"], np.where(s < LA + LB, M.XC - M.RB * np.cos(th), M.LUM["ven"]["x"]))
    y = np.where(s < LA, M.YTIP_A - s, np.where(s < LA + LB, M.YC - M.RB * np.sin(th), M.YC + (s - LA - LB)))
    return np.stack([x, y, np.full_like(x, M.ZL)], -1)

def views():
    xA = M.LUM["art"]["x"]; ZC = [(2, M.ZL, +1)]; YC_ = [(1, 3.0, -1)]; XC_ = [(0, xA, -1)]
    return dict(
        obl=dict(az=-38, el=38), top=dict(az=0, el=90),
        zcut_top=dict(az=0, el=90, planes=ZC), zcut_obl=dict(az=-32, el=52, planes=ZC),
        ycut=dict(az=-90, el=0, planes=YC_), ycut_obl=dict(az=-62, el=30, planes=YC_),
        xcut=dict(az=203, el=22, planes=XC_), xcut_side=dict(az=180, el=0, planes=XC_),
        quarter=dict(az=-150, el=34, planes=[(0, xA, -1), (1, 3.0, -1)]))

def subtitle():
    if SUBTITLE: return SUBTITLE
    if C.ANCHOR == "reanchor": return subtitle_re()
    return ("ANCHORS — geometry: STL (lumen axes, bores %.1f / %.1f mm, U-bend, stubs) + 1.8 mm rod-molded gel lumens, GelMA to 70 %% depth.  "
            "SENSOR-ESTIMATED taps (beat-averaged MPRLS, 1.76 Hz) set pulse amplitude in the rigid plastic: inlet %.1f (upper-bound-like: pump vibration), U-bend %.2f, outlet %.2f mmHg p-p.\n"
            "Gradient shape along the gel span: imaging per-organoid profile (gold standard); all attenuation is put in the compliant gel lumens. "
            "Viscous (Poiseuille) drop from Q = 0.06 mL/s mean, x5 peak: only %.2f mmHg mean over the whole path.  "
            "Gel: Laplace, free top surface p = 0;  seepage = Darcy, k = 1e-16 m², µ = 1 mPa·s."
            % (2 * M.LUM["art"]["rbore"], 2 * M.LUM["ven"]["rbore"], TAP_IN, TAP_MID, TAP_OUT, M.s_v0[0]))

def subtitle_re():
    import textwrap
    R = C.M.RE; me = R["meta"]; ia = np.where(C.M.s_gel & C.M.s_art)[0][0]
    Etxt = ("E = %.1f kPa ASSUMED (literature; the video-fitted E is not distinguishable from it, see final_reanchor_scenarios.png)" if me["key"] in ("b", "d") else "E = %.1f kPa FITTED to the organoid motion") % (me["E"] / 1e3)
    t = ("VIDEO-constrained (primary): organoid motion at the organoids (peak 0.10-0.15 mm/s, 1.5 mm below the gel top, seen top-down) is reproduced by the model; %s.  The pulse at the gel inlet (%.2f mmHg p-p) is model-implied by the fit.  "
         "SENSOR-estimated: midpoint (U-bend) %.2f and output %.2f mmHg p-p, means %.2f / %.2f mmHg gauge.  The INPUT sensor is EXCLUDED (vibration/bubbles, far upstream) - weight 0.  "
         "COMPUTED: 1D Womersley flow + gel-lumen compliance (3D FE, STL bores); arterial mean = midpoint mean + viscous drop %.2f mmHg (computed, NOT measured).  "
         "ASSUMED: gel top = media head +%.2f mmHg (range 0.15-0.37; same gauge as the sensors), mean flow %.2f mL/s with x5 peak and the measured MIDPOINT pulse shape (mean flow pending measurement), soft outlet tube + inlet tubing compliance, Darcy k = 1e-16 m2, mu = 1 mPa s."
         % (Etxt, float(C.M.s_A[ia]), TAP_MID, C.TAP_OUT, C.TAP_MEAN["midpoint"], C.TAP_MEAN["output"], float(C.M.s_B[ia] - C.TAP_MEAN["midpoint"]), C.P_TOP, R["Qm"] * 1e6))
    return textwrap.fill(t, 270)

def cbar(fig, cax, q, **kw):
    cmap, norm = CMN[q]
    cb = fig.colorbar(cm.ScalarMappable(cmap=cmap, norm=norm), cax=cax, **kw); cb.set_label(LABEL[q], fontsize=10)
    if q == "f":
        o = kw.get("orientation", "vertical"); a = cb.ax
        span = a.axhspan if o == "vertical" else a.axvspan
        span(*C.V_TISSUE_IMG, color="k", alpha=0.85, lw=0)
    return cb

def panel(ax, img, title):
    ax.imshow(img, interpolation="lanczos"); ax.set_xticks([]); ax.set_yticks([])
    for sp_ in ax.spines.values(): sp_.set_color("0.8")
    ax.set_title(title, fontsize=12, loc="left", pad=5)

# ───────────────────────── arrows ─────────────────────────
def gel_arrows(ax, vis, axis, val, ph, spacing=2.6, length=1.5, color="k", min_inplane=0.35, region=None):
    """Direction arrows of Darcy seepage in the cut plane (uniform length: magnitude is the colour)."""
    u0, v0, res, cls = C.cap_texture(axis, val)
    o = [k for k in range(3) if k != axis]
    gu = np.arange(C.BB_LO[o[0]], C.BB_HI[o[0]], spacing) + spacing * 0.37; gv = np.arange(C.BB_LO[o[1]], C.BB_HI[o[1]], spacing) + spacing * 0.41
    U, V = np.meshgrid(gu, gv, indexing="ij"); P = np.zeros(U.shape + (3,)); P[..., axis] = val; P[..., o[0]] = U; P[..., o[1]] = V
    P = P.reshape(-1, 3)
    iu = np.clip(np.round((P[:, o[0]] - u0) / res).astype(int), 0, cls.shape[0] - 1); iv = np.clip(np.round((P[:, o[1]] - v0) / res).astype(int), 0, cls.shape[1] - 1)
    # keep points whose neighbourhood is gel (so arrows do not straddle plastic)
    gelm = cls == 2; er = ndi_erode(gelm, int(0.5 / res))
    keep = er[iu, iv]
    if region is not None: keep &= region(P)
    P = P[keep]
    q = C.gel_seepage_at(P, ph, vector=True); qn = np.linalg.norm(q, axis=1) + 1e-30
    qi = q.copy(); qi[:, axis] = 0; frac = np.linalg.norm(qi, axis=1) / qn
    ok = frac > min_inplane; P = P[ok]; d = qi[ok] / np.linalg.norm(qi[ok], axis=1)[:, None]
    p0 = C.project(vis, P - d * length / 2); p1 = C.project(vis, P + d * length / 2)
    ax.quiver(p0[:, 0], p0[:, 1], p1[:, 0] - p0[:, 0], p1[:, 1] - p0[:, 1], angles="xy", scale_units="xy", scale=1,
              color=color, width=0.0022, headwidth=4.2, headlength=4.6, headaxislength=4.0, alpha=0.9, zorder=5)

def ndi_erode(m, n):
    from scipy import ndimage as ndi
    return ndi.binary_erosion(m, iterations=max(1, n)) if n < 6 else (ndi.uniform_filter(m.astype(np.float32), 2 * n + 1) > 0.999)

def lumen_arrows(ax, vis, ph, s_list, length=3.2, color="white", k=1.0):
    st = C.lumen_state(ph, s=np.array(s_list)); sg = np.sign(st["Q"])
    a = path_xyz(np.array(s_list) - sg * length / 2); b = path_xyz(np.array(s_list) + sg * length / 2)
    p0, p1 = C.project(vis, a), C.project(vis, b)
    for u, v in zip(p0, p1):
        ax.annotate("", xy=v, xytext=u, arrowprops=dict(arrowstyle="-|>,head_width=%.2f,head_length=%.2f" % (0.28 * k, 0.55 * k), color=color, lw=1.6 * k, shrinkA=0, shrinkB=0,
                                                         path_effects=[pe.Stroke(linewidth=3.2 * k, foreground="0.15"), pe.Normal()]), zorder=6)
import matplotlib.patheffects as pe

def s_marks():
    LA, LB = M.seg_bounds["LA"], M.seg_bounds["LB"]
    return [6, 16, 27, 38, 52, LA + LB / 2, LA + LB + 8, LA + LB + 27, LA + LB + 38, LA + LB + 49, M.S_TOT - 6]

def txt(ax, vis, P, s, dx=0, dy=0, **kw):
    p = C.project(vis, np.asarray(P, float))
    kw.setdefault("fontsize", 9); kw.setdefault("ha", "center"); kw.setdefault("va", "center")
    t = ax.text(p[0] + dx, p[1] + dy, s, **kw); t.set_path_effects([pe.Stroke(linewidth=2.5, foreground="white"), pe.Normal()]); return t

# ───────────────────────── figures ─────────────────────────
def fig_pressure():
    V = views(); PW, PH_ = 1150, 800; ph = PH_PEAK
    spec = [("A  Opaque gel (top surface = media head, %s)" % ("p = 0" if C.ANCHOR != "reanchor" else "+%.2f mmHg" % C.P_TOP), "pA", dict(V["obl"], gel="opaque")),
            ("B  Same camera, translucent gel: lattice, troughs, stubs and lumens show through", "pB", dict(V["obl"], gel="translucent")),
            ("C  Top-down through the translucent gel (ports at right, arterial lumen on top)", "pC", dict(V["top"], gel="translucent")),
            ("D  Cut at lumen-axis height z = %.1f mm: pressure INSIDE the whole flow path + gel" % M.ZL, "pD", dict(V["zcut_obl"])),
            ("E  Cross-section at y = 3 mm (between ribs), straight on", "pE", dict(V["ycut"])),
            ("F  Lengthwise cut along the arterial lumen (x = %.1f mm)" % M.LUM["art"]["x"], "pF", dict(V["xcut"]))]
    fig = plt.figure(figsize=(21, 10.9), facecolor="white")
    gs = fig.add_gridspec(2, 3, left=0.01, right=0.945, top=0.865, bottom=0.02, wspace=0.03, hspace=0.10)
    for i, (title, key, kw) in enumerate(spec):
        img, vis = render("p", ph, key, W=PW, Hh=PH_, ss=3 if kw.get("gel") != "translucent" else 2, **kw)
        ax = fig.add_subplot(gs[i // 3, i % 3]); panel(ax, img, title)
        if key == "pD":
            if C.ANCHOR == "reanchor":
                ia = np.where(M.s_gel & M.s_art)[0][0]
                txt(ax, vis, [M.LUM["art"]["x"], 30, M.ZL], "gel inlet (model) %.2f p-p" % M.s_A[ia], dx=-125, dy=-40, fontsize=9.5); txt(ax, vis, [M.LUM["ven"]["x"], 25, M.ZL], "outlet (sensor) %.2f p-p" % TAP_OUT, dx=40, dy=62, fontsize=9.5)
                txt(ax, vis, [M.XC, M.YC - 4, M.ZL], "U-bend (sensor) %.2f p-p" % TAP_MID, dx=95, dy=75, fontsize=9.5)
            else:
                txt(ax, vis, [M.LUM["art"]["x"], 30, M.ZL], "inlet %.2f" % TAP_IN, dx=-125, dy=-40, fontsize=10); txt(ax, vis, [M.LUM["ven"]["x"], 25, M.ZL], "outlet %.2f" % TAP_OUT, dx=40, dy=62, fontsize=10)
                txt(ax, vis, [M.XC, M.YC - 4, M.ZL], "U-bend %.2f" % TAP_MID, dx=95, dy=75, fontsize=10)
        if key == "pE":
            txt(ax, vis, [M.LUM["art"]["x"], 3, M.ZL], "arterial\nlumen", dy=-62, fontsize=9.5); txt(ax, vis, [M.LUM["ven"]["x"], 3, M.ZL], "venous\nlumen", dy=-62, fontsize=9.5)
            txt(ax, vis, [0, 3, M.ZTOP], ("free gel surface, p = 0" if C.ANCHOR != "reanchor" else "free surface = media head +%.2f" % C.P_TOP), dy=16, fontsize=9.5)
        log("pressure panel", key)
    cbar(fig, fig.add_axes([0.955, 0.15, 0.011, 0.6]), "p")
    fig.text(0.01, 0.988, "Pressure at peak systole — gel and perfusate along the whole path, one scene / one camera / one z-buffer per panel" + TAG, fontsize=16, va="top", weight="bold")
    fig.text(0.01, 0.953, subtitle(), fontsize=9.6, va="top", color="0.25", linespacing=1.35)
    fig.savefig(f"{OUT}/final_pressure{SUF}.png", dpi=100); plt.close(fig); log("wrote final_pressure%s.png" % SUF)

def wrapp(t, w=270):
    import textwrap
    return "\n".join(textwrap.fill(p, w) for p in t.split("\n"))

def seep_note(a):
    if C.ANCHOR != "reanchor": return ""
    w = a["wall_flux_nLs"]; dv, da = a["ven_lumen_minus_head_min"], a["art_lumen_minus_head_min"]
    return ("\nSeepage direction (media head +%.2f mmHg, same gauge): over the cycle the venous lumen stays at or above the head within %.2f mmHg (its lowest point, U-bend end in diastole, is %+.2f mmHg relative to the head) and the net venous wall flux is %.2f..%.2f nL/s (+ = out of lumen), "
            "so media is %s into the venous lumen.  The arterial inlet end troughs %+.2f mmHg relative to the head in diastole (net arterial wall flux %.2f..%.2f nL/s): a small diastolic inflow at the arterial inlet end is possible." % (a["p_top"], abs(dv), dv, w["ven_min"], w["ven_max"], "NOT drawn" if not a["media_drawn_into_ven"] else "DRAWN", da, w["art_min"], w["art_max"]))

def fig_flow():
    V = views(); ph = PH_PEAK; a = C.anchors()
    fig = plt.figure(figsize=(21, 11.6), facecolor="white")
    gs = fig.add_gridspec(2, 2, left=0.01, right=0.89, top=0.815, bottom=0.02, wspace=0.03, hspace=0.11, width_ratios=[1.45, 1], height_ratios=[1.12, 1])
    # A: z-cut top-down
    img, vis = render("f", ph, "fA", W=1500, Hh=800, ss=3, **V["zcut_top"]); ax = fig.add_subplot(gs[0, 0])
    panel(ax, img, "A  Cut at lumen-axis height (z = %.1f mm), top-down: perfusate round the U-bend; seepage in the gel" % M.ZL)
    gel_arrows(ax, vis, 2, M.ZL, ph, spacing=2.4, length=1.5); lumen_arrows(ax, vis, ph, s_marks())
    txt(ax, vis, [M.LUM["art"]["x"], 31, M.ZL], "IN", dx=62, color="k", weight="bold", fontsize=11); txt(ax, vis, [M.LUM["ven"]["x"], 25.5, M.ZL], "OUT", dx=70, color="k", weight="bold", fontsize=11)
    # B: y=3 section
    img, vis = render("f", ph, "fB", W=1035, Hh=800, ss=3, **V["ycut"]); ax = fig.add_subplot(gs[0, 1])
    panel(ax, img, "B  Cross-section at y = 3 mm: seepage arterial → venous lumen and up to the free surface")
    gel_arrows(ax, vis, 1, 3.0, ph, spacing=1.7, length=1.05)
    for nm, sym in (("art", "⊙ toward viewer"), ("ven", "⊗ away")):
        txt(ax, vis, [M.LUM[nm]["x"], 3, M.ZL], nm + "erial lumen\n" + sym if nm == "art" else "venous lumen\n" + sym, dy=135, fontsize=10)
    # C: x-cut side view
    img, vis = render("f", ph, "fC", W=1500, Hh=715, ss=3, **V["xcut_side"]); ax = fig.add_subplot(gs[1, 0])
    panel(ax, img, "C  Lengthwise section through the arterial lumen (x = %.1f mm), side-on: inlet at left" % M.LUM["art"]["x"])
    gel_arrows(ax, vis, 0, M.LUM["art"]["x"], ph, spacing=2.2, length=1.4); lumen_arrows(ax, vis, ph, [6, 16, 27, 38, 52])
    # D: quarter cut
    img, vis = render("f", ph, "fD", W=1035, Hh=715, ss=3, **V["quarter"]); ax = fig.add_subplot(gs[1, 1])
    panel(ax, img, "D  Quarter cut-away for orientation (same colour scale)")
    cb = cbar(fig, fig.add_axes([0.957, 0.10, 0.011, 0.70]), "f")
    cb.ax.text(-0.6, 0.125, "imaged gel (solid) motion\n0.10–0.15 mm/s, poroelastic\n(not a fluid flux)", transform=cb.ax.get_yaxis_transform(), ha="right", va="center", fontsize=8.5)
    cb.ax.text(-0.6, 30, "perfusate in\nlumens/tubes", transform=cb.ax.get_yaxis_transform(), ha="right", va="center", fontsize=8.5, color="#0b4d1c")
    cb.ax.text(-0.6, 8e-6, "gel Darcy\nseepage", transform=cb.ax.get_yaxis_transform(), ha="right", va="center", fontsize=8.5, color="#2e7d32")
    fig.text(0.01, 0.988, "Flow speed at peak systole — perfusate and gel Darcy seepage on ONE log scale; arrows = direction only" + TAG, fontsize=16, va="top", weight="bold")
    fig.text(0.01, 0.957, wrapp(subtitle() + "\nPeak lumen velocity: arterial gel lumen %.1f cm/s (mean %.1f), venous %.1f.  Gel seepage: median %.1e, 99th pct %.1e, max %.1e mm/s (%.0f nm/s at the arterial lumen wall) "
             "— total seepage out of the arterial lumen = %.0e of the peak lumen flow."
             % (a["rows"][2]["Upeak"], a["rows"][2]["Umean"], a["rows"][4]["Upeak"], a["seep_med"], a["seep_p99"], a["seep_max"], a["seep_max"] * 1e6, a["seep_ratio"]) + seep_note(a)), fontsize=9.4, va="top", color="0.25", linespacing=1.35)
    fig.savefig(f"{OUT}/final_flow{SUF}.png", dpi=100); plt.close(fig); log("wrote final_flow%s.png" % SUF)

def shade_spans(ax):
    for m, c in ((M.s_gel & M.s_art, "#c6dbef"), (M.s_gel & ~M.s_art, "#c6dbef")):
        s = M.s[m]; ax.axvspan(s[0], s[-1], color=c, alpha=0.55, lw=0)
    LA, LB = M.seg_bounds["LA"], M.seg_bounds["LB"]; ax.axvspan(LA, LA + LB, color="0.88", lw=0)
    ax.set_xlim(0, M.S_TOT); ax.grid(alpha=0.25); ax.set_xlabel("path length s from inlet port (mm)")

def fig_reynolds():
    V = views(); ph = PH_PEAK; a = C.anchors()
    fig = plt.figure(figsize=(21, 12.2), facecolor="white")
    gs = fig.add_gridspec(2, 3, left=0.04, right=0.94, top=0.835, bottom=0.06, wspace=0.2, hspace=0.16, height_ratios=[1.55, 1])
    img, vis = render("r", ph, "rA", W=1500, Hh=820, ss=3, **V["zcut_top"]); ax = fig.add_subplot(gs[0, 0:2])
    panel(ax, img, "A  Reynolds number inside the flow path at peak systole (cut at lumen-axis height, top-down; gel shown uncoloured)")
    lumen_arrows(ax, vis, ph, s_marks(), length=2.6)
    LA, LB = M.seg_bounds["LA"], M.seg_bounds["LB"]
    lab = [(0, 1.0, -175), (1, 12.0, -105), (2, 33.0, -62), (3, LA + LB / 2, 0), (4, LA + LB + 33, 62), (5, M.S_TOT - 9, 112)]
    for i, s0, side in lab:
        r = a["rows"][i]; P = path_xyz(np.array(s0))
        t = "%s  Ø%.2f mm\nRe mean %.0f / peak %.0f" % (r["seg"], r["D"], r["Remean"], r["Repeak"])
        if i == 3: txt(ax, vis, P, t, dx=-10, dy=-150, fontsize=9.5)
        else: txt(ax, vis, P, t, dy=side, dx=95 if i in (1, 5) else 0, fontsize=9.5)
    img, vis = render("r", ph, "rB", W=760, Hh=820, ss=3, **V["xcut"]); ax = fig.add_subplot(gs[0, 2])
    panel(ax, img, "B  Lengthwise cut along the arterial lumen")
    cbar(fig, fig.add_axes([0.952, 0.42, 0.010, 0.42]), "r")
    phs = np.linspace(0, 1, 240, endpoint=False); sts = [C.lumen_state(p) for p in phs]; str_ = [C.lumen_state(p, elastic=False) for p in phs]
    ax = fig.add_subplot(gs[1, 0]); shade_spans(ax)
    ax.plot(M.s, M.s_D, color="0.2", lw=2, label="bore (STL; 1.8 mm rod in gel)"); ax.plot(M.s, C.lumen_state(PH_PEAK)["D"], color="#6a51a3", lw=1.6, ls="--", label="gel lumen at peak systole (dilated)")
    ax.set_ylabel("bore diameter (mm)"); ax.set_ylim(0, 4); ax.legend(fontsize=8.5, loc="lower center"); ax.set_title("C  Local bore along the path (blue = gel-lumen spans, grey = U-bend)", loc="left", fontsize=11)
    ax = fig.add_subplot(gs[1, 1]); shade_spans(ax)
    Umax = np.max([s["U"] for s in sts], 0) * 100; Umin = np.min([s["U"] for s in sts], 0) * 100; Um = np.mean([s["U"] for s in sts], 0) * 100
    ax.fill_between(M.s, Umin, Umax, color="#a1d99b", alpha=0.6, label="range over the cycle"); ax.plot(M.s, Um, color="#00441b", lw=2, label="cycle mean"); ax.plot(M.s, Umax, color="#238b45", lw=1.2, label="peak systole")
    ax.axhline(0, color="k", lw=0.6); ax.set_ylabel("mean velocity (cm/s)"); ax.legend(fontsize=8.5); ax.set_title("D  Perfusate velocity" + ("" if SUBTITLE else " (pulsatility damped ∝ pressure amplitude: ASSUMED)"), loc="left", fontsize=11)
    ax = fig.add_subplot(gs[1, 2]); shade_spans(ax)
    Rmax = np.max([s["Re"] for s in sts], 0); Rr = np.max([s["Re"] for s in str_], 0); Rm = C.RHO * Um / 100 * M.s_D * 1e-3 / C.MU
    ax.plot(M.s, Rr, color="0.45", lw=1.4, ls="--", label="peak, rigid lumen"); ax.plot(M.s, Rmax, color="#3f007d", lw=2, label="peak, dilating gel lumen"); ax.plot(M.s, Rm, color="#9e9ac8", lw=2, label="cycle mean")
    ax.set_ylabel("Reynolds number"); ax.set_ylim(0, N_R.vmax if C.ANCHOR == "reanchor" else 240); ax.legend(fontsize=8.5); ax.set_title("E  Re = ρ U D / µ  (laminar everywhere; Womersley ≈ %.1f in the gel lumen)" % a["womersley_gel"], loc="left", fontsize=11)
    fig.text(0.01, 0.988, "Reynolds number along the flow path — local STL bore × local mean velocity" + TAG, fontsize=16, va="top", weight="bold")
    fig.text(0.01, 0.957, wrapp(subtitle() + "\nElastic effect: the gel lumen dilates with the pulse (%s), which lowers peak Re there by ≈ %.0f %% (Re ∝ Q/D). "
             "Brief flow reversal at the inlet in diastole follows from mean + ×5 peak with the assumed waveform; it is not measured."
             % ("from the 3D elastic compliance" if SUBTITLE else "5 % at the inlet end is an ESTIMATE, scaled by the local pulse amplitude", 100 * (1 - Rmax[M.s_gel & M.s_art].max() / Rr[M.s_gel & M.s_art].max()))), fontsize=9.4, va="top", color="0.25", linespacing=1.35)
    fig.savefig(f"{OUT}/final_reynolds{SUF}.png", dpi=100); plt.close(fig); log("wrote final_reynolds%s.png" % SUF)

PHASES = [0.0, 0.18, 0.36, PH_PEAK, 0.70, 0.85]      # increasing; PH_PEAK = peak of the measured pulse
def fig_timeseries():
    V = views(); PW, PH_ = 640, 330
    fig = plt.figure(figsize=(22, 10.4), facecolor="white")
    gs = fig.add_gridspec(4, 6, left=0.045, right=0.985, top=0.905, bottom=0.085, wspace=0.03, hspace=0.16, height_ratios=[0.62, 1, 1, 1])
    axw = fig.add_axes([0.2, 0.815, 0.6, 0.095]); pp = np.linspace(0, 1, 400)
    st0 = [C.lumen_state(p, s=np.array([0.0])) for p in pp]
    re_ = C.ANCHOR == "reanchor"; ia = np.where(M.s_gel & M.s_art)[0][0]; sg = np.array([M.s[ia]]) if re_ else np.array([0.0])
    axw.plot(pp, [C.lumen_state(p, s=sg)["p"][0] for p in pp], color="#08519c", lw=2, label=("model pressure at the gel inlet (fit; input NOT used)" if re_ else "model inlet pressure = SENSOR input beat average (mmHg above outlet diastolic; ±3 SEM band)"))
    axw.plot(pp, [s["Q"][0] / C.QM() for s in st0], color="#238b45", lw=2, label="inlet flow / mean (x5 peak; shape ASSUMED = %s pulse)" % C.WAVE)
    for k, c_ in (("input", "#08519c"), ("midpoint", "#238b45" if C.ANCHOR == "reanchor" else "#6baed6"), ("output", "#a63603" if C.ANCHOR == "reanchor" else "#9ecae1")):
        tt = C.SENS["time_ms"] * 1e-3 * C.F0_PULSE; m_, e_ = C.SENS[k + "_mean"], C.SENS[k + "_sem"]
        if re_ and k == "input": axw.plot(tt, m_, color="0.65", lw=1.2, ls="--", label="SENSOR input: NOT USED (off scale, %.1f)" % m_.max()); continue
        if k != "input": axw.plot(tt, m_, color=c_, lw=1.3, label="SENSOR %s (±SEM band)" % k)
        axw.fill_between(tt, m_ - 3 * e_, m_ + 3 * e_, color=c_, alpha=0.35, lw=0)
    axw.axhline(0, color="k", lw=0.5)
    for i, p in enumerate(PHASES): axw.axvline(p, color="0.3", ls=":", lw=1); axw.text(p + 0.006, (4.6 if re_ else 12.2), "%d" % (i + 1), ha="left", fontsize=10, weight="bold")
    axw.set_xlim(0, 1); axw.set_ylim((-2.0, 5.6) if re_ else (-1.2, 19)); axw.set_xlabel("phase of pump cycle (period %.3f s, %.2f Hz)" % (1 / C.F0_PULSE, C.F0_PULSE)); axw.legend(fontsize=7.5, loc="upper left", bbox_to_anchor=(1.005, 1.08), ncol=1, frameon=False) if re_ else axw.legend(fontsize=8, loc="upper left", ncol=2); axw.grid(alpha=0.25)
    names = {"p": "PRESSURE", "f": "FLOW SPEED (log)", "r": "REYNOLDS"}
    for r, q in enumerate("pfr"):
        for c, ph in enumerate(PHASES):
            img, vis = render(q, ph, "ts", W=PW, Hh=PH_, ss=3, **V["zcut_top"])
            ax = fig.add_subplot(gs[r + 1, c]); panel(ax, img, "")
            if q != "p": lumen_arrows(ax, vis, ph, [16, 38, M.seg_bounds["LA"] + M.seg_bounds["LB"] / 2, M.S_TOT - 49, M.S_TOT - 16], length=3.4, k=0.6)
            st = C.lumen_state(ph, s=np.array([0.0, 34.0]))
            info = {"p": "inlet %.2f mmHg" % st["p"][0], "f": "art. gel lumen %+.1f cm/s" % (st["U"][1] * 100), "r": "art. gel lumen Re %.0f" % st["Re"][1]}[q]
            ax.set_title(("%d   phase %.2f  (t = %.0f ms)      " % (c + 1, ph, 1e3 * ph / C.F0_PULSE) if r == 0 else "") + info, fontsize=10, loc="left", pad=3)
            if c == 0: ax.set_ylabel(names[q], fontsize=12, weight="bold")
        log("timeseries row", q)
    for r, q in enumerate("pfr"):
        cax = fig.add_axes([0.045 + 0.32 * r, 0.045, 0.27, 0.013]); cb = cbar(fig, cax, q, orientation="horizontal"); cb.set_label(LABEL[q], fontsize=9)
    fig.text(0.01, 0.99, "One pump cycle — pressure, flow speed and Reynolds number at six phases (lumen-axis cut, top-down; fixed colour scales)" + TAG, fontsize=16, va="top", weight="bold")
    fig.text(0.01, 0.955, "Inlet at top right, U-bend at left, outlet at bottom right. " + ("" if SUBTITLE else "Pulse amplitude is lost along the two gel-lumen spans (compliance), not by viscous drop; ") + "Gel seepage direction follows the instantaneous pressure gradient.", fontsize=10, va="top", color="0.25")
    fig.savefig(f"{OUT}/final_timeseries{SUF}.png", dpi=100); plt.close(fig); log("wrote final_timeseries%s.png" % SUF)

def gifs(nf=30):
    import imageio_ffmpeg
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    ff = imageio_ffmpeg.get_ffmpeg_exe(); V = views()
    phs = np.arange(nf) / nf; pp = np.linspace(0, 1, 300)
    titles = {"p": "Pressure (mmHg above outlet diastolic)" if C.ANCHOR != "reanchor" else "Gauge pressure (mmHg; sensor reference, media head +%.2f)" % C.P_TOP, "f": "Flow speed (mm/s, log): lumen velocity & gel seepage", "r": "Reynolds number in the flow path"}
    for q, name in (("p", "pressure"), ("f", "flow"), ("r", "reynolds")):
        frames = []
        right = "g_ycut" if q != "r" else "g_xcut"
        for i, ph in enumerate(phs):
            imL, vL = render(q, ph, "g_zcut", W=560, Hh=400, ss=2, **V["zcut_obl"])
            imR, vR = render(q, ph, right, W=400, Hh=400, ss=2, **(V["ycut"] if q != "r" else V["xcut"]))
            fig = plt.figure(figsize=(9.9, 4.9), dpi=100, facecolor="white")
            a1 = fig.add_axes([0.005, 0.085, 0.565, 0.815]); a1.imshow(imL, interpolation="lanczos"); a1.axis("off")
            a2 = fig.add_axes([0.575, 0.085, 0.405, 0.815]); a2.imshow(imR, interpolation="lanczos"); a2.axis("off")
            if q == "f":
                lumen_arrows(a1, vL, ph, [16, 38, M.seg_bounds["LA"] + M.seg_bounds["LB"] / 2, M.S_TOT - 49, M.S_TOT - 16], length=3.0)
                gel_arrows(a2, vR, 1, 3.0, ph, spacing=2.6, length=1.5)
            if q == "r": lumen_arrows(a1, vL, ph, [16, 38, M.seg_bounds["LA"] + M.seg_bounds["LB"] / 2, M.S_TOT - 49, M.S_TOT - 16], length=3.0)
            fig.text(0.01, 0.975, titles[q], fontsize=12.5, weight="bold", va="top")
            cb = cbar(fig, fig.add_axes([0.05, 0.065, 0.50, 0.022]), q, orientation="horizontal"); cb.set_label(""); cb.ax.tick_params(labelsize=8)
            aw = fig.add_axes([0.66, 0.045, 0.31, 0.105]); aw.plot(pp, C.waveform(pp), color="0.3", lw=1.3); aw.plot([ph], [C.waveform(ph)], "o", color="#cb181d", ms=6)
            aw.set_xlim(0, 1); aw.set_ylim(-0.08, 1.12); aw.set_xticks([]); aw.set_yticks([]); aw.set_title(("pump pulse" if C.ANCHOR != "reanchor" else "midpoint pulse (measured)") + ", t = %3.0f ms of %.0f" % (1e3 * ph / C.F0_PULSE, 1e3 / C.F0_PULSE), fontsize=8, pad=2)
            cv = FigureCanvasAgg(fig); cv.draw(); frames.append(np.asarray(cv.buffer_rgba())[..., :3].copy()); plt.close(fig)
        Hh, W = frames[0].shape[:2]; rawp = f"{OUT}/_g.raw"; np.stack(frames).tofile(rawp); pal = f"{OUT}/_pal.png"; gif = f"{OUT}/final_{name}{SUF}_cycle.gif"
        inp = ["-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "%dx%d" % (W, Hh), "-r", "10", "-i", rawp]
        subprocess.run([ff, "-y", "-hide_banner", "-loglevel", "error", *inp, "-vf", "palettegen=max_colors=256:stats_mode=full", pal], check=True)
        subprocess.run([ff, "-y", "-hide_banner", "-loglevel", "error", *inp, "-i", pal, "-lavfi", "paletteuse=dither=bayer:bayer_scale=5:diff_mode=rectangle", "-loop", "0", gif], check=True)
        os.remove(rawp); os.remove(pal); log("wrote %s %.2f MB" % (gif, os.path.getsize(gif) / 1e6))

def fig_verify():
    A, V_ = M.LUM["art"], M.LUM["ven"]; ph = PH_PEAK; gel_rgb, flu_rgb = color_fns("p", ph)
    specs = [(1, 3.0, "x–z section at y = 3.0 (between ribs)"), (1, 0.01, "x–z section at y = 0 (through a rib)"), (1, 14.0, "x–z section at y = 14 (through tube stubs)"),
             (0, A["x"], "y–z section at x = %.2f (arterial lumen axis)" % A["x"]), (0, V_["x"], "y–z section at x = %.2f (venous lumen axis)" % V_["x"]),
             (2, M.ZL, "x–y section at z = %.2f (lumen axis height)" % M.ZL), (2, 8.0, "x–y section at z = 8.0 (through lattice)"), (2, M.ZTOP - 0.5, "x–y section at z = %.2f (above lattice)" % (M.ZTOP - 0.5))]
    fig = plt.figure(figsize=(21, 23)); gs = fig.add_gridspec(4, 6, height_ratios=[1.0, 0.72, 1.7, 0.95], hspace=0.26, wspace=0.42)
    axes = [fig.add_subplot(gs[0, 0:2]), fig.add_subplot(gs[0, 2:4]), fig.add_subplot(gs[0, 4:6]), fig.add_subplot(gs[1, 0:3]), fig.add_subplot(gs[1, 3:6]),
            fig.add_subplot(gs[2, 0:2]), fig.add_subplot(gs[2, 2:4]), fig.add_subplot(gs[2, 4:6])]
    nm = "xyz"
    for axp, (axis, val, title) in zip(axes, specs):
        u0, v0, res, cls = C.cap_texture(axis, val); o = [k for k in range(3) if k != axis]
        st = 2; cl = cls[::st, ::st]
        rgb = np.ones(cl.shape + (3,)); rgb[cl == 1] = 0.80
        P = np.zeros(cl.shape + (3,), np.float32); P[..., axis] = val; P[..., o[0]] = (u0 + res * st * np.arange(cl.shape[0]))[:, None]; P[..., o[1]] = (v0 + res * st * np.arange(cl.shape[1]))[None, :]
        if (cl == 2).any(): rgb[cl == 2] = gel_rgb(P[cl == 2])
        if (cl == 3).any(): rgb[cl == 3] = flu_rgb(P[cl == 3])
        ext = [u0, u0 + res * cls.shape[0], v0, v0 + res * cls.shape[1]]
        axp.imshow(np.transpose(rgb, (1, 0, 2)), origin="lower", extent=ext, interpolation="nearest")
        axp.add_collection(LineCollection(C.section(axis, val), colors="k", linewidths=0.7))
        if axis == 1:
            axp.set_xlim(-19.5, 19.5); axp.set_ylim(-4.5, 18); axp.axhline(M.ZTOP, color="C3", ls="--", lw=1); axp.text(19.2, M.ZTOP + 0.25, "gel top z=%.2f" % M.ZTOP, color="C3", ha="right", fontsize=8)
            for L in (A, V_): axp.add_patch(plt.Circle((L["x"], L["z"]), C.RL if abs(val) < M.YT else L["rbore"], fill=False, ec="C3", lw=1.2))
        elif axis == 0:
            axp.set_xlim(-40, 35); axp.set_ylim(-4.5, 18); axp.axhline(M.ZTOP, color="C3", ls="--", lw=1)
            L = A if val < 0 else V_
            for sg in (1, -1): axp.plot([-M.YT, M.YT], [L["z"] + sg * C.RL] * 2, color="C3", lw=1.2, ls=":")
            axp.text(0, L["z"] + 2.3, "molded gel lumen d=%.1f" % C.D_GEL_LUMEN, ha="center", va="center", fontsize=8, color="C3")
        else:
            axp.set_xlim(-20, 20); axp.set_ylim(-40, 35); th = np.linspace(0, 2 * np.pi, 300); axp.plot(M.RIN * np.cos(th), M.RIN * np.sin(th), color="C3", ls="--", lw=0.8)
        axp.set_aspect("equal"); axp.set_title(title, fontsize=10); axp.set_xlabel(nm[o[0]] + " (mm)"); axp.set_ylabel(nm[o[1]] + " (mm)"); axp.grid(alpha=0.25, lw=0.4)
    cb = fig.colorbar(cm.ScalarMappable(cmap=CM_P, norm=N_P), ax=axes, fraction=0.012, pad=0.015); cb.set_label("pressure at peak systole (mmHg above outlet diastolic) — gel and perfusate")
    # anchoring plots
    ax = fig.add_subplot(gs[3, 0:2]); shade_spans(ax)
    ax.plot(M.s, M.s_A, color="#08519c", lw=2.2, label="model pulse amplitude A(s)")
    LA, LB = M.seg_bounds["LA"], M.seg_bounds["LB"]
    ax.plot([0, LA + LB / 2, M.S_TOT], [TAP_IN, TAP_MID, TAP_OUT], "o", color="k", ms=8, label="sensor taps (MEASURED p-p)")
    ax.plot(M.s, (M.s_v0 + (1 - W_MEAN) * M.s_v1), color="#238b45", lw=1.6, label="Poiseuille drop to outlet at peak flow (computed)")
    ax.set_ylabel("mmHg"); ax.legend(fontsize=8.5); ax.set_title("Pulse amplitude along the path (blue bands = gel-lumen spans, grey = U-bend)", fontsize=10)
    ax = fig.add_subplot(gs[3, 2:4]); f = np.linspace(0, 1, 200); sc = TAP_IN - TAP_OUT
    ax.plot(f, sc * M.d_fun(f), color="#08519c", lw=2.2, label="model: A_art − A_ven (pooled imaging shape, monotone)")
    ax.plot(f, sc * M.d_fun_rep2(f), color="#6baed6", lw=1.4, ls="--", label="alternative: rep-2 imaging shape")
    so = np.array(C.S_ORG); ax.plot(so, sc * np.array(C.IMG_POOL), "s", color="k", ms=7, label="imaging per-organoid ΔP, pooled (scaled: port organoid = sensor ΔP)")
    ax.plot(so, sc * np.array(C.IMG_REP2), "^", color="0.5", ms=7, label="imaging, rep 2")
    ax.plot(f, TAP_IN * np.exp(-np.log(TAP_IN / TAP_MID) * (1 - f)) - (TAP_MID - (TAP_MID - TAP_OUT) * f), color="C3", lw=1.2, ls=":", label="sensor-only exponential through the taps")
    ax.axvspan(0, 0.15, color="0.9", lw=0); ax.axvspan(0.85, 1, color="0.9", lw=0); ax.text(0.075, 0.5, "not\nimaged", ha="center", fontsize=8, color="0.4"); ax.text(0.925, 0.5, "not\nimaged", ha="center", fontsize=8, color="0.4")
    ax.set_xlabel("position along gel span (0 = U-bend end, 1 = port end)"); ax.set_ylabel("trans-gel ΔP amplitude (mmHg p-p)"); ax.legend(fontsize=7.5, loc="upper left"); ax.grid(alpha=0.25); ax.set_ylim(0, 21)
    ax.set_title("Gradient shape = imaging; absolute scale = sensors", fontsize=10)
    ax = fig.add_subplot(gs[3, 4:6]); shade_spans(ax); ax.plot(M.s, M.s_D, color="0.2", lw=2); ax.set_ylabel("bore diameter (mm)"); ax.set_ylim(0, 4)
    ax.set_title("Bore along the path, measured from STL sections (1.8 mm = rod-molded gel lumen)", fontsize=10)
    fig.suptitle("Verification in STL mm coordinates — black lines: exact STL/plane intersections; grey: STL solid (even-odd fill); blue: gel voxel domain and perfusate, coloured by pressure.\n"
                 "Measured: wall inner R=%.2f, rim z=%.2f, deepest floor z=%.2f, lattice top z=9.0, gel top (70%%) z=%.2f; lumen axes x=%.2f / %.2f at z=%.2f; stubs end |y|=%.2f; U-bend centre y=%.1f"
                 % (M.RIN, M.RIM, M.FLOOR, M.ZTOP, A["x"], V_["x"], M.ZL, M.YT, M.YC), fontsize=12, y=0.925)
    fig.savefig(f"{OUT}/final_verify.png", dpi=90, bbox_inches="tight"); plt.close(fig); log("wrote final_verify.png")

def report():
    a = C.anchors()
    print("\n=== segments (D mm | pulse amplitude in→out mmHg p-p | U mean/peak cm/s | Re mean/peak) ===")
    for r in a["rows"]: print("  %-26s D=%.2f  A %.2f→%.2f  U %.2f / %.2f  Re %.0f / %.0f" % (r["seg"], r["D"], r["A_in"], r["A_out"], r["Umean"], r["Upeak"], r["Remean"], r["Repeak"]))
    for k, v in a.items():
        if k != "rows": print("  %-22s %s" % (k, v))

def main(argv=None):
    global OUT
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="gel_cavity_out"); ap.add_argument("what", nargs="*", default=[])
    a = ap.parse_args(argv); OUT = a.out; os.makedirs(OUT, exist_ok=True)
    what = a.what or ["report", "verify", "pressure", "flow", "reynolds", "timeseries", "gifs"]
    C.build(OUT)
    fn = dict(report=report, verify=fig_verify, pressure=fig_pressure, flow=fig_flow, reynolds=fig_reynolds, timeseries=fig_timeseries, gifs=gifs)
    set_scales()
    if C.ANCHOR == "reanchor":
        global SUBTITLE; SUBTITLE = subtitle_re()
    for w in what: fn[w]()
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
