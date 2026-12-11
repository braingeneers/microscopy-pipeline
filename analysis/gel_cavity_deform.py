#!/usr/bin/env python3
"""Gel deformation driven by the re-anchored lumen pressures (3D linear elasticity, gel_cavity_elastic.py).

    python analysis/gel_cavity_deform.py --out OUTDIR [--level auto|h0.4|h0.2|g0.1 ...] [numbers deformation timeseries gif]

--level: elastic grid level (see gel_cavity_elastic.parse_level); default "auto" = the finest level whose basis npz exists in OUTDIR.

Pressure on the molded lumen walls = anchored p(s,t) at the elastic knots; displacement is measured relative to the
DIASTOLIC (phase 0, minimum-pressure) state.  Linear gel, nu fixed (0.499), so u scales as 1/E exactly.
PREDICTED: displacement field for a given E.  ASSUMED: E = @E@ kPa (5 % GelMA literature), perfect bonding to plastic,
undrained (no fluid exchange), small strain, the anchored in-phase pressure profile along the lumens.
"""
from __future__ import annotations
import argparse, os, sys, re
import numpy as np
from scipy import ndimage as ndi
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, matplotlib.cm as cm
from matplotlib.colors import Normalize, ListedColormap
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gel_cavity_core as C
import gel_cavity_scene as S
import gel_cavity_elastic as EL
from gel_cavity_core import M, log, MMHG, PH_PEAK

NU = 0.499; E0 = 3.0e3; K = 240        # E0: modulus used for the fields (re-anchored mode: the fitted E of the reference solution)
DEPTH_BELOW_TOP = 1.5                      # organoids sit 1.5 mm below the gel top (user): z = ZTOP - 1.5 (+-0.5), above the rib lattice
MODES = ("inplane", "norm3", "tilt20x", "tilt20y", "tilt40x", "tilt40y")
CM_D = S.trunc("Oranges"); FLU_RGB = np.array([0.86, 0.84, 0.80])
OUT = "."; ST = {}; LEVEL = "h0.4"

def finest_level(out):
    """finest finished elastic level in `out` (smallest finest-cell size)."""
    import glob, re
    best = None
    for f in glob.glob(os.path.join(out, "gel_elastic_[hg]*_nu%04d.npz" % round(NU * 1000))):
        m = re.search(r"gel_elastic_([hg])(\d+)_nu", f)
        if m: h = int(m.group(2)) / (100.0 if m.group(1) == "h" else 1000.0); best = min(best, (h, m.group(1))) if best else (h, m.group(1))
    return "%s%g" % (best[1], best[0]) if best else "h0.4"

def setup():
    if ST: return
    global E0
    if C.ANCHOR == "reanchor": E0 = float(C.M.RE["meta"]["E"])
    el, UB = EL.basis(LEVEL, NU, OUT); ST.update(el=el, UB=UB); log("elastic level", LEVEL, el.GEL.shape, "%d elements" % el.nel)
    LA, LB = M.seg_bounds["LA"], M.seg_bounds["LB"]; yk = -M.YT + EL.KNOTS * 2 * M.YT
    ST["ks"] = {"art": M.YTIP_A - yk, "ven": LA + LB + (yk - M.YC)}
    ST["ph"] = np.arange(K) / K
    kp = {l: np.stack([C.lumen_state(p, s=ST["ks"][l])["p"] for p in ST["ph"]]) for l in ("art", "ven")}      # mmHg [K, 6]
    ST["dp"] = {l: (kp[l] - kp[l][0]) * MMHG for l in kp}                                                       # Pa, rel. to diastole
    ST["A0"] = np.pi * (C.RL * 1e-3) ** 2; ST["dy"] = el.dy * 1e-3
    ST["dAb"] = {src: {lum: np.stack([el.lumen_dA(u.astype(float))[lum] for u in UB[src]]) for lum in ("art", "ven")} for src in UB}

def field(ph, E=None):
    """displacement field [m], nodes filled outward from the gel so interpolation near the lumen wall is not diluted."""
    E = E0 if E is None else E; el = ST["el"]; i = int(round((ph % 1) * K)) % K
    U = EL.combine(ST["UB"], ST["dp"]["art"][i], ST["dp"]["ven"][i]).astype(np.float32) * (EL.E_REF / E)
    if "fill" not in ST: ST["fill"] = ndi.distance_transform_edt(~el.gel_n, return_distances=False, return_indices=True)
    return U[tuple(ST["fill"])]

def at(U, P): return ST["el"].at(U, P)

def section_grid(axis, val, ur, vr, step=0.05):
    """fine regular grid on an axis-aligned plane: (u-grid, v-grid, gel mask from the exact STL section raster)."""
    u0, v0, res, cls = C.cap_texture(axis, val)
    gu = np.arange(ur[0], ur[1], step) + step / 2; gv = np.arange(vr[0], vr[1], step) + step / 2
    U_, V_ = np.meshgrid(gu, gv, indexing="ij")
    iu = np.clip(np.round((U_ - u0) / res).astype(int), 0, cls.shape[0] - 1); iv = np.clip(np.round((V_ - v0) / res).astype(int), 0, cls.shape[1] - 1)
    return U_.T, V_.T, (cls[iu, iv] == 2).T

def dilation_pp(E=None):
    """lumen diameter change p-p along each lumen (fraction), y grid; and stored volume per pulse (m3)."""
    E = E0 if E is None else E; el = ST["el"]; out = {}; V = np.zeros(K)
    for lum in ("art", "ven"):
        dA = (ST["dp"]["art"] @ ST["dAb"]["art"][lum] + ST["dp"]["ven"] @ ST["dAb"]["ven"][lum]) * (EL.E_REF / E)      # [K, ny] m^2 (area gain)
        out[lum] = (dA.max(0) - dA.min(0)) / (2 * ST["A0"]); V += dA @ ST["dy"]
    return out, float(V.max() - V.min()), V

def proj_matrix(mode):
    """image-plane projection: 'inplane' top-down (x,y), 'norm3' full 3D magnitude, 'tilt<deg><x|y>' hand-held oblique view."""
    if mode == "norm3": return np.eye(3)
    if mode == "inplane": return np.diag([1.0, 1.0, 0.0])
    m = re.match(r"tilt(\d+)([xy])", mode); a = np.radians(float(m.group(1))); d = np.array([np.sin(a), 0, np.cos(a)]) if m.group(2) == "x" else np.array([0, np.sin(a), np.cos(a)])
    return np.eye(3) - np.outer(d, d)

def z_org(): return M.ZTOP - DEPTH_BELOW_TOP

def organoid_motion(E=None, z=None, dx=0.0, modes=MODES):
    """peak speed |d(Pu)/dt| (mm/s) and p-p displacement (um) at the 4 organoid sites (x = midway between the lumens + dx), seen in each projection mode."""
    E = E0 if E is None else E; z = z_org() if z is None else z
    yo = -M.YT + np.array(C.S_ORG) * 2 * M.YT; P = np.stack([np.full(4, M.XC + dx), yo, np.full(4, z)], 1)
    ub = {l: np.stack([at(u.astype(float), P) for u in ST["UB"][l]]) for l in ST["UB"]}
    ut = (np.einsum("kj,jnc->knc", ST["dp"]["art"], ub["art"]) + np.einsum("kj,jnc->knc", ST["dp"]["ven"], ub["ven"])) * (EL.E_REF / E); res = {}
    for md in modes:
        u = ut @ proj_matrix(md).T; v = np.gradient(u, 1 / K / C.F0_PULSE, axis=0)
        res[md] = dict(vpk=np.linalg.norm(v, axis=2).max(0) * 1e3, upp=np.linalg.norm(u.max(0) - u.min(0), axis=1) * 1e6)
    return res

def numbers():
    setup(); el = ST["el"]
    ip = int(np.argmax([C.waveform(p) for p in ST["ph"]]))
    print("knot p-p (mmHg) art", np.round(np.ptp(ST["dp"]["art"], 0) / MMHG, 2), "ven", np.round(np.ptp(ST["dp"]["ven"], 0) / MMHG, 2))
    for E in (1e3, 3e3, 10e3, E0):
        d, V, _ = dilation_pp(E); span = np.abs(el.yg) < M.YT - 0.5
        U = field(ST["ph"][ip], E); mag = np.linalg.norm(U, axis=-1); uz, m = el.top_heave(U); ev = el.strain_vm(U)
        om = organoid_motion(E, modes=("inplane", "norm3"))
        print("E=%g: dilation p-p %% art mean/max %.2f/%.2f  ven %.2f/%.2f | stored %.2f uL | max|u| %.1f um, heave max %.1f um (%.2f uL) | strain vm p99 %.4f max %.4f"
              % (E, 100 * d["art"][span].mean(), 100 * d["art"][span].max(), 100 * d["ven"][span].mean(), 100 * d["ven"][span].max(), V * 1e9, mag[el.gel_n].max() * 1e6, uz[m].max() * 1e6, sum(uz[i_, j_] * el.dx[i_] * el.dy[j_] for i_, j_ in zip(*np.where(m))) * 1e-6 * 1e9, np.percentile(ev[el.GEL], 99), ev.max()))
        for z, r in om.items(): print("   organoid z=%.1f (%s) vpeak mm/s %s  u_pp um %s" % (z_org(), z, np.round(r["vpk"], 3), np.round(r["upp"], 1)))


# ───────────────────────── rendering helpers ─────────────────────────
UREF = 500.0                                     # um: colour limit (E = @E@ kPa); darker = saturated
N_U = Normalize(0, UREF); HMAX = 150.0; SMAX = 0.3          # re-anchored mode: set from the computed maxima at the reference E in set_scales()
def disp_rgb(U):
    return (lambda P: CM_D(N_U(np.linalg.norm(at(U, P), axis=-1) * 1e6))[:, :3]), (lambda P: np.broadcast_to(FLU_RGB, P.shape))

def render_d(key, U, **kw):
    v = S.get_vis(key, **kw); g, f = disp_rgb(U); return C.shade(v, g, f, mfp=5.0), v

def disp_arrows(ax, vis, axis, val, U, spacing, lmax, color="k", min_um=3.0):
    """in-plane displacement vectors; length (mm of model space, i.e. on-image) = lmax * |u|/UREF (linear, capped at lmax)."""
    u0, v0, res, cls = C.cap_texture(axis, val); o = [k for k in range(3) if k != axis]
    gu = np.arange(C.BB_LO[o[0]], C.BB_HI[o[0]], spacing) + spacing * 0.37; gv = np.arange(C.BB_LO[o[1]], C.BB_HI[o[1]], spacing) + spacing * 0.41
    Uu, Vv = np.meshgrid(gu, gv, indexing="ij"); P = np.zeros(Uu.shape + (3,)); P[..., axis] = val; P[..., o[0]] = Uu; P[..., o[1]] = Vv; P = P.reshape(-1, 3)
    iu = np.clip(np.round((P[:, o[0]] - u0) / res).astype(int), 0, cls.shape[0] - 1); iv = np.clip(np.round((P[:, o[1]] - v0) / res).astype(int), 0, cls.shape[1] - 1)
    P = P[S.ndi_erode(cls == 2, int(0.4 / res))[iu, iv]]
    u = at(U, P) * 1e6; ui = u[:, o]; m = np.linalg.norm(ui, axis=1); ok = m > min_um; P = P[ok]; ui = ui[ok]; m = m[ok]
    d3 = np.zeros((len(P), 3)); d3[:, o] = ui / m[:, None]; L = (lmax * np.clip(m / UREF, 0.04, 1.0))[:, None]
    p0 = C.project(vis, P); p1 = C.project(vis, P + d3 * L); xl, yl = ax.get_xlim(), ax.get_ylim()
    ax.quiver(p0[:, 0], p0[:, 1], p1[:, 0] - p0[:, 0], p1[:, 1] - p0[:, 1], angles="xy", scale_units="xy", scale=1, color=color, width=0.0024, headwidth=4, headlength=4.4, headaxislength=3.8, alpha=0.9, zorder=5)
    ax.set_xlim(xl); ax.set_ylim(yl)

def cbar_d(fig, cax, **kw):
    cb = fig.colorbar(cm.ScalarMappable(cmap=CM_D, norm=N_U), cax=cax, extend="max", **kw); cb.set_label("displacement magnitude relative to diastole (µm), E = @E@ kPa", fontsize=9.5); return cb

def flat_note(ax, text):
    ax.text(0.99, 0.01, text, transform=ax.transAxes, ha="right", va="bottom", fontsize=7.5, color="0.35")

# ───────────────────────── main figure ─────────────────────────
def fig_deformation():
    setup(); el = ST["el"]; V = S.views(); ph = PH_PEAK; U = field(ph); FX = 4.0
    fig = plt.figure(figsize=(21, 15.4), facecolor="white")
    gs = fig.add_gridspec(1, 3, left=0.01, right=0.93, top=0.915, bottom=0.64, wspace=0.07)
    g2 = fig.add_gridspec(2, 3, left=0.04, right=0.97, top=0.585, bottom=0.05, wspace=0.30, hspace=0.28)
    cuts = [("A  z = %.1f mm lumen-axis cut: displacement magnitude + in-plane vectors" % M.ZL, "dA", V["zcut_obl"], 2, M.ZL, 2.6),
            ("B  y = 3 mm cross-section", "dB", V["ycut"], 1, 3.0, 1.7),
            ("C  x = %.1f mm lengthwise along the arterial lumen" % M.LUM["art"]["x"], "dC", V["xcut"], 0, M.LUM["art"]["x"], 2.4)]
    for c, (t, key, kw, ax_, val, sp) in enumerate(cuts):
        img, v = render_d(key, U, W=1000, Hh=720, ss=3, **kw); ax = fig.add_subplot(gs[0, c]); S.panel(ax, img, t)
        disp_arrows(ax, v, ax_, val, U, sp, 1.6 if ax_ != 1 else 1.1)
        if c == 0: flat_note(ax, "beige = perfusate (no gel displacement)")
        log("deformation panel", key)
    cbar_d(fig, fig.add_axes([0.945, 0.70, 0.011, 0.2]))
    fig.text(0.935, 0.665, "arrows: in-plane\ndirection; length\n∝ |u| (capped,\n%.0f µm = 1.6 mm\nA, C; 1.1 mm B)" % UREF, fontsize=8, va="top")
    # D: deformed shape of the y = 3 section (smooth: displacement interpolated trilinearly onto a 0.05 mm plane grid)
    ax = fig.add_subplot(g2[0, 0]); gx, gz, gm = section_grid(1, 3.0, (-8.5, 8.5), (2.3, M.ZTOP + 0.0))
    PP = np.stack([gx, np.full_like(gx, 3.0), gz], -1); Up = at(U, PP) * 1e3                       # mm
    Xw = gx + FX * Up[..., 0]; Zw = gz + FX * Up[..., 2]; mag = np.ma.masked_where(~gm, np.hypot(Up[..., 0], Up[..., 2]) * 1e3)
    ax.pcolormesh(Xw, Zw, mag, cmap=CM_D, norm=N_U, shading="nearest", rasterized=True)
    ax.contour(gx, gz, gm.astype(float), levels=[0.5], colors="k", linewidths=0.9, linestyles="--")
    ax.set_xlim(-8.5, 8.5); ax.set_ylim(2.3, M.ZTOP + 1.0); ax.set_aspect("equal"); ax.set_xlabel("x (mm)"); ax.set_ylabel("z (mm)")
    ax.set_title("D  Deformed shape of the y = 3 mm section, displacement ×%d (dashed = undeformed gel)" % FX, loc="left", fontsize=11)
    ax.text(0.02, 0.03, "Gel bonded to plastic at floor/walls; free top surface heaves; the lumen gaps open", transform=ax.transAxes, fontsize=8.5, color="0.3")
    # E: dilation along lumens
    ax = fig.add_subplot(g2[0, 1]); span = np.abs(el.yg) < M.YT - 0.4; cols = dict([(3e3, "#fdae6b"), (10e3, "#d94801"), (E0, "#7f2704")])
    for E, c in cols.items():
        d, Vst, _ = dilation_pp(E)
        ax.plot(el.yg[span], 100 * d["art"][span], color=c, lw=2, label="arterial, E = %.3g kPa%s" % (E / 1e3, " (reference)" if E == E0 else "")); ax.plot(el.yg[span], 100 * d["ven"][span], color=c, lw=1.6, ls="--", label="venous, E = %.3g kPa" % (E / 1e3))
    ax.axhline(1.3, color="k", lw=1); ax.text(el.yg[span][0], 1.6, "video: lumen dilation ~1.3 %", fontsize=8.5)
    ax.set_yscale("log"); ax.set_ylim(0.1, 150); ax.set_xlabel("position along the gel span y (mm)   [U-bend end −y, port end +y]"); ax.set_ylabel("lumen diameter change, peak-to-peak (%)")
    ax.legend(fontsize=7.8, ncol=2, loc="lower left"); ax.grid(alpha=0.3, which="both"); ax.set_title("E  Lumen dilation along each lumen (linear: ∝ 1/E)", loc="left", fontsize=11)
    # F: heave
    ax = fig.add_subplot(g2[0, 2]); uz, m = el.top_heave(U); Zm = np.ma.masked_where(~m, uz * 1e6)
    im = ax.pcolormesh(el.xn, el.yn, Zm.T, cmap=CM_D, norm=Normalize(0, HMAX), shading="gouraud", rasterized=True); ax.set_aspect("equal")
    ax.set_xlabel("x (mm)"); ax.set_ylabel("y (mm)"); ax.set_title("F  Free-surface heave (µm), E = @E@ kPa, top view", loc="left", fontsize=10.5)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02, extend="max"); cb.set_label("vertical displacement of the free surface (µm)", fontsize=8.5)
    # G: strain (element values -> nodal average -> trilinear onto the same fine plane grid)
    ax = fig.add_subplot(g2[1, 0]); ev = el.strain_vm(U); evn = el.node_scalar(ev)
    Em = np.ma.masked_where(~gm, el.at(evn, PP, scalar=True))
    im = ax.pcolormesh(gx, gz, Em, cmap=CM_D, norm=Normalize(0, SMAX), shading="nearest", rasterized=True); ax.set_aspect("equal")
    ax.set_xlim(-8.5, 8.5); ax.set_ylim(2.3, M.ZTOP + 1.0); ax.set_xlabel("x (mm)"); ax.set_ylabel("z (mm)")
    ax.set_title("G  Equivalent (von Mises) strain, y = 3 mm section, E = @E@ kPa", loc="left", fontsize=11)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02, extend="max"); cb.set_label("equivalent strain (–), saturates at %.3g" % SMAX, fontsize=8.5)
    ax.text(0.02, 0.03, "strain p99 %.2f, max %.2f at @E@ kPa: above ~0.1 the small-strain model is out of range" % (np.percentile(ev[el.GEL], 99), ev.max()), transform=ax.transAxes, fontsize=8.2, color="0.2")
    # H: comparison table
    ax = fig.add_subplot(g2[1, 1:]); ax.axis("off"); ax.set_title("H  Comparison with imaging and with the damping budget", loc="left", fontsize=11)
    rows = comparison(); ax.text(0.08, 0.97, rows, transform=ax.transAxes, va="top", fontsize=9.6, family="DejaVu Sans Mono", linespacing=1.45)
    fig.text(0.01, 0.99, "Gel deformation driven by the re-anchored lumen pressures — 3D linear elasticity, E = @E@ kPa, ν = %.3f (undrained, near-incompressible), at peak systole  [grid %s]" % (NU, LEVEL), fontsize=15.5, va="top", weight="bold")
    fig.text(0.01, 0.962, "COMPUTED displacement for the re-anchored lumen pressure p(s,t) (coupled model; SENSOR-ESTIMATED midpoint + output, VIDEO-constrained E; input sensor EXCLUDED).  FITTED / ASSUMED: E = @E@ kPa from the re-anchored reference solution (see subtitle of final_pressure.png), gel bonded to plastic, small strain, no drainage.\n"
             "The lumen pressures come from the coupled fit to video + midpoint + output sensors (input sensor excluded). Every field here scales exactly as 1/E (panel E and table H give 1, 3, 10 kPa and the reference); where the strain exceeds ~0.1 the small-strain model is out of range.", fontsize=9.4, va="top", color="0.25", linespacing=1.35)
    fix_text(fig); fig.savefig(f"{OUT}/final_deformation.png", dpi=100); plt.close(fig); log("wrote final_deformation.png")

def set_scales():
    """colour limits fixed across time, from the computed maxima at the reference E (the old 500 um / 150 um / 0.3 limits were for E = 3 kPa with the 10 mmHg input anchor)."""
    global UREF, HMAX, SMAX
    if C.ANCHOR != "reanchor": return
    setup(); el = ST["el"]; mu = hm = sm = 0
    for ph in (0.2, 0.35, 0.5, 0.65, 0.8):
        U = field(ph); uz, mk = el.top_heave(U); mu = max(mu, np.linalg.norm(U, axis=-1)[el.gel_n].max() * 1e6); hm = max(hm, uz[mk].max() * 1e6); sm = max(sm, el.strain_vm(U).max())
    UREF = float(np.ceil(mu / 10) * 10); HMAX = float(np.ceil(hm / 5) * 5); SMAX = float(np.ceil(sm * 100) / 100); N_U.vmax = UREF
    log("deformation colour limits: |u| 0..%.0f um (max %.1f), heave 0..%.0f um, strain 0..%.2f" % (UREF, mu, HMAX, SMAX))

def fix_text(fig):
    import matplotlib.text as mt
    lab = "%.1f" % (E0 / 1e3)
    for t in fig.findobj(mt.Text):
        if "@E@" in t.get_text(): t.set_text(t.get_text().replace("@E@", lab))

def e_video(mode="inplane", dx=0.0, dz=0.0):
    """E (Pa) at which the model port-organoid peak speed in projection `mode` equals the imaged 0.125 mm/s, for the CURRENT lumen pressures (linear: speed ~ 1/E)."""
    setup(); return E0 * organoid_motion(E0, z=z_org() + dz, dx=dx, modes=(mode,))[mode]["vpk"][0] / 0.125

def comparison():
    setup(); el = ST["el"]; span = np.abs(el.yg) < M.YT - 0.5; Es = (1e3, 3e3, 10e3, E0); data = {}
    for E in Es:
        d, V, _ = dilation_pp(E); om = organoid_motion(E, modes=("inplane", "norm3"))
        data[E] = (100 * d["art"][span].mean(), 100 * d["art"][span].max(), 100 * d["ven"][span].mean(), V * 1e9, om["inplane"]["vpk"][0], om["norm3"]["vpk"][0], om["inplane"]["upp"] / max(om["inplane"]["upp"][0], 1e-9))
    L = ["%-44s %7s %7s %7s %9s    %s" % ("peak-to-peak over the pulse (all COMPUTED)", "1 kPa", "3 kPa", "10 kPa", "%.1f kPa" % (E0 / 1e3), "target / video"),
         "%-44s %7s %7s %7s %9s" % ("E status", "sensit.", "assumed", "sensit.", "REFERENCE")]
    rows = [("arterial lumen dilation, mean (%)", 0, "%7.1f", "~1.3 % (video; focus unknown)"), ("arterial lumen dilation, max (%)", 1, "%7.1f", ""), ("venous lumen dilation, mean (%)", 2, "%7.1f", ""),
            ("volume stored per pulse (uL)", 3, "%7.1f", ""), ("port organoid speed, top-down in-plane (mm/s)", 4, "%7.3f", "0.10-0.15 mm/s (video)"), ("port organoid speed, full 3D (upper bound)", 5, "%7.3f", "")]
    for n, i, fm, tg in rows: L.append("%-44s %s   %s" % (n, "".join((fm % data[E][i]) + "  " for E in Es), tg))
    L += ["in-plane u_pp relative to the port organoid: " + ":".join("%.2f" % r for r in data[E0][6]) + "   (video: pooled 1:1.17:0.54:0.40; rep 2 1:1.48:0.45:0.24)", ""]
    mm = {m_: e_video(m_) / 1e3 for m_ in MODES}; lat = [e_video("inplane", dx=d_) / 1e3 for d_ in (-0.25, 0.25)]; dep = [e_video("inplane", dz=d_) / 1e3 for d_ in (-0.5, 0.5)]
    L += ["Video-implied modulus for these lumen pressures (E at which the port-organoid speed = 0.125 mm/s; z = %.1f +- 0.5 mm, 1.5 mm below the gel top):" % z_org(),
          "  top-down in-plane %.1f kPa (reference E = %.1f kPa); lateral -/+0.25 mm: %.1f / %.1f kPa; depth -/+0.5 mm: %.1f / %.1f kPa" % (mm["inplane"], E0 / 1e3, lat[0], lat[1], dep[0], dep[1]),
          "  full 3D magnitude %.0f kPa; tilted 20 deg about x / y: %.1f / %.1f kPa; 40 deg: %.1f / %.1f kPa  (camera geometry NOT known)" % (mm["norm3"], mm["tilt20x"], mm["tilt20y"], mm["tilt40x"], mm["tilt40y"]),
          "  Near the free surface the motion is mostly vertical heave; a top-down view registers only the in-plane part."]
    return "\n".join(L)

# ───────────────────────── time series ─────────────────────────
PHASES = S.PHASES
def fig_timeseries():
    setup(); V = S.views(); el = ST["el"]; PW, PH_ = 640, 330
    fig = plt.figure(figsize=(22, 10.8), facecolor="white")
    gs = fig.add_gridspec(3, 6, left=0.045, right=0.985, top=0.885, bottom=0.085, wspace=0.03, hspace=0.10, height_ratios=[0.75, 0.6, 1.0])
    axw = fig.add_axes([0.2, 0.745, 0.6, 0.115]); pp = np.linspace(0, 1, 240, endpoint=False); span = np.abs(el.yg) < M.YT - 0.5
    pin = [C.lumen_state(p, s=np.array([0.0]))["p"][0] for p in pp]
    axw.plot(pp, pin, color="#08519c", lw=2, label="inlet pressure (mmHg above outlet diastolic)")
    dA = (ST["dp"]["art"] @ ST["dAb"]["art"]["art"] + ST["dp"]["ven"] @ ST["dAb"]["ven"]["art"]); dil = 100 * dA[:, span].mean(1) / (2 * ST["A0"])
    ax2 = axw.twinx(); ax2.plot(pp, dil, color="#d94801", lw=2, ls="--", label="mean arterial lumen dilation, E = @E@ kPa (%; ∝ pressure)"); ax2.set_ylabel("dilation (%)", color="#d94801")
    for i, p in enumerate(PHASES): axw.axvline(p, color="0.3", ls=":", lw=1); axw.text(p + 0.006, max(pin) * 0.93, "%d" % (i + 1), fontsize=10, weight="bold")
    axw.set_xlim(0, 1); axw.set_xlabel("phase of pump cycle (period %.0f ms, %.2f Hz; phase 0 = pressure minimum)" % (1e3 / C.F0_PULSE, C.F0_PULSE)); axw.grid(alpha=0.25)
    h1, l1 = axw.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels(); axw.legend(h1 + h2, l1 + l2, fontsize=8.5, loc="upper right")
    for c, ph in enumerate(PHASES):
        U = field(ph)
        img, v = render_d("dT", U, W=PW, Hh=PH_, ss=3, **V["zcut_top"]); ax = fig.add_subplot(gs[1, c]); S.panel(ax, img, "")
        disp_arrows(ax, v, 2, M.ZL, U, 2.6, 1.7)
        ax.set_title("%d   phase %.2f (t = %.0f ms)   max |u| %.0f µm" % (c + 1, ph, 1e3 * ph / C.F0_PULSE, np.linalg.norm(U, axis=-1)[el.gel_n].max() * 1e6), fontsize=9.5, loc="left", pad=3)
        if c == 0: ax.set_ylabel("z = %.1f mm cut" % M.ZL, fontsize=11, weight="bold")
        img, v = render_d("dT2", U, W=480, Hh=PH_ + 60, ss=3, **V["ycut"]); ax = fig.add_subplot(gs[2, c]); S.panel(ax, img, ""); disp_arrows(ax, v, 1, 3.0, U, 1.7, 1.1)
        if c == 0: ax.set_ylabel("y = 3 mm section", fontsize=11, weight="bold")
        log("deformation ts", c)
    cbar_d(fig, fig.add_axes([0.30, 0.045, 0.4, 0.014]), orientation="horizontal")
    fig.text(0.01, 0.99, "One pump cycle — gel displacement at six phases (E = @E@ kPa, ν = %.3f; fixed colour scale, relative to the diastolic state)" % NU, fontsize=15.5, va="top", weight="bold")
    fig.text(0.01, 0.958, "PREDICTED from the re-anchored lumen pressure (coupled model, input sensor excluded) with E = @E@ kPa (reference solution).  Inlet top-right, U-bend left (top row of images); lower row looks along the lumens.  Arrows: in-plane displacement, length ∝ |u| (capped).  Displacements scale as 1/E.", fontsize=9.8, va="top", color="0.25")
    fix_text(fig); fig.savefig(f"{OUT}/final_deformation_timeseries.png", dpi=100); plt.close(fig); log("wrote final_deformation_timeseries.png")

def gif(nf=30):
    import imageio_ffmpeg, subprocess
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    setup(); V = S.views(); ff = imageio_ffmpeg.get_ffmpeg_exe(); frames = []; pp = np.linspace(0, 1, 300)
    for i in range(nf):
        ph = i / nf; U = field(ph)
        imL, vL = render_d("gL", U, W=560, Hh=400, ss=2, **V["zcut_obl"]); imR, vR = render_d("gR", U, W=400, Hh=400, ss=2, **V["ycut"])
        fig = plt.figure(figsize=(9.9, 4.9), dpi=100, facecolor="white")
        a1 = fig.add_axes([0.005, 0.085, 0.565, 0.815]); a1.imshow(imL, interpolation="lanczos"); a1.axis("off")
        a2 = fig.add_axes([0.575, 0.085, 0.405, 0.815]); a2.imshow(imR, interpolation="lanczos"); a2.axis("off")
        disp_arrows(a1, vL, 2, M.ZL, U, 2.8, 1.6); disp_arrows(a2, vR, 1, 3.0, U, 2.4, 1.1)
        fig.text(0.01, 0.975, "Gel displacement relative to diastole (µm), E = @E@ kPa, ν = 0.499", fontsize=12.5, weight="bold", va="top")
        cb = cbar_d(fig, fig.add_axes([0.05, 0.065, 0.50, 0.022]), orientation="horizontal"); cb.set_label(""); cb.ax.tick_params(labelsize=8)
        aw = fig.add_axes([0.66, 0.045, 0.31, 0.105]); aw.plot(pp, C.waveform(pp), color="0.3", lw=1.3); aw.plot([ph], [C.waveform(ph)], "o", color="#cb181d", ms=6)
        aw.set_xlim(0, 1); aw.set_ylim(-0.08, 1.12); aw.set_xticks([]); aw.set_yticks([]); aw.set_title("measured pump pulse, t = %3.0f ms of %.0f" % (1e3 * ph / C.F0_PULSE, 1e3 / C.F0_PULSE), fontsize=8, pad=2)
        fix_text(fig); cv = FigureCanvasAgg(fig); cv.draw(); frames.append(np.asarray(cv.buffer_rgba())[..., :3].copy()); plt.close(fig); log("gif frame", i)
    Hh, W = frames[0].shape[:2]; rawp = f"{OUT}/_g.raw"; np.stack(frames).tofile(rawp); pal = f"{OUT}/_pal.png"; gifp = f"{OUT}/final_deformation_cycle.gif"
    inp = ["-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "%dx%d" % (W, Hh), "-r", "10", "-i", rawp]
    subprocess.run([ff, "-y", "-hide_banner", "-loglevel", "error", *inp, "-vf", "palettegen=max_colors=256:stats_mode=full", pal], check=True)
    subprocess.run([ff, "-y", "-hide_banner", "-loglevel", "error", *inp, "-i", pal, "-lavfi", "paletteuse=dither=bayer:bayer_scale=5:diff_mode=rectangle", "-loop", "0", gifp], check=True)
    os.remove(rawp); os.remove(pal); log("wrote %s %.2f MB" % (gifp, os.path.getsize(gifp) / 1e6))

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="."); ap.add_argument("--level", default="auto"); ap.add_argument("what", nargs="*", default=["numbers"]); a = ap.parse_args(); OUT = a.out
    LEVEL = finest_level(OUT) if a.level == "auto" else a.level
    C.build(OUT)
    set_scales()
    for w in a.what: {"numbers": numbers, "deformation": fig_deformation, "timeseries": fig_timeseries, "gif": gif}[w]()
