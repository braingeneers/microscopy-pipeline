#!/usr/bin/env python3
"""Geometry, physics and renderer for the bioreactor gel-cavity figures.

Used by gel_cavity_scene.py. Everything is in the STL's own mm frame.

GEOMETRY (all measured from the STL triangles, nothing hand-placed)
  exact triangle/plane sections + even-odd fill -> solid voxels; the gel domain is the
  empty space inside the chamber wall below the fill level, connected to the open well,
  minus the rod-molded lumens; the perfusate domain is the bore along the flow path
  inlet port -> arterial tube -> gel lumen -> U-bend -> gel lumen -> venous tube -> outlet.

PHYSICS (what is anchored to what -- see `anchors()` for the printed table)
  * Pulse AMPLITUDE along the path A(s) [mmHg peak-to-peak]:
      - rigid plastic carries the amplitude unchanged; all attenuation happens in the two
        compliant gel-lumen spans (device is << a wavelength, so no phase lag is modelled)
      - the three taps pin the plastic segments: inlet 9.26, U-bend 1.90, outlet 1.33 (MEASURED; now replaced by the beat-averaged MPRLS data, see SENS)
      - the SHAPE of the trans-gel difference A_art - A_ven along the gel span is the
        imaging per-organoid profile (gold standard; pooled reps, made monotone), i.e.
        A_art(f) = A_mid + (A_in - A_mid) d(f),  A_ven(f) = A_mid - (A_mid - A_out) d(f)
        so  dP(f) = (A_in - A_out) d(f): imaging shape, sensor scale.
  * Lumen pressure p(s,t) = A(s) w(t) + Poiseuille drop to the outlet (computed from the
    measured bores and Q; tiny). Gauge: outlet diastolic pressure = 0 = gel free surface.
  * Flow Q(s,t): mean 0.06 mL/s (MEASURED pump setting), inlet peak = 5 x mean (MEASURED
    factor), pulsatile part damped along the path in proportion to A(s)/A_in (ASSUMED
    Windkessel closure). Velocity/Reynolds use the local STL bore; the gel lumen dilates
    by BETA*A(s)/A_in*w(t) (BETA = 5 % is an ESTIMATE).
  * Gel pressure: Laplace solve, lumen walls Dirichlet = lumen pressure, free top surface
    p = 0, plastic no-flux. Linear, so three basis solves give the field at any phase.
    (For the pulsatile part this is the undrained/incompressible-elastic pressure, which is
    also harmonic; pore-pressure diffusion only reaches ~10 um per cycle.)
  * Seepage: Darcy q = -(k/mu) grad p with k = 1e-16 m^2 (literature), mu = 1e-3 Pa s.
"""
from __future__ import annotations
import os, struct, sys, time
import numpy as np
import scipy.sparse as sp, scipy.sparse.linalg as spla
from scipy import ndimage as ndi
from scipy.interpolate import PchipInterpolator
from skimage import measure

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gel_pressure_sim import (TAP_IN, TAP_MID, TAP_OUT, GRAD_MEAN_MMHG, GRAD_P2P_MMHG,
                              F0_PULSE, IMG_POOL, IMG_REP2, MMHG)
# ---- MEASURED sensor data (MPRLS, beat-averaged over ~440 cycles; replaces the figure-derived 9.26/1.90/1.33 and 1.68 Hz) ----
SENSOR_CSV = os.environ.get("SENSOR_CSV", "/tmp/claude-0/-home-user-microscopy-pipeline/5a2c4c1a-7895-52df-afe5-098ca27a261b/scratchpad/mprls/mprls_pressure/results/br_figure/br_pulse_gradient_data.csv")
_sd = np.genfromtxt(SENSOR_CSV, delimiter=",", names=True)
SENS = {k: _sd[k] for k in _sd.dtype.names}
F0_PULSE = 1.0 / (float(SENS["time_ms"][-1] + (SENS["time_ms"][1] - SENS["time_ms"][0])) * 1e-3)      # 1.758 Hz (period 569 ms)
TAP_IN, TAP_MID, TAP_OUT = [float(np.ptp(SENS[k + "_mean"])) for k in ("input", "midpoint", "output")]   # p-p of the beat average
TAP_MEAN = {k: float(SENS[k + "_mean"].mean()) for k in ("input", "midpoint", "output")}
GRAD_MEAN_MMHG = float(SENS["gradient_mean"].mean()); GRAD_P2P_MMHG = float(np.ptp(SENS["gradient_mean"]))

STL = os.environ.get("BIOREACTOR_STL",
                     "/root/.claude/uploads/5a2c4c1a-7895-52df-afe5-098ca27a261b/0ca7f0ef-V_2.1_Two_Channel_U_Bend_2.stl")
# ---- inputs -------------------------------------------------------------------------
FILL = 0.70                      # GelMA fill fraction of chamber depth (user)
D_GEL_LUMEN = 1.8                # rod-molded lumen in the gel, mm (user)
Q_MEAN = 0.06e-6                 # m^3/s mean pump flow (user)
PEAK_FACTOR = 5.0                # inlet peak / mean flow (user)
RHO, MU = 1000.0, 1.0e-3         # perfusate
K_GEL = 1.0e-16                  # m^2, 5 % GelMA Darcy permeability (Miri 2018; Rahman 2024)
E_GEL = 3.0e3                    # Pa, 5 % GelMA Young's modulus (Nichol 2010; Vigata 2020; Yue 2015)
BETA = 0.05                      # peak fractional dilation of the gel lumen at the inlet end (ESTIMATE)
S_ORG = (0.85, 0.62, 0.38, 0.15) # organoid positions, fraction of gel span from the U-bend end (o1 = port)
V_TISSUE_IMG = (0.10, 0.15)      # mm/s, imaged peak gel (solid) velocity
H = float(os.environ.get("GEL_H", 0.25))   # gel/solid voxel (mm) of the Laplace/pressure model; env GEL_H or gelscale --grid to refine
HF = 0.125                       # perfusate voxel (mm)
RL = D_GEL_LUMEN / 2
# ---- pressure-anchoring mode -----------------------------------------------------------------------------------------
#   "reanchor" (default): the lumen pressure p(s,t) is the coupled 1D-Womersley/gel-compliance solution that is fitted to the VIDEO motion
#                         (primary) + the MIDPOINT and OUTPUT sensors; the INPUT sensor is NOT used.  Read from reanchor_solution.npz
#                         (written by gel_cavity_reanchor.py export; path: env GEL_REANCHOR_FILE, else <out dir>/reanchor_solution.npz).
#                         Static levels: sensor means (midpoint, output) on the venous side, midpoint mean + computed viscous drop on the
#                         arterial side (computed, not measured).  Gel top boundary = media head P_TOP (same gauge as the sensors).
#                         The pulse waveform shape used wherever a shape is needed is the measured MIDPOINT beat (env GEL_WAVE).
#   "sensors3"          : the earlier model pinned to all three taps (input 10.4 / midpoint / output p-p) with the video-shaped gradient decay,
#                         top boundary p = 0, input waveform.     GEL_ANCHOR=sensors3 python ...
ANCHOR = os.environ.get("GEL_ANCHOR", "reanchor")
WAVE = os.environ.get("GEL_WAVE", "midpoint" if ANCHOR == "reanchor" else "input")
P_TOP = float(os.environ.get("GEL_PTOP", 0.26)) if ANCHOR == "reanchor" else 0.0      # mmHg gauge: a few mm of media above the gel (0.15-0.37)
CACHE_DIR = None
KNOTS_ = np.array([0.0, 0.15, 0.38, 0.62, 0.85, 1.0])      # lumen-pressure knots along the gel span (same as gel_cavity_elastic.KNOTS)
T0 = time.time()
def log(*a): print("[%6.1fs]" % (time.time() - T0), *a, flush=True)

# ───────────────────────── waveform ─────────────────────────
_WNH = 8                                          # harmonics kept (4 f0 low-pass in the data analysis; 8 f0 here)
def _smooth_unit(x):
    c = np.fft.rfft(x); c[_WNH + 1:] = 0; y = np.fft.irfft(c, len(x)); return (y - y.min()) / (y.max() - y.min())
_WIN = _smooth_unit(SENS[WAVE + "_mean"]); _WX = np.arange(len(_WIN)) / len(_WIN)
def waveform(ph):
    """MEASURED pressure pulse of the sensor named by WAVE (midpoint by default; input in the old mode), beat-averaged, harmonic-smoothed, normalised 0..1."""
    ph = np.asarray(ph, float) % 1.0
    return np.interp(ph, np.r_[_WX, 1.0], np.r_[_WIN, _WIN[0]])
_pp = np.linspace(0, 1, 2000, endpoint=False)
W_MEAN = float(waveform(_pp).mean())
PH_PEAK = float(_pp[np.argmax(waveform(_pp))])

# ───────────────────────── STL ─────────────────────────
with open(STL, "rb") as _f:
    _f.read(80); _cnt = struct.unpack("<I", _f.read(4))[0]; _raw = _f.read(_cnt * 50)
T = np.frombuffer(_raw, np.uint8).reshape(_cnt, 50)[:, 12:48].copy().view("<f4").reshape(_cnt, 3, 3).astype(np.float64)
BB_LO, BB_HI = T.reshape(-1, 3).min(0), T.reshape(-1, 3).max(0)

def section(axis, val):
    """Exact triangle/plane intersection segments, returned in the two other coords."""
    d = T[:, :, axis] - val
    s = d > 0; m = s.any(1) & ~s.all(1); t = T[m]; d = d[m]; s = s[m]
    pts = np.full((len(t), 3, 3), np.nan)
    for e, (a, b) in enumerate(((0, 1), (1, 2), (2, 0))):
        cr = s[:, a] != s[:, b]
        tt = d[cr, a] / (d[cr, a] - d[cr, b])
        pts[cr, e] = t[cr, a] + tt[:, None] * (t[cr, b] - t[cr, a])
    order = np.argsort(np.isnan(pts[:, :, 0]), axis=1, kind="stable")[:, :2]
    seg = np.take_along_axis(pts, order[:, :, None], axis=1)
    o = [k for k in range(3) if k != axis]
    return seg[:, :, o]

def slice_mask(axis, val, u, v):
    """Even-odd scanline fill of the section -> solid mask[len(u), len(v)], #open rows."""
    s = section(axis, val); a, b = s[:, 0], s[:, 1]
    lo = np.minimum(a[:, 1], b[:, 1]); hi = np.maximum(a[:, 1], b[:, 1])
    m = np.zeros((len(u), len(v)), bool); odd = 0
    for j, vv in enumerate(v):
        k = (lo <= vv) & (hi > vv)
        if not k.any(): continue
        aa, bb = a[k], b[k]
        xc = np.sort(aa[:, 0] + (vv - aa[:, 1]) / (bb[:, 1] - aa[:, 1]) * (bb[:, 0] - aa[:, 0]))
        if len(xc) % 2: odd += 1; continue
        m[:, j] = np.searchsorted(xc, u) % 2 == 1
    return m, odd

# ───────────────────────── model container ─────────────────────────
class Model: pass
M = Model(); M._lap = None

def _measure():
    xs = np.arange(-19, 19, 0.02) + 0.0013; zp = np.arange(-3.6, 17.3, 0.05) + 0.0031; ysec = 3.0
    my, _ = slice_mask(1, ysec, xs, zp)
    M.RIM = float(zp[np.where(my.any(0))[0].max()] + 0.025)
    open_top = np.cumprod(~my[:, ::-1], axis=1)[:, ::-1].astype(bool)
    M.FLOOR = float(zp[np.where(open_top[np.abs(xs) < 16.5].any(0))[0].min()] - 0.025)
    row = my[:, np.argmin(abs(zp - 12.0))]
    M.RIN = float(np.hypot(xs[(xs > 0) & row].min(), ysec)); M.ROUT = float(np.hypot(xs[row].max(), ysec))
    M.ZTOP = round(M.FLOOR + FILL * (M.RIM - M.FLOOR), 2)
    sg = section(1, 21.0).reshape(-1, 2); M.LUM = {}
    for name, sel in (("art", sg[:, 0] < 0), ("ven", sg[:, 0] > 0)):
        p = sg[sel]; c = (p.min(0) + p.max(0)) / 2; r = np.hypot(*(p - c).T)
        M.LUM[name] = dict(x=float(c[0]), z=float(c[1]), rbore=float(r.min()), rout=float(r.max()))
    L = M.LUM["art"]
    ys = np.arange(-19, 19, 0.02) + 0.0013
    mx, _ = slice_mask(0, L["x"], ys, np.array([L["z"] + L["rbore"] + 0.25]))
    free = ys[~mx[:, 0] & (np.abs(ys) < 16)]
    M.YT = float(min(-free.min(), free.max()))
    M.ZL = float((M.LUM["art"]["z"] + M.LUM["ven"]["z"]) / 2)

def _in_lumen(x, y, z):
    """Perfusate region inside the chamber: 1.8 mm molded lumen between the stubs, plastic bore inside the stubs."""
    out = np.zeros(np.shape(x), bool)
    for name in ("art", "ven"):
        L = M.LUM[name]; d = np.hypot(x - L["x"], z - L["z"])
        out |= np.where(np.abs(y) < M.YT, d < RL, d < L["rbore"] + 0.08) & (np.hypot(x, y) < M.ROUT)
    return out

def _voxelise():
    M.xg = np.arange(-19 + H / 2, 19, H) + 0.0113
    M.yg = np.arange(-19.5 + H / 2, 19.5, H) + 0.0071
    zg = (M.ZTOP - H / 2 - H * np.arange(200))[::-1]; zg = zg[zg > -3.7]
    M.zg = np.r_[zg, zg[-1] + H * np.arange(1, 1 + int((17.3 - M.ZTOP) / H))]
    SOL = np.zeros((len(M.xg), len(M.yg), len(M.zg)), bool); odd = 0
    for k, zz in enumerate(M.zg):
        SOL[:, :, k], o = slice_mask(2, zz, M.xg, M.yg); odd += o
    SOL2 = np.zeros_like(SOL)
    for j, yy in enumerate(M.yg):
        SOL2[:, j, :], o = slice_mask(1, yy, M.xg, M.zg); odd += o
    log("voxelised %s; open scanlines=%d; z-sliced vs y-sliced disagreement=%d voxels" % (SOL.shape, odd, (SOL != SOL2).sum()))
    M.SOL = SOL
    X, Y, Z = np.meshgrid(M.xg, M.yg, M.zg, indexing="ij")
    LM = _in_lumen(X, Y, Z)
    cand = ~SOL & (np.hypot(X, Y) < M.RIN + 0.3) & (Z < M.ZTOP) & ~LM
    lab, _ = ndi.label(cand)
    M.GEL = lab == np.argmax(np.bincount(lab.ravel())[1:]) + 1
    M.DIR = LM & ~SOL

def _fluid():
    """Perfusate voxels along the whole path + measured bore D(y) on each side."""
    A_, V_ = M.LUM["art"], M.LUM["ven"]
    xf = np.arange(-8 + HF / 2, 8, HF) + 0.0013; yf = np.arange(-39.5 + HF / 2, 34.2, HF) + 0.0017
    zf = np.arange(2.0 + HF / 2, 9.0, HF) + 0.0011
    S = np.zeros((len(xf), len(yf), len(zf)), bool)
    for k, zz in enumerate(zf): S[:, :, k], _ = slice_mask(2, zz, xf, yf)
    void = ~S; F = np.zeros_like(S)
    X2, Z2 = np.meshgrid(xf, zf, indexing="ij")
    Dy = {"art": np.full(len(yf), np.nan), "ven": np.full(len(yf), np.nan)}
    jub = np.searchsorted(yf, -27.9)
    for name, L in (("art", A_), ("ven", V_)):
        r = np.hypot(X2 - L["x"], Z2 - L["z"]); ia, ka = np.argmin(abs(xf - L["x"])), np.argmin(abs(zf - L["z"]))
        for j in range(jub, len(yf)):
            if abs(yf[j]) < M.YT:
                F[:, j, :] |= r < RL; Dy[name][j] = D_GEL_LUMEN; continue
            l2, _ = ndi.label(void[:, j, :] & (r < 2.7)); c = l2[ia, ka]
            if c == 0: continue
            comp = l2 == c
            if comp[r > 2.55].any(): continue                 # open to the outside (beyond the port tip)
            F[:, j, :] |= comp; Dy[name][j] = np.sqrt(4 * comp.sum() * HF * HF / np.pi)
    # U-bend tube: closed pocket of void below the sleeve joint
    lab, _ = ndi.label(void[:, :jub, :]); seed = lab[np.argmin(abs(xf - A_["x"])), np.searchsorted(yf, -30.0), np.argmin(abs(zf - A_["z"]))]
    ub = lab == seed; F[:, :jub, :] |= ub
    M.xf, M.yf, M.zf, M.FLU = xf, yf, zf, F
    # path geometry
    M.XC = (A_["x"] + V_["x"]) / 2; M.RB = (V_["x"] - A_["x"]) / 2
    j30 = np.searchsorted(yf, -30.0); M.D_UB = float(np.sqrt(4 * ub[:, j30, :].sum() / 2 * HF * HF / np.pi))
    ymin = yf[np.where(ub.any((0, 2)))[0].min()] - HF / 2
    M.YC = float(ymin + M.RB + M.D_UB / 2)
    for name in ("art", "ven"):
        d = Dy[name]; ok = ~np.isnan(d); d[:jub] = M.D_UB
        # median-smooth the measured bore (voxel area quantisation)
        d[ok] = ndi.median_filter(d[ok], 9, mode="nearest"); Dy[name] = d
    M.YTIP_A = float(yf[np.where(~np.isnan(Dy["art"]))[0].max()]); M.YTIP_V = float(yf[np.where(~np.isnan(Dy["ven"]))[0].max()])
    M.Dy = Dy

def path_s(P):
    """Path coordinate s [mm] from the inlet port tip, for points P (...,3) inside the bore."""
    A_, V_ = M.LUM["art"], M.LUM["ven"]
    x, y = P[..., 0], P[..., 1]
    LA = M.YTIP_A - M.YC
    th = np.arctan2(M.YC - y, M.XC - x)                       # 0 on the arterial side, pi on the venous side
    s_bend = LA + M.RB * np.clip(th, 0, np.pi)
    s_str = np.where(x < M.XC, M.YTIP_A - y, LA + np.pi * M.RB + (y - M.YC))
    return np.where(y >= M.YC, s_str, s_bend)

def _path_tables():
    A_, V_ = M.LUM["art"], M.LUM["ven"]
    LA = M.YTIP_A - M.YC; LB = np.pi * M.RB; LV = M.YTIP_V - M.YC
    M.S_TOT = LA + LB + LV
    s = np.arange(0, M.S_TOT + 0.05, 0.05); M.s = s
    y = np.where(s < LA, M.YTIP_A - s, np.where(s < LA + LB, M.YC, M.YC + (s - LA - LB)))
    side_art = s < LA + LB / 2
    D = np.where(s < LA, np.interp(y, M.yf, np.nan_to_num(M.Dy["art"], nan=2 * A_["rbore"])),
                 np.where(s < LA + LB, M.D_UB, np.interp(y, M.yf, np.nan_to_num(M.Dy["ven"], nan=2 * V_["rbore"]))))
    in_bend = (s >= LA) & (s < LA + LB)
    ingel = (~in_bend) & (np.abs(y) < M.YT)
    D = np.where(ingel, D_GEL_LUMEN, D)
    M.s_y, M.s_D, M.s_gel, M.s_art = y, D, ingel, side_art
    # --- imaging shape d(f): pooled per-organoid amplitudes, pooled-adjacent-violators -> monotone,
    #     normalised to the port organoid; flat over the un-imaged 15 % at the port end, and
    #     closing linearly to 0 over the un-imaged 15 % at the U-bend end (the rigid U-bend
    #     forces A_art = A_ven there).
    M.d_fun = shape_fun(IMG_POOL); M.d_fun_rep2 = shape_fun(IMG_REP2)
    f = (y + M.YT) / (2 * M.YT)
    d = M.d_fun(np.clip(f, 0, 1))
    Aart = TAP_MID + (TAP_IN - TAP_MID) * d; Aven = TAP_MID - (TAP_MID - TAP_OUT) * d
    up = y > 0
    A = np.where(in_bend, TAP_MID, np.where(side_art, np.where(ingel, Aart, np.where(up, TAP_IN, TAP_MID)),
                                            np.where(ingel, Aven, np.where(up, TAP_OUT, TAP_MID))))
    M.s_A = A
    # static levels from the MEASURED tap means: mean_k = A_k * W_MEAN + B_k  ->  B_k (offset not explained by the pulse), gauge = outlet diastolic
    Bk = {k: TAP_MEAN[k] - a_ * W_MEAN for k, a_ in (("input", TAP_IN), ("midpoint", TAP_MID), ("output", TAP_OUT))}
    Bin, Bmid, Bout = Bk["input"] - Bk["output"], Bk["midpoint"] - Bk["output"], 0.0
    Bart = Bmid + (Bin - Bmid) * d; Bven = Bmid - (Bmid - Bout) * d
    M.s_B = np.where(in_bend, Bmid, np.where(side_art, np.where(ingel, Bart, np.where(up, Bin, Bmid)), np.where(ingel, Bven, np.where(up, Bout, Bmid))))
    M.Bk = Bk
    r = A / TAP_IN                                              # pulsatility retained (ASSUMED same for flow)
    M.s_r = r
    ds = 0.05e-3
    # Poiseuille drop to the outlet, per unit of (a) mean flow and (b) pulsatile flow coefficient
    R = 128 * MU / (np.pi * (D * 1e-3) ** 4)                   # Pa s / m^4 per m
    g_amp = Q_MEAN * (PEAK_FACTOR - 1) / (1 - W_MEAN)          # Q(s,t) = Q_MEAN + g_amp r(s) (w - wbar)
    M.g_amp = g_amp
    M.s_v0 = (np.cumsum((R * Q_MEAN * ds)[::-1])[::-1]) / MMHG
    M.s_v1 = (np.cumsum((R * g_amp * r * ds)[::-1])[::-1]) / MMHG
    M.seg_bounds = dict(LA=LA, LB=LB, LV=LV)

def shape_fun(amps):
    a = np.array(amps, float)[::-1]                             # U-bend -> port order (f increasing)
    f = np.array(S_ORG, float)[::-1]
    # pooled adjacent violators (non-decreasing toward the port)
    v = list(a); w = [1.0] * len(v); i = 0
    blocks = [[v[k], 1.0, 1] for k in range(len(v))]
    out = []
    for b in blocks:
        out.append(b)
        while len(out) > 1 and out[-2][0] > out[-1][0]:
            b2 = out.pop(); b1 = out.pop()
            out.append([(b1[0] * b1[1] + b2[0] * b2[1]) / (b1[1] + b2[1]), b1[1] + b2[1], b1[2] + b2[2]])
    iso = np.concatenate([[b[0]] * b[2] for b in out]); iso = iso / iso[-1]
    return PchipInterpolator(np.r_[0.0, f, 1.0], np.r_[0.0, iso, iso[-1]])

# ───────────────────────── path quantities at phase ─────────────────────────
def lumen_state(ph, s=None, elastic=True):
    """dict of path quantities at phase ph (scalar) on s-grid: p [mmHg], Q [m3/s], D [mm], U [m/s], Re."""
    if ANCHOR == "reanchor": return _lumen_state_re(ph, s, elastic)
    w = float(waveform(ph)); s_ = M.s
    p = M.s_A * w + M.s_v0 + M.s_B + (w - W_MEAN) * M.s_v1
    Q = Q_MEAN + M.g_amp * M.s_r * (w - W_MEAN)
    D = M.s_D * (1 + (BETA * M.s_r * w if elastic else 0) * M.s_gel)
    U = Q / (np.pi * (D * 1e-3) ** 2 / 4)
    Re = RHO * np.abs(U) * D * 1e-3 / MU
    out = dict(p=p, Q=Q, D=D, U=U, Re=Re, w=w)
    if s is not None: out = {k: (np.interp(s, s_, v) if k != "w" else v) for k, v in out.items()}
    return out

# ───────────────────────── re-anchored (coupled-model) lumen pressure ─────────────────────────
def _re_t(arr, ph):
    K = arr.shape[0]; x = (ph % 1.0) * K; i = int(np.floor(x)) % K; f = x - np.floor(x); return (1 - f) * arr[i] + f * arr[(i + 1) % K]

def QM(): return float(M.RE["Qm"]) if ANCHOR == "reanchor" and getattr(M, "RE", None) else Q_MEAN

def _lumen_state_re(ph, s=None, elastic=True):
    R = M.RE
    p = np.interp(M.s, R["s"], _re_t(R["p"], ph)); Q = np.interp(M.s, R["s"], _re_t(R["q"], ph)); dil = np.interp(M.s, R["s"], _re_t(R["dil"], ph))
    D = M.s_Dh * (1 + (dil if elastic else 0) * M.s_gel)
    U = Q / (np.pi * (D * 1e-3) ** 2 / 4); Re = RHO * np.abs(U) * D * 1e-3 / MU
    out = dict(p=p, Q=Q, D=D, U=U, Re=Re, w=float(waveform(ph)))
    if s is not None: out = {k: (np.interp(s, M.s, v) if k != "w" else v) for k, v in out.items()}
    return out

def _load_reanchor():
    path = os.environ.get("GEL_REANCHOR_FILE") or os.path.join(CACHE_DIR or ".", "reanchor_solution.npz")
    if not os.path.exists(path): raise FileNotFoundError("re-anchored solution %s not found: run gel_cavity_reanchor.py export, or set GEL_ANCHOR=sensors3" % path)
    z = np.load(path, allow_pickle=True); R = {k: z[k] for k in z.files}
    R["meta"] = R["meta"].item(); R["Qm"] = float(R["meta"]["Qm"]); M.RE = R
    ks = {"art": M.YTIP_A - (-M.YT + KNOTS_ * 2 * M.YT), "ven": M.seg_bounds["LA"] + M.seg_bounds["LB"] + ((-M.YT + KNOTS_ * 2 * M.YT) - M.YC)}
    M.KNOT_S = ks
    # per-knot pressure time series [K, 6] mmHg gauge
    M.KP = {l: np.stack([np.interp(ks[l], R["s"], R["p"][k]) for k in range(R["p"].shape[0])]) for l in ks}
    M.s_Dh = np.interp(M.s, R["s"], R["D"])
    ptp = lambda a: a.max(0) - a.min(0)
    M.s_A = np.interp(M.s, R["s"], ptp(R["p"])); M.s_B = np.interp(M.s, R["s"], R["p"].mean(0)); M.s_v0 = np.interp(M.s, R["s"], R["visc"]); M.s_v1 = np.zeros_like(M.s)
    qp = ptp(R["q"]); M.s_r = np.interp(M.s, R["s"], qp) / max(qp[0], 1e-30)
    log("re-anchored lumen pressure loaded: %s | E %.2f kPa | mean flow %.3f mL/s | inlet-port pulse p-p %.2f mmHg" % (R["meta"]["name"], R["meta"]["E"] / 1e3, R["Qm"] * 1e6, ptp(R["p"])[0]))

def _solve_reanchor():
    _load_reanchor(); L = _laplace_system()
    f = np.clip((L["yd"] + M.YT) / (2 * M.YT), 0, 1); PH, GR = [], []
    for lum in ("art", "ven"):
        m = L["isart"] if lum == "art" else ~L["isart"]
        for j in range(len(KNOTS_)):
            F, g = laplace_field(np.interp(f, KNOTS_, np.eye(len(KNOTS_))[j]) * m); PH.append(F); GR.append(g)
    M.PHI = np.stack(PH); M.GRAD = np.stack(GR)
    ph = float(PH_PEAK); pg = np.tensordot(gel_coeffs(ph), M.PHI, 1)
    wf = wall_flux(pg); M.seep_flux = {"art": float(wf["art"].sum()), "ven": float(wf["ven"].sum())}

# ───────────────────────── gel solves ─────────────────────────
def _laplace_system():
    """Assemble (once) the gel Laplace operator: lumen walls Dirichlet, free top p=0, plastic no-flux."""
    if getattr(M, "_lap", None) is not None: return M._lap
    GEL, DIR = M.GEL, M.DIR
    X, Y, Z = np.meshgrid(M.xg, M.yg, M.zg, indexing="ij")
    Pd = np.stack([X[DIR], Y[DIR], np.full(DIR.sum(), M.ZL)], 1)
    isart = Pd[:, 0] < M.XC
    Pd[:, 0] = np.where(isart, M.LUM["art"]["x"], M.LUM["ven"]["x"])
    sd = path_s(Pd)
    idx = -np.ones(GEL.shape, np.int64); idx[GEL] = np.arange(GEL.sum()); N = int(GEL.sum())
    didx = -np.ones(GEL.shape, np.int64); didx[DIR] = np.arange(DIR.sum())
    diag = np.zeros(N); rows = []; cols = []; drow = []; dcol = []
    for ax in range(3):
        for sgn in (1, -1):
            sa = [slice(None)] * 3; sb = [slice(None)] * 3
            sa[ax] = slice(0, -1) if sgn == 1 else slice(1, None); sb[ax] = slice(1, None) if sgn == 1 else slice(0, -1)
            a, b = tuple(sa), tuple(sb)
            gg = GEL[a] & GEL[b]; rows.append(idx[a][gg]); cols.append(idx[b][gg]); np.add.at(diag, idx[a][gg], 1)
            gd = GEL[a] & DIR[b]; np.add.at(diag, idx[a][gd], 1); drow.append(idx[a][gd]); dcol.append(didx[b][gd])
    top = GEL & (Z > M.ZTOP - H); np.add.at(diag, idx[top], 2.0)       # p = 0 half a voxel above the top layer
    rows = np.concatenate(rows); cols = np.concatenate(cols); drow = np.concatenate(drow); dcol = np.concatenate(dcol)
    A = sp.csr_matrix((np.r_[-np.ones(len(rows)), diag], (np.r_[rows, np.arange(N)], np.r_[cols, np.arange(N)])), shape=(N, N))
    B = sp.csr_matrix((np.ones(len(drow)), (drow, dcol)), shape=(N, int(DIR.sum())))
    M._lap = dict(A=A, B=B, Minv=sp.diags(1 / diag), sd=sd, isart=isart, yd=Pd[:, 1], Z=Z, X=X)
    return M._lap

def laplace_field(bc, name=""):
    """Solve for Dirichlet values `bc` on the lumen (DIR) voxels -> (filled field, gradient field [per mm])."""
    L = _laplace_system(); GEL, DIR, SOL, Z = M.GEL, M.DIR, M.SOL, L["Z"]
    sol, info = spla.cg(L["A"], L["B"] @ bc, rtol=1e-8, maxiter=30000, M=L["Minv"])
    if name: log("gel solve %-6s: CG info %d, BC range %.3f..%.3f, gel range %.3f..%.3f" % (name, info, bc.min(), bc.max(), sol.min(), sol.max()))
    F = np.full(GEL.shape, np.nan, np.float32); F[GEL] = sol; F[DIR] = bc
    F[(~GEL) & (~DIR) & (~SOL) & (Z > M.ZTOP)] = 0.0           # air above the free surface
    known = ~np.isnan(F)
    ii = ndi.distance_transform_edt(~known, return_distances=False, return_indices=True)
    Ff = F[tuple(ii)]
    Fg = np.where(GEL | DIR | ((Z > M.ZTOP) & ~SOL), Ff, np.nan)
    g = []
    for ax in range(3):
        fwd = np.diff(Fg, axis=ax, append=np.nan) / H; bwd = np.diff(Fg, axis=ax, prepend=np.nan) / H
        fwd = np.where(np.isnan(fwd), 0, fwd); bwd = np.where(np.isnan(bwd), 0, bwd)
        g.append(((fwd + bwd) / 2).astype(np.float32))        # no-flux side contributes 0
    return Ff, np.stack(g, -1)

def wall_flux(pg):
    """Darcy flux through the lumen walls and the free surface for a filled gel pressure field pg [mmHg].
    Returns dict: art/ven = outflow from the lumen into the gel per y-layer [m^3/s per voxel layer], y, top = q_z map [m/s]."""
    GEL, DIR = M.GEL, M.DIR; X = _laplace_system()["X"]
    out = {"art": np.zeros(len(M.yg)), "ven": np.zeros(len(M.yg)), "y": M.yg}
    for ax in range(3):
        for sgn in (1, -1):
            sa = [slice(None)] * 3; sb = [slice(None)] * 3
            sa[ax] = slice(0, -1) if sgn == 1 else slice(1, None); sb[ax] = slice(1, None) if sgn == 1 else slice(0, -1)
            a, b = tuple(sa), tuple(sb); gd = GEL[a] & DIR[b]
            q = K_GEL / MU * (pg[b][gd] - pg[a][gd]) * MMHG / (H * 1e-3) * (H * 1e-3) ** 2     # m^3/s per face
            jy = np.where(gd)[1] + (0 if (ax != 1 or sgn == 1) else 1)
            jy = np.clip(jy, 0, len(M.yg) - 1); isart = X[b][gd] < M.XC
            out["art"] += np.bincount(jy[isart], weights=q[isart], minlength=len(M.yg))
            out["ven"] += np.bincount(jy[~isart], weights=q[~isart], minlength=len(M.yg))
    kt = np.searchsorted(M.zg, M.ZTOP) - 1
    out["top"] = np.where(GEL[:, :, kt], K_GEL / MU * pg[:, :, kt] * MMHG / (H / 2 * 1e-3), np.nan)   # m/s upward
    return out

def _solve():
    if ANCHOR == "reanchor": return _solve_reanchor()
    L = _laplace_system(); sd = L["sd"]
    M.PHI = []; M.GRAD = []
    for name, tab in (("A", M.s_A), ("v0", M.s_v0 + M.s_B), ("v1", M.s_v1)):
        Ff, g = laplace_field(np.interp(sd, M.s, tab), name); M.PHI.append(Ff); M.GRAD.append(g)
    M.PHI = np.stack(M.PHI); M.GRAD = np.stack(M.GRAD)
    w = 1.0; pg = M.PHI[0] * w + M.PHI[1] + (w - W_MEAN) * M.PHI[2]
    wf = wall_flux(pg); M.seep_flux = {"art": float(wf["art"].sum()), "ven": float(wf["ven"].sum())}


def gel_coeffs(ph):
    """coefficients of the stored Laplace basis fields at phase ph.  old mode: [w, 1, w - W_MEAN]; re-anchored: lumen-knot pressures (art 6, ven 6)
    MINUS the media-head top level P_TOP (the field is solved with the top at 0; gel_pressure_at adds P_TOP back)."""
    if ANCHOR == "reanchor": return np.concatenate([_re_t(M.KP[l], ph) - P_TOP for l in ("art", "ven")]).astype(np.float32)
    w = float(waveform(ph)); return np.array([w, 1.0, w - W_MEAN], np.float32)

def world2idx(p):
    return np.stack([(p[..., 0] - M.xg[0]) / H, (p[..., 1] - M.yg[0]) / H, (p[..., 2] - M.zg[0]) / H])

def gel_pressure_at(P, ph):
    c = gel_coeffs(ph); F = np.tensordot(c, M.PHI, 1)
    return ndi.map_coordinates(F, world2idx(P), order=1, mode="nearest") + P_TOP

def gel_seepage_at(P, ph, vector=False):
    """Darcy flux q = -(k/mu) grad p at points P.  Returns |q| in mm/s (or the vector)."""
    c = gel_coeffs(ph); G = np.tensordot(c, M.GRAD, 1)        # mmHg/mm
    ij = world2idx(P)
    g = np.stack([ndi.map_coordinates(G[..., k], ij, order=1, mode="nearest") for k in range(3)], -1)
    q = -(K_GEL / MU) * g * MMHG / 1e-3 * 1e3                # m/s -> mm/s
    return q if vector else np.linalg.norm(q, axis=-1)

# ───────────────────────── build / cache ─────────────────────────
def build(cache_dir=None):
    global CACHE_DIR; CACHE_DIR = cache_dir
    key = "gel_cavity_cache_v3.npz" if H == 0.25 else "gel_cavity_cache_v3_H%03d.npz" % round(H * 1000)
    path = os.path.join(cache_dir, key) if cache_dir else None
    _measure()
    log("rim z=%.2f floor z=%.2f Rin=%.2f Rout=%.2f gel top z=%.2f; lumen axes x=%.2f/%.2f z=%.2f; bores %.2f/%.2f mm; stubs end |y|=%.2f"
        % (M.RIM, M.FLOOR, M.RIN, M.ROUT, M.ZTOP, M.LUM["art"]["x"], M.LUM["ven"]["x"], M.ZL, 2 * M.LUM["art"]["rbore"], 2 * M.LUM["ven"]["rbore"], M.YT))
    if path and os.path.exists(path):
        z = np.load(path, allow_pickle=True)
        for k in z.files: setattr(M, k, z[k])
        M.Dy = M.Dy.item(); M.seep_flux = M.seep_flux.item()
        for k in ("XC", "RB", "D_UB", "YC", "YTIP_A", "YTIP_V"): setattr(M, k, float(getattr(M, k)))
        _path_tables(); _solve(); log("loaded cache (geometry); gel Laplace re-solved for the current anchoring", path)
    else:
        _voxelise(); _fluid(); _path_tables(); _solve()
        if path:
            np.savez_compressed(path, **{k: getattr(M, k) for k in
                                ("xg", "yg", "zg", "SOL", "GEL", "DIR", "xf", "yf", "zf", "FLU", "XC", "RB", "D_UB", "YC", "YTIP_A", "YTIP_V")},
                                Dy=np.array(M.Dy, dtype=object), seep_flux=np.array(M.seep_flux, dtype=object))
            log("saved cache", path)
    M.GELF = M.GEL.astype(np.float32)
    M.GELD = ndi.binary_dilation(M.GEL, iterations=1)
    M.FLUD = ndi.binary_dilation(M.FLU, iterations=1)
    _meshes()
    return M

def gel_at(P, solid):
    q = np.round(world2idx(P)).astype(int); ok = np.ones(P.shape[:-1], bool)
    for k in range(3): ok &= (q[k] >= 0) & (q[k] < M.GEL.shape[k]); q[k] = np.clip(q[k], 0, M.GEL.shape[k] - 1)
    return (ok & M.GELD[q[0], q[1], q[2]] & ~solid & (P[..., 2] < M.ZTOP) & (np.hypot(P[..., 0], P[..., 1]) < M.RIN + 0.3)
            & ~_in_lumen(P[..., 0], P[..., 1], P[..., 2]))

def fluid_at(P, solid):
    q = [np.round((P[..., k] - g[0]) / HF).astype(int) for k, g in enumerate((M.xf, M.yf, M.zf))]
    ok = np.ones(P.shape[:-1], bool)
    for k in range(3): ok &= (q[k] >= 0) & (q[k] < M.FLU.shape[k]); q[k] = np.clip(q[k], 0, M.FLU.shape[k] - 1)
    f = ok & M.FLUD[q[0], q[1], q[2]] & ~solid
    ingelspan = (np.abs(P[..., 1]) < M.YT) & (P[..., 1] > M.YC)
    return np.where(ingelspan, _in_lumen(P[..., 0], P[..., 1], P[..., 2]) & ~solid, f) & (P[..., 1] < np.where(P[..., 0] < M.XC, M.YTIP_A, M.YTIP_V) - 0.3)

# ───────────────────────── meshes ─────────────────────────
def smooth_normals(tri, cos_thr=np.cos(np.radians(38))):
    fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]); area = np.linalg.norm(fn, axis=1) + 1e-15; fn = fn / area[:, None]
    key = np.round(tri.reshape(-1, 3) * 2000).astype(np.int64)
    _, vid = np.unique(key, axis=0, return_inverse=True); vid = vid.ravel()
    nc = len(vid); C = sp.csr_matrix((np.ones(nc, np.float32), (np.arange(nc), vid)))
    G = (C @ C.T).tocoo(); r, c = G.row, G.col
    w = (np.einsum("ij,ij->i", fn[r // 3], fn[c // 3]) > cos_thr) * area[c // 3]
    out = np.stack([np.bincount(r, weights=w * fn[c // 3, k], minlength=nc) for k in range(3)], 1)
    out /= np.linalg.norm(out, axis=1)[:, None] + 1e-15
    return out.reshape(-1, 3, 3)

def _meshes():
    M.DEV_N = smooth_normals(T)
    X, Y, Z = np.meshgrid(M.xg, M.yg, M.zg, indexing="ij")
    # gel surface, grown one voxel INTO the plastic so its staircase is hidden behind exact STL faces
    GELM = M.GEL | (M.GELD & M.SOL & (Z < M.ZTOP))
    pg = np.pad(GELM, 2).astype(np.float32); gf = ndi.gaussian_filter(pg, 0.6)
    kt = np.searchsorted(M.zg, M.ZTOP) + 2
    gf[:, :, kt - 3:kt] = np.maximum(gf[:, :, kt - 3:kt], ndi.gaussian_filter(pg[:, :, kt - 1], 0.6)[:, :, None] * pg[:, :, kt - 3:kt])
    vv, ff, vn, _ = measure.marching_cubes(gf, 0.5)
    vw = np.stack([M.xg[0] + (vv[:, 0] - 2) * H, M.yg[0] + (vv[:, 1] - 2) * H, M.zg[0] + (vv[:, 2] - 2) * H], 1)
    vw[:, 2] = np.minimum(vw[:, 2], M.ZTOP)
    M.GEL_T = vw[ff]; M.GEL_N = -vn[ff]
    # perfusate surface: binary bore grown into plastic; exact cylinder inside the gel span
    Xf, Yf, Zf = np.meshgrid(M.xf, M.yf, M.zf, indexing="ij")
    ff_ = ndi.gaussian_filter(np.pad(M.FLUD, 2).astype(np.float32), 0.8)[2:-2, 2:-2, 2:-2]
    span = (np.abs(Yf) < M.YT)
    r = np.minimum(np.hypot(Xf - M.LUM["art"]["x"], Zf - M.LUM["art"]["z"]), np.hypot(Xf - M.LUM["ven"]["x"], Zf - M.LUM["ven"]["z"]))
    ff_ = np.where(span, np.clip(0.5 + (RL - 0.03 - r) / HF, 0, 1), ff_)
    ff_ = np.where(Yf > np.where(Xf < M.XC, M.YTIP_A, M.YTIP_V) - 0.3, 0, ff_)
    vv, ff, vn, _ = measure.marching_cubes(np.pad(ff_, 1), 0.5)
    vw = np.stack([M.xf[0] + (vv[:, 0] - 1) * HF, M.yf[0] + (vv[:, 1] - 1) * HF, M.zf[0] + (vv[:, 2] - 1) * HF], 1)
    M.FLU_T = vw[ff]; M.FLU_N = -vn[ff]
    log("meshes: device %d, gel %d, perfusate %d tris" % (len(T), len(M.GEL_T), len(M.FLU_T)))

# ───────────────────────── cut-plane class textures ─────────────────────────
_capcache = {}
def cap_texture(axis, val, res=0.03):
    """class map on the plane: 0 empty, 1 STL solid (exact), 2 gel, 3 perfusate."""
    if (axis, val) in _capcache: return _capcache[(axis, val)]
    o = [k for k in range(3) if k != axis]
    u = np.arange(BB_LO[o[0]] - 0.5, BB_HI[o[0]] + 0.5, res) + 0.0007; v = np.arange(BB_LO[o[1]] - 0.5, BB_HI[o[1]] + 0.5, res) + 0.0011
    solid, _ = slice_mask(axis, val, u, v)
    P = np.zeros(solid.shape + (3,), np.float32); P[..., axis] = val
    P[..., o[0]] = u[:, None]; P[..., o[1]] = v[None, :]
    cls = np.zeros(solid.shape, np.uint8); cls[solid] = 1
    cls[gel_at(P, solid)] = 2; cls[fluid_at(P, solid)] = 3
    _capcache[(axis, val)] = (u[0], v[0], res, cls)
    return _capcache[(axis, val)]

# ───────────────────────── rasteriser ─────────────────────────
class Cam:
    def __init__(s, az, el, W, Hh, scale, center):
        a, e = np.radians(az), np.radians(el)
        s.f = -np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
        s.r = np.array([-np.sin(a), np.cos(a), 0.0]); s.u = np.cross(s.r, s.f)
        s.W, s.H, s.s, s.c = W, Hh, scale, np.asarray(center, float)
    def proj(s, P):
        q = np.asarray(P, float) - s.c
        return np.stack([s.W / 2 + s.s * (q @ s.r), s.H / 2 - s.s * (q @ s.u), -(q @ s.f)], -1)
    def nview(s, n):
        return np.stack([n @ s.r, n @ s.u, -(n @ s.f)], -1)

def removed(P, planes):
    """planes: [(axis, value, sign)]. Cut away iff on the removed side of ALL planes."""
    if not planes: return np.zeros(P.shape[:-1], bool)
    m = np.ones(P.shape[:-1], bool)
    for ax, val, sg_ in planes: m &= sg_ * (P[..., ax] - val) > 0
    return m

def rasterise(cam, tris, planes, bufs, tri_offset):
    zb, idb, b0b, b1b = bufs
    W, Hh = cam.W, cam.H
    V = cam.proj(tris)
    cl = None
    if planes:
        cl = np.stack([sg_ * (tris[..., ax] - val) for ax, val, sg_ in planes], -1)
        keep = ~(cl > 0).all(-1).all(-1)
    else:
        keep = np.ones(len(tris), bool)
    x0 = np.floor(V[..., 0].min(1)).astype(int); x1 = np.ceil(V[..., 0].max(1)).astype(int)
    y0 = np.floor(V[..., 1].min(1)).astype(int); y1 = np.ceil(V[..., 1].max(1)).astype(int)
    keep &= (x1 >= 0) & (y1 >= 0) & (x0 < W) & (y0 < Hh)
    size = np.maximum(x1 - x0, y1 - y0) + 1
    K = 2
    zf, idf, b0f, b1f = zb.ravel(), idb.ravel(), b0b.ravel(), b1b.ravel()
    while True:
        sel = np.where(keep & (size <= K) & (size > K // 2 if K > 2 else True))[0]
        if not (keep & (size > K // 2)).any() and K > 2: break
        chunk = max(1, int(2.5e6 // (K * K)))
        o = np.arange(K)
        for c0 in range(0, len(sel), chunk):
            t = sel[c0:c0 + chunk]; v = V[t]
            px = x0[t][:, None, None] + o[None, None, :]; py = y0[t][:, None, None] + o[None, :, None]
            ax_, ay_, bx_, by_, cx_, cy_ = [v[:, i, j][:, None, None] for i in range(3) for j in range(2)]
            den = (by_ - cy_) * (ax_ - cx_) + (cx_ - bx_) * (ay_ - cy_)
            den = np.where(np.abs(den) < 1e-12, np.nan, den)
            l0 = ((by_ - cy_) * (px - cx_) + (cx_ - bx_) * (py - cy_)) / den
            l1 = ((cy_ - ay_) * (px - cx_) + (ax_ - cx_) * (py - cy_)) / den
            l2 = 1 - l0 - l1
            e = -1e-5
            ins = (l0 >= e) & (l1 >= e) & (l2 >= e) & (px >= 0) & (py >= 0) & (px < W) & (py < Hh)
            if cl is not None:
                rm = np.ones_like(ins)
                for k in range(cl.shape[-1]):
                    cc = cl[t][:, :, k]
                    rm &= (l0 * cc[:, 0, None, None] + l1 * cc[:, 1, None, None] + l2 * cc[:, 2, None, None]) > 0
                ins &= ~rm
            w = np.nonzero(ins)
            if len(w[0]) == 0: continue
            L0 = l0[w]; L1 = l1[w]
            dep = L0 * v[w[0], 0, 2] + L1 * v[w[0], 1, 2] + (1 - L0 - L1) * v[w[0], 2, 2]
            pix = (np.broadcast_to(py, ins.shape)[w] * W + np.broadcast_to(px, ins.shape)[w])
            od = np.argsort(dep, kind="stable")
            pix, dep, L0, L1, tid = pix[od], dep[od], L0[od], L1[od], t[w[0]][od]
            ok = dep > zf[pix]
            pix, dep, L0, L1, tid = pix[ok], dep[ok], L0[ok], L1[ok], tid[ok]
            zf[pix] = dep; idf[pix] = tid + tri_offset; b0f[pix] = L0; b1f[pix] = L1
        K *= 2

DEV_RGB = np.array([0.86, 0.88, 0.92]); CAP_RGB = np.array([0.45, 0.48, 0.54])
K_DEV, K_GEL_S, K_CAP, K_GEL_C, K_FLU_S, K_FLU_C = 1, 2, 3, 4, 5, 6

class Vis: pass

def visibility(az, el, W, Hh, planes=(), gel="opaque", fluid=True, ss=2, scale=None, center=None, zoom=1.0, pan=(0, 0)):
    """Rasterise once: which surface each pixel sees, its world position and lighting.
    gel: 'opaque' | 'translucent' | None.  Returns a Vis that shade() can colour for any quantity/phase."""
    planes = list(planes)
    tris = [T]; nrm = [M.DEV_N]; kind = [np.full(len(T), K_DEV, np.int8)]
    if gel == "opaque": tris.append(M.GEL_T); nrm.append(M.GEL_N); kind.append(np.full(len(M.GEL_T), K_GEL_S, np.int8))
    if fluid: tris.append(M.FLU_T); nrm.append(M.FLU_N); kind.append(np.full(len(M.FLU_T), K_FLU_S, np.int8))
    tris = np.concatenate(tris); nrm = np.concatenate(nrm); kind = np.concatenate(kind)
    Ws, Hs = W * ss, Hh * ss
    pts = T.reshape(-1, 3)
    if planes: pts = pts[~removed(pts, planes)]
    cam = Cam(az, el, Ws, Hs, 1.0, np.zeros(3) if center is None else center)
    if scale is None:
        q = cam.proj(pts); lo = q.min(0); hi = q.max(0)
        mid = ((lo + hi) / 2 - [Ws / 2, Hs / 2, 0])
        cam.c = cam.c + mid[0] * cam.r - mid[1] * cam.u
        scale = 0.93 * min(Ws / (hi[0] - lo[0]), Hs / (hi[1] - lo[1])) * zoom
    else: scale = scale * ss
    cam.c = cam.c + pan[0] * cam.r + pan[1] * cam.u
    cam.s = scale
    zb = np.full((Hs, Ws), -1e9); idb = np.full((Hs, Ws), -1, np.int64); b0 = np.zeros((Hs, Ws)); b1 = np.zeros((Hs, Ws))
    rasterise(cam, tris, planes, (zb, idb, b0, b1), 0)
    hit = idb >= 0; t = idb[hit]; L0 = b0[hit][:, None]; L1 = b1[hit][:, None]; L2 = 1 - L0 - L1
    n = nrm[t, 0] * L0 + nrm[t, 1] * L1 + nrm[t, 2] * L2
    nv = np.zeros((Hs, Ws, 3), np.float32); nvv = cam.nview(n); nvv /= np.linalg.norm(nvv, axis=1)[:, None] + 1e-12
    nvv *= np.where(nvv[:, 2:3] < 0, -1, 1); nv[hit] = nvv
    kd = np.zeros((Hs, Ws), np.int8); kd[hit] = kind[t]
    del idb, b0, b1
    yy, xx = np.mgrid[0:Hs, 0:Ws]
    O = cam.c + ((xx - Ws / 2) / scale)[..., None] * cam.r + (-(yy - Hs / 2) / scale)[..., None] * cam.u
    for k, (ax, val, sg_) in enumerate(planes):
        if abs(cam.f[ax]) < 1e-6: continue
        tt = (val - O[..., ax]) / cam.f[ax]; Pw = O + tt[..., None] * cam.f; dep = -tt
        others = [p for j, p in enumerate(planes) if j != k]
        ok = removed(Pw, others) if others else np.ones((Hs, Ws), bool)
        u0, v0, res, cls = cap_texture(ax, val)
        oo = [c for c in range(3) if c != ax]
        iu = np.round((Pw[..., oo[0]] - u0) / res).astype(int); iv = np.round((Pw[..., oo[1]] - v0) / res).astype(int)
        ok &= (iu >= 0) & (iv >= 0) & (iu < cls.shape[0]) & (iv < cls.shape[1]) & (dep > zb)
        c_ = cls[np.clip(iu, 0, cls.shape[0] - 1), np.clip(iv, 0, cls.shape[1] - 1)]
        if gel is None: c_ = np.where(c_ == 2, 0, c_)
        if gel == "translucent": c_ = np.where(c_ == 2, 0, c_)
        if not fluid: c_ = np.where(c_ == 3, 0, c_)
        m = ok & (c_ > 0)
        zb[m] = dep[m]; kd[m] = np.array([0, K_CAP, K_GEL_C, K_FLU_C], np.int8)[c_[m]]
        nplane = np.zeros(3); nplane[ax] = 1; nvp = cam.nview(nplane); nvp *= np.sign(nvp[2]) if nvp[2] != 0 else 1
        nv[m] = nvp
    obj = kd > 0
    Pw = (O - np.where(obj, zb, 0)[..., None] * cam.f).astype(np.float32)
    L1v = np.array([-0.45, 0.60, 0.66]); L1v /= np.linalg.norm(L1v)
    L2v = np.array([0.65, 0.05, 0.55]); L2v /= np.linalg.norm(L2v)
    d1 = np.clip(nv @ L1v, 0, 1); d2 = np.clip(nv @ L2v, 0, 1)
    hv = L1v + np.array([0, 0, 1.0]); hv /= np.linalg.norm(hv); spec = np.clip(nv @ hv, 0, 1) ** 40
    inten = np.ones((Hs, Ws), np.float32)
    dv = kd == K_DEV; inten[dv] = 0.36 + 0.60 * d1[dv] + 0.16 * d2[dv]
    gl = (kd == K_GEL_S) | (kd == K_FLU_S); inten[gl] = 0.80 + 0.22 * d1[gl] + 0.05 * d2[gl]
    sig = 1.3 * scale
    m = obj.astype(np.float32); zz = np.where(obj, zb, 0).astype(np.float32)
    blur = ndi.gaussian_filter(zz, sig) / np.maximum(ndi.gaussian_filter(m, sig), 1e-3)
    ao = np.clip((blur - zb) / 3.5, 0, 1) * 0.5
    inten *= np.where(dv | gl, 1 - ao, 1 - 0.35 * ao)
    zc = np.where(obj, zb, zb[obj].min() - 30 if obj.any() else 0)
    lap = np.zeros((Hs, Ws))
    lap[1:-1] = np.maximum(lap[1:-1], np.abs(zc[:-2] + zc[2:] - 2 * zc[1:-1]))
    lap[:, 1:-1] = np.maximum(lap[:, 1:-1], np.abs(zc[:, :-2] + zc[:, 2:] - 2 * zc[:, 1:-1]))
    edge = lap > 0.35
    for sh in ((1, 0), (0, 1)):
        a = (slice(None, -sh[0] or None), slice(None, -sh[1] or None)); b = (slice(sh[0], None), slice(sh[1], None))
        e2 = (kd[a] != kd[b]) | ((np.einsum("...k,...k", nv[a], nv[b]) < 0.80) & obj[a] & obj[b])
        edge[a] |= e2
    if ss > 1: edge = ndi.binary_dilation(edge, iterations=max(1, ss // 2))
    v = Vis(); v.kd, v.Pw, v.inten, v.spec, v.edge, v.obj, v.cam, v.ss, v.W, v.H, v.zb, v.planes, v.gelmode = kd, Pw, inten, (spec * dv).astype(np.float32), edge, obj, cam, ss, W, Hh, zb, planes, gel
    v.O = O.astype(np.float32)
    if gel == "translucent":
        zg = np.full((Hs, Ws), -1e9); idg = np.full((Hs, Ws), -1, np.int64)
        rasterise(cam, M.GEL_T, [], (zg, idg, np.zeros((Hs, Ws)), np.zeros((Hs, Ws))), 0)
        v.zg = zg
    return v

def project(vis, P):
    """World points -> pixel coordinates of the final (downsampled) image."""
    q = vis.cam.proj(np.asarray(P, float)); return q[..., :2] / vis.ss

def shade(vis, gel_rgb, fluid_rgb, mfp=7.0, step=0.3):
    """Colour a Vis. gel_rgb(P)->rgb for gel points, fluid_rgb(P)->rgb for perfusate points."""
    kd = vis.kd; Hs, Ws = kd.shape
    alb = np.ones((Hs, Ws, 3), np.float32)
    alb[kd == K_DEV] = DEV_RGB; alb[kd == K_CAP] = CAP_RGB
    m = (kd == K_GEL_S) | (kd == K_GEL_C)
    if m.any(): alb[m] = gel_rgb(vis.Pw[m])
    m = (kd == K_FLU_S) | (kd == K_FLU_C)
    if m.any(): alb[m] = fluid_rgb(vis.Pw[m])
    img = alb * vis.inten[..., None] + 0.10 * vis.spec[..., None]
    img = np.where(vis.edge[..., None], img * 0.22, img)
    img = np.where((vis.obj | vis.edge)[..., None], img, 1.0)
    if vis.gelmode == "translucent":
        f = vis.cam.f.astype(np.float32)
        act = vis.zg > np.maximum(vis.zb, -1e8) + 1e-3
        ii = np.where(act.ravel())[0]
        Lmax = np.minimum(vis.zg.ravel()[ii] - vis.zb.ravel()[ii], 45.0)
        P0 = vis.O.reshape(-1, 3)[ii] - vis.zg.ravel()[ii, None].astype(np.float32) * f
        C = np.zeros((len(ii), 3), np.float32); Tr = np.ones(len(ii), np.float32)
        nst = int(np.ceil(Lmax.max() / step)) if len(ii) else 0
        for k in range(nst):
            tk = (k + 0.5) * step
            a_ = np.where((Lmax > tk) & (Tr > 0.01))[0]
            if len(a_) == 0: break
            P = P0[a_] + tk * f
            g = ndi.map_coordinates(M.GELF, world2idx(P), order=1, mode="constant", cval=0.0)
            g *= (P[:, 2] < M.ZTOP + 0.02)
            if vis.planes: g *= ~removed(P, vis.planes)
            al = (1 - np.exp(-step * np.clip(g, 0, 1) / mfp)).astype(np.float32)
            nz = al > 1e-4
            if not nz.any(): continue
            col = gel_rgb(P[nz]).astype(np.float32)
            wgt = Tr[a_[nz]] * al[nz]
            C[a_[nz]] += wgt[:, None] * col; Tr[a_[nz]] -= wgt
        flat = img.reshape(-1, 3)
        flat[ii] = C + Tr[:, None] * flat[ii]
        # faint glassy surface cue + silhouette of the gel body
        gm = act
        sil = np.zeros_like(gm)
        sil[1:] |= gm[1:] != gm[:-1]; sil[:, 1:] |= gm[:, 1:] != gm[:, :-1]
        zc = np.where(gm, vis.zg, 0)
        lap = np.zeros(gm.shape); lap[1:-1] = np.abs(zc[:-2] + zc[2:] - 2 * zc[1:-1]); lap[:, 1:-1] = np.maximum(lap[:, 1:-1], np.abs(zc[:, :-2] + zc[:, 2:] - 2 * zc[:, 1:-1]))
        sil |= gm & (lap > 0.5) & (lap < 1e6)
        if vis.ss > 2: sil = ndi.binary_dilation(sil, iterations=1)
        img = np.where(sil[..., None], img * 0.55, img)
    img = np.clip(img, 0, 1)
    ss = vis.ss
    if ss > 1: img = img.reshape(vis.H, ss, vis.W, ss, 3).mean((1, 3))
    return img

# ───────────────────────── summary numbers ─────────────────────────
def anchors():
    """Print + return the anchoring table and key numbers."""
    st_pk = lumen_state(PH_PEAK); st_mean = dict(Q=np.full_like(M.s, Q_MEAN))
    LA, LB = M.seg_bounds["LA"], M.seg_bounds["LB"]
    segs = [("inlet barb", M.s < 3.0), ("arterial tube (plastic)", (M.s < LA) & (M.s_y > M.YT) & (M.s > 5)),
            ("arterial gel lumen", M.s_gel & M.s_art), ("U-bend tube", (M.s >= LA) & (M.s < LA + LB)),
            ("venous gel lumen", M.s_gel & ~M.s_art), ("venous tube (plastic)", (~M.s_art) & (M.s_y > M.YT) & (M.s < M.S_TOT - 3))]
    rows = []
    ph = np.linspace(0, 1, 200, endpoint=False); allst = [lumen_state(p) for p in ph]
    for name, m in segs:
        D = (M.s_Dh if ANCHOR == "reanchor" else M.s_D)[m].mean(); Um = QM() / (np.pi * (D * 1e-3) ** 2 / 4)
        Upk = max(np.abs(s["U"][m]).max() for s in allst); Repk = max(s["Re"][m].max() for s in allst)
        Remean = RHO * Um * D * 1e-3 / MU
        rows.append(dict(seg=name, D=D, A_in=M.s_A[m][0], A_out=M.s_A[m][-1], Umean=Um * 100, Upeak=Upk * 100, Remean=Remean, Repeak=Repk))
    out = dict(rows=rows)
    out["visc_mean_total"] = float(M.s_v0[0]); out["visc_peak_total"] = float(M.s_v0[0] + (1 - W_MEAN) * M.s_v1[0])
    mg = M.s_gel & M.s_art; i0, i1 = np.where(mg)[0][[0, -1]]
    out["visc_mean_gel_art"] = float(M.s_v0[i0] - M.s_v0[i1]); out["visc_peak_gel_art"] = float(out["visc_mean_gel_art"] + (1 - W_MEAN) * (M.s_v1[i0] - M.s_v1[i1]))
    out["w_mean"] = W_MEAN
    out["model_mean_art_ven"] = float((TAP_IN - TAP_OUT) * W_MEAN + M.s_v0[0]) if ANCHOR != "reanchor" else float(M.s_B[np.where(M.s_gel & M.s_art)[0][0]] - M.s_B[-1])
    # volume stored per pulse in the arterial gel span if ALL the flow damping is gel-lumen compliance
    dQ = M.g_amp * (M.s_r[i0] - M.s_r[i1]) * (waveform(ph) - W_MEAN)
    if ANCHOR == "reanchor": dQ = np.array([lumen_state(p_, s=np.array([M.s[i0], M.s[i1]]))["Q"] @ np.array([1.0, -1.0]) for p_ in ph])
    vol = float(np.clip(dQ, 0, None).sum() / len(ph) / F0_PULSE)
    Lg = 2 * M.YT * 1e-3; V0 = np.pi * (RL * 1e-3) ** 2 * Lg
    out["stored_uL"] = vol * 1e9; out["lumen_uL"] = V0 * 1e9; out["implied_dilation"] = float(np.sqrt(1 + vol / V0) - 1)
    G = E_GEL / 3
    out["unconfined_dilation"] = float(TAP_IN * MMHG / (2 * G))
    out["img_dilation"] = float(np.mean(V_TISSUE_IMG) * 1e-3 / (2 * np.pi * F0_PULSE) / (RL * 1e-3))
    Mmod = E_GEL * (1 - 0.2) / ((1 + 0.2) * (1 - 2 * 0.2))
    out["poro_depth_um"] = float(np.sqrt(K_GEL * Mmod / MU / (np.pi * F0_PULSE)) * 1e6)
    out["womersley_gel"] = float(RL * 1e-3 * np.sqrt(2 * np.pi * F0_PULSE * RHO / MU))
    X, Y, Z = np.meshgrid(M.xg, M.yg, M.zg, indexing="ij"); Pg = np.stack([X[M.GEL], Y[M.GEL], Z[M.GEL]], 1)
    q = gel_seepage_at(Pg, PH_PEAK); out["seep_max"] = float(q.max()); out["seep_med"] = float(np.median(q)); out["seep_p99"] = float(np.percentile(q, 99))
    between = (np.abs(Pg[:, 0] - M.XC) < 1.5) & (np.abs(Pg[:, 1]) < M.YT) & (np.abs(Pg[:, 2] - M.ZL) < 1.0)
    out["seep_between"] = float(np.median(q[between]))
    out["seep_flux_art"] = M.seep_flux["art"]; out["seep_ratio"] = M.seep_flux["art"] / (Q_MEAN * PEAK_FACTOR)
    if ANCHOR == "reanchor":
        qpk = max(np.abs(lumen_state(p_, s=np.array([0.0]))["Q"][0]) for p_ in ph[::10]); out["seep_ratio"] = M.seep_flux["art"] / qpk
        fl = []; pv = []; pa_ = []
        for p_ in np.arange(12) / 12.0:
            wf = wall_flux(np.tensordot(gel_coeffs(p_), M.PHI, 1)); fl.append((wf["art"].sum() * 1e12, wf["ven"].sum() * 1e12))
            lv = lumen_state(p_)["p"]; pv.append(float(lv[M.s_gel & ~M.s_art].min()) - P_TOP); pa_.append(float(lv[M.s_gel & M.s_art].min()) - P_TOP)
        fl = np.array(fl); out["wall_flux_nLs"] = dict(art_min=float(fl[:, 0].min()), art_max=float(fl[:, 0].max()), ven_min=float(fl[:, 1].min()), ven_max=float(fl[:, 1].max()), ven_mean=float(fl[:, 1].mean()), art_mean=float(fl[:, 0].mean()))
        out["ven_lumen_minus_head_min"] = float(min(pv)); out["art_lumen_minus_head_min"] = float(min(pa_)); out["media_drawn_into_ven"] = bool(fl[:, 1].min() < 0)
        out["p_top"] = P_TOP
    out["dP_org"] = [(f, float((TAP_IN - TAP_OUT) * M.d_fun(f)), float((TAP_IN - TAP_OUT) * M.d_fun_rep2(f))) for f in S_ORG]
    out["inertance_mmHg"] = float(RHO * (LA * 1e-3) / (np.pi * (1.25e-3) ** 2) * M.g_amp * np.abs(np.gradient(waveform(ph), 1 / len(ph) / F0_PULSE)).max() / MMHG)
    return out
