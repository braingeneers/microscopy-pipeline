#!/usr/bin/env python3
"""Reduced fluid-structure model: 1D pulsatile flow along the whole path, coupled to the gel
through the distributed lumen compliance extracted from the 3D elastic solve.

  mass      dQ/ds = -i w [ C_self(s) P(s) + C_cross(s) P(mirror s) ]      (gel lumens only; plastic rigid)
  momentum  dP/ds = -Z'(s, w) Q        Z' = Womersley series impedance of the local STL bore
                                          (exact oscillatory Poiseuille: viscous + inertance),
                                          + optional extra distributed resistance in a gel span
  inlet     Q(0, t) = pump flow waveform (mean 0.06 mL/s, x5 peak, ASSUMED shape)
  outlet    P = Z_out Q        Z_out = 0 (open) | R | R parallel C (Windkessel)   -- UNKNOWN, parameterised
  + one lumped extra compliance C_x at the U-bend tube (the sleeved-on tube piece).

Solved harmonic by harmonic (pulse frequency F0_PULSE = 1.758 Hz and multiples) as a sparse linear system, so the
cross-talk between the two lumens (same y) is kept.  PREDICTED: everything that follows from
STL bores + gel E.  FITTED: R_art, R_ven (extra series resistance of each gel span), R_out, C_x.
ASSUMED: inlet flow waveform, local (same-y) compliance, plastic rigid, linear gel.
"""
from __future__ import annotations
import numpy as np
import scipy.sparse as sp, scipy.sparse.linalg as spla
from scipy.special import jv
from scipy.optimize import least_squares
import gel_cavity_core as C
from gel_cavity_core import M, MMHG, RHO, MU, F0_PULSE, TAP_IN, TAP_MID, TAP_OUT, GRAD_MEAN_MMHG, GRAD_P2P_MMHG
import gel_cavity_elastic as EL

NH = 12; K = 240; DS = 0.5
R_UNIT = MMHG / 1e-6            # 1 mmHg s/mL  in Pa s/m^3
C_UNIT = 1e-9 / MMHG            # 1 uL/mmHg    in m^3/Pa
PH = np.arange(K) / K

class Line:
    def __init__(self, el, UB):
        LA, LB = M.seg_bounds["LA"], M.seg_bounds["LB"]
        s = np.arange(0, M.S_TOT + 1e-9, DS); s[-1] = M.S_TOT; self.s = s; N = len(s) - 1; self.N = N
        self.y = np.interp(s, M.s, M.s_y); sm = (s[:-1] + s[1:]) / 2
        self.D = np.interp(sm, M.s, M.s_D) * 1e-3; self.ds = np.diff(s) * 1e-3
        self.gel_seg = np.interp(sm, M.s, M.s_gel.astype(float)) > 0.5; self.art_seg = sm < LA + LB / 2
        self.art = s < LA + LB / 2; self.in_bend = (s >= LA) & (s <= LA + LB)
        # distributed compliance from the elastic basis (uniform unit pressure on one lumen), at E_REF
        resp = {src: el.lumen_dA(sum(UB[src])) for src in ("art", "ven")}        # m^2/Pa per y-layer
        self.el_y = el.yg; self.resp = resp
        hm = el.h * 1e-3
        def node_c(arr, ynode):
            cum = np.r_[0, np.cumsum(arr * hm)]; edges = np.r_[el.yg - el.h / 2, el.yg[-1] + el.h / 2]
            return np.interp(ynode + DS / 2, edges, cum) - np.interp(ynode - DS / 2, edges, cum)
        inspan = (~self.in_bend) & (np.abs(self.y) < M.YT + DS)
        self.Cself = np.where(inspan, np.where(self.art, node_c(resp["art"]["art"], self.y), node_c(resp["ven"]["ven"], self.y)), 0.0)
        self.Ccross = np.where(inspan, np.where(self.art, node_c(resp["ven"]["art"], self.y), node_c(resp["art"]["ven"], self.y)), 0.0)
        s_mirror = np.where(self.art, LA + LB + (self.y - M.YC), M.YTIP_A - self.y)
        self.mirror = np.clip(np.round(s_mirror / DS).astype(int), 0, N)
        self.i_mid = int(round((LA + LB / 2) / DS)); self.inspan = inspan
        # inlet flow harmonics
        q = C.Q_MEAN + M.g_amp * (C.waveform(PH) - C.W_MEAN); self.qin_t = q
        self.qin = np.fft.rfft(q) / K
        self.knot_s = {"art": M.YTIP_A - (-M.YT + EL.KNOTS * 2 * M.YT), "ven": LA + LB + ((-M.YT + EL.KNOTS * 2 * M.YT) - M.YC)}

    def zseries(self, w):
        a = self.D / 2
        if w == 0: return 8 * MU / (np.pi * a ** 4)
        z = a * np.sqrt(w * RHO / MU) * np.exp(0.75j * np.pi)
        F = 2 * jv(1, z) / (z * jv(0, z))
        return 1j * w * RHO / (np.pi * a ** 2) / (1 - F)

    def solve(self, R_art=0.0, R_ven=0.0, R_out=0.0, C_x=0.0, E=EL.E_REF, C_out=0.0, gel=True, Zout=None, C_in=0.0, Da=None, Dv=None, qscale=1.0, Qm=None):
        """-> dict with time series p[K, N+1] (Pa, relative to the downstream reference), q[K, N+1] (m^3/s).
        Extensions (outlet study): Zout(w) -> complex outlet impedance (replaces R_out/C_out), C_in = lumped shunt compliance at the
        inlet (m^3/Pa; flow into the device = pump flow - i w C_in P_in), Da/Dv = effective gel-lumen diameters (mm; resistance via Womersley
        of that bore, compliance scaled by (D/1.8)^2), qscale = scale of the pulsatile flow amplitude (peak/mean uncertainty),
        Qm = mean flow (m^3/s, default C.Q_MEAN)."""
        N = self.N; sc = EL.E_REF / E if gel else 0.0
        D_save = self.D
        csc = np.ones(N + 1)
        if Da is not None or Dv is not None:
            self.D = self.D.copy(); ga = self.gel_seg & self.art_seg; gv = self.gel_seg & ~self.art_seg
            if Da is not None: self.D[ga] = Da * 1e-3
            if Dv is not None: self.D[gv] = Dv * 1e-3
            fa = (self.D[np.minimum(np.arange(N + 1), N - 1)] / (C.D_GEL_LUMEN * 1e-3)) ** 2
            csc = fa
        Qm_ = C.Q_MEAN if Qm is None else Qm
        qt = Qm_ + qscale * M.g_amp * (Qm_ / C.Q_MEAN if False else 1.0) * (C.waveform(PH) - C.W_MEAN)
        qin_h = np.fft.rfft(qt) / K
        La = (self.gel_seg & self.art_seg); Lv = (self.gel_seg & ~self.art_seg)
        Rex = np.where(La, R_art / self.ds[La].sum(), 0) + np.where(Lv, R_ven / self.ds[Lv].sum(), 0)
        Pc = np.zeros((NH + 1, N + 1), complex); Qc = np.zeros((NH + 1, N), complex)
        Clump = np.zeros(N + 1); Clump[self.i_mid] = C_x
        ii = np.arange(N); jj = np.arange(1, N)
        for n in range(NH + 1):
            w = 2 * np.pi * n * F0_PULSE
            Z = (self.zseries(w) + Rex) * self.ds
            Zo = (Zout(w) if Zout is not None else (R_out / (1 + 1j * w * R_out * C_out) if R_out > 0 else 0.0))
            r = [ii, ii, ii, N + jj - 1, N + jj - 1, N + jj - 1, N + jj - 1, [2 * N - 1], [2 * N], [2 * N], [2 * N - 1]]
            c = [ii, ii + 1, N + 1 + ii, N + 1 + jj, N + 1 + jj - 1, jj, self.mirror[jj], [N + 1], [N], [N + 1 + N - 1], [0]]
            v = [-np.ones(N), np.ones(N), Z, np.ones(N - 1), -np.ones(N - 1), 1j * w * (self.Cself[jj] * sc * csc[jj] + Clump[jj]), 1j * w * self.Ccross[jj] * sc * csc[jj], [1.0], [1.0], [-Zo], [1j * w * C_in]]
            A = sp.csr_matrix((np.concatenate([np.asarray(x, complex) for x in v]), (np.concatenate([np.asarray(x) for x in r]), np.concatenate([np.asarray(x) for x in c]))), shape=(2 * N + 1, 2 * N + 1))
            b = np.zeros(2 * N + 1, complex); b[2 * N - 1] = qin_h[n]
            x = spla.spsolve(A.tocsc(), b); Pc[n] = x[:N + 1]; Qc[n] = x[N + 1:]
        e = np.exp(2j * np.pi * np.outer(PH, np.arange(NH + 1))); wgt = np.r_[1, 2 * np.ones(NH)]
        p = (e * wgt) @ Pc; qs = (e * wgt) @ Qc
        q = np.concatenate([qs[:, :1], (qs[:, :-1] + qs[:, 1:]) / 2, qs[:, -1:]], 1)
        self.D = D_save
        return dict(p=p.real, q=q.real, Pc=Pc, Qc=Qc, params=dict(R_art=R_art, R_ven=R_ven, R_out=R_out, C_x=C_x, E=E, C_out=C_out, gel=gel))

    def observables(self, sol):
        p = sol["p"] / MMHG; pp = lambda x: float(x.max() - x.min())
        d = p[:, 0] - p[:, -1]
        ph1 = np.degrees(np.angle(sol["Pc"][1]))
        return dict(amp_in=pp(p[:, 0]), amp_mid=pp(p[:, self.i_mid]), amp_out=pp(p[:, -1]), grad_mean=float(d.mean()), grad_p2p=pp(d),
                    qmin_in=float(sol["q"][:, 0].min() / C.Q_MEAN), qmin_mid=float(sol["q"][:, self.i_mid].min() / C.Q_MEAN), qmin_out=float(sol["q"][:, -1].min() / C.Q_MEAN),
                    qpp_mid=pp(sol["q"][:, self.i_mid] / C.Q_MEAN), qpp_out=pp(sol["q"][:, -1] / C.Q_MEAN),
                    lag_mid_deg=float((ph1[0] - ph1[self.i_mid] + 180) % 360 - 180), lag_out_deg=float((ph1[0] - ph1[-1] + 180) % 360 - 180))

    def fit(self, E=EL.E_REF, C_out=0.0, fit_Cx=True, gel=True):
        """Fit R_art, R_ven, R_out (and C_x) to the 3 tap amplitudes + mean and p-p arterial-venous gradient."""
        tgt = np.array([TAP_IN, TAP_MID, TAP_OUT, GRAD_MEAN_MMHG, GRAD_P2P_MMHG]); wts = np.array([1, 1, 1, 0.5, 0.5])
        def unpack(th):
            d = dict(R_art=np.exp(th[0]) * R_UNIT, R_ven=np.exp(th[1]) * R_UNIT, R_out=np.exp(th[2]) * R_UNIT, E=E, C_out=C_out, gel=gel)
            d["C_x"] = np.exp(th[3]) * C_UNIT if fit_Cx else 0.0
            return d
        def res(th):
            o = self.observables(self.solve(**unpack(th)))
            return wts * (np.array([o["amp_in"], o["amp_mid"], o["amp_out"], o["grad_mean"], o["grad_p2p"]]) / tgt - 1)
        best = None
        for c0 in ([-6.0, -2.0, 1.0] if fit_Cx else [0.0]):
            th0 = np.log([21.0, 1.7, 3.9] + ([np.exp(c0)] if fit_Cx else []))
            r = least_squares(res, th0, bounds=(-12, 9), x_scale=1.0)
            if best is None or r.cost < best.cost: best = r
        par = unpack(best.x); sol = self.solve(**par); sol["residual"] = best.fun / wts; sol["cost"] = float(best.cost)
        return sol

    # ---- hand-over to the 3D fields ----
    def knot_pressures(self, sol):
        """lumen pressure at the elastic/Laplace knots, [K, nknots] in Pa, per lumen."""
        return {lum: np.stack([np.interp(self.knot_s[lum], self.s, sol["p"][k]) for k in range(K)]) for lum in ("art", "ven")}

    def wave(self, E=EL.E_REF):
        """Inviscid wave speed in the gel lumen from the FE compliance (m/s), median over the span."""
        A0 = np.pi * (C.RL * 1e-3) ** 2; out = {}
        for nm, m in (("art", self.inspan & self.art), ("ven", self.inspan & ~self.art)):
            cp = self.Cself[m][2:-2] / (DS * 1e-3) * EL.E_REF / E
            out[nm] = float(np.median(np.sqrt(A0 / (RHO * cp))))
        return out

# ───────────── knot-basis Laplace fields: gel pressure for ANY lumen pressure profile ─────────────
def laplace_knot_basis():
    L = C._laplace_system(); f = np.clip((L["yd"] + M.YT) / (2 * M.YT), 0, 1)
    PHIK = {"art": [], "ven": []}; GRADK = {"art": [], "ven": []}
    for lum in ("art", "ven"):
        m = L["isart"] if lum == "art" else ~L["isart"]
        for j in range(len(EL.KNOTS)):
            F, g = C.laplace_field(np.interp(f, EL.KNOTS, np.eye(len(EL.KNOTS))[j]) * m)
            PHIK[lum].append(F); GRADK[lum].append(g)
    return PHIK, GRADK

class CoupledState:
    """Drop-in replacement for the anchored model's phase functions in gel_cavity_core."""
    def __init__(self, line, sol, PHIK, GRADK):
        self.line, self.sol = line, sol; self.PHIK, self.GRADK = PHIK, GRADK
        p = sol["p"] / MMHG; self.p0 = float(p[:, -1].min())          # gauge: outlet diastolic = 0
        self.p = p - self.p0; self.q = sol["q"]
        kp = line.knot_pressures(sol); self.kp = {k: v / MMHG - self.p0 for k, v in kp.items()}
        E = sol["params"]["E"]; A0 = np.pi * (C.RL * 1e-3) ** 2
        pm = (sol["p"] - sol["p"].min(0)[None, :])                       # Pa above local diastolic
        dA = (line.Cself[None, :] * pm + line.Ccross[None, :] * pm[:, line.mirror]) / (DS * 1e-3) * EL.E_REF / E if sol["params"]["gel"] else 0 * pm
        self.dil = np.sqrt(np.clip(1 + dA / A0, 0.05, None)) - 1         # fractional diameter change
        self._orig = None
    def _t(self, arr, ph):
        x = (ph % 1.0) * K; i = int(np.floor(x)) % K; f = x - np.floor(x); return (1 - f) * arr[i] + f * arr[(i + 1) % K]
    def lumen_state(self, ph, s=None, elastic=True):
        p = np.interp(M.s, self.line.s, self._t(self.p, ph)); Q = np.interp(M.s, self.line.s, self._t(self.q, ph))
        D = M.s_D * (1 + (np.interp(M.s, self.line.s, self._t(self.dil, ph)) if elastic else 0) * M.s_gel)
        U = Q / (np.pi * (D * 1e-3) ** 2 / 4); Re = RHO * np.abs(U) * D * 1e-3 / MU
        out = dict(p=p, Q=Q, D=D, U=U, Re=Re, w=float(C.waveform(ph)))
        if s is not None: out = {k: (np.interp(s, M.s, v) if k != "w" else v) for k, v in out.items()}
        return out
    def _coef(self, ph): return {lum: self._t(self.kp[lum], ph) for lum in ("art", "ven")}
    def field(self, ph):
        c = self._coef(ph); return sum(c[l][j] * self.PHIK[l][j] for l in c for j in range(len(EL.KNOTS)))
    def gel_pressure_at(self, P, ph):
        from scipy import ndimage as ndi
        return ndi.map_coordinates(self.field(ph), C.world2idx(P), order=1, mode="nearest")
    def gel_seepage_at(self, P, ph, vector=False):
        from scipy import ndimage as ndi
        c = self._coef(ph); G = sum(c[l][j] * self.GRADK[l][j] for l in c for j in range(len(EL.KNOTS))); ij = C.world2idx(P)
        g = np.stack([ndi.map_coordinates(G[..., k], ij, order=1, mode="nearest") for k in range(3)], -1)
        q = -(C.K_GEL / MU) * g * MMHG / 1e-3 * 1e3
        return q if vector else np.linalg.norm(q, axis=-1)
    def install(self):
        self._orig = (C.lumen_state, C.gel_pressure_at, C.gel_seepage_at)
        C.lumen_state, C.gel_pressure_at, C.gel_seepage_at = self.lumen_state, self.gel_pressure_at, self.gel_seepage_at
    def uninstall(self):
        if self._orig: C.lumen_state, C.gel_pressure_at, C.gel_seepage_at = self._orig; self._orig = None
