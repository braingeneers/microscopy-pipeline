#!/usr/bin/env python3
"""Physics for the brain-parenchyma artery/vein model (in-vivo counterpart of gel_cavity_*).

Used by brain_parenchyma_sim.py.  Nothing here touches the bioreactor modules.

WHAT IS MODELLED
  A block of grey matter crossed by one penetrating arteriole (with a perivascular space,
  PVS) and one ascending venule, parallel cylinders at the literature spacing.  The vessels
  are ~60 diameters long and the cardiac pulse wavelength (metres) is >> their length, so
  every cross-section moves in phase: a 3D solve would add nothing but cost.  The model is
  therefore
    (i)  a 2D CROSS-SECTION (plane strain) for the tissue fields, and
    (ii) a 1D ALONG-VESSEL model for blood (Poiseuille/Womersley) and for the PVS fluid.

  Tissue deformation  -- quasi-static linear elasticity, near-incompressible (undrained,
      nu = 0.499, Q1 quads with mean-dilatation so it does not lock).  Justification: the
      pore-pressure diffusion length sqrt(2c/omega) is ~4 um (k = 1.5e-17 m^2) to ~70 um
      (k = 4.5e-15) per beat, << vessel spacing, so the bulk responds undrained; inertia is
      negligible (shear-wave transit over 0.3 mm at ~1 m/s is 0.3 ms).
      Load: PRESCRIBED radial displacement of the arteriole wall (measured dilation), passed
      through the PVS fluid with the transmission factor eta from the 1D PVS model.
      The venule is a passive, traction-free hole (thin wall, transmural pulse assumed 0);
      the block edge is traction-free relative to the (uniform) ICP pulse.
      Displacements are independent of the tissue modulus in this displacement-driven setting.
  PVS (along-vessel) -- annular lubrication flow + elastic tissue "foundation"
      (p = 2 G u_o / b): a diffusion equation for PVS pressure along depth, solved in closed
      form per harmonic; open to the subarachnoid space at the pial end, closed at depth.
      Gives PVS pressure, oscillatory axial velocity, and eta(z).  Linear -> no net pumping.
  Interstitial pressure -- (uniform ICP pulse) + (steady arteriole->venule Darcy field,
      Laplace) + (pulsatile part: undrained pressure from the elastic solve, relaxed by
      pore-pressure diffusion from the PVS / venule boundaries; one complex Helmholtz solve
      per harmonic -- the standard decoupled approximation of Biot consolidation).
  Seepage -- Darcy q = -(k/mu) grad p relative to the solid.
  Blood  -- mean velocity and pulsatility index from the literature; Re, Womersley number and
      Womersley velocity profiles.

Units: SI internally; the 2D grid is in micrometres only for indexing.
"""
from __future__ import annotations
import time
import numpy as np
import scipy.sparse as sp, scipy.sparse.linalg as spla
from scipy.special import jv

MMHG = 133.322
T0 = time.time()
def log(*a): print("[%6.1fs]" % (time.time() - T0), *a, flush=True)

# ───────────────────────── cardiac waveform ─────────────────────────
NH = 8                                    # harmonics kept
def _raw(ph):
    ph = np.asarray(ph, float) % 1.0
    out = 0.0
    for s in (-1.0, 0.0, 1.0):            # periodic wrap
        x = ph - s
        out = out + np.exp(-((x - 0.16) / 0.085) ** 2) + 0.42 * np.exp(-((x - 0.40) / 0.14) ** 2) \
                  + 0.12 * np.exp(-((x - 0.70) / 0.20) ** 2)
    return out
_PP = np.linspace(0, 1, 512, endpoint=False)
_r = _raw(_PP); _r = (_r - _r.min()) / (_r.max() - _r.min())
_F = np.fft.rfft(_r) / len(_PP)
W_MEAN = float(_F[0].real)
W_HAT = 2.0 * _F[1:NH + 1]                # w(ph) = W_MEAN + Re sum_n W_HAT[n-1] exp(2 pi i n ph)

def synth(coef, ph, mean=0.0):
    """Re sum_n coef[n-1] exp(2 pi i n ph) + mean, for scalar or array phase."""
    ph = np.asarray(ph, float)
    n = np.arange(1, len(coef) + 1)
    return mean + np.real(np.tensordot(np.exp(2j * np.pi * np.multiply.outer(ph, n)), coef, axes=([-1], [0])))

def waveform(ph):
    """Arterial pressure / diameter waveform, ~0..1 (band-limited to NH harmonics)."""
    return synth(W_HAT, ph, W_MEAN)
_w = waveform(_PP)
PH_PEAK = float(_PP[np.argmax(_w)]); PH_DIA = float(_PP[np.argmin(_w)])
W_MAX, W_MIN = float(_w.max()), float(_w.min())

# ───────────────────────── parameter sets ─────────────────────────
def scale_cortex():
    """Cortical penetrating arteriole + ascending venule (see brain_parameters.md for sources)."""
    return dict(
        name="cortex", label="cortical penetrating arteriole / ascending venule",
        f=1.1,                      # Hz, resting human heart rate ~66 bpm
        a=20e-6, rv=25e-6,          # arteriole / venule lumen radius
        d=280e-6,                   # centre spacing
        gamma=0.7,                  # PVS area / arteriole area
        L=2.5e-3,                   # cortical depth = vessel length
        z0=1.25e-3,                 # depth of the modelled cross-section
        dil=0.02,                   # p-p diameter change of the arteriole
        G=1.0e3, nu_u=0.499, nu_d=0.35,
        k=1.5e-17, mu_f=0.8e-3,
        icp_pulse=1.0 * MMHG,
        grad_static=0.1 * MMHG / 1e-3,     # Pa/m, steady arteriole->venule interstitial gradient
        pulse_p=21 * MMHG, p_sys=59 * MMHG, p_dia=38 * MMHG,
        v_art=5e-3, pi_art=0.35, v_ven=1.5e-3, pi_ven=0.10,
        mu_b=2.5e-3, rho_b=1050.0,
        margin=140e-6, h=1e-6)

def scale_deep():
    """Lenticulostriate-size perforating artery in basal ganglia (mm-scale counterpart)."""
    return dict(
        name="deep", label="deep perforating (lenticulostriate) artery / vein",
        f=1.1, a=200e-6, rv=250e-6, d=3.0e-3, gamma=0.7, L=20e-3, z0=10e-3, dil=0.025,
        G=1.0e3, nu_u=0.499, nu_d=0.35, k=1.5e-17, mu_f=0.8e-3, icp_pulse=1.0 * MMHG,
        grad_static=0.1 * MMHG / 1e-3, pulse_p=40 * MMHG, p_sys=113 * MMHG, p_dia=73 * MMHG,
        v_art=45e-3, pi_art=0.40, v_ven=20e-3, pi_ven=0.10, mu_b=3.5e-3, rho_b=1050.0,
        margin=1.4e-3, h=10e-6)

# ───────────────────────── 1D along-vessel PVS model ─────────────────────────
def annulus_K(a, b):
    """Q = -(K/mu) dp/dz for axial Poiseuille flow in a concentric annulus."""
    return np.pi / 8.0 * (b ** 4 - a ** 4 - (b ** 2 - a ** 2) ** 2 / np.log(b / a))

def pvs_1d(P, z=None, K=None):
    """Harmonic PVS response along depth z (0 = pial opening, L = closed end).
    Returns dict of complex harmonic arrays [NH, nz]: eta (transmission of wall displacement
    to the tissue), p (PVS pressure rel. ICP, Pa), v (mean axial velocity, m/s, +z = inward)."""
    a, G, L = P["a"], P["G"], P["L"]
    b = a * np.sqrt(1 + P["gamma"])
    K = annulus_K(a, b) if K is None else K
    z = np.linspace(0, L, 201) if z is None else np.atleast_1d(np.asarray(z, float))
    da = 0.5 * P["dil"] * a                               # p-p radial wall excursion (m)
    n = np.arange(1, NH + 1)[:, None]
    om = 2 * np.pi * P["f"] * n
    kap = np.sqrt(1j * om * np.pi * b ** 2 * P["mu_f"] / (G * K))
    eta = 1.0 - np.cosh(kap * (L - z[None])) / np.cosh(kap * L)
    p_inf = 2 * G * a * da / b ** 2 * W_HAT[:, None]       # fully-transmitted pressure
    p = p_inf * eta
    dpdz = p_inf * kap * np.sinh(kap * (L - z[None])) / np.cosh(kap * L)
    v = -(K / P["mu_f"]) * dpdz / (np.pi * (b ** 2 - a ** 2))
    return dict(z=z, b=b, K=K, da=da, eta=eta, p=p, v=v, kappa=kap[:, 0], p_inf=p_inf[:, 0])

# ───────────────────────── 2D cross-section ─────────────────────────
class Section:
    """Grid, elastic basis solve and pore-pressure solves for one parameter set."""
    def __init__(self, P):
        self.P = P
        h = P["h"]; a = P["a"]; self.b = a * np.sqrt(1 + P["gamma"])
        Lx = P["d"] + 2 * P["margin"]; Ly = 2 * P["margin"] + 2 * max(self.b, P["rv"]) + 0.2 * P["margin"]
        self.nx = int(round(Lx / h / 2)) * 2; self.ny = int(round(Ly / h / 2)) * 2
        self.h = h
        self.xc = (np.arange(self.nx) + 0.5) * h - self.nx * h / 2      # cell centres
        self.yc = (np.arange(self.ny) + 0.5) * h - self.ny * h / 2
        self.xn = np.arange(self.nx + 1) * h - self.nx * h / 2          # nodes
        self.yn = np.arange(self.ny + 1) * h - self.ny * h / 2
        self.ca = np.array([-P["d"] / 2, 0.0]); self.cv = np.array([P["d"] / 2, 0.0])
        X, Y = np.meshgrid(self.xc, self.yc, indexing="ij")
        self.X, self.Y = X, Y
        self.ra = np.hypot(X - self.ca[0], Y); self.rvn = np.hypot(X - self.cv[0], Y)
        self.hole_a = self.ra < self.b; self.hole_v = self.rvn < P["rv"]
        self.tissue = ~(self.hole_a | self.hole_v)
        self.pvs = self.hole_a & (self.ra >= a); self.lumen_a = self.ra < a

    # ---- elasticity ----
    def solve_elastic(self):
        """Unit load: u_r = 1/r [m] on the PVS/tissue interface (c = r u_r = 1 m^2)."""
        P = self.P; nx, ny = self.nx, self.ny
        G = P["G"]; lam = 2 * G * P["nu_u"] / (1 - 2 * P["nu_u"])
        # element matrices for a unit square (2D stiffness is size-independent)
        gp = np.array([-1, 1]) / np.sqrt(3) * 0.5 + 0.5
        xi = np.array([[0, 0], [1, 0], [0, 1], [1, 1]], float)          # node order: (i,j),(i+1,j),(i,j+1),(i+1,j+1)
        def dN(s, t):
            return np.array([[-(1 - t), -(1 - s)], [(1 - t), -s], [-t, (1 - s)], [t, s]])
        Kd = np.zeros((8, 8)); bbar = np.zeros(8)
        for s in gp:
            for t in gp:
                d = dN(s, t); B = np.zeros((3, 8))
                B[0, 0::2] = d[:, 0]; B[1, 1::2] = d[:, 1]; B[2, 0::2] = d[:, 1]; B[2, 1::2] = d[:, 0]
                Kd += 0.25 * B.T @ np.diag([2 * G, 2 * G, G]) @ B
                bb = np.zeros(8); bb[0::2] = d[:, 0]; bb[1::2] = d[:, 1]; bbar += 0.25 * bb
        Ke = Kd + lam * np.outer(bbar, bbar)
        self._B = None; self._bbar = bbar; self._lam = lam
        ii, jj = np.nonzero(self.tissue)
        nid = lambda i, j: i * (ny + 1) + j
        en = np.stack([nid(ii, jj), nid(ii + 1, jj), nid(ii, jj + 1), nid(ii + 1, jj + 1)], 1)
        ed = np.empty((len(ii), 8), np.int64); ed[:, 0::2] = 2 * en; ed[:, 1::2] = 2 * en + 1
        rows = np.repeat(ed, 8, axis=1).ravel(); cols = np.tile(ed, (1, 8)).ravel()
        A = sp.coo_matrix((np.tile(Ke.ravel(), len(ii)), (rows, cols)), shape=(2 * (nx + 1) * (ny + 1),) * 2).tocsr()
        used = np.zeros((nx + 1) * (ny + 1), bool); used[en.ravel()] = True
        # Dirichlet ring: tissue nodes that also belong to an arteriole-hole element
        hn = np.zeros((nx + 1, ny + 1), bool)
        ha = self.hole_a
        hn[:-1, :-1] |= ha; hn[1:, :-1] |= ha; hn[:-1, 1:] |= ha; hn[1:, 1:] |= ha
        ring = hn.ravel() & used
        XN, YN = np.meshgrid(self.xn, self.yn, indexing="ij")
        dx = (XN - self.ca[0]).ravel(); dy = YN.ravel(); r2 = dx ** 2 + dy ** 2
        u = np.zeros(2 * (nx + 1) * (ny + 1))
        rid = np.nonzero(ring)[0]
        u[2 * rid] = dx[rid] / r2[rid]; u[2 * rid + 1] = dy[rid] / r2[rid]
        fixed = np.zeros(len(u), bool); fixed[2 * rid] = True; fixed[2 * rid + 1] = True
        un = np.repeat(used, 2); free = un & ~fixed
        rhs = -(A[free][:, fixed] @ u[fixed])
        log("elastic: %d free dof, %d ring nodes" % (free.sum(), len(rid)))
        Aff = A[free][:, free].tocsc()
        u[free] = spla.splu(Aff, permc_spec="MMD_AT_PLUS_A").solve(rhs)
        U = u.reshape(nx + 1, ny + 1, 2)
        self.Un = U
        # area change per unit c: outer boundary (edge-normal flux) and the venule hole (by incompressibility)
        hh = self.h; tz = lambda v: float(np.sum(0.5 * (v[1:] + v[:-1])) * hh)
        self.dA_outer = tz(U[-1, :, 0]) - tz(U[0, :, 0]) + tz(U[:, -1, 1]) - tz(U[:, 0, 1])
        self.dA_art = 2 * np.pi
        self.dA_ven = self.dA_outer - self.dA_art            # negative = venule compressed
        self.A_block = self.nx * self.ny * hh * hh
        # cell-centred fields
        ux, uy = U[..., 0], U[..., 1]
        self.Ux = 0.25 * (ux[:-1, :-1] + ux[1:, :-1] + ux[:-1, 1:] + ux[1:, 1:])
        self.Uy = 0.25 * (uy[:-1, :-1] + uy[1:, :-1] + uy[:-1, 1:] + uy[1:, 1:])
        h = self.h
        exx = 0.5 * (ux[1:, :-1] - ux[:-1, :-1] + ux[1:, 1:] - ux[:-1, 1:]) / h
        eyy = 0.5 * (uy[:-1, 1:] - uy[:-1, :-1] + uy[1:, 1:] - uy[1:, :-1]) / h
        gxy = 0.5 * (ux[:-1, 1:] - ux[:-1, :-1] + ux[1:, 1:] - ux[1:, :-1]) / h \
            + 0.5 * (uy[1:, :-1] - uy[:-1, :-1] + uy[1:, 1:] - uy[:-1, 1:]) / h
        div = exx + eyy
        self.E1 = 0.5 * div + 0.5 * np.sqrt((exx - eyy) ** 2 + gxy ** 2)     # max principal strain per unit c
        self.Div = div
        pu = -lam * div
        pu[~self.tissue] = 0.0
        # light 3x3 smoothing over tissue cells (suppresses Q1-P0 checkerboard)
        from scipy import ndimage as ndi
        m = self.tissue.astype(float)
        self.Pu = np.where(self.tissue, ndi.uniform_filter(pu * m, 5) / np.maximum(ndi.uniform_filter(m, 5), 1e-9), 0.0)
        for f in (self.Ux, self.Uy, self.E1, self.Div): f[~self.tissue] = np.nan
        return self

    @staticmethod
    def _cg(A, b):
        d = A.diagonal(); M = spla.LinearOperator(A.shape, lambda x: x / d)
        try:
            ilu = spla.spilu(A, drop_tol=1e-5, fill_factor=20); M = spla.LinearOperator(A.shape, ilu.solve)
        except Exception as e:
            log("ILU failed, Jacobi:", e)
        x, info = spla.cg(A, b, M=M, rtol=1e-9, maxiter=20000)
        log("cg info", info, "resid", np.linalg.norm(A @ x - b) / np.linalg.norm(b))
        return x

    # ---- scalar (pressure) operators ----
    def _laplacian(self):
        """5-point operator on tissue cells; returns (L, Ba, Bv): L p + Ba*pa + Bv*pv = lap(p) h^2,
        Dirichlet on the arteriole-PVS and venule boundaries, zero-flux on the block edge."""
        nx, ny = self.nx, self.ny
        idx = -np.ones((nx, ny), np.int64); n = int(self.tissue.sum()); idx[self.tissue] = np.arange(n)
        rows, cols, vals = [], [], []
        diag = np.zeros(n); Ba = np.zeros(n); Bv = np.zeros(n)
        ii, jj = np.nonzero(self.tissue); me = idx[ii, jj]
        for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            i2, j2 = ii + di, jj + dj
            inside = (i2 >= 0) & (i2 < nx) & (j2 >= 0) & (j2 < ny)
            i2c, j2c = np.clip(i2, 0, nx - 1), np.clip(j2, 0, ny - 1)
            nb = np.where(inside, idx[i2c, j2c], -1)
            t = nb >= 0
            rows.append(me[t]); cols.append(nb[t]); vals.append(np.ones(t.sum())); diag[me[t]] -= 1
            isa = inside & self.hole_a[i2c, j2c]; isv = inside & self.hole_v[i2c, j2c]
            diag[me[isa | isv]] -= 1; Ba[me[isa]] += 1; Bv[me[isv]] += 1
        L = sp.coo_matrix((np.concatenate(vals + [diag]), (np.concatenate(rows + [np.arange(n)]), np.concatenate(cols + [np.arange(n)]))), shape=(n, n)).tocsc()
        return L, Ba, Bv, idx

    def solve_pressure(self, pv1d):
        """Steady field (unit arteriole-PVS pressure) and one complex field per harmonic."""
        P = self.P
        L, Ba, Bv, idx = self._laplacian(); n = L.shape[0]
        ps = spla.splu((-L).tocsc(), permc_spec="MMD_AT_PLUS_A").solve(Ba)                                   # p = 1 at arteriole PVS, 0 at venule
        self.Ps = np.full((self.nx, self.ny), np.nan); self.Ps[self.tissue] = ps
        Mmod = 2 * P["G"] * (1 - P["nu_d"]) / (1 - 2 * P["nu_d"])    # drained P-wave modulus
        self.c_cons = P["k"] * Mmod / P["mu_f"]
        c0 = P["a"] * pv1d["da"]                                    # c = r u_r amplitude scale (m^2)
        iz = int(np.argmin(np.abs(pv1d["z"] - P["z0"])))
        self.eta0 = pv1d["eta"][:, iz]; self.ppvs_hat = pv1d["p"][:, iz]; self.vpvs_hat = pv1d["v"][:, iz]
        self.s_hat = self.eta0 * W_HAT                              # tissue-load harmonics
        self.c0 = c0
        self.Ph = np.full((NH, self.nx, self.ny), np.nan, complex)
        pu = self.Pu[self.tissue]
        for m in range(NH):
            om = 2 * np.pi * P["f"] * (m + 1)
            D = self.c_cons / (1j * om) / self.h ** 2
            A = (sp.identity(n, format="csc") - D * L).tocsc()
            rhs = pu * c0 * self.s_hat[m] + D * Ba * self.ppvs_hat[m]
            self.Ph[m][self.tissue] = spla.splu(A, permc_spec="MMD_AT_PLUS_A").solve(rhs.astype(complex))
        log("pressure: consolidation coeff %.2e m^2/s, skin depth %.1f um" % (self.c_cons, 1e6 * np.sqrt(2 * self.c_cons / (2 * np.pi * P["f"]))))
        ph = np.linspace(0, 1, 400, endpoint=False)
        s = synth(self.s_hat, ph); self.s_min = float(s.min()); self.s_pp = float(s.max() - s.min())
        self.ph_peak = float(ph[np.argmax(s)])
        ds = np.gradient(s, ph[1] - ph[0]) * P["f"]; self.sdot_max = float(np.abs(ds).max())
        self.dp_static = P["grad_static"] * (P["d"] - self.b - P["rv"])
        return self

    # ---- fields at a phase ----
    def load(self, ph):
        """c(t) = r u_r [m^2], measured from end-diastole."""
        return self.c0 * (synth(self.s_hat, ph) - self.s_min)
    def load_rate(self, ph, e=1e-4):
        return self.c0 * (synth(self.s_hat, ph + e) - synth(self.s_hat, ph - e)) / (2 * e) * self.P["f"]
    def displacement(self, ph):
        c = self.load(ph); return self.Ux * c, self.Uy * c
    def velocity(self, ph):
        c = self.load_rate(ph); return self.Ux * c, self.Uy * c
    def strain(self, ph):
        return np.abs(self.E1) * self.load(ph)
    def p_local(self, ph):
        """Interstitial pressure relative to the instantaneous ICP (Pa): steady + pulsatile."""
        e = np.exp(2j * np.pi * np.arange(1, NH + 1) * ph)
        return self.dp_static * self.Ps + np.real(np.tensordot(e, self.Ph, axes=(0, 0)))
    def p_pvs(self, ph):
        return self.dp_static + float(synth(self.ppvs_hat, ph))
    def v_pvs(self, ph):
        return float(synth(self.vpvs_hat, ph))
    def icp(self, ph):
        return self.P["icp_pulse"] * (waveform(ph) - W_MIN) / (W_MAX - W_MIN)
    def darcy(self, ph):
        p = self.p_local(ph).copy()
        p[self.hole_a] = self.p_pvs(ph); p[self.hole_v] = 0.0
        gx, gy = np.gradient(p, self.h)
        f = -self.P["k"] / self.P["mu_f"]
        qx, qy = f * gx, f * gy
        qx[~self.tissue] = np.nan; qy[~self.tissue] = np.nan
        return qx, qy
    def blood(self, ph, which="art"):
        P = self.P
        v, pi = (P["v_art"], P["pi_art"]) if which == "art" else (P["v_ven"], P["pi_ven"])
        return v * (1 + pi * (waveform(ph) - W_MEAN) / (W_MAX - W_MIN))

# ───────────────────────── vessel numbers ─────────────────────────
def reynolds(v, D, mu, rho=1050.0): return rho * v * D / mu
def womersley(D, f, mu, rho=1050.0): return 0.5 * D * np.sqrt(2 * np.pi * f * rho / mu)

def womersley_profile(alpha, r, ph, pi):
    """u(r,t)/u_mean for a flow waveform mean*(1 + pi*(w-w_mean)/(wmax-wmin)); r in 0..1."""
    r = np.asarray(r, float); out = 2 * (1 - r ** 2) * np.ones_like(np.asarray(ph, float))[..., None]
    for m in range(NH):
        lam = alpha * np.sqrt(m + 1) * np.exp(0.75j * np.pi)
        shape = (1 - jv(0, lam * r) / jv(0, lam)) / (1 - 2 * jv(1, lam) / (lam * jv(0, lam)))
        qn = pi * W_HAT[m] / (W_MAX - W_MIN)
        out = out + np.real(np.multiply.outer(np.exp(2j * np.pi * (m + 1) * np.asarray(ph, float)), qn * shape))
    return out

def build(P, pressure=True):
    S = Section(P); log("grid %d x %d (h = %.2f um)" % (S.nx, S.ny, P["h"] * 1e6))
    pv = pvs_1d(P); S.pv = pv
    S.solve_elastic(); log("elastic done")
    if pressure: S.solve_pressure(pv); log("pressure done")
    return S
