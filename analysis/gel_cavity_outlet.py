#!/usr/bin/env python3
"""Outlet-line (soft silicone return tube) model + refit of the coupled model.   python gel_cavity_outlet.py OUT

Tube: uniform thick-walled elastic tube, ID 2a, wall h, modulus E_sil (loss tangent tand), as a transmission line with the
Womersley series impedance and shunt compliance C' = dA/dp (Lame, nu=0.5, ends free to the line) -> Z_in = Z0 tanh(gamma L) for a
terminated end (reservoir at fixed pressure; Z_term = 0).  Mean (DC) resistance 8 mu L/(pi a^4); hydrostatic offset is added separately.
Labels: PREDICTED (STL bores, gel E, tube law), ASSUMED (tube E, wall, L, Q), FITTED (L, gel D, E, qscale ...).
"""
import os, sys, pickle, numpy as np
from scipy.optimize import least_squares
from scipy.special import jv
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gel_cavity_core as C, gel_cavity_elastic as EL, gel_cavity_coupled as CP, gel_cavity_coupled_run as G
from gel_cavity_core import M, MMHG, RHO, MU, SENS, TAP_IN, TAP_MID, TAP_OUT, TAP_MEAN
R_UNIT, C_UNIT = CP.R_UNIT, CP.C_UNIT
OUT = sys.argv[1] if len(sys.argv) > 1 else "."
GAMMA_ST = 0.0

def tube_cprime(a=2e-3, h=1.0e-3, Esil=1.5e6, nu=0.5):
    b = a + h; return 2 * np.pi * a * a / Esil * ((b * b + a * a) / (b * b - a * a) + nu)      # m^2/Pa  (= m^3/Pa per m)

def tube_Zin(w, L, a=2e-3, h=1.0e-3, Esil=1.5e6, tand=0.05, Zterm=0.0):
    if L <= 0: return Zterm
    A = np.pi * a * a
    if w == 0: return 8 * MU * L / (np.pi * a ** 4) + Zterm
    z = a * np.sqrt(w * RHO / MU) * np.exp(0.75j * np.pi); F = 2 * jv(1, z) / (z * jv(0, z))
    Zs = 1j * w * RHO / A / (1 - F)                                  # per metre
    Yp = 1j * w * tube_cprime(a, h, Esil) * (1 - 1j * tand)         # per metre (viscoelastic: C' complex)
    g = np.sqrt(Zs * Yp); Z0 = np.sqrt(Zs / Yp); t = np.tanh(g * L)
    return Z0 * (Zterm + Z0 * t) / (Z0 + Zterm * t)

def Zout_fn(L, **kw): return lambda w: tube_Zin(w, L, **kw)

setup_done = False
def get_line():
    G.setup(OUT); return G.ST["L"]

def resid(o, use_in=True, w_in=0.2):
    return G.residuals(o, use_in=use_in, w_in=w_in)

def fit(names, init, bounds, fixed, L=None, E=None):
    """generic least-squares fit; names subset of E, Ltube, Da, Dv, qs, Cin, Cx, Rart, Rven, Rout. log-parameters."""
    L = L or get_line(); lo = np.log([bounds[n][0] for n in names]); hi = np.log([bounds[n][1] for n in names])
    def par(th):
        d = dict(fixed); d.update({n: float(np.exp(t)) for n, t in zip(names, th)}); return d
    def solve(d):
        kw = dict(E=d["E"] * 1e3, Da=d.get("Da"), Dv=d.get("Dv"), qscale=d.get("qs", 1.0), C_in=d.get("Cin", 0.0) * C_UNIT, C_x=d.get("Cx", 0.0) * C_UNIT,
                  R_art=d.get("Rart", 0.0) * R_UNIT, R_ven=d.get("Rven", 0.0) * R_UNIT, Qm=d.get("Qm"))
        if d.get("Ltube", 0) > 0 or d.get("tube", False):
            kw["Zout"] = Zout_fn(d.get("Ltube", 0.0), a=d.get("a", 2e-3), h=d.get("h", 1e-3), Esil=d.get("Esil", 1.5e6), tand=d.get("tand", 0.05), Zterm=d.get("Rterm", 0.0) * R_UNIT)
        else: kw["R_out"] = d.get("Rout", 0.0) * R_UNIT
        return L.solve(**kw)
    def res(th):
        d = par(th); sol = solve(d); o = G.metrics(sol, d["E"] * 1e3); return resid(o)
    best = None
    for i0 in init:
        th0 = np.clip(np.log([i0[n] for n in names]), lo + 1e-6, hi - 1e-6)
        r = least_squares(res, th0, bounds=(lo, hi), diff_step=1e-3, max_nfev=60)
        if best is None or r.cost < best.cost: best = r
    d = par(best.x); sol = solve(d); o = G.metrics(sol, d["E"] * 1e3)
    # parameter uncertainty (Gauss-Newton, log-space): 1-sigma factor
    J = best.jac; dof = max(1, len(best.fun) - len(names)); s2 = 2 * best.cost / dof
    try: cov = np.linalg.inv(J.T @ J) * max(s2, 1e-3); sd = np.sqrt(np.diag(cov))
    except Exception: sd = np.full(len(names), np.nan)
    return d, sol, o, float(best.cost), dict(zip(names, sd)), best.fun

BND = dict(E=(1, 60), Ltube=(0.01, 6), Rart=(1e-3, 500), Rven=(1e-3, 500), Rout=(1e-3, 500), Cx=(1e-3, 1e3), Cin=(1e-3, 1e3), Da=(0.4, 1.8), Dv=(0.4, 1.8), qs=(0.3, 4.0))
TUBES = {"soft": dict(h=0.8e-3, Esil=1.0e6), "mid": dict(h=1.0e-3, Esil=1.5e6), "stiff": dict(h=1.6e-3, Esil=3.0e6)}
def experiments():
    ex = {}
    ex["lumped"] = (["E", "Rart", "Rven", "Rout", "Cx"], [dict(E=3, Rart=1, Rven=2, Rout=2, Cx=3), dict(E=6, Rart=2.5, Rven=0.5, Rout=5, Cx=0.3)], {})
    ex["lumpedD"] = (["E", "Da", "Dv", "Rout", "Cx"], [dict(E=3, Da=1.5, Dv=1.5, Rout=2, Cx=3), dict(E=6, Da=1.0, Dv=1.2, Rout=5, Cx=0.3)], {})
    for tn, tv in TUBES.items():
        for Lt0 in (0.3, 1.5):
            pass
        ex["tubeR_" + tn] = (["E", "Ltube", "Rart", "Rven"], [dict(E=3, Ltube=l, Rart=1, Rven=1) for l in (0.3, 1.5)], dict(tube=True, **tv))
        ex["tubeD_" + tn] = (["E", "Ltube", "Da", "Dv"], [dict(E=3, Ltube=l, Da=1.5, Dv=1.5) for l in (0.3, 1.5)], dict(tube=True, **tv))
    ex["tubeDq_mid"] = (["E", "Ltube", "Da", "Dv", "qs"], [dict(E=3, Ltube=l, Da=1.5, Dv=1.5, qs=1.0) for l in (0.3, 1.5)], dict(tube=True, **TUBES["mid"]))
    ex["tubeDin_mid"] = (["E", "Ltube", "Da", "Dv", "Cin"], [dict(E=3, Ltube=l, Da=1.5, Dv=1.5, Cin=c) for l in (0.3, 1.5) for c in (1.0, 10.0)], dict(tube=True, **TUBES["mid"]))
    ex["tubeD_noin_E3"] = (["Ltube", "Da", "Dv"], [dict(Ltube=l, Da=1.5, Dv=1.5) for l in (0.3, 1.5)], dict(tube=True, E=3.0, **TUBES["mid"]))
    # profile in tube length (luer-barb end restriction Rterm = 0.14 mmHg s/mL ESTIMATE: ~2.4 mm bore x 15 mm), and Q scan
    for Lt in (0.1, 0.3, 0.6, 1.0, 1.5, 2.5, 4.0):
        ex["prof_%g" % Lt] = (["E", "Da", "Dv"], [dict(E=3, Da=1.5, Dv=1.5), dict(E=5, Da=1.0, Dv=1.0)], dict(tube=True, Ltube=Lt, Rterm=0.14, **TUBES["mid"]))
        ex["profC_%g" % Lt] = (["E", "Da", "Dv", "Cin"], [dict(E=3, Da=1.5, Dv=1.5, Cin=3.0), dict(E=5, Da=1.0, Dv=1.0, Cin=10.0)], dict(tube=True, Ltube=Lt, Rterm=0.14, **TUBES["mid"]))
    for q in (0.33, 0.67, 1.67, 3.33):
        ex["qs_%g" % q] = (["E", "Ltube", "Da", "Dv"], [dict(E=3, Ltube=l, Da=1.5, Dv=1.5) for l in (0.3, 1.5)], dict(tube=True, Rterm=0.14, qs=q, **TUBES["mid"]))
    return ex
if __name__ == "__main__":
    key = sys.argv[2]; names, init, fixed = experiments()[key]; fixed = dict(fixed)
    if "E" not in names: pass
    else: fixed.setdefault("E", 3.0)
    d, sol, o, c, sd, r = fit(names, init, BND, fixed)
    L = get_line(); dil, V = G.dil_vol(sol, d["E"] * 1e3)
    pickle.dump(dict(key=key, d=d, o=o, cost=c, sd=sd, resid=r, dil=dil, V=V, p=sol["p"], q=sol["q"]), open(os.path.join(OUT, "outlet_fit_%s.pkl" % key), "wb"))
    print(key, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in d.items()}, "cost %.3f" % c, "in %.2f mid %.2f out %.2f speed %.3f shape %s dil_pp %.1f%% V %.2f uL" % (o["amp_in"], o["amp_mid"], o["amp_out"], o["speed"][0], np.round(o["shape"], 2), 100 * dil, V), "sd(log)", {k: round(float(v), 2) for k, v in sd.items()})
