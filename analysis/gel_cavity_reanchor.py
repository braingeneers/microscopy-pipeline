#!/usr/bin/env python3
"""Re-anchored lumen pressure: coupled fit WITHOUT the input sensor, scenarios, export for gel_cavity_core.

    python analysis/gel_cavity_reanchor.py --out OUTDIR fit        # scenarios a/b/c x mean flow 0.03/0.06/0.12 mL/s -> reanchor_fits.pkl
    python analysis/gel_cavity_reanchor.py --out OUTDIR export a   # write reanchor_solution.npz (read by gel_cavity_core, default anchor mode)
    python analysis/gel_cavity_reanchor.py --out OUTDIR figure     # final_reanchor_scenarios.png

Decision implemented (user): midpoint (U-bend) and output sensors are taken as correct; the INPUT sensor has weight exactly 0 (vibration/bubble
contaminated, far upstream).  The pressure at the gel inlet is whatever the coupled model implies when fitted to
  VIDEO (primary): peak gel speed 0.125 mm/s (0.10-0.15) at the port organoid + the organoid motion profile, evaluated where the organoids really
  are (1.5 mm below the gel top, z = ZTOP - 1.5, x midway between the lumens), observed top-down (in-plane x,y) as the base case;
  + MIDPOINT and OUTPUT sensor pulse amplitudes (p-p).
Model: 1D Womersley flow along the whole STL path + distributed gel-lumen compliance from the 3D elastic basis + soft silicone outlet tube
(ID 4 mm, wall 1 mm, E_sil 1.5 MPa; length FITTED because it is unmeasured) with a luer-barb end resistance + lumped inlet-side tubing compliance C_in (FITTED).
Scenarios:  a baseline (both gel lumens 1.8 mm molded; E, C_in free) | b E fixed at 3 kPa (C_in free) | c lumen diameters free 0.4-1.8 mm (E, C_in, D_art, D_ven free).
Mean flow 0.06 mL/s default; 0.03 and 0.12 refit (pulse flow amplitude scales with the mean: peak = 5 x mean).
Input waveform shape is NOT used: the pump flow shape is the measured MIDPOINT beat (GEL_WAVE=midpoint).
"""
from __future__ import annotations
import os, sys, pickle, argparse, re
os.environ["GEL_ANCHOR"] = "sensors3"; os.environ["GEL_WAVE"] = "midpoint"          # fitting only needs the geometry + the midpoint-shape waveform
import numpy as np
from scipy.optimize import least_squares
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gel_cavity_core as C, gel_cavity_elastic as EL, gel_cavity_coupled as CP, gel_cavity_coupled_run as G, gel_cavity_outlet as O
from gel_cavity_core import M, MMHG, SENS, TAP_MID, TAP_OUT, TAP_MEAN, RHO, MU
R_UNIT, C_UNIT = CP.R_UNIT, CP.C_UNIT
LEVEL = os.environ.get("REANCHOR_LEVEL", "h0.3")
DEPTH_BELOW_TOP = 1.5
TUBE = dict(tube=True, Ltube=1.0, Rterm=0.14, **O.TUBES["mid"])        # Ltube is overridden by the fitted value
BND = dict(E=(0.5, 100), Cin=(1e-3, 1e3), Da=(0.4, 1.8), Dv=(0.4, 1.8), Ltube=(0.05, 6.0))
QM_LIST = (0.06, 0.03, 0.12)                                   # mL/s
SHORT = (0.06, 0.15, 0.5, 1.5)                                # starting outlet-tube lengths (m): the length is UNMEASURED (pending) and is fitted
def _inits(base, **kw): return [dict(base, Ltube=l, **kw) for l in SHORT]
SCEN = {"a": dict(label="a  baseline: gel lumens 1.8 mm, E free", names=["E", "Cin", "Ltube"], fixed=dict(Da=1.8, Dv=1.8),
                  init=[dict(E=e, Cin=c, Ltube=l) for e, c in ((3, 3.0), (10, 10.0), (1.5, 1.0)) for l in SHORT]),
        "b": dict(label="b  E fixed 3 kPa, gel lumens 1.8 mm", names=["Cin", "Ltube"], fixed=dict(E=3.0, Da=1.8, Dv=1.8), init=[dict(Cin=c, Ltube=l) for c in (1.0, 3.0, 10.0) for l in SHORT]),
        "c": dict(label="c  lumen diameters free 0.4-1.8 mm, E free", names=["E", "Cin", "Ltube", "Da", "Dv"], fixed={},
                  init=[dict(E=3, Cin=3.0, Ltube=l, Da=d_, Dv=d_) for l in SHORT for d_ in (1.7, 1.0)] + [dict(E=10, Cin=10.0, Ltube=1.0, Da=0.7, Dv=1.2)])}
ST = {}

def setup(out):
    if ST: return
    C.build(out); el, UB = EL.basis(LEVEL, 0.499, out); L = CP.Line(el, UB); G.ST.update(el=el, UB=UB, L=L); ST.update(el=el, UB=UB, L=L, ub={})
    ST["zo"] = M.ZTOP - DEPTH_BELOW_TOP; ST["xc"] = M.XC

def ub_at(dx=0.0, dz=0.0):
    key = (round(dx, 3), round(dz, 3))
    if key not in ST["ub"]:
        yo = -M.YT + np.array(C.S_ORG) * 2 * M.YT; P = np.stack([np.full(4, ST["xc"] + dx), yo, np.full(4, ST["zo"] + dz)], 1)
        ST["ub"][key] = {l: np.stack([ST["el"].at(u.astype(float), P) for u in ST["UB"][l]]) for l in ("art", "ven")}      # [6 knots, 4, 3] m/Pa at E_REF
    return ST["ub"][key]

def proj_matrix(mode):
    """'inplane' top-down (x,y); 'norm3' full 3D; 'tilt<deg><x|y>' camera tilted from vertical about x or y."""
    if mode == "norm3": return np.eye(3)
    if mode == "inplane": return np.diag([1.0, 1.0, 0.0])
    m = re.match(r"tilt(\d+)([xy])", mode); a = np.radians(float(m.group(1))); d = np.array([np.sin(a), 0, np.cos(a)]) if m.group(2) == "x" else np.array([0, np.sin(a), np.cos(a)])
    return np.eye(3) - np.outer(d, d)

def organoid(sol, E, mode="inplane", dx=0.0, dz=0.0):
    """peak speed (mm/s) and p-p displacement (m) of the 4 organoids, as seen in projection `mode`."""
    L = ST["L"]; ub = ub_at(dx, dz); kp = L.knot_pressures(sol)
    ut = (np.einsum("kj,jnc->knc", kp["art"], ub["art"]) + np.einsum("kj,jnc->knc", kp["ven"], ub["ven"])) * (EL.E_REF / E) @ proj_matrix(mode).T
    v = np.gradient(ut, 1 / CP.K / C.F0_PULSE, axis=0)
    return np.linalg.norm(v, axis=2).max(0) * 1e3, np.linalg.norm(ut.max(0) - ut.min(0), axis=1)

def metrics(sol, E, mode="inplane"):
    L = ST["L"]; o = L.observables(sol); sp, up = organoid(sol, E, mode); o.update(speed=sp, upp=up, shape=up / max(up[0], 1e-30)); return o

def solve_d(d, Qm):
    L = ST["L"]; kw = dict(E=d["E"] * 1e3, Da=d.get("Da"), Dv=d.get("Dv"), qscale=Qm / 0.06, Qm=Qm * 1e-6, C_in=d.get("Cin", 0.0) * C_UNIT)
    kw["Zout"] = O.Zout_fn(d["Ltube"], a=2e-3, h=d["h"], Esil=d["Esil"], tand=0.05, Zterm=d["Rterm"] * R_UNIT)
    return L.solve(**kw)

def fit_one(sc, Qm, mode="inplane", fixed_extra=None):
    S = SCEN[sc]; names = S["names"]; fixed = dict(TUBE); fixed.update(S["fixed"]); fixed.update(fixed_extra or {})
    lo = np.log([BND[n][0] for n in names]); hi = np.log([BND[n][1] for n in names])
    par = lambda th: dict(fixed, **{n: float(np.exp(t)) for n, t in zip(names, th)})
    def res(th):
        d = par(th); sol = solve_d(d, Qm); return G.residuals(metrics(sol, d["E"] * 1e3, mode), use_in=False, use_video=S.get("video", True))
    best = None
    for i0 in S["init"]:
        th0 = np.clip(np.log([i0[n] for n in names]), lo + 1e-6, hi - 1e-6)
        r = least_squares(res, th0, bounds=(lo, hi), diff_step=1e-3, max_nfev=80)
        if best is None or r.cost < best.cost: best = r
    d = par(best.x); sol = solve_d(d, Qm); o = metrics(sol, d["E"] * 1e3, mode)
    J = best.jac; dof = max(1, len(best.fun) - len(names)); s2 = 2 * best.cost / dof
    try: sd = np.sqrt(np.diag(np.linalg.inv(J.T @ J) * max(s2, 1e-3)))
    except Exception: sd = np.full(len(names), np.nan)
    return dict(sc=sc, Qm=Qm, d=d, o=o, cost=float(best.cost), resid=best.fun, sd=dict(zip(names, sd)), p=sol["p"], q=sol["q"], sol_meta=dict(names=names))

def dilation(sol, E, D_scale=None):
    """fractional diameter change (relative to each node's own diastolic value) [K, N+1] (compliance and area both scale with D^2: the ratio is unchanged)."""
    L = ST["L"]; pm = sol["p"] - sol["p"].min(0)[None, :]; A0 = np.pi * (C.RL * 1e-3) ** 2
    dA = (L.Cself[None, :] * pm + L.Ccross[None, :] * pm[:, L.mirror]) / (CP.DS * 1e-3) * EL.E_REF / E
    return np.sqrt(np.clip(1 + dA / A0, 0.05, None)) - 1

def derived(fit):
    """numbers for the tables: pulse p-p at the inlet port, gel inlet, along each lumen, midpoint, output (+ residuals), dilation."""
    L = ST["L"]; p = fit["p"] / MMHG; pp = lambda x: float(np.ptp(x)); sol = dict(p=fit["p"]); E = fit["d"]["E"] * 1e3
    inspan = L.inspan; art = L.art; ven = ~L.art
    ia = np.where(inspan & art)[0]; iv = np.where(inspan & ven)[0]
    out = dict(port=pp(p[:, 0]), gel_in=pp(p[:, ia[0]]), art_mid=pp(p[:, ia[len(ia) // 2]]), art_end=pp(p[:, ia[-1]]), ven_start=pp(p[:, iv[0]]), ven_mid=pp(p[:, iv[len(iv) // 2]]), ven_out_end=pp(p[:, iv[-1]]),
               mid=pp(p[:, L.i_mid]), out=pp(p[:, -1]), res_mid=pp(p[:, L.i_mid]) - TAP_MID, res_out=pp(p[:, -1]) - TAP_OUT)
    dil = dilation(dict(p=fit["p"]), E)
    out["dil_art_pp"] = float(np.ptp(dil[:, ia], axis=0).mean()); out["dil_ven_pp"] = float(np.ptp(dil[:, iv], axis=0).mean()); out["dil_art_max"] = float(np.ptp(dil[:, ia], axis=0).max())
    return out

def best_shift(p):
    L = ST["L"]; Kk = CP.K; tm = np.arange(Kk) / Kk / C.F0_PULSE * 1e3; t = SENS["time_ms"]
    mod = {k: p[:, i] / MMHG for k, i in (("midpoint", L.i_mid), ("output", -1))}; meas = {k: np.interp(tm, t, SENS[k + "_mean"]) for k in mod}
    sc = [sum(np.dot(np.roll(mod[k] - mod[k].mean(), s) , meas[k] - meas[k].mean()) for k in mod) for s in range(Kk)]
    b = int(np.argmax(sc)); rms = {k: float(np.sqrt(np.mean((np.roll(mod[k] - mod[k].mean(), b) - (meas[k] - meas[k].mean())) ** 2))) for k in mod}
    return b, rms, {k: np.roll(mod[k] - mod[k].mean(), b) + TAP_MEAN[k] for k in mod}

def run_fit(out, only=None):
    setup(out); fn = os.path.join(out, "reanchor_fits.pkl"); R = pickle.load(open(fn, "rb")) if (only and os.path.exists(fn)) else {}
    for sc in (only or SCEN):
        for Qm in QM_LIST:
            r = fit_one(sc, Qm); r["der"] = derived(r); b, rms, _ = best_shift(r["p"]); r["shift"] = b; r["wave_rms"] = rms; R[(sc, Qm)] = r
            o = r["o"]; print("%s Qm=%.2f cost %.3f  E %.2f  Cin %.2f Da %.2f Dv %.2f | port %.2f gel_in %.2f mid %.2f (SENS %.2f) out %.2f (%.2f) | speed %.3f shape %s | dil art %.1f%% | wave rms mid %.3f out %.3f"
                  % (sc, Qm, r["cost"], r["d"]["E"], r["d"].get("Cin", 0), r["d"].get("Da", 1.8), r["d"].get("Dv", 1.8), r["der"]["port"], r["der"]["gel_in"], r["der"]["mid"], TAP_MID, r["der"]["out"], TAP_OUT,
                     o["speed"][0], np.round(o["shape"], 2), 100 * r["der"]["dil_art_pp"], rms["midpoint"], rms["output"]), flush=True)
    pickle.dump(R, open(os.path.join(out, "reanchor_fits.pkl"), "wb")); return R

# ───────────────────────── export to the core ─────────────────────────
def export(out, key="a", Qm=0.06):
    setup(out); R = pickle.load(open(os.path.join(out, "reanchor_fits.pkl"), "rb")); r = R[(key, Qm)]; L = ST["L"]; d = r["d"]; E = d["E"] * 1e3
    b, rms, _ = best_shift(r["p"]); N = L.N
    # effective diameters (segments -> nodes) and DC viscous drop to the outlet (computed, Poiseuille, mean flow only)
    Dseg = L.D.copy(); ga = L.gel_seg & L.art_seg; gv = L.gel_seg & ~L.art_seg; Dseg[ga] = d["Da"] * 1e-3; Dseg[gv] = d["Dv"] * 1e-3
    Dnode = np.interp(L.s, (L.s[:-1] + L.s[1:]) / 2, Dseg) * 1e3
    Rseg = 8 * MU / (np.pi * (Dseg / 2) ** 4) * L.ds; vseg = Rseg * Qm * 1e-6 / MMHG; visc = np.r_[np.cumsum(vseg[::-1])[::-1], 0.0]       # mmHg from node to outlet
    im = L.i_mid; pm_, po_ = TAP_MEAN["midpoint"], TAP_MEAN["output"]
    pbar = np.where(L.art, pm_ + (visc - visc[im]), po_ + (pm_ - po_) * visc / visc[im])
    posc = r["p"] / MMHG; posc = posc - posc.mean(0)[None, :]
    p = np.roll(posc, b, axis=0) + pbar[None, :]; q = np.roll(r["q"], b, axis=0); dil = np.roll(dilation(dict(p=r["p"]), E), b, axis=0)
    meta = dict(name=SCEN[key]["label"], key=key, E=E, Qm=Qm * 1e-6, d=d, shift=b, p_top_note="media head set in the core (GEL_PTOP, default 0.26 mmHg)",
                static="midpoint/output sensor means on the venous side; arterial = midpoint mean + computed Poiseuille drop (NOT measured)", level=LEVEL,
                organoid_z=ST["zo"], obs_mode="inplane")
    fn = os.path.join(out, "reanchor_solution.npz"); np.savez_compressed(fn, s=L.s, p=p, q=q, dil=dil, D=Dnode, visc=visc, pbar=pbar, meta=np.array(meta, dtype=object)); print("wrote", fn, "scenario", key, "Qm", Qm, "E %.2f kPa" % d["E"])

# ───────────────────────── figure ─────────────────────────
def figure(out, ref="b"):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt, textwrap
    setup(out); R = pickle.load(open(os.path.join(out, "reanchor_fits.pkl"), "rb")); L = ST["L"]; LA, LB = M.seg_bounds["LA"], M.seg_bounds["LB"]
    COL = {"a": "#d94801", "b": "#08519c", "c": "#238b45"}; sd = lambda r: dict(p=r["p"])
    fig = plt.figure(figsize=(21, 12.8), facecolor="white"); gs = fig.add_gridspec(2, 3, left=0.05, right=0.985, top=0.855, bottom=0.07, wspace=0.26, hspace=0.34)
    ax = fig.add_subplot(gs[0, 0])
    for m in (L.gel_seg & L.art_seg, L.gel_seg & ~L.art_seg):
        ss = L.s[:-1][m]; ax.axvspan(ss[0], ss[-1] + CP.DS, color="#c6dbef", alpha=0.5, lw=0)
    for sc in "abc":
        for Qm, ls, lw in ((0.06, "-", 2.4), (0.03, ":", 1.2), (0.12, "--", 1.2)):
            r = R[(sc, Qm)]; ax.plot(L.s, np.ptp(r["p"], 0) / MMHG, color=COL[sc], ls=ls, lw=lw, label=("%s, 0.06 mL/s" % SCEN[sc]["label"][:60]) if Qm == 0.06 else None)
    ax.plot([], [], color="0.3", ls=":", label="same, mean flow 0.03 mL/s"); ax.plot([], [], color="0.3", ls="--", label="same, mean flow 0.12 mL/s")
    ax.plot([LA + LB / 2], [TAP_MID], "o", color="k", ms=9, label="SENSOR midpoint (anchor)"); ax.plot([M.S_TOT - 0.5], [TAP_OUT], "s", color="k", ms=9, label="SENSOR output (anchor)")
    ax.plot([0], [C.TAP_IN], "v", color="0.65", mfc="white", ms=9, label="SENSOR input %.1f: NOT USED (off scale)" % C.TAP_IN)
    ax.set_ylim(0, 7); ax.set_xlabel("path length s from the inlet port (mm); blue = gel-lumen spans"); ax.set_ylabel("pulse p-p (mmHg)"); ax.grid(alpha=0.3); ax.legend(fontsize=7, loc="upper right")
    ax.set_title("A  Implied pulse along the flow path (input weight 0)", loc="left", fontsize=10.5)
    ax = fig.add_subplot(gs[0, 1]); r = R[(ref, 0.06)]; b, rms, mod = best_shift(r["p"]); t = SENS["time_ms"]; tm = np.arange(CP.K) / CP.K / C.F0_PULSE * 1e3
    for k, col in (("midpoint", "#238b45"), ("output", "#a63603")):
        ax.fill_between(t, SENS[k + "_mean"] - SENS[k + "_sd"], SENS[k + "_mean"] + SENS[k + "_sd"], color=col, alpha=0.1, lw=0); ax.plot(t, SENS[k + "_mean"], color=col, lw=1.6, label="SENSOR %s (±SD)" % k)
        ax.plot(tm, mod[k], color=col, ls="--", lw=2.2, label="model %s (scenario %s): p-p residual %+.2f, waveform rms %.2f mmHg" % (k, ref, np.ptp(mod[k]) - np.ptp(SENS[k + "_mean"]), rms[k]))
    ax.set_xlabel("time in cycle (ms; model shifted by one common offset %.0f ms)" % (best_shift(r["p"])[0] / CP.K / C.F0_PULSE * 1e3)); ax.set_ylabel("pressure (mmHg gauge)"); ax.legend(fontsize=7.5); ax.grid(alpha=0.3)
    ax.set_title("B  Reference solution vs the two anchor waveforms", loc="left", fontsize=10.5)
    ax = fig.add_subplot(gs[0, 2]); ia = L.inspan & L.art; iv = L.inspan & ~L.art
    for sc in "abc":
        r = R[(sc, 0.06)]; dl = np.ptp(dilation(sd(r), r["d"]["E"] * 1e3), 0) * 100
        ax.plot(L.y[ia], dl[ia], color=COL[sc], lw=2, label="%s arterial (E %.2f kPa)" % (sc, r["d"]["E"])); ax.plot(L.y[iv], dl[iv], color=COL[sc], lw=1.6, ls="--", label="%s venous" % sc)
    ax.axhline(1.3, color="k", lw=1); ax.text(-10.5, 1.5, "video: lumen dilation ~1.3 % (focus/depth unknown)", fontsize=8); ax.set_yscale("log"); ax.set_ylim(0.3, 40)
    ax.set_xlabel("position along the gel span y (mm); +y = inlet-port end of each lumen"); ax.set_ylabel("lumen diameter change p-p (%)"); ax.legend(fontsize=7.5, ncol=2); ax.grid(alpha=0.3, which="both")
    ax.set_title("C  Gel-lumen dilation", loc="left", fontsize=10.5)
    ax = fig.add_subplot(gs[1, 0]); x = np.arange(4); ax.plot(x, G.V_SHAPE, "ks", ms=9, label="VIDEO pooled profile"); ax.plot(x, [1, 1.481, 0.447, 0.243], "k^", mfc="white", ms=9, label="VIDEO clean rep 2")
    for j, sc in enumerate("abc"): ax.plot(x + 0.07 * (j + 1), R[(sc, 0.06)]["o"]["shape"], "o", color=COL[sc], ms=8, label="model %s: speed at port organoid %.3f mm/s" % (sc, R[(sc, 0.06)]["o"]["speed"][0]))
    ax.set_xticks(x); ax.set_xticklabels(["o1 (port)", "o2", "o3", "o4 (U-bend)"]); ax.set_ylabel("organoid motion / port organoid (top-down in-plane)"); ax.set_ylim(0, 1.8); ax.grid(alpha=0.3); ax.legend(fontsize=7.5)
    ax.set_title("D  Organoid motion profile at z = %.1f mm (1.5 mm below the gel top)  [video port speed 0.10-0.15 mm/s]" % ST["zo"], loc="left", fontsize=10)
    ax = fig.add_subplot(gs[1, 1]); rr = R[(ref, 0.06)]; Eref = rr["d"]["E"] * 1e3; items = []
    for md, nm in (("inplane", "in-plane (base)"), ("tilt20x", "tilt 20 x"), ("tilt20y", "tilt 20 y"), ("tilt40x", "tilt 40 x"), ("tilt40y", "tilt 40 y"), ("norm3", "full 3D")): items.append((nm, organoid(sd(rr), Eref, md)[0][0]))
    for nm, kw in (("lat -0.25 mm", dict(dx=-0.25)), ("lat +0.25 mm", dict(dx=0.25)), ("lat +0.5 mm", dict(dx=0.5)), ("depth -0.5 mm", dict(dz=-0.5)), ("depth +0.5 mm", dict(dz=0.5))): items.append((nm + " (in-pl.)", organoid(sd(rr), Eref, "inplane", **kw)[0][0]))
    yy = np.arange(len(items))[::-1]; ax.barh(yy, [v for _, v in items], color=["#08519c"] + ["#6baed6"] * 5 + ["#bdbdbd"] * 5); ax.axvspan(0.10, 0.15, color="#fdae6b", alpha=0.6); ax.set_xscale("log")
    ax.set_yticks(yy); ax.set_yticklabels([n for n, _ in items], fontsize=8); ax.set_xlabel("model peak speed at the port organoid (mm/s), E = %.1f kPa; orange band = video 0.10-0.15" % (Eref / 1e3)); ax.grid(alpha=0.3, which="both", axis="x")
    for yv, (n, v) in zip(yy, items): ax.text(v * 1.05, yv, "%.3f  (E for match %.1f kPa)" % (v, Eref / 1e3 * v / 0.125 / 1e0 / 1.0), va="center", fontsize=7)
    ax.set_title("E  How the video constraint depends on the unknown view geometry", loc="left", fontsize=10.5)
    ax = fig.add_subplot(gs[1, 2]); ax.axis("off"); ax.set_title("F  Fits (video primary + midpoint + output; input weight 0)", loc="left", fontsize=10.5)
    rows = ["%-2s %-4s %5s %4s %5s %4s %-9s|%4s %5s %4s %4s|%5s %5s" % ("sc", "Qm", "cost", "E", "Cin", "L", "Da/Dv", "port", "gelin", "mid", "out", "vport", "dil%")]
    for sc in "abc":
        for Qm in QM_LIST:
            r = R[(sc, Qm)]; d = r["d"]; q = r["der"]; rows.append("%-2s %-4.2f %5.2f %4.2f %5.1f %4.2f %.2f/%.2f |%4.2f %5.2f %4.2f %4.2f|%5.3f %5.1f" % (sc, Qm, r["cost"], d["E"], d.get("Cin", 0), d["Ltube"], d.get("Da", 1.8), d.get("Dv", 1.8), q["port"], q["gel_in"], q["mid"], q["out"], r["o"]["speed"][0], 100 * q["dil_art_pp"]))
    foot = ["Qm = mean flow (mL/s); E kPa; Cin = inlet-side tubing compliance (uL/mmHg); L = fitted outlet tube length (m). port / gelin / mid / out = pulse p-p (mmHg) at the inlet port, gel inlet, midpoint (SENSOR %.2f), output (SENSOR %.2f). vport = port-organoid peak speed, top-down (video 0.10-0.15 mm/s); dil = mean arterial lumen dilation p-p (%%)." % (TAP_MID, TAP_OUT), "Scenario %s is used for the figures (see reanchor_summary.md)." % ref]
    rows += [""] + [l for t_ in foot for l in textwrap.wrap(t_, 78)]
    ax.text(0.0, 1.0, "\n".join(rows), va="top", family="DejaVu Sans Mono", fontsize=7.0, linespacing=1.4)
    fig.text(0.01, 0.985, "Re-anchored pressure: coupled fit without the input sensor — three scenarios and the mean-flow uncertainty", fontsize=16, weight="bold", va="top")
    fig.text(0.01, 0.945, textwrap.fill("FITTED to VIDEO (primary: peak speed 0.125 mm/s and profile at the organoids, 1.5 mm below the gel top, observed top-down), SENSOR midpoint and output pulse amplitudes; the INPUT sensor has weight exactly 0. "
             "Scenarios: a baseline (gel lumens 1.8 mm, E free); b E fixed 3 kPa; c lumen diameters free 0.4-1.8 mm.  Mean flow 0.06 mL/s (default), 0.03 and 0.12 refitted (peak = 5 x mean). "
             "ASSUMED: soft silicone outlet tube (ID 4 mm, wall 1 mm, E 1.5 MPa; length fitted, unmeasured), pump flow shape = measured MIDPOINT pulse, linear gel, organoid lateral position midway (+-0.25 mm), view geometry. COMPUTED: STL bores, gel compliance (3D FE %s)." % LEVEL, 235), fontsize=9, va="top", color="0.25", linespacing=1.4)
    fig.savefig(os.path.join(out, "final_reanchor_scenarios.png"), dpi=100); print("wrote final_reanchor_scenarios.png")

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="."); ap.add_argument("what"); ap.add_argument("key", nargs="?", default="a"); ap.add_argument("--qm", type=float, default=0.06); a = ap.parse_args()
    if a.what == "fit": run_fit(a.out, a.key.split(",") if a.key != "a" else None)
    elif a.what == "export": export(a.out, a.key, a.qm)
    elif a.what == "figure": figure(a.out, a.key if a.key in SCEN else "b")
