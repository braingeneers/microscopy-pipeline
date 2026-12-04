#!/usr/bin/env python3
"""Checks, fits and the figure for the reduced coupled model (gel_cavity_coupled.py).

    python analysis/gel_cavity_coupled_run.py --out OUTDIR [checks fit figure]

Priority (user): the imaged gel motion (VIDEO) is the primary constraint; the pressure taps are SENSOR-ESTIMATES
(midpoint and output reliable; input suspected vibration-contaminated -> weak weight, its model value is reported as the 'implied input').
Labels: PREDICTED (computed from STL bores + E), VIDEO (imaging), SENSOR (taps), FITTED (adjusted to the data), ASSUMED.
"""
from __future__ import annotations
import argparse, os, sys, json
import numpy as np
from scipy.optimize import least_squares
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gel_cavity_core as C
import gel_cavity_elastic as EL
import gel_cavity_coupled as CP
from gel_cavity_core import M, MMHG, SENS, TAP_IN, TAP_MID, TAP_OUT
R_UNIT, C_UNIT = CP.R_UNIT, CP.C_UNIT
V_SPEED = 0.125                                        # mm/s, imaged peak gel speed at the port organoid (0.10-0.15)
V_SHAPE = np.array([1.0, 1.17, 0.54, 0.40])            # imaged per-organoid amplitude, pooled (SNR-weighted); rep2: 1, 1.48, .45, .24
ST = {}

def setup(out):
    if ST: return
    C.build(out); el, UB = EL.basis(0.4, 0.499, out); L = CP.Line(el, UB); ST.update(el=el, UB=UB, L=L)
    yo = -M.YT + np.array(C.S_ORG) * 2 * M.YT; P = np.stack([np.full(4, M.XC), yo, np.full(4, 5.5)], 1)
    ST["ub"] = {l: np.stack([el.at(u.astype(float), P) for u in UB[l]]) for l in UB}        # [6 knots, 4 organoids, 3]

def organoid(sol, E):
    L = ST["L"]; kp = L.knot_pressures(sol); ut = (np.einsum("kj,jnc->knc", kp["art"], ST["ub"]["art"]) + np.einsum("kj,jnc->knc", kp["ven"], ST["ub"]["ven"])) * (EL.E_REF / E)
    v = np.gradient(ut, 1 / CP.K / C.F0_PULSE, axis=0); return np.linalg.norm(v, axis=2).max(0) * 1e3, np.linalg.norm(ut.max(0) - ut.min(0), axis=1)     # mm/s, m

def pp(x): return float(np.ptp(x))

def metrics(sol, E):
    L = ST["L"]; o = L.observables(sol); sp, up = organoid(sol, E); o.update(speed=sp, upp=up, shape=up / up[0]); return o

def residuals(o, w_video=3.0, w_sens=2.0, w_in=0.2, use_video=True, use_in=True):
    r = []
    if use_video: r += [w_video * (o["speed"][0] / V_SPEED - 1)] + [1.5 * (o["shape"][i] / V_SHAPE[i] - 1) for i in (1, 2, 3)]
    r += [w_sens * (o["amp_mid"] / TAP_MID - 1), w_sens * (o["amp_out"] / TAP_OUT - 1)]
    if use_in: r += [w_in * (o["amp_in"] / TAP_IN - 1)]
    return np.array(r)

def fit(E=None, free=("R_art", "R_ven", "R_out", "C_x"), fixed=None, use_video=True, use_in=True, starts=None):
    """E=None -> E is a free parameter.  Returns (params, sol, metrics, cost)."""
    L = ST["L"]; fixed = fixed or {}; names = (["E"] if E is None else []) + list(free)
    lo = dict(E=np.log(1e3), R_art=-9, R_ven=-9, R_out=-9, C_x=-9, C_out=-9); hi = dict(E=np.log(60e3), R_art=6, R_ven=6, R_out=5, C_x=9, C_out=9)
    def par(th):
        d = dict(R_art=0.0, R_ven=0.0, R_out=0.0, C_x=0.0, C_out=0.0, E=E)
        for n, t in zip(names, th): d[n] = np.exp(t) if n == "E" else np.exp(t) * (C_UNIT if n in ("C_x", "C_out") else R_UNIT)
        d.update(fixed); return d
    def res(th):
        p = par(th); o = metrics(L.solve(**p), p["E"]); return residuals(o, use_video=use_video, use_in=use_in)
    best = None
    inits = starts or [dict(E=np.log(3e3), R_art=1.0, R_ven=-2.0, R_out=0.5, C_x=-3.0), dict(E=np.log(12e3), R_art=-1.0, R_ven=0.0, R_out=-1.0, C_x=1.0), dict(E=np.log(6e3), R_art=2.5, R_ven=-3.0, R_out=1.5, C_x=-1.0), dict(E=np.log(20e3), R_art=0.0, R_ven=-1.0, R_out=2.0, C_x=3.0)]
    for i0 in inits:
        th0 = np.array([i0[n] for n in names]); b = (np.array([lo[n] for n in names]), np.array([hi[n] for n in names]))
        r = least_squares(res, np.clip(th0, b[0] + 1e-6, b[1] - 1e-6), bounds=b, x_scale=1.0, diff_step=1e-3)
        if best is None or r.cost < best.cost: best = r
    p = par(best.x); sol = L.solve(**p); o = metrics(sol, p["E"]); return p, sol, o, float(best.cost)

def describe(p, o):
    return "E %.1f kPa | R_art %.2f R_ven %.2f R_out %.2f mmHg·s/mL | C_x %.3f C_out %.3f uL/mmHg | in %.2f mid %.2f out %.2f mmHg p-p | speed(port) %.3f mm/s shape %s | lag mid %.0f out %.0f deg" % (
        p["E"] / 1e3, p["R_art"] / R_UNIT, p["R_ven"] / R_UNIT, p["R_out"] / R_UNIT, p["C_x"] / C_UNIT, p["C_out"] / C_UNIT, o["amp_in"], o["amp_mid"], o["amp_out"], o["speed"][0], np.round(o["shape"], 2), o["lag_mid_deg"], o["lag_out_deg"])

def checks():
    L = ST["L"]; s = L.solve(gel=False); q = s["q"]
    print("CHECK rigid limit: max|Q(s,t)-Qin(t)|/Qmean = %.1e (mass conserved);  DC drop %.4f vs core Poiseuille %.4f mmHg" % (np.abs(q - q[:, :1]).max() / C.Q_MEAN, (s["Pc"][0, 0] - s["Pc"][0, -1]).real / MMHG, M.s_v0[0]))
    a = L.D / 2; w = 2 * np.pi * 1e-3; z = L.zseries(w); print("CHECK Womersley: w->0 Re Z/Z_Poiseuille-1 = %.1e, Im Z/(inertance 4 rho w/(3 pi a^2))-1 = %.1e" % (np.abs(z.real / (8 * CP.MU / (np.pi * a ** 4)) - 1).max(), np.abs(z.imag / (w * 4 * C.RHO / (3 * np.pi * a ** 2)) - 1).max()))
    N = L.N; kw = dict(E=12.5e3, C_x=0.05 * C_UNIT, R_out=3 * R_UNIT, C_out=0.1 * C_UNIT); s = L.solve(**kw); sc = EL.E_REF / kw["E"]; Pc = s["Pc"]; w = 2 * np.pi * np.arange(CP.NH + 1) * C.F0_PULSE
    Cl = np.zeros(N + 1); Cl[L.i_mid] = kw["C_x"]; Vc = (L.Cself * sc + Cl)[None, :] * Pc + L.Ccross[None, :] * sc * Pc[:, L.mirror]; Qc = s["Qc"]
    print("CHECK mass (Qin-Qout = dV/dt, all harmonics): residual/|Qin| = %.1e" % (np.abs(Qc[:, -1] - Qc[:, 0] + 1j * w * Vc[:, 1:N].sum(1)).max() / np.abs(Qc[:, 0]).max()))
    kw = dict(E=12.5e3, R_out=3 * R_UNIT, C_x=0.05 * C_UNIT); f = lambda o: (o["amp_in"], o["amp_mid"], o["amp_out"])
    for ds in (1.0, 0.5, 0.25): CP.DS = ds; LL = CP.Line(ST["el"], ST["UB"]); print("CHECK DS=%.2f mm: in/mid/out p-p %.3f %.3f %.3f" % ((ds,) + f(LL.observables(LL.solve(**kw)))))
    CP.DS = 0.5
    for nh in (6, 12, 24): CP.NH = nh; print("CHECK NH=%d: in/mid/out p-p %.3f %.3f %.3f" % ((nh,) + f(L.observables(L.solve(**kw)))))
    CP.NH = 12

def run_all():
    L = ST["L"]; R = {}
    R["gel_only"] = {}
    for E in (1e3, 3e3, 10e3):
        for nm, Ro in (("open", 0.0), ("Rout5", 5.0)):
            sol = L.solve(E=E, R_out=Ro * R_UNIT); R["gel_only"][(E, nm)] = (sol, metrics(sol, E))
    R["rigid"] = L.solve(gel=False)
    R["sens3"] = fit(E=3e3, use_video=False, use_in=True)
    R["sens12"] = fit(E=12.5e3, use_video=False, use_in=True)
    R["vid_free"] = fit(E=None)
    R["vid_E3"] = fit(E=3e3)
    R["vid_E3_noX"] = fit(E=3e3, free=("R_art", "R_ven", "R_out"))
    R["sweep"] = {}
    for Ro in (0.0, 1.0, 3.0, 10.0, 30.0):
        R["sweep"][Ro] = fit(E=None, free=("R_art", "R_ven", "C_x"), fixed=dict(R_out=Ro * R_UNIT))
    return R

def dil_vol(sol, E):
    """mean arterial-lumen dilation p-p (fraction of diameter) over the gel span and stored volume p-p (uL: gel lumens + lumped C_x)."""
    L = ST["L"]; p = sol["p"]; sc = EL.E_REF / E; A0 = np.pi * (C.RL * 1e-3) ** 2
    dA = (L.Cself[None, :] * p + L.Ccross[None, :] * p[:, L.mirror]) * sc / (CP.DS * 1e-3)
    m = L.inspan & L.art; d = dA[:, m] / (2 * A0); dil = np.ptp(d, axis=0).mean()
    V = ((L.Cself[None, :] * sc) * p + (L.Ccross[None, :] * sc) * p[:, L.mirror]).sum(1) + sol["params"]["C_x"] * p[:, L.i_mid]
    return float(dil), float(np.ptp(V) * 1e9)

def figure(out):
    import pickle; R = pickle.load(open(os.path.join(out, "coupled_results.pkl"), "rb")); L = ST["L"]; LA, LB = M.seg_bounds["LA"], M.seg_bounds["LB"]
    vid = R["vid_free"]; sens = R["sens12"]; vE3 = R["vid_E3_noX"]; s_mid = LA + LB / 2
    fig = plt.figure(figsize=(21, 14.2), facecolor="white"); gs = fig.add_gridspec(3, 3, left=0.05, right=0.985, top=0.885, bottom=0.05, wspace=0.24, hspace=0.36)
    def spans(ax):
        for m in (L.gel_seg & L.art_seg, L.gel_seg & ~L.art_seg):
            ss = L.s[:-1][m]; ax.axvspan(ss[0], ss[-1] + DS_, color="#c6dbef", alpha=0.5, lw=0)
        ax.axvspan(LA, LA + LB, color="0.9", lw=0); ax.set_xlim(-4, M.S_TOT + 1); ax.grid(alpha=0.3); ax.set_xlabel("path length s from the inlet (mm)   [blue: gel-lumen spans, grey: external U-bend]")
    DS_ = CP.DS
    ax = fig.add_subplot(gs[0, :2]); spans(ax)
    ax.plot(M.s, M.s_A, color="0.45", lw=4, alpha=0.6, label="earlier ANCHORED profile (sensor taps + video gradient shape)")
    cl = {1e3: "#a1d99b", 3e3: "#31a354", 10e3: "#00441b"}
    for E in (1e3, 3e3, 10e3):
        sol, o = R["gel_only"][(E, "Rout5")]; ax.plot(L.s, (sol["p"].max(0) - sol["p"].min(0)) / MMHG, color=cl[E], lw=1.6, label="PREDICTED, gel compliance alone, E = %g kPa (outlet R = 5 mmHg·s/mL ASSUMED)" % (E / 1e3))
    ax.plot(L.s, (sens[1]["p"].max(0) - sens[1]["p"].min(0)) / MMHG, color="#3182bd", lw=2, ls="--", label="FITTED to 3 sensor amplitudes only (E = 12.5 kPa): needs R_art = %.0f mmHg·s/mL" % (sens[0]["R_art"] / R_UNIT))
    ax.plot(L.s, (vid[1]["p"].max(0) - vid[1]["p"].min(0)) / MMHG, color="#d94801", lw=2.6, label="FITTED to VIDEO + midpoint + output (E free -> %.1f kPa; input free)" % (vid[0]["E"] / 1e3))
    pos = {"input": 0.0, "midpoint": s_mid, "output": M.S_TOT - 0.5}
    for k, mk in (("input", "v"), ("midpoint", "o"), ("output", "s")):
        ax.errorbar(pos[k], np.ptp(SENS[k + "_mean"]), yerr=SENS[k + "_sd"].mean() / np.sqrt(2) if k == "input" else 0, fmt=mk, color="k", mfc="white" if k == "input" else "k", ms=9, capsize=4, zorder=6)
    ax.annotate("SENSOR input %.1f (upper-bound-like:\nvibration, low coherence; bar = ±SD/√2)" % TAP_IN, (0, TAP_IN), (6, TAP_IN - 1.0), fontsize=8.5, va="top")
    ax.annotate("SENSOR midpoint %.2f" % TAP_MID, (s_mid, TAP_MID), (s_mid - 6, 5.2), fontsize=8.5, arrowprops=dict(arrowstyle="-", color="0.4")); ax.annotate("SENSOR output %.2f" % TAP_OUT, (pos["output"], TAP_OUT), (pos["output"] - 26, 4.2), fontsize=8.5, arrowprops=dict(arrowstyle="-", color="0.4"))
    ax.set_ylabel("pressure pulse amplitude, p-p (mmHg)"); ax.set_ylim(0, 12); ax.legend(fontsize=7.8, loc="upper right", bbox_to_anchor=(1.0, 0.86)); ax.set_title("A  Pulse amplitude along the path", loc="left", fontsize=11.5)
    ax = fig.add_subplot(gs[0, 2]); spans(ax); ax.set_xlabel("path length s (mm)")
    for E, c in ((3e3, "#31a354"),): pass
    for nm, (sol, col, lab) in (("fit", (vid[1], "#d94801", "FITTED video+mid+out")), ("sens", (sens[1], "#3182bd", "FITTED sensors only"))):
        ph = np.degrees(np.angle(sol["Pc"][1])); ph = (ph[0] - ph + 180) % 360 - 180; ax.plot(L.s, ph, color=col, lw=2, label=lab)
    lm = (np.degrees(np.angle(vid[1]["Pc"][1]))[0] - np.degrees(np.angle(vid[1]["Pc"][1]))[L.i_mid] + 180) % 360 - 180
    ax.errorbar([M.S_TOT - 0.5], [lm - 16], yerr=[7], fmt="s", color="k", ms=8, capsize=4, label="SENSOR: output vs midpoint (leads 16±7°)", zorder=6)
    ax.set_ylabel("lag of the pulse behind the inlet (deg of cycle)"); ax.legend(fontsize=8, loc="upper left"); ax.set_title("B  Phase lag (input timing unusable)", loc="left", fontsize=11.5)
    ax = fig.add_subplot(gs[1, 0]); spans(ax); sm = (L.s[:-1] + L.s[1:]) / 2
    for E, c in ((3e3, "#d94801"), (12.5e3, "#7f2704")): ax.plot(L.s, L.Cself / (CP.DS) / C_UNIT * EL.E_REF / E, color=c, lw=2, label="C_self, E = %.1f kPa" % (E / 1e3))
    ax.plot(L.s, L.Ccross / CP.DS / C_UNIT, color="0.4", lw=1.2, ls=":", label="C_cross to the other lumen (E = 3 kPa; ×(3/E) for others)")
    pk = vid[0]["C_x"] / C_UNIT; ax.annotate("FITTED lumped C_x = %.1f uL/mmHg\nat the U-bend (= %.0f %% of the gel's arterial C)" % (pk, 100 * pk / (L.Cself[L.art].sum() / C_UNIT * EL.E_REF / vid[0]["E"])), (s_mid, 0), (s_mid - 30, 0.11), fontsize=8.5, arrowprops=dict(arrowstyle="->"))
    ax.set_ylabel("distributed compliance (uL/mmHg per mm)"); ax.legend(fontsize=8, loc="center left"); ax.set_title("C  Gel-lumen compliance C(s) from the 3D elastic solve (PREDICTED; ∝ 1/E)", loc="left", fontsize=11)
    # D: waveforms
    ax = fig.add_subplot(gs[1, 1]); t = SENS["time_ms"]; Kk = CP.K; tm = np.arange(Kk) / Kk / C.F0_PULSE * 1e3
    mod = {k: (vid[1]["p"][:, i] / MMHG) for k, i in (("midpoint", L.i_mid), ("output", -1))}
    meas = {k: np.interp(tm, t, SENS[k + "_mean"]) for k in mod}
    best = max(range(Kk), key=lambda sft: sum(np.dot(np.roll(mod[k] - mod[k].mean(), sft), meas[k] - meas[k].mean()) for k in mod)); shift_ms = best / Kk / C.F0_PULSE * 1e3
    for k, col in (("midpoint", "#238b45"), ("output", "#a63603")):
        m, sem, sd = SENS[k + "_mean"], SENS[k + "_sem"], SENS[k + "_sd"]
        ax.fill_between(t, m - sd, m + sd, color=col, alpha=0.10, lw=0); ax.fill_between(t, m - sem, m + sem, color=col, alpha=0.5, lw=0); ax.plot(t, m, color=col, lw=1.5, label="SENSOR %s (mean, ±SEM, ±SD)" % k)
        y = np.roll(mod[k] - mod[k].mean(), best) + m.mean(); ax.plot(tm, y, color=col, lw=2.2, ls="--", label="coupled fit %s" % k)
    ax.set_xlabel("time (ms)  [model shifted %.0f ms: one common offset; only the mid–out lag is meaningful]" % shift_ms); ax.set_ylabel("pressure (mmHg)"); ax.legend(fontsize=7.8, ncol=2, loc="upper right"); ax.grid(alpha=0.3); ax.set_title("D  Midpoint and output waveforms: sensor vs coupled fit", loc="left", fontsize=11)
    # E: video
    ax = fig.add_subplot(gs[1, 2]); x = np.arange(4); ax.plot(x, V_SHAPE, "ks", ms=9, label="VIDEO pooled"); ax.plot(x, [1, 1.481, 0.447, 0.243], "k^", mfc="white", ms=9, label="VIDEO clean rep")
    for lab, o, col, mk in (("FITTED video+mid+out", vid[2], "#d94801", "o"), ("FITTED sensors only (E 12.5)", sens[2], "#3182bd", "D"), ("gel alone E=3, R_out=5", R["gel_only"][(3e3, "Rout5")][1], "#31a354", "P")): ax.plot(x + 0.08, o["shape"], mk, color=col, ms=8, label=lab)
    ax.set_xticks(x); ax.set_xticklabels(["o1 (port)", "o2", "o3", "o4 (U-bend)"]); ax.set_ylabel("organoid motion amplitude / port organoid"); ax.set_ylim(0, 1.8); ax.grid(alpha=0.3); ax.legend(fontsize=8, loc="upper right")
    ax.set_title("E  Per-organoid motion profile; port speed: VIDEO 0.10–0.15 mm/s;\nfit %.3f, sensors-only fit %.3f, gel alone (E=3) %.3f mm/s" % (vid[2]["speed"][0], sens[2]["speed"][0], R["gel_only"][(3e3, "Rout5")][1]["speed"][0]), loc="left", fontsize=10.5)
    # F: sweep
    ax = fig.add_subplot(gs[2, 0]); Ro = sorted(R["sweep"]); xr = [max(r, 0.3) for r in Ro]
    ax.plot(xr, [R["sweep"][r][2]["amp_in"] for r in Ro], "o-", color="#08519c", label="implied input p-p (mmHg)"); ax.plot(xr, [R["sweep"][r][0]["E"] / 1e3 for r in Ro], "s-", color="#d94801", label="fitted E (kPa)")
    ax.plot(xr, [R["sweep"][r][0]["C_x"] / C_UNIT for r in Ro], "^-", color="#6a51a3", label="fitted C_x (uL/mmHg)"); ax.plot(xr, [R["sweep"][r][2]["amp_out"] for r in Ro], "v--", color="#a63603", label="model output p-p (SENSOR 0.74)")
    ax.set_xscale("log"); ax.set_xlabel("ASSUMED outlet resistance R_out (mmHg·s/mL; 0 plotted at 0.3)"); ax.legend(fontsize=8); ax.grid(alpha=0.3, which="both"); ax.set_title("F  Sensitivity to the unknown outlet (video+mid+out refit at each R_out)", loc="left", fontsize=10.5)
    # G: table
    ax = fig.add_subplot(gs[2, 1:]); ax.axis("off"); ax.set_title("G  What the fits need, and is it physical?", loc="left", fontsize=11.5)
    Rp = (L.zseries(0) * L.ds).real; gel_art = Rp[L.gel_seg & L.art_seg].sum() / R_UNIT; gel_ven = Rp[L.gel_seg & ~L.art_seg].sum() / R_UNIT
    d1, V1 = dil_vol(vid[1], vid[0]["E"]); d2, V2 = dil_vol(vE3[1], 3e3); d3, V3 = dil_vol(sens[1], 12.5e3)
    Dart = 1.8 * (gel_art / (sens[0]["R_art"] / R_UNIT + gel_art)) ** 0.25
    tube = 2 * np.pi * (1.6e-3) ** 3 * (np.pi * M.RB * 1e-3) / (2e6 * 0.8e-3) / C_UNIT
    rows = ["%-44s %10s %10s %10s" % ("", "video+mid+out", "same, E=3,noC_x", "sensors only"),
            "%-44s %10.1f %10.1f %10.1f" % ("E (kPa)   [FITTED | ASSUMED | ASSUMED]", vid[0]["E"] / 1e3, 3.0, 12.5),
            "%-44s %10.2f %10.2f %10.2f" % ("extra R_art, gel arterial span (mmHg s/mL)", vid[0]["R_art"] / R_UNIT, vE3[0]["R_art"] / R_UNIT, sens[0]["R_art"] / R_UNIT),
            "%-44s %10.2f %10.2f %10.2f" % ("extra R_ven, gel venous span", vid[0]["R_ven"] / R_UNIT, vE3[0]["R_ven"] / R_UNIT, sens[0]["R_ven"] / R_UNIT),
            "%-44s %10.2f %10.2f %10.2f" % ("R_out (outlet / external tubing)", vid[0]["R_out"] / R_UNIT, vE3[0]["R_out"] / R_UNIT, sens[0]["R_out"] / R_UNIT),
            "%-44s %10.2f %10.2f %10.2f" % ("extra lumped C_x at U-bend (uL/mmHg)", vid[0]["C_x"] / C_UNIT, 0.0, sens[0]["C_x"] / C_UNIT),
            "%-44s %10.2f %10.2f %10.2f" % ("model input / mid / out p-p -> input (mmHg)", vid[2]["amp_in"], vE3[2]["amp_in"], sens[2]["amp_in"]),
            "%-44s %10.2f %10.2f %10.2f" % ("   midpoint (SENSOR 2.14)", vid[2]["amp_mid"], vE3[2]["amp_mid"], sens[2]["amp_mid"]),
            "%-44s %10.2f %10.2f %10.2f" % ("   output (SENSOR 0.74)", vid[2]["amp_out"], vE3[2]["amp_out"], sens[2]["amp_out"]),
            "%-44s %10.3f %10.3f %10.3f" % ("port-organoid speed (VIDEO 0.10-0.15 mm/s)", vid[2]["speed"][0], vE3[2]["speed"][0], sens[2]["speed"][0]),
            "%-44s %10.1f %10.1f %10.1f" % ("arterial lumen dilation p-p (VIDEO ~1.3 %)", 100 * d1, 100 * d2, 100 * d3),
            "%-44s %10.1f %10.1f %10.1f" % ("volume stored per pulse (uL; budget %.0f)" % C.anchors()["stored_uL"], V1, V2, V3), "",
            "Poiseuille reference (computed): gel arterial span %.3f, venous span %.3f mmHg s/mL; whole path %.2f." % (gel_art, gel_ven, Rp.sum() / R_UNIT),
            "Sensors-only fit: R_art = %.0f x the viscous value, i.e. an effective lumen of %.2f mm instead of 1.8 mm -> not physical;" % (sens[0]["R_art"] / R_UNIT / gel_art, Dart),
            "   the 10.4 mmHg input amplitude is therefore NOT a real pressure at the gel inlet (vibration / upstream tap), consistent with the coherence data.",
            "Video+mid+out fit: E comes out at %.1f kPa (2.7-3.5 over the outlet sweep F; weakly constrained), near the literature 3 kPa; it reproduces video speed and organoid profile and both reliable taps," % (vid[0]["E"] / 1e3),
            "   with implied input only %.1f mmHg p-p (SENSOR 10.4).  Needs ~%.1f mmHg s/mL downstream resistance (R_ven+R_out, ~%.0f cm of 3.5 mm tube or a" % (vid[2]["amp_in"], (vid[0]["R_ven"] + vid[0]["R_out"]) / R_UNIT, (vid[0]["R_ven"] + vid[0]["R_out"]) / R_UNIT / 0.02),
            "   restriction) and C_x = %.1f uL/mmHg extra compliance: a thin-wall silicone U-bend tube gives ~%.2f uL/mmHg and 1 uL of air only 0.0013 uL/mmHg," % (vid[0]["C_x"] / C_UNIT, tube),
            "   so C_x would need ~%.0f mL of trapped air: NOT plausible.  Without C_x (middle column) the miss is: dilation/volume as shown and organoid o3 ratio %.2f vs 0.54." % (vid[0]["C_x"] / C_UNIT * 760e-3, vE3[2]["shape"][2]),
            "Timing: model lags downstream (mid %.0f, out %.0f deg) but the SENSORS show the output LEADING the midpoint by 16±7 deg: not reproducible by any passive model;" % (vid[2]["lag_mid_deg"], vid[2]["lag_out_deg"]), "   suspect tap timing/sampling offset or reflections; no wave speed is inferred.",
            "Also unresolved: SENSOR mean input-output drop 4.0 mmHg vs 0.11 mmHg viscous (model keeps the measured means as static offsets; not explained)."]
    ax.text(0.0, 1.0, "\n".join(rows), va="top", family="DejaVu Sans Mono", fontsize=7.3, linespacing=1.36, transform=ax.transAxes)
    fig.text(0.01, 0.99, "Coupled fluid–structure model: 1D Womersley flow along the whole path + gel-lumen compliance from the 3D elastic solve", fontsize=16, weight="bold", va="top")
    fig.text(0.01, 0.958, "PREDICTED = STL bores + gel E (+ ASSUMED pump flow: mean 0.06 mL/s, ×5 peak, measured-pulse shape; plastic rigid; linear gel).  FITTED = extra series R, outlet R, lumped C_x (and E where stated).  VIDEO = imaged gel speed 0.10–0.15 mm/s and organoid profile (primary constraint, weight 3);\n"
             "SENSOR = taps (midpoint, output weight 2; input weight 0.2).  Checks passed: rigid-wall limit reproduces Poiseuille (DC drop 0.108 vs 0.108 mmHg) and Womersley low/high-frequency limits; mass conserved to 1e-14; amplitudes change <1 % with grid DS 1→0.25 mm and with harmonics NH 12→24.", fontsize=9.2, va="top", color="0.25", linespacing=1.4)
    fig.savefig(os.path.join(out, "final_coupled.png"), dpi=100); print("wrote final_coupled.png"); print("\n".join(rows))

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="."); ap.add_argument("what", nargs="*", default=["checks", "fit"]); a = ap.parse_args(); setup(a.out)
    if "checks" in a.what: checks()
    if "figure" in a.what: figure(a.out)
    if "fit" in a.what:
        import pickle; R = run_all()
        for k in ("sens3", "sens12", "vid_free", "vid_E3", "vid_E3_noX"): print(k, "cost %.4f" % R[k][3], describe(R[k][0], R[k][2]))
        for Ro, r in R["sweep"].items(): print("sweep R_out=%g" % Ro, "cost %.4f" % r[3], describe(r[0], r[2]))
        for k, (sol, o) in R["gel_only"].items(): print("gel_only E=%g %s" % k, "in %.2f mid %.2f out %.2f speed %.3f shape %s" % (o["amp_in"], o["amp_mid"], o["amp_out"], o["speed"][0], np.round(o["shape"], 2)))
        pickle.dump({k: v for k, v in R.items() if k != "gel_only"} | {"gel_only": {k: v for k, v in R["gel_only"].items()}}, open(os.path.join(a.out, "coupled_results.pkl"), "wb"))
if __name__ == "__main__": main()
