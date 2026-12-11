#!/usr/bin/env python3
"""Video-motion -> pulsatile lumen-pressure inversion (independent check on the pressure sensors).

Observable (video):  p-p displacement of the 4 organoids, from the optical-flow peak gel speed at the port organoid
(0.10-0.15 mm/s) x the per-organoid amplitude profile (pooled 1:1.17:0.54:0.40, clean rep2 1:1.48:0.45:0.24, rep1, rep3),
converted speed -> displacement with a waveform factor kappa = p-p / max|d/dt| (sinusoid: 1/(pi f0); sensor waveform: smaller).
Model:  gel displacement = sum over lumens/knots of p_k * U_k(x) / E  (cached 3D elastic basis, linear, nu = 0.499).
Unknowns: p/E in mmHg per kPa, along-lumen profile p(f) = p_ubend + (p_port - p_ubend) g(f), f = 0 (gel U-bend end) .. 1 (inlet end).
  tied model   (3 par): art and ven pulse amplitudes equal at the gel U-bend end, ordering p_art,port >= p_ubend >= p_ven,port >= 0
  untied model (4 par): free ends, ordering a1 >= a0 >= v0 >= v1 >= 0  (to show what is NOT determined)
Only |u| (the speed magnitude) is known: direction/sign is not stored in the video analysis.

    python analysis/video_pressure_inversion.py run          # fit, MC uncertainty, figure + json
    python analysis/video_pressure_inversion.py lid          # (optional, ~5 min) rigid-top basis for the top-boundary sensitivity
Outputs: SCRATCH/final_video_pressure.png, SCRATCH/video_pressure_results.json (notes written by hand from these).
"""
from __future__ import annotations
import os, sys, json, pickle, argparse, itertools, re
os.environ.setdefault("OMP_NUM_THREADS", "2"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
import numpy as np
import pandas as pd
from scipy.optimize import least_squares

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
SCR = "/tmp/claude-0/-home-user-microscopy-pipeline/5a2c4c1a-7895-52df-afe5-098ca27a261b/scratchpad"
SENS_CSV = SCR + "/mprls/mprls_pressure/results/br_figure/br_pulse_gradient_data.csv"
MMHG = 133.322
OX, OY = 0.0113, 0.0071
KNOTS = np.array([0.0, 0.15, 0.38, 0.62, 0.85, 1.0])          # fraction of gel span from the U-bend end
S_ORG = np.array([0.85, 0.62, 0.38, 0.15])                      # organoids o1 (port) .. o4, same convention
F0 = 1.758
V_RANGE = (0.10, 0.15)                                          # mm/s peak gel speed at o1 (gel_cavity_core.V_TISSUE_IMG)
PROFILES = {"pooled": (1.0, 1.17, 0.54, 0.40), "rep2": (1.0, 1.48, 0.45, 0.24),
            "rep1": (1.0, 0.0513 / 0.0672, 0.0621 / 0.0672, 0.1653 / 0.0672), "rep3": (1.0, 0.0679 / 0.0422, 0.0606 / 0.0422, 0.0744 / 0.0422)}
GFUN = {"linear": lambda f: f, "convex": lambda f: (np.exp(3 * f) - 1) / (np.exp(3) - 1), "concave": lambda f: 1 - (np.exp(3 * (1 - f)) - 1) / (np.exp(3) - 1)}
E_LIST = (1.0, 1.5, 3.0, 5.0, 10.0)
CHI_OK = 12.0    # accept scenarios whose tied fit has chi2 <= this (sigma 15% per organoid, 1 dof): rejects geometries that cannot reproduce the organoid profile
XCAP = 12.0     # ASSUMED prior cap on any lumen p-p/E (mmHg per kPa): no lumen exceeds the largest sensor p-p (10.4 mmHg) at E >= 1 kPa (+ margin)

# ───────────────────────── geometry constants (from the STL, via the core module) ─────────────────────────
_G = {}
def geom():
    if not _G:
        import gel_cavity_core as C
        C._measure(); M = C.M
        _G.update(YT=M.YT, ZTOP=M.ZTOP, XA=M.LUM["art"]["x"], XV=M.LUM["ven"]["x"], ZL=M.ZL, XC=(M.LUM["art"]["x"] + M.LUM["ven"]["x"]) / 2, M=M, C=C)
    return _G

# ───────────────────────── elastic basis ─────────────────────────
def available_levels():
    out = []
    for lv in ("h020", "h030", "h040"):
        if os.path.exists("%s/gel_elastic_%s_nu0499.npz" % (SCR, lv)): out.append(lv)
    return out

class Basis:
    """displacement (m/Pa at E = 3 kPa) of nodal fields for hat-function knot loads; 'const'/'ramp' combinations for the linear profile."""
    def __init__(self, level):
        g = geom(); z = np.load("%s/gel_elastic_%s_nu0499.npz" % (SCR, level)); h = int(level[1:]) / 100
        self.level = level; self.h = h
        self.art = z["art"]; self.ven = z["ven"]                       # (6, nx+1, ny+1, nz+1, 3) float32
        nx, ny, nz = self.art.shape[1:4]
        self.xn = -19 + OX + h * np.arange(nx); self.yn = -19.5 + OY + h * np.arange(ny); self.zn = g["ZTOP"] - h * np.arange(nz)[::-1]
        self.lid = None

    def at(self, F, P):
        """trilinear interpolation of F[..., nx, ny, nz, 3] at points P (n,3) mm -> (..., n, 3)."""
        ij = [np.interp(P[:, a], ax, np.arange(len(ax))) for a, ax in enumerate((self.xn, self.yn, self.zn))]
        i0 = [np.clip(np.floor(q).astype(int), 0, len(ax) - 2) for q, ax in zip(ij, (self.xn, self.yn, self.zn))]
        t = [q - i for q, i in zip(ij, i0)]; out = 0
        for d in itertools.product((0, 1), repeat=3):
            w = np.prod([np.where(d[a], t[a], 1 - t[a]) for a in range(3)], axis=0)
            out = out + w[:, None] * F[..., i0[0] + d[0], i0[1] + d[1], i0[2] + d[2], :]
        return out

ZMODE = os.environ.get("ORG_DEPTH", "surface")      # "surface": organoids 1.5 mm below the gel top (user, corrected); "lumen": old assumption z = lumen axis
DEPTH_BELOW_TOP = 1.5
def z_org():
    g = geom(); return g["ZTOP"] - DEPTH_BELOW_TOP if ZMODE == "surface" else g["ZL"]

def organoid_points(dz=0.0, dx=0.0, dy=0.0, z=None):
    g = geom(); yo = -g["YT"] + S_ORG * 2 * g["YT"] + dy
    return np.stack([np.full(4, g["XC"] + dx), yo, np.full(4, (z_org() if z is None else z) + dz)], 1)

UNIT = 3.0 * MMHG * 1e6          # (m/Pa at 3 kPa) -> um per (mmHg/kPa): u = u_ref * (p/E) * 3 kPa -> p/E = 1 mmHg/kPa

def unit_fields(B, P, gname="linear"):
    """per-knot organoid displacement U[lumen][k, 4, 3] in um per (mmHg/kPa); lid basis (linear only) -> built from const/ramp fields"""
    return {l: B.at(getattr(B, l), P) * UNIT for l in ("art", "ven")}

def design(U, gname, tied, lid=None):
    """B[i, comp, par]; tied: par = (p_ubend, p_art_port, p_ven_port); untied: (a0, a1, v0, v1)."""
    if lid is not None:                    # rigid-top case: only the linear profile is available (const & ramp fields)
        ca, ra, cv, rv = lid                # each (4,3)
        # profile a(f) = a0 + (a1-a0) f :  field = a0*const + (a1-a0)*ramp
        Ua0, Ua1 = ca - ra, ra; Uv0, Uv1 = cv - rv, rv
    else:
        g = GFUN[gname](KNOTS)
        Ua0 = np.tensordot(1 - g, U["art"], 1); Ua1 = np.tensordot(g, U["art"], 1)
        Uv0 = np.tensordot(1 - g, U["ven"], 1); Uv1 = np.tensordot(g, U["ven"], 1)
    cols = [Ua0 + Uv0, Ua1, Uv1] if tied else [Ua0, Ua1, Uv0, Uv1]
    return np.stack(cols, -1)

def proj_matrix(mode):
    """image-plane projection of the 3D displacement: 'inplane' = strictly top-down (x,y only); 'norm3' = full 3D magnitude (upper bound);
    'tilt<deg><x|y>' = camera tilted by <deg> from vertical about the x or y axis (view direction d; component along d is invisible)."""
    if mode == "norm3": return np.eye(3)
    if mode == "inplane": return np.diag([1.0, 1.0, 0.0])
    m = re.match(r"tilt(\d+)([xy])", mode); a = np.radians(float(m.group(1))); d = np.array([np.sin(a), 0, np.cos(a)]) if m.group(2) == "x" else np.array([0, np.sin(a), np.cos(a)])
    return np.eye(3) - np.outer(d, d)

def observable(u, mode):
    return np.linalg.norm(u @ proj_matrix(mode).T, axis=1)

# ───────────────────────── fit ─────────────────────────
def theta_from_t(t, tied):
    c = np.cumsum(t)
    if tied: pv, pu, pa = c; return np.array([pu, pa, pv])                      # (pu, pa, pv)
    v1, v0, a0, a1 = c; return np.array([a0, a1, v0, v1])
_starts = {True: [np.array(s, float) for s in itertools.product((0.03, 0.3, 3, 10), (0.03, 0.3, 4, 15), (0.03, 0.3, 4, 15))],
           False: [np.array(s, float) for s in itertools.product((0.03, 0.3, 3), (0.03, 0.3, 5), (0.03, 0.3, 5), (0.03, 0.3, 5, 20))]}
def fit(Bm, obs, mode="inplane", tied=True, sig=None):
    """min sum ((|B theta|_i / obs_i - 1)/sig)^2 with ordering constraint by non-negative increments.  Returns theta (mmHg/kPa), chi2, pred."""
    sig = np.full(4, 0.15) if sig is None else sig
    def res(t):
        th = theta_from_t(np.abs(t), tied); pen = 100.0 * max(0.0, t.sum() - XCAP)       # cap: largest lumen p/E (see XCAP)
        return np.r_[(observable(Bm @ th, mode) / obs - 1) / sig, pen]
    best = None
    for s in _starts[tied]:
        r = least_squares(res, np.minimum(s, XCAP - 0.1), bounds=(0, XCAP), xtol=1e-10, ftol=1e-10)
        if best is None or r.cost < best.cost: best = r
    th = theta_from_t(best.x, tied); return th, 2 * best.cost, observable(Bm @ th, mode)

def derived(th, tied, gname):
    """pressures in mmHg per kPa and the differentials used in the comparison"""
    g = GFUN[gname]
    if tied: pu, pa, pv = th; a0 = v0 = pu; a1, v1 = pa, pv
    else: a0, a1, v0, v1 = th
    return dict(a0=a0, a1=a1, v0=v0, v1=v1, D1=a1 - v1, D0=a0 - v0, Dmid=(a0 + (a1 - a0) * g(0.5)) - (v0 + (v1 - v0) * g(0.5)),
                in_mid=a1 - 0.5 * (a0 + v0), mid_out=0.5 * (a0 + v0) - v1, C1=(a1 + v1) / 2, C0=(a0 + v0) / 2)

# ───────────────────────── data: waveform factor, sensors ─────────────────────────
def trunc_kappa(w, nh):
    """p-p / max|dw/dphase| (in periods) of one beat truncated to nh harmonics; multiply by T = 1/f0 for seconds. Sinusoid: 1/pi."""
    c = np.fft.rfft(w - w.mean()); c[nh + 1:] = 0; n = len(w); x = np.fft.irfft(c, n)
    return float(np.ptp(x) / np.abs(np.diff(np.r_[x, x[0]]) * n).max())

def kappa_factors():
    s = pd.read_csv(SENS_CSV); T = 1.0 / F0; out = {}
    for k in ("input", "midpoint", "output"):
        out["sensor_" + k] = trunc_kappa(s[k + "_mean"].values, 4) * T
    w = {}
    for r in (1, 2, 3):
        d = pickle.load(open("%s/dp/rep%d_dp.pkl" % (SCR, r), "rb")); w[r] = d
    for r, i in ((2, 0), (2, 1)):
        out["video_rep%d_o%d" % (r, i + 1)] = trunc_kappa(w[r]["mean"][i], 4) / (w[r]["f0_bpm"] / 60)
    out["sine"] = 1 / (np.pi * F0)
    return out

def sensor_pairs():
    s = pd.read_csv(SENS_CSV); a, m, o = (s[k + "_mean"].values for k in ("input", "midpoint", "output"))
    pp = lambda x: float(np.ptp(x))
    return dict(input_pp=pp(a), mid_pp=pp(m), out_pp=pp(o), in_out=pp(a - o), in_mid=pp(a - m), mid_out=pp(m - o),
                in_out_diff_of_pp=pp(a) - pp(o), in_mid_diff_of_pp=pp(a) - pp(m), mid_out_diff_of_pp=pp(m) - pp(o),
                in_out_h1=float(np.abs(np.fft.rfft(a - o)[1]) * 4 / len(a)), in_mid_h1=float(np.abs(np.fft.rfft(a - m)[1]) * 4 / len(a)), mid_out_h1=float(np.abs(np.fft.rfft(m - o)[1]) * 4 / len(a)))

# ───────────────────────── sensitivity / MC ─────────────────────────
def scenario_fit(bases, level="h040", prof="pooled", vpk=0.125, kappa=None, dz=0.0, dx=0.0, gname="linear", mode="inplane", tied=True, lid=False, sig=None, cache=None):
    B = bases[level]; P = organoid_points(dz, dx)
    if lid: Bm = design(None, gname, tied, lid=bases["lid"](P))
    else:
        key = (level, round(dz, 3), round(dx, 3))
        if cache is not None and key in cache: U = cache[key]
        else:
            U = unit_fields(B, P)
            if cache is not None: cache[key] = U
        Bm = design(U, gname, tied)
    d1 = vpk * 1e-3 * kappa * 1e6                        # um p-p at o1
    obs = d1 * np.array(PROFILES[prof])
    th, chi2, pred = fit(Bm, obs, mode, tied, sig)
    r = derived(th, tied, gname); r.update(chi2=chi2, pred=pred, obs=obs, th=th); return r

def make_lid_provider(bases):
    z = np.load(SCR + "/video_pressure_lid_h040.npz"); B = bases["h040"]
    F = [z[k] for k in ("art_const", "art_ramp", "ven_const", "ven_ramp")]
    return lambda P: [B.at(f, P) * UNIT for f in F]

def run(args):
    g = geom(); levels = available_levels(); print("elastic levels available:", levels)
    bases = {lv: Basis(lv) for lv in levels if lv in ("h040", "h030", "h020")}
    finest = sorted(bases)[0]; print("finest finished level:", finest)
    # validate against the stored hires metrics: uniform 1 mmHg on both lumens, E = 3 kPa, z = 5.5
    chk = {}
    for lv, B in bases.items():
        P = organoid_points(z=5.5); U = unit_fields(B, P)
        both = sum(np.tensordot(np.ones(6), U[l], 1) for l in ("art", "ven")) / 3.0          # um/mmHg at E=3
        chk[lv] = np.linalg.norm(both, axis=1).round(3).tolist()
    ref = json.load(open(SCR + "/hires/metrics_h040.json"))["organoid_u_um_per_mmHg_z5.5"]; print("validation |u| (um/mmHg, both lumens, E=3):", chk, "stored h0.4:", np.round(ref, 3).tolist())
    have_lid = os.path.exists(SCR + "/video_pressure_lid_h040.npz")
    if have_lid: bases["lid"] = make_lid_provider(bases)
    kap = kappa_factors(); print("waveform factors kappa (s):", {k: round(v, 4) for k, v in kap.items()})
    kc = float(np.mean([kap["sensor_midpoint"], kap["sensor_output"]]))      # central: pressure-waveform shape of the two coherent sensors
    sp = sensor_pairs(); print("sensor pairs:", {k: round(v, 3) for k, v in sp.items()})
    cache = {}
    base = dict(level=finest, prof="pooled", vpk=0.125, kappa=kc, dz=0.0, dx=0.0, gname="linear", mode="inplane", tied=True)
    R0 = scenario_fit(bases, cache=cache, **base)
    R0u = scenario_fit(bases, cache=cache, **dict(base, tied=False))
    print("BASE tied  :", {k: round(float(v), 3) for k, v in R0.items() if k not in ("pred", "obs", "th")}, "obs", R0["obs"].round(1), "pred", R0["pred"].round(1))
    print("BASE untied:", {k: round(float(v), 3) for k, v in R0u.items() if k not in ("pred", "obs", "th")}, "pred", R0u["pred"].round(1))
    # --- linearised information (which combinations are determined) at the tied base solution
    Pm = proj_matrix(base["mode"]); Bm = np.einsum("ab,ibp->iap", Pm, design(cache[(finest, 0.0, 0.0)], "linear", True)); th = R0["th"]; u = Bm @ th; uh = u / np.linalg.norm(u, axis=1)[:, None]
    J = np.einsum("ic,icp->ip", uh, Bm) / np.linalg.norm(u, axis=1)[:, None] / 0.15
    Uc, sv, Vt = np.linalg.svd(J, full_matrices=False); print("SVD of relative-sensitivity matrix (tied; params pu, pa, pv): sv", sv.round(2)); print(Vt.round(2))
    cov = np.linalg.inv(J.T @ J)
    comb = {"D1=pa-pv": [0, 1, -1], "C1=(pa+pv)/2": [0, .5, .5], "pu": [1, 0, 0], "pa-pu": [-1, 1, 0], "pu-pv": [1, 0, -1]}
    formal = {k: float(np.sqrt(np.array(c) @ cov @ np.array(c))) for k, c in comb.items()}; print("formal 1-sigma at 15%/organoid (unconstrained, mmHg/kPa):", {k: round(v, 2) for k, v in formal.items()})
    # untied: info matrix
    Bu = np.einsum("ab,ibp->iap", Pm, design(cache[(finest, 0.0, 0.0)], "linear", False)); thu = R0u["th"]; uu = Bu @ thu; uhu = uu / np.linalg.norm(uu, axis=1)[:, None]
    Ju = np.einsum("ic,icp->ip", uhu, Bu) / np.linalg.norm(uu, axis=1)[:, None] / 0.15; svu = np.linalg.svd(Ju, compute_uv=False); print("untied sv", svu.round(3))
    # --- one-at-a-time sensitivity (tornado) on the tied linear model, metric = D1 (port-end differential), mmHg per kPa
    one = {"central": {}}
    for lv in bases:
        if lv not in ("lid",) and lv != finest: one["grid " + lv] = dict(level=lv)
    one.update({"depth -0.5 mm (deeper)": dict(dz=-0.5), "depth +0.5 mm (shallower)": dict(dz=+0.5), "depth -1.5 mm": dict(dz=-1.5), "lateral -0.25 mm (toward art)": dict(dx=-0.25), "lateral +0.25 mm (toward ven)": dict(dx=+0.25),
                "lateral -0.5 mm": dict(dx=-0.5), "lateral +0.5 mm": dict(dx=+0.5),
                "profile rep2": dict(prof="rep2"), "profile rep1": dict(prof="rep1"), "profile rep3": dict(prof="rep3"), "speed 0.10": dict(vpk=0.10), "speed 0.15": dict(vpk=0.15),
                "kappa sinusoid": dict(kappa=kap["sine"]), "kappa sensor input": dict(kappa=kap["sensor_input"]), "kappa video rep2": dict(kappa=float(np.mean([kap["video_rep2_o1"], kap["video_rep2_o2"]]))),
                "full 3D magnitude (upper bound)": dict(mode="norm3"), "tilt 20 deg about x": dict(mode="tilt20x"), "tilt 20 deg about y": dict(mode="tilt20y"), "tilt 40 deg about x": dict(mode="tilt40x"), "tilt 40 deg about y": dict(mode="tilt40y"), "profile shape convex": dict(gname="convex"), "profile shape concave": dict(gname="concave")})
    if have_lid: one["rigid top (lid)"] = dict(lid=True, gname="linear")
    tor = {}
    for name, kw in one.items():
        r = scenario_fit(bases, cache=cache, **dict(base, **kw)); tor[name] = dict(D1=float(r["D1"]), pu=float(r["a0"]), pa=float(r["a1"]), pv=float(r["v1"]), Dmid=float(r["Dmid"]), chi2=float(r["chi2"]))
        print("  %-32s D1 %.2f  pa %.2f pu %.2f pv %.2f  Dmid %.2f  chi2 %.2f" % (name, r["D1"], r["a1"], r["a0"], r["v1"], r["Dmid"], r["chi2"]))
    # --- Monte Carlo over all alternatives
    rng = np.random.default_rng(1); N = args.n; rec = []; recu = []
    for n in range(N):
        kw = dict(level=str(rng.choice(sorted(bases) if not have_lid else [k for k in sorted(bases) if k != "lid"])), prof=str(rng.choice(["pooled", "rep2"])), vpk=float(rng.uniform(*V_RANGE)),
                  kappa=float(rng.choice([kap["sensor_midpoint"], kap["sensor_output"], np.mean([kap["video_rep2_o1"], kap["video_rep2_o2"]]), kap["sine"]])),
                  dz=float(rng.choice([-.5, -.25, 0, .25, .5])), dx=float(rng.choice([-.25, -.125, 0, .125, .25])), gname=str(rng.choice(["linear", "linear", "convex", "concave"])), mode=str(rng.choice(["inplane", "inplane", "inplane", "norm3", "tilt20x", "tilt20y", "tilt40x", "tilt40y"])))
        r = scenario_fit(bases, cache=cache, **kw); rec.append(dict(kw, **{k: float(v) for k, v in r.items() if k in ("a0", "a1", "v0", "v1", "D1", "D0", "Dmid", "in_mid", "mid_out", "C1", "C0", "chi2")}, pred=r["pred"].tolist(), obs=r["obs"].tolist()))
        if r["chi2"] <= CHI_OK:
            ru = scenario_fit(bases, cache=cache, **dict(kw, tied=False)); recu.append({k: float(v) for k, v in ru.items() if k in ("a0", "a1", "v0", "v1", "D1", "D0", "Dmid", "in_mid", "mid_out", "C1", "C0", "chi2")})
    dfall = pd.DataFrame(rec); df = dfall[dfall.chi2 <= CHI_OK].reset_index(drop=True); dfu = pd.DataFrame(recu); frac_ok = len(df) / len(dfall)
    rej = dfall[dfall.chi2 > CHI_OK]; print('accepted %d/%d scenarios (chi2<=%.0f); rejected by dz:' % (len(df), len(dfall), CHI_OK), rej.dz.value_counts().to_dict(), 'by mode:', rej['mode'].value_counts().to_dict())
    q = lambda s: [float(np.percentile(s, p)) for p in (5, 16, 50, 84, 95)]
    summ = {k: q(df[k]) for k in ("D1", "Dmid", "in_mid", "mid_out", "a0", "a1", "v1", "C1")}; summ_u = {k: q(dfu[k]) for k in ("D1", "D0", "Dmid", "a0", "a1", "v0", "v1", "C0", "C1")}
    print("MC tied   (p5,16,50,84,95; mmHg per kPa):"); [print("   %-8s" % k, np.round(v, 2)) for k, v in summ.items()]
    print("MC untied (p5,16,50,84,95):"); [print("   %-8s" % k, np.round(v, 2)) for k, v in summ_u.items()]
    thr_sens = {str(t): dict(n=int((dfall.chi2 <= t).sum()), D1=q(dfall[dfall.chi2 <= t].D1)) for t in (6, 12, 25, 1e9)}; print('threshold sensitivity of D1 quantiles:', thr_sens)
    # variance share: which scenario factor explains the spread of log D1 (R^2 of each factor, one-way)
    ld = np.log(df["D1"].clip(lower=1e-3)); share = {}
    for f in ("level", "prof", "vpk", "kappa", "dz", "dx", "gname", "mode"):
        key = df[f] if f in ("level", "prof", "gname", "mode") else pd.qcut(df[f].rank(method="first"), 4 if f in ("vpk", "kappa") else 3, labels=False) if f in ("vpk", "kappa") else df[f]
        gm = ld.groupby(key).transform("mean"); share[f] = float(1 - ((ld - gm) ** 2).sum() / ((ld - ld.mean()) ** 2).sum())
    print("share of var(log D1) explained by each factor (one-way R^2):", {k: round(v, 2) for k, v in share.items()})
    # E-required (kPa) per sensor pair = sensor p-p / (video mmHg per kPa)
    Ereq = {}
    for nm, col, sv_ in (("input-output", "D1", sp["in_out"]), ("input-midpoint", "in_mid", sp["in_mid"]), ("midpoint-output", "mid_out", sp["mid_out"]),
                         ("common mode: midpoint p-p = U-bend end", "a0", sp["mid_pp"]), ("common mode: output p-p = venous port end", "v1", sp["out_pp"]), ("common mode: input p-p = arterial port end", "a1", sp["input_pp"])):
        e = sv_ / df[col].clip(lower=0.02); Ereq[nm] = dict(sensor=sv_, q=q(e), video_q=q(df[col]))
        print("E required %-16s sensor %.2f mmHg : p5/16/50/84/95 = %s kPa" % (nm, sv_, np.round(q(e), 2)))
    # table of video-implied pressures for each E
    table = {}
    for E in E_LIST:
        table[E] = {k: [E * x for x in summ[k]] for k in ("D1", "Dmid", "in_mid", "mid_out", "a1", "a0", "v1", "C1")}
    # curves along the gel for the figure
    f = np.linspace(0, 1, 101); curves = np.zeros((len(df), len(f)))
    for i, rw in df.iterrows(): curves[i] = rw["D1"] * GFUN[rw["gname"]](f)
    # static pressure / pump transition: not inferable (see notes)
    out = dict(finest=finest, levels=list(bases), check=chk, kappa=kap, kappa_central=kc, sensors=sp, base_tied={k: float(v) for k, v in R0.items() if k not in ("pred", "obs", "th")}, base_pred=R0["pred"].tolist(), base_obs=R0["obs"].tolist(),
               base_untied={k: float(v) for k, v in R0u.items() if k not in ("pred", "obs", "th")}, formal=formal, sv=sv.tolist(), Vt=Vt.tolist(), sv_untied=svu.tolist(), tornado=tor, mc_tied=summ, mc_untied=summ_u, share=share, Ereq=Ereq,
               table={str(k): v for k, v in table.items()}, have_lid=have_lid, N=N, thr_sens=thr_sens, frac_ok=frac_ok, rej_dz={str(k): int(v) for k, v in rej.dz.value_counts().items()})
    json.dump(out, open(SCR + "/video_pressure_results.json", "w"), indent=1)
    make_figure(out, df, dfu, curves, f, g, bases, finest)

# ───────────────────────── figure ─────────────────────────
def make_figure(out, df, dfu, curves, f, g, bases, finest):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8.5, "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 9.5})
    BL = {1.5: "#9ecae1", 3.0: "#4292c6", 5.0: "#08519c"}; GR = "#555555"; LG = "#bbbbbb"
    fig, ax = plt.subplots(2, 2, figsize=(12.5, 8.6)); (a, b), (c, d) = ax
    y = -g["YT"] + f * 2 * g["YT"]; yo = -g["YT"] + S_ORG * 2 * g["YT"]
    for E, col in BL.items():
        lo, md, hi = (E * np.percentile(curves, p, axis=0) for p in (16, 50, 84)); lo5, hi95 = (E * np.percentile(curves, p, axis=0) for p in (5, 95))
        a.fill_between(y, lo5, hi95, color=col, alpha=0.22, lw=0); a.fill_between(y, lo, hi, color=col, alpha=0.45, lw=0)
        m = (y >= yo.min()) & (y <= yo.max()); a.plot(y[m], md[m], color=col, lw=2, label="video, E = %g kPa (median, 68%% / 90%% band)" % E); a.plot(y[~m], md[~m], color=col, lw=1.4, ls=":")
    a.axvspan(yo.min(), yo.max(), color=LG, alpha=0.18, lw=0); a.text(0, 0.25, "shaded: organoid span (video-constrained)", ha="center", va="bottom", fontsize=7.5, color=GR)
    sp = out["sensors"]; a.scatter([g["YT"]], [sp["in_out"]], marker="D", s=46, color="white", edgecolor="k", zorder=5, label="sensor input - output p-p %.1f mmHg (sensor-estimated; input tap noisy)" % sp["in_out"])
    a.scatter([g["YT"]], [sp["in_out_diff_of_pp"]], marker="d", s=24, color="k", zorder=5, label="same as p-p(in) - p-p(out) = %.1f" % sp["in_out_diff_of_pp"])
    a.annotate("dotted = extrapolation; U-bend-end tie D=0 assumed", (4.2, 0.9), fontsize=7, color=GR, ha="center")
    a.set_xlabel("position along gel y (mm): U-bend end (-)  ...  inlet / port end (+)"); a.set_ylabel("arterial - venous pulse p-p (mmHg)"); a.set_title("a  Video-implied differential pressure vs gel stiffness E"); a.legend(fontsize=6.6, loc="upper left", frameon=False); a.set_ylim(0, 14)
    # b: E required
    names = list(out["Ereq"]); ypos = np.arange(len(names))[::-1]
    b.axvspan(1, 5, color=LG, alpha=0.35, lw=0); b.text(1.2, len(names) - 0.4, "plausible 5% GelMA, weak UV: 1-5 kPa (assumed, literature)", fontsize=7, color=GR, va="bottom")
    for yy, nm in zip(ypos, names):
        q = out["Ereq"][nm]["q"]; b.plot([q[0], min(q[4], 3000)], [yy, yy], color="#9ecae1", lw=6, solid_capstyle="butt"); b.plot([q[1], min(q[3], 150)], [yy, yy], color="#4292c6", lw=6, solid_capstyle="butt"); b.plot([q[2]], [yy], "|", color="#08306b", ms=16, mew=2.5)
        b.text(min(q[4], 3000) * 1.08, yy, ("%.1f (%.1f-%.1f) kPa" % (q[2], q[1], q[3])) if q[3] < 6000 else "median %.0f; >= %.1f kPa (68%%); upper end undetermined" % (q[2], q[1]), va="center", fontsize=7.5)
    b.set_yticks(ypos); b.set_yticklabels(["%s\nsensor %.2f mmHg p-p" % (n, out["Ereq"][n]["sensor"]) for n in names]); b.set_xscale("log"); b.set_xlim(0.5, 5000); b.set_ylim(-0.6, len(names) - 0.1)
    b.set_xlabel("E (kPa) required for video to equal that sensor pair (bar: 68%, light: 90%)"); b.set_title("b  Gel stiffness needed to reconcile video with each sensor pair")
    # c: measured vs fitted
    x = np.arange(4); kc = out["kappa_central"]
    for j, (nm, col, mk) in enumerate((("rep1", LG, "s"), ("rep3", LG, "^"), ("rep2", GR, "o"), ("pooled", "k", "D"))):
        obs = 0.125e-3 * kc * 1e6 * np.array(PROFILES[nm]); c.plot(x + (j - 1.5) * 0.06, obs, mk, color=col, mfc=col if nm != "pooled" else "white", ms=5.5, label="video %s profile x 0.125 mm/s x kappa (video-constrained)" % nm, ls="none")
    pr = np.array(df["pred"].tolist()); c.fill_between(x, np.percentile(pr, 5, 0), np.percentile(pr, 95, 0), color="#9ecae1", alpha=0.4, lw=0); c.fill_between(x, np.percentile(pr, 16, 0), np.percentile(pr, 84, 0), color="#4292c6", alpha=0.5, lw=0)
    c.plot(x, out["base_pred"], "-", color="#08306b", lw=2, label="fitted model, central case (band: MC fits, 68/90%)")
    c.set_xticks(x); c.set_xticklabels(["o1 (port)", "o2", "o3", "o4 (U-bend)"]); c.set_ylabel("organoid p-p displacement |u| (um)"); c.set_title("c  Measured vs fitted organoid motion (independent of E)"); c.legend(fontsize=6.6, frameon=False); c.set_ylim(bottom=0)
    # d: tornado
    tor = out["tornado"]; items = [(k, v["D1"]) for k, v in tor.items() if k != "central"]; D0 = tor["central"]["D1"]; items.sort(key=lambda t: -abs(t[1] - D0))
    yy = np.arange(len(items))[::-1]; d.barh(yy, [v - D0 for _, v in items], left=D0, color=["#4292c6" if v >= D0 else "#9ecae1" for _, v in items], height=0.7); d.axvline(D0, color="k", lw=0.8)
    d.set_yticks(yy); d.set_yticklabels([k for k, _ in items], fontsize=7); d.set_xlabel("port-end differential D (mmHg per kPa), one factor changed at a time"); d.set_title("d  Sensitivity (central %.2f mmHg/kPa; assumed/model factors)" % D0)
    fig.text(0.01, 0.002, __import__("textwrap").fill("Labels: video-constrained = organoid speed/profile (0.10-0.15 mm/s peak, 3 reps) -> p/E; assumed = sinusoid/waveform kappa, depth z=ZORG mm (1.5 mm below the gel top, +/-0.5), top-down in-plane observable (3D / tilted views as bounds), ordering p_art >= p_ubend >= p_ven, U-bend tie, linear decay; sensor-estimated = MPRLS beat-averaged p-p. Pulsatile only: no zero reference in video.".replace("; sensor-estimated", ";\nsensor-estimated").replace("ZORG", "%.1f" % z_org()).replace("\n", " "), 230), fontsize=6.8, color=GR)
    fig.tight_layout(rect=(0, 0.035, 1, 1)); fig.savefig(SCR + "/final_video_pressure.png", dpi=170); print("wrote", SCR + "/final_video_pressure.png")

# ───────────────────────── rigid-top basis (top-boundary sensitivity) ─────────────────────────
def lid_solve():
    """4 load cases (const / linear ramp on each lumen, 1 Pa) at h = 0.4 mm with the top nodal plane FIXED (rigid lid), for a bound on the free-surface effect."""
    import gel_cavity_elastic as EL
    g = geom(); M = g["M"]; M.XC = g["XC"]
    el = EL.Elastic(0.4, 0.499, assemble=False)
    el.free_n[:, :, el.nshape[2] - 1] = False
    cid = np.full(el.nshape, -1, np.int64); cid[el.free_n] = np.arange(int(el.free_n.sum())); el.cid = cid; el.nfree = int(el.free_n.sum()); el.ni = np.argwhere(el.free_n)
    el.assemble(0.499); ml = el.amg()
    fr = np.clip((el.F["y"] + M.YT) / (2 * M.YT), 0, 1); isart = el.F["art"]
    cases = {"art_const": isart * 1.0, "art_ramp": isart * fr, "ven_const": (~isart) * 1.0, "ven_ramp": (~isart) * fr}
    out = {}
    for k, pf in cases.items():
        out[k] = el.solve([el.load_vector(pf)], tol=1e-7, ml=ml)[0].astype(np.float32); print("solved", k, flush=True)
    np.savez_compressed(SCR + "/video_pressure_lid_h040.npz", **out)
    # grid check against the Basis grid
    xn, yn, zn = el.xn, el.yn, el.zn; B = Basis("h040"); print("grid match:", np.abs(xn - B.xn).max(), np.abs(yn - B.yn).max(), np.abs(zn - B.zn).max())

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["run", "lid"]); ap.add_argument("-n", type=int, default=400)
    a = ap.parse_args(); (run if a.cmd == "run" else lambda _: lid_solve())(a)
