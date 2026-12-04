#!/usr/bin/env python3
"""Convergence ladder for the 3D gel elasticity: solve the unit-pressure basis at several grid levels (checkpointed,
resumable, logged), compute convergence metrics per level, and write the convergence report.

    python analysis/gel_cavity_hires.py solve  --out SCRATCH h0.3 h0.2 g0.15 g0.1      # levels sequentially, coarse -> fine
    python analysis/gel_cavity_hires.py metrics --out SCRATCH h0.4 h0.3 ...            # (re)compute metrics of finished levels
    python analysis/gel_cavity_hires.py report --out SCRATCH                           # hires_convergence.md / .png

Level names: hX = uniform cells of X mm;  gX = graded grid, X mm cells around the lumens (see gel_cavity_elastic.make_grid).
All quantities are per unit pressure at E = 3 kPa (linear: displacement ~ 1/E); 'unit' pressure = 1 mmHg, uniform along the lumens.
"""
from __future__ import annotations
import argparse, glob, json, os, sys, time, resource
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gel_cavity_core as C
import gel_cavity_elastic as EL
from gel_cavity_core import M, log, MMHG

NU = 0.499

def rss_gb(): return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
def limit_address_space(gb=11.5):
    """hard cap so a runaway level raises MemoryError in THIS process instead of triggering the shared OOM killer"""
    try: resource.setrlimit(resource.RLIMIT_AS, (int(gb * 2**30), int(gb * 2**30)))
    except Exception: pass

def metrics(el, UB, anchored=True):
    """Per-unit-pressure (1 mmHg, uniform) convergence metrics, E = 3 kPa."""
    ones = np.ones(len(EL.KNOTS)) * MMHG; zero = np.zeros(len(EL.KNOTS)); A0 = np.pi * (C.RL * 1e-3) ** 2
    span = np.abs(el.yg) < M.YT - 0.5; dy = el.dy * 1e-3; out = dict(level=None, h=el.h, nel=int(el.nel), nfree=int(el.nfree))
    dA = {}
    for nm, (pa, pv) in dict(art_only=(ones, zero), ven_only=(zero, ones), both=(ones, ones)).items():
        U = EL.combine(UB, pa, pv).astype(float); d = el.lumen_dA(U); dA[nm] = d
    d = dA["art_only"]["art"]; out["dil_art_mean_pct_per_mmHg"] = float(100 * (d[span] / (2 * A0)).mean()); out["dil_art_max_pct_per_mmHg"] = float(100 * (d[span] / (2 * A0)).max())
    d = dA["ven_only"]["ven"]; out["dil_ven_mean_pct_per_mmHg"] = float(100 * (d[span] / (2 * A0)).mean()); out["dil_ven_max_pct_per_mmHg"] = float(100 * (d[span] / (2 * A0)).max())
    for nm, key in (("C_art_uL_per_mmHg", ("art_only", "art")), ("C_ven_uL_per_mmHg", ("ven_only", "ven")), ("C_cross_art_to_ven_uL_per_mmHg", ("art_only", "ven"))):
        out[nm] = float((dA[key[0]][key[1]] * dy).sum() * 1e9)                 # m^3 -> uL
    Ub = EL.combine(UB, ones, ones).astype(float); uz, m = el.top_heave(Ub)
    out["heave_max_um_per_mmHg"] = float(uz[m].max() * 1e6)
    out["heave_vol_uL_per_mmHg"] = float(sum(uz[i, j] * el.dx[i] * el.dy[j] for i, j in zip(*np.where(m))) * 1e-6 * 1e9)
    yo = -M.YT + np.array(C.S_ORG) * 2 * M.YT
    for zo in (5.5, 7.0):
        P = np.stack([np.full(4, M.XC), yo, np.full(4, zo)], 1); u = el.at(Ub, P) * 1e6
        out["organoid_u_um_per_mmHg_z%.1f" % zo] = [float(x) for x in np.linalg.norm(u, axis=1)]
    ev = el.strain_vm(Ub); out["strain_max_per_mmHg"] = float(ev.max()); out["strain_p99_per_mmHg"] = float(np.percentile(ev[el.GEL], 99))
    out["umax_um_per_mmHg"] = float(np.linalg.norm(Ub, axis=-1)[el.gel_n].max() * 1e6)
    if anchored:       # anchored peak-systole pressure profile (relative to diastole), as used by gel_cavity_deform
        yk = -M.YT + EL.KNOTS * 2 * M.YT; ks = {"art": M.YTIP_A - yk, "ven": M.seg_bounds["LA"] + M.seg_bounds["LB"] + (yk - M.YC)}
        ph = np.arange(240) / 240; wv = np.array([C.waveform(p) for p in ph]); ip = int(np.argmax(wv)); i0 = int(np.argmin(wv))
        dp = {l: (C.lumen_state(ph[ip], s=ks[l])["p"] - C.lumen_state(ph[i0], s=ks[l])["p"]) * MMHG for l in ks}
        U = EL.combine(UB, dp["art"], dp["ven"]).astype(float); d = el.lumen_dA(U)["art"]
        out["anch_dil_art_mean_pct"] = float(100 * (d[span] / (2 * A0)).mean()); out["anch_dil_art_max_pct"] = float(100 * (d[span] / (2 * A0)).max())
        yoo = np.stack([np.full(4, M.XC), yo, np.full(4, 5.5)], 1); out["anch_organoid_u_um_z5.5"] = [float(x) for x in np.linalg.norm(el.at(U, yoo), axis=1) * 1e6]
        out["anch_strain_max"] = float(el.strain_vm(U).max())
    return out

def setup_core(out):
    C.build(out)

def status_writer(sd, tag, info):
    path = os.path.join(sd, "status_%s.json" % tag)
    def w(ci=None, it=None, r=None, done=False):
        if ci is not None:
            info.update(case=ci, it=it, res=float(r), state="solving" if info.get("state") in ("assembling", "solving") else info.get("state"))
            if done: info.setdefault("case_done_t", {})[str(ci)] = time.time()
        info["t_update"] = time.time(); info["rss_gb"] = rss_gb()
        json.dump(info, open(path + ".tmp", "w")); os.replace(path + ".tmp", path)
    return w

def cmd_solve1(a):
    limit_address_space(); sd = os.path.join(a.out, "hires"); os.makedirs(sd, exist_ok=True); setup_core(a.out)
    for lev in a.levels:
        tag = EL.level_tag(lev); npz = EL.cache_path(a.out, lev, NU)
        info = dict(level=lev, tag=tag, state="starting", pid=os.getpid(), t_start=time.time(), ncases=2 * len(EL.KNOTS), case_done_t={})
        w = status_writer(sd, tag, info)
        if os.path.exists(npz) and os.path.exists(os.path.join(sd, "metrics_%s.json" % tag)): log("level", lev, "already done"); continue
        info["state"] = "assembling"; w()
        try:
            el, UB = EL.basis(lev, NU, a.out, ckpt=os.path.join(sd, "ckpt_" + tag), progress=w, tol=a.tol)
            info["state"] = "metrics"; w(); m = metrics(el, UB); m["level"] = lev; m["rss_gb"] = rss_gb(); m["wall_s"] = time.time() - info["t_start"]
            json.dump(m, open(os.path.join(sd, "metrics_%s.json" % tag), "w"), indent=1); info["state"] = "done"; info["t_done"] = time.time(); w()
            log("LEVEL DONE", lev, "peak RSS %.1f GB" % rss_gb()); del el, UB
        except Exception as e:
            info["state"] = "failed: %r" % e; w(); raise

MEM_LIMIT_GB = 9.5      # the session shares one ~15 GB limit with other work: never start a level projected above this

def cmd_solve(a):
    """levels sequentially, each in a fresh subprocess (accurate per-level peak RSS, memory returned between levels);
    a level whose projected peak RSS (from the finished levels, GB per free node) exceeds MEM_LIMIT_GB is skipped."""
    import subprocess; sd = os.path.join(a.out, "hires"); os.makedirs(sd, exist_ok=True); setup_core(a.out)
    for lev in a.levels:
        tag = EL.level_tag(lev); done = [json.load(open(f)) for f in glob.glob(os.path.join(sd, "metrics_*.json"))]
        per = max([m["rss_gb"] / m["nfree"] for m in done if "rss_gb" in m] or [0.0]); nfree = EL.Elastic(lev, NU, assemble=False).nfree
        proj = 1.1 * per * nfree
        if proj > MEM_LIMIT_GB: log("SKIPPING level %s: projected peak RSS %.1f GB > limit %.1f GB (%.2f GB per 1e6 free nodes measured)" % (lev, proj, MEM_LIMIT_GB, per * 1e6)); continue
        log("level %s: nfree %d, projected peak RSS %.1f GB" % (lev, nfree, proj))
        r = subprocess.run([sys.executable, "-u", os.path.abspath(__file__), "solve1", "--out", a.out, "--tol", str(a.tol), lev])
        if r.returncode: log("level %s FAILED (exit %d); stopping the ladder" % (lev, r.returncode)); break

def cmd_metrics(a):
    sd = os.path.join(a.out, "hires"); os.makedirs(sd, exist_ok=True); setup_core(a.out)
    for lev in a.levels:
        el, UB = EL.basis(lev, NU, a.out); m = metrics(el, UB); m["level"] = lev
        json.dump(m, open(os.path.join(sd, "metrics_%s.json" % EL.level_tag(lev)), "w"), indent=1); log("metrics", lev)

ROWS = [("dil_art_mean_pct_per_mmHg", "arterial lumen dilation, mean (% per mmHg)"), ("dil_art_max_pct_per_mmHg", "arterial lumen dilation, max (% per mmHg)"),
        ("dil_ven_mean_pct_per_mmHg", "venous lumen dilation, mean (% per mmHg)"),
        ("C_art_uL_per_mmHg", "C_art = integral of dA/dp over arterial lumen (uL/mmHg)"), ("C_ven_uL_per_mmHg", "C_ven, venous lumen (uL/mmHg)"),
        ("C_cross_art_to_ven_uL_per_mmHg", "cross-term: venous volume gain per mmHg on the arterial lumen (uL/mmHg)"),
        ("heave_max_um_per_mmHg", "free-surface heave, max (um per mmHg)"), ("heave_vol_uL_per_mmHg", "free-surface heave volume (uL per mmHg)"),
        ("umax_um_per_mmHg", "max |u| in the gel (um per mmHg)"), ("strain_p99_per_mmHg", "von Mises strain, 99th pct (per mmHg)"), ("strain_max_per_mmHg", "von Mises strain, max (per mmHg)")]
ROWS += [("organoid_u_um_per_mmHg_z5.5", "|u| at organoid %d, z = 5.5 mm (um per mmHg)", 4), ("organoid_u_um_per_mmHg_z7.0", "|u| at organoid %d, z = 7.0 mm (um per mmHg)", 4)]
ROWS += [("anch_dil_art_mean_pct", "[anchored peak profile, E=3 kPa] arterial dilation mean (%)"), ("anch_dil_art_max_pct", "[anchored peak profile, E=3 kPa] arterial dilation max (%)"),
         ("anch_strain_max", "[anchored peak profile, E=3 kPa] max strain")]

def richardson(hs, fs):
    """f(h) = f* + c h^p through three levels (finest last). Returns (f*, p) or None when not monotone-convergent."""
    from scipy.optimize import brentq
    h1, h2, h3 = hs[-3:]; f1, f2, f3 = fs[-3:]; d12 = f1 - f2; d23 = f2 - f3
    if d12 * d23 <= 0 or abs(d23) >= abs(d12): return None
    g = lambda p: (h1 ** p - h2 ** p) / (h2 ** p - h3 ** p) - d12 / d23
    try: p = brentq(g, 0.05, 6.0)
    except Exception: return None
    c = d23 / (h2 ** p - h3 ** p); return f3 - c * h3 ** p, p

def cmd_report(a):
    sd = os.path.join(a.out, "hires"); ms = [json.load(open(f)) for f in glob.glob(os.path.join(sd, "metrics_*.json"))]
    ms.sort(key=lambda m: -m["h"]); hs = [m["h"] for m in ms]; names = [m["level"] for m in ms]
    L = ["# Gel elasticity: grid-convergence ladder (nu = %.3f, E = 3 kPa, unit load = 1 mmHg uniform along the lumens)\n" % NU,
         "Levels: hX = uniform X mm cells; gX = graded grid, X mm cells around the lumens (fine window: x +-%.1f mm beyond the lumen axes, |y| < YT+%.1f, z +-%.1f mm about the lumen axis; cell size grows as h + %.2f x distance, capped at 0.4 mm)" % (EL.WIN[0], EL.WIN[1], EL.WIN[2], EL.GROW) + ". Lumen = 1.8 mm circle, staircase wall at each level. Richardson column: f(h) = f* + c h^p through the 3 finest levels (h = finest cell size), only when monotone.\n",
         "| quantity | " + " | ".join("%s (nel %.2gM)" % (m["level"], m["nel"] / 1e6) for m in ms) + " | Richardson f* (p) |", "|---|" + "---|" * (len(ms) + 1)]
    series = {}
    for r in ROWS:
        key, lab = r[0], r[1]
        if key not in ms[0]: continue
        if isinstance(ms[0][key], list):
            for i in range(len(ms[0][key])):
                fs = [m[key][i] for m in ms]; series[(key, i)] = fs; rr = richardson(hs, fs) if len(ms) >= 3 else None
                L.append("| %s | " % (lab % (i + 1)) + " | ".join("%.4g" % f for f in fs) + " | " + ("%.4g (p=%.2f)" % rr if rr else "n/a") + " |")
        else:
            fs = [m[key] for m in ms]; series[(key, None)] = fs; rr = richardson(hs, fs) if len(ms) >= 3 else None
            L.append("| %s | " % lab + " | ".join("%.4g" % f for f in fs) + " | " + ("%.4g (p=%.2f)" % rr if rr else "n/a") + " |")
    L += ["", "Run cost: " + "; ".join("%s: %.1f GB peak RSS, %.0f min" % (m["level"], m.get("rss_gb", float("nan")), m.get("wall_s", float("nan")) / 60) for m in ms if "wall_s" in m)]
    open(os.path.join(a.out, "hires_convergence.md"), "w").write("\n".join(L) + "\n"); print("\n".join(L))
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    pick = [("dil_art_mean_pct_per_mmHg", None, "arterial dilation mean (% / mmHg)"), ("dil_art_max_pct_per_mmHg", None, "arterial dilation max (% / mmHg)"), ("C_art_uL_per_mmHg", None, "C_art (uL / mmHg)"),
            ("C_ven_uL_per_mmHg", None, "C_ven (uL / mmHg)"), ("heave_max_um_per_mmHg", None, "heave max (um / mmHg)"), ("heave_vol_uL_per_mmHg", None, "heave volume (uL / mmHg)"),
            ("organoid_u_um_per_mmHg_z5.5", 0, "|u| organoid 1 (port), z=5.5 (um/mmHg)"), ("organoid_u_um_per_mmHg_z5.5", 1, "|u| organoid 2"), ("organoid_u_um_per_mmHg_z5.5", 2, "|u| organoid 3"),
            ("organoid_u_um_per_mmHg_z5.5", 3, "|u| organoid 4"), ("strain_p99_per_mmHg", None, "strain p99 (/ mmHg)"), ("strain_max_per_mmHg", None, "strain max (/ mmHg)")]
    fig, axs = plt.subplots(3, 4, figsize=(16, 9.5), constrained_layout=True)
    for ax, (k, i, t) in zip(axs.ravel(), pick):
        if (k, i) not in series: ax.axis("off"); continue
        fs = np.array(series[(k, i)]); ax.plot(hs, fs, "o-", color="#08519c")
        for h, f, n in zip(hs, fs, names): ax.annotate(n, (h, f), fontsize=7, xytext=(3, 3), textcoords="offset points")
        rr = richardson(hs, list(fs)) if len(hs) >= 3 else None
        if rr: ax.plot([0], [rr[0]], "s", color="#d94801"); ax.axhline(rr[0], color="#d94801", lw=0.7, ls="--")
        ax.set_xlabel("finest cell size h (mm)"); ax.set_title(t, fontsize=9.5); ax.set_xlim(-0.01, max(hs) * 1.08); ax.grid(alpha=0.3)
    fig.suptitle("Grid convergence of the gel elasticity (nu = 0.499, E = 3 kPa, per 1 mmHg); orange = Richardson extrapolation to h -> 0", fontsize=11)
    fig.savefig(os.path.join(a.out, "hires_convergence.png"), dpi=110)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["solve", "solve1", "metrics", "report"]); ap.add_argument("--out", required=True); ap.add_argument("--tol", type=float, default=1e-7)
    ap.add_argument("levels", nargs="*"); a = ap.parse_args(); {"solve": cmd_solve, "solve1": cmd_solve1, "metrics": cmd_metrics, "report": cmd_report}[a.cmd](a)
