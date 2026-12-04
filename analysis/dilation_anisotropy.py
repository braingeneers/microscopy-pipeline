#!/usr/bin/env python3
"""A3: lateral vs vertical lumen-wall displacement from the 3D elastic basis (same observable as an in-plane video edge track)."""
import os, sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gel_cavity_core as C, gel_cavity_elastic as EL
from gel_cavity_core import M, MMHG
OUT = os.environ.get("OUT", "/tmp/claude-0/-home-user-microscopy-pipeline/5a2c4c1a-7895-52df-afe5-098ca27a261b/scratchpad")
C.build(OUT); el, UB = EL.basis(0.4, 0.499, OUT)
F = el.F; R = C.RL
print("lumen z (art, ven) = %.2f %.2f ; ZTOP %.2f FLOOR %.2f  -> lumen axis depth below gel top %.2f mm, above floor %.2f mm; x_art %.2f x_ven %.2f" % (M.LUM["art"]["z"], M.LUM["ven"]["z"], M.ZTOP, M.FLOOR, M.ZTOP - M.ZL, M.ZL - M.FLOOR, M.LUM["art"]["x"], M.LUM["ven"]["x"]))
def wall(U, lum, mask_y):
    """area-weighted outward wall displacement (m) by orientation, over faces of `lum` with y in mask"""
    un = sum(U.reshape(-1, 3)[F["nodes"][:, n], F["ax"]] for n in range(4)) / 4 * F["dirn"]
    sel0 = (F["art"] if lum == "art" else ~F["art"]) & mask_y
    zc = np.zeros(len(un))
    out = {}
    for name, m in (("lat", F["ax"] == 0), ("vert", F["ax"] == 2), ("vert_top", (F["ax"] == 2) & (F["dirn"] > 0)), ("vert_bot", (F["ax"] == 2) & (F["dirn"] < 0))):
        k = sel0 & m; out[name] = un[k].mean() if k.any() else np.nan; out[name + "_n"] = int(k.sum())
    return out
def lumen_dA_total(U, lum, mask_y):
    un = sum(U.reshape(-1, 3)[F["nodes"][:, n], F["ax"]] for n in range(4)) / 4 * F["dirn"]
    return un
res = {}
for src, lab in (("art", "art lumen loaded alone"),):
    pass
# unit pressure 1 Pa uniform along each lumen (all hats = 1) at E_REF=3 kPa
Uart = sum(UB["art"]); Uven = sum(UB["ven"])
yc = M.YT
bands = {"all span": np.abs(F["y"]) < M.YT - 1.0, "port end (y>+0.5YT)": F["y"] > 0.5 * M.YT, "bend end (y<-0.5YT)": F["y"] < -0.5 * M.YT, "mid |y|<0.2YT": np.abs(F["y"]) < 0.2 * M.YT}
for lum in ("art", "ven"):
    print("\n%s lumen, uniform 1 mmHg on BOTH lumens (art:ven = 1:1), E=3 kPa: outward wall displacement (um) and diameter change (%% of 1.8 mm)" % lum)
    for bn, bm in bands.items():
        w = wall(Uart + Uven, lum, bm)
        s = MMHG * 1e6
        dx, dz = w["lat"] * s, w["vert"] * s
        dA = (2 * w["lat"] + 2 * w["vert"]) / 2 / (R * 1e-3)  # not used
        print("  %-22s lateral %.2f um (%.2f%% of D)  vertical %.2f um (%.2f%% of D)  [top %.2f, bottom %.2f]  ratio lat/vert %.2f  (faces %d/%d)" % (
            bn, dx, 100 * dx / R / 1e3, dz, 100 * dz / R / 1e3, w["vert_top"] * s, w["vert_bot"] * s, dx / dz, w["lat_n"], w["vert_n"]))
# area-equivalent from lumen_dA
for lum in ("art", "ven"):
    dA = el.lumen_dA(Uart + Uven)[lum]; m = np.abs(el.yg) < M.YT - 1.0
    A0 = np.pi * (R * 1e-3) ** 2
    print("%s area-equivalent diameter change per mmHg, mean over span: %.2f%% of D (E=3 kPa)" % (lum, 100 * (dA[m] / (el.h * 1e-3) * MMHG / (2 * A0)).mean()))
# displacement at the organoid location and ratio to wall displacement
yo = -M.YT + np.array(C.S_ORG) * 2 * M.YT
for zorg in (5.5,):
    P = np.stack([np.full(4, M.XC), yo, np.full(4, zorg)], 1)
    u = el.at(Uart + Uven, P); print("\nu at organoid points (x=XC,z=%.1f) per 1 mmHg both lumens, E=3kPa (um): " % zorg, np.round(np.linalg.norm(u, axis=1) * MMHG * 1e6, 3), " components (x,y,z) o1:", np.round(u[0] * MMHG * 1e6, 3))
