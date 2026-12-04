#!/usr/bin/env python3
"""B1: fine (0.02 mm) sectioning of the STL perpendicular to the flow path: area-equivalent and minimum inscribed diameter along both legs + U-bend."""
import sys, os, numpy as np
from scipy import ndimage as ndi
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gel_cavity_core as C
from gel_cavity_core import M, slice_mask
OUT = os.environ.get("OUT", "/tmp/claude-0/-home-user-microscopy-pipeline/5a2c4c1a-7895-52df-afe5-098ca27a261b/scratchpad")
C.build(OUT)
g = 0.02; res = {}
def scan(name, ys, xc, zc, rcap):
    xs = np.arange(xc - rcap, xc + rcap, g) + 0.0007; zs = np.arange(zc - rcap, zc + rcap, g) + 0.0009
    X, Z = np.meshgrid(xs, zs, indexing="ij"); rr = np.hypot(X - xc, Z - zc); rows = []
    for y in ys:
        sol, _ = slice_mask(1, y, xs, zs)           # [x,z] solid
        void = ~sol; lab, _ = ndi.label(void & (rr < rcap)); c = lab[np.argmin(abs(xs - xc)), np.argmin(abs(zs - zc))]
        if c == 0: rows.append((y, np.nan, np.nan, np.nan)); continue
        comp = lab == c
        if comp[rr > rcap - 0.1].any(): rows.append((y, np.nan, np.nan, np.nan)); continue      # open to outside
        A = comp.sum() * g * g; dt = ndi.distance_transform_edt(comp) * g
        rows.append((y, np.sqrt(4 * A / np.pi), 2 * dt.max(), A))
    return np.array(rows)
A = M.LUM["art"]; V = M.LUM["ven"]
ys = np.arange(-30.0, 33.0, 0.1)
ra = scan("art", ys, A["x"], A["z"], 2.9); rv = scan("ven", ys, V["x"], V["z"], 2.9)
np.save(os.path.join(OUT, "bore_art.npy"), ra); np.save(os.path.join(OUT, "bore_ven.npy"), rv)
for nm, r in (("ARTERIAL (x=%.2f)" % A["x"], ra), ("VENOUS (x=%.2f)" % V["x"], rv)):
    print(nm)
    ok = ~np.isnan(r[:, 1]); print(" enclosed range y %.1f..%.1f" % (r[ok, 0].min(), r[ok, 0].max()))
    y0 = r[:, 0]; Dq = r[:, 1]
    # segments by 0.08 mm change in D_eq
    i = np.where(ok)[0]; start = i[0]
    for k in range(1, len(i) + 1):
        if k == len(i) or abs(Dq[i[k]] - Dq[i[k - 1]]) > 0.08 or i[k] - i[k - 1] > 1 :
            a, b = i[start], i[k - 1]
            print("   y %6.1f -> %6.1f  Deq mean %.2f (min %.2f max %.2f) Dinscribed min %.2f" % (y0[a], y0[b], np.nanmean(Dq[a:b + 1]), np.nanmin(Dq[a:b + 1]), np.nanmax(Dq[a:b + 1]), np.nanmin(r[a:b + 1, 2])))
            if k < len(i): start = k
