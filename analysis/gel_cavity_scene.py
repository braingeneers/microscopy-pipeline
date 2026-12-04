#!/usr/bin/env python3
"""Bioreactor STL + simulated hydrogel pressure field, co-rendered in ONE scene.

Everything lives in the STL's own mm frame and goes through one software
rasterizer with one camera and one z-buffer per view:
  * device  = the STL triangles, opaque, smooth-shaded, optionally clipped by planes
  * gel     = iso-surface of the gel voxel domain, coloured by the solved pressure
  * cut cap = exact section of the STL (even-odd fill of the triangle/plane
              intersection) and of the gel domain, painted on the clip plane
The gel domain is DERIVED from the STL: empty space inside the chamber wall,
below the fill level, connected to the open well, minus the molded lumens.

Outputs (next to this script): final_scene.png, final_verify.png, final_rot.gif
"""
import os, struct, sys, time, subprocess
import numpy as np
import scipy.sparse as sp, scipy.sparse.linalg as spla
from scipy import ndimage as ndi
from skimage import measure
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, matplotlib.cm as cm
from matplotlib.collections import LineCollection

S = os.path.dirname(os.path.abspath(__file__))
STL = "/root/.claude/uploads/5a2c4c1a-7895-52df-afe5-098ca27a261b/0ca7f0ef-V_2.1_Two_Channel_U_Bend_2.stl"
FILL = 0.70                      # GelMA fill fraction of chamber depth
D_GEL_LUMEN = 1.8                # rod-molded lumen in the gel (mm)
P_IN, P_MID, P_OUT = 9.26, 1.90, 1.33
CMAP = cm.YlOrRd          # sequential: reads linearly, no artificial midpoint
P_LO = 0.0                 # colour scale anchored at 0 mmHg so magnitude is not exaggerated
H = 0.25                         # voxel size (mm)
T0 = time.time()
def log(*a): print("[%6.1fs]" % (time.time() - T0), *a, flush=True)

# ───────────────────────── STL ─────────────────────────
with open(STL, "rb") as f:
    f.read(80); cnt = struct.unpack("<I", f.read(4))[0]; raw = f.read(cnt * 50)
T = np.frombuffer(raw, np.uint8).reshape(cnt, 50)[:, 12:48].copy().view("<f4").reshape(cnt, 3, 3).astype(np.float64)
log("STL tris", len(T), "bbox", T.reshape(-1, 3).min(0), T.reshape(-1, 3).max(0))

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
    """Even-odd scanline fill of the section -> solid mask[len(u), len(v)]."""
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

# ───────────────── measure the cavity from the STL ─────────────────
# coarse probe voxelisation (two independent slicing axes must agree)
xg = np.arange(-19 + H / 2, 19, H) + 0.0113
yg = np.arange(-19.5 + H / 2, 19.5, H) + 0.0071
zprobe = np.arange(-3.6, 17.3, 0.05) + 0.0031
ix0, iy3 = np.argmin(abs(xg)), np.argmin(abs(yg - 3))
my, _ = slice_mask(1, yg[iy3], np.arange(-19, 19, 0.02) + 0.0013, zprobe)      # x–z section between ribs
xs_ = np.arange(-19, 19, 0.02) + 0.0013
void_cols = ~my
# rim top = highest solid; deepest floor = lowest void that is open to the top
RIM = zprobe[np.where(my.any(0))[0].max()] + 0.025
open_from_top = np.cumprod(void_cols[:, ::-1], axis=1)[:, ::-1].astype(bool)   # void all the way up
inner = np.abs(xs_) < 16.5
FLOOR = zprobe[np.where(open_from_top[inner].any(0))[0].min()] - 0.025
# inner wall radius at z=12
row = my[:, np.argmin(abs(zprobe - 12.0))]
RIN = float(np.hypot(xs_[(xs_ > 0) & row].min(), yg[iy3]))        # section is a chord at y=yg[iy3]
ROUT = float(np.hypot(xs_[row].max(), yg[iy3]))
ZTOP = round(FLOOR + FILL * (RIM - FLOOR), 2)
log("rim z=%.2f  deepest floor z=%.2f  inner R=%.2f outer R=%.2f  -> gel top (70%%) z=%.2f" % (RIM, FLOOR, RIN, ROUT, ZTOP))

# lumen axes + bore radii from a section through the tubes outside the chamber (y=+21)
sg = section(1, 21.0).reshape(-1, 2)
LUM = {}
for name, sel in (("art", sg[:, 0] < 0), ("ven", sg[:, 0] > 0)):
    p = sg[sel]; c = (p.min(0) + p.max(0)) / 2; r = np.hypot(*(p - c).T)
    LUM[name] = dict(x=c[0], z=c[1], rbore=r.min(), rout=r.max())
    log("%s lumen axis x=%.2f z=%.2f  plastic bore d=%.2f  tube OD=%.2f" % (name, c[0], c[1], 2 * r.min(), 2 * r.max()))
# where the plastic tube stubs end inside the chamber (bore roof disappears)
mx, _ = slice_mask(0, LUM["art"]["x"], np.arange(-19, 19, 0.02) + 0.0013, np.array([LUM["art"]["z"] + LUM["art"]["rbore"] + 0.25]))
ys_ = np.arange(-19, 19, 0.02) + 0.0013
free = ys_[~mx[:, 0] & (np.abs(ys_) < 16)]
YT = float(min(-free.min(), free.max()))
log("tube stubs end at |y|=%.2f  -> gel lumens (d=%.1f) span y in [%.2f, %.2f]" % (YT, D_GEL_LUMEN, -YT, YT))
RL = D_GEL_LUMEN / 2

# ───────────────── voxelise chamber, derive gel domain ─────────────────
zg = (ZTOP - H / 2 - H * np.arange(200))[::-1]; zg = zg[zg > -3.7]
zg = np.r_[zg, zg[-1] + H * np.arange(1, 1 + int((17.3 - ZTOP) / H))]
SOL = np.zeros((len(xg), len(yg), len(zg)), bool); odd = 0
for k, zz in enumerate(zg):
    SOL[:, :, k], o = slice_mask(2, zz, xg, yg); odd += o
SOL2 = np.zeros_like(SOL)
for j, yy in enumerate(yg):
    SOL2[:, j, :], o = slice_mask(1, yy, xg, zg); odd += o
log("voxelised %s ; open scanlines=%d ; z-sliced vs y-sliced disagreement=%d voxels" % (SOL.shape, odd, (SOL != SOL2).sum()))
X, Y, Z = np.meshgrid(xg, yg, zg, indexing="ij")
RR = np.hypot(X, Y)

def lumen_fields(x, y, z):
    """-> (inlumen mask, pressure in lumen, which) for arbitrary points. Lumen = 1.8 mm
    molded channel between the stubs, plastic bore inside the stubs."""
    out = np.zeros(np.shape(x), bool); pv = np.zeros(np.shape(x))
    for name, (pa, pb) in (("art", (P_MID, P_IN)), ("ven", (P_OUT, P_MID))):
        L = LUM[name]; d = np.hypot(x - L["x"], z - L["z"])
        m = np.where(np.abs(y) < YT, d < RL, d < L["rbore"] + 0.08) & (np.hypot(x, y) < ROUT)
        out |= m; pv = np.where(m, np.interp(y, [-YT, YT], [pa, pb]), pv)
    return out, pv

LMASK, LP = lumen_fields(X, Y, Z)
cand = ~SOL & (RR < RIN + 0.3) & (Z < ZTOP) & ~LMASK
lab, n = ndi.label(cand)
GEL = lab == np.argmax(np.bincount(lab.ravel())[1:]) + 1
for q in np.argsort(np.bincount(lab.ravel())[1:])[::-1][1:4]:
    w = np.where(lab == q + 1); log("  discarded void comp: n=%d x[%.1f,%.1f] y[%.1f,%.1f] z[%.1f,%.1f]" % (len(w[0]), xg[w[0].min()], xg[w[0].max()], yg[w[1].min()], yg[w[1].max()], zg[w[2].min()], zg[w[2].max()]))
log("gel voxels %d  volume %.2f mL   (discarded disconnected void voxels: %d)" % (GEL.sum(), GEL.sum() * H**3 / 1000, cand.sum() - GEL.sum()))

# ───────────────── Laplace solve (lumens Dirichlet, everything else no-flux) ─────────────────
idx = -np.ones(GEL.shape, np.int64); idx[GEL] = np.arange(GEL.sum()); N = int(GEL.sum())
DIR = LMASK & ~SOL
diag = np.zeros(N); rhs = np.zeros(N); rows = []; cols = []
for ax in range(3):
    for sgn in (1, -1):
        sl_a = [slice(None)] * 3; sl_b = [slice(None)] * 3
        sl_a[ax] = slice(0, -1) if sgn == 1 else slice(1, None)
        sl_b[ax] = slice(1, None) if sgn == 1 else slice(0, -1)
        a, b = tuple(sl_a), tuple(sl_b)
        gg = GEL[a] & GEL[b]; rows.append(idx[a][gg]); cols.append(idx[b][gg]); np.add.at(diag, idx[a][gg], 1)
        gd = GEL[a] & DIR[b]; np.add.at(diag, idx[a][gd], 1); np.add.at(rhs, idx[a][gd], LP[b][gd])
rows = np.concatenate(rows); cols = np.concatenate(cols)
A = sp.csr_matrix((np.r_[-np.ones(len(rows)), np.maximum(diag, 1e-9)], (np.r_[rows, np.arange(N)], np.r_[cols, np.arange(N)])), shape=(N, N))
Minv = sp.diags(1 / np.maximum(diag, 1e-9))
sol, info = spla.cg(A, rhs, x0=np.full(N, P_MID), rtol=1e-7, maxiter=20000, M=Minv)
log("CG info", info, "P range %.2f..%.2f" % (sol.min(), sol.max()))
PF = np.full(GEL.shape, np.nan); PF[GEL] = sol
# nearest-neighbour extension so interpolation near the boundary is well defined
ii = ndi.distance_transform_edt(~GEL, return_distances=False, return_indices=True)
PFILL = PF[tuple(ii)]
GELD = ndi.binary_dilation(GEL, iterations=1)

def world2idx(p):
    return np.stack([(p[..., 0] - xg[0]) / H, (p[..., 1] - yg[0]) / H, (p[..., 2] - zg[0]) / H])
def pressure_at(p):
    return ndi.map_coordinates(PFILL, world2idx(p), order=1, mode="nearest")
def gel_at(p, solid):
    """Hi-res gel membership for points p (…,3), given exact STL solid mask at those points."""
    q = np.round(world2idx(p)).astype(int)
    ok = np.ones(p.shape[:-1], bool)
    for k in range(3): ok &= (q[k] >= 0) & (q[k] < GEL.shape[k]); q[k] = np.clip(q[k], 0, GEL.shape[k] - 1)
    lm, _ = lumen_fields(p[..., 0], p[..., 1], p[..., 2])
    return ok & GELD[q[0], q[1], q[2]] & ~solid & (p[..., 2] < ZTOP) & (np.hypot(p[..., 0], p[..., 1]) < RIN + 0.3) & ~lm
def pcolor(p):
    return CMAP(np.clip((p - P_LO) / (P_IN - P_LO), 0, 1))[..., :3]

# ───────────────── meshes ─────────────────
def smooth_normals(tri, cos_thr=np.cos(np.radians(38))):
    """Per-corner normals: average of adjacent face normals within a crease angle."""
    fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]); area = np.linalg.norm(fn, axis=1) + 1e-15; fn = fn / area[:, None]
    key = np.round(tri.reshape(-1, 3) * 2000).astype(np.int64)
    _, vid = np.unique(key, axis=0, return_inverse=True); vid = vid.ravel()
    nc = len(vid); C = sp.csr_matrix((np.ones(nc, np.float32), (np.arange(nc), vid)))
    G = (C @ C.T).tocoo(); r, c = G.row, G.col
    w = (np.einsum("ij,ij->i", fn[r // 3], fn[c // 3]) > cos_thr) * area[c // 3]
    out = np.stack([np.bincount(r, weights=w * fn[c // 3, k], minlength=nc) for k in range(3)], 1)
    out /= np.linalg.norm(out, axis=1)[:, None] + 1e-15
    return out.reshape(-1, 3, 3)

DEV_N = smooth_normals(T)
DEV_C = np.broadcast_to(np.array([0.86, 0.88, 0.92]), T.shape).copy()
log("device normals done")
# surface mesh of the gel: grown one voxel INTO the plastic so its staircase boundary is hidden
# behind the exact STL faces (the z-buffer then trims the gel exactly at the STL surface)
GELM = GEL | (ndi.binary_dilation(GEL, iterations=1) & SOL & (Z < ZTOP))
gf = ndi.gaussian_filter(np.pad(GELM, 2).astype(np.float32), 0.6)
# keep the flat top exactly at ZTOP: do not let smoothing erode it
kt = np.searchsorted(zg, ZTOP) + 2
gf[:, :, kt - 3:kt] = np.maximum(gf[:, :, kt - 3:kt], ndi.gaussian_filter(np.pad(GELM, 2).astype(np.float32)[:, :, kt - 1], 0.6)[:, :, None] * (np.pad(GELM, 2)[:, :, kt - 3:kt]))
vv, ff, vn, _ = measure.marching_cubes(gf, 0.5)
vw = np.stack([xg[0] + (vv[:, 0] - 2) * H, yg[0] + (vv[:, 1] - 2) * H, zg[0] + (vv[:, 2] - 2) * H], 1)
vw[:, 2] = np.minimum(vw[:, 2], ZTOP)
GEL_T = vw[ff]; GEL_N = -vn[ff]; GEL_C = pcolor(pressure_at(vw))[ff]
log("gel surface tris", len(GEL_T))

# ───────────────── cut-plane textures (exact STL section + gel) ─────────────────
_capcache = {}
def cap_texture(axis, val):
    if (axis, val) in _capcache: return _capcache[(axis, val)]
    o = [k for k in range(3) if k != axis]; res = 0.03
    lo = T.reshape(-1, 3).min(0) - 0.5; hi = T.reshape(-1, 3).max(0) + 0.5
    u = np.arange(lo[o[0]], hi[o[0]], res) + 0.0007; v = np.arange(lo[o[1]], hi[o[1]], res) + 0.0011
    solid, _ = slice_mask(axis, val, u, v)
    P = np.zeros(solid.shape + (3,)); P[..., axis] = val
    P[..., o[0]] = u[:, None]; P[..., o[1]] = v[None, :]
    g = gel_at(P, solid); pr = np.where(g, pressure_at(P), np.nan)
    _capcache[(axis, val)] = (u[0], v[0], res, solid, g, pr)
    return _capcache[(axis, val)]

# ───────────────── rasteriser ─────────────────
class Cam:
    def __init__(s, az, el, W, Hh, scale, center):
        a, e = np.radians(az), np.radians(el)
        s.f = -np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
        s.r = np.array([-np.sin(a), np.cos(a), 0.0]); s.u = np.cross(s.r, s.f)
        s.W, s.H, s.s, s.c = W, Hh, scale, np.asarray(center, float)
    def proj(s, P):
        q = P - s.c
        return np.stack([s.W / 2 + s.s * (q @ s.r), s.H / 2 - s.s * (q @ s.u), -(q @ s.f)], -1)
    def nview(s, n):
        return np.stack([n @ s.r, n @ s.u, -(n @ s.f)], -1)

def removed(P, planes):
    """planes: list of (axis, value, sign). A point is cut away iff it is on the
    removed side of ALL planes (so 1 plane = half cut, 2 planes = quarter cut)."""
    if not planes: return np.zeros(P.shape[:-1], bool)
    m = np.ones(P.shape[:-1], bool)
    for ax, val, sg_ in planes: m &= sg_ * (P[..., ax] - val) > 0
    return m

def rasterise(cam, tris, planes, bufs, tri_offset):
    zb, idb, b0b, b1b = bufs
    W, Hh = cam.W, cam.H
    V = cam.proj(tris)                                    # N,3,3
    cl = None
    if planes:
        cl = np.stack([sg_ * (tris[..., ax] - val) for ax, val, sg_ in planes], -1)   # N,3,np  (>0 = removed side)
        keep = ~(cl > 0).all(-1).all(-1)                  # drop tris fully removed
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
        if K > 4096 and not (keep & (size > K // 2)).any(): break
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

def render(az, el, W, Hh, planes=(), gel=True, ss=2, scale=None, center=None, zoom=1.0, device=True):
    """One scene, one camera, one z-buffer. Returns float RGB image (Hh, W, 3)."""
    planes = list(planes)
    tris = [T] if device else []; nrm = [DEV_N] if device else []; col = [DEV_C] if device else []
    kind = [np.ones(len(T), np.int8)] if device else []
    if gel:
        tris.append(GEL_T); nrm.append(GEL_N); col.append(GEL_C); kind.append(np.full(len(GEL_T), 2, np.int8))
    tris = np.concatenate(tris); nrm = np.concatenate(nrm); col = np.concatenate(col); kind = np.concatenate(kind)
    Ws, Hs = W * ss, Hh * ss
    pts = T.reshape(-1, 3)
    if planes: pts = pts[~removed(pts, planes)]
    cam = Cam(az, el, Ws, Hs, 1.0, np.zeros(3) if center is None else center)
    if scale is None:                                   # auto-frame on the projected bounding box
        q = cam.proj(pts); lo = q.min(0); hi = q.max(0)
        mid = ((lo + hi) / 2 - [Ws / 2, Hs / 2, 0])
        cam.c = cam.c + mid[0] * cam.r - mid[1] * cam.u
        scale = 0.93 * min(Ws / (hi[0] - lo[0]), Hs / (hi[1] - lo[1])) * zoom
    else: scale = scale * ss
    cam.s = scale
    zb = np.full((Hs, Ws), -1e9); idb = np.full((Hs, Ws), -1, np.int64); b0 = np.zeros((Hs, Ws)); b1 = np.zeros((Hs, Ws))
    rasterise(cam, tris, planes, (zb, idb, b0, b1), 0)
    hit = idb >= 0; t = idb[hit]; L0 = b0[hit][:, None]; L1 = b1[hit][:, None]; L2 = 1 - L0 - L1
    n = nrm[t, 0] * L0 + nrm[t, 1] * L1 + nrm[t, 2] * L2
    alb = np.zeros((Hs, Ws, 3)); alb[hit] = col[t, 0] * L0 + col[t, 1] * L1 + col[t, 2] * L2
    nv = np.zeros((Hs, Ws, 3)); nvv = cam.nview(n); nvv /= np.linalg.norm(nvv, axis=1)[:, None] + 1e-12
    nvv *= np.where(nvv[:, 2:3] < 0, -1, 1); nv[hit] = nvv           # two-sided
    kd = np.zeros((Hs, Ws), np.int8); kd[hit] = kind[t]
    # caps: intersect every pixel's view ray with each clip plane, look up exact section
    yy, xx = np.mgrid[0:Hs, 0:Ws]
    O = cam.c + ((xx - Ws / 2) / scale)[..., None] * cam.r + (-(yy - Hs / 2) / scale)[..., None] * cam.u
    for k, (ax, val, sg_) in enumerate(planes):
        if abs(cam.f[ax]) < 1e-6: continue
        tt = (val - O[..., ax]) / cam.f[ax]; Pw = O + tt[..., None] * cam.f; dep = -tt
        others = [p for j, p in enumerate(planes) if j != k]
        ok = removed(Pw, others) if others else np.ones((Hs, Ws), bool)
        u0, v0, res, solid, g, pr = cap_texture(ax, val)
        oo = [c for c in range(3) if c != ax]
        iu = np.round((Pw[..., oo[0]] - u0) / res).astype(int); iv = np.round((Pw[..., oo[1]] - v0) / res).astype(int)
        ok &= (iu >= 0) & (iv >= 0) & (iu < solid.shape[0]) & (iv < solid.shape[1]) & (dep > zb)
        iu = np.clip(iu, 0, solid.shape[0] - 1); iv = np.clip(iv, 0, solid.shape[1] - 1)
        ms = ok & solid[iu, iv]; mg = ok & g[iu, iv]
        zb[ms | mg] = dep[ms | mg]
        kd[ms] = 3; alb[ms] = (0.45, 0.48, 0.54)
        kd[mg] = 4; alb[mg] = pcolor(pr[iu, iv][mg])
        nplane = np.zeros(3); nplane[ax] = 1; nvp = cam.nview(nplane); nvp *= np.sign(nvp[2]) if nvp[2] != 0 else 1
        nv[ms | mg] = nvp
    obj = kd > 0
    # lighting in view space
    L1v = np.array([-0.45, 0.60, 0.66]); L1v /= np.linalg.norm(L1v)
    L2v = np.array([0.65, 0.05, 0.55]); L2v /= np.linalg.norm(L2v)
    d1 = np.clip(nv @ L1v, 0, 1); d2 = np.clip(nv @ L2v, 0, 1)
    hv = L1v + np.array([0, 0, 1.0]); hv /= np.linalg.norm(hv); spec = np.clip(nv @ hv, 0, 1) ** 40
    inten = np.ones((Hs, Ws))
    dv = kd == 1; inten[dv] = 0.36 + 0.60 * d1[dv] + 0.16 * d2[dv]
    gl = kd == 2; inten[gl] = 0.80 + 0.22 * d1[gl] + 0.05 * d2[gl]
    # depth darkening (recessed regions get darker) – normalised blur ignores background
    sig = 1.3 * scale
    m = obj.astype(np.float32); zz = np.where(obj, zb, 0).astype(np.float32)
    blur = ndi.gaussian_filter(zz, sig) / np.maximum(ndi.gaussian_filter(m, sig), 1e-3)
    ao = np.clip((blur - zb) / 3.5, 0, 1) * 0.5
    inten *= np.where(dv | gl, 1 - ao, 1 - 0.35 * ao)
    img = alb * inten[..., None]
    img[dv] += 0.10 * spec[dv][:, None]
    # outlines: silhouettes / depth steps (2nd difference), creases, material boundaries
    zc = np.where(obj, zb, zb[obj].min() - 30 if obj.any() else 0)
    lap = np.zeros((Hs, Ws))
    lap[1:-1] = np.maximum(lap[1:-1], np.abs(zc[:-2] + zc[2:] - 2 * zc[1:-1]))
    lap[:, 1:-1] = np.maximum(lap[:, 1:-1], np.abs(zc[:, :-2] + zc[:, 2:] - 2 * zc[:, 1:-1]))
    edge = lap > 0.35
    for sh in ((1, 0), (0, 1)):
        a = (slice(None, -sh[0] or None), slice(None, -sh[1] or None)); b = (slice(sh[0], None), slice(sh[1], None))
        e2 = (kd[a] != kd[b]) | ((np.einsum("...k,...k", nv[a], nv[b]) < 0.80) & obj[a] & obj[b])
        edge[a] |= e2
    edge = ndi.binary_dilation(edge, iterations=max(1, ss // 2)) if ss > 1 else edge
    img = np.where(edge[..., None], img * 0.22, img)
    img = np.where((obj | edge)[..., None], img, 1.0)
    img = np.clip(img, 0, 1)
    if ss > 1: img = img.reshape(Hh, ss, W, ss, 3).mean((1, 3))
    return img

# ───────────────── deliverable 2: measured verification sections ─────────────────
def verify():
    A, V_ = LUM["art"], LUM["ven"]
    specs = [(1, 3.0, "x–z section at y = 3.0 (between ribs)"), (1, 0.01, "x–z section at y = 0 (through a rib)"),
             (1, 14.0, "x–z section at y = 14 (through tube stubs)"),
             (0, A["x"], "y–z section at x = %.2f (arterial lumen axis)" % A["x"]), (0, V_["x"], "y–z section at x = %.2f (venous lumen axis)" % V_["x"]),
             (2, A["z"], "x–y section at z = %.2f (lumen axis height)" % A["z"]), (2, 8.0, "x–y section at z = 8.0 (through lattice)"), (2, ZTOP - 0.5, "x–y section at z = %.2f (above lattice)" % (ZTOP - 0.5))]
    fig = plt.figure(figsize=(21, 17.5))
    gs = fig.add_gridspec(3, 6, height_ratios=[1.0, 0.72, 1.7], hspace=0.28, wspace=0.3)
    axes = [fig.add_subplot(gs[0, 0:2]), fig.add_subplot(gs[0, 2:4]), fig.add_subplot(gs[0, 4:6]),
            fig.add_subplot(gs[1, 0:3]), fig.add_subplot(gs[1, 3:6]),
            fig.add_subplot(gs[2, 0:2]), fig.add_subplot(gs[2, 2:4]), fig.add_subplot(gs[2, 4:6])]
    nm = "xyz"
    for axp, (axis, val, title) in zip(axes, specs):
        u0, v0, res, solid, g, pr = cap_texture(axis, val)
        o = [k for k in range(3) if k != axis]
        ext = [u0 - res / 2, u0 + res * solid.shape[0], v0 - res / 2, v0 + res * solid.shape[1]]
        axp.imshow(np.where(solid, 0.80, 1.0).T, origin="lower", extent=ext, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        im = axp.imshow(pr.T, origin="lower", extent=ext, cmap=CMAP, vmin=P_LO, vmax=P_IN, interpolation="nearest")
        axp.add_collection(LineCollection(section(axis, val), colors="k", linewidths=0.7))
        if axis == 1:
            axp.set_xlim(-19.5, 19.5); axp.set_ylim(-4.5, 18)
            axp.axhline(ZTOP, color="C2", ls="--", lw=1); axp.text(19.2, ZTOP + 0.25, "gel top z=%.2f" % ZTOP, color="C2", ha="right", fontsize=8)
            for L, c in ((A, "crimson"), (V_, "navy")):
                rr = RL if abs(val) < YT else L["rbore"]
                axp.add_patch(plt.Circle((L["x"], L["z"]), rr, fill=False, ec=c, lw=1.4))
        elif axis == 0:
            axp.set_xlim(-40, 35); axp.set_ylim(-4.5, 18)
            axp.axhline(ZTOP, color="C2", ls="--", lw=1)
            L = A if val < 0 else V_
            axp.plot([-YT, YT], [L["z"] + RL] * 2, color="k", lw=1.2, ls=":"); axp.plot([-YT, YT], [L["z"] - RL] * 2, color="k", lw=1.2, ls=":")
            axp.text(0, L["z"], "molded gel lumen d=%.1f" % D_GEL_LUMEN, ha="center", va="center", fontsize=8)
        else:
            axp.set_xlim(-20, 20); axp.set_ylim(-40, 35)
            th = np.linspace(0, 2 * np.pi, 300); axp.plot(RIN * np.cos(th), RIN * np.sin(th), color="C2", ls="--", lw=0.8)
        axp.set_aspect("equal"); axp.set_title(title, fontsize=10); axp.set_xlabel(nm[o[0]] + " (mm)"); axp.set_ylabel(nm[o[1]] + " (mm)")
        axp.grid(alpha=0.25, lw=0.4)
    cb = fig.colorbar(im, ax=axes, fraction=0.012, pad=0.015); cb.set_label("gel pressure (mmHg)")
    fig.suptitle("Verification in STL mm coordinates — black lines: exact STL/plane intersections; grey: STL solid (even-odd fill); colour: gel voxel domain with solved pressure.\n"
                 "Measured: wall inner R=%.2f, rim z=%.2f, deepest floor z=%.2f, lattice top z=9.0, gel top (70%%) z=%.2f; lumen axes x=%.2f / %.2f at z=%.2f; stubs end |y|=%.2f"
                 % (RIN, RIM, FLOOR, ZTOP, A["x"], V_["x"], A["z"], YT), fontsize=12, y=0.955)
    fig.savefig(f"{S}/final_verify.png", dpi=95, bbox_inches="tight"); plt.close(fig); log("wrote final_verify.png")

# ───────────────── deliverable 1: multi-view scene ─────────────────
def scene():
    ax_x = LUM["art"]["x"]
    PW, PH = 1150, 800
    views = [
        ("A  Device only (STL), empty chamber", dict(az=-38, el=38, gel=False)),
        ("B  Same camera, GelMA cast to 70 % depth — coloured by pressure", dict(az=-38, el=38)),
        ("C  Top-down into the open well (ports at right)", dict(az=0, el=90)),
        ("D  Cross-cut at y = 3 mm (between ribs): gel fills troughs + well", dict(az=-62, el=30, planes=[(1, 3.0, -1)])),
        ("E  Straight-on view of the same cut (section at y = 3 mm)", dict(az=-90, el=0, planes=[(1, 3.0, -1)])),
        ("F  Lengthwise cut along the arterial lumen (x = %.2f mm)" % ax_x, dict(az=203, el=22, planes=[(0, ax_x, -1)])),
    ]
    fig = plt.figure(figsize=(21, 10.6), facecolor="white")
    gs = fig.add_gridspec(2, 3, left=0.01, right=0.945, top=0.885, bottom=0.02, wspace=0.03, hspace=0.10)
    for i, (title, kw) in enumerate(views):
        img = render(W=PW, Hh=PH, ss=3, **kw); log("rendered", title[:1])
        a = fig.add_subplot(gs[i // 3, i % 3]); a.imshow(img, interpolation="lanczos"); a.set_xticks([]); a.set_yticks([])
        for sp_ in a.spines.values(): sp_.set_color("0.8")
        a.set_title(title, fontsize=12.5, loc="left", pad=5)
    cax = fig.add_axes([0.955, 0.15, 0.011, 0.62])
    cb = fig.colorbar(cm.ScalarMappable(cmap=CMAP, norm=plt.Normalize(P_LO, P_IN)), cax=cax); cb.set_label("gel pressure (mmHg)", fontsize=11)
    fig.text(0.01, 0.985, "Two-channel U-bend bioreactor (STL, mm) with simulated hydrogel pressure field — one scene, one camera, one z-buffer per panel", fontsize=16, va="top", weight="bold")
    fig.text(0.01, 0.953, "Grey = STL solid (opaque, shaded); slate = STL cut face; colour = gel. Gel domain = empty space inside the wall (R=%.1f) from trough floor z=%.1f up to z=%.2f (70 %% of %.1f mm depth),\n"
             "with %.1f mm molded lumens on the STL bore axes (z=%.2f). Arterial lumen (left, x<0) %.2f→%.2f mmHg, venous %.2f→%.2f."
             % (RIN, FLOOR, ZTOP, RIM - FLOOR, D_GEL_LUMEN, LUM["art"]["z"], P_IN, P_MID, P_MID, P_OUT), fontsize=10.5, va="top", color="0.25")
    fig.savefig(f"{S}/final_scene.png", dpi=100); plt.close(fig); log("wrote final_scene.png")

# ───────────────── deliverable 3: rotating gif ─────────────────
def rot(nf=48, Wg=600, Hg=520):
    import imageio_ffmpeg
    ff = imageio_ffmpeg.get_ffmpeg_exe()
    planes = [(0, LUM["art"]["x"], -1), (1, 3.0, -1)]          # quarter cut-away: both sections visible
    allp = T.reshape(-1, 3); center = (allp.min(0) + allp.max(0)) / 2
    scale = 0.94 * (Wg / 2) / (np.linalg.norm((allp - center)[:, :2], axis=1).max())
    frames = []
    for i in range(nf):
        az = -150 + 360.0 * i / nf
        im = render(az, 32, Wg, Hg, planes=planes, ss=2, scale=scale, center=center)
        frames.append((im * 255).astype(np.uint8))
        if i % 8 == 0: log("gif frame", i)
    # legend strip
    bar = (CMAP(np.linspace(0, 1, 180))[None, :, :3] * 255).astype(np.uint8).repeat(10, 0)
    import cv2
    for fr in frames:
        fr[Hg - 26:Hg - 12, 14:194] = bar.repeat(2, 0)[:14]
        cv2.putText(fr, "%.0f" % P_LO, (14, Hg - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (60, 60, 60), 1, cv2.LINE_AA)
        cv2.putText(fr, "%.2f mmHg" % P_IN, (150, Hg - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (60, 60, 60), 1, cv2.LINE_AA)
        cv2.putText(fr, "gel pressure in the STL cavity (quarter cut-away)", (12, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (40, 40, 40), 1, cv2.LINE_AA)
    rawp = f"{S}/_rot.raw"; np.stack(frames).tofile(rawp)
    pal = f"{S}/_pal.png"; gif = f"{S}/final_rot.gif"
    inp = ["-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "%dx%d" % (Wg, Hg), "-r", "12", "-i", rawp]
    subprocess.run([ff, "-y", "-hide_banner", "-loglevel", "error", *inp, "-vf", "palettegen=max_colors=256:stats_mode=full", pal], check=True)
    subprocess.run([ff, "-y", "-hide_banner", "-loglevel", "error", *inp, "-i", pal, "-lavfi", "paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle", "-loop", "0", gif], check=True)
    os.remove(rawp); os.remove(pal)
    log("wrote final_rot.gif %.2f MB" % (os.path.getsize(gif) / 1e6))

if __name__ == "__main__":
    what = sys.argv[1:] or ["verify", "scene", "rot"]
    if "test" in what:
        kw = dict(az=-62, el=30, planes=[(1, 3.0, -1)])
        plt.imsave(f"{S}/_test.png", render(W=1150, Hh=800, ss=2, **kw)); log("test done")
    if "verify" in what: verify()
    if "scene" in what: scene()
    if "rot" in what: rot()
